import math
from typing import List, Optional, Tuple, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


class DNGPU(nn.Module):
    """
    PyTorch reimplementation of TensorFlow-1.x DNGPU with TF-consistent details.

    Inputs per bin:
      - x: LongTensor of shape [B, T] with token indices in [0..n_input-1]
      - y: LongTensor of shape [B, T] with class indices in [0..n_classes-1]

    Key TF-parity points:
      - Input: one-hot -> 1x1 conv -> hard_tanh (with sat-cost) -> dropout -> mask
      - DCGRU unroll:
          reset  = hard_sigmoid(conv(mem) + 0.5)
          cand   = hard_tanh(conv(reset*mem) + 0.0)
          gate   = hard_sigmoid(conv(mem) + 0.7)
          mem'   = gate * shift(mem) + (1 - gate) * dropout(cand)
      - Masking: mask[t] = 0 iff (x[t] == 0 and y[t] == 0); applied to hidden at every step
      - Output: 1x1 conv -> CE per time -> mean over time -> mean over batch
      - Saturation penalty: collected over pre-activations, summed, normalized by ((T^2)*B),
        then multiplied by saturation_weight (buffer), exactly like TF’s createGraph.

    Notes:
      - Dropout uses model.train()/eval() and dropout_keep_prob.
      - Shift kernel is a fixed depthwise 1x3 over time, identical channel partition to TF.
      - Multi-bin forward mirrors TF’s equal-weight averaging across bins.
    """

    def __init__(
        self,
        num_units: int,
        bins: List[int],
        n_input: int,
        count_list: List[int],
        n_classes: int,
        dropout_keep_prob: float = 1.0,
        saturation_limit: float = 0.9,
        saturation_weight: float = 1e-3,
    ):
        super().__init__()
        self.n_classes = int(n_classes)
        self.n_input = int(n_input)
        self.num_units = int(num_units)
        self.bins = list(bins)
        self.count_list = list(count_list)

        # ---- Activations / regularization knobs ----
        self.saturation_limit = float(saturation_limit)
        # TF uses a variable, but here we store it as a buffer (non-trainable parameter)
        self.register_buffer("_sat_weight", torch.tensor(float(saturation_weight)))
        # TF dropout_keep_prob -> PyTorch p = 1 - keep_prob
        self._dropout_p = 1.0 - float(dropout_keep_prob)

        # ---- Layers: weight sharing matches TF variable scopes ----
        # TF conv1d: [B, W, C]; PyTorch Conv1d: [B, C, T]. We'll permute in wrappers.
        self.input_conv = nn.Conv1d(self.n_input, self.num_units, kernel_size=1, padding=0, bias=True)
        self.gru_r = nn.Conv1d(self.num_units, self.num_units, kernel_size=3, padding=1, bias=True)
        self.gru_c = nn.Conv1d(self.num_units, self.num_units, kernel_size=3, padding=1, bias=True)
        self.gru_g = nn.Conv1d(self.num_units, self.num_units, kernel_size=3, padding=1, bias=True)
        self.output_conv = nn.Conv1d(self.num_units, self.n_classes, kernel_size=1, padding=0, bias=True)

        # Fixed depthwise 1x3 temporal-shift kernel (groups = channels)
        self.register_buffer("shift_kernel", self._build_shift_kernel(self.num_units))  # [C, 1, 1, 3]

        # Scratch accumulator for saturation costs (rebuilt each forward)
        self._saturation_costs: List[torch.Tensor] = []

    # ---------- Utilities ----------
    @staticmethod
    def _depthwise_conv_time(x_btC: torch.Tensor, weight_dw: torch.Tensor) -> torch.Tensor:
        """
        Depthwise 1xK convolution over time using Conv2d.
        x: [B, T, C] -> internally [B, C, 1, T]
        weight_dw: [C, 1, 1, K] with groups=C
        """
        B, T, C = x_btC.shape
        x2 = x_btC.permute(0, 2, 1).unsqueeze(2)  # [B, C, 1, T]
        y2 = F.conv2d(x2, weight_dw, bias=None, stride=1, padding=(0, 1), groups=C)  # K=3 => pad time by 1
        y = y2.squeeze(2).permute(0, 2, 1)  # [B, T, C]
        return y

    @staticmethod
    def _build_shift_kernel(num_units: int) -> torch.Tensor:
        """
        TF code:
            shifted_maps = num_units // 3
            baseFilter = [[0,1,0]]*(num_units-2*shifted_maps)+[[1,0,0]]*shifted_maps+[[0,0,1]]*shifted_maps
            shiftFilter = tf.constant(np.transpose(baseFilter), dtype=tf.float32)
            shiftFilter = tf.expand_dims(tf.expand_dims(shiftFilter,0), 3)
        We need PyTorch weight for Conv2d depthwise: [C_out, 1, 1, K] with groups=C_out.
        """
        shifted_maps = num_units // 3
        stay = num_units - 2 * shifted_maps
        base = []
        base += [[0, 1, 0]] * stay         # no shift
        base += [[1, 0, 0]] * shifted_maps # shift “right” (use previous time)
        base += [[0, 0, 1]] * shifted_maps # shift “left”  (use next time)
        base = torch.tensor(base, dtype=torch.float32)  # [C, 3]
        return base.unsqueeze(1).unsqueeze(1)  # [C, 1, 1, 3]

    # ---------- Saturation-regularized hard activations ----------
    def _add_saturation_cost(self, x: torch.Tensor, weight: Optional[float] = None):
        # TF: sat_loss = relu(|x| - sat_limit); cost = sum(sat_loss); if weight: *=weight; append
        sat = F.relu(x.abs() - self.saturation_limit)
        c = sat.sum()
        if weight is not None:
            c = c * float(weight)
        self._saturation_costs.append(c)

    def hard_sigmoid(self, x_in: torch.Tensor, weight: Optional[float] = None) -> torch.Tensor:
        self._add_saturation_cost(x_in, weight)
        x = x_in * 0.5 + 0.5
        return x.clamp_(0.0, 1.0)

    def hard_tanh(self, x_in: torch.Tensor, weight: Optional[float] = None) -> torch.Tensor:
        self._add_saturation_cost(x_in, weight)
        return x_in.clamp(-1.0, 1.0)

    def _dropout(self, x: torch.Tensor) -> torch.Tensor:
        if self._dropout_p <= 0.0:
            return x
        return F.dropout(x, p=self._dropout_p, training=self.training)

    # ---------- Low-level ops ----------
    def _conv1d_btC(self, x_btC: torch.Tensor, conv: nn.Conv1d) -> torch.Tensor:
        """Wrap Conv1d to accept/return [B, T, C] like TF conv1d."""
        x_bCt = x_btC.permute(0, 2, 1)
        y_bCt = conv(x_bCt)
        return y_bCt.permute(0, 2, 1)

    def conv_linear(self, x_btC: torch.Tensor, conv: nn.Conv1d, bias_start: float = 0.0) -> torch.Tensor:
        """
        TF conv_linear: returns conv(x) + bias_term + bias_start
        - conv has its own learnable bias (bias_term)
        - bias_start is an extra constant (TF code adds it separately)
        """
        y = self._conv1d_btC(x_btC, conv)
        if bias_start != 0.0:
            y = y + float(bias_start)
        return y

    def dcgru_step(self, mem_btC: torch.Tensor) -> torch.Tensor:
        # shift (depthwise 1x3 over time)
        mem_shifted = self._depthwise_conv_time(mem_btC, self.shift_kernel)

        # gates/candidate with TF-style constant gate biases
        r_pre = self.conv_linear(mem_btC, self.gru_r, bias_start=0.5)
        r = self.hard_sigmoid(r_pre)                            # reset

        c_pre = self.conv_linear(r * mem_btC, self.gru_c, bias_start=0.0)
        cand = self.hard_tanh(c_pre)
        cand = self._dropout(cand)

        g_pre = self.conv_linear(mem_btC, self.gru_g, bias_start=0.7)
        g = self.hard_sigmoid(g_pre)                            # gate

        # combine
        next_mem = g * mem_shifted + (1.0 - g) * cand
        return next_mem

    # ---------- Forward / Loss ----------
    def _mask_from_xy(self, x_bt: torch.Tensor, y_bt: torch.Tensor) -> torch.Tensor:
        # mask[t] = 0 only if (x[t]==0 and y[t]==0), else 1
        m = ~((x_bt == 0) & (y_bt == 0))  # [B, T] bool
        return m.float().unsqueeze(-1)    # [B, T, 1]

    @staticmethod
    def _one_hot(x_bt: torch.Tensor, C: int) -> torch.Tensor:
        # [B, T] -> [B, T, C] float
        # clamp min=0 mirrors TF’s safe behavior for OOV 0-idx masking inputs
        return F.one_hot(x_bt.clamp(min=0), num_classes=C).float()

    def _step_unroll(
        self,
        cur_btC: torch.Tensor,
        T_steps: int,
        mask_bt1: torch.Tensor,
        collect_trace: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Unroll T_steps DCGRU steps with masking applied after each step."""
        all_mem = [cur_btC] if collect_trace else None
        for _ in range(T_steps):
            cur_btC = self.dcgru_step(cur_btC)
            cur_btC = cur_btC * mask_bt1
            if collect_trace:
                all_mem.append(cur_btC)
        if collect_trace:
            all_mem = torch.stack(all_mem, dim=0)  # [T_steps+1, B, T, C]
        return cur_btC, all_mem

    def forward_once(
        self,
        x_bt: torch.Tensor,  # [B, T] (long)
        y_bt: torch.Tensor,  # [B, T] (long)
        collect_trace: bool = False,
        length: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        One-bin forward: identical to TF's createLoss() path.
        Returns dict with:
          base_cost, acc, logits, per_item_cost, result, (optional allMem), sat_loss
        """
        B, T = x_bt.shape
        if length is None:
            length = T
        assert T == length, "Per-bin forward expects fixed T for the bin."

        # Reset saturation accumulator
        self._saturation_costs = []

        # Mask
        mask_bt1 = self._mask_from_xy(x_bt, y_bt)              # [B, T, 1]

        # Input: one-hot -> 1x1 conv -> hard_tanh (weighted) -> dropout -> mask
        x_onehot = self._one_hot(x_bt, self.n_input)           # [B, T, n_input]
        cur = self.conv_linear(x_onehot, self.input_conv, bias_start=0.0)
        cur = self.hard_tanh(cur, weight=float(length))        # TF passed `length` as weight into sat-cost
        cur = self._dropout(cur)
        cur = cur * mask_bt1

        # Unroll DCGRU
        cur, all_mem = self._step_unroll(cur, length, mask_bt1, collect_trace=collect_trace)

        # Output layer
        logits_btC = self.conv_linear(cur, self.output_conv, bias_start=0.0)  # [B, T, n_classes]

        # Loss: per-time CE -> mean over time -> mean over batch
        per_t = F.cross_entropy(
            logits_btC.reshape(B * T, self.n_classes),
            y_bt.reshape(B * T),
            reduction="none",
        ).reshape(B, T)
        per_item_cost = per_t.mean(dim=1)                      # [B]
        base_cost = per_item_cost.mean()                       # scalar

        # Accuracy
        pred_bt = logits_btC.argmax(dim=-1)                    # [B, T]
        acc = (pred_bt == y_bt).float().mean()

        # Saturation loss: sum(pre-act penalties) / ((T^2)*B) * sat_weight
        if len(self._saturation_costs) > 0:
            sat_raw = torch.stack(self._saturation_costs).sum()
        else:
            sat_raw = torch.tensor(0.0, device=logits_btC.device)
        sat_norm = sat_raw / float((length ** 2) * B)
        sat_loss = sat_norm * self._sat_weight

        return {
            "base_cost": base_cost,
            "acc": acc,
            "logits": logits_btC,
            "per_item_cost": per_item_cost,  # [B]
            "result": pred_bt,               # [B, T]
            "allMem": all_mem if collect_trace else None,
            "sat_loss": sat_loss,            # scalar
        }

    # ---------- Multi-bin (mirrors TF’s createGraph/train aggregation) ----------
    def forward_multi_bins(
        self,
        xs_list: List[torch.Tensor],   # each: [B_i, T_i] long
        ys_list: List[torch.Tensor],   # each: [B_i, T_i] long
        collect_trace_first_bin: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Mirrors TF’s per-bin loop and equal-weight averaging:
          - base_cost averaged equally across bins
          - accuracy averaged equally across bins
          - sat_loss summed across bins and divided by num_bins
        """
        assert len(xs_list) == len(ys_list) == len(self.bins)
        num_bins = len(xs_list)

        base_costs = []
        accs = []
        sat_losses = []
        per_item_cost_bins = []
        allMem = None

        for i, (x_bt, y_bt, T) in enumerate(zip(xs_list, ys_list, self.bins)):
            out = self.forward_once(
                x_bt, y_bt,
                collect_trace=(collect_trace_first_bin and i == 0),
                length=T,
            )
            base_costs.append(out["base_cost"])
            accs.append(out["acc"])
            sat_losses.append(out["sat_loss"])
            per_item_cost_bins.append(out["per_item_cost"])
            if allMem is None and out["allMem"] is not None:
                allMem = out["allMem"]

        base_cost = torch.stack(base_costs).mean()
        acc = torch.stack(accs).mean()
        sat_loss = torch.stack(sat_losses).sum() / num_bins

        total_cost = base_cost + sat_loss
        return {
            "total_cost": total_cost,
            "base_cost": base_cost,
            "acc": acc,
            "sat_loss": sat_loss,
            "per_item_cost_bins": per_item_cost_bins,  # list of [B_i]
            "allMem": allMem,
        }

    # ---------- API helpers ----------
    @torch.no_grad()
    def set_saturation_weight(self, koef: float, current_lr: float):
        """
        TF-style policy:
          cur = sat_weight * current_lr
          new = koef * cur
          clamp to [1e-20, 1e-3]
        """
        cur_val = float(self._sat_weight.item())
        new_val = float(koef) * cur_val * float(current_lr)
        new_val = max(min(new_val, 1e-3), 1e-20)
        self._sat_weight.copy_(torch.tensor(new_val, device=self._sat_weight.device))
