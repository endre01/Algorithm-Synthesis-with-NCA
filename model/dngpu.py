import itertools
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from typing import List, Optional, Tuple, Dict





class DNGPU(nn.Module):
    def __init__(self,
                 n_input,
                 n_classes,
                 num_units,
                 gate_kernel_size=3,
                 dropout_enabled=True,
                 dropout_prob=0.5,
                 collect_trace=False):
        super().__init__()

        self.n_input = n_input
        self.n_classes = n_classes
        self.num_units = num_units
        self.gate_kernel_size = gate_kernel_size

        
        self.in_conv = nn.Conv1d(self.n_input, self.num_units, kernel_size=1, padding=0, bias=True)
        self.out_conv = nn.Conv1d(self.num_units, self.n_classes, kernel_size=1, padding=0, bias=True)

        self.gru_r = nn.Conv1d(self.num_units, self.num_units, kernel_size=self.gate_kernel_size, padding=self.gate_kernel_size//2, bias=True)
        self.gru_c = nn.Conv1d(self.num_units, self.num_units, kernel_size=self.gate_kernel_size, padding=self.gate_kernel_size//2, bias=True)
        self.gru_g = nn.Conv1d(self.num_units, self.num_units, kernel_size=self.gate_kernel_size, padding=self.gate_kernel_size//2, bias=True)

        
        p = dropout_prob if dropout_enabled else 0.0
        self.dropout = nn.Dropout(p=p)

        self.saturation_costs = []
        
        self.all_mem = None
        
        if collect_trace:
            self.all_mem = []


        # Shift Kernel for Diagonal Gates: register, create, freeze
        self.register_buffer("shift_kernel", self.build_shift_kernel(self.num_units))  

        self.shift_conv = nn.Conv1d(in_channels=self.num_units, out_channels=self.num_units, kernel_size=3, groups=self.num_units, padding=1, bias=False)

        self.shift_conv.weight.data.copy_(self.shift_kernel)  # [C, 1, 3]
        self.shift_conv.weight.requires_grad_(False)


    # ---------- Saturation-regularized hard activations ----------
    def get_saturation_loss(self):
        if not self.saturation_costs:
            return 0.0
        return torch.stack(self.saturation_costs).sum()

    def add_saturation_cost(self, x: torch.Tensor, weight: Optional[float] = None):
        # TF: sat_loss = relu(|x| - sat_limit); cost = sum(sat_loss); if weight: *=weight; append
        sat = F.relu(x.abs() - self.saturation_limit)
        c = sat.sum()
        if weight is not None:
            c = c * float(weight)
        self.saturation_costs.append(c)

    def hard_sigmoid(self, x_in: torch.Tensor, weight: Optional[float] = None) -> torch.Tensor:
        self.add_saturation_cost(x_in, weight)
        x = x_in * 0.5 + 0.5
        return x.clamp_(0.0, 1.0)

    def hard_tanh(self, x_in: torch.Tensor, weight: Optional[float] = None) -> torch.Tensor:
        self.add_saturation_cost(x_in, weight)
        return x_in.clamp(-1.0, 1.0)
    

    # ---------- Utilities ----------
    @staticmethod
    def build_shift_kernel(num_units: int) -> torch.Tensor:
        """
        TF code:
            shifted_maps = num_units // 3
            baseFilter = [[0,1,0]]*(num_units-2*shifted_maps)+[[1,0,0]]*shifted_maps+[[0,0,1]]*shifted_maps
            shiftFilter = tf.constant(np.transpose(baseFilter), dtype=tf.float32)
            shiftFilter = tf.expand_dims(tf.expand_dims(shiftFilter,0), 3)
        We need PyTorch weight for Conv1d: [C_out, 1, K] with groups=C_out.
        """
        shifted_maps = num_units // 3
        stay = num_units - 2 * shifted_maps
        base = []
        base += [[0, 1, 0]] * stay         # no shift
        base += [[1, 0, 0]] * shifted_maps # shift “right” (use previous time)
        base += [[0, 0, 1]] * shifted_maps # shift “left”  (use next time)
        base = torch.tensor(base, dtype=torch.float32)  # [C, 3]
        return base.unsqueeze(1)  # [C, 1, 3]


    def conv_linear(self, x_btC: torch.Tensor, conv: nn.modules.conv._ConvNd, bias_start: float = 0.0) -> torch.Tensor:
        """
        TF conv_linear: returns conv(x) + bias_term + bias_start
        - conv has its own learnable bias (bias_term)
        - bias_start is an extra constant (TF code adds it separately)
        """
        y = conv(x_btC)
        if bias_start != 0.0:
            y = y + float(bias_start)
        return y


    # ---------- State Updates ----------
    
    def DCGRU_step(self, mem_btC: torch.Tensor) -> torch.Tensor:
        # shift (depthwise 1x3 over time)
        mem_shifted = self.shift_conv(mem_btC)

        # gates/candidate with TF-style constant gate biases
        r_pre = self.conv_linear(mem_btC, self.gru_r, bias_start=0.5)
        r = self.hard_sigmoid(r_pre)                            # reset

        c_pre = self.conv_linear(r * mem_btC, self.gru_c, bias_start=0.0)
        cand = self.hard_tanh(c_pre)
        cand = self.dropout(cand)

        g_pre = self.conv_linear(mem_btC, self.gru_g, bias_start=0.7)
        g = self.hard_sigmoid(g_pre)                            # gate

        # combine
        next_mem = g * mem_shifted + (1.0 - g) * cand
        return next_mem


    def forward(
        self,
        x: torch.Tensor, 
        inp_size : int,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        
        B, M, W = x.shape

        # Reset saturation accumulator
        self.saturation_costs = []

        s0 = self.in_conv(x)
        s0 = self.hard_tanh(s0, weight=float(W))        # TF passed `length` as weight into sat-cost
        s0 = self.dropout(s0)

        s = s0

        num_states = self.num_states_func(inp_size)

        if self.collect_trace:
                all_mem.append(s)
        
        for _ in range(num_states):
            s = self.DCGRU_step(s)
            if self.collect_trace:
                all_mem.append(s)
        
        if self.collect_trace:
            all_mem = torch.stack(all_mem, dim=0)  # [T_steps+1, B, T, C]

        out = self.out_conv(s)
        
        return out
        
    
        