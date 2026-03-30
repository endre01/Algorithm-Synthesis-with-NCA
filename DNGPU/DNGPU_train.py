# train.py
import os, time, random
from typing import List, Tuple

import numpy as np
import torch
import torch.nn.functional as F


import hydra
from omegaconf import DictConfig, OmegaConf
from hydra.utils import get_original_cwd


# ---- local modules ----
from DNGPU.DNGPU_model import DNGPU          # <- this is the adjusted TF-faithful PyTorch module we wrote
from DNGPU.DNGPU_optim_adamax_torch import AdamaxTF
import DNGPU.DNGPU_data_utils as data_gen          # TF-like data loader that returns numpy arrays



@hydra.main(config_path="../conf", config_name="config_dngpu", version_base=None)
def main(cfg: DictConfig):
    print(OmegaConf.to_yaml(cfg))

    # -----------------------------
    # Configuration
    # -----------------------------
    
    # >>>>>>>>>> Hydra Config Params <<<<<<<<<<
    #
    # dropout_keep_prob = 0.9
    # training_iters    = 5   #20000 in original
    # display_step      = 1
    # batch_size        = 32
    # test_data_size    = 1024
    # data_size         = 10000
    #
    # Choose task
    # task      = "bmul"
    # n_input   = 13
    # n_output  = 3
    # n_hidden  = 48 * 2
    #
    # Bins & per-bin batch sizes
    # data_gen.bins = [8, 12, 16, 20, 25, 28, 31, 36, 41]
    # count_list    = [batch_size for _ in data_gen.bins]
    #
    # Paths
    # model_file = "./checkpoints/varWeights.pt"
    # os.makedirs(os.path.dirname(model_file), exist_ok=True)
    # image_path = "./images"
    # os.makedirs(image_path, exist_ok=True)
    #
    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # device = torch.device("cpu")
    # torch.backends.cudnn.benchmark = True
    #
    # >>>>>>>>>> Hydra Config Params <<<<<<<<<<


    training_iters = cfg.train.training_iters
    display_step   = cfg.train.display_step
    batch_size     = cfg.train.batch_size
    

    task           = cfg.data.task
    data_size      = cfg.data.data_size
    test_data_size = cfg.data.test_data_size
    n_input        = cfg.data.n_input
    n_output       = cfg.data.n_output

    n_hidden = cfg.model.n_hidden 

    data_gen.bins = cfg.data.bins
    count_list = [batch_size for _ in data_gen.bins]

    device = torch.device(cfg.train.device)


    # -----------------------------
    # Data preparation
    # -----------------------------

    max_length = data_gen.bins[-1]
    for l in range(1, max_length + 1):
        data_gen.init_data(task, l, data_size, n_input)
    data_gen.collectBins()

    # Prepare longest-length test set (TF did forward_max)
    data_gen.init_data_1(task, data_gen.forward_max, test_data_size, n_input, data_gen.test_set)

    def gen_training_data(for_training: bool):
        xs, ys = [], []
        for seq_len, seq_count in zip(data_gen.bins, count_list):
            data, labels = data_gen.get_batch(seq_len, seq_count, for_training, task)
            xs.append(data)
            ys.append(labels)
        return xs, ys

    def gen_test_data(length: int, count: int):
        data, labels = data_gen.get_batch(length, count, False, task)
        return [data], [labels]

    # -----------------------------
    # Initialize model and optimizer
    # -----------------------------
    model = DNGPU(
        num_units         = n_hidden,
        bins              = data_gen.bins,
        n_input           = n_input,
        count_list        = count_list,
        n_classes         = n_output,
        dropout_keep_prob = cfg.model.dropout_keep_prob,
        saturation_limit  = cfg.model.saturation_limit,
        saturation_weight = cfg.model.saturation_weight,
    )
    model = model.to(device)

    
    # >>>>>>>>>> Hydra Config Params <<<<<<<<<<
    #
    # TF-style LR initialization 
    # initial_lr = 0.01 * 48.0 / float(n_hidden)
    # min_lr     = initial_lr / 60.0
    # lr_decay_factor = 0.7
    # min_lr_floor    = 1e-6
    #
    # >>>>>>>>>> Hydra Config Params <<<<<<<<<<

    initial_lr       = cfg.optimizer.initial_lr_scale * cfg.optimizer.reference_width / float(n_hidden)
    lr_decay_factor  = cfg.optimizer.lr_decay_factor
    min_lr_floor     = cfg.optimizer.min_lr_floor
    grad_noise_scale = cfg.optimizer.grad_noise_scale
    sat_eps          = cfg.optimizer.sat_eps  


    # >>>>>>>>>> Hydra Config Params <<<<<<<<<<
    #
    # optimizer = AdamaxTF(model.parameters(), lr=initial_lr, beta1=0.9, beta2=0.999)
    #
    # >>>>>>>>>> Hydra Config Params <<<<<<<<<<

    optimizer = AdamaxTF(
        model.parameters(),
        lr              = initial_lr,
        beta1           = cfg.optimizer.beta1,
        beta2           = cfg.optimizer.beta2,
        eps             = cfg.optimizer.eps,
        clip_gradients  = cfg.optimizer.clip_gradients,
        clip_multiplier = cfg.optimizer.clip_multiplier,
        clip_epsilon    = cfg.optimizer.clip_epsilon,
    )

    # -----------------------------
    # TF schedules & helpers
    # -----------------------------

    # >>>>>>>>>> Hydra Config Params <<<<<<<<<<
    #
    # def beta2_rate_at(step: int) -> float:
    #    """TF: max(0.0005, exponential_decay(0.01, step, 2000, 0.5, staircase=False))"""
    #    return max(5e-4, 0.01 * (0.5 ** (step / 2000.0)))
    #
    # >>>>>>>>>> Hydra Config Params <<<<<<<<<<

    def beta2_rate_at(step: int) -> float:
        return max(cfg.optimizer.beta2_min_rate, cfg.optimizer.beta2_init_rate * (cfg.optimizer.beta2_decay ** (step / cfg.optimizer.beta2_decay_steps)))

    def set_beta2_from_step(opt: torch.optim.Optimizer, step: int):
        b2_rate = beta2_rate_at(step)
        b2 = 1.0 - b2_rate
        for g in opt.param_groups:
            g["beta2"] = b2

    @torch.no_grad()
    def add_grad_noise(params, std: float):
        if std <= 0.0:
            return
        for p in params:
            if p.grad is not None:
                p.grad.add_(torch.randn_like(p.grad) * std)

    def tensor_long(x, dev): return torch.tensor(x, dtype=torch.long, device=dev)

    # -----------------------------
    # Eval helpers (TF-style)
    # -----------------------------
    @torch.no_grad()
    def eval_on_length(eval_len: int, batch: int = batch_size) -> Tuple[float, float]:
        """Returns (base_cost, accuracy) at a fixed sequence length."""
        xs, ys = gen_test_data(eval_len, batch)
        bx = tensor_long(xs[0], device)
        by = tensor_long(ys[0], device)
        out = model.forward_once(bx, by, collect_trace=False, length=eval_len)
        return float(out["base_cost"].item()), float(out["acc"].item())

    # -----------------------------
    # Training loop
    # -----------------------------
    # Misc state
    step         = 0
    avg_loss     = 0.0
    avg_regul    = 0.0
    prev_loss_w  = [1e6, 1e6, 1e6, 1e6]  # window for plateau LR decay
    best_val_acc = 0.0

    start_time = time.time()

    # Initialize beta2 to step=0
    set_beta2_from_step(optimizer, step)

    # Initial test accuracy (longest length)
    base0, acc0 = eval_on_length(data_gen.forward_max, batch_size)
    print(f"Iter 00000  time=0.00s  lr={optimizer.param_groups[0]['lr']:.6f}  "
        f"val_len={data_gen.forward_max}  base_cost={base0:.6f}  acc={acc0:.4f}")

    model.train()

    while step < training_iters:
        # ---- batch (multi-bin) ----
        batch_xs, batch_ys = gen_training_data(True)
        xs_list = [tensor_long(x, device) for x in batch_xs]
        ys_list = [tensor_long(y, device) for y in batch_ys]

        # ---- forward (multi-bin) ----
        optimizer.zero_grad(set_to_none=True)
        out = model.forward_multi_bins(xs_list, ys_list, collect_trace_first_bin=False)

        total_cost = out["total_cost"]   # base_cost + sat_loss (averaged like TF)
        base_cost  = out["base_cost"]
        acc        = out["acc"]
        sat_loss   = out["sat_loss"]

        # ---- backward ----
        total_cost.backward()

        # ---- gradient noise (std = lr * 1e-4) ----
        lr_now = float(optimizer.param_groups[0]["lr"])

        # >>>>>>>>>> Hydra Config Params <<<<<<<<<<
        #
        # add_grad_noise(model.parameters(), std=lr_now * 1e-4)
        #
        # >>>>>>>>>> Hydra Config Params <<<<<<<<<<
        
        add_grad_noise(model.parameters(), std=lr_now * grad_noise_scale)

        # ---- step ----
        optimizer.step()

        # ---- book-keeping ----
        step += 1
        avg_loss  += float(base_cost.item())
        avg_regul += float(sat_loss.item())

        # ---- update β2 schedule (for next step) ----
        set_beta2_from_step(optimizer, step)

        # ---- display / eval ----
        if step % display_step == 0:
            elapsed = time.time() - start_time
            avg_loss_disp  = avg_loss  / display_step
            avg_regul_disp = avg_regul / display_step

            # Evaluate on forward_max (like TF)
            model.eval()
            base_val, acc_val = eval_on_length(data_gen.forward_max, batch_size)
            model.train()

            print(f"Iter {step:05d}  time={elapsed:.2f}s  lr={lr_now:.6f}  "
                f"train_base={avg_loss_disp:.6f} train_acc={acc:.4f} train_reg={avg_regul_disp:.6f}  "
                f"val_base={base_val:.6f}  val_acc={acc_val:.4f}")

            # ---- TF-style saturation-weight update ----
            # TF: set_saturation_weight(sess, koef) inside scales: new = clamp(koef * sat_weight * lr)
            # Here we pass koef = avg_loss / (avg_regul + eps), and the model method multiplies by current_lr.
            
            # >>>>>>>>>> Hydra Config Params <<<<<<<<<<
            #
            # eps = 1e-20
            # koef = avg_loss_disp / (avg_regul_disp + eps)
            #
            # >>>>>>>>>> Hydra Config Params <<<<<<<<<<
            
            koef = avg_loss_disp / (avg_regul_disp + sat_eps)

            model.set_saturation_weight(koef=koef, current_lr=lr_now)

            # ---- Plateau LR schedule (very similar spirit to your trainer_torch.py) ----
            prev_loss_w.append(avg_loss_disp)
            if len(prev_loss_w) > 4:
                prev_loss_w = prev_loss_w[-4:]
            # If newest window isn't improving vs prior window => decay LR
            if min(prev_loss_w[-2:]) > min(prev_loss_w[-3:]):
                new_lr = max(lr_now * lr_decay_factor, min_lr_floor)
                for g in optimizer.param_groups:
                    g["lr"] = new_lr

            # ---- checkpoint best ----
            if acc_val > best_val_acc:
                best_val_acc = acc_val
                ckpt = {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "step": step,
                    "val_acc": best_val_acc,
                    # keep compatibility if you want to save extra state later
                    "bins": model.bins,
                    "n_input": model.n_input,
                    "n_classes": model.n_classes,
                    "num_units": model.num_units,
                    "_sat_weight": model._sat_weight.detach().cpu(),
                }


                # Hydra: every run has its own working directory (outputs/YYYY-MM-DD/HH-MM-SS)
                os.makedirs("checkpoints", exist_ok=True)
                ckpt_path = os.path.join("checkpoints", f"best_model_step{step:05d}.pt")

                torch.save(ckpt, ckpt_path)
                print(f"Saved new checkpoint to {ckpt_path}")

            # reset window & timer
            avg_loss, avg_regul = 0.0, 0.0
            start_time = time.time()

    print("Optimization finished!")

if __name__ == "__main__":
    main()