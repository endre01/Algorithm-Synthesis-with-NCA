import torch
from torch.optim import Optimizer


def create_optimizer(model, optimizer, args):
    
    if optimizer == "adam":
        return torch.optim.Adam(model.parameters(), **args)

    elif optimizer == "adamw":
        return torch.optim.AdamW(model.parameters(), **args)

    elif optimizer == "adamax_custom":
        return AdamaxTF(model.parameters(), **args)

    else:
        raise ValueError(f"Unknown optimizer: {optimizer}")


class AdamaxTF(Optimizer):
    """
    Exact PyTorch port of TensorFlow AdamaxOptimizer (Freivalds et al., 2017).
    Features:
    - No bias correction on m_t
    - Adaptive per-parameter clipping: g <- clip(g, ±(v*clip_multiplier + clip_epsilon))
    - v_t = max(beta2*v, |g|)
    - param -= lr * m_t / (v_t + eps)
    """

    def __init__(
        self,
        params,
        lr=1e-3,
        beta1=0.9,
        beta2=0.999,
        eps=1e-8,
        clip_gradients=True,
        clip_multiplier=1.2,
        clip_epsilon=1e-4,
    ):
        defaults = dict(
            lr=lr,
            beta1=beta1,
            beta2=beta2,
            eps=eps,
            clip_gradients=clip_gradients,
            clip_multiplier=clip_multiplier,
            clip_epsilon=clip_epsilon,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta1 = group["beta1"]
            beta2 = group["beta2"]
            eps = group["eps"]
            clip_gradients = group["clip_gradients"]
            clip_multiplier = group["clip_multiplier"]
            clip_epsilon = group["clip_epsilon"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad

                # Get state (m, v)
                state = self.state[p]
                if len(state) == 0:
                    state["m"] = torch.zeros_like(p)
                    state["v"] = torch.zeros_like(p)

                m = state["m"]
                v = state["v"]

                # Adaptive per-coordinate clipping
                g = grad
                if clip_gradients:
                    clip_val = v * clip_multiplier + clip_epsilon
                    g = torch.clamp(g, -clip_val, clip_val)

                # m ← β₁ m + (1 − β₁) g
                m.mul_(beta1).add_(g, alpha=1 - beta1)

                # v ← max(β₂ v, |g|)
                v.mul_(beta2)
                v = torch.maximum(v, g.abs())
                state["v"] = v  # must reassign because v is a tensor op result

                # Parameter update (no bias correction)
                p.addcdiv_(m, v.add(eps), value=-lr)

        return loss
