# optim/scheduler.py
import torch
from torch.optim.lr_scheduler import CosineAnnealingLR, CosineAnnealingWarmRestarts,ReduceLROnPlateau, OneCycleLR, ExponentialLR, LambdaLR


def create_scheduler(optimizer, name: str, args: dict):
    """
    Factory method to create a learning rate scheduler.

    Args:
        optimizer: torch.optim.Optimizer
        name (str): scheduler type ('cosine', 'plateau', 'onecycle', ...)
        args (dict): arguments passed to the scheduler class
    """
    name = name.lower()

    if name == "cosine":
        return CosineAnnealingLR(optimizer, **args)
    
    elif name == "cosine_restart":
        return CosineAnnealingWarmRestarts(optimizer, **args)
    
    elif name == "onecycle":
        return OneCycleLR(optimizer, **args)
    
    elif name == "exponential":
        return ExponentialLR(optimizer, **args)
    
    elif name == "warmup_cosine":
        warmup_steps = args.get("warmup_steps", 1000)
        def lr_lambda(step): return min((step + 1) / warmup_steps, (warmup_steps / (step + 1))**0.5)
        return LambdaLR(optimizer, lr_lambda=lr_lambda)
    
    else:
        raise ValueError(f"Unknown scheduler: {name}")


