"""
Optimizer and scheduler utilities for transformer training.

Usage:
    from optimizer import create_optimizer, create_scheduler, load_config

    config = load_config('config.yaml')
    optimizer = create_optimizer(model, config)
    scheduler = create_scheduler(optimizer, config)
"""
import math
from typing import Dict, Any

import yaml
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR


def load_config(path: str) -> Dict[str, Any]:
    """
    Load training configuration from YAML file.

    Args:
        path: Path to config.yaml

    Returns:
        dict with optimizer, scheduler, data, training sections
    """
    with open(path, 'r') as f:
        return yaml.safe_load(f)


def create_optimizer(model: torch.nn.Module, config: Dict[str, Any]) -> AdamW:
    """
    Create AdamW optimizer from config.

    Args:
        model: PyTorch model (nn.Module)
        config: Config dict with 'optimizer' section containing:
                - lr: learning rate
                - weight_decay: L2 penalty
                - betas: tuple of (beta1, beta2)

    Returns:
        Configured AdamW optimizer
    """
    opt_config = config['optimizer']
    return AdamW(
        model.parameters(),
        lr=opt_config['lr'],
        weight_decay=opt_config['weight_decay'],
        betas=tuple(opt_config['betas']),
    )


def create_scheduler(optimizer: AdamW, config: Dict[str, Any]) -> LambdaLR:
    """
    Create cosine annealing LR scheduler with linear warmup.

    Schedule:
        - Steps 0 to warmup_steps: linear warmup from 0 to lr
        - Steps warmup_steps to max_steps: cosine decay from lr to min_lr
        - Steps > max_steps: constant min_lr

    Args:
        optimizer: The optimizer to schedule
        config: Config dict with 'scheduler' and 'optimizer' sections

    Returns:
        LambdaLR scheduler that implements warmup + cosine decay
    """
    sched_config = config['scheduler']
    warmup_steps = sched_config['warmup_steps']
    max_steps = sched_config['max_steps']
    min_lr = sched_config['min_lr']
    base_lr = config['optimizer']['lr']

    def lr_lambda(step: int) -> float:
        """Compute LR multiplier for given step."""
        # Warmup phase: linear increase
        if step < warmup_steps:
            return step / warmup_steps

        # After max_steps: constant min_lr
        if step >= max_steps:
            return min_lr / base_lr

        # Cosine decay phase
        progress = (step - warmup_steps) / (max_steps - warmup_steps)
        cosine_decay = 0.5 * (1 + math.cos(math.pi * progress))
        target_lr = min_lr + (base_lr - min_lr) * cosine_decay
        return target_lr / base_lr

    return LambdaLR(optimizer, lr_lambda)


def get_lr(optimizer: AdamW) -> float:
    """Get current learning rate from optimizer."""
    return optimizer.param_groups[0]['lr']
