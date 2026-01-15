"""
Main training script for transformer models.

Usage:
    from train import train
    from my_model import MyTransformer

    model = MyTransformer(vocab_size=50257, ...)
    result = train(model, config_path='config.yaml')
"""
import argparse
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from optimizer import load_config, create_optimizer, create_scheduler, get_lr
from data_loader import create_data_loader


def train(
    model: nn.Module,
    config_path: str = "config.yaml",
    verbose: bool = True,
) -> dict:
    """
    Train a language model.

    Args:
        model: PyTorch model with forward(x) -> logits
               Expected shapes:
               - Input x: (batch_size, context_length) of token IDs
               - Output logits: (batch_size, context_length, vocab_size)
        config_path: Path to config.yaml
        verbose: Print training progress

    Returns:
        dict with training statistics:
        - 'final_loss': last training loss
        - 'losses': list of all logged losses
        - 'steps': total training steps completed
    """
    # Load configuration
    config = load_config(config_path)

    # Setup device
    device = config.get('training', {}).get('device', 'cuda')
    if device == 'cuda' and not torch.cuda.is_available():
        device = 'cpu'
        if verbose:
            print("CUDA not available, falling back to CPU")

    model = model.to(device)

    # Create optimizer and scheduler
    optimizer = create_optimizer(model, config)
    scheduler = create_scheduler(optimizer, config)

    # Create data loader (override device if we fell back to CPU)
    if device == 'cpu' and config.get('training', {}).get('device') == 'cuda':
        config['training']['device'] = 'cpu'
    data_loader = create_data_loader(config)

    # Training parameters
    max_steps = config['scheduler']['max_steps']
    log_interval = config.get('training', {}).get('log_interval', 10)

    # Training loop
    losses = []
    model.train()

    if verbose:
        print(f"Starting training for {max_steps} steps...")
        print(f"  Batch size: {config['data']['batch_size']}")
        print(f"  Context length: {config['data']['context_length']}")
        print(f"  Device: {device}")

    start_time = time.time()

    for step in range(max_steps):
        # Get batch
        x, y = data_loader.get_batch()

        # Forward pass
        logits = model(x)

        # Compute loss (cross-entropy)
        # Reshape: (B, T, V) -> (B*T, V) and (B, T) -> (B*T)
        loss = F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            y.view(-1),
        )

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

        # Logging
        loss_value = loss.item()
        losses.append(loss_value)

        if verbose and step % log_interval == 0:
            elapsed = time.time() - start_time
            lr = get_lr(optimizer)
            print(f"Step {step:5d} | Loss: {loss_value:.4f} | LR: {lr:.2e} | Time: {elapsed:.1f}s")

    if verbose:
        total_time = time.time() - start_time
        print(f"\nTraining complete!")
        print(f"  Total time: {total_time:.1f}s")
        print(f"  Final loss: {losses[-1]:.4f}")
        print(f"  Steps/sec: {max_steps / total_time:.1f}")

    return {
        'final_loss': losses[-1],
        'losses': losses,
        'steps': max_steps,
    }


def main():
    """Command-line interface for training."""
    parser = argparse.ArgumentParser(description="Train a transformer model")
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to config.yaml",
    )
    args = parser.parse_args()

    print("To train, import your model and call train(model, config_path)")
    print("Example:")
    print("  from train import train")
    print("  from my_model import MyTransformer")
    print("  model = MyTransformer(vocab_size=50257, ...)")
    print("  train(model, 'config.yaml')")


if __name__ == "__main__":
    main()
