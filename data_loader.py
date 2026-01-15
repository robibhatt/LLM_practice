"""
Data loading utilities for transformer training.

Uses tokenize_data.py for loading tokenized data.

Usage:
    from data_loader import create_data_loader

    config = load_config('config.yaml')
    data_loader = create_data_loader(config)
    x, y = data_loader.get_batch()
"""
import numpy as np
import torch
from typing import Dict, Any, Tuple

from tokenize_data import load_tokens


class DataLoader:
    """
    Simple data loader for language model training.

    Generates batches of (x, y) pairs where y is x shifted by 1 token.
    Uses random sampling from the token stream.

    Attributes:
        tokens: np.memmap of uint16 tokens
        batch_size: number of sequences per batch
        context_length: length of each sequence
        device: torch device for tensors
    """

    def __init__(
        self,
        tokens: np.memmap,
        batch_size: int,
        context_length: int,
        device: str = "cpu",
    ):
        """
        Initialize data loader.

        Args:
            tokens: Memory-mapped token array
            batch_size: Batch size
            context_length: Sequence length (block_size)
            device: Target device for tensors
        """
        self.tokens = tokens
        self.batch_size = batch_size
        self.context_length = context_length
        self.device = device

        # Validate we have enough tokens
        min_tokens = context_length + 1
        if len(tokens) < min_tokens:
            raise ValueError(
                f"Not enough tokens ({len(tokens)}) for context_length ({context_length})"
            )

    def get_batch(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get a random batch of (input, target) pairs.

        Returns:
            x: Input tensor of shape (batch_size, context_length)
            y: Target tensor of shape (batch_size, context_length), shifted by 1
        """
        # Random start indices (ensure we don't overflow)
        max_start = len(self.tokens) - self.context_length - 1
        indices = np.random.randint(0, max_start, size=self.batch_size)

        # Build batches
        x_list = []
        y_list = []
        for i in indices:
            x_list.append(self.tokens[i : i + self.context_length])
            y_list.append(self.tokens[i + 1 : i + 1 + self.context_length])

        # Convert to tensors
        x = torch.tensor(np.stack(x_list), dtype=torch.long, device=self.device)
        y = torch.tensor(np.stack(y_list), dtype=torch.long, device=self.device)

        return x, y

    @property
    def vocab_size(self) -> int:
        """Get vocabulary size (useful for model initialization)."""
        return 50257


def create_data_loader(config: Dict[str, Any]) -> DataLoader:
    """
    Create data loader from config.

    Args:
        config: Config dict with 'data' section containing:
                - data_path: path to .bin file
                - batch_size: batch size
                - context_length: sequence length

    Returns:
        Configured DataLoader instance
    """
    data_config = config['data']
    device = config.get('training', {}).get('device', 'cpu')

    tokens = load_tokens(data_config['data_path'])

    return DataLoader(
        tokens=tokens,
        batch_size=data_config['batch_size'],
        context_length=data_config['context_length'],
        device=device,
    )
