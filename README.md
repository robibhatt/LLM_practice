# Tokenization Utilities

GPT2 tokenization for transformer practice. Handles large files with chunked processing.

## Quick Start

```bash
# Tokenize a text file
python tokenize_data.py input.txt output.bin
```

This creates:
- `output.bin` - uint16 tokens (memmap-able)
- `output.json` - metadata (vocab_size, num_tokens)

## Python API

```python
from tokenize_data import load_tokens, load_metadata, get_tokenizer

# Load tokenized data
tokens = load_tokens('train.bin')      # np.memmap, efficient for large files
meta = load_metadata('train.bin')      # {'vocab_size': 50257, 'num_tokens': ...}

# Get tokenizer for encoding/decoding
tokenizer = get_tokenizer()
text = tokenizer.decode(tokens[:100].tolist())
new_tokens = tokenizer.encode("Hello world")
```

## Tokenizer Stats

| Property | Value |
|----------|-------|
| Tokenizer | GPT2 (HuggingFace) |
| Vocab size | 50257 |
| Token dtype | uint16 |
| Special tokens | `<\|endoftext\|>` (id: 50256) |

## Example: TinyStories

```bash
python tokenize_data.py data/TinyStories/TinyStoriesV2-GPT4-valid.txt data/TinyStories/val.bin
python tokenize_data.py data/TinyStories/TinyStoriesV2-GPT4-train.txt data/TinyStories/train.bin
```

Then in your training code:

```python
from tokenize_data import load_tokens, load_metadata, get_tokenizer
import numpy as np

# Load data - returns np.memmap (data stays on disk, loaded on-demand)
train_tokens = load_tokens('data/TinyStories/train.bin')
val_tokens = load_tokens('data/TinyStories/val.bin')
meta = load_metadata('data/TinyStories/train.bin')

vocab_size = meta['vocab_size']  # 50257
print(f"Training tokens: {len(train_tokens):,}")
```

## Using Tokenized Data in Training

```python
import torch
from tokenize_data import load_tokens, load_metadata, get_tokenizer

# Load tokens (memmap - no RAM used until accessed)
tokens = load_tokens('data/TinyStories/train.bin')
meta = load_metadata('data/TinyStories/train.bin')

# Training hyperparameters
block_size = 256  # context length
batch_size = 32
vocab_size = meta['vocab_size']

# Get a batch
def get_batch(tokens, batch_size, block_size):
    ix = torch.randint(len(tokens) - block_size, (batch_size,))
    x = torch.stack([torch.from_numpy(tokens[i:i+block_size].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(tokens[i+1:i+1+block_size].astype(np.int64)) for i in ix])
    return x, y

# Example batch
x, y = get_batch(tokens, batch_size, block_size)
print(f"Input shape: {x.shape}")   # [32, 256]
print(f"Target shape: {y.shape}")  # [32, 256]

# Decode a sample to verify
tokenizer = get_tokenizer()
print(tokenizer.decode(x[0].tolist()))
```
