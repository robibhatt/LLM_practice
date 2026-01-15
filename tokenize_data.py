#!/usr/bin/env python3
"""
Tokenization utilities for transformer practice.

Usage:
    python tokenize_data.py input.txt output.bin

This creates:
    - output.bin: uint16 tokens (memmap-able)
    - output.json: metadata (vocab_size, num_tokens, etc.)
"""
import argparse
import json
import os
import numpy as np
from transformers import GPT2TokenizerFast


def get_tokenizer():
    """Get the standard GPT2 tokenizer."""
    return GPT2TokenizerFast.from_pretrained("gpt2")


def tokenize_file(input_path: str, output_path: str, chunk_size: int = 10000) -> None:
    """
    Tokenize a text file and save as binary + metadata.

    Uses chunked processing to handle large files without loading into memory.

    Args:
        input_path: Path to input .txt file
        output_path: Path for output .bin file (metadata saved as .json sidecar)
        chunk_size: Number of lines to process at once (default 10000)
    """
    import struct

    tokenizer = get_tokenizer()
    file_size = os.path.getsize(input_path)
    total_tokens = 0
    bytes_read = 0
    chunk_num = 0

    with open(input_path, "r", encoding="utf-8") as f_in, \
         open(output_path, "wb") as f_out:

        lines = []
        for line in f_in:
            bytes_read += len(line.encode("utf-8"))
            lines.append(line)

            if len(lines) >= chunk_size:
                # Tokenize chunk
                text = "".join(lines)
                tokens = tokenizer.encode(text)
                total_tokens += len(tokens)

                # Write as uint16 binary
                f_out.write(struct.pack(f"{len(tokens)}H", *tokens))

                # Progress
                chunk_num += 1
                if chunk_num % 10 == 0:
                    pct = 100 * bytes_read / file_size
                    print(f"Progress: {pct:.1f}% ({total_tokens:,} tokens)")

                lines = []

        # Handle remaining lines
        if lines:
            text = "".join(lines)
            tokens = tokenizer.encode(text)
            total_tokens += len(tokens)
            f_out.write(struct.pack(f"{len(tokens)}H", *tokens))

    # Save metadata
    meta_path = output_path.replace(".bin", ".json")
    metadata = {
        "vocab_size": tokenizer.vocab_size,
        "num_tokens": total_tokens,
        "input_file": os.path.basename(input_path),
        "dtype": "uint16",
    }
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"Tokenized {total_tokens:,} tokens -> {output_path}")


def load_tokens(path: str) -> np.memmap:
    """
    Load tokenized data as a memory-mapped array.

    Args:
        path: Path to .bin file

    Returns:
        np.memmap of uint16 tokens
    """
    return np.memmap(path, dtype=np.uint16, mode="r")


def load_metadata(path: str) -> dict:
    """
    Load metadata for a tokenized file.

    Args:
        path: Path to .bin file (will look for .json sidecar)

    Returns:
        dict with vocab_size, num_tokens, etc.
    """
    meta_path = path.replace(".bin", ".json")
    with open(meta_path, "r") as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser(description="Tokenize text files with GPT2 tokenizer")
    parser.add_argument("input", help="Input text file")
    parser.add_argument("output", help="Output .bin file")
    args = parser.parse_args()

    tokenize_file(args.input, args.output)


if __name__ == "__main__":
    main()
