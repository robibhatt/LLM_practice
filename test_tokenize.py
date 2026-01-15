"""Minimal tests for tokenize.py - TDD approach."""
import os
import tempfile
import numpy as np
import pytest

from tokenize_data import get_tokenizer, tokenize_file, load_tokens, load_metadata


def test_roundtrip_encode_decode():
    """Encoding then decoding should return the original text."""
    tokenizer = get_tokenizer()
    original = "Hello, world! This is a test."
    tokens = tokenizer.encode(original)
    decoded = tokenizer.decode(tokens)
    assert decoded == original


def test_tokenize_file_and_load():
    """Tokenizing a file should produce loadable memmap tokens."""
    with tempfile.TemporaryDirectory() as tmpdir:
        # Create test input
        input_path = os.path.join(tmpdir, "test.txt")
        output_path = os.path.join(tmpdir, "test.bin")
        test_text = "Once upon a time, there was a small cat."

        with open(input_path, "w") as f:
            f.write(test_text)

        # Tokenize
        tokenize_file(input_path, output_path)

        # Load and verify
        tokens = load_tokens(output_path)
        assert isinstance(tokens, np.memmap)
        assert tokens.dtype == np.uint16

        # Verify content matches
        tokenizer = get_tokenizer()
        expected_tokens = tokenizer.encode(test_text)
        assert len(tokens) == len(expected_tokens)
        assert list(tokens) == expected_tokens


def test_metadata():
    """Metadata should contain vocab_size and num_tokens."""
    with tempfile.TemporaryDirectory() as tmpdir:
        input_path = os.path.join(tmpdir, "test.txt")
        output_path = os.path.join(tmpdir, "test.bin")
        test_text = "The quick brown fox jumps over the lazy dog."

        with open(input_path, "w") as f:
            f.write(test_text)

        tokenize_file(input_path, output_path)
        meta = load_metadata(output_path)

        assert "vocab_size" in meta
        assert meta["vocab_size"] == 50257  # GPT2 vocab size
        assert "num_tokens" in meta
        assert meta["num_tokens"] == len(get_tokenizer().encode(test_text))


def test_chunked_produces_correct_output():
    """Chunked processing should produce same tokens as direct tokenization."""
    with tempfile.TemporaryDirectory() as tmpdir:
        input_path = os.path.join(tmpdir, "test.txt")
        output_path = os.path.join(tmpdir, "test.bin")

        # Create multi-line test input
        lines = [
            "Once upon a time, there was a little girl.",
            "She lived in a small house by the forest.",
            "Every day she would play with her friends.",
            "One day, something magical happened.",
            "The end.",
        ]
        test_text = "\n".join(lines)

        with open(input_path, "w") as f:
            f.write(test_text)

        # Tokenize with small chunk size (2 lines per chunk)
        tokenize_file(input_path, output_path, chunk_size=2)

        # Load and verify against direct tokenization
        tokens = load_tokens(output_path)
        tokenizer = get_tokenizer()
        expected_tokens = tokenizer.encode(test_text)

        assert len(tokens) == len(expected_tokens)
        assert list(tokens) == expected_tokens
