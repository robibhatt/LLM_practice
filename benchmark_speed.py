"""
Simple speed benchmark for autoregressive transformer generation.
No KV cache - recomputes full sequence each step to show quadratic scaling.
"""
import argparse
import time

import torch

from model import Transformer, ModelConfig
from optimizer import load_config


def benchmark(model, k, n, batch_size, device):
    """Run autoregressive generation and track timing/memory."""
    model.eval()
    vocab_size = model.config.vocab_size
    max_seq_len = model.config.max_seq_len
    n = min(n, max_seq_len)

    # Start with k random tokens
    tokens = torch.randint(0, vocab_size, (batch_size, k), device=device)

    # Reset memory tracking
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

    print(f"\n{'SeqLen':>8} {'Step(ms)':>10} {'Total(s)':>10} {'Memory(MB)':>12}")
    print("-" * 44)

    total_time = 0.0

    try:
        with torch.no_grad():
            for seq_len in range(k, n):
                if device == "cuda":
                    torch.cuda.synchronize()
                start = time.perf_counter()

                # Forward pass (full sequence, no KV cache)
                logits = model(tokens)

                # Sample next token from last position
                next_logits = logits[:, -1, :]
                probs = torch.softmax(next_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)

                # Append to sequence
                tokens = torch.cat([tokens, next_token], dim=1)

                if device == "cuda":
                    torch.cuda.synchronize()
                step_time = (time.perf_counter() - start) * 1000  # ms
                total_time += step_time / 1000  # s

                # Memory tracking
                if device == "cuda":
                    mem_mb = torch.cuda.max_memory_allocated() / 1024 / 1024
                else:
                    mem_mb = 0.0

                # Print every step or every 10 steps if generating many
                if (n - k) <= 50 or (seq_len - k) % 10 == 0 or seq_len == n - 1:
                    print(f"{seq_len + 1:>8} {step_time:>10.2f} {total_time:>10.3f} {mem_mb:>12.1f}")

        print("-" * 44)
        print(f"Generated {n - k} tokens in {total_time:.3f}s")
        print(f"Average: {(total_time * 1000) / (n - k):.2f} ms/token")

    except torch.cuda.OutOfMemoryError:
        print(f"\n*** OOM at sequence length {tokens.shape[1]} ***")
        if device == "cuda":
            print(f"Peak memory before OOM: {torch.cuda.max_memory_allocated() / 1024 / 1024:.1f} MB")


def main():
    parser = argparse.ArgumentParser(description="Benchmark transformer generation speed")
    parser.add_argument("--k", type=int, default=10, help="Initial prompt length")
    parser.add_argument("--n", type=int, default=256, help="Target total tokens")
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size")
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--config", type=str, default="config.yaml", help="Config file path")
    args = parser.parse_args()

    # Load config and create model
    config = load_config(args.config)
    model_config = ModelConfig.from_dict(config["model"])

    print(f"Model: {model_config.d_model}d, {model_config.n_layers}L, {model_config.n_heads}H")
    print(f"Max seq len: {model_config.max_seq_len}")
    print(f"Benchmark: k={args.k} -> n={args.n}, batch_size={args.batch_size}, device={args.device}")

    model = Transformer(model_config).to(args.device)

    # Count params
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n_params / 1e6:.2f}M")

    benchmark(model, args.k, args.n, args.batch_size, args.device)


if __name__ == "__main__":
    main()
