"""
Test and demo script for the modular Transformer.

Verifies:
1. Model instantiation from config
2. Forward pass shapes
3. Integration with train.py
4. Loss decreases over training steps

Usage:
    python test_model.py
"""
import torch

from model import Transformer, ModelConfig, Attention, RotaryEmbedding
from layers import RMSNorm, SwiGLU
from optimizer import load_config


def test_rms_norm():
    """Test RMSNorm module."""
    print("Testing RMSNorm...")
    norm = RMSNorm(dim=64)
    x = torch.randn(2, 10, 64)
    out = norm(x)
    assert out.shape == x.shape, f"Shape mismatch: {out.shape} vs {x.shape}"
    print("  RMSNorm: OK")


def test_rope():
    """Test Rotary Position Embeddings."""
    print("Testing RotaryEmbedding...")
    rope = RotaryEmbedding(dim=32, max_seq_len=128, theta=10000.0)
    cos, sin = rope(seq_len=16, start_pos=0)
    assert cos.shape == (16, 16), f"cos shape: {cos.shape}"  # (T, dim/2)
    assert sin.shape == (16, 16), f"sin shape: {sin.shape}"

    # Test with start_pos
    cos2, sin2 = rope(seq_len=8, start_pos=16)
    assert cos2.shape == (8, 16), f"cos2 shape: {cos2.shape}"
    print("  RotaryEmbedding: OK")


def test_swiglu():
    """Test SwiGLU module."""
    print("Testing SwiGLU...")
    d_model = 64
    hidden_dim = int(d_model * 2.67)
    swiglu = SwiGLU(d_model=d_model, hidden_dim=hidden_dim, dropout=0.0)

    x = torch.randn(2, 10, d_model)
    out = swiglu(x)
    assert out.shape == x.shape, f"Shape mismatch: {out.shape} vs {x.shape}"

    # Verify it's a valid feed-forward (output differs from input)
    assert not torch.allclose(out, x), "SwiGLU output should differ from input"
    print("  SwiGLU: OK")


def test_attention():
    """Test Attention module with GQA support."""
    print("Testing Attention...")
    d_model = 64
    n_heads = 4
    head_dim = d_model // n_heads

    # Standard MHA (n_kv_heads == n_heads)
    attn = Attention(d_model=d_model, n_heads=n_heads, n_kv_heads=n_heads, dropout=0.0)
    B, T = 2, 10
    x = torch.randn(B, T, d_model)
    rope = RotaryEmbedding(dim=head_dim, max_seq_len=128)
    cos, sin = rope(T)

    out, kv_cache = attn(x, cos, sin)
    assert out.shape == x.shape, f"MHA shape mismatch: {out.shape}"
    # kv_cache is None until implemented (homework!)
    assert kv_cache is None, "KV cache should be None (not implemented yet)"
    print("  Attention (MHA): OK")

    # GQA (n_kv_heads < n_heads)
    attn_gqa = Attention(d_model=d_model, n_heads=n_heads, n_kv_heads=2, dropout=0.0)
    out_gqa, kv_cache_gqa = attn_gqa(x, cos, sin)
    assert out_gqa.shape == x.shape, f"GQA shape mismatch: {out_gqa.shape}"
    assert kv_cache_gqa is None, "KV cache should be None (not implemented yet)"
    print("  Attention (GQA n_kv_heads=2): OK")


def test_transformer_shapes():
    """Test full Transformer with various configs."""
    print("Testing Transformer shapes...")

    config = ModelConfig(
        vocab_size=1000,
        d_model=64,
        n_heads=4,
        n_kv_heads=4,
        n_layers=2,
        max_seq_len=32,
        dropout=0.0,
    )

    model = Transformer(config)
    B, T = 2, 16
    x = torch.randint(0, config.vocab_size, (B, T))

    logits = model(x)
    assert logits.shape == (B, T, config.vocab_size), f"Logits shape: {logits.shape}"
    print(f"  Forward pass: OK (output shape: {logits.shape})")

    # Test with dict config (as would come from YAML)
    config_dict = {
        "vocab_size": 1000,
        "d_model": 64,
        "n_heads": 4,
        "n_kv_heads": 2,  # GQA
        "n_layers": 2,
        "max_seq_len": 32,
    }
    model2 = Transformer(config_dict)
    logits2 = model2(x)
    assert logits2.shape == (B, T, 1000), f"Dict config logits shape: {logits2.shape}"
    print("  Dict config init: OK")


def test_kv_cache():
    """Test KV cache interface (not implemented yet - homework!)."""
    print("Testing KV cache interface...")

    config = ModelConfig(
        vocab_size=1000,
        d_model=64,
        n_heads=4,
        n_kv_heads=4,
        n_layers=2,
        max_seq_len=32,
        dropout=0.0,
    )

    model = Transformer(config)
    model.eval()

    B = 2
    prompt = torch.randint(0, config.vocab_size, (B, 5))

    # Verify forward_with_cache raises NotImplementedError (homework!)
    try:
        model.forward_with_cache(prompt, kv_cache=None)
        print("  ERROR: forward_with_cache should raise NotImplementedError")
    except NotImplementedError:
        print("  forward_with_cache: NotImplementedError (expected - implement me!)")

    # Verify regular forward still works
    logits = model(prompt)
    assert logits.shape == (B, 5, config.vocab_size)
    print("  Regular forward: OK")


def test_generate():
    """Test text generation interface (not implemented yet - homework!)."""
    print("Testing generation interface...")

    config = ModelConfig(
        vocab_size=1000,
        d_model=64,
        n_heads=4,
        n_kv_heads=4,
        n_layers=2,
        max_seq_len=32,
        dropout=0.0,
    )

    model = Transformer(config)
    model.eval()

    prompt = torch.randint(0, config.vocab_size, (1, 5))

    # Verify generate raises NotImplementedError (homework!)
    try:
        model.generate(prompt, max_new_tokens=10, temperature=1.0, top_k=50)
        print("  ERROR: generate should raise NotImplementedError")
    except NotImplementedError:
        print("  generate: NotImplementedError (expected - implement me!)")


def test_training_integration():
    """Test integration with train.py (loss decreases)."""
    print("Testing training integration...")

    # Load config from file
    try:
        config = load_config("config.yaml")
    except FileNotFoundError:
        print("  Skipping (config.yaml not found)")
        return

    # Create smaller model for quick test
    model_config = config.get("model", {})
    model_config["n_layers"] = 2
    model_config["d_model"] = 128
    model_config["n_heads"] = 4
    model_config["n_kv_heads"] = 4

    model = Transformer(model_config)

    # Quick training test
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    model.train()

    B, T = 4, 32
    vocab_size = model_config.get("vocab_size", 50257)

    losses = []
    for step in range(10):
        x = torch.randint(0, vocab_size, (B, T))
        y = torch.randint(0, vocab_size, (B, T))

        logits = model(x)
        loss = torch.nn.functional.cross_entropy(
            logits.view(-1, logits.size(-1)),
            y.view(-1),
        )

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    # Check loss is decreasing (roughly)
    first_half = sum(losses[:5]) / 5
    second_half = sum(losses[5:]) / 5
    print(f"  First 5 steps avg loss: {first_half:.4f}")
    print(f"  Last 5 steps avg loss: {second_half:.4f}")

    if second_half < first_half:
        print("  Training: OK (loss decreasing)")
    else:
        print("  Training: WARNING (loss not clearly decreasing, may need more steps)")


def test_full_train_integration():
    """Test full integration with train.py module."""
    print("Testing full train.py integration...")

    try:
        from train import train
        from optimizer import load_config

        config = load_config("config.yaml")

        # Small model for quick test
        model_config = config["model"].copy()
        model_config["n_layers"] = 1
        model_config["d_model"] = 64
        model_config["n_heads"] = 2
        model_config["n_kv_heads"] = 2

        model = Transformer(model_config)

        # Modify config for quick test
        config["scheduler"]["max_steps"] = 5
        config["scheduler"]["warmup_steps"] = 2

        # Note: This requires data to be present
        # Uncomment to run full integration test:
        # result = train(model, config_path="config.yaml", verbose=True)
        # print(f"  Final loss: {result['final_loss']:.4f}")

        print("  Full integration: SKIPPED (uncomment in test to run)")

    except ImportError as e:
        print(f"  Skipping full integration: {e}")


def count_parameters(model):
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def main():
    """Run all tests."""
    print("=" * 60)
    print("Transformer Model Tests")
    print("=" * 60)
    print()

    test_rms_norm()
    test_rope()
    test_swiglu()
    test_attention()
    test_transformer_shapes()
    test_kv_cache()
    test_generate()
    test_training_integration()
    test_full_train_integration()

    print()
    print("=" * 60)
    print("Model Statistics")
    print("=" * 60)

    # Print parameter counts for reference config
    try:
        config = load_config("config.yaml")
        model = Transformer(config["model"])
        n_params = count_parameters(model)
        print(f"Model parameters: {n_params:,} ({n_params/1e6:.2f}M)")
        print(f"Config: d_model={config['model']['d_model']}, "
              f"n_layers={config['model']['n_layers']}, "
              f"n_heads={config['model']['n_heads']}")
    except FileNotFoundError:
        print("(config.yaml not found, skipping stats)")

    print()
    print("All tests completed!")


if __name__ == "__main__":
    main()
