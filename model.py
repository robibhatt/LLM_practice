"""
Modular Transformer implementation with SwiGLU, RoPE, and RMSNorm.

Designed for easy extension with:
- KV cache (interface ready, pass kv_cache=None by default)
- Grouped Query Attention (set n_kv_heads < n_heads in config)
- Mixture of Experts (replace SwiGLU with MoE module)

Usage:
    from model import Transformer
    from optimizer import load_config

    config = load_config('config.yaml')
    model = Transformer(config['model'])
    logits = model(input_ids)  # (B, T) -> (B, T, vocab_size)
"""
from dataclasses import dataclass
from typing import Optional, Tuple, List

import torch
import torch.nn as nn
import torch.nn.functional as F

from layers import RMSNorm, SwiGLU


@dataclass
class ModelConfig:
    """Configuration for the Transformer model."""
    vocab_size: int = 50257
    d_model: int = 512
    n_heads: int = 8
    n_kv_heads: int = 8  # For GQA: set < n_heads
    n_layers: int = 6
    max_seq_len: int = 256
    dropout: float = 0.1
    ffn_hidden_mult: float = 2.67
    rope_theta: float = 10000.0

    @classmethod
    def from_dict(cls, d: dict) -> "ModelConfig":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


class RotaryEmbedding(nn.Module):
    """
    Rotary Position Embedding (RoPE).

    Precomputes complex exponentials for position encoding.
    Supports dynamic sequence lengths up to max_seq_len.
    """

    def __init__(self, dim: int, max_seq_len: int, theta: float = 10000.0):
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.theta = theta

        # Precompute frequency bands
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        # Precompute cos/sin for all positions
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int):
        """Build cos/sin cache for given sequence length."""
        t = torch.arange(seq_len, device=self.inv_freq.device)
        freqs = torch.outer(t, self.inv_freq)  # (T, D/2)
        # Create complex representation as (cos, sin) pairs
        cos = freqs.cos()  # (T, D/2)
        sin = freqs.sin()  # (T, D/2)
        self.register_buffer("cos_cached", cos, persistent=False)
        self.register_buffer("sin_cached", sin, persistent=False)

    def forward(self, seq_len: int, start_pos: int = 0) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get cos/sin embeddings for positions [start_pos, start_pos + seq_len).

        Args:
            seq_len: Number of positions to return
            start_pos: Starting position (for KV cache inference)

        Returns:
            (cos, sin): Each of shape (seq_len, D/2)
        """
        if start_pos + seq_len > self.max_seq_len:
            # Extend cache if needed (shouldn't happen in normal use)
            self._build_cache(start_pos + seq_len)

        return (
            self.cos_cached[start_pos:start_pos + seq_len],
            self.sin_cached[start_pos:start_pos + seq_len],
        )


def apply_rotary_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Apply rotary position embeddings to query and key tensors.

    Args:
        q: Query tensor (B, n_heads, T, head_dim)
        k: Key tensor (B, n_kv_heads, T, head_dim)
        cos: Cosine embeddings (T, head_dim/2) or (1, 1, T, head_dim/2)
        sin: Sine embeddings (T, head_dim/2) or (1, 1, T, head_dim/2)

    Returns:
        (q_rotated, k_rotated): Rotated tensors with same shapes as input
    """
    # Reshape cos/sin for broadcasting: (T, D/2) -> (1, 1, T, D/2)
    if cos.dim() == 2:
        cos = cos.unsqueeze(0).unsqueeze(0)
        sin = sin.unsqueeze(0).unsqueeze(0)

    def rotate_half(x):
        """Rotate pairs of dimensions."""
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2 :]
        return torch.cat([-x2, x1], dim=-1)

    # Expand cos/sin to match head_dim (duplicate for pairs)
    cos = torch.cat([cos, cos], dim=-1)
    sin = torch.cat([sin, sin], dim=-1)

    q_rot = q * cos + rotate_half(q) * sin
    k_rot = k * cos + rotate_half(k) * sin

    return q_rot, k_rot


class Attention(nn.Module):
    """
    Multi-Head Attention with support for Grouped Query Attention (GQA).

    Standard MHA: n_kv_heads == n_heads
    GQA: n_kv_heads < n_heads (key/value heads are shared across query heads)
    MQA: n_kv_heads == 1 (single key/value head)

    KV Cache Interface:
        - kv_cache=None: Training mode, compute full attention
        - kv_cache=(k_cache, v_cache): Inference mode, append to cache
        - Returns: (output, new_kv_cache) where new_kv_cache can be passed to next call
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        dropout: float = 0.0,
    ):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        assert n_heads % n_kv_heads == 0, "n_heads must be divisible by n_kv_heads"

        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        self.n_rep = n_heads // n_kv_heads  # How many times to repeat KV heads

        # Query projection (full heads)
        self.w_q = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        # Key/Value projections (potentially fewer heads for GQA)
        self.w_k = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.w_v = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        # Output projection
        self.w_o = nn.Linear(n_heads * self.head_dim, d_model, bias=False)

        self.dropout = nn.Dropout(dropout)
        self.attn_dropout = dropout

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """
        Forward pass with optional KV cache.

        Args:
            x: Input tensor (B, T, D)
            cos: Cosine RoPE embeddings (T, head_dim/2)
            sin: Sine RoPE embeddings (T, head_dim/2)
            mask: Attention mask (T, T) or (B, T, T), True = masked
            kv_cache: Optional (k_cache, v_cache) from previous step

        Returns:
            output: (B, T, D)
            new_kv_cache: Updated (k_cache, v_cache) for next step (None until implemented)
        """
        B, T, _ = x.shape

        # Project to Q, K, V
        q = self.w_q(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.w_k(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.w_v(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        # q: (B, n_heads, T, head_dim)
        # k, v: (B, n_kv_heads, T, head_dim)

        # Apply RoPE to Q and K
        q, k = apply_rotary_emb(q, k, cos, sin)

        # ====================================================================
        # TODO: Implement KV Cache
        # ====================================================================
        # When kv_cache is not None, it contains (k_cache, v_cache) from
        # previous forward passes. You need to:
        #
        # 1. Extract cached keys/values:
        #    k_cache, v_cache = kv_cache
        #
        # 2. Concatenate cached keys/values with new keys/values along seq dim:
        #    k = torch.cat([k_cache, k], dim=2)
        #    v = torch.cat([v_cache, v], dim=2)
        #
        # 3. Create new_kv_cache to return (BEFORE GQA repeat_interleave!):
        #    new_kv_cache = (k, v)
        #
        # 4. Consider: what happens to the attention mask during cached inference?
        #    Hint: during generation, we only attend to previous + current tokens
        #
        # Current shapes after projection:
        #   k, v: (B, n_kv_heads, T, head_dim) where T is current sequence length
        #
        # After concatenation with cache:
        #   k, v: (B, n_kv_heads, T_total, head_dim) where T_total = cached + new
        #
        # For now, kv_cache is ignored and we return None
        # ====================================================================
        new_kv_cache = None  # TODO: Replace with actual cache

        # Repeat KV heads if using GQA (Grouped Query Attention)
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)
        # Now k, v: (B, n_heads, T_kv, head_dim)

        # Compute attention using PyTorch's optimized implementation
        if mask is not None:
            # Convert boolean mask to attention bias
            # mask=True means "don't attend", so we set those to -inf
            attn_mask = mask.float().masked_fill(mask, float("-inf"))
            if attn_mask.dim() == 2:
                attn_mask = attn_mask.unsqueeze(0).unsqueeze(0)
        else:
            attn_mask = None

        # Use scaled dot product attention (PyTorch 2.0+)
        # Handles Flash Attention automatically when available
        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=self.attn_dropout if self.training else 0.0,
            is_causal=False if mask is not None else True,
        )
        # out: (B, n_heads, T, head_dim)

        # Reshape and project output
        out = out.transpose(1, 2).contiguous().view(B, T, self.d_model)
        out = self.w_o(out)
        out = self.dropout(out)

        return out, new_kv_cache


class TransformerBlock(nn.Module):
    """
    Pre-norm Transformer block.

    Architecture: x -> norm -> attn -> residual -> norm -> ffn -> residual

    KV cache is passed through for inference optimization.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.attn_norm = RMSNorm(config.d_model)
        self.attn = Attention(
            d_model=config.d_model,
            n_heads=config.n_heads,
            n_kv_heads=config.n_kv_heads,
            dropout=config.dropout,
        )
        self.ffn_norm = RMSNorm(config.d_model)
        self.ffn = SwiGLU(
            d_model=config.d_model,
            hidden_dim=int(config.d_model * config.ffn_hidden_mult),
            dropout=config.dropout,
        )

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """
        Forward pass with optional KV cache.

        Args:
            x: Input tensor (B, T, D)
            cos, sin: RoPE embeddings
            mask: Attention mask
            kv_cache: Optional KV cache from previous step

        Returns:
            output: (B, T, D)
            new_kv_cache: Updated KV cache
        """
        # Attention with residual
        h, new_kv_cache = self.attn(self.attn_norm(x), cos, sin, mask, kv_cache)
        x = x + h

        # FFN with residual
        x = x + self.ffn(self.ffn_norm(x))

        return x, new_kv_cache


class Transformer(nn.Module):
    """
    Full Transformer language model.

    Architecture:
        - Token embedding
        - N x TransformerBlock (with RoPE, SwiGLU)
        - Final RMSNorm
        - Output projection (tied with embeddings)

    KV Cache:
        For inference, pass kv_cache as a list of (k, v) tuples per layer.
        Returns updated cache for autoregressive generation.
    """

    def __init__(self, config: ModelConfig | dict):
        super().__init__()

        # Handle dict config from YAML
        if isinstance(config, dict):
            config = ModelConfig.from_dict(config)

        self.config = config

        # Token embedding
        self.embed = nn.Embedding(config.vocab_size, config.d_model)

        # Rotary embeddings
        self.rope = RotaryEmbedding(
            dim=config.d_model // config.n_heads,
            max_seq_len=config.max_seq_len,
            theta=config.rope_theta,
        )

        # Transformer blocks
        self.layers = nn.ModuleList([
            TransformerBlock(config) for _ in range(config.n_layers)
        ])

        # Final normalization
        self.norm = RMSNorm(config.d_model)

        # Output projection (tied with embeddings)
        self.output = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.output.weight = self.embed.weight  # Weight tying

        # Dropout
        self.dropout = nn.Dropout(config.dropout)

        # Initialize weights
        self._init_weights()

        # Precompute causal mask
        self.register_buffer(
            "causal_mask",
            torch.triu(torch.ones(config.max_seq_len, config.max_seq_len), diagonal=1).bool(),
            persistent=False,
        )

    def _init_weights(self):
        """Initialize weights with scaled normal distribution."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    torch.nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
    ) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input token IDs (B, T)
            kv_cache: Optional list of (k, v) tuples per layer for inference
                      (currently ignored - implement in forward_with_cache)

        Returns:
            logits: Output logits (B, T, vocab_size)
        """
        B, T = x.shape

        # ====================================================================
        # TODO: Handle KV Cache at model level
        # ====================================================================
        # When implementing KV cache for inference, you'll need to:
        #
        # 1. Compute start_pos from existing cache length:
        #    start_pos = 0
        #    if kv_cache is not None and kv_cache[0] is not None:
        #        start_pos = kv_cache[0][0].shape[2]  # cached sequence length
        #
        # 2. Pass start_pos to RoPE so positions are correct:
        #    cos, sin = self.rope(T, start_pos)
        #
        # 3. Handle masking: during cached inference, you may not need the
        #    full causal mask since you're only processing new tokens
        #
        # 4. Aggregate new caches from each layer into a list
        #
        # For now, kv_cache is ignored. Implement full cache handling in
        # forward_with_cache() method.
        # ====================================================================

        # Token embeddings
        h = self.embed(x)
        h = self.dropout(h)

        # Get RoPE embeddings (always starting from position 0 for training)
        cos, sin = self.rope(T, start_pos=0)

        # Causal mask for training
        mask = self.causal_mask[:T, :T]

        # Forward through transformer blocks
        for layer in self.layers:
            h, _ = layer(h, cos, sin, mask, kv_cache=None)

        # Final norm and output projection
        h = self.norm(h)
        logits = self.output(h)

        return logits

    def forward_with_cache(
        self,
        x: torch.Tensor,
        kv_cache: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
    ) -> Tuple[torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor]]]:
        """
        TODO: Implement this method for inference with KV cache.

        Forward pass that returns both logits and updated KV cache.
        Use this method for autoregressive inference.

        Args:
            x: Input token IDs (B, T)
            kv_cache: Optional list of (k, v) tuples per layer
                      - None for first call (prefill with prompt)
                      - Previous return value for subsequent calls

        Returns:
            logits: Output logits (B, T, vocab_size)
            new_kv_cache: Updated KV cache for next step

        Implementation steps:
            1. Compute start_pos from cache (0 if None, else cache[0][0].shape[2])
            2. Embed tokens and apply dropout
            3. Get RoPE embeddings with correct start_pos
            4. Handle mask: None for cached inference (let SDPA use is_causal),
               or causal_mask[:T, :T] for prefill
            5. Forward through each layer, passing and collecting kv_cache
            6. Apply final norm and output projection
            7. Return (logits, new_kv_cache)
        """
        raise NotImplementedError(
            "KV cache not implemented yet!\n"
            "Implement this method to enable efficient autoregressive generation.\n"
            "See TODO comments in Attention.forward() for cache handling details."
        )

    @torch.no_grad()
    def generate(
        self,
        prompt: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
    ) -> torch.Tensor:
        """
        TODO: Implement autoregressive generation with KV cache.

        Generate tokens autoregressively using the KV cache for efficiency.

        Args:
            prompt: Starting token IDs (B, T)
            max_new_tokens: Number of tokens to generate
            temperature: Sampling temperature (1.0 = no change, <1 = sharper, >1 = softer)
            top_k: If set, only sample from top k tokens

        Returns:
            generated: Full sequence including prompt (B, T + max_new_tokens)

        Implementation steps:
            1. Set model to eval mode
            2. Initialize: tokens = prompt, kv_cache = None
            3. Loop for max_new_tokens iterations:
               a. If kv_cache exists, only pass last token: x = tokens[:, -1:]
                  Otherwise pass full sequence: x = tokens
               b. Call forward_with_cache(x, kv_cache) -> (logits, kv_cache)
               c. Get logits for last position: logits[:, -1, :]
               d. Apply temperature scaling
               e. Optional: apply top-k filtering
               f. Sample next token from softmax distribution
               g. Append to tokens
               h. Break if reached max_seq_len
            4. Return tokens
        """
        raise NotImplementedError(
            "Generation requires KV cache!\n"
            "Implement forward_with_cache() first, then implement this method.\n"
            "See the docstring above for implementation steps."
        )
