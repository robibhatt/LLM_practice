"""
Mixture of Experts (MoE) module with token-choice top-k routing.

This module is designed to replace SwiGLU in TransformerBlock.
Each token independently selects its top-k experts via a learned router.

Usage:
    from moe import MoE, MoEConfig

    moe_config = MoEConfig(
        d_model=512,
        hidden_dim=1024,
        num_experts=8,
        top_k=2,
    )
    moe = MoE(moe_config)
    output, aux_loss = moe(x)  # x: (B, T, D)
"""
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from layers import SwiGLU


@dataclass
class MoEConfig:
    """Configuration for MoE module."""
    d_model: int = 512
    hidden_dim: int = 1024  # Hidden dim per expert (like SwiGLU)
    num_experts: int = 8
    top_k: int = 2  # Number of experts each token routes to
    dropout: float = 0.0

    # Capacity constraints (optional)
    use_capacity: bool = False
    capacity_factor: float = 1.25  # capacity = (tokens / num_experts) * capacity_factor

    # Auxiliary loss for load balancing
    aux_loss_weight: float = 0.01


class Router(nn.Module):
    """
    Token-choice top-k router.

    Each token independently computes scores for all experts and selects top-k.
    """

    def __init__(self, d_model: int, num_experts: int, top_k: int):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k

        # TODO: Implement router
        # Linear projection from token embedding to expert scores
        # self.gate = nn.Linear(d_model, num_experts, bias=False)
        raise NotImplementedError("Implement router")

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute routing decisions for each token.

        Args:
            x: Input tensor (B, T, D)

        Returns:
            router_weights: Softmax weights for selected experts (B, T, top_k)
            expert_indices: Which experts were selected (B, T, top_k)
            router_logits: Raw logits for all experts (B, T, num_experts)
                           Used for auxiliary loss computation
        """
        # TODO: Implement routing logic
        #
        # 1. Compute router logits:
        #    router_logits = self.gate(x)  # (B, T, num_experts)
        #
        # 2. Get top-k experts per token:
        #    router_weights, expert_indices = torch.topk(
        #        router_logits, k=self.top_k, dim=-1
        #    )  # Both: (B, T, top_k)
        #
        # 3. Normalize weights (softmax over selected experts only):
        #    router_weights = F.softmax(router_weights, dim=-1)
        #
        # 4. Return all three tensors
        #
        router_logits = self.gate(x)

        router_weights, expert_indices = torch.topk(router_logits, k=self.top_k, dim=-1)

        return router_weights, expert_indices, router_logits



class MoE(nn.Module):
    """
    Mixture of Experts layer with token-choice top-k routing.

    Architecture:
        1. Router computes token -> expert assignments (top-k per token)
        2. Tokens are dispatched to their selected experts
        3. Expert outputs are combined using router weights
        4. Auxiliary loss encourages balanced expert utilization

    Capacity (optional):
        When use_capacity=True, each expert has a max token capacity.
        Tokens exceeding capacity are dropped (output zeros for those tokens).
        This prevents expert collapse but may hurt quality.
    """

    def __init__(self, config: MoEConfig):
        super().__init__()
        self.config = config
        self.num_experts = config.num_experts
        self.top_k = config.top_k
        self.use_capacity = config.use_capacity
        self.capacity_factor = config.capacity_factor
        self.aux_loss_weight = config.aux_loss_weight

        # TODO: Initialize router
        # self.router = Router(config.d_model, config.num_experts, config.top_k)

        # TODO: Initialize experts
        # Option 1: ModuleList of individual experts (using SwiGLU)
        # self.experts = nn.ModuleList([
        #     SwiGLU(config.d_model, config.hidden_dim, config.dropout)
        #     for _ in range(config.num_experts)
        # ])
        #
        # Option 2: Single batched expert (more efficient on GPU)
        # Use grouped linear layers where weights are (num_experts, in_dim, out_dim)
        # This allows processing all experts in parallel via einsum/bmm
        # See: https://pytorch.org/docs/stable/generated/torch.nn.functional.conv1d.html
        # for grouped convolution tricks, or implement custom batched linear

        self.router = Router(
                        d_model=self.config.d_model,
                        num_experts=self.config.num_experts,
                        top_k=self.config.top_k
                        )
        
        self.experts = nn.ModuleList([
             SwiGLU(config.d_model, config.hidden_dim, config.dropout)
             for _ in range(config.num_experts)
         ])

        raise NotImplementedError("Initialize router and experts")

    def _compute_aux_loss(
        self,
        router_logits: torch.Tensor,
        expert_indices: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute auxiliary load balancing loss.

        This loss encourages all experts to be used roughly equally.
        Without it, the model may collapse to using only a few experts.

        Args:
            router_logits: Raw router outputs (B, T, num_experts)
            expert_indices: Selected expert indices (B, T, top_k)

        Returns:
            aux_loss: Scalar load balancing loss
        """
        # TODO: Implement auxiliary loss
        #
        # The standard approach (from Switch Transformer):
        #
        # 1. Compute fraction of tokens routed to each expert (f_i):
        #    - Create one-hot encoding of expert assignments
        #    - Sum across all tokens to get count per expert
        #    - Divide by total tokens to get fraction
        #
        #    one_hot = F.one_hot(expert_indices, num_classes=self.num_experts)
        #    # one_hot: (B, T, top_k, num_experts)
        #    tokens_per_expert = one_hot.sum(dim=[0, 1, 2]).float()  # (num_experts,)
        #    total_tokens = expert_indices.numel()
        #    f = tokens_per_expert / total_tokens  # (num_experts,)
        #
        # 2. Compute average router probability per expert (P_i):
        #    router_probs = F.softmax(router_logits, dim=-1)  # (B, T, num_experts)
        #    P = router_probs.mean(dim=[0, 1])  # (num_experts,)
        #
        # 3. Aux loss = num_experts * sum(f_i * P_i)
        #    This is minimized when all f_i and P_i are equal (1/num_experts)
        #
        #    aux_loss = self.num_experts * (f * P).sum()
        #
        # Return: aux_loss
        #
        raise NotImplementedError("Implement auxiliary loss")

    def _dispatch_tokens_simple(
        self,
        x: torch.Tensor,
        router_weights: torch.Tensor,
        expert_indices: torch.Tensor,
    ) -> torch.Tensor:
        """
        Simple token dispatch without capacity constraints.

        This is the straightforward implementation: loop over experts,
        gather their assigned tokens, process, and scatter back.

        For small num_experts this is fine. For large num_experts,
        consider the batched approach or capacity-based dispatch.

        Args:
            x: Input tensor (B, T, D)
            router_weights: Normalized weights (B, T, top_k)
            expert_indices: Selected experts (B, T, top_k)

        Returns:
            output: Combined expert outputs (B, T, D)
        """
        # TODO: Implement simple dispatch
        #
        # Approach 1: Loop over experts (simple but not parallel)
        #
        # B, T, D = x.shape
        # output = torch.zeros_like(x)
        #
        # for expert_idx in range(self.num_experts):
        #     # Find which (batch, token, k) positions use this expert
        #     # expert_indices: (B, T, top_k)
        #     mask = (expert_indices == expert_idx)  # (B, T, top_k)
        #
        #     # For each position where this expert is selected:
        #     # 1. Get the token embedding
        #     # 2. Pass through expert
        #     # 3. Weight by router weight
        #     # 4. Add to output
        #
        #     # This requires careful indexing - see advanced approach below
        #
        # Approach 2: Flatten and use index_select (more efficient)
        #
        # 1. Flatten x to (B*T, D)
        # 2. Flatten expert_indices to (B*T*top_k,)
        # 3. Flatten router_weights to (B*T*top_k,)
        # 4. For each expert:
        #    a. Find positions assigned to this expert
        #    b. Gather those tokens
        #    c. Process through expert
        #    d. Scatter back with weights
        # 5. Reshape output to (B, T, D)
        #
        raise NotImplementedError("Implement simple token dispatch")

    def _dispatch_tokens_with_capacity(
        self,
        x: torch.Tensor,
        router_weights: torch.Tensor,
        expert_indices: torch.Tensor,
    ) -> torch.Tensor:
        """
        Token dispatch with capacity constraints.

        Each expert can only process a limited number of tokens.
        Tokens exceeding capacity are dropped (their contribution is zeroed).

        This prevents any single expert from being overwhelmed, but may
        hurt model quality since some tokens won't be fully processed.

        Args:
            x: Input tensor (B, T, D)
            router_weights: Normalized weights (B, T, top_k)
            expert_indices: Selected experts (B, T, top_k)

        Returns:
            output: Combined expert outputs (B, T, D)
        """
        # TODO: Implement capacity-constrained dispatch
        #
        # 1. Compute capacity per expert:
        #    B, T, _ = x.shape
        #    total_tokens = B * T
        #    tokens_per_expert = total_tokens / self.num_experts
        #    capacity = int(tokens_per_expert * self.capacity_factor * self.top_k)
        #
        # 2. For each expert, track how many tokens assigned:
        #    - Sort tokens by router weight (priority)
        #    - Keep only top 'capacity' tokens per expert
        #    - Zero out weights for dropped tokens
        #
        # 3. Process remaining tokens through experts
        #
        # Implementation options:
        #
        # Option A: Permutation-based (like Switch Transformer)
        #   - Build permutation indices that group tokens by expert
        #   - Truncate each group to capacity
        #   - Process in parallel
        #   - Unpermute results
        #
        # Option B: Mask-based
        #   - For each expert, compute mask of which tokens to keep
        #   - Apply mask during dispatch
        #
        raise NotImplementedError("Implement capacity-constrained dispatch")

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through MoE layer.

        Args:
            x: Input tensor (B, T, D)

        Returns:
            output: MoE output (B, T, D)
            aux_loss: Load balancing auxiliary loss (scalar)
                      Add this to your main loss: loss = main_loss + aux_loss
        """
        # TODO: Implement full MoE forward pass
        #
        # 1. Get routing decisions
        #    router_weights, expert_indices, router_logits = self.router(x)
        #
        # 2. Dispatch tokens to experts and combine outputs
        #    if self.use_capacity:
        #        output = self._dispatch_tokens_with_capacity(
        #            x, router_weights, expert_indices
        #        )
        #    else:
        #        output = self._dispatch_tokens_simple(
        #            x, router_weights, expert_indices
        #        )
        #
        # 3. Compute auxiliary loss for load balancing
        #    aux_loss = self._compute_aux_loss(router_logits, expert_indices)
        #    aux_loss = self.aux_loss_weight * aux_loss
        #
        # 4. Return output and aux_loss
        #
        raise NotImplementedError("Implement MoE forward pass")


# =============================================================================
# Optional: Efficient Batched Expert Implementation
# =============================================================================
#
# For better GPU utilization, you can implement experts as grouped operations
# rather than a loop. Here's a sketch:
#
# class BatchedExperts(nn.Module):
#     """
#     Batched experts using grouped matrix multiplication.
#
#     Instead of num_experts separate Linear layers, we use single tensors
#     of shape (num_experts, in_features, out_features) and process all
#     experts in parallel using einsum or bmm.
#     """
#
#     def __init__(self, num_experts: int, d_model: int, hidden_dim: int):
#         super().__init__()
#         # Weights: (num_experts, d_model, hidden_dim) for gate and up
#         # Weights: (num_experts, hidden_dim, d_model) for down
#         self.w_gate = nn.Parameter(torch.empty(num_experts, d_model, hidden_dim))
#         self.w_up = nn.Parameter(torch.empty(num_experts, d_model, hidden_dim))
#         self.w_down = nn.Parameter(torch.empty(num_experts, hidden_dim, d_model))
#         # Initialize weights...
#
#     def forward(self, x: torch.Tensor, expert_indices: torch.Tensor) -> torch.Tensor:
#         """
#         Process tokens through their assigned experts in parallel.
#
#         Args:
#             x: (num_tokens, d_model) - flattened tokens
#             expert_indices: (num_tokens,) - which expert for each token
#
#         Returns:
#             output: (num_tokens, d_model)
#         """
#         # Group tokens by expert, process with grouped matmul, ungroup
#         # This is more complex but much faster for large num_experts
#         pass
#
# =============================================================================


# =============================================================================
# Integration with TransformerBlock
# =============================================================================
#
# To use MoE in your model, modify TransformerBlock.__init__:
#
# class TransformerBlock(nn.Module):
#     def __init__(self, config: ModelConfig, moe_config: Optional[MoEConfig] = None):
#         ...
#         self.ffn_norm = RMSNorm(config.d_model)
#
#         if moe_config is not None:
#             self.ffn = MoE(moe_config)
#             self.use_moe = True
#         else:
#             self.ffn = SwiGLU(...)
#             self.use_moe = False
#
#     def forward(self, ...):
#         ...
#         if self.use_moe:
#             ffn_out, aux_loss = self.ffn(self.ffn_norm(x))
#             # Accumulate aux_loss somewhere (return it or add to model state)
#         else:
#             ffn_out = self.ffn(self.ffn_norm(x))
#         x = x + ffn_out
#         ...
#
# =============================================================================
