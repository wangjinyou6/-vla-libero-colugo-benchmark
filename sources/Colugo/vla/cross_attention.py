from __future__ import annotations

from typing import Optional, Tuple, Union

import torch
import torch.nn as nn


class CrossAttentionBranch(nn.Module):
    """A small learnable-query cross-attention branch."""

    def __init__(
        self,
        hidden_size: int = 4096,
        num_query_tokens: int = 4,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.query_tokens = nn.Parameter(torch.randn(1, num_query_tokens, hidden_size) * (hidden_size**-0.5))
        self.query_norm = nn.LayerNorm(hidden_size)
        self.context_norm = nn.LayerNorm(hidden_size)
        self.cross_attn = nn.MultiheadAttention(hidden_size, num_heads, dropout=dropout, batch_first=True)
        self.mlp_norm = nn.LayerNorm(hidden_size)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, int(hidden_size * mlp_ratio)),
            nn.GELU(),
            nn.Linear(int(hidden_size * mlp_ratio), hidden_size),
        )

    def forward(self, context: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        batch_size = context.shape[0]
        query = self.query_tokens.expand(batch_size, -1, -1)
        context = self.context_norm(context)

        attended, _ = self.cross_attn(
            query=self.query_norm(query),
            key=context,
            value=context,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        query = query + attended
        query = query + self.mlp(self.mlp_norm(query))
        return query


class FrameQueryCrossAttention(nn.Module):
    """Cross-attention block that uses caller-provided frame queries."""

    def __init__(
        self,
        hidden_size: int = 4096,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.query_norm = nn.LayerNorm(hidden_size)
        self.context_norm = nn.LayerNorm(hidden_size)
        self.cross_attn = nn.MultiheadAttention(hidden_size, num_heads, dropout=dropout, batch_first=True)
        self.mlp_norm = nn.LayerNorm(hidden_size)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, int(hidden_size * mlp_ratio)),
            nn.GELU(),
            nn.Linear(int(hidden_size * mlp_ratio), hidden_size),
        )

    def forward(
        self,
        query: torch.Tensor,
        context: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        context = self.context_norm(context)
        attended, _ = self.cross_attn(
            query=self.query_norm(query),
            key=context,
            value=context,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        query = query + attended
        query = query + self.mlp(self.mlp_norm(query))
        return query


class FastSlowCrossAttention(nn.Module):
    """
    Reads fast/slow learnable tokens from VLM hidden states with two non-shared cross-attention branches.

    Defaults:
        fast_tokens: 32 learnable queries -> [B, 32, hidden_size]
        slow_tokens: 32 learnable queries -> [B, 32, hidden_size]
    """

    def __init__(
        self,
        hidden_size: int = 4096,
        fast_query_tokens: int = 32,
        slow_query_tokens: int = 32,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.fast_cross_attn = CrossAttentionBranch(
            hidden_size=hidden_size,
            num_query_tokens=fast_query_tokens,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
        )
        self.slow_cross_attn = CrossAttentionBranch(
            hidden_size=hidden_size,
            num_query_tokens=slow_query_tokens,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
        )

    @staticmethod
    def _last_hidden(hidden_states: Union[torch.Tensor, Tuple[torch.Tensor, ...], object]) -> torch.Tensor:
        if hasattr(hidden_states, "hidden_states"):
            hidden_states = hidden_states.hidden_states
        if isinstance(hidden_states, (tuple, list)):
            hidden_states = hidden_states[-1]
        if not torch.is_tensor(hidden_states) or hidden_states.ndim != 3:
            raise ValueError("Expected output.hidden_states, a hidden-states tuple/list, or a [B, N, D] tensor.")
        return hidden_states

    @staticmethod
    def _key_padding_mask(context: torch.Tensor, attention_mask: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if attention_mask is None:
            return None
        if attention_mask.shape[-1] != context.shape[1]:
            raise ValueError(
                f"`attention_mask` length {attention_mask.shape[-1]} does not match hidden-state length "
                f"{context.shape[1]}."
            )
        return attention_mask == 0

    def forward(
        self,
        hidden_states: Union[torch.Tensor, Tuple[torch.Tensor, ...], object],
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        context = self._last_hidden(hidden_states)
        key_padding_mask = self._key_padding_mask(context, attention_mask)

        fast_tokens = self.fast_cross_attn(context, key_padding_mask=key_padding_mask)
        slow_tokens = self.slow_cross_attn(context, key_padding_mask=key_padding_mask)
        return fast_tokens, slow_tokens
