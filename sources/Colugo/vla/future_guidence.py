from __future__ import annotations

from typing import Optional, Union

import torch
import torch.nn as nn

from .cross_attention import FastSlowCrossAttention, FrameQueryCrossAttention
from .shared_decoder import SharedDecoder


class FutureGuidence(nn.Module):
    """
    Predict slow and fast RGB futures from LLM hidden states.

    Training flow:
        hidden_states -> project to DiT dim -> fast/slow action guidance tokens
        sparse frame queries cross-attend slow tokens -> shared decoder -> slow future
        full frame queries cross-attend summed fast/slow tokens -> shared decoder -> fast future

    Inference should call encode_tokens(), which skips the video decoder and only
    returns the tokens needed by the action expert.
    """

    def __init__(
        self,
        token_dim: int = 4096,
        hidden_dim: int = 1024,
        num_heads: int = 8,
        fast_frames: int = 8,
        slow_frames: int = 2,
        guidance_tokens: int = 32,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if fast_frames % slow_frames != 0:
            raise ValueError(f"`fast_frames` ({fast_frames}) must be divisible by `slow_frames` ({slow_frames}).")

        self.fast_frames = fast_frames
        self.slow_frames = slow_frames
        self.guidance_tokens = guidance_tokens
        self.hidden_proj = nn.Linear(token_dim, hidden_dim)
        self.cross_attention = FastSlowCrossAttention(
            hidden_size=hidden_dim,
            fast_query_tokens=guidance_tokens,
            slow_query_tokens=guidance_tokens,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
        )
        self.frame_embedding = nn.Parameter(torch.randn(1, fast_frames, hidden_dim) * (hidden_dim**-0.5))
        self.slow_frame_cross_attention = FrameQueryCrossAttention(
            hidden_size=hidden_dim,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
        )
        self.fast_frame_cross_attention = FrameQueryCrossAttention(
            hidden_size=hidden_dim,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
        )
        self.shared_decoder = SharedDecoder(token_dim=hidden_dim, max_frames=fast_frames)

    def forward(
        self,
        hidden_states: Union[torch.Tensor, tuple, object],
        attention_mask: Optional[torch.Tensor] = None,
    ):
        fast_tokens, slow_tokens = self.encode_tokens(hidden_states, attention_mask=attention_mask)
        if fast_tokens.shape[1] != self.guidance_tokens:
            raise ValueError(f"Expected {self.guidance_tokens} fast tokens, got {fast_tokens.shape[1]}.")
        if slow_tokens.shape[1] != self.guidance_tokens:
            raise ValueError(f"Expected {self.guidance_tokens} slow tokens, got {slow_tokens.shape[1]}.")

        batch_size = fast_tokens.shape[0]
        slow_frame_stride = self.fast_frames // self.slow_frames
        slow_frame_queries = self.frame_embedding[:, ::slow_frame_stride, :].expand(batch_size, -1, -1)
        fast_frame_queries = self.frame_embedding.expand(batch_size, -1, -1)

        slow_decoder_tokens = self.slow_frame_cross_attention(slow_frame_queries, slow_tokens)
        fast_condition_tokens = slow_tokens + fast_tokens
        fast_decoder_tokens = self.fast_frame_cross_attention(fast_frame_queries, fast_condition_tokens)

        slow_future = self.shared_decoder(slow_decoder_tokens)
        fast_future = self.shared_decoder(fast_decoder_tokens)

        return fast_tokens, slow_tokens, slow_future, fast_future

    def encode_tokens(
        self,
        hidden_states: Union[torch.Tensor, tuple, object],
        attention_mask: Optional[torch.Tensor] = None,
    ):
        """Return only the fast/slow guidance tokens for action inference."""
        hidden_states = self.cross_attention._last_hidden(hidden_states)
        hidden_states = self.hidden_proj(hidden_states)
        return self.cross_attention(hidden_states, attention_mask=attention_mask)


FutureGuidance = FutureGuidence
