from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class UpsampleBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, target_size: int) -> None:
        super().__init__()
        self.target_size = target_size
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.norm = nn.GroupNorm(num_groups=min(8, out_channels), num_channels=out_channels)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=(self.target_size, self.target_size), mode="bilinear", align_corners=False)
        x = self.conv(x)
        x = self.norm(x)
        return self.act(x)


class SharedDecoder(nn.Module):
    """
    Decode a token sequence into an RGB video.

    Input:
        tokens: [B, L, token_dim]

    Output:
        rgb: [B, L, 3, 224, 224]
    """

    def __init__(
        self,
        token_dim: int = 4096,
        max_frames: int = 16,
        base_channels: int = 64,
        base_size: int = 7,
    ) -> None:
        super().__init__()
        self.token_dim = token_dim
        self.max_frames = max_frames
        self.base_channels = base_channels
        self.base_size = base_size
        self.time_embedding = nn.Parameter(torch.zeros(1, max_frames, token_dim))
        nn.init.normal_(self.time_embedding, std=0.02)

        self.token_norm = nn.LayerNorm(token_dim)
        self.input_proj = nn.Linear(token_dim, base_channels * base_size * base_size)

        self.up_7_to_28 = UpsampleBlock(base_channels, 32, target_size=28)
        self.up_28_to_112 = UpsampleBlock(32, 16, target_size=112)
        self.up_112_to_224 = UpsampleBlock(16, 8, target_size=224)

        # The specified upsample stack ends with 8 channels, so the RGB head maps 8 -> 3.
        self.rgb_head = nn.Conv2d(8, 3, kernel_size=3, padding=1)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        if tokens.ndim != 3:
            raise ValueError(f"`tokens` must have shape [B, L, D], got {tuple(tokens.shape)}.")

        batch_size, num_frames, token_dim = tokens.shape
        if token_dim != self.token_dim:
            raise ValueError(f"Expected token dim {self.token_dim}, got {token_dim}.")
        if num_frames > self.max_frames:
            raise ValueError(f"Input length {num_frames} exceeds max_frames={self.max_frames}.")

        tokens = tokens + self.time_embedding[:, :num_frames].to(dtype=tokens.dtype)
        tokens = self.token_norm(tokens)

        x = tokens.reshape(batch_size * num_frames, token_dim)
        x = self.input_proj(x)
        x = x.view(batch_size * num_frames, self.base_channels, self.base_size, self.base_size)

        x = self.up_7_to_28(x)
        x = self.up_28_to_112(x)
        x = self.up_112_to_224(x)
        x = self.rgb_head(x)

        return x.view(batch_size, num_frames, 3, 224, 224)
