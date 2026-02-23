import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Tuple


class ChannelAttention(nn.Module):
    def __init__(self, dim: int, reduction: int = 16):
        super().__init__()
        r = max(1, dim // reduction)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, r, 1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(r, dim, 1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.fc(x)
        return x * w


class SpatialAttention(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)
        self.sig = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        max_pool, _ = torch.max(x, dim=1, keepdim=True)
        avg_pool = torch.mean(x, dim=1, keepdim=True)
        attn = torch.cat([avg_pool, max_pool], dim=1)
        attn = self.sig(self.conv(attn))
        return x * attn


class HAMBlock(nn.Module):
    """Hybrid Attention Module (channel + spatial)"""
    def __init__(self, dim: int):
        super().__init__()
        self.ca = ChannelAttention(dim)
        self.sa = SpatialAttention(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.ca(x)
        x = self.sa(x)
        return x


class HAMHead(nn.Module):
    """
    HAM-style multi-scale fusion head.
    1) project all scales -> hidden_dim
    2) apply HAM at each scale
    3) upsample to highest res and sum
    4) light conv head -> logits
    """
    def __init__(self, in_channels: List[int], num_classes: int = 1, hidden_dim: int = 64) -> None:
        super().__init__()
        self.scales = len(in_channels)
        self.proj = nn.ModuleList([nn.Conv2d(c, hidden_dim, 1, bias=False) for c in in_channels])
        self.hams = nn.ModuleList([HAMBlock(hidden_dim) for _ in in_channels])
        self.post = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim // 2, 1, bias=False),
            nn.BatchNorm2d(hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim // 2, num_classes, 1)
        )

    def forward(self, features: List[torch.Tensor], output_size: Optional[Tuple[int, int]] = None) -> torch.Tensor:
        assert len(features) == self.scales
        base_size = features[0].shape[-2:]
        fused = 0
        for f, p, ham in zip(features, self.proj, self.hams):
            x = ham(p(f))
            if x.shape[-2:] != base_size:
                x = F.interpolate(x, size=base_size, mode="bilinear", align_corners=False)
            fused = fused + x if isinstance(fused, torch.Tensor) else x
        target = output_size or base_size
        if fused.shape[-2:] != target:
            fused = F.interpolate(fused, size=target, mode="bilinear", align_corners=False)
        return self.post(fused)
