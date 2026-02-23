import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Tuple


class MLP(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class SegFormerHead(nn.Module):
    """
    SegFormer-like head: project each scale -> same channels, upsample to highest res,
    concatenate and fuse via conv layers, then predict logits.
    """
    def __init__(self, in_channels: List[int], num_classes: int = 1, hidden_dim: int = 64) -> None:
        super().__init__()
        self.scales = len(in_channels)
        self.proj = nn.ModuleList([MLP(c, hidden_dim) for c in in_channels])
        fusion_in = hidden_dim * self.scales
        self.fuse = nn.Sequential(
            nn.Conv2d(fusion_in, hidden_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.cls = nn.Conv2d(hidden_dim, num_classes, kernel_size=1)

    def forward(self, features: List[torch.Tensor], output_size: Optional[Tuple[int, int]] = None) -> torch.Tensor:
        assert len(features) == self.scales
        base_size = features[0].shape[-2:]
        ups = []
        for f, p in zip(features, self.proj):
            x = p(f)
            if x.shape[-2:] != base_size:
                x = F.interpolate(x, size=base_size, mode="bilinear", align_corners=False)
            ups.append(x)
        x = torch.cat(ups, dim=1)
        x = self.fuse(x)
        target = output_size or base_size
        if x.shape[-2:] != target:
            x = F.interpolate(x, size=target, mode="bilinear", align_corners=False)
        return self.cls(x)
