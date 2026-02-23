import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Tuple


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UNetHead(nn.Module):
    """
    Lightweight UNet-style head operating on decoder multi-scale features.

    Args:
        in_channels: list of channel dims for each scale (e.g., [C, C, C, C])
        num_classes: output channels
        hidden_dim: base channels used for lateral/upsampling
    """

    def __init__(
        self,
        in_channels: List[int],
        num_classes: int = 1,
        hidden_dim: int = 64,
    ) -> None:
        super().__init__()
        assert len(in_channels) >= 2, "Need at least 2 scales"
        self.scales = len(in_channels)

        # Project all to hidden_dim
        self.laterals = nn.ModuleList([
            nn.Conv2d(ch, hidden_dim, kernel_size=1, bias=False)
            for ch in in_channels
        ])

        # Top-down upsample + concat + conv
        self.blocks = nn.ModuleList()
        for _ in range(self.scales - 1):
            self.blocks.append(ConvBlock(hidden_dim * 2, hidden_dim))

        self.final = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim // 2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim // 2, num_classes, kernel_size=1),
        )

    def forward(
        self,
        features: List[torch.Tensor],
        output_size: Optional[Tuple[int, int]] = None,
    ) -> torch.Tensor:
        assert len(features) == self.scales
        feats = [lat(f) for lat, f in zip(self.laterals, features)]
        # assume features ordered from high-res to low-res
        x = feats[-1]
        for i in range(self.scales - 2, -1, -1):
            x = F.interpolate(x, size=feats[i].shape[-2:], mode="bilinear", align_corners=False)
            x = torch.cat([x, feats[i]], dim=1)
            x = self.blocks[self.scales - 2 - i](x)
        target = output_size or features[0].shape[-2:]
        if x.shape[-2:] != target:
            x = F.interpolate(x, size=target, mode="bilinear", align_corners=False)
        return self.final(x)
