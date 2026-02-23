"""Dynamic Alignment Segmentation Head.

This head augments the baseline multi-branch fusion head with two additions:

1. Dynamic alignment: higher-level features are aligned back to the reference
   scale with learnable offsets (DySample when available, otherwise bilinear).
2. Boundary side branch: an auxiliary boundary predictor refines the fused
   representation through a lightweight attention-style modulation while also
   exposing logits for optional auxiliary supervision.

The original head implementation remains intact in ``head.py`` so experiments
can compare the designs side-by-side.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from SCSegamba.models.DySample import DySample
except ImportError:  # pragma: no cover - optional dependency
    DySample = None


class _IdentityAlign(nn.Module):
    """Fallback aligner that only interpolates when spatial sizes differ."""

    def forward(self, x: torch.Tensor, target_size: Tuple[int, int]) -> torch.Tensor:
        if x.shape[-2:] == target_size:
            return x
        return F.interpolate(x, size=target_size, mode="bilinear", align_corners=False)


class _DynamicAlign(nn.Module):
    """Dynamic alignment using DySample when available, otherwise interpolation."""

    def __init__(self, channels: int, scale: int, use_scope: bool = True):
        super().__init__()
        self.scale = scale
        self.use_dysample = (
            DySample is not None
            and scale > 1
            and channels >= 4
        )

        # Choose a valid group size for DySample
        groups = 4
        if channels % groups != 0:
            groups = math.gcd(channels, groups)
        if groups == 0:
            groups = 1

        if self.use_dysample and channels % groups == 0:
            self.align = DySample(
                in_channels=channels,
                scale=scale,
                style="lp",
                groups=groups,
                dyscope=use_scope,
            )
        else:
            self.align = None
            self.use_dysample = False

        self.refine = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor, target_size: Tuple[int, int]) -> torch.Tensor:
        if self.use_dysample:
            aligned = self.align(x)
            if aligned.shape[-2:] != target_size:
                aligned = F.interpolate(aligned, size=target_size, mode="bilinear", align_corners=False)
        else:
            aligned = F.interpolate(x, size=target_size, mode="bilinear", align_corners=False)
        return self.refine(aligned)


class _ScaleGate(nn.Module):
    """Per-scale gating with lightweight squeeze-and-excitation."""

    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.net(x)
        return x * weight


class BoundaryModulatedFusionHead(nn.Module):
    """Segmentation head with dynamic alignment and boundary side branch."""

    def __init__(
        self,
        in_channels: List[int],
        num_classes: int = 1,
        hidden_dim: int = 64,
        scales: Optional[List[int]] = None,
        boundary_channels: Optional[int] = None,
        return_boundary: bool = False,
    ) -> None:
        super().__init__()

        if scales is None:
            scales = [1, 2, 4, 8]
        if len(scales) != len(in_channels):
            raise ValueError("scales length must match in_channels length")

        self.num_classes = num_classes
        self.hidden_dim = hidden_dim
        self.return_boundary = return_boundary
        self.register_buffer("_default_scales", torch.tensor(scales, dtype=torch.int32), persistent=False)

        self.lateral_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_ch, hidden_dim, kernel_size=1, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU(inplace=True),
            )
            for in_ch in in_channels
        ])

        self.align_layers = nn.ModuleList()
        for scale in scales:
            if scale == 1:
                self.align_layers.append(_IdentityAlign())
            else:
                self.align_layers.append(_DynamicAlign(hidden_dim, scale=scale))

        self.scale_gates = nn.ModuleList([
            _ScaleGate(hidden_dim) for _ in in_channels
        ])

        self.post_fusion = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
        )

        boundary_channels = boundary_channels or hidden_dim
        self.boundary_proj = nn.Sequential(
            nn.Conv2d(hidden_dim, boundary_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(boundary_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(boundary_channels, hidden_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
        )

        self.boundary_head = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim // 2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim // 2, 1, kernel_size=1),
        )

        self.seg_head = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim // 2, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.1),
            nn.Conv2d(hidden_dim // 2, num_classes, kernel_size=1),
        )

    def _fuse(self, features: List[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        base_size = features[0].shape[-2:]

        aligned_feats: List[torch.Tensor] = []
        for feat, lateral, align, gate in zip(
            features, self.lateral_convs, self.align_layers, self.scale_gates
        ):
            x = lateral(feat)
            x = align(x, base_size)
            x = gate(x)
            aligned_feats.append(x)

        fused = torch.stack(aligned_feats, dim=0).sum(dim=0)
        fused = self.post_fusion(fused)
        boundary_base = self.boundary_proj(aligned_feats[0])
        boundary_logits = self.boundary_head(boundary_base)
        boundary_attention = torch.sigmoid(boundary_logits)
        fused = fused + boundary_base * boundary_attention

        seg_logits = self.seg_head(fused)
        return seg_logits, boundary_logits, fused

    def forward(
        self,
        features: List[torch.Tensor],
        output_size: Optional[Tuple[int, int]] = None,
        return_boundary: Optional[bool] = None,
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        if not features:
            raise ValueError("features list must not be empty")

        seg_logits, boundary_logits, _ = self._fuse(features)

        base_size = features[0].shape[-2:]
        target_size = output_size or base_size

        if seg_logits.shape[-2:] != target_size:
            seg_logits = F.interpolate(seg_logits, size=target_size, mode="bilinear", align_corners=False)
        if boundary_logits.shape[-2:] != target_size:
            boundary_logits = F.interpolate(boundary_logits, size=target_size, mode="bilinear", align_corners=False)

        use_boundary = self.return_boundary if return_boundary is None else return_boundary
        if use_boundary:
            return {"seg": seg_logits, "boundary": boundary_logits}
        return seg_logits


def demo():  # pragma: no cover - helper for manual testing
    head = BoundaryModulatedFusionHead(in_channels=[64, 128, 256, 512], hidden_dim=64)
    feats = [
        torch.randn(2, 64, 128, 128),
        torch.randn(2, 128, 64, 64),
        torch.randn(2, 256, 32, 32),
        torch.randn(2, 512, 16, 16),
    ]
    out = head(feats, output_size=(256, 256))
    print({k: v.shape for k, v in out.items()})


if __name__ == "__main__":  # pragma: no cover
    demo()


