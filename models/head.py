"""
Multi-Branch Fusion Head with Boundary Refinement
- Multi-scale feature fusion
- Lightweight boundary refinement
- Skip connections from encoder
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional


class BoundaryRefinementModule(nn.Module):
    """
    Lightweight Boundary Refinement Module
    
    Uses depthwise separable convolutions for efficiency
    
    Args:
        dim: Input channel dimension
        kernel_size: Convolution kernel size (default: 3)
    """
    
    def __init__(self, dim: int, kernel_size: int = 3):
        super().__init__()
        
        padding = kernel_size // 2
        
        # Depthwise separable convolution for efficiency
        self.conv = nn.Sequential(
            # Depthwise
            nn.Conv2d(dim, dim, kernel_size=kernel_size, 
                     padding=padding, groups=dim, bias=False),
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True),
            # Pointwise
            nn.Conv2d(dim, dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True)
        )
        
        # Edge detection filter (Sobel-like)
        self.edge_conv = nn.Conv2d(dim, dim, kernel_size=3, 
                                    padding=1, groups=dim, bias=False)
        
        # Fusion
        self.fusion = nn.Sequential(
            nn.Conv2d(dim * 2, dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, H, W)
        Returns:
            Boundary-refined features (B, C, H, W)
        """
        # Regular convolution
        x_conv = self.conv(x)
        
        # Edge detection
        x_edge = self.edge_conv(x)
        
        # Concatenate and fuse
        combined = torch.cat([x_conv, x_edge], dim=1)
        output = self.fusion(combined)
        
        return output + x  # Residual connection


class MultiScaleFusion(nn.Module):
    """
    Multi-Scale Feature Fusion Module
    
    Fuses features from different encoder stages
    
    Args:
        in_channels: List of input channel dimensions from encoder stages
        out_channels: Output channel dimension
    """
    
    def __init__(self, in_channels: List[int], out_channels: int):
        super().__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.n_stages = len(in_channels)
        
        # 1x1 convs to reduce channels
        self.lateral_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_ch, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            )
            for in_ch in in_channels
        ])
        
        # Refinement convs
        self.refine_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(out_channels, out_channels, kernel_size=3, 
                         padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            )
            for _ in range(self.n_stages)
        ])
    
    def forward(self, features: List[torch.Tensor], target_size: tuple) -> torch.Tensor:
        """
        Args:
            features: List of feature maps from encoder stages
                     [stage1, stage2, stage3, stage4] (low to high level)
            target_size: (H, W) target output size
        
        Returns:
            Fused features (B, out_channels, H, W)
        """
        # Apply lateral convs and upsample to target size
        laterals = []
        for i, feat in enumerate(features):
            lateral = self.lateral_convs[i](feat)
            
            # Upsample to target size
            if lateral.shape[-2:] != target_size:
                lateral = F.interpolate(
                    lateral, size=target_size, 
                    mode='bilinear', align_corners=False
                )
            
            laterals.append(lateral)
        
        # Fuse all scales
        fused = sum(laterals)
        
        # Refinement
        for refine_conv in self.refine_convs:
            fused = refine_conv(fused)
        
        return fused


class MultiBranchFusionHead(nn.Module):
    """
    Multi-Branch Fusion Head
    
    Key Features:
    1. Multi-scale feature fusion from encoder
    2. Boundary refinement for thin line detection
    3. Lightweight design (<1M params)
    
    Args:
        in_channels: List of input channel dimensions from encoder stages
        num_classes: Number of output classes (default: 1 for binary segmentation)
        hidden_dim: Hidden dimension for fusion (default: 64)
        boundary_refine: Whether to use boundary refinement (default: True)
    """
    
    def __init__(
        self,
        in_channels: List[int],
        num_classes: int = 1,
        hidden_dim: int = 64,
        boundary_refine: bool = True
    ):
        super().__init__()
        
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.hidden_dim = hidden_dim
        self.boundary_refine = boundary_refine
        
        # Multi-scale fusion
        self.fusion = MultiScaleFusion(in_channels, hidden_dim)
        
        # Boundary refinement (optional)
        if boundary_refine:
            self.boundary_refine_module = BoundaryRefinementModule(hidden_dim)
        
        # Final segmentation head
        self.seg_head = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim // 2, kernel_size=3, 
                     padding=1, bias=False),
            nn.BatchNorm2d(hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.1),
            nn.Conv2d(hidden_dim // 2, num_classes, kernel_size=1)
        )
    
    def forward(
        self, 
        features: List[torch.Tensor],
        output_size: Optional[tuple] = None
    ) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            features: List of feature maps from encoder stages
                     [stage1, stage2, stage3, stage4] (low to high level)
            output_size: Target output size (H, W). If None, use input size
        
        Returns:
            Segmentation logits (B, num_classes, H, W)
        """
        # Determine target size
        if output_size is None:
            # Use the size of the first (highest resolution) feature
            output_size = features[0].shape[-2:]
        
        # Multi-scale fusion
        fused = self.fusion(features, output_size)
        
        # Boundary refinement
        if self.boundary_refine:
            fused = self.boundary_refine_module(fused)
        
        # Segmentation
        logits = self.seg_head(fused)
        
        return logits


# Unit test
if __name__ == '__main__':
    print("=" * 80)
    print("Testing Multi-Branch Fusion Head")
    print("=" * 80)
    
    # Test BoundaryRefinementModule
    print("\n1. Testing BoundaryRefinementModule...")
    brm = BoundaryRefinementModule(dim=64)
    x = torch.randn(2, 64, 32, 32)
    out = brm(x)
    print(f"   Input: {x.shape}")
    print(f"   Output: {out.shape}")
    assert out.shape == x.shape
    print("   ✅ BoundaryRefinementModule passed!")
    
    n_params = sum(p.numel() for p in brm.parameters())
    print(f"   Parameters: {n_params / 1e3:.2f}K")
    
    # Test MultiScaleFusion
    print("\n2. Testing MultiScaleFusion...")
    in_channels = [64, 128, 256, 512]
    msf = MultiScaleFusion(in_channels, out_channels=128)
    
    # Simulate multi-scale features (different resolutions)
    features = [
        torch.randn(2, 64, 64, 64),   # Stage 1: 1/4 resolution
        torch.randn(2, 128, 32, 32),  # Stage 2: 1/8 resolution
        torch.randn(2, 256, 16, 16),  # Stage 3: 1/16 resolution
        torch.randn(2, 512, 8, 8),    # Stage 4: 1/32 resolution
    ]
    
    out = msf(features, target_size=(64, 64))
    print(f"   Input stages: {[f.shape for f in features]}")
    print(f"   Output: {out.shape}")
    assert out.shape == (2, 128, 64, 64)
    print("   ✅ MultiScaleFusion passed!")
    
    n_params = sum(p.numel() for p in msf.parameters())
    print(f"   Parameters: {n_params / 1e6:.2f}M")
    
    # Test MultiBranchFusionHead
    print("\n3. Testing MultiBranchFusionHead...")
    head = MultiBranchFusionHead(
        in_channels=[64, 128, 256, 512],
        num_classes=1,
        hidden_dim=64,
        boundary_refine=True
    )
    
    logits = head(features)
    print(f"   Input stages: {[f.shape for f in features]}")
    print(f"   Output logits: {logits.shape}")
    assert logits.shape == (2, 1, 64, 64)
    print("   ✅ MultiBranchFusionHead passed!")
    
    n_params = sum(p.numel() for p in head.parameters())
    print(f"   Parameters: {n_params / 1e6:.3f}M")
    
    # Test with different output size
    print("\n4. Testing with custom output size...")
    logits = head(features, output_size=(256, 256))
    print(f"   Output logits: {logits.shape}")
    assert logits.shape == (2, 1, 256, 256)
    print("   ✅ Custom output size passed!")
    
    # Test without boundary refinement
    print("\n5. Testing without boundary refinement...")
    head_no_br = MultiBranchFusionHead(
        in_channels=[64, 128, 256, 512],
        num_classes=1,
        hidden_dim=64,
        boundary_refine=False
    )
    logits = head_no_br(features)
    assert logits.shape == (2, 1, 64, 64)
    print("   ✅ No boundary refinement passed!")
    
    n_params = sum(p.numel() for p in head_no_br.parameters())
    print(f"   Parameters: {n_params / 1e6:.3f}M")
    
    print("\n" + "=" * 80)
    print("All tests passed! MultiBranchFusionHead is ready to use! 🎉")
    print("=" * 80)

