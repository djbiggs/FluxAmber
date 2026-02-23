"""
Hierarchical Spatial Rectifier (HSR) (SAF)

Two variants:
1. SASF (Structure-Aware State Fusion) - for low-level features
2. Axial Attention - for high-level features

Innovation:
- Low-level: State-space fusion with dilated convs
- High-level: Axial attention for long-range dependencies
- Multi-scale design


"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List


class StructureAwareStateFusion(nn.Module):
    """
    Structure-Aware State Fusion (SASF)
    
    Based on Spatial-Mamba (ICLR 2025)
    
    Key idea: Use dilated convolutions in state space to capture
    structure-aware neighborhood information
    
    Args:
        dim: Input channel dimension
        dilation_rates: List of dilation rates for multi-scale fusion
    """
    
    def __init__(
        self,
        dim: int,
        dilation_rates: List[int] = None
    ):
        super().__init__()
        
        if dilation_rates is None:
            dilation_rates = [1, 2, 4]  # Multi-scale
        
        self.dim = dim
        self.dilation_rates = dilation_rates
        
        # Multi-scale dilated convolutions
        self.dilated_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(
                    dim, dim, 
                    kernel_size=3, 
                    padding=rate, 
                    dilation=rate,
                    groups=dim,  # Depthwise for efficiency
                    bias=False
                ),
                nn.BatchNorm2d(dim),
                nn.ReLU(inplace=True)
            )
            for rate in dilation_rates
        ])
        
        # Fusion
        self.fusion = nn.Sequential(
            nn.Conv2d(dim * len(dilation_rates), dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True)
        )
        
        # Gating mechanism
        self.gate = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(dim),
            nn.Sigmoid()
        )
    
    def forward(
        self,
        x_base: torch.Tensor,
        x_mamba: torch.Tensor
    ) -> torch.Tensor:
        """
        Fuse base features and Mamba-processed features
        
        Args:
            x_base: Base features before Mamba (B, C, H, W)
            x_mamba: Features after Mamba processing (B, C, H, W)
        
        Returns:
            Fused features (B, C, H, W)
        """
        # Apply multi-scale dilated convs to Mamba features
        multi_scale = []
        for conv in self.dilated_convs:
            multi_scale.append(conv(x_mamba))
        
        # Concatenate all scales
        concat = torch.cat(multi_scale, dim=1)  # (B, C*n_scales, H, W)
        
        # Fuse
        fused = self.fusion(concat)  # (B, C, H, W)
        
        # Generate adaptive gate
        gate = self.gate(fused)  # (B, C, H, W)
        
        # Adaptive fusion
        output = (1 - gate) * x_base + gate * fused
        
        return output


class AxialAttention(nn.Module):
    """
    Axial Attention (one direction: H or W)
    
    Based on Axial-DeepLab (ECCV 2020)
    
    Complexity: O(HW × H) or O(HW × W) instead of O(HW × HW)
    """
    
    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        qkv_bias: bool = True,
        axis: str = 'h'  # 'h' for height, 'w' for width
    ):
        super().__init__()
        
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.axis = axis
        
        assert dim % num_heads == 0, "dim must be divisible by num_heads"
        
        # Q, K, V projections
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        
        # Output projection
        self.proj = nn.Linear(dim, dim)
        
        # Dropout
        self.attn_drop = nn.Dropout(0.0)
        self.proj_drop = nn.Dropout(0.0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, H, W)
        
        Returns:
            Attention output (B, C, H, W)
        """
        B, C, H, W = x.shape
        
        # Reshape based on axis
        if self.axis == 'h':
            # Process each row independently
            x_reshaped = x.permute(0, 2, 3, 1).reshape(B * H, W, C)  # (B*H, W, C)
            seq_len = W
        else:  # axis == 'w'
            # Process each column independently
            x_reshaped = x.permute(0, 3, 2, 1).reshape(B * W, H, C)  # (B*W, H, C)
            seq_len = H
        
        # QKV
        qkv = self.qkv(x_reshaped)  # (B*H, W, 3C) or (B*W, H, 3C)
        qkv = qkv.reshape(-1, seq_len, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B*H, num_heads, W, head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        # Attention
        attn = (q @ k.transpose(-2, -1)) * self.scale  # (B*H, num_heads, W, W)
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        
        # Apply attention to values
        x_attn = (attn @ v).transpose(1, 2)  # (B*H, W, num_heads, head_dim)
        x_attn = x_attn.reshape(-1, seq_len, C)  # (B*H, W, C)
        
        # Output projection
        x_attn = self.proj(x_attn)
        x_attn = self.proj_drop(x_attn)
        
        # Reshape back
        if self.axis == 'h':
            x_out = x_attn.reshape(B, H, W, C).permute(0, 3, 1, 2)  # (B, C, H, W)
        else:
            x_out = x_attn.reshape(B, W, H, C).permute(0, 3, 2, 1)  # (B, C, H, W)
        
        return x_out


class AxialAttentionFusion(nn.Module):
    """
    Axial Attention Fusion
    
    Apply horizontal and vertical attention sequentially
    
    Args:
        dim: Input channel dimension
        num_heads: Number of attention heads
    """
    
    def __init__(
        self,
        dim: int,
        num_heads: int = 4
    ):
        super().__init__()
        
        self.dim = dim
        
        # Horizontal attention (along width)
        self.attn_h = AxialAttention(dim, num_heads, axis='h')
        
        # Vertical attention (along height)
        self.attn_w = AxialAttention(dim, num_heads, axis='w')
        
        # Layer norms
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        
        # FFN
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(0.0),
            nn.Linear(dim * 4, dim),
            nn.Dropout(0.0)
        )
        self.norm3 = nn.LayerNorm(dim)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, H, W)
        
        Returns:
            Output (B, C, H, W)
        """
        B, C, H, W = x.shape
        residual = x
        
        # 1. Horizontal attention
        x_normed = self.norm1(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        x = residual + self.attn_h(x_normed)
        
        residual = x
        
        # 2. Vertical attention
        x_normed = self.norm2(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        x = residual + self.attn_w(x_normed)
        
        residual = x
        
        # 3. FFN
        x_flat = x.permute(0, 2, 3, 1).reshape(B * H * W, C)
        x_ffn = self.ffn(self.norm3(x_flat))
        x = residual + x_ffn.reshape(B, H, W, C).permute(0, 3, 1, 2)
        
        return x


class HierarchicalSpatialRectifier(nn.Module):
    """
    Hierarchical Spatial Rectifier (HSR) (SAF)
    
    Combines SASF (low-level) and Axial Attention (high-level)
    
    Args:
        dim: Input channel dimension
        use_axial: If True, use Axial Attention; else use SASF
        num_heads: Number of heads for Axial Attention
        dilation_rates: Dilation rates for SASF
    """
    
    def __init__(
        self,
        dim: int,
        use_axial: bool = False,
        num_heads: int = 4,
        dilation_rates: List[int] = None
    ):
        super().__init__()
        
        self.use_axial = use_axial
        
        if use_axial:
            self.fusion = AxialAttentionFusion(dim, num_heads)
        else:
            self.fusion = StructureAwareStateFusion(dim, dilation_rates)
    
    def forward(
        self,
        x_base: torch.Tensor,
        x_mamba: torch.Tensor = None
    ) -> torch.Tensor:
        """
        Args:
            x_base: Base features (B, C, H, W)
            x_mamba: Mamba features (B, C, H, W), optional for axial mode
        
        Returns:
            Fused features (B, C, H, W)
        """
        if self.use_axial:
            # Axial attention only uses x_base
            return self.fusion(x_base)
        else:
            # SASF needs both base and mamba features
            # If x_mamba is None, use x_base as both (for standalone usage)
            if x_mamba is None:
                x_mamba = x_base
            return self.fusion(x_base, x_mamba)


# Unit test
if __name__ == '__main__':
    print("=" * 80)
    print("Testing Hierarchical Spatial Rectifier (HSR) (SAF)")
    print("=" * 80)
    
    # Test StructureAwareStateFusion
    print("\n1. Testing StructureAwareStateFusion (SASF)...")
    sasf = StructureAwareStateFusion(dim=64, dilation_rates=[1, 2, 4])
    x_base = torch.randn(2, 64, 32, 32)
    x_mamba = torch.randn(2, 64, 32, 32)
    out = sasf(x_base, x_mamba)
    print(f"   Base input: {x_base.shape}")
    print(f"   Mamba input: {x_mamba.shape}")
    print(f"   Output: {out.shape}")
    assert out.shape == x_base.shape
    print("   ✅ SASF passed!")
    
    n_params = sum(p.numel() for p in sasf.parameters())
    print(f"   Parameters: {n_params / 1e3:.2f}K")
    
    # Test AxialAttention
    print("\n2. Testing AxialAttention...")
    attn_h = AxialAttention(dim=64, num_heads=4, axis='h')
    x = torch.randn(2, 64, 32, 32)
    out = attn_h(x)
    print(f"   Input: {x.shape}")
    print(f"   Output (H-axis): {out.shape}")
    assert out.shape == x.shape
    print("   ✅ AxialAttention (H) passed!")
    
    attn_w = AxialAttention(dim=64, num_heads=4, axis='w')
    out = attn_w(x)
    print(f"   Output (W-axis): {out.shape}")
    assert out.shape == x.shape
    print("   ✅ AxialAttention (W) passed!")
    
    # Test AxialAttentionFusion
    print("\n3. Testing AxialAttentionFusion...")
    axial_fusion = AxialAttentionFusion(dim=64, num_heads=4)
    out = axial_fusion(x)
    print(f"   Input: {x.shape}")
    print(f"   Output: {out.shape}")
    assert out.shape == x.shape
    print("   ✅ AxialAttentionFusion passed!")
    
    n_params = sum(p.numel() for p in axial_fusion.parameters())
    print(f"   Parameters: {n_params / 1e3:.2f}K")
    
    # Test HierarchicalSpatialRectifier (both variants)
    print("\n4. Testing HierarchicalSpatialRectifier...")
    
    # SASF variant
    saf_sasf = HierarchicalSpatialRectifier(dim=64, use_axial=False)
    out = saf_sasf(x_base, x_mamba)
    print(f"   SASF variant output: {out.shape}")
    assert out.shape == x_base.shape
    print("   ✅ SAF (SASF) passed!")
    
    # Axial variant
    saf_axial = HierarchicalSpatialRectifier(dim=64, use_axial=True, num_heads=4)
    out = saf_axial(x)
    print(f"   Axial variant output: {out.shape}")
    assert out.shape == x.shape
    print("   ✅ SAF (Axial) passed!")
    
    # Test different sizes
    print("\n5. Testing different input sizes...")
    test_sizes = [(1, 64, 16, 16), (2, 128, 32, 32), (4, 256, 16, 16)]
    for size in test_sizes:
        B, C, H, W = size
        saf_test = HierarchicalSpatialRectifier(dim=C, use_axial=True, num_heads=4)
        x_test = torch.randn(B, C, H, W)
        out_test = saf_test(x_test)
        assert out_test.shape == x_test.shape
        print(f"   ✅ Size {size} passed!")
    
    print("\n" + "=" * 80)
    print("All tests passed! SAF is ready to use! 🎉")
    print("=" * 80)

