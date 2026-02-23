"""
High-Fidelity Focus Unit (HFFU) (PSA)

Innovation:
- Channel polarization + Spatial polarization
- Enhances pixel-wise detail recovery
- Useful for segmentation head

"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelPolarization(nn.Module):
    """
    Channel Polarization Attention
    
    Focus on 'what' to attend (channel selection)
    """
    
    def __init__(self, dim: int, reduction: int = 4):
        super().__init__()
        
        self.dim = dim
        mid_dim = max(8, dim // reduction)
        
        # Squeeze
        self.pool = nn.AdaptiveAvgPool2d(1)
        
        # Excitation
        self.fc = nn.Sequential(
            nn.Conv2d(dim, mid_dim, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_dim, dim, kernel_size=1, bias=False),
            nn.Sigmoid()
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, H, W)
        Returns:
            Channel attention weights (B, C, 1, 1)
        """
        return self.fc(self.pool(x))


class SpatialPolarization(nn.Module):
    """
    Spatial Polarization Attention
    
    Focus on 'where' to attend (spatial selection)
    """
    
    def __init__(self, dim: int):
        super().__init__()
        
        self.dim = dim
        
        # Generate spatial attention map
        self.spatial = nn.Sequential(
            nn.Conv2d(dim, 1, kernel_size=1, bias=False),
            nn.Sigmoid()
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, H, W)
        Returns:
            Spatial attention weights (B, 1, H, W)
        """
        return self.spatial(x)


class HighFidelityFocusUnit(nn.Module):
    """
    High-Fidelity Focus Unit (HFFU) (PSA)
    
    Combines channel and spatial polarization for pixel-wise regression
    
    Args:
        dim: Input channel dimension
        reduction: Reduction ratio for channel attention (default: 4)
    """
    
    def __init__(self, dim: int, reduction: int = 4):
        super().__init__()
        
        self.dim = dim
        
        # Channel polarization branch
        self.ch_branch = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True),
            ChannelPolarization(dim, reduction)
        )
        
        # Spatial polarization branch
        self.sp_branch = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True),
            SpatialPolarization(dim)
        )
        
        # Fusion
        self.fusion = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(dim)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            x: (B, C, H, W)
        
        Returns:
            PSA-enhanced features (B, C, H, W)
        """
        residual = x
        
        # Channel polarization
        ch_features = self.ch_branch[:-1](x)  # Before attention
        ch_weight = self.ch_branch[-1](ch_features)  # Attention weights
        ch_out = ch_features * ch_weight
        
        # Spatial polarization
        sp_features = self.sp_branch[:-1](x)  # Before attention
        sp_weight = self.sp_branch[-1](sp_features)  # Attention weights
        sp_out = sp_features * sp_weight
        
        # Combine
        combined = ch_out + sp_out
        output = self.fusion(combined)
        
        return output + residual


# Unit test
if __name__ == '__main__':
    print("=" * 80)
    print("Testing High-Fidelity Focus Unit (HFFU) (PSA)")
    print("=" * 80)
    
    # Test ChannelPolarization
    print("\n1. Testing ChannelPolarization...")
    cp = ChannelPolarization(dim=64, reduction=4)
    x = torch.randn(2, 64, 32, 32)
    weight = cp(x)
    print(f"   Input: {x.shape}")
    print(f"   Channel weights: {weight.shape}")
    assert weight.shape == (2, 64, 1, 1)
    print("   ✅ ChannelPolarization passed!")
    
    # Test SpatialPolarization
    print("\n2. Testing SpatialPolarization...")
    sp = SpatialPolarization(dim=64)
    weight = sp(x)
    print(f"   Input: {x.shape}")
    print(f"   Spatial weights: {weight.shape}")
    assert weight.shape == (2, 1, 32, 32)
    print("   ✅ SpatialPolarization passed!")
    
    # Test HighFidelityFocusUnit
    print("\n3. Testing HighFidelityFocusUnit...")
    psa = HighFidelityFocusUnit(dim=64, reduction=4)
    out = psa(x)
    print(f"   Input: {x.shape}")
    print(f"   Output: {out.shape}")
    assert out.shape == x.shape
    print("   ✅ HighFidelityFocusUnit passed!")
    
    n_params = sum(p.numel() for p in psa.parameters())
    print(f"   Parameters: {n_params / 1e3:.2f}K")
    
    # Test different sizes
    print("\n4. Testing different input sizes...")
    test_sizes = [(1, 32, 64, 64), (2, 128, 32, 32), (4, 256, 16, 16)]
    for size in test_sizes:
        B, C, H, W = size
        psa_test = HighFidelityFocusUnit(dim=C, reduction=4)
        x_test = torch.randn(B, C, H, W)
        out_test = psa_test(x_test)
        assert out_test.shape == x_test.shape
        print(f"   ✅ Size {size} passed!")
    
    print("\n" + "=" * 80)
    print("All tests passed! PSA is ready to use! 🎉")
    print("=" * 80)

