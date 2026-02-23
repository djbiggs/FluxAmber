"""
Fluxamba Network Architecture

完全从头设计的轻量化架构（无预训练）：
- Encoder: Hybrid Mamba Encoder (自己设计)
- Decoder: 轻量化 FPN + 简单上采样
- 目标参数量: ~8M

Author: Fluxamba Team
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Dict, Tuple

from .asg import AnisotropicStructuralGate
from .pmf import PriorModulatedFlow
from .hsr import HierarchicalSpatialRectifier
from .hffu import HighFidelityFocusUnit
from .head import MultiBranchFusionHead


class ConvBNReLU(nn.Module):
    """基础卷积块"""
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class StructuralFluxBlock(nn.Module):
    """
    Hybrid Mamba Block - 核心创新
    
    Architecture:
        Input → SCG → DAM → SAF → PSA → Output
                ↓               ↗
              Skip Connection
    """
    
    def __init__(
        self,
        dim: int,
        use_asg: bool = True,
        use_pmf: bool = True,
        use_hsr: bool = True,
        use_hffu: bool = True,
        dam_config: Optional[Dict] = None
    ):
        super().__init__()
        
        self.dim = dim
        self.use_asg = use_asg
        self.use_pmf = use_pmf
        self.use_hsr = use_hsr
        self.use_hffu = use_hffu
        
        # Default DAM config
        if dam_config is None:
            dam_config = {
                'd_state': 16,
                'd_conv': 4,
                'expand': 2,
                'n_registers': 4,
                'n_directions': 2
            }
        
        # 1. Strip-Coordinate Gate (SCG)
        if use_asg:
            self.asg = AnisotropicStructuralGate(
                dim=dim,
                strip_lengths=[16, 32],
                reduction=8
            )
        
        # 2. Directional-Aware Mamba (DAM)
        if use_pmf:
            self.pmf = PriorModulatedFlow(
                dim=dim,
                **dam_config
            )
        
        # 3. Structure-Aware Fusion (SAF)
        if use_hsr:
            self.hsr = HierarchicalSpatialRectifier(
                dim=dim,
                use_axial=False,
                dilation_rates=[1, 2, 4]
            )
        
        # 4. Polarized Self-Attention (PSA)
        if use_hffu:
            self.hffu = HighFidelityFocusUnit(
                dim=dim,
                reduction=4
            )
        
        # Projection
        self.proj = nn.Conv2d(dim, dim, 1)
        self.norm = nn.LayerNorm(dim)
    
    def forward(self, x):
        """
        Args:
            x: (B, C, H, W)
        
        Returns:
            out: (B, C, H, W)
        """
        identity = x
        
        # 1. SCG
        if self.use_asg:
            x = self.asg(x)
        
        # 2. DAM
        if self.use_pmf:
            x = self.pmf(x)
        
        # 3. SAF
        if self.use_hsr:
            x = self.hsr(x)
        
        # 4. PSA
        if self.use_hffu:
            x = self.hffu(x)
        
        # Projection + Residual
        x = self.proj(x)
        
        # LayerNorm (需要转换维度)
        B, C, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)  # (B, H*W, C)
        x = self.norm(x)
        x = x.transpose(1, 2).reshape(B, C, H, W)
        
        x = x + identity
        
        return x


class HybridMambaStage(nn.Module):
    """Hybrid Mamba Stage - 包含多个 StructuralFluxBlock"""
    
    def __init__(
        self,
        dim: int,
        depth: int,
        use_asg: bool = True,
        use_pmf: bool = True,
        use_hsr: bool = True,
        use_hffu: bool = True,
        dam_config: Optional[Dict] = None
    ):
        super().__init__()
        
        self.blocks = nn.ModuleList([
            StructuralFluxBlock(
                dim=dim,
                use_asg=use_asg,
                use_pmf=use_pmf,
                use_hsr=use_hsr,
                use_hffu=use_hffu,
                dam_config=dam_config
            )
            for _ in range(depth)
        ])
    
    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x


class LightweightEncoder(nn.Module):
    """
    轻量化 Hybrid Mamba Encoder
    
    无预训练，从头训练
    目标参数量: ~5-6M
    """
    
    def __init__(
        self,
        in_channels: int = 3,
        stem_dim: int = 64,
        dims: List[int] = [64, 128, 256, 512],
        depths: List[int] = [2, 2, 4, 2],
        use_asg: bool = True,
        use_pmf: bool = True,
        use_hsr: bool = True,
        use_hffu: bool = True,
        dam_config: Optional[Dict] = None
    ):
        super().__init__()
        
        self.dims = dims
        self.num_stages = len(dims)
        
        # Stem (初始下采样)
        self.stem = nn.Sequential(
            ConvBNReLU(in_channels, stem_dim, 7, 2, 3),  # H/2
            ConvBNReLU(stem_dim, stem_dim, 3, 1, 1),
            nn.MaxPool2d(3, 2, 1)  # H/4
        )
        
        # Stages
        self.stages = nn.ModuleList()
        self.downsample_layers = nn.ModuleList()
        
        in_dim = stem_dim
        for i, (dim, depth) in enumerate(zip(dims, depths)):
            # Downsample (除了第一个stage)
            if i > 0:
                downsample = nn.Sequential(
                    nn.Conv2d(in_dim, dim, 3, 2, 1, bias=False),
                    nn.BatchNorm2d(dim)
                )
            else:
                downsample = nn.Conv2d(in_dim, dim, 1) if in_dim != dim else nn.Identity()
            
            self.downsample_layers.append(downsample)
            
            # Stage
            stage = HybridMambaStage(
                dim=dim,
                depth=depth,
                use_asg=use_asg,
                use_pmf=use_pmf,
                use_hsr=use_hsr,
                use_hffu=use_hffu,
                dam_config=dam_config
            )
            self.stages.append(stage)
            
            in_dim = dim
    
    def forward(self, x):
        """
        Args:
            x: (B, 3, H, W)
        
        Returns:
            features: List of (B, C_i, H_i, W_i) for each stage
        """
        # Stem
        x = self.stem(x)  # (B, 64, H/4, W/4)
        
        # Stages
        features = []
        for downsample, stage in zip(self.downsample_layers, self.stages):
            x = downsample(x)
            x = stage(x)
            features.append(x)
        
        return features


class LightweightDecoder(nn.Module):
    """
    轻量化 FPN Decoder + 简单上采样
    
    目标参数量: ~1-2M
    """
    
    def __init__(
        self,
        encoder_dims: List[int] = [64, 128, 256, 512],
        decoder_dim: int = 256
    ):
        super().__init__()
        
        self.encoder_dims = encoder_dims
        self.decoder_dim = decoder_dim
        
        # Lateral connections (1x1 conv to reduce channels)
        self.lateral_convs = nn.ModuleList([
            nn.Conv2d(dim, decoder_dim, 1)
            for dim in encoder_dims
        ])
        
        # FPN fusion (3x3 conv)
        self.fpn_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(decoder_dim, decoder_dim, 3, 1, 1, bias=False),
                nn.BatchNorm2d(decoder_dim),
                nn.ReLU(inplace=True)
            )
            for _ in encoder_dims
        ])
    
    def forward(self, features):
        """
        Args:
            features: List of encoder features [C1, C2, C3, C4]
        
        Returns:
            fpn_features: List of FPN features
        """
        # Lateral connections
        laterals = [
            lateral_conv(feat)
            for lateral_conv, feat in zip(self.lateral_convs, features)
        ]
        
        # Top-down pathway
        fpn_features = []
        for i in range(len(laterals) - 1, -1, -1):
            if i == len(laterals) - 1:
                # Top layer
                fpn_feat = laterals[i]
            else:
                # Upsample and add
                fpn_feat = F.interpolate(
                    fpn_feat,
                    size=laterals[i].shape[2:],
                    mode='bilinear',
                    align_corners=False
                )
                fpn_feat = fpn_feat + laterals[i]
            
            # Refine
            fpn_feat = self.fpn_convs[i](fpn_feat)
            fpn_features.insert(0, fpn_feat)
        
        return fpn_features


class Fluxamba(nn.Module):
    """
    SegLine-v2 轻量化完整网络
    
    Architecture:
        Input → Encoder (Hybrid Mamba) → Decoder (FPN) → Head → Output
    
    Target: ~8M parameters
    """
    
    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 1,
        stem_dim: int = 64,
        encoder_dims: List[int] = [64, 128, 256, 512],
        encoder_depths: List[int] = [2, 2, 4, 2],
        decoder_dim: int = 256,
        head_dim: int = 64,
        use_asg: bool = True,
        use_pmf: bool = True,
        use_hsr: bool = True,
        use_hffu: bool = True,
        dam_config: Optional[Dict] = None
    ):
        super().__init__()
        
        self.in_channels = in_channels
        self.num_classes = num_classes
        
        # Encoder
        self.encoder = LightweightEncoder(
            in_channels=in_channels,
            stem_dim=stem_dim,
            dims=encoder_dims,
            depths=encoder_depths,
            use_asg=use_asg,
            use_pmf=use_pmf,
            use_hsr=use_hsr,
            use_hffu=use_hffu,
            dam_config=dam_config
        )
        
        # Decoder (FPN-based)
        self.decoder = LightweightDecoder(
            encoder_dims=encoder_dims,
            decoder_dim=decoder_dim
        )
        
        # Head (接收 Decoder 输出的特征列表)
        # Decoder 输出 4 个相同通道数的特征: [decoder_dim, decoder_dim, decoder_dim, decoder_dim]
        self.head = MultiBranchFusionHead(
            in_channels=[decoder_dim] * 4,  # 4 个 decoder_dim
            num_classes=num_classes,
            hidden_dim=head_dim
        )
    
    def forward(self, x):
        """
        Args:
            x: (B, 3, H, W)
        
        Returns:
            out: (B, num_classes, H, W)
        """
        input_size = x.shape[2:]
        
        # Encoder
        features = self.encoder(x)
        # features: [C1, C2, C3, C4] from 4 stages
        
        # Decoder (FPN)
        fpn_features = self.decoder(features)
        # fpn_features: [F1, F2, F3, F4] 都是 decoder_dim 通道
        
        # Head (传入所有 FPN 特征进行多尺度融合)
        out = self.head(fpn_features, output_size=input_size)
        
        return out
    
    def get_param_count(self) -> Dict[str, int]:
        """获取各模块参数量"""
        def count_params(module):
            return sum(p.numel() for p in module.parameters())
        
        stem_params = count_params(self.encoder.stem)
        encoder_params = sum(count_params(stage) for stage in self.encoder.stages)
        decoder_params = count_params(self.decoder)
        head_params = count_params(self.head)
        
        total_params = stem_params + encoder_params + decoder_params + head_params
        
        return {
            'stem': stem_params,
            'encoder': encoder_params,
            'decoder': decoder_params,
            'head': head_params,
            'total': total_params
        }


# Example usage
if __name__ == '__main__':
    # Test model
    model = Fluxamba(
        in_channels=3,
        num_classes=1,
        stem_dim=64,
        encoder_dims=[64, 128, 256, 512],
        encoder_depths=[2, 2, 4, 2],
        decoder_dim=256,
        head_dim=64
    )
    
    # Test forward pass
    x = torch.randn(2, 3, 512, 512)
    out = model(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {out.shape}")
    
    # Parameter count
    param_count = model.get_param_count()
    print(f"\n📊 Parameter Count:")
    print("=" * 60)
    print(f"  Stem:    {param_count['stem']:>10,} ({param_count['stem']/1e6:>6.2f}M)")
    print(f"  Encoder: {param_count['encoder']:>10,} ({param_count['encoder']/1e6:>6.2f}M)")
    print(f"  Decoder: {param_count['decoder']:>10,} ({param_count['decoder']/1e6:>6.2f}M)")
    print(f"  Head:    {param_count['head']:>10,} ({param_count['head']/1e6:>6.2f}M)")
    print("  " + "-" * 58)
    print(f"  Total:   {param_count['total']:>10,} ({param_count['total']/1e6:>6.2f}M)")
    
    print("\n✅ Lightweight network test passed!")

