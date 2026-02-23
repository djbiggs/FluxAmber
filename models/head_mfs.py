"""
MFS (Multi-Feature Fusion Segmentation) Head
Adapted from SCSegamba for SegLine-v2 framework.

Original Authors: Hui Liu
Github: https://github.com/Karl1109
Email: liuhui@ieee.org
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def normal_init(module, mean=0, std=1, bias=0):
    if hasattr(module, 'weight') and module.weight is not None:
        nn.init.normal_(module.weight, mean, std)
    if hasattr(module, 'bias') and module.bias is not None:
        nn.init.constant_(module.bias, bias)


def constant_init(module, val, bias=0):
    if hasattr(module, 'weight') and module.weight is not None:
        nn.init.constant_(module.weight, val)
    if hasattr(module, 'bias') and module.bias is not None:
        nn.init.constant_(module.bias, bias)


# ======================= DySample =======================
class DySample(nn.Module):
    """Dynamic Upsampling module from DySample.
    GitHub: https://github.com/tiny-smart/dysample
    """
    def __init__(self, in_channels, scale=2, style='lp', groups=4, dyscope=False):
        super().__init__()
        self.scale = scale
        self.style = style
        self.groups = groups
        assert style in ['lp', 'pl']
        if style == 'pl':
            assert in_channels >= scale ** 2 and in_channels % scale ** 2 == 0
        assert in_channels >= groups and in_channels % groups == 0

        if style == 'pl':
            in_channels = in_channels // scale ** 2
            out_channels = 2 * groups
        else:
            out_channels = 2 * groups * scale ** 2

        self.offset = nn.Conv2d(in_channels, out_channels, 1)
        normal_init(self.offset, std=0.001)
        if dyscope:
            self.scope = nn.Conv2d(in_channels, out_channels, 1, bias=False)
            constant_init(self.scope, val=0.)

        self.register_buffer('init_pos', self._init_pos())

    def _init_pos(self):
        h = torch.arange((-self.scale + 1) / 2, (self.scale - 1) / 2 + 1) / self.scale
        return torch.stack(torch.meshgrid([h, h], indexing='ij')).transpose(1, 2).repeat(1, self.groups, 1).reshape(1, -1, 1, 1)

    def sample(self, x, offset):
        B, _, H, W = offset.shape
        offset = offset.view(B, 2, -1, H, W)
        coords_h = torch.arange(H) + 0.5
        coords_w = torch.arange(W) + 0.5
        coords = torch.stack(torch.meshgrid([coords_w, coords_h], indexing='ij')
                             ).transpose(1, 2).unsqueeze(1).unsqueeze(0).type(x.dtype).to(x.device)
        normalizer = torch.tensor([W, H], dtype=x.dtype, device=x.device).view(1, 2, 1, 1, 1)
        coords = 2 * (coords + offset) / normalizer - 1
        coords = F.pixel_shuffle(coords.reshape(B, -1, H, W), self.scale).reshape(
            B, 2, -1, self.scale * H, self.scale * W).permute(0, 2, 3, 4, 1).contiguous().flatten(0, 1)
        return F.grid_sample(x.reshape(B * self.groups, -1, H, W), coords, mode='bilinear',
                             align_corners=False, padding_mode="border").reshape(B, -1, self.scale * H, self.scale * W)

    def forward_lp(self, x):
        if hasattr(self, 'scope'):
            offset = self.offset(x) * self.scope(x).sigmoid() * 0.5 + self.init_pos
        else:
            offset = self.offset(x) * 0.25 + self.init_pos
        return self.sample(x, offset)

    def forward_pl(self, x):
        x_ = F.pixel_shuffle(x, self.scale)
        if hasattr(self, 'scope'):
            offset = F.pixel_unshuffle(self.offset(x_) * self.scope(x_).sigmoid(), self.scale) * 0.5 + self.init_pos
        else:
            offset = F.pixel_unshuffle(self.offset(x_), self.scale) * 0.25 + self.init_pos
        return self.sample(x, offset)

    def forward(self, x):
        if self.style == 'pl':
            return self.forward_pl(x)
        return self.forward_lp(x)


# ======================= BottConv & GBC =======================
class BottConv(nn.Module):
    """Bottleneck Convolution: pointwise -> depthwise -> pointwise."""
    def __init__(self, in_channels, out_channels, mid_channels, kernel_size, stride=1, padding=0, bias=True):
        super(BottConv, self).__init__()
        self.pointwise_1 = nn.Conv2d(in_channels, mid_channels, 1, bias=bias)
        self.depthwise = nn.Conv2d(mid_channels, mid_channels, kernel_size, stride, padding, groups=mid_channels, bias=False)
        self.pointwise_2 = nn.Conv2d(mid_channels, out_channels, 1, bias=False)

    def forward(self, x):
        x = self.pointwise_1(x)
        x = self.depthwise(x)
        x = self.pointwise_2(x)
        return x


def get_norm_layer(norm_type, channels, num_groups):
    if norm_type == 'GN':
        return nn.GroupNorm(num_groups=num_groups, num_channels=channels)
    else:
        return nn.InstanceNorm2d(channels)


class GBC(nn.Module):
    """Group Bottleneck Convolution module."""
    def __init__(self, in_channels, norm_type='GN'):
        super(GBC, self).__init__()

        self.block1 = nn.Sequential(
            BottConv(in_channels, in_channels, in_channels // 8, 3, 1, 1),
            get_norm_layer(norm_type, in_channels, max(1, in_channels // 16)),
            nn.ReLU()
        )

        self.block2 = nn.Sequential(
            BottConv(in_channels, in_channels, in_channels // 8, 3, 1, 1),
            get_norm_layer(norm_type, in_channels, max(1, in_channels // 16)),
            nn.ReLU()
        )

        self.block3 = nn.Sequential(
            BottConv(in_channels, in_channels, in_channels // 8, 1, 1, 0),
            get_norm_layer(norm_type, in_channels, max(1, in_channels // 16)),
            nn.ReLU()
        )

        self.block4 = nn.Sequential(
            BottConv(in_channels, in_channels, in_channels // 8, 1, 1, 0),
            get_norm_layer(norm_type, in_channels, max(1, min(16, in_channels))),
            nn.ReLU()
        )

    def forward(self, x):
        residual = x

        x1 = self.block1(x)
        x1 = self.block2(x1)
        x2 = self.block3(x)
        x = x1 * x2
        x = self.block4(x)

        return x + residual


# ======================= MLP =======================
class MLP(nn.Module):
    """Simple linear projection layer."""
    def __init__(self, input_dim, embed_dim):
        super().__init__()
        self.proj = nn.Linear(input_dim, embed_dim)

    def forward(self, x):
        return self.proj(x)


# ======================= MFSHead =======================
class MFSHead(nn.Module):
    """
    Multi-Feature Fusion Segmentation Head.
    
    Adapted for SegLine-v2 framework from SCSegamba.
    
    Args:
        in_channels: List of input channel numbers from decoder at each scale
        num_classes: Number of output classes (1 for binary segmentation)
        embedding_dim: Embedding dimension for feature projection (default: 64)
    """
    def __init__(self, in_channels, num_classes=1, embedding_dim=64, hidden_dim=None):
        super(MFSHead, self).__init__()
        
        # Allow hidden_dim as alias for embedding_dim for consistency
        if hidden_dim is not None:
            embedding_dim = hidden_dim
        
        self.embedding_dim = embedding_dim
        self.num_classes = num_classes
        self.num_scales = len(in_channels)
        
        # Create linear projections for each scale
        # in_channels is expected to be [decoder_dim, decoder_dim, decoder_dim, decoder_dim]
        # Typically all the same value from the decoder
        self.linear_projections = nn.ModuleList()
        for ch in in_channels:
            self.linear_projections.append(MLP(input_dim=ch, embed_dim=embedding_dim))
        
        # Fusion modules
        concat_dim = embedding_dim * self.num_scales
        self.gbc_fusion = GBC(concat_dim, norm_type='GN')
        self.gn_fusion = nn.GroupNorm(num_channels=concat_dim, num_groups=max(1, concat_dim // 16))
        self.linear_fuse = BottConv(concat_dim, embedding_dim, max(1, embedding_dim // 8), kernel_size=1, padding=0, stride=1)
        
        # Final prediction layers
        self.linear_pred = BottConv(embedding_dim, num_classes, max(1, num_classes), kernel_size=1)
        self.linear_pred_final = nn.Conv2d(num_classes, num_classes, kernel_size=1)
        self.dropout = nn.Dropout(p=0.1)

    def forward(self, features, output_size=None):
        """
        Args:
            features: List of feature maps from decoder, ordered from deepest to shallowest
                      [f4, f3, f2, f1] where f4 is smallest and f1 is largest
            output_size: Optional tuple (H, W) for final output resolution
                      
        Returns:
            Segmentation logits of shape [B, num_classes, H, W]
        """
        if not isinstance(features, (list, tuple)):
            # Single feature map case - replicate for all scales
            features = [features] * self.num_scales
        
        # Ensure we have the right number of features
        assert len(features) == self.num_scales, f"Expected {self.num_scales} features, got {len(features)}"
        
        # Find the largest feature map size (last one is typically largest)
        target_size = features[-1].shape[2:]  # (H, W) of the largest feature
        
        projected_features = []
        
        for i, (feat, proj) in enumerate(zip(features, self.linear_projections)):
            b, c, h, w = feat.shape
            # Reshape: (B, C, H, W) -> (B, H*W, C)
            feat_flat = feat.reshape(b, c, h * w).permute(0, 2, 1)
            # Project: (B, H*W, C) -> (B, H*W, embed_dim)
            feat_proj = proj(feat_flat)
            # Reshape back: (B, H*W, embed_dim) -> (B, embed_dim, H, W)
            feat_proj = feat_proj.permute(0, 2, 1).reshape(b, self.embedding_dim, h, w)
            # Upsample to match largest resolution using bilinear interpolation
            if feat_proj.shape[2:] != target_size:
                feat_proj = F.interpolate(feat_proj, size=target_size, mode='bilinear', align_corners=False)
            projected_features.append(feat_proj)
        
        # Concatenate all upsampled features
        out_concat = torch.cat(projected_features, dim=1)
        
        # Apply GBC fusion
        out_fused = self.gbc_fusion(out_concat)
        out_fused = self.linear_fuse(out_fused)
        
        # Apply dropout and prediction
        out_fused = self.dropout(out_fused)
        x = self.linear_pred(out_fused)
        x = self.linear_pred_final(x)
        
        # Final upsampling to output_size
        if output_size is not None:
            x = F.interpolate(x, size=output_size, mode='bilinear', align_corners=False)
        
        return x


def build_mfs_head(in_channels, num_classes=1, embedding_dim=64, hidden_dim=None):
    """Factory function to build MFS head."""
    return MFSHead(
        in_channels=in_channels,
        num_classes=num_classes,
        embedding_dim=embedding_dim,
        hidden_dim=hidden_dim,
    )
