"""
Fluxamba: Flux-guided Mamba for Linear Structure Segmentation

Core Modules (Paper Nomenclature):
- ASG: Anisotropic Structural Gate (formerly SCG)
- PMF: Prior-Modulated Flow (formerly ASM/DAM-adaptive)
- HSR: Hierarchical Spatial Rectifier (formerly SAF)
- HFFU: High-Fidelity Focus Unit (formerly PSA)
- BMF: Boundary-Modulated Fusion Head (formerly DynamicAlignedBoundaryHead)

"""

from typing import Optional, Dict, Any

from .asg import AnisotropicStructuralGate
from .dam import DirectionalAwareMamba, SimpleMambaBlock
from .pmf import PriorModulatedFlow
from .hsr import HierarchicalSpatialRectifier
from .hffu import HighFidelityFocusUnit
from .bmf import BoundaryModulatedFusionHead
from .head import MultiBranchFusionHead
from .head_mfs import MFSHead
from .fluxamba_net import Fluxamba


# Model variants configuration
MODEL_VARIANTS = {
    'tiny': {
        'stem_dim': 32,
        'encoder_dims': [32, 64, 128, 256],
        'encoder_depths': [1, 1, 2, 1],  # ~3.39M params
        'decoder_dim': 128,
        'head_dim': 32,
    },
    'small': {
        'stem_dim': 48,
        'encoder_dims': [48, 96, 192, 384],
        'encoder_depths': [2, 2, 3, 2],
        'decoder_dim': 192,
        'head_dim': 48,
    },
    'base': {
        'stem_dim': 64,
        'encoder_dims': [64, 128, 256, 512],
        'encoder_depths': [2, 2, 4, 2],
        'decoder_dim': 256,
        'head_dim': 64,
    },
    'large': {
        'stem_dim': 96,
        'encoder_dims': [96, 192, 384, 768],
        'encoder_depths': [2, 3, 6, 3],
        'decoder_dim': 384,
        'head_dim': 96,
    },
}


def build_model(
    variant: str = 'tiny',
    num_classes: int = 1,
    use_asg: bool = True,
    use_pmf: bool = True,
    use_hsr: bool = True,
    use_hffu: bool = True,
    pmf_config: Optional[Dict] = None,
    **kwargs
) -> Fluxamba:
    """
    Build Fluxamba model
    
    Args:
        variant: Model variant ('tiny', 'small', 'base')
        num_classes: Number of output classes (default: 1 for binary segmentation)
        use_asg: Enable Anisotropic Structural Gate module (default: True)
        use_pmf: Enable Prior-Modulated Flow module (default: True)
        use_hsr: Enable Hierarchical Spatial Rectifier module (default: True)
        use_hffu: Enable High-Fidelity Focus Unit module (default: True)
        pmf_config: Custom PMF (Prior-Modulated Flow) configuration
        **kwargs: Additional arguments
    
    Returns:
        Fluxamba model instance
    
    Example:
        >>> model = build_model('tiny', num_classes=1)
        >>> x = torch.randn(1, 3, 512, 512)
        >>> out = model(x)
        >>> print(out.shape)  # torch.Size([1, 1, 512, 512])
    """
    if variant not in MODEL_VARIANTS:
        raise ValueError(f"Unknown variant: {variant}. Choose from {list(MODEL_VARIANTS.keys())}")
    
    config = MODEL_VARIANTS[variant].copy()
    
    # Default PMF config
    if pmf_config is None:
        pmf_config = {
            'd_state': 16,
            'd_conv': 4,
            'expand': 2,
            'n_registers': 4,
        }
    
    model = Fluxamba(
        num_classes=num_classes,
        stem_dim=config['stem_dim'],
        encoder_dims=config['encoder_dims'],
        encoder_depths=config['encoder_depths'],
        decoder_dim=config['decoder_dim'],
        head_dim=config['head_dim'],
        use_asg=use_asg,    # ASG: Anisotropic Structural Gate (default ON)
        use_pmf=use_pmf,    # PMF: Prior-Modulated Flow (default ON)
        use_hsr=use_hsr,    # HSR: Hierarchical Spatial Rectifier (default ON)
        use_hffu=use_hffu,  # HFFU: High-Fidelity Focus Unit (default ON)
        dam_config=pmf_config,
        **kwargs
    )
    
    return model


__all__ = [
    # Main model
    'Fluxamba',
    'build_model',
    
    # Core modules (paper nomenclature)
    'AnisotropicStructuralGate',   # ASG
    'PriorModulatedFlow',          # PMF
    'HierarchicalSpatialRectifier', # HSR
    'HighFidelityFocusUnit',       # HFFU
    'BoundaryModulatedFusionHead', # BMF
    
    # Supporting modules
    'DirectionalAwareMamba',
    'SimpleMambaBlock',
    'MultiBranchFusionHead',
    'MFSHead',
    
    # Configuration
    'MODEL_VARIANTS',
]
