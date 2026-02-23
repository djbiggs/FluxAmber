"""
Directional-Aware Mamba (DAM)

Reference:
- Objectness Scan: "Objectness Scan for Efficient Vision Mamba" (2025)
- Mamba-Reg: CVPR 2025, "Vision Mamba Also Needs Registers"
- Mamba: "Mamba: Linear-Time Sequence Modeling with Selective State Spaces"

Innovation:
- Objectness-guided scanning (foreground-priority)
- Mamba-Reg (register tokens for stability)
- Adaptive direction selection


"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple
from einops import rearrange, repeat

# Lazy import to avoid transformers initialization blocking
# Direct import from modules to bypass __init__.py which triggers transformers
_MAMBA_CLASS = None
_selective_scan_fn = None
_MAMBA_IMPORT_ATTEMPTED = False

def _get_mamba_class():
    """
    Lazy import Mamba - only import when actually needed, bypassing __init__.py
    
    Uses process isolation to avoid blocking on transformers initialization.
    Falls back to direct import with environment variables if process isolation fails.
    """
    global _MAMBA_CLASS, _selective_scan_fn, _MAMBA_IMPORT_ATTEMPTED
    
    if _MAMBA_IMPORT_ATTEMPTED:
        return _MAMBA_CLASS, _selective_scan_fn
    
    _MAMBA_IMPORT_ATTEMPTED = True
    
    # Strategy 1: Try process isolation first (most reliable for avoiding blocking)
    # This is especially important when transformers is already imported or cache is large
    try:
        from models.dam_import_with_timeout import get_mamba_class_with_timeout
        _MAMBA_CLASS, _selective_scan_fn = get_mamba_class_with_timeout(timeout=15.0)
        if _MAMBA_CLASS is not None:
            return _MAMBA_CLASS, _selective_scan_fn
    except (ImportError, Exception) as e:
        # Process isolation not available or failed, try direct import
        pass
    
    # Strategy 2: Direct import with environment variables (fallback)
    # This may still block if transformers is already imported or cache is large
    try:
        # Set environment variables to disable transformers cache scanning
        # This prevents blocking during import when transformers scans model directories
        import os
        original_env = {}
        env_vars_to_disable = [
            'HF_HOME',
            'TRANSFORMERS_CACHE',
            'HF_DATASETS_CACHE',
            'HUGGINGFACE_HUB_CACHE',
        ]
        
        # Save original values and temporarily disable cache directories
        for var in env_vars_to_disable:
            original_env[var] = os.environ.get(var, None)
            # Set to a temporary directory to avoid scanning large cache directories
            os.environ[var] = '/tmp/hf_cache_disable'
        
        try:
            # Direct import from modules to avoid __init__.py which triggers transformers
            # This bypasses mamba_ssm/__init__.py and directly imports the Mamba class
            import importlib
            
            # Try to import with timeout protection
            # If transformers is already imported, we can't prevent the blocking
            # But we can try to minimize the impact
            mamba_module = importlib.import_module('mamba_ssm.modules.mamba')
            _MAMBA_CLASS = mamba_module.Mamba
            # Import selective_scan_fn separately
            try:
                scan_module = importlib.import_module('mamba_ssm.ops.selective_scan_interface')
                _selective_scan_fn = scan_module.selective_scan_fn
            except (ImportError, AttributeError):
                _selective_scan_fn = None
            return _MAMBA_CLASS, _selective_scan_fn
        finally:
            # Restore original environment variables
            for var, original_value in original_env.items():
                if original_value is not None:
                    os.environ[var] = original_value
                elif var in os.environ:
                    del os.environ[var]
    except (ImportError, FileNotFoundError, OSError, ModuleNotFoundError, AttributeError) as e:
        # Direct import failed, mark as unavailable
        print(f"Warning: mamba_ssm not available ({type(e).__name__}: {e}). Using fallback implementation.")
        _MAMBA_CLASS = None
        _selective_scan_fn = None
        return None, None

# Don't import at module level - will import lazily when needed
MAMBA_AVAILABLE = None  # Will be determined on first use
Mamba = None  # Will be set lazily
selective_scan_fn = None  # Will be set lazily


class SimpleMambaBlock(nn.Module):
    """
    Simplified Mamba Block (fallback if mamba_ssm not installed)
    
    This is a placeholder that maintains the same interface.
    For production, please install mamba_ssm.
    """
    
    def __init__(self, d_model, d_state=16, expand=2):
        super().__init__()
        self.d_model = d_model
        self.d_inner = d_model * expand
        
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        self.conv1d = nn.Conv1d(
            self.d_inner, 
            self.d_inner, 
            kernel_size=4, 
            padding=3, 
            groups=self.d_inner
        )
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)
        self.act = nn.SiLU()
    
    def forward(self, x):
        """
        Args:
            x: (B, L, D)
        Returns:
            (B, L, D)
        """
        B, L, D = x.shape
        
        # Project
        xz = self.in_proj(x)  # (B, L, 2*d_inner)
        x, z = xz.chunk(2, dim=-1)  # Each (B, L, d_inner)
        
        # Conv1D (needs (B, C, L))
        x = x.permute(0, 2, 1)  # (B, d_inner, L)
        x = self.conv1d(x)[:, :, :L]  # (B, d_inner, L)
        x = x.permute(0, 2, 1)  # (B, L, d_inner)
        
        # Activation and gate
        x = self.act(x) * self.act(z)
        
        # Output projection
        return self.out_proj(x)


class ObjectnessPredictor(nn.Module):
    """
    Lightweight CNN to predict foreground objectness
    
    Used to guide scanning order: foreground pixels scanned first
    """
    
    def __init__(self, dim: int):
        super().__init__()
        
        self.predictor = nn.Sequential(
            nn.Conv2d(dim, dim // 4, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(dim // 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim // 4, 1, kernel_size=1),
            nn.Sigmoid()
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, H, W)
        Returns:
            objectness: (B, 1, H, W) in range [0, 1]
        """
        return self.predictor(x)


class DirectionSelector(nn.Module):
    """
    Select which scanning directions to use
    
    Output: Weights for different directions (softmax normalized)
    """
    
    def __init__(self, dim: int, n_directions: int = 2):
        super().__init__()
        
        self.selector = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(1),
            nn.Linear(dim, n_directions),
            nn.Softmax(dim=-1)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, H, W)
        Returns:
            weights: (B, n_directions)
        """
        return self.selector(x)


class DirectionalAwareMamba(nn.Module):
    """
    Directional-Aware Mamba (DAM) - Main Innovation
    
    Key Features:
    1. Objectness-guided scanning (foreground-priority)
    2. Mamba-Reg (register tokens for stability)
    3. Adaptive direction selection
    
    Innovation:
    - Different from SASS (SCSegamba): Uses objectness instead of serpentine
    - Adds register tokens (Mamba-Reg, CVPR 2025)
    - Adaptive (not fixed 4 directions)
    
    Args:
        dim: Input channel dimension
        d_state: Mamba state dimension
        d_conv: Conv kernel size for Mamba
        expand: Expansion ratio for Mamba
        n_registers: Number of register tokens
        n_directions: Number of scanning directions (default: 2)
    """
    
    def __init__(
        self,
        dim: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        n_registers: int = 4,
        n_directions: int = 2
    ):
        super().__init__()
        
        self.dim = dim
        self.n_registers = n_registers
        self.n_directions = n_directions
        
        # Shared Mamba block
        # Note: mamba_ssm requires CUDA, use fallback on CPU
        # Lazy import Mamba only when needed to avoid transformers blocking
        Mamba_class, _ = _get_mamba_class()
        mamba_available = Mamba_class is not None
        use_real_mamba = mamba_available and torch.cuda.is_available()
        
        if use_real_mamba:
            try:
                self.mamba = Mamba_class(
                    d_model=dim,
                    d_state=d_state,
                    d_conv=d_conv,
                    expand=expand
                )
                self.use_real_mamba = True
            except Exception as e:
                print(f"Warning: Failed to initialize Mamba ({e}), using fallback")
                self.mamba = SimpleMambaBlock(
                    d_model=dim,
                    d_state=d_state,
                    expand=expand
                )
                self.use_real_mamba = False
        else:
            if not torch.cuda.is_available():
                print("Info: Running on CPU, using SimpleMambaBlock (fallback)")
            else:
                print("Info: mamba_ssm not available, using SimpleMambaBlock (fallback)")
            self.mamba = SimpleMambaBlock(
                d_model=dim,
                d_state=d_state,
                expand=expand
            )
            self.use_real_mamba = False
        
        # Objectness predictor
        self.objectness_predictor = ObjectnessPredictor(dim)
        
        # Direction selector
        self.direction_selector = DirectionSelector(dim, n_directions)
        
        # Register tokens (Mamba-Reg)
        self.register_tokens = nn.Parameter(
            torch.randn(1, n_registers, dim) * 0.02
        )
        
        # Layer norm
        self.norm = nn.LayerNorm(dim)
    
    def generate_scan_order(
        self,
        H: int,
        W: int,
        direction: int,
        objectness: torch.Tensor
    ) -> torch.Tensor:
        """
        Generate scan order with objectness-guided priority
        
        Args:
            H, W: Feature map size
            direction: 0=horizontal, 1=vertical, 2=diagonal, ...
            objectness: (B, H*W) foreground scores
        
        Returns:
            scan_order: (B, H*W) indices
        """
        B, L = objectness.shape
        device = objectness.device
        
        # Base scan order (direction-dependent)
        if direction == 0:  # Horizontal (left-to-right, top-to-bottom)
            base_order = torch.arange(L, device=device).view(1, L).expand(B, L)
        elif direction == 1:  # Vertical (top-to-bottom, left-to-right)
            base_order = torch.arange(L, device=device).view(H, W).t().reshape(1, L).expand(B, L)
        else:
            # Diagonal or other patterns
            base_order = torch.arange(L, device=device).view(1, L).expand(B, L)
        
        # Combine objectness and base order
        # Higher objectness = scanned earlier
        # Add small base_order influence to preserve some spatial coherence
        priority_scores = objectness + 0.1 * (1.0 - base_order.float() / L)
        
        # Sort by priority (descending)
        scan_order = torch.argsort(priority_scores, dim=-1, descending=True)
        
        return scan_order
    
    def insert_registers(
        self,
        x: torch.Tensor,
        positions: Optional[list] = None
    ) -> torch.Tensor:
        """
        Insert register tokens into sequence
        
        Args:
            x: (B, L, C)
            positions: Positions to insert registers (if None, uniform)
        
        Returns:
            x_with_registers: (B, L + n_registers, C)
        """
        B, L, C = x.shape
        
        if positions is None:
            # Uniform insertion
            interval = L // (self.n_registers + 1)
            positions = [(i + 1) * interval for i in range(self.n_registers)]
        
        # Expand registers
        registers = self.register_tokens.expand(B, -1, -1)
        
        # Insert one by one
        x_with_reg = x
        offset = 0
        for i, pos in enumerate(positions):
            actual_pos = pos + offset
            x_with_reg = torch.cat([
                x_with_reg[:, :actual_pos],
                registers[:, i:i+1],
                x_with_reg[:, actual_pos:]
            ], dim=1)
            offset += 1
        
        return x_with_reg
    
    def remove_registers(
        self,
        x: torch.Tensor,
        positions: Optional[list] = None
    ) -> torch.Tensor:
        """
        Remove register tokens from sequence
        
        Args:
            x: (B, L + n_registers, C)
            positions: Positions where registers were inserted
        
        Returns:
            x_without_registers: (B, L, C)
        """
        B, L_with_reg, C = x.shape
        L = L_with_reg - self.n_registers
        
        if positions is None:
            interval = L // (self.n_registers + 1)
            positions = [(i + 1) * interval for i in range(self.n_registers)]
        
        # Create mask (initially all True)
        mask = torch.ones(L_with_reg, dtype=torch.bool, device=x.device)
        
        # Mark register positions (considering they were inserted with offset)
        for i, pos in enumerate(positions):
            actual_pos = pos + i  # Each insertion shifts subsequent positions by 1
            if actual_pos < L_with_reg:
                mask[actual_pos] = False
        
        # Remove
        return x[:, mask, :]
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            x: (B, C, H, W)
        
        Returns:
            output: (B, C, H, W)
        """
        B, C, H, W = x.shape
        L = H * W
        device = x.device
        
        # 1. Predict objectness
        objectness = self.objectness_predictor(x)  # (B, 1, H, W)
        objectness_flat = objectness.view(B, L)  # (B, L)
        
        # 2. Select directions
        direction_weights = self.direction_selector(x)  # (B, n_directions)
        
        # 3. Process each direction
        outputs = []
        
        for d in range(self.n_directions):
            # Generate scan order
            scan_order = self.generate_scan_order(H, W, d, objectness_flat)
            
            # Flatten and reorder
            x_flat = x.view(B, C, L).permute(0, 2, 1)  # (B, L, C)
            
            # Gather according to scan order
            batch_idx = torch.arange(B, device=x.device)[:, None].expand(B, L)
            x_scanned = x_flat[batch_idx, scan_order]  # (B, L, C)
            
            # Insert registers
            x_with_reg = self.insert_registers(x_scanned)  # (B, L+n_reg, C)
            
            # Normalize
            x_normed = self.norm(x_with_reg)
            
            # Mamba processing
            x_mamba = self.mamba(x_normed)  # (B, L+n_reg, C)
            
            # Remove registers
            x_processed = self.remove_registers(x_mamba)  # (B, L, C)
            
            # Restore original order
            inverse_order = torch.argsort(scan_order, dim=-1)
            x_restored = x_processed[batch_idx, inverse_order]  # (B, L, C)
            
            # Reshape back
            x_restored = x_restored.permute(0, 2, 1).view(B, C, H, W)
            
            outputs.append(x_restored)
        
        # 4. Weighted fusion of all directions
        output = sum(
            w[:, None, None, None] * out
            for w, out in zip(direction_weights.unbind(dim=1), outputs)
        )
        
        return output


# Unit test
if __name__ == '__main__':
    print("=" * 80)
    print("Testing Directional-Aware Mamba (DAM)")
    print("=" * 80)
    
    # Test ObjectnessPredictor
    print("\n1. Testing ObjectnessPredictor...")
    op = ObjectnessPredictor(dim=64)
    x = torch.randn(2, 64, 32, 32)
    obj = op(x)
    print(f"   Input: {x.shape}")
    print(f"   Objectness: {obj.shape}")
    assert obj.shape == (2, 1, 32, 32)
    assert (obj >= 0).all() and (obj <= 1).all()
    print("   ✅ ObjectnessPredictor passed!")
    
    # Test DirectionSelector
    print("\n2. Testing DirectionSelector...")
    ds = DirectionSelector(dim=64, n_directions=2)
    weights = ds(x)
    print(f"   Input: {x.shape}")
    print(f"   Direction weights: {weights.shape}")
    print(f"   Weights: {weights}")
    assert weights.shape == (2, 2)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(2))
    print("   ✅ DirectionSelector passed!")
    
    # Test DirectionalAwareMamba
    print("\n3. Testing DirectionalAwareMamba...")
    dam = DirectionalAwareMamba(
        dim=64,
        d_state=16,
        d_conv=4,
        expand=2,
        n_registers=4,
        n_directions=2
    )
    out = dam(x)
    print(f"   Input: {x.shape}")
    print(f"   Output: {out.shape}")
    assert out.shape == x.shape
    print("   ✅ DirectionalAwareMamba passed!")
    
    n_params = sum(p.numel() for p in dam.parameters())
    print(f"   Parameters: {n_params / 1e6:.2f}M")
    
    # Test different sizes
    print("\n4. Testing different input sizes...")
    test_sizes = [(1, 64, 16, 16), (2, 128, 32, 32)]
    for size in test_sizes:
        B, C, H, W = size
        dam_test = DirectionalAwareMamba(dim=C, n_registers=2, n_directions=2)
        x_test = torch.randn(B, C, H, W)
        out_test = dam_test(x_test)
        assert out_test.shape == x_test.shape
        print(f"   ✅ Size {size} passed!")
    
    print("\n" + "=" * 80)
    print("All tests passed! DAM is ready to use! 🎉")
    print("=" * 80)
    
    Mamba_class, _ = _get_mamba_class()
    if Mamba_class is None:
        print("\n⚠️  Warning: Using fallback Mamba implementation.")
        print("   For production, install mamba_ssm:")
        print("   pip install mamba-ssm==1.2.0")

