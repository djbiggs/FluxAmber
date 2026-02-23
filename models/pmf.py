"""
Prior-Modulated Flow (PMF) (ASM)

基于 DirectionalAwareMamba 的增强版本：
- 采用多路径蛇形扫描（水平/垂直/主对角/副对角），充分保留裂缝等线结构的拓扑连续性
- 引入 SCG 特征驱动的自适应方向加权（像素级 + 全局），融合各路径输出
- 共享一套 Mamba 参数，保持极低的参数量增量

"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, List

from .dam import SimpleMambaBlock

try:
    from mamba_ssm import Mamba
    MAMBA_AVAILABLE = True
except ImportError:
    MAMBA_AVAILABLE = False


def _snake_horizontal_indices(H: int, W: int, device: torch.device) -> torch.Tensor:
    grid = torch.arange(H * W, device=device).view(H, W)
    rows: List[torch.Tensor] = []
    for i in range(H):
        row = grid[i]
        if i % 2 == 1:
            row = torch.flip(row, dims=[0])
        rows.append(row)
    return torch.cat(rows, dim=0)


def _snake_vertical_indices(H: int, W: int, device: torch.device) -> torch.Tensor:
    grid = torch.arange(H * W, device=device).view(H, W)
    cols: List[torch.Tensor] = []
    for j in range(W):
        col = grid[:, j]
        if j % 2 == 1:
            col = torch.flip(col, dims=[0])
        cols.append(col)
    return torch.cat(cols, dim=0)


def _snake_diag_main_indices(H: int, W: int, device: torch.device) -> torch.Tensor:
    grid = torch.arange(H * W, device=device).view(H, W)
    diags: List[torch.Tensor] = []
    for k in range(H + W - 1):
        diag_elems = [grid[i, k - i] for i in range(max(0, k - W + 1), min(H, k + 1))]
        diag_tensor = torch.stack(diag_elems)
        if k % 2 == 1:
            diag_tensor = torch.flip(diag_tensor, dims=[0])
        diags.append(diag_tensor)
    return torch.cat(diags, dim=0)


def _snake_diag_anti_indices(H: int, W: int, device: torch.device) -> torch.Tensor:
    grid = torch.arange(H * W, device=device).view(H, W)
    diags: List[torch.Tensor] = []
    for k in range(H + W - 1):
        diag_elems = []
        for i in range(max(0, k - W + 1), min(H, k + 1)):
            j = W - 1 - (k - i)
            diag_elems.append(grid[i, j])
        diag_tensor = torch.stack(diag_elems)
        if k % 2 == 0:
            diag_tensor = torch.flip(diag_tensor, dims=[0])
        diags.append(diag_tensor)
    return torch.cat(diags, dim=0)


SCAN_MODES = {
    'horizontal': _snake_horizontal_indices,
    'vertical': _snake_vertical_indices,
    'diag_main': _snake_diag_main_indices,
    'diag_anti': _snake_diag_anti_indices,
}


class PriorModulatedFlow(nn.Module):
    """
    自适应蛇形扫描 Mamba 模块

    Args:
        dim: 通道数
        d_state/d_conv/expand: Mamba 配置
        n_registers: Register token 数量
        n_paths: 蛇形扫描路径数量（默认 4）
        scan_strategy: 扫描策略 ('parallel', 'diag', 'parasna', 'diagsna', 'sass', None)
            - 'parallel': 平行扫描（水平+垂直）
            - 'diag': 对角扫描（主对角+副对角）
            - 'parasna': 平行蛇形扫描（水平+垂直，蛇形）
            - 'diagsna': 对角蛇形扫描（主对角+副对角，蛇形）
            - 'sass': 结构感知扫描策略（4路融合，默认）
            - None: 根据 n_paths 自动选择
    """

    def __init__(
        self,
        dim: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        n_registers: int = 4,
        n_paths: int = 4,
        share_mamba: bool = True,
        scan_strategy: Optional[str] = None,
    ):
        super().__init__()

        self.dim = dim
        self.n_registers = n_registers
        self.scan_strategy = scan_strategy
        
        # 根据扫描策略选择路径
        if scan_strategy is not None:
            scan_strategy_lower = scan_strategy.lower()
            if scan_strategy_lower == 'parallel':
                # 平行扫描：水平 + 垂直
                self.path_names = ['horizontal', 'vertical']
            elif scan_strategy_lower == 'diag':
                # 对角扫描：主对角 + 副对角
                self.path_names = ['diag_main', 'diag_anti']
            elif scan_strategy_lower == 'parasna':
                # 平行蛇形扫描：水平 + 垂直（蛇形已实现）
                self.path_names = ['horizontal', 'vertical']
            elif scan_strategy_lower == 'diagsna':
                # 对角蛇形扫描：主对角 + 副对角（蛇形已实现）
                self.path_names = ['diag_main', 'diag_anti']
            elif scan_strategy_lower == 'sass':
                # SASS：4路融合（默认）
                self.path_names = ['horizontal', 'vertical', 'diag_main', 'diag_anti']
            else:
                # 未知策略，使用默认（根据 n_paths）
                self.path_names = list(SCAN_MODES.keys())[:max(1, min(n_paths, len(SCAN_MODES)))]
        else:
            # 未指定策略，根据 n_paths 自动选择
            self.path_names = list(SCAN_MODES.keys())[:max(1, min(n_paths, len(SCAN_MODES)))]
        
        self.n_paths = len(self.path_names)

        use_real_mamba = MAMBA_AVAILABLE and torch.cuda.is_available()
        if use_real_mamba:
            try:
                self.mamba = Mamba(
                    d_model=dim,
                    d_state=d_state,
                    d_conv=d_conv,
                    expand=expand,
                )
            except Exception:
                self.mamba = SimpleMambaBlock(d_model=dim, d_state=d_state, expand=expand)
        else:
            self.mamba = SimpleMambaBlock(d_model=dim, d_state=d_state, expand=expand)

        # Register tokens
        self.register_tokens = nn.Parameter(torch.randn(1, n_registers, dim) * 0.02)

        # 方向注意力（像素级 + 全局）
        self.spatial_direction = nn.Conv2d(dim, self.n_paths, kernel_size=1, bias=False)
        self.global_direction = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, self.n_paths, kernel_size=1, bias=False),
        )

        self.norm = nn.LayerNorm(dim)

        # 记录缓存，减少多次生成索引的开销
        self._order_cache: Dict[str, torch.Tensor] = {}

    def _get_scan_order(self, H: int, W: int, mode: str, device: torch.device) -> torch.Tensor:
        cache_key = f"{H}x{W}_{mode}_{device.type}"
        if cache_key in self._order_cache:
            order = self._order_cache[cache_key]
            if order.device == device:
                return order

        order = SCAN_MODES[mode](H, W, device)
        self._order_cache[cache_key] = order
        return order

    def _insert_registers(self, x: torch.Tensor) -> torch.Tensor:
        B, L, C = x.shape
        if self.n_registers == 0:
            return x
        interval = max(1, L // (self.n_registers + 1))
        positions = [(i + 1) * interval for i in range(self.n_registers)]
        registers = self.register_tokens.expand(B, -1, -1)

        x_with_reg = x
        offset = 0
        for idx, pos in enumerate(positions):
            actual = min(pos + offset, x_with_reg.size(1))
            x_with_reg = torch.cat([
                x_with_reg[:, :actual],
                registers[:, idx:idx + 1],
                x_with_reg[:, actual:],
            ], dim=1)
            offset += 1
        return x_with_reg

    def _remove_registers(self, x: torch.Tensor) -> torch.Tensor:
        if self.n_registers == 0:
            return x
        B, L, C = x.shape
        target_len = L - self.n_registers
        interval = max(1, target_len // (self.n_registers + 1))
        positions = [(i + 1) * interval for i in range(self.n_registers)]
        mask = torch.ones(L, dtype=torch.bool, device=x.device)
        for i, pos in enumerate(positions):
            actual = min(pos + i, L - 1)
            mask[actual] = False
        return x[:, mask, :]

    def forward(self, x: torch.Tensor, direction_hint: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: (B, C, H, W)
            direction_hint: (B, C, H, W)，来自 SCG 的方向提示，若为空则使用 x
        Returns:
            (B, C, H, W)
        """

        B, C, H, W = x.shape
        L = H * W
        device = x.device

        hint = direction_hint if direction_hint is not None else x

        spatial_logits = self.spatial_direction(hint)
        global_logits = self.global_direction(hint)
        direction_logits = spatial_logits + global_logits
        direction_weights = F.softmax(direction_logits, dim=1)  # (B, P, H, W)

        x_flat = x.view(B, C, L).permute(0, 2, 1)  # (B, L, C)

        outputs = []
        batch_idx = torch.arange(B, device=device)[:, None]

        for path_idx, mode in enumerate(self.path_names):
            scan_order_1d = self._get_scan_order(H, W, mode, device)
            scan_order = scan_order_1d.view(1, L).expand(B, L)

            x_scanned = x_flat[batch_idx, scan_order]
            x_with_reg = self._insert_registers(x_scanned)
            x_norm = self.norm(x_with_reg)
            x_mamba = self.mamba(x_norm)
            x_processed = self._remove_registers(x_mamba)

            inverse_order = torch.argsort(scan_order, dim=-1)
            x_restored = x_processed[batch_idx, inverse_order]
            x_restored_map = x_restored.permute(0, 2, 1).view(B, C, H, W)
            outputs.append(x_restored_map)

        fused = torch.zeros_like(outputs[0])
        for path_idx, out in enumerate(outputs):
            weight = direction_weights[:, path_idx:path_idx + 1]
            fused = fused + out * weight

        return fused


__all__ = ['PriorModulatedFlow']


