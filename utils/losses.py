"""
Loss functions for line/crack segmentation.

Reverts to the classic combination used previously (BCE, Dice, Tversky,
optional Focal, and an edge-aware variant) without the experimental
thin-structure terms introduced later.
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """Dice loss for binary segmentation."""

    def __init__(self, smooth: float = 1.0, reduction: str = "mean"):
        super().__init__()
        self.smooth = smooth
        self.reduction = reduction

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute Dice loss; accepts logits or probabilities."""

        if pred.max() > 1.0 or pred.min() < 0.0:
            pred = torch.sigmoid(pred)

        pred_flat = pred.view(pred.size(0), -1)
        target_flat = target.view(target.size(0), -1)

        intersection = (pred_flat * target_flat).sum(dim=1)
        denominator = pred_flat.sum(dim=1) + target_flat.sum(dim=1)
        dice = (2.0 * intersection + self.smooth) / (denominator + self.smooth)

        dice_loss = 1.0 - dice

        if self.reduction == "mean":
            return dice_loss.mean()
        if self.reduction == "sum":
            return dice_loss.sum()
        return dice_loss


class BCEWithLogitsLossWrapper(nn.Module):
    """Wrapper around BCEWithLogitsLoss with optional positive class weight."""

    def __init__(self, pos_weight: Optional[float] = None, reduction: str = "mean"):
        super().__init__()
        self.reduction = reduction
        if pos_weight is not None:
            self.register_buffer(
                "pos_weight", torch.tensor([pos_weight], dtype=torch.float32)
            )
        else:
            self.pos_weight = None

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        kwargs = {"reduction": self.reduction}
        if self.pos_weight is not None:
            kwargs["pos_weight"] = self.pos_weight.to(pred.device)
        return F.binary_cross_entropy_with_logits(pred, target, **kwargs)


class TverskyLoss(nn.Module):
    """Generalised Dice (Tversky) loss with controllable FP/FN weights."""

    def __init__(self, alpha: float = 0.3, beta: float = 0.7, smooth: float = 1.0):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.smooth = smooth

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if pred.max() > 1.0 or pred.min() < 0.0:
            pred = torch.sigmoid(pred)

        pred_flat = pred.view(pred.size(0), -1)
        target_flat = target.view(target.size(0), -1)

        tp = (pred_flat * target_flat).sum(dim=1)
        fp = (pred_flat * (1 - target_flat)).sum(dim=1)
        fn = ((1 - pred_flat) * target_flat).sum(dim=1)

        tversky = (tp + self.smooth) / (tp + self.alpha * fp + self.beta * fn + self.smooth)
        return (1.0 - tversky).mean()


class FocalLoss(nn.Module):
    """Focal loss to handle extreme imbalance."""

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0, reduction: str = "mean"):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        bce_loss = F.binary_cross_entropy_with_logits(pred, target, reduction="none")
        prob = torch.sigmoid(pred)
        p_t = prob * target + (1 - prob) * (1 - target)
        focal_weight = (1 - p_t) ** self.gamma
        alpha_weight = self.alpha * target + (1 - self.alpha) * (1 - target)
        focal_loss = alpha_weight * focal_weight * bce_loss

        if self.reduction == "mean":
            return focal_loss.mean()
        if self.reduction == "sum":
            return focal_loss.sum()
        return focal_loss


class CombinedLoss(nn.Module):
    """Weighted combination of BCE, Dice, Tversky and optional Focal loss."""

    def __init__(
        self,
        use_bce: bool = True,
        use_dice: bool = True,
        use_tversky: bool = True,
        use_focal: bool = False,
        bce_weight: float = 0.3,
        dice_weight: float = 0.4,
        tversky_weight: float = 0.3,
        focal_weight: float = 0.5,
        tversky_alpha: float = 0.3,
        tversky_beta: float = 0.7,
        pos_weight: float = 3.0,
        focal_alpha: float = 0.25,
        focal_gamma: float = 2.0,
    ):
        super().__init__()

        self.use_bce = use_bce
        self.use_dice = use_dice
        self.use_tversky = use_tversky
        self.use_focal = use_focal

        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.tversky_weight = tversky_weight
        self.focal_weight = focal_weight

        self.register_buffer(
            "bce_pos_weight", torch.tensor([pos_weight], dtype=torch.float32)
        )

        if self.use_bce:
            self.bce = nn.BCEWithLogitsLoss()
        if self.use_dice:
            self.dice = DiceLoss()
        if self.use_tversky:
            self.tversky = TverskyLoss(alpha=tversky_alpha, beta=tversky_beta)
        if self.use_focal:
            self.focal = FocalLoss(alpha=focal_alpha, gamma=focal_gamma)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        total = pred.new_tensor(0.0)

        if self.use_bce:
            bce = F.binary_cross_entropy_with_logits(
                pred, target, pos_weight=self.bce_pos_weight.to(pred.device)
            )
            total = total + self.bce_weight * bce

        if self.use_dice:
            total = total + self.dice_weight * self.dice(pred, target)

        if self.use_tversky:
            total = total + self.tversky_weight * self.tversky(pred, target)

        if self.use_focal:
            total = total + self.focal_weight * self.focal(pred, target)

        return total


class EdgeAwareLoss(nn.Module):
    """Edge-aware extension that emphasises boundary pixels."""

    def __init__(self, edge_weight: float = 2.0):
        super().__init__()
        self.edge_weight = edge_weight
        self.base_loss = CombinedLoss()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        base = self.base_loss(pred, target)

        edge_mask = self._extract_edges(target)
        pred_prob = torch.sigmoid(pred)

        edge_loss = F.binary_cross_entropy(
            pred_prob * edge_mask,
            target * edge_mask,
            reduction="sum",
        ) / (edge_mask.sum() + 1e-8)

        return base + self.edge_weight * edge_loss

    @staticmethod
    def _extract_edges(mask: torch.Tensor) -> torch.Tensor:
        kernel_size = 3
        padding = kernel_size // 2
        dilated = F.max_pool2d(mask, kernel_size, stride=1, padding=padding)
        eroded = -F.max_pool2d(-mask, kernel_size, stride=1, padding=padding)
        return dilated - eroded


def _build_combined_loss(config: dict) -> CombinedLoss:
    pos_weight = float(config.get("pos_weight", 3.0))
    tversky_alpha = float(config.get("tversky_alpha", 0.3))
    tversky_beta = float(config.get("tversky_beta", 0.7))
    focal_alpha = float(config.get("focal_alpha", 0.25))
    focal_gamma = float(config.get("focal_gamma", 2.0))

    use_bce = config.get("use_bce", True)
    use_dice = config.get("use_dice", True)
    use_tversky = config.get("use_tversky", True)
    use_focal = config.get("use_focal", False)

    bce_weight = float(config.get("bce_weight", 0.3))
    dice_weight = float(config.get("dice_weight", 0.4))
    tversky_weight = float(config.get("tversky_weight", 0.3))
    focal_weight = float(config.get("focal_weight", 0.5))

    components = config.get("components")
    if isinstance(components, list) and components:
        comp_use = {"bce": False, "dice": False, "tversky": False, "focal": False}
        comp_weights = {"bce": 0.0, "dice": 0.0, "tversky": 0.0, "focal": 0.0}

        for comp in components:
            comp_type = str(comp.get("type", "")).lower()
            weight = float(comp.get("weight", 1.0))

            if comp_type in {"bce", "crossentropy", "cross_entropy", "binarycrossentropy"}:
                comp_use["bce"] = True
                comp_weights["bce"] = weight
                if "pos_weight" in comp:
                    pos_weight = float(comp["pos_weight"])
            elif comp_type == "dice":
                comp_use["dice"] = True
                comp_weights["dice"] = weight
            elif comp_type == "tversky":
                comp_use["tversky"] = True
                comp_weights["tversky"] = weight
                if "alpha" in comp:
                    tversky_alpha = float(comp["alpha"])
                if "beta" in comp:
                    tversky_beta = float(comp["beta"])
            elif comp_type == "focal":
                comp_use["focal"] = True
                comp_weights["focal"] = weight
                if "alpha" in comp:
                    focal_alpha = float(comp["alpha"])
                if "gamma" in comp:
                    focal_gamma = float(comp["gamma"])

        if any(comp_use.values()):
            use_bce = comp_use["bce"]
            use_dice = comp_use["dice"]
            use_tversky = comp_use["tversky"]
            use_focal = comp_use["focal"]

            bce_weight = comp_weights["bce"]
            dice_weight = comp_weights["dice"]
            tversky_weight = comp_weights["tversky"]
            focal_weight = comp_weights["focal"]

    return CombinedLoss(
        use_bce=use_bce,
        use_dice=use_dice,
        use_tversky=use_tversky,
        use_focal=use_focal,
        bce_weight=bce_weight,
        dice_weight=dice_weight,
        tversky_weight=tversky_weight,
        focal_weight=focal_weight,
        tversky_alpha=tversky_alpha,
        tversky_beta=tversky_beta,
        pos_weight=pos_weight,
        focal_alpha=focal_alpha,
        focal_gamma=focal_gamma,
    )


def get_loss_function(config: dict) -> nn.Module:
    """Factory function for instantiating loss functions from config."""

    loss_type = str(config.get("type", "combined")).lower()

    if loss_type == "bce":
        pos_weight = config.get("pos_weight")
        if pos_weight is not None:
            return nn.BCEWithLogitsLoss(
                pos_weight=torch.tensor([pos_weight], dtype=torch.float32)
            )
        return nn.BCEWithLogitsLoss()

    if loss_type == "dice":
        return DiceLoss(smooth=config.get("smooth", 1.0))

    if loss_type == "tversky":
        return TverskyLoss(
            alpha=config.get("alpha", 0.3),
            beta=config.get("beta", 0.7),
            smooth=config.get("smooth", 1.0),
        )

    if loss_type == "focal":
        return FocalLoss(
            alpha=config.get("alpha", 0.25),
            gamma=config.get("gamma", 2.0),
        )

    if loss_type == "edge_aware":
        return EdgeAwareLoss(edge_weight=config.get("edge_weight", 2.0))

    if loss_type == "combined":
        return _build_combined_loss(config)

    raise ValueError(f"Unknown loss type: {loss_type}")


__all__ = [
    "DiceLoss",
    "BCEWithLogitsLossWrapper",
    "TverskyLoss",
    "FocalLoss",
    "CombinedLoss",
    "EdgeAwareLoss",
    "get_loss_function",
]


