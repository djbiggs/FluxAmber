#!/usr/bin/env python3
"""
Fluxamba Training Script

Train Fluxamba model for linear structure segmentation.

Usage:
    # Basic training
    python train.py --data-dir /path/to/dataset --epochs 100
    
    # Custom configuration
    python train.py --data-dir /path/to/dataset --epochs 100 --variant base --batch-size 4
    
    # Ablation study: disable specific modules
    python train.py --data-dir /path/to/dataset --disable-asg --disable-pmf


"""

import os
import sys
import argparse
import random
import logging
from pathlib import Path
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from tqdm import tqdm


# ==================== Setup ====================
def setup_logging(output_dir: Path, log_file: str = 'train.log'):
    """Setup logging configuration"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s | %(levelname)s | %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
        handlers=[
            logging.FileHandler(output_dir / log_file),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)


def set_seed(seed: int = 42) -> None:
    """Set random seed for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ==================== Arguments ====================
def parse_args():
    parser = argparse.ArgumentParser(
        description='Train Fluxamba for Linear Structure Segmentation',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # ========== Data ==========
    data_group = parser.add_argument_group('Data')
    data_group.add_argument('--data-dir', type=str, required=True,
                           help='Dataset root directory')
    data_group.add_argument('--img-size', type=int, default=512,
                           help='Input image size')
    data_group.add_argument('--train-split', type=str, default='train',
                           help='Training split name')
    data_group.add_argument('--val-split', type=str, default='val',
                           help='Validation split name')
    
    # ========== Model Architecture ==========
    model_group = parser.add_argument_group('Model Architecture')
    model_group.add_argument('--variant', type=str, default='tiny',
                            choices=['tiny', 'small', 'base'],
                            help='Model variant (tiny/small/base)')
    model_group.add_argument('--num-classes', type=int, default=1,
                            help='Number of output classes')
    model_group.add_argument('--backbone', type=str, default='pvt_v2_b2',
                            help='Encoder backbone')
    model_group.add_argument('--pretrained', action='store_true', default=True,
                            help='Use pretrained backbone')
    
    # ========== Module Control (Ablation) ==========
    module_group = parser.add_argument_group('Module Control (for ablation study)')
    module_group.add_argument('--disable-asg', action='store_true',
                             help='Disable Anisotropic Structural Gate (ASG) module')
    module_group.add_argument('--disable-pmf', action='store_true',
                             help='Disable Prior-Modulated Flow (PMF) module')
    module_group.add_argument('--disable-hsr', action='store_true',
                             help='Disable Hierarchical Spatial Rectifier (HSR) module')
    module_group.add_argument('--disable-hffu', action='store_true',
                             help='Disable High-Fidelity Focus Unit (HFFU) module')
    module_group.add_argument('--head', type=str, default='bmf',
                             choices=['baseline', 'bmf', 'mfs', 'unet', 'ham'],
                             help='Segmentation head type (bmf=Boundary-Modulated Fusion)')
    
    # ========== PMF Configuration ==========
    pmf_group = parser.add_argument_group('PMF (Prior-Modulated Flow) Configuration')
    pmf_group.add_argument('--scan-strategy', type=str, default='sass',
                          choices=['sass', 'parallel', 'diag', 'snake'],
                          help='Mamba scanning strategy')
    pmf_group.add_argument('--d-state', type=int, default=16,
                          help='Mamba state dimension')
    pmf_group.add_argument('--d-conv', type=int, default=4,
                          help='Mamba convolution dimension')
    pmf_group.add_argument('--n-registers', type=int, default=4,
                          help='Number of register tokens')
    
    # ========== Training ==========
    train_group = parser.add_argument_group('Training')
    train_group.add_argument('--epochs', type=int, default=100,
                            help='Number of training epochs')
    train_group.add_argument('--batch-size', type=int, default=8,
                            help='Batch size per GPU')
    train_group.add_argument('--lr', type=float, default=1e-4,
                            help='Initial learning rate')
    train_group.add_argument('--min-lr', type=float, default=1e-6,
                            help='Minimum learning rate')
    train_group.add_argument('--weight-decay', type=float, default=1e-4,
                            help='Weight decay')
    train_group.add_argument('--warmup-epochs', type=int, default=5,
                            help='Warmup epochs')
    train_group.add_argument('--scheduler', type=str, default='cosine',
                            choices=['cosine', 'step', 'poly'],
                            help='Learning rate scheduler')
    
    # ========== Loss ==========
    loss_group = parser.add_argument_group('Loss')
    loss_group.add_argument('--loss', type=str, default='combined',
                           choices=['bce', 'dice', 'combined', 'focal'],
                           help='Loss function')
    loss_group.add_argument('--bce-weight', type=float, default=1.0,
                           help='BCE loss weight')
    loss_group.add_argument('--dice-weight', type=float, default=1.0,
                           help='Dice loss weight')
    
    # ========== System ==========
    sys_group = parser.add_argument_group('System')
    sys_group.add_argument('--device', type=str, default='cuda',
                          help='Device (cuda/cpu)')
    sys_group.add_argument('--num-workers', type=int, default=4,
                          help='DataLoader workers')
    sys_group.add_argument('--seed', type=int, default=42,
                          help='Random seed')
    sys_group.add_argument('--output-dir', type=str, default='outputs',
                          help='Output directory')
    sys_group.add_argument('--exp-name', type=str, default=None,
                          help='Experiment name (auto-generated if not specified)')
    sys_group.add_argument('--amp', action='store_true',
                          help='Use automatic mixed precision')
    sys_group.add_argument('--resume', type=str, default=None,
                          help='Resume from checkpoint')
    sys_group.add_argument('--eval-interval', type=int, default=1,
                          help='Evaluation interval (epochs)')
    sys_group.add_argument('--save-interval', type=int, default=10,
                          help='Checkpoint save interval (epochs)')
    
    return parser.parse_args()


# ==================== Model Building ====================
def build_model_from_args(args, device):
    """Build Fluxamba model from arguments"""
    from models import Fluxamba
    
    # PMF configuration
    pmf_config = {
        'd_state': args.d_state,
        'd_conv': args.d_conv,
        'expand': 2,
        'n_registers': args.n_registers,
    }
    
    # Module enables (inverted from disable flags)
    # All modules are enabled by default (use --disable-xxx to turn off)
    model = Fluxamba(
        num_classes=args.num_classes,
        use_asg=not args.disable_asg,    # ASG: Anisotropic Structural Gate (default ON)
        use_pmf=not args.disable_pmf,    # PMF: Prior-Modulated Flow (default ON)
        use_hsr=not args.disable_hsr,    # HSR: Hierarchical Spatial Rectifier (default ON)
        use_hffu=not args.disable_hffu,  # HFFU: High-Fidelity Focus Unit (default ON)
        dam_config=pmf_config,
    )
    
    return model.to(device)


# ==================== Data Loading ====================
def build_dataloaders(args):
    """Build train and validation dataloaders"""
    from utils.data import SegmentationDataset
    
    train_dataset = SegmentationDataset(
        root=args.data_dir,
        split=args.train_split,
        img_size=args.img_size,
        augment=True,
    )
    
    val_dataset = SegmentationDataset(
        root=args.data_dir,
        split=args.val_split,
        img_size=args.img_size,
        augment=False,
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    
    return train_loader, val_loader


# ==================== Loss Functions ====================
def build_criterion(args):
    """Build loss function"""
    from utils.losses import CombinedLoss, DiceLoss, FocalLoss
    
    if args.loss == 'bce':
        return nn.BCEWithLogitsLoss()
    elif args.loss == 'dice':
        return DiceLoss()
    elif args.loss == 'focal':
        return FocalLoss()
    else:  # combined
        return CombinedLoss(bce_weight=args.bce_weight, dice_weight=args.dice_weight)


# ==================== Training Functions ====================
def train_one_epoch(model, loader, criterion, optimizer, scaler, device, use_amp, epoch, logger):
    """Train for one epoch"""
    model.train()
    total_loss = 0.0
    
    pbar = tqdm(loader, desc=f'Epoch {epoch} [Train]', ncols=100)
    for batch_idx, batch in enumerate(pbar):
        if isinstance(batch, dict):
            images = batch['image'].to(device)
            masks = batch['label'].to(device)
        else:
            # Support both 2-tuple (image, mask) and 3-tuple (image, mask, metadata)
            images, masks = batch[0], batch[1]
            images = images.to(device)
            masks = masks.to(device)
        
        optimizer.zero_grad()
        
        with autocast(enabled=use_amp):
            outputs = model(images)
            # Ensure output size matches mask size
            if outputs.shape[2:] != masks.shape[2:]:
                outputs = F.interpolate(outputs, size=masks.shape[2:], 
                                        mode='bilinear', align_corners=False)
            loss = criterion(outputs, masks)
        
        if use_amp and scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        
        total_loss += loss.item()
        pbar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    avg_loss = total_loss / len(loader)
    return avg_loss


@torch.no_grad()
def validate(model, loader, criterion, device, logger):
    """Validate model and compute metrics"""
    from utils.metrics import SegmentationMetrics
    
    model.eval()
    total_loss = 0.0
    metrics = SegmentationMetrics(num_classes=2)
    
    pbar = tqdm(loader, desc='Validation', ncols=100)
    for batch in pbar:
        if isinstance(batch, dict):
            images = batch['image'].to(device)
            masks = batch['label'].to(device)
        else:
            # Support both 2-tuple (image, mask) and 3-tuple (image, mask, metadata)
            images, masks = batch[0], batch[1]
            images = images.to(device)
            masks = masks.to(device)
        
        outputs = model(images)
        
        # Ensure output size matches mask size
        if outputs.shape[2:] != masks.shape[2:]:
            outputs = F.interpolate(outputs, size=masks.shape[2:], 
                                    mode='bilinear', align_corners=False)
        
        loss = criterion(outputs, masks)
        total_loss += loss.item()
        
        # Compute metrics
        preds = (torch.sigmoid(outputs) > 0.5).float()
        metrics.update(preds, masks)
    
    avg_loss = total_loss / len(loader)
    results = metrics.compute()
    
    return avg_loss, results


# ==================== Checkpoint ====================
def save_checkpoint(model, optimizer, scheduler, epoch, best_miou, args, output_dir, is_best=False):
    """Save training checkpoint"""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
        'best_miou': best_miou,
        'args': vars(args),
    }
    
    # Save latest
    torch.save(checkpoint, output_dir / 'latest.pth')
    
    # Save best
    if is_best:
        torch.save(checkpoint, output_dir / 'best_model.pth')
    
    # Save periodic
    if epoch % args.save_interval == 0:
        torch.save(checkpoint, output_dir / f'checkpoint_epoch{epoch}.pth')


def load_checkpoint(checkpoint_path, model, optimizer=None, scheduler=None):
    """Load checkpoint"""
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    
    start_epoch = checkpoint.get('epoch', 0) + 1
    best_miou = checkpoint.get('best_miou', 0.0)
    
    if optimizer and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    if scheduler and 'scheduler_state_dict' in checkpoint and checkpoint['scheduler_state_dict']:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    
    return start_epoch, best_miou


# ==================== Main ====================
def main():
    args = parse_args()
    set_seed(args.seed)
    
    # Setup output directory
    if args.exp_name is None:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        modules = []
        if not args.disable_asg: modules.append('ASG')
        if not args.disable_pmf: modules.append('PMF')
        if not args.disable_hsr: modules.append('HSR')
        if not args.disable_hffu: modules.append('HFFU')
        module_str = '+'.join(modules) if modules else 'baseline'
        args.exp_name = f'fluxamba_{args.variant}_{module_str}_{timestamp}'
    
    output_dir = Path(args.output_dir) / args.exp_name
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Setup logging
    logger = setup_logging(output_dir)
    logger.info(f"Experiment: {args.exp_name}")
    logger.info(f"Output directory: {output_dir}")
    
    # Log arguments
    logger.info("=" * 60)
    logger.info("Arguments:")
    for k, v in vars(args).items():
        logger.info(f"  {k}: {v}")
    logger.info("=" * 60)
    
    # Setup device
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    if torch.cuda.is_available():
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
        logger.info(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    # Build model
    logger.info(f"Building Fluxamba-{args.variant}...")
    logger.info(f"  ASG: {'ON' if not args.disable_asg else 'OFF'}")
    logger.info(f"  PMF: {'ON' if not args.disable_pmf else 'OFF'}")
    logger.info(f"  HSR: {'ON' if not args.disable_hsr else 'OFF'}")
    logger.info(f"  HFFU: {'ON' if not args.disable_hffu else 'OFF'}")
    logger.info(f"  Head: {args.head}")
    
    model = build_model_from_args(args, device)
    
    # Count parameters
    num_params = sum(p.numel() for p in model.parameters()) / 1e6
    num_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    logger.info(f"Total parameters: {num_params:.2f}M")
    logger.info(f"Trainable parameters: {num_trainable:.2f}M")
    
    # Build dataloaders
    logger.info("Building dataloaders...")
    train_loader, val_loader = build_dataloaders(args)
    logger.info(f"Train samples: {len(train_loader.dataset)}")
    logger.info(f"Val samples: {len(val_loader.dataset)}")
    
    # Build criterion and optimizer
    criterion = build_criterion(args)
    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )
    
    # Build scheduler
    if args.scheduler == 'cosine':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs - args.warmup_epochs, eta_min=args.min_lr
        )
    elif args.scheduler == 'step':
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1)
    else:  # poly
        scheduler = optim.lr_scheduler.PolynomialLR(optimizer, total_iters=args.epochs)
    
    # Mixed precision
    scaler = GradScaler() if args.amp else None
    
    # Resume from checkpoint
    start_epoch = 1
    best_miou = 0.0
    if args.resume:
        logger.info(f"Resuming from {args.resume}")
        start_epoch, best_miou = load_checkpoint(args.resume, model, optimizer, scheduler)
        logger.info(f"Resumed from epoch {start_epoch-1}, best mIoU: {best_miou:.4f}")
    
    # Training loop
    logger.info("=" * 60)
    logger.info("Starting training...")
    logger.info("=" * 60)
    
    for epoch in range(start_epoch, args.epochs + 1):
        # Get current learning rate
        current_lr = optimizer.param_groups[0]['lr']
        logger.info(f"\nEpoch {epoch}/{args.epochs} | LR: {current_lr:.2e}")
        
        # Train
        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, 
            device, args.amp, epoch, logger
        )
        logger.info(f"Train Loss: {train_loss:.4f}")
        
        # Validate
        if epoch % args.eval_interval == 0:
            val_loss, val_metrics = validate(model, val_loader, criterion, device, logger)
            
            miou = val_metrics.get('miou', 0.0)
            f1 = val_metrics.get('f1', 0.0)
            precision = val_metrics.get('precision', 0.0)
            recall = val_metrics.get('recall', 0.0)
            
            logger.info(f"Val Loss: {val_loss:.4f}")
            logger.info(f"Val mIoU: {miou:.4f} | F1: {f1:.4f} | P: {precision:.4f} | R: {recall:.4f}")
            
            # Save checkpoint
            is_best = miou > best_miou
            if is_best:
                best_miou = miou
                logger.info(f"★ New best mIoU: {best_miou:.4f}")
            
            save_checkpoint(model, optimizer, scheduler, epoch, best_miou, args, output_dir, is_best)
        
        # Update scheduler
        if epoch > args.warmup_epochs:
            scheduler.step()
    
    logger.info("=" * 60)
    logger.info(f"Training complete! Best mIoU: {best_miou:.4f}")
    logger.info(f"Best model saved to: {output_dir / 'best_model.pth'}")
    logger.info("=" * 60)


if __name__ == '__main__':
    main()
