#!/usr/bin/env python3
"""
Fluxamba Testing/Inference Script

Run inference with trained Fluxamba model.

Usage:
    # Test on dataset
    python test.py --checkpoint best_model.pth --data-dir /path/to/dataset --output-dir results
    
    # Single image inference
    python test.py --checkpoint best_model.pth --image /path/to/image.png --output-dir results


"""

import os
import sys
import argparse
import json
from pathlib import Path
from datetime import datetime

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from PIL import Image
from tqdm import tqdm
import cv2


# ==================== Arguments ====================
def parse_args():
    parser = argparse.ArgumentParser(
        description='Test Fluxamba for Linear Structure Segmentation',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Required
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint')
    
    # Input (choose one)
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument('--data-dir', type=str,
                            help='Dataset directory for batch testing')
    input_group.add_argument('--image', type=str,
                            help='Single image path for inference')
    input_group.add_argument('--image-dir', type=str,
                            help='Directory of images for batch inference')
    
    # Data options
    parser.add_argument('--img-size', type=int, default=512,
                       help='Input image size')
    parser.add_argument('--split', type=str, default='test',
                       help='Dataset split to evaluate')
    parser.add_argument('--batch-size', type=int, default=1,
                       help='Batch size')
    parser.add_argument('--num-workers', type=int, default=4,
                       help='DataLoader workers')
    
    # Output
    parser.add_argument('--output-dir', type=str, default='results',
                       help='Output directory')
    parser.add_argument('--save-mask', action='store_true', default=True,
                       help='Save predicted masks')
    parser.add_argument('--save-overlay', action='store_true', default=True,
                       help='Save overlay visualizations')
    parser.add_argument('--threshold', type=float, default=0.5,
                       help='Binary threshold for prediction')
    
    # System
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device (cuda/cpu)')
    
    return parser.parse_args()


# ==================== Metrics ====================
class SegmentationMetrics:
    """Compute segmentation metrics"""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.tp = 0
        self.fp = 0
        self.fn = 0
        self.tn = 0
    
    def update(self, pred: np.ndarray, gt: np.ndarray, threshold: float = 0.5):
        """Update metrics with a batch of predictions"""
        pred_bin = (pred > threshold).astype(np.float32)
        gt_bin = (gt > 0.5).astype(np.float32)
        
        self.tp += np.sum(pred_bin * gt_bin)
        self.fp += np.sum(pred_bin * (1 - gt_bin))
        self.fn += np.sum((1 - pred_bin) * gt_bin)
        self.tn += np.sum((1 - pred_bin) * (1 - gt_bin))
    
    def compute(self):
        """Compute final metrics"""
        eps = 1e-8
        
        precision = self.tp / (self.tp + self.fp + eps)
        recall = self.tp / (self.tp + self.fn + eps)
        f1 = 2 * precision * recall / (precision + recall + eps)
        
        fg_iou = self.tp / (self.tp + self.fp + self.fn + eps)
        bg_iou = self.tn / (self.tn + self.fp + self.fn + eps)
        miou = (fg_iou + bg_iou) / 2
        
        accuracy = (self.tp + self.tn) / (self.tp + self.tn + self.fp + self.fn + eps)
        
        return {
            'miou': miou,
            'fg_iou': fg_iou,
            'bg_iou': bg_iou,
            'f1': f1,
            'precision': precision,
            'recall': recall,
            'accuracy': accuracy,
        }


def compute_ods_ois(predictions, ground_truths, thresholds=None):
    """Compute ODS and OIS metrics"""
    if thresholds is None:
        thresholds = np.arange(0.01, 1.0, 0.01)
    
    # ODS: optimal dataset scale (single threshold for all images)
    best_f1 = 0
    best_thresh = 0.5
    for thresh in thresholds:
        tp, fp, fn = 0, 0, 0
        for pred, gt in zip(predictions, ground_truths):
            pred_bin = (pred > thresh).astype(np.float32)
            gt_bin = (gt > 0.5).astype(np.float32)
            tp += np.sum(pred_bin * gt_bin)
            fp += np.sum(pred_bin * (1 - gt_bin))
            fn += np.sum((1 - pred_bin) * gt_bin)
        
        precision = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)
        f1 = 2 * precision * recall / (precision + recall + 1e-8)
        
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = thresh
    
    ods = best_f1
    
    # OIS: optimal image scale (per-image optimal threshold)
    ois_sum = 0
    for pred, gt in zip(predictions, ground_truths):
        best_img_f1 = 0
        for thresh in thresholds:
            pred_bin = (pred > thresh).astype(np.float32)
            gt_bin = (gt > 0.5).astype(np.float32)
            tp = np.sum(pred_bin * gt_bin)
            fp = np.sum(pred_bin * (1 - gt_bin))
            fn = np.sum((1 - pred_bin) * gt_bin)
            precision = tp / (tp + fp + 1e-8)
            recall = tp / (tp + fn + 1e-8)
            f1 = 2 * precision * recall / (precision + recall + 1e-8)
            if f1 > best_img_f1:
                best_img_f1 = f1
        ois_sum += best_img_f1
    
    ois = ois_sum / len(predictions)
    
    return {'ODS': ods, 'OIS': ois, 'best_threshold': best_thresh}


# ==================== Model Loading ====================
def load_model(checkpoint_path, device):
    """Load model from checkpoint"""
    from models import Fluxamba
    
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    
    # Get model args from checkpoint
    if 'args' in checkpoint:
        args = checkpoint['args']
        
        # Build model with saved configuration
        # All modules enabled by default unless explicitly disabled in checkpoint
        model = Fluxamba(
            num_classes=args.get('num_classes', 1),
            use_asg=not args.get('disable_asg', False),    # ASG default ON
            use_pmf=not args.get('disable_pmf', False),    # PMF default ON
            use_hsr=not args.get('disable_hsr', False),    # HSR default ON
            use_hffu=not args.get('disable_hffu', False),  # HFFU default ON
            dam_config={
                'd_state': args.get('d_state', 16),
                'd_conv': args.get('d_conv', 4),
                'expand': 2,
                'n_registers': args.get('n_registers', 4),
            },
        )
    else:
        # Fallback: build default model with all modules enabled
        model = Fluxamba(num_classes=1)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    return model


# ==================== Inference ====================
def preprocess_image(image_path, img_size):
    """Load and preprocess single image"""
    import torchvision.transforms as T
    
    img = Image.open(image_path).convert('RGB')
    original_size = img.size  # (W, H)
    
    transform = T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    
    img_tensor = transform(img).unsqueeze(0)
    return img_tensor, original_size


@torch.no_grad()
def inference_single(model, image_path, device, img_size, threshold):
    """Run inference on single image"""
    img_tensor, original_size = preprocess_image(image_path, img_size)
    img_tensor = img_tensor.to(device)
    
    # Forward pass
    output = model(img_tensor)
    
    # Post-process
    pred = torch.sigmoid(output).squeeze().cpu().numpy()
    pred_resized = cv2.resize(pred, original_size, interpolation=cv2.INTER_LINEAR)
    pred_binary = (pred_resized > threshold).astype(np.uint8) * 255
    
    return pred_resized, pred_binary


def save_visualization(image_path, pred_binary, output_path, overlay_alpha=0.5):
    """Save overlay visualization"""
    img = cv2.imread(str(image_path))
    if img is None:
        return
    
    # Resize prediction to match image
    pred_resized = cv2.resize(pred_binary, (img.shape[1], img.shape[0]))
    
    # Create colored mask (red for predictions)
    mask_color = np.zeros_like(img)
    mask_color[:, :, 2] = pred_resized  # Red channel
    
    # Blend
    overlay = cv2.addWeighted(img, 1 - overlay_alpha, mask_color, overlay_alpha, 0)
    
    cv2.imwrite(str(output_path), overlay)


# ==================== Testing ====================
@torch.no_grad()
def test_on_dataset(model, args, device):
    """Test model on dataset and compute metrics"""
    from utils.data import SegmentationDataset
    
    # Build dataset
    dataset = SegmentationDataset(
        root=args.data_dir,
        split=args.split,
        img_size=args.img_size,
        augment=False,
    )
    
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    
    print(f"Testing on {len(dataset)} images...")
    
    # Setup output directory
    output_dir = Path(args.output_dir)
    mask_dir = output_dir / 'masks'
    overlay_dir = output_dir / 'overlays'
    
    if args.save_mask:
        mask_dir.mkdir(parents=True, exist_ok=True)
    if args.save_overlay:
        overlay_dir.mkdir(parents=True, exist_ok=True)
    
    # Metrics
    metrics = SegmentationMetrics()
    predictions = []
    ground_truths = []
    
    pbar = tqdm(loader, desc='Testing')
    for batch in pbar:
        if isinstance(batch, dict):
            images = batch['image'].to(device)
            masks = batch['label'].numpy()
            paths = batch.get('path', [f'img_{i}' for i in range(len(images))])
        else:
            # Support both 2-tuple (image, mask) and 3-tuple (image, mask, metadata)
            images, masks = batch[0], batch[1]
            images = images.to(device)
            masks = masks.numpy()
            # Try to get paths from metadata if available
            if len(batch) > 2 and isinstance(batch[2], dict):
                paths = [batch[2].get('filename', f'img_{i}') for i in range(len(images))]
            else:
                paths = [f'img_{i}' for i in range(len(images))]
        
        # Forward pass
        outputs = model(images)
        
        # Ensure output size matches mask size
        if outputs.shape[2:] != masks.shape[2:]:
            outputs = F.interpolate(outputs, size=masks.shape[2:], 
                                    mode='bilinear', align_corners=False)
        
        preds = torch.sigmoid(outputs).cpu().numpy()
        
        # Process each image in batch
        for i in range(len(preds)):
            pred = preds[i].squeeze()
            mask = masks[i].squeeze()
            path = paths[i] if isinstance(paths, list) else paths
            
            # Update metrics
            metrics.update(pred, mask, args.threshold)
            predictions.append(pred)
            ground_truths.append(mask)
            
            # Save outputs
            if args.save_mask:
                pred_binary = (pred > args.threshold).astype(np.uint8) * 255
                filename = Path(path).stem + '.png'
                cv2.imwrite(str(mask_dir / filename), pred_binary)
            
            if args.save_overlay and Path(path).exists():
                pred_binary = (pred > args.threshold).astype(np.uint8) * 255
                filename = Path(path).stem + '_overlay.png'
                save_visualization(path, pred_binary, overlay_dir / filename)
    
    # Compute final metrics
    results = metrics.compute()
    ods_ois = compute_ods_ois(predictions, ground_truths)
    results.update(ods_ois)
    
    return results


def test_on_images(model, args, device):
    """Test on image directory"""
    if args.image:
        image_paths = [Path(args.image)]
    else:
        image_dir = Path(args.image_dir)
        image_paths = list(image_dir.glob('*.png')) + list(image_dir.glob('*.jpg'))
    
    print(f"Processing {len(image_paths)} images...")
    
    # Setup output directory
    output_dir = Path(args.output_dir)
    mask_dir = output_dir / 'masks'
    overlay_dir = output_dir / 'overlays'
    
    if args.save_mask:
        mask_dir.mkdir(parents=True, exist_ok=True)
    if args.save_overlay:
        overlay_dir.mkdir(parents=True, exist_ok=True)
    
    for image_path in tqdm(image_paths, desc='Processing'):
        pred_float, pred_binary = inference_single(
            model, image_path, device, args.img_size, args.threshold
        )
        
        filename = image_path.stem
        
        if args.save_mask:
            cv2.imwrite(str(mask_dir / f'{filename}.png'), pred_binary)
        
        if args.save_overlay:
            save_visualization(image_path, pred_binary, overlay_dir / f'{filename}_overlay.png')
    
    print(f"Results saved to {output_dir}")


# ==================== Main ====================
def main():
    args = parse_args()
    
    # Setup device
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load model
    print(f"Loading model from {args.checkpoint}")
    model = load_model(args.checkpoint, device)
    
    # Count parameters
    num_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Model parameters: {num_params:.2f}M")
    
    # Run testing
    if args.data_dir:
        # Test on dataset with ground truth
        results = test_on_dataset(model, args, device)
        
        # Print results
        print("\n" + "=" * 60)
        print("Test Results:")
        print("=" * 60)
        print(f"  mIoU:      {results['miou']:.4f}")
        print(f"  FG IoU:    {results['fg_iou']:.4f}")
        print(f"  BG IoU:    {results['bg_iou']:.4f}")
        print(f"  F1:        {results['f1']:.4f}")
        print(f"  Precision: {results['precision']:.4f}")
        print(f"  Recall:    {results['recall']:.4f}")
        print(f"  ODS:       {results['ODS']:.4f}")
        print(f"  OIS:       {results['OIS']:.4f}")
        print("=" * 60)
        
        # Save results to JSON
        results_path = output_dir / 'results.json'
        with open(results_path, 'w') as f:
            json.dump({k: float(v) for k, v in results.items()}, f, indent=2)
        print(f"Results saved to {results_path}")
    
    else:
        # Inference on images without ground truth
        test_on_images(model, args, device)


if __name__ == '__main__':
    main()
