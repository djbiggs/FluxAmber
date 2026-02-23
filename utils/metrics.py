"""
Evaluation metrics for segmentation tasks
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Optional, List, Union
from tqdm import tqdm


class SegmentationMetrics:
    """Calculate common segmentation metrics"""
    
    def __init__(self, num_classes: int = 2, ignore_index: int = -1):
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.reset()
    
    def reset(self):
        """Reset all metrics"""
        self.tp = 0
        self.fp = 0
        self.fn = 0
        self.tn = 0
        self.total_samples = 0
    
    def update(self, predictions: torch.Tensor, targets: torch.Tensor):
        """
        Update metrics with a batch of predictions
        
        Args:
            predictions: Predictions [B, 1, H, W] or [B, H, W] (probabilities or logits)
            targets: Ground truth [B, 1, H, W] or [B, H, W] (0 or 1)
        """
        # Convert to binary predictions
        if predictions.dim() == 4:
            predictions = predictions.squeeze(1)
        if targets.dim() == 4:
            targets = targets.squeeze(1)
        
        # Apply sigmoid if needed (check if values are in [0, 1])
        if predictions.max() > 1.0 or predictions.min() < 0.0:
            predictions = torch.sigmoid(predictions)
        
        # Binarize predictions
        pred_binary = (predictions > 0.5).float()
        target_binary = (targets > 0.5).float()
        
        # Flatten
        pred_flat = pred_binary.view(-1)
        target_flat = target_binary.view(-1)
        
        # Calculate confusion matrix elements
        self.tp += torch.sum((pred_flat == 1) & (target_flat == 1)).item()
        self.fp += torch.sum((pred_flat == 1) & (target_flat == 0)).item()
        self.fn += torch.sum((pred_flat == 0) & (target_flat == 1)).item()
        self.tn += torch.sum((pred_flat == 0) & (target_flat == 0)).item()
        
        self.total_samples += predictions.size(0)
    
    def compute(self) -> dict:
        """Compute all metrics"""
        epsilon = 1e-8
        
        # Basic metrics
        precision = self.tp / (self.tp + self.fp + epsilon)
        recall = self.tp / (self.tp + self.fn + epsilon)
        f1 = 2 * precision * recall / (precision + recall + epsilon)
        
        # IoU (Intersection over Union)
        iou = self.tp / (self.tp + self.fp + self.fn + epsilon)
        
        # Accuracy
        accuracy = (self.tp + self.tn) / (self.tp + self.tn + self.fp + self.fn + epsilon)
        
        # Dice coefficient
        dice = 2 * self.tp / (2 * self.tp + self.fp + self.fn + epsilon)
        
        return {
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'iou': iou,
            'miou': iou,  # Alias for compatibility with train.py
            'dice': dice,
            'accuracy': accuracy,
            'tp': self.tp,
            'fp': self.fp,
            'fn': self.fn,
            'tn': self.tn,
        }
    
    def get_summary_str(self) -> str:
        """Get a formatted string summary of metrics"""
        metrics = self.compute()
        return (
            f"IoU: {metrics['iou']:.4f} | "
            f"F1: {metrics['f1']:.4f} | "
            f"Precision: {metrics['precision']:.4f} | "
            f"Recall: {metrics['recall']:.4f} | "
            f"Acc: {metrics['accuracy']:.4f}"
        )


def compute_iou(pred: torch.Tensor, target: torch.Tensor, threshold: float = 0.5) -> float:
    """
    Compute IoU for a single sample or batch
    
    Args:
        pred: Predictions [H, W] or [B, H, W] or [B, 1, H, W]
        target: Ground truth [H, W] or [B, H, W] or [B, 1, H, W]
        threshold: Threshold for binarization
    
    Returns:
        IoU score
    """
    # Ensure same shape
    while pred.dim() > target.dim():
        pred = pred.squeeze(0)
    while target.dim() > pred.dim():
        target = target.squeeze(0)
    
    # Apply sigmoid if needed
    if pred.max() > 1.0 or pred.min() < 0.0:
        pred = torch.sigmoid(pred)
    
    # Binarize
    pred_binary = (pred > threshold).float()
    target_binary = (target > threshold).float()
    
    # Compute IoU
    intersection = torch.sum(pred_binary * target_binary).item()
    union = torch.sum((pred_binary + target_binary) > 0).item()
    
    if union == 0:
        return 1.0 if intersection == 0 else 0.0
    
    return intersection / union


def compute_f1(pred: torch.Tensor, target: torch.Tensor, threshold: float = 0.5) -> float:
    """
    Compute F1 score
    
    Args:
        pred: Predictions
        target: Ground truth
        threshold: Threshold for binarization
    
    Returns:
        F1 score
    """
    # Apply sigmoid if needed
    if pred.max() > 1.0 or pred.min() < 0.0:
        pred = torch.sigmoid(pred)
    
    # Binarize
    pred_binary = (pred > threshold).float()
    target_binary = (target > threshold).float()
    
    # Compute F1
    tp = torch.sum(pred_binary * target_binary).item()
    fp = torch.sum(pred_binary * (1 - target_binary)).item()
    fn = torch.sum((1 - pred_binary) * target_binary).item()
    
    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)
    
    return f1


def compute_dice(pred: torch.Tensor, target: torch.Tensor, threshold: float = 0.5) -> float:
    """
    Compute Dice coefficient
    
    Args:
        pred: Predictions
        target: Ground truth
        threshold: Threshold for binarization
    
    Returns:
        Dice coefficient
    """
    # Apply sigmoid if needed
    if pred.max() > 1.0 or pred.min() < 0.0:
        pred = torch.sigmoid(pred)
    
    # Binarize
    pred_binary = (pred > threshold).float()
    target_binary = (target > threshold).float()
    
    # Compute Dice
    intersection = torch.sum(pred_binary * target_binary).item()
    dice = 2 * intersection / (torch.sum(pred_binary).item() + torch.sum(target_binary).item() + 1e-8)
    
    return dice


class AverageMeter:
    """Computes and stores the average and current value"""
    
    def __init__(self, name: str = ''):
        self.name = name
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val: float, n: int = 1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count if self.count > 0 else 0
    
    def __str__(self):
        return f'{self.name}: {self.avg:.4f}'


class MetricTracker:
    """Track multiple metrics over training"""
    
    def __init__(self):
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'val_iou': [],
            'val_f1': [],
            'val_dice': [],
            'val_precision': [],
            'val_recall': [],
            'val_accuracy': [],
            'learning_rate': [],
        }
        self.best_metrics = {
            'best_iou': 0.0,
            'best_f1': 0.0,
            'best_epoch': 0,
        }
    
    def update(self, metrics: dict, epoch: int):
        """Update history with new metrics"""
        for key, value in metrics.items():
            if key in self.history:
                self.history[key].append(value)
        
        # Update best metrics
        if 'val_iou' in metrics and metrics['val_iou'] > self.best_metrics['best_iou']:
            self.best_metrics['best_iou'] = metrics['val_iou']
            self.best_metrics['best_epoch'] = epoch
        
        if 'val_f1' in metrics and metrics['val_f1'] > self.best_metrics['best_f1']:
            self.best_metrics['best_f1'] = metrics['val_f1']
    
    def get_history(self) -> dict:
        """Get all history"""
        return self.history
    
    def get_best_metrics(self) -> dict:
        """Get best metrics"""
        return self.best_metrics
    
    def save(self, filepath: str):
        """Save history to file"""
        import json
        with open(filepath, 'w') as f:
            json.dump({
                'history': self.history,
                'best_metrics': self.best_metrics,
            }, f, indent=2)
    
    def load(self, filepath: str):
        """Load history from file"""
        import json
        with open(filepath, 'r') as f:
            data = json.load(f)
            self.history = data['history']
            self.best_metrics = data['best_metrics']


# ==================== ODS/OIS Metrics ====================

def get_statistics(pred: np.ndarray, gt: np.ndarray) -> Tuple[int, int, int]:

    tp = np.sum((pred == 1) & (gt == 1))
    fp = np.sum((pred == 1) & (gt == 0))
    fn = np.sum((pred == 0) & (gt == 1))
    return int(tp), int(fp), int(fn)


def cal_mIoU_metrics(pred_list: List[np.ndarray], gt_list: List[np.ndarray], thresh_step: float = 0.05) -> float:

    thresholds = np.arange(0.0, 1.0, thresh_step)
    final_iou = []
    
    for thresh in tqdm(thresholds, desc="  mIoU thresholds", leave=False):
        iou_list = []
        for pred, gt in zip(pred_list, gt_list):
            gt_img = gt.astype('uint8')
            pred_img = (pred > thresh).astype('uint8')
            TP = np.sum((pred_img == 1) & (gt_img == 1))
            TN = np.sum((pred_img == 0) & (gt_img == 0))
            FP = np.sum((pred_img == 1) & (gt_img == 0))
            FN = np.sum((pred_img == 0) & (gt_img == 1))
            if (FN + FP + TP) <= 0:
                iou = 0
            else:
                iou_1 = TP / (FN + FP + TP)
                iou_0 = TN / (FN + FP + TN) if (FN + FP + TN) > 0 else 0
                iou = (iou_1 + iou_0) / 2
            iou_list.append(iou)
        ave_iou = np.mean(np.array(iou_list))
        final_iou.append(ave_iou)
    mIoU = np.max(np.array(final_iou))
    return float(mIoU)


def cal_ODS_metrics(pred_list: List[np.ndarray], gt_list: List[np.ndarray], thresh_step: float = 0.05) -> float:

    thresholds = np.arange(0.0, 1.0, thresh_step)
    final_ODS = []
    
    for thresh in tqdm(thresholds, desc="  ODS thresholds", leave=False):
        ODS_list = []
        for pred, gt in zip(pred_list, gt_list):
            gt_img = gt.astype('uint8')
            pred_img = (pred > thresh).astype('uint8')
            tp, fp, fn = get_statistics(pred_img, gt_img)
            p_acc = 1.0 if tp == 0 and fp == 0 else tp / (tp + fp)
            r_acc = tp / (tp + fn) if (tp + fn) > 0 else 0
            F1 = 2 * p_acc * r_acc / (p_acc + r_acc) if (p_acc + r_acc) > 0 else 0
            ODS_list.append(F1)
        ave_F1 = np.mean(np.array(ODS_list))
        final_ODS.append(ave_F1)
    ODS = np.max(np.array(final_ODS))
    return float(ODS)


def cal_OIS_metrics(pred_list: List[np.ndarray], gt_list: List[np.ndarray], thresh_step: float = 0.05) -> float:

    thresholds = np.arange(0.0, 1.0, thresh_step)
    final_F1_list = []
    
    for pred, gt in tqdm(zip(pred_list, gt_list), total=len(pred_list), desc="  OIS images", leave=False):
        F1_list = []
        for thresh in thresholds:
            gt_img = gt.astype('uint8')
            pred_img = (pred > thresh).astype('uint8')
            tp, fp, fn = get_statistics(pred_img, gt_img)
            p_acc = 1.0 if tp == 0 and fp == 0 else tp / (tp + fp)
            r_acc = tp / (tp + fn) if (tp + fn) > 0 else 0
            F1 = 2 * p_acc * r_acc / (p_acc + r_acc) if (p_acc + r_acc) > 0 else 0
            F1_list.append(F1)
        max_F1 = np.max(np.array(F1_list))
        final_F1_list.append(max_F1)
    final_F1 = np.mean(np.array(final_F1_list))
    return float(final_F1)


def cal_prf_metrics(pred_list: List[np.ndarray], gt_list: List[np.ndarray], thresh: float = 0.5) -> Tuple[float, float, float]:

    statistics = []
    for pred, gt in zip(pred_list, gt_list):
        gt_img = gt.astype('uint8')
        pred_img = (pred > thresh).astype('uint8')
        statistics.append(get_statistics(pred_img, gt_img))
    
    total_tp = sum([s[0] for s in statistics])
    total_fp = sum([s[1] for s in statistics])
    total_fn = sum([s[2] for s in statistics])
    
    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    
    return float(precision), float(recall), float(f1)


def calculate_metrics(pred_list: List[Union[np.ndarray, torch.Tensor]], 
                     gt_list: List[Union[np.ndarray, torch.Tensor]], 
                     thresh: float = 0.5,
                     thresh_step: float = 0.05) -> dict:  
  
    print("\n🔄 Converting predictions to numpy arrays...")
    

    pred_np_list = []
    gt_np_list = []
    
    for i, (pred, gt) in enumerate(zip(pred_list, gt_list)):
        # 转换为numpy
        if isinstance(pred, torch.Tensor):
            pred = pred.detach().cpu().numpy()
        if isinstance(gt, torch.Tensor):
            gt = gt.detach().cpu().numpy()
        

        while pred.ndim > 2:
            pred = pred.squeeze(0)
        while gt.ndim > 2:
            gt = gt.squeeze(0)
        

        if pred.max() > 1.0 or pred.min() < 0.0:
            pred = 1.0 / (1.0 + np.exp(-pred))  # sigmoid
        
        pred_np_list.append(pred.astype(np.float32))
        gt_np_list.append(gt.astype(np.float32))
        
        if (i + 1) % 50 == 0:
            print(f"  Processed {i+1}/{len(pred_list)} samples...")
    
    print(f"✅ Converted {len(pred_np_list)} samples")
    

    print("📊 Computing mIoU...")
    miou = cal_mIoU_metrics(pred_np_list, gt_np_list, thresh_step=thresh_step)
    
    print("📊 Computing ODS...")
    ods = cal_ODS_metrics(pred_np_list, gt_np_list, thresh_step=thresh_step)
    
    print("📊 Computing OIS...")
    ois = cal_OIS_metrics(pred_np_list, gt_np_list, thresh_step=thresh_step)
    
    print("📊 Computing P/R/F1...")
    precision, recall, f1 = cal_prf_metrics(pred_np_list, gt_np_list, thresh=thresh)
    
    print("✅ All metrics computed!")
    
    return {
        'miou': miou,
        'ods': ods,
        'ois': ois,
        'f1': f1,
        'precision': precision,
        'recall': recall,
    }

