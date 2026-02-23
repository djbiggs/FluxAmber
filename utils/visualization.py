
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')  
import matplotlib.pyplot as plt
from matplotlib import font_manager
import torch
import torch.nn.functional as F
from typing import List, Tuple, Optional, Dict  
import cv2
from pathlib import Path



plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 10
plt.rcParams['axes.unicode_minus'] = False  


class SegmentationVisualizer:
    """分割结果可视化器 - 适合顶刊论文"""
    
    def __init__(self, save_dir: str):
        """
        Args:
            save_dir: 保存目录
        """
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        # 颜色配置
        self.colors = {
            'tp': [0, 255, 0],      # True Positive - Green
            'fp': [255, 0, 0],      # False Positive - Red
            'fn': [0, 0, 255],      # False Negative - Blue
            'tn': [0, 0, 0],        # True Negative - Black
        }
    
    def visualize_comparison(
        self,
        image: np.ndarray,
        ground_truth: np.ndarray,
        prediction: np.ndarray,
        save_path: str,
        title: str = "Segmentation Results",
        show_metrics: bool = True
    ):


        fig, axes = plt.subplots(1, 4, figsize=(20, 5))
        
        # 计算指标
        tp = ((ground_truth == 1) & (prediction == 1)).sum()
        fp = ((ground_truth == 0) & (prediction == 1)).sum()
        fn = ((ground_truth == 1) & (prediction == 0)).sum()
        precision = tp / (tp + fp + 1e-6)
        recall = tp / (tp + fn + 1e-6)
        f1 = 2 * precision * recall / (precision + recall + 1e-6)
        iou = tp / (tp + fp + fn + 1e-6)
        
        # 1. Original Image
        axes[0].imshow(image.astype(np.uint8))
        axes[0].set_title('Input Image', fontsize=14, fontweight='bold')
        axes[0].axis('off')
        
        # 2. Ground Truth
        axes[1].imshow(ground_truth, cmap='gray')
        axes[1].set_title('Ground Truth', fontsize=14, fontweight='bold')
        axes[1].axis('off')
        
        # 3. Prediction
        axes[2].imshow(prediction, cmap='gray')
        if show_metrics:
            axes[2].set_title(f'Prediction\nIoU={iou:.3f} F1={f1:.3f}', 
                            fontsize=14, fontweight='bold')
        else:
            axes[2].set_title('Prediction', fontsize=14, fontweight='bold')
        axes[2].axis('off')
        
        # 4. Error Map (TP=Green, FP=Red, FN=Blue)
        error_map = self._create_error_map(ground_truth, prediction)
        axes[3].imshow(error_map)
        if show_metrics:
            axes[3].set_title(f'Error Analysis\nP={precision:.3f} R={recall:.3f}', 
                            fontsize=14, fontweight='bold')
        else:
            axes[3].set_title('Error Analysis', fontsize=14, fontweight='bold')
        axes[3].axis('off')
        
        # 添加图例
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='green', label='TP (Correct)'),
            Patch(facecolor='red', label='FP (False Alarm)'),
            Patch(facecolor='blue', label='FN (Missed)')
        ]
        axes[3].legend(handles=legend_elements, loc='upper right', fontsize=10)
        
        plt.suptitle(title, fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    
    def visualize_heatmap(
        self,
        image: np.ndarray,
        probability_map: np.ndarray,
        ground_truth: np.ndarray,
        save_path: str,
        title: str = "Probability Heatmap"
    ):
    
        fig, axes = plt.subplots(1, 4, figsize=(20, 5))
        
        # 计算不确定性 (离0.5越近越不确定)
        uncertainty = 1 - 2 * np.abs(probability_map - 0.5)
        
        # 1. Original Image
        axes[0].imshow(image.astype(np.uint8))
        axes[0].set_title('Input Image', fontsize=14, fontweight='bold')
        axes[0].axis('off')
        
        # 2. Ground Truth
        axes[1].imshow(ground_truth, cmap='gray')
        axes[1].set_title('Ground Truth', fontsize=14, fontweight='bold')
        axes[1].axis('off')
        
        # 3. Probability Heatmap
        im2 = axes[2].imshow(probability_map, cmap='jet', vmin=0, vmax=1)
        axes[2].set_title('Probability Map', fontsize=14, fontweight='bold')
        axes[2].axis('off')
        plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)
        
        # 4. Uncertainty Map
        im3 = axes[3].imshow(uncertainty, cmap='hot', vmin=0, vmax=1)
        axes[3].set_title('Uncertainty\n(red=uncertain)', fontsize=14, fontweight='bold')
        axes[3].axis('off')
        plt.colorbar(im3, ax=axes[3], fraction=0.046, pad=0.04)
        
        plt.suptitle(title, fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    
    def visualize_boundary_error(
        self,
        image: np.ndarray,
        ground_truth: np.ndarray,
        prediction: np.ndarray,
        save_path: str,
        boundary_width: int = 3,
        title: str = "Boundary Error Analysis",
        show_metrics: bool = True
    ):
        """
        生成边界误差分析图（带详细指标）
        
        Args:
            image: (H, W, 3) RGB图像
            ground_truth: (H, W) 二值GT
            prediction: (H, W) 二值预测
            save_path: 保存路径
            boundary_width: 边界宽度（像素）
            title: 图片标题
            show_metrics: 是否显示边界指标
        """
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        

        gt_boundary = self._extract_boundary(ground_truth, boundary_width)
        pred_boundary = self._extract_boundary(prediction, boundary_width)
        

        gt_boundary_pixels = int(gt_boundary.sum())
        pred_boundary_pixels = int(pred_boundary.sum())
        
        if show_metrics:

            boundary_tp = int(((gt_boundary > 0) & (pred_boundary > 0)).sum())
            boundary_fp = int(((gt_boundary == 0) & (pred_boundary > 0)).sum())
            boundary_fn = int(((gt_boundary > 0) & (pred_boundary == 0)).sum())
            

            boundary_iou = boundary_tp / (boundary_tp + boundary_fp + boundary_fn + 1e-6)
            boundary_precision = boundary_tp / (boundary_tp + boundary_fp + 1e-6)
            boundary_recall = boundary_tp / (boundary_tp + boundary_fn + 1e-6)
            boundary_f1 = 2 * boundary_precision * boundary_recall / (boundary_precision + boundary_recall + 1e-6)
        

        img_with_gt = image.copy()
        img_with_gt[gt_boundary > 0] = [0, 255, 0]  # Green
        axes[0].imshow(img_with_gt.astype(np.uint8))
        if show_metrics:
            axes[0].set_title(f'GT Boundary\nPixels: {gt_boundary_pixels}', 
                            fontsize=14, fontweight='bold')
        else:
            axes[0].set_title('GT Boundary (Green)', fontsize=14, fontweight='bold')
        axes[0].axis('off')
        

        img_with_pred = image.copy()
        img_with_pred[pred_boundary > 0] = [255, 0, 0]  # Red
        axes[1].imshow(img_with_pred.astype(np.uint8))
        if show_metrics:
            axes[1].set_title(f'Pred Boundary\nPixels: {pred_boundary_pixels}', 
                            fontsize=14, fontweight='bold')
        else:
            axes[1].set_title('Pred Boundary (Red)', fontsize=14, fontweight='bold')
        axes[1].axis('off')
        
 
        img_with_both = image.copy()
        # GT boundary - Green
        img_with_both[gt_boundary > 0] = [0, 255, 0]
        # Pred boundary - Red (will overlap with GT)
        img_with_both[pred_boundary > 0] = [255, 0, 0]
        # Correct boundary (overlap) - Yellow
        correct_boundary = (gt_boundary > 0) & (pred_boundary > 0)
        img_with_both[correct_boundary] = [255, 255, 0]
        
        axes[2].imshow(img_with_both.astype(np.uint8))
        if show_metrics:
            axes[2].set_title(
                f'Boundary Comparison\n'
                f'IoU={boundary_iou:.3f} F1={boundary_f1:.3f}\n'
                f'P={boundary_precision:.3f} R={boundary_recall:.3f}',
                fontsize=14, fontweight='bold'
            )
        else:
            axes[2].set_title('Boundary Comparison', fontsize=14, fontweight='bold')
        axes[2].axis('off')
        

        from matplotlib.patches import Patch
        if show_metrics:
            legend_elements = [
                Patch(facecolor='green', label=f'GT Only ({boundary_fn} px)'),
                Patch(facecolor='red', label=f'Pred Only ({boundary_fp} px)'),
                Patch(facecolor='yellow', label=f'Correct ({boundary_tp} px)')
            ]
        else:
            legend_elements = [
                Patch(facecolor='green', label='GT Only'),
                Patch(facecolor='red', label='Pred Only'),
                Patch(facecolor='yellow', label='Correct')
            ]
        axes[2].legend(handles=legend_elements, loc='upper right', fontsize=10)
        
        plt.suptitle(title, fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    
    def visualize_compact_panel(
        self,
        image: np.ndarray,
        ground_truth: np.ndarray,
        prediction: np.ndarray,
        probability_map: Optional[np.ndarray],
        save_path: str,
        title: Optional[str] = None
    ):



        tp = ((ground_truth == 1) & (prediction == 1)).sum()
        fp = ((ground_truth == 0) & (prediction == 1)).sum()
        fn = ((ground_truth == 1) & (prediction == 0)).sum()
        precision = tp / (tp + fp + 1e-6)
        recall = tp / (tp + fn + 1e-6)
        f1 = 2 * precision * recall / (precision + recall + 1e-6)
        iou = tp / (tp + fp + fn + 1e-6)

        prob_map = probability_map if probability_map is not None else prediction.astype(np.float32)
        prob_map = np.clip(prob_map, 0.0, 1.0)


        gt_boundary = self._extract_boundary(ground_truth, width=3)
        pred_boundary = self._extract_boundary(prediction, width=3)
        boundary_tp = int(((gt_boundary > 0) & (pred_boundary > 0)).sum())
        boundary_fp = int(((gt_boundary == 0) & (pred_boundary > 0)).sum())
        boundary_fn = int(((gt_boundary > 0) & (pred_boundary == 0)).sum())
        boundary_precision = boundary_tp / (boundary_tp + boundary_fp + 1e-6)
        boundary_recall = boundary_tp / (boundary_tp + boundary_fn + 1e-6)
        boundary_f1 = 2 * boundary_precision * boundary_recall / (boundary_precision + boundary_recall + 1e-6)

        fig, axes = plt.subplots(2, 3, figsize=(18, 11))

        axes[0, 0].imshow(image.astype(np.uint8))
        axes[0, 0].set_title('Input Image', fontsize=14, fontweight='bold')
        axes[0, 0].axis('off')

        axes[0, 1].imshow(ground_truth, cmap='gray')
        axes[0, 1].set_title('Ground Truth', fontsize=14, fontweight='bold')
        axes[0, 1].axis('off')

        axes[0, 2].imshow(prediction, cmap='gray')
        axes[0, 2].set_title(
            f'Prediction\nIoU={iou:.3f} F1={f1:.3f}',
            fontsize=14,
            fontweight='bold'
        )
        axes[0, 2].axis('off')

        error_map = self._create_error_map(ground_truth, prediction)
        axes[1, 0].imshow(error_map)
        axes[1, 0].set_title(
            f'Error Map\nP={precision:.3f} R={recall:.3f}',
            fontsize=13,
            fontweight='bold'
        )
        axes[1, 0].axis('off')

        im_heatmap = axes[1, 1].imshow(prob_map, cmap='jet', vmin=0, vmax=1)
        axes[1, 1].set_title('Probability Heatmap', fontsize=13, fontweight='bold')
        axes[1, 1].axis('off')
        fig.colorbar(im_heatmap, ax=axes[1, 1], fraction=0.046, pad=0.04)

        boundary_overlay = image.copy()

        boundary_overlay[gt_boundary > 0] = [0, 255, 0]
        boundary_overlay[pred_boundary > 0] = [255, 0, 0]
        overlap = (gt_boundary > 0) & (pred_boundary > 0)
        boundary_overlay[overlap] = [255, 255, 0]
        axes[1, 2].imshow(boundary_overlay.astype(np.uint8))
        axes[1, 2].set_title(
            f'Boundary Comparison\nF1={boundary_f1:.3f}',
            fontsize=13,
            fontweight='bold'
        )
        axes[1, 2].axis('off')

        if title:
            plt.suptitle(title, fontsize=16, fontweight='bold')

        plt.tight_layout(rect=[0, 0, 1, 0.97])
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()

    def visualize_merged_samples(
        self,
        samples_data: List[Dict],
        save_path: str,
        vis_type: str = 'comparison',
        max_samples: int = 4,
        title: str = None
    ):
     
        n_samples = min(len(samples_data), max_samples)
        
        if vis_type == 'comparison':
            self._visualize_merged_comparison(samples_data[:n_samples], save_path, title)
        elif vis_type == 'boundary':
            self._visualize_merged_boundary(samples_data[:n_samples], save_path, title)
        elif vis_type == 'heatmap':
            self._visualize_merged_heatmap(samples_data[:n_samples], save_path, title)
        else:
            raise ValueError(f"Unknown vis_type: {vis_type}")
    
    def _visualize_merged_comparison(
        self,
        samples_data: List[Dict],
        save_path: str,
        title: Optional[str] = None
    ):
   
        n_samples = len(samples_data)
        fig, axes = plt.subplots(4, n_samples, figsize=(5*n_samples, 16))
        
        if n_samples == 1:
            axes = axes.reshape(-1, 1)
        
        for i, sample in enumerate(samples_data):
            img = sample['image']
            gt = sample['gt']
            pred = sample['pred']
            sample_title = sample.get('title', f'Sample {i+1}')
            
            # 计算指标
            tp = ((gt == 1) & (pred == 1)).sum()
            fp = ((gt == 0) & (pred == 1)).sum()
            fn = ((gt == 1) & (pred == 0)).sum()
            iou = tp / (tp + fp + fn + 1e-6)
            f1 = 2 * tp / (2 * tp + fp + fn + 1e-6)
            
            # Row 1: Image
            axes[0, i].imshow(img.astype(np.uint8))
            axes[0, i].set_title(f'{sample_title}\nIoU={iou:.3f}', 
                               fontsize=12, fontweight='bold')
            axes[0, i].axis('off')
            
            # Row 2: GT
            axes[1, i].imshow(gt, cmap='gray')
            axes[1, i].set_title('Ground Truth', fontsize=11, fontweight='bold')
            axes[1, i].axis('off')
            
            # Row 3: Pred
            axes[2, i].imshow(pred, cmap='gray')
            axes[2, i].set_title(f'Prediction\nF1={f1:.3f}', 
                               fontsize=11, fontweight='bold')
            axes[2, i].axis('off')
            
            # Row 4: Error Map
            error_map = self._create_error_map(gt, pred)
            axes[3, i].imshow(error_map)
            axes[3, i].set_title('Error Map', fontsize=11, fontweight='bold')
            axes[3, i].axis('off')
        
        if title:
            plt.suptitle(title, fontsize=16, fontweight='bold', y=0.995)
        else:
            plt.suptitle('Comparison - Multiple Samples', fontsize=16, fontweight='bold', y=0.995)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"✅ Merged comparison saved: {save_path}")
    
    def _visualize_merged_boundary(
        self,
        samples_data: List[Dict],
        save_path: str,
        title: Optional[str] = None,
        boundary_width: int = 3
    ):

        n_samples = len(samples_data)
        fig, axes = plt.subplots(3, n_samples, figsize=(6*n_samples, 15))
        
        if n_samples == 1:
            axes = axes.reshape(-1, 1)
        
        for i, sample in enumerate(samples_data):
            img = sample['image']
            gt = sample['gt']
            pred = sample['pred']
            sample_title = sample.get('title', f'Sample {i+1}')
            

            gt_boundary = self._extract_boundary(gt, boundary_width)
            pred_boundary = self._extract_boundary(pred, boundary_width)
            

            gt_px = int(gt_boundary.sum())
            pred_px = int(pred_boundary.sum())
            boundary_tp = int(((gt_boundary > 0) & (pred_boundary > 0)).sum())
            boundary_fp = int(((gt_boundary == 0) & (pred_boundary > 0)).sum())
            boundary_fn = int(((gt_boundary > 0) & (pred_boundary == 0)).sum())
            boundary_iou = boundary_tp / (boundary_tp + boundary_fp + boundary_fn + 1e-6)
            boundary_f1 = 2 * boundary_tp / (2 * boundary_tp + boundary_fp + boundary_fn + 1e-6)
            
            # Row 1: GT Boundary
            img_gt = img.copy()
            img_gt[gt_boundary > 0] = [0, 255, 0]
            axes[0, i].imshow(img_gt.astype(np.uint8))
            axes[0, i].set_title(f'{sample_title}\nGT: {gt_px} px', 
                               fontsize=11, fontweight='bold')
            axes[0, i].axis('off')
            
            # Row 2: Pred Boundary
            img_pred = img.copy()
            img_pred[pred_boundary > 0] = [255, 0, 0]
            axes[1, i].imshow(img_pred.astype(np.uint8))
            axes[1, i].set_title(f'Pred: {pred_px} px', 
                               fontsize=11, fontweight='bold')
            axes[1, i].axis('off')
            
            # Row 3: Comparison
            img_comp = img.copy()
            img_comp[gt_boundary > 0] = [0, 255, 0]
            img_comp[pred_boundary > 0] = [255, 0, 0]
            correct = (gt_boundary > 0) & (pred_boundary > 0)
            img_comp[correct] = [255, 255, 0]
            axes[2, i].imshow(img_comp.astype(np.uint8))
            axes[2, i].set_title(
                f'IoU={boundary_iou:.3f}\n'
                f'F1={boundary_f1:.3f}',
                fontsize=11, fontweight='bold'
            )
            axes[2, i].axis('off')
        
        if title:
            plt.suptitle(title, fontsize=16, fontweight='bold', y=0.995)
        else:
            plt.suptitle('Boundary Analysis - Multiple Samples', fontsize=16, fontweight='bold', y=0.995)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"✅ Merged boundary saved: {save_path}")
    
    def _visualize_merged_heatmap(
        self,
        samples_data: List[Dict],
        save_path: str,
        title: Optional[str] = None
    ):

        n_samples = len(samples_data)
        fig, axes = plt.subplots(3, n_samples, figsize=(5*n_samples, 12))
        
        if n_samples == 1:
            axes = axes.reshape(-1, 1)
        
        for i, sample in enumerate(samples_data):
            img = sample['image']
            gt = sample['gt']
            prob = sample.get('prob')
            sample_title = sample.get('title', f'Sample {i+1}')
            
            if prob is None:

                prob = sample['pred'].astype(float)
            
            # Row 1: Image
            axes[0, i].imshow(img.astype(np.uint8))
            axes[0, i].set_title(f'{sample_title}', 
                               fontsize=12, fontweight='bold')
            axes[0, i].axis('off')
            
            # Row 2: Probability Heatmap
            im = axes[1, i].imshow(prob, cmap='jet', vmin=0, vmax=1)
            axes[1, i].set_title(f'Probability\n[{prob.min():.2f}, {prob.max():.2f}]', 
                               fontsize=11, fontweight='bold')
            axes[1, i].axis('off')
            plt.colorbar(im, ax=axes[1, i], fraction=0.046, pad=0.04)
            
            # Row 3: Overlay with GT
            img_gray = img.mean(axis=2) if len(img.shape) == 3 else img
            axes[2, i].imshow(img_gray, cmap='gray', alpha=0.7)
            axes[2, i].imshow(prob, cmap='jet', alpha=0.5, vmin=0, vmax=1)
            
            # GT contour
            contours = self._get_contours(gt)
            for contour in contours:
                axes[2, i].plot(contour[:, 1], contour[:, 0], 'g-', linewidth=2)
            
            axes[2, i].set_title('Overlay + GT', fontsize=11, fontweight='bold')
            axes[2, i].axis('off')
        
        if title:
            plt.suptitle(title, fontsize=16, fontweight='bold', y=0.995)
        else:
            plt.suptitle('Heatmap - Multiple Samples', fontsize=16, fontweight='bold', y=0.995)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"✅ Merged heatmap saved: {save_path}")
    
    def _get_contours(self, mask: np.ndarray) -> List:

        try:
            contours, _ = cv2.findContours(
                mask.astype(np.uint8),
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE
            )
            return [cnt[:, 0, :] for cnt in contours if len(cnt) > 10]
        except:
            return []
    
    def _create_error_map(self, gt: np.ndarray, pred: np.ndarray) -> np.ndarray:

        h, w = gt.shape
        error_map = np.zeros((h, w, 3), dtype=np.uint8)
        
        tp = (gt == 1) & (pred == 1)
        fp = (gt == 0) & (pred == 1)
        fn = (gt == 1) & (pred == 0)
        
        error_map[tp] = self.colors['tp']
        error_map[fp] = self.colors['fp']
        error_map[fn] = self.colors['fn']
        
        return error_map
    
    def _create_overlay(self, image: np.ndarray, prob_map: np.ndarray, alpha: float = 0.5) -> np.ndarray:
       
        # 将概率图转换为彩色热图
        heatmap = cv2.applyColorMap((prob_map * 255).astype(np.uint8), cv2.COLORMAP_JET)
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        
        # 叠加
        overlay = cv2.addWeighted(image.astype(np.uint8), 1-alpha, heatmap, alpha, 0)
        return overlay
    
    def _extract_boundary(self, mask: np.ndarray, width: int = 3) -> np.ndarray:

        kernel = np.ones((width, width), np.uint8)
        dilated = cv2.dilate(mask.astype(np.uint8), kernel, iterations=1)
        eroded = cv2.erode(mask.astype(np.uint8), kernel, iterations=1)
        boundary = dilated - eroded
        return boundary


class TrainingVisualizer:

    
    def __init__(self, save_dir: str):

        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
    
    def plot_training_curves(
        self,
        train_losses: List[float],
        val_losses: List[float],
        val_ious: List[float],
        val_f1s: List[float],
        save_path: str,
        smooth: bool = True,
        window_size: int = 5
    ):
       
        if smooth:
            train_losses = self._smooth_curve(train_losses, window_size)
            val_losses = self._smooth_curve(val_losses, window_size)
            val_ious = self._smooth_curve(val_ious, window_size)
            val_f1s = self._smooth_curve(val_f1s, window_size)
        

        metric_range_01 = False
        if val_ious and max(val_ious) <= 1.0:
            metric_range_01 = True
        

        if metric_range_01:
            iou_ylabel = 'IoU'
            f1_ylabel = 'F1 Score'
            iou_max = 1.0
            f1_max = 1.0
            iou_margin = 0.05  
            f1_margin = 0.05
        else:
            iou_ylabel = 'IoU (%)'
            f1_ylabel = 'F1 Score (%)'
            iou_max = 100
            f1_max = 100
            iou_margin = 5  
            f1_margin = 5
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        epochs = range(1, len(train_losses) + 1)
        
        # 1. Training Loss
        axes[0, 0].plot(epochs, train_losses, 'b-', linewidth=2, label='Train Loss')
        axes[0, 0].set_xlabel('Epoch', fontsize=12, fontweight='bold')
        axes[0, 0].set_ylabel('Loss', fontsize=12, fontweight='bold')
        axes[0, 0].set_title('Training Loss', fontsize=13, fontweight='bold')
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 0].legend(fontsize=10)
        
        # 2. Validation Loss
        axes[0, 1].plot(epochs, val_losses, 'r-', linewidth=2, label='Val Loss')
        axes[0, 1].set_xlabel('Epoch', fontsize=12, fontweight='bold')
        axes[0, 1].set_ylabel('Loss', fontsize=12, fontweight='bold')
        axes[0, 1].set_title('Validation Loss', fontsize=13, fontweight='bold')
        axes[0, 1].grid(True, alpha=0.3)
        axes[0, 1].legend(fontsize=10)
        
        # 3. Validation IoU 
        axes[1, 0].plot(epochs, val_ious, 'g-', linewidth=2, label='Val IoU')
        axes[1, 0].set_xlabel('Epoch', fontsize=12, fontweight='bold')
        axes[1, 0].set_ylabel(iou_ylabel, fontsize=12, fontweight='bold')
        axes[1, 0].set_title('Validation IoU', fontsize=13, fontweight='bold')
        axes[1, 0].grid(True, alpha=0.3)
        axes[1, 0].legend(fontsize=10)

        if val_ious:
            min_iou = min(val_ious)
            axes[1, 0].set_ylim([max(0, min_iou - iou_margin), iou_max])
        
        # 4. Validation F1 
        axes[1, 1].plot(epochs, val_f1s, 'm-', linewidth=2, label='Val F1')
        axes[1, 1].set_xlabel('Epoch', fontsize=12, fontweight='bold')
        axes[1, 1].set_ylabel(f1_ylabel, fontsize=12, fontweight='bold')
        axes[1, 1].set_title('Validation F1 Score', fontsize=13, fontweight='bold')
        axes[1, 1].grid(True, alpha=0.3)
        axes[1, 1].legend(fontsize=10)
        # 自适应纵坐标：从最小值-margin到max
        if val_f1s:
            min_f1 = min(val_f1s)
            axes[1, 1].set_ylim([max(0, min_f1 - f1_margin), f1_max])
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    
    def _smooth_curve(self, values: List[float], window_size: int = 5) -> List[float]:

        if len(values) < window_size:
            return values
        
        smoothed = []
        for i in range(len(values)):
            start = max(0, i - window_size // 2)
            end = min(len(values), i + window_size // 2 + 1)
            smoothed.append(np.mean(values[start:end]))
        
        return smoothed


def prepare_visualization_data(
    image: torch.Tensor,
    ground_truth: torch.Tensor,
    prediction: torch.Tensor,
    prob_map: Optional[torch.Tensor] = None
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
   
    # Image
    if image.dim() == 4:
        image = image[0]  # (3, H, W)
    image_np = image.cpu().numpy().transpose(1, 2, 0)  # (H, W, 3)

    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    image_np = image_np * std + mean
    image_np = np.clip(image_np * 255, 0, 255)
    
    # Ground Truth
    if ground_truth.dim() == 4:
        ground_truth = ground_truth[0, 0]  # (H, W)
    elif ground_truth.dim() == 3:
        ground_truth = ground_truth[0]
    gt_np = (ground_truth.cpu().numpy() > 0.5).astype(np.uint8)
    
    # Prediction
    if prediction.dim() == 4:
        prediction = prediction[0, 0]  # (H, W)
    elif prediction.dim() == 3:
        prediction = prediction[0]
    pred_np = (prediction.cpu().numpy() > 0.5).astype(np.uint8)
    
    # Probability Map
    prob_np = None
    if prob_map is not None:
        if prob_map.dim() == 4:
            prob_map = prob_map[0, 0]
        elif prob_map.dim() == 3:
            prob_map = prob_map[0]
        prob_np = prob_map.cpu().numpy().astype(np.float32)
    
    return image_np, gt_np, pred_np, prob_np


if __name__ == '__main__':

    print("Testing visualization utilities...")
    

    H, W = 256, 256
    image = np.random.randint(0, 255, (H, W, 3), dtype=np.uint8)
    gt = np.random.randint(0, 2, (H, W), dtype=np.uint8)
    pred = np.random.randint(0, 2, (H, W), dtype=np.uint8)
    prob = np.random.rand(H, W).astype(np.float32)
    

    save_dir = '/tmp/test_vis'
    os.makedirs(save_dir, exist_ok=True)
    
    vis = SegmentationVisualizer(save_dir)
    
    print("✅ Testing comparison visualization...")
    vis.visualize_comparison(image, gt, pred, f'{save_dir}/comparison.png')
    
    print("✅ Testing heatmap visualization...")
    vis.visualize_heatmap(image, prob, gt, f'{save_dir}/heatmap.png')
    
    print("✅ Testing boundary error visualization...")
    vis.visualize_boundary_error(image, gt, pred, f'{save_dir}/boundary.png')
    
    print("\n✅ All visualization tests passed!")
    print(f"📁 Results saved to: {save_dir}")

