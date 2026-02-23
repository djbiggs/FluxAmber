"""
GeoCrack 裂缝分割增强
针对地质裂缝数据集，适配 patch 格式的图像
- 图像特点：高分辨率 patch，裂缝清晰可见
- 标注特点：精细的裂缝标注，细长目标
"""

import cv2
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2


def get_geocrack_train_transform(image_size=512):
    """
    GeoCrack 训练增强策略
    - 适度几何变换，保持裂缝结构
    - 光照与对比度增强
    - 噪声与模糊增强鲁棒性
    """
    return A.Compose([
        # 1) 尺寸调整
        A.Resize(image_size, image_size),
        
        # 2) 基础几何变换
        A.RandomRotate90(p=0.5),
        A.Flip(p=0.5),
        A.ShiftScaleRotate(
            shift_limit=0.06,
            scale_limit=0.12,
            rotate_limit=20,
            border_mode=cv2.BORDER_CONSTANT,
            value=0,
            p=0.5
        ),
        
        # 3) 光照与对比度
        A.OneOf([
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.25, p=1.0),
            A.RandomGamma(gamma_limit=(80, 120), p=1.0),
            A.CLAHE(clip_limit=3.0, tile_grid_size=(8, 8), p=1.0),
        ], p=0.7),
        
        # 4) 色彩调整
        A.OneOf([
            A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=15, p=1.0),
            A.RGBShift(r_shift_limit=10, g_shift_limit=10, b_shift_limit=10, p=1.0),
        ], p=0.3),
        
        # 5) 噪声与压缩
        A.OneOf([
            A.GaussNoise(var_limit=(5.0, 20.0), p=1.0),
            A.ISONoise(color_shift=(0.01, 0.03), intensity=(0.05, 0.2), p=1.0),
            A.JpegCompression(quality_lower=60, quality_upper=90, p=1.0),
        ], p=0.3),
        
        # 6) 轻度模糊
        A.OneOf([
            A.MotionBlur(blur_limit=3, p=1.0),
            A.GaussianBlur(blur_limit=(3, 5), p=1.0),
        ], p=0.2),
        
        # 7) 遮挡增强
        A.CoarseDropout(
            max_holes=4,
            max_height=int(0.1 * image_size),
            max_width=int(0.1 * image_size),
            min_holes=1,
            fill_value=0,
            mask_fill_value=0,
            p=0.2
        ),
        
        # 8) 锐化（增强裂缝边缘）
        A.OneOf([
            A.UnsharpMask(blur_limit=(3, 5), p=1.0),
            A.Sharpen(alpha=(0.1, 0.3), lightness=(0.8, 1.0), p=1.0),
        ], p=0.25),

        # 9) 标准化
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])


def get_geocrack_val_transform(image_size=512):
    """
    GeoCrack 验证/测试增强（无增强，仅标准化）
    """
    return A.Compose([
        A.Resize(image_size, image_size),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])


def get_geocrack_tta_transforms(image_size=512):
    """
    GeoCrack 测试时增强（TTA）列表
    """
    base_norm = A.Compose([
        A.Resize(image_size, image_size),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])
    
    tta_list = [
        base_norm,
        A.Compose([
            A.Resize(image_size, image_size),
            A.HorizontalFlip(p=1.0),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ]),
        A.Compose([
            A.Resize(image_size, image_size),
            A.VerticalFlip(p=1.0),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ]),
        A.Compose([
            A.Resize(image_size, image_size),
            A.Rotate(limit=(90, 90), p=1.0, border_mode=cv2.BORDER_CONSTANT),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ]),
    ]
    
    return tta_list
