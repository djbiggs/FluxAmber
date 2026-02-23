

import cv2
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2


def get_crack_train_transform(image_size=512):

    return A.Compose([

        A.RandomRotate90(p=0.5),
        A.Flip(p=0.5),
        A.ShiftScaleRotate(
            shift_limit=0.05,
            scale_limit=0.10,
            rotate_limit=15,
            border_mode=cv2.BORDER_CONSTANT,
            value=0,
            p=0.5
        ),


        A.OneOf([
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.25, p=1.0),
            A.RandomGamma(gamma_limit=(80, 120), p=1.0),
        ], p=0.8),


        A.OneOf([
            A.GaussNoise(var_limit=(5.0, 20.0), p=1.0),
            A.ISONoise(color_shift=(0.01, 0.03), intensity=(0.05, 0.2), p=1.0),
            A.JpegCompression(quality_lower=60, quality_upper=90, p=1.0),
        ], p=0.35),


        A.OneOf([
            A.MotionBlur(blur_limit=3, p=1.0),
            A.GaussianBlur(blur_limit=(3, 5), p=1.0),
        ], p=0.2),


        A.CoarseDropout(max_holes=3, max_height=int(0.1 * image_size), max_width=int(0.1 * image_size),
                        min_holes=1, fill_value=0, mask_fill_value=0, p=0.2),


        A.OneOf([
            A.UnsharpMask(blur_limit=(3, 5), p=1.0),  # 类似细化
            A.Sharpen(alpha=(0.1, 0.3), lightness=(0.8, 1.0), p=1.0),
        ], p=0.3),

        # 7) 尺寸与标准化
        A.Resize(image_size, image_size),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])


def get_crack_val_transform(image_size=512):

    return A.Compose([
        A.Resize(image_size, image_size),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])


