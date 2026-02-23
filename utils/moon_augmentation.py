

import cv2
import numpy as np
import torch
import albumentations as A
from albumentations.pytorch import ToTensorV2


def get_moon_train_transform(image_size=512):

    return A.Compose([

        A.RandomRotate90(p=0.5),
        A.Flip(p=0.5),
        A.ShiftScaleRotate(
            shift_limit=0.1,
            scale_limit=0.2,
            rotate_limit=45,
            border_mode=cv2.BORDER_CONSTANT,
            value=0,
            p=0.7
        ),
        

        A.OneOf([

            A.CLAHE(clip_limit=4.0, tile_grid_size=(8, 8), p=1.0),

            A.RandomBrightnessContrast(
                brightness_limit=0.2,
                contrast_limit=0.3,
                p=1.0
            ),
   
            A.RandomGamma(gamma_limit=(80, 120), p=1.0),
        ], p=0.9), 
        
 
        A.OneOf([
            A.Sharpen(alpha=(0.2, 0.5), lightness=(0.5, 1.0), p=1.0),
            A.UnsharpMask(blur_limit=(3, 5), p=1.0),
        ], p=0.5),
        

        A.OneOf([
            A.GaussNoise(var_limit=(10.0, 30.0), p=1.0),
            A.ISONoise(color_shift=(0.01, 0.05), intensity=(0.1, 0.3), p=1.0),
        ], p=0.3),
        

        A.OneOf([
            A.MotionBlur(blur_limit=3, p=1.0),
            A.GaussianBlur(blur_limit=(3, 5), p=1.0),
        ], p=0.2),
        

        A.ElasticTransform(
            alpha=50,
            sigma=5,
            alpha_affine=5,
            p=0.3
        ),
        
        A.GridDistortion(
            num_steps=5,
            distort_limit=0.2,
            p=0.3
        ),
        

        A.Resize(image_size, image_size),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])


def get_moon_val_transform(image_size=512):

    return A.Compose([

        A.CLAHE(clip_limit=3.0, tile_grid_size=(8, 8), p=1.0),
        A.Resize(image_size, image_size),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])


def enhance_moon_image_realtime(image):

    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        is_color = True
    else:
        gray = image.copy()
        is_color = False

    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    

    kernel_sharpen = np.array([
        [-1, -1, -1],
        [-1,  9, -1],
        [-1, -1, -1]
    ])
    sharpened = cv2.filter2D(enhanced, -1, kernel_sharpen)
    

    gamma = 1.2
    normalized = sharpened / 255.0
    gamma_corrected = np.power(normalized, gamma)
    result = (gamma_corrected * 255).astype(np.uint8)
    

    if is_color:
        result = cv2.cvtColor(result, cv2.COLOR_GRAY2BGR)
    
    return result



def get_standard_train_transform(image_size=512):

    return A.Compose([
        A.RandomRotate90(p=0.5),
        A.Flip(p=0.5),
        A.ShiftScaleRotate(
            shift_limit=0.1,
            scale_limit=0.2,
            rotate_limit=45,
            p=0.7
        ),
        A.Resize(image_size, image_size),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])


def get_moon_train_transform_conservative(image_size=512):

    return A.Compose([

        A.RandomRotate90(p=0.5),
        A.Flip(p=0.5),
        A.ShiftScaleRotate(
            shift_limit=0.05,      
            scale_limit=0.1,       
            rotate_limit=15,       
            border_mode=cv2.BORDER_CONSTANT,
            value=0,
            p=0.5                  
        ),
        

        A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=0.6),  
        
  
        A.Sharpen(alpha=(0.1, 0.3), lightness=(0.8, 1.0), p=0.3),  
        

        A.Resize(image_size, image_size),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])


def get_moon_train_transform_minimal(image_size=512):

    return A.Compose([
        A.RandomRotate90(p=0.5),
        A.Flip(p=0.5),
        A.Resize(image_size, image_size),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])

