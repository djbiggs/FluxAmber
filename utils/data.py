"""
Data loading utilities for crack and lunar lineament datasets

Supports:
- CrackMap, DeepCrack, Crack500
- LROC lunar lineament datasets
"""

import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from PIL import Image
import numpy as np
from typing import Tuple, Optional, Callable, Dict, List
import albumentations as A
from albumentations.pytorch import ToTensorV2


class SegmentationDataset(Dataset):
    """
    Generic segmentation dataset
    
    Expects directory structure:
    dataset_root/
        train_img/
        train_lab/
        val_img/
        val_lab/
        test_img/
        test_lab/
    """
    
    def __init__(
        self,
        root_dir: Path,
        split: str = 'train',
        transform: Optional[Callable] = None,
        image_size: Tuple[int, int] = (256, 256),
        augmentation: bool = True
    ):
        """
        Args:
            root_dir: Dataset root directory
            split: 'train', 'val', or 'test'
            transform: Custom transform (if None, use default)
            image_size: Target image size (H, W)
            augmentation: Apply data augmentation (only for training)
        """
        self.root_dir = Path(root_dir)
        self.split = split
        self.image_size = image_size
        
        # Get image and label directories
        self.image_dir = self.root_dir / f'{split}_img'
        self.label_dir = self.root_dir / f'{split}_lab'
        
        if not self.image_dir.exists():
            raise ValueError(f"Image directory not found: {self.image_dir}")
        if not self.label_dir.exists():
            raise ValueError(f"Label directory not found: {self.label_dir}")
        
        # Get image files
        self.image_files = sorted(list(self.image_dir.glob('*.png')) + 
                                  list(self.image_dir.glob('*.jpg')))
        
        if len(self.image_files) == 0:
            raise ValueError(f"No images found in {self.image_dir}")
        
        # Setup transforms
        if transform is not None:
            self.transform = transform
        else:
            self.transform = self._get_default_transform(
                split == 'train' and augmentation
            )
    
    def _get_default_transform(self, augmentation: bool = True):
        """Get default albumentations transform"""
        
        if augmentation:
            # Training augmentation
            transform = A.Compose([
                # Resize
                A.Resize(self.image_size[0], self.image_size[1]),
                
                # Geometric augmentation
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5),
                A.ShiftScaleRotate(
                    shift_limit=0.1,
                    scale_limit=0.1,
                    rotate_limit=15,
                    border_mode=0,
                    p=0.5
                ),
                
                # Appearance augmentation
                A.RandomBrightnessContrast(
                    brightness_limit=0.2,
                    contrast_limit=0.2,
                    p=0.5
                ),
                A.GaussNoise(var_limit=(10, 50), p=0.3),
                A.GaussianBlur(blur_limit=(3, 5), p=0.2),
                
                # Normalize and convert to tensor
                A.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                ),
                ToTensorV2()
            ])
        else:
            # Validation/test (no augmentation)
            transform = A.Compose([
                A.Resize(self.image_size[0], self.image_size[1]),
                A.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                ),
                ToTensorV2()
            ])
        
        return transform
    
    def __len__(self) -> int:
        return len(self.image_files)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
        """
        Returns:
            image: (3, H, W) tensor
            mask: (1, H, W) tensor
            metadata: dict with 'filename', etc.
        """
        # Load image
        image_path = self.image_files[idx]
        image = np.array(Image.open(image_path).convert('RGB'))
        
        # Load label
        label_path = self.label_dir / image_path.name
        if not label_path.exists():
            # Try different extensions
            label_path = label_path.with_suffix('.png')
            if not label_path.exists():
                raise ValueError(f"Label not found for {image_path.name}")
        
        mask = np.array(Image.open(label_path).convert('L'))
        
        # Binarize mask (0 or 255 -> 0 or 1)
        mask = (mask > 127).astype(np.float32)
        
        # Apply transforms
        if self.transform is not None:
            transformed = self.transform(image=image, mask=mask)
            image = transformed['image']
            mask = transformed['mask']
        
        # Ensure mask has channel dimension
        if mask.dim() == 2:
            mask = mask.unsqueeze(0)
        
        # Metadata
        metadata = {
            'filename': image_path.name,
            'image_path': str(image_path),
            'label_path': str(label_path)
        }
        
        return image, mask, metadata


def create_dataloader(
    dataset_name: str,
    data_root: Path,
    split: str,
    batch_size: int,
    num_workers: int = 4,
    image_size: Tuple[int, int] = (256, 256),
    augmentation: bool = True,
    shuffle: bool = None
) -> DataLoader:
    """
    Create dataloader for a specific dataset
    
    Args:
        dataset_name: 'crackmap', 'deepcrack', 'crack500', 'moon_linear_final'
        data_root: Root directory containing datasets
        split: 'train', 'val', or 'test'
        batch_size: Batch size
        num_workers: Number of workers
        image_size: Target image size
        augmentation: Apply augmentation (auto-disabled for val/test)
        shuffle: Shuffle data (if None, auto-set based on split)
    
    Returns:
        DataLoader
    """
    # Dataset path mapping
    DATASET_PATHS = {
        'crackmap': 'CrackDatasets/CrackMap',
        'deepcrack': 'CrackDatasets/DeepCrack',
        'crack500': 'CrackDatasets/crack500',
        'moon_linear': 'LROC_LineamentDatasets/moon_linear_final',
    }
    
    # Auto-disable augmentation for val/test
    if split in ['val', 'test']:
        augmentation = False
    
    # Auto-set shuffle
    if shuffle is None:
        shuffle = (split == 'train')
    
    # Get dataset directory (convert to Path if string)
    data_root = Path(data_root) if isinstance(data_root, str) else data_root
    
    # Map dataset name to actual path
    if dataset_name in DATASET_PATHS:
        dataset_dir = data_root / DATASET_PATHS[dataset_name]
    else:
        dataset_dir = data_root / dataset_name
    
    if not dataset_dir.exists():
        raise ValueError(f"Dataset directory not found: {dataset_dir}\n"
                        f"Available datasets: {list(DATASET_PATHS.keys())}")
    
    # Create dataset
    dataset = SegmentationDataset(
        root_dir=dataset_dir,
        split=split,
        image_size=image_size,
        augmentation=augmentation
    )
    
    # Create dataloader
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=(split == 'train')  # Drop last incomplete batch for training
    )
    
    return dataloader


def get_dataset_info(dataset_name: str, data_root: Path) -> Dict:
    """
    Get information about a dataset
    
    Args:
        dataset_name: Dataset name
        data_root: Root directory
    
    Returns:
        Dictionary with dataset info
    """
    dataset_dir = data_root / dataset_name
    
    info = {
        'name': dataset_name,
        'path': str(dataset_dir),
        'exists': dataset_dir.exists()
    }
    
    if dataset_dir.exists():
        # Count images in each split
        for split in ['train', 'val', 'test']:
            img_dir = dataset_dir / f'{split}_img'
            if img_dir.exists():
                n_images = len(list(img_dir.glob('*.png')) + list(img_dir.glob('*.jpg')))
                info[f'{split}_images'] = n_images
            else:
                info[f'{split}_images'] = 0
        
        info['total_images'] = sum(
            info.get(f'{split}_images', 0) 
            for split in ['train', 'val', 'test']
        )
    
    return info


def visualize_batch(
    images: torch.Tensor,
    masks: torch.Tensor,
    predictions: Optional[torch.Tensor] = None,
    num_samples: int = 4
) -> np.ndarray:
    """
    Visualize a batch of images, masks, and predictions
    
    Args:
        images: (B, 3, H, W) images
        masks: (B, 1, H, W) ground truth masks
        predictions: (B, 1, H, W) predicted masks (optional)
        num_samples: Number of samples to visualize
    
    Returns:
        Grid of images as numpy array (H, W, 3)
    """
    import matplotlib.pyplot as plt
    from torchvision.utils import make_grid
    
    num_samples = min(num_samples, images.shape[0])
    
    # Denormalize images
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    images_denorm = images[:num_samples] * std + mean
    images_denorm = torch.clamp(images_denorm, 0, 1)
    
    # Prepare masks
    masks_vis = masks[:num_samples].repeat(1, 3, 1, 1)
    
    # Create grid
    if predictions is not None:
        # Apply sigmoid to predictions
        predictions = torch.sigmoid(predictions[:num_samples])
        predictions_vis = predictions.repeat(1, 3, 1, 1)
        
        # Combine: image | mask | prediction
        grid = torch.cat([images_denorm, masks_vis, predictions_vis], dim=0)
        grid = make_grid(grid, nrow=num_samples, padding=2, pad_value=1)
    else:
        # Combine: image | mask
        grid = torch.cat([images_denorm, masks_vis], dim=0)
        grid = make_grid(grid, nrow=num_samples, padding=2, pad_value=1)
    
    # Convert to numpy
    grid_np = grid.permute(1, 2, 0).cpu().numpy()
    
    return grid_np


# Example usage and testing
if __name__ == '__main__':
    print("=" * 80)
    print("Testing Data Loading Utilities")
    print("=" * 80)
    
    # Test dataset info
    data_root = Path('data')
    
    print("\n1. Testing dataset info...")
    for dataset in ['CrackDatasets/CrackMap', 'LROC_LineamentDatasets/moon_linear_final']:
        info = get_dataset_info(dataset, data_root)
        print(f"\nDataset: {info['name']}")
        print(f"  Path: {info['path']}")
        print(f"  Exists: {info['exists']}")
        if info['exists']:
            print(f"  Train: {info.get('train_images', 0)} images")
            print(f"  Val: {info.get('val_images', 0)} images")
            print(f"  Test: {info.get('test_images', 0)} images")
            print(f"  Total: {info.get('total_images', 0)} images")
    
    print("\n✅ Data utilities ready to use!")

