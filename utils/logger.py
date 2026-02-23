"""
Logging utilities for training and evaluation
"""

import logging
import sys
from pathlib import Path
from typing import Optional
from datetime import datetime


def setup_logger(
    log_file: Optional[Path] = None,
    name: str = 'segline_v2',
    level: int = logging.INFO,
    console: bool = True
) -> logging.Logger:
    """
    Setup logger for training
    
    Args:
        log_file: Path to log file (if None, only console logging)
        name: Logger name
        level: Logging level
        console: Whether to log to console
    
    Returns:
        Configured logger
    """
    # Create logger
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # Remove existing handlers
    logger.handlers = []
    
    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # Console handler
    if console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(level)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
    
    # File handler
    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        
        file_handler = logging.FileHandler(log_file, mode='a')
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


class TensorBoardLogger:
    """
    TensorBoard logger wrapper
    """
    
    def __init__(self, log_dir: Path):
        """
        Args:
            log_dir: Directory for TensorBoard logs
        """
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        try:
            from torch.utils.tensorboard import SummaryWriter
            self.writer = SummaryWriter(str(self.log_dir))
            self.enabled = True
        except ImportError:
            print("Warning: TensorBoard not installed. Install with: pip install tensorboard")
            self.enabled = False
    
    def log_scalar(self, tag: str, value: float, step: int):
        """Log scalar value"""
        if self.enabled:
            self.writer.add_scalar(tag, value, step)
    
    def log_scalars(self, main_tag: str, tag_scalar_dict: dict, step: int):
        """Log multiple scalars"""
        if self.enabled:
            self.writer.add_scalars(main_tag, tag_scalar_dict, step)
    
    def log_image(self, tag: str, image, step: int):
        """Log image"""
        if self.enabled:
            self.writer.add_image(tag, image, step)
    
    def log_images(self, tag: str, images, step: int):
        """Log multiple images"""
        if self.enabled:
            self.writer.add_images(tag, images, step)
    
    def log_histogram(self, tag: str, values, step: int):
        """Log histogram"""
        if self.enabled:
            self.writer.add_histogram(tag, values, step)
    
    def log_text(self, tag: str, text: str, step: int):
        """Log text"""
        if self.enabled:
            self.writer.add_text(tag, text, step)
    
    def close(self):
        """Close writer"""
        if self.enabled:
            self.writer.close()


class WandbLogger:
    """
    Weights & Biases logger wrapper
    """
    
    def __init__(
        self,
        project: str,
        name: Optional[str] = None,
        config: Optional[dict] = None,
        tags: Optional[list] = None
    ):
        """
        Args:
            project: W&B project name
            name: Run name
            config: Configuration dictionary
            tags: List of tags
        """
        try:
            import wandb
            self.wandb = wandb
            
            # Initialize run
            self.run = wandb.init(
                project=project,
                name=name,
                config=config,
                tags=tags
            )
            self.enabled = True
        except ImportError:
            print("Warning: wandb not installed. Install with: pip install wandb")
            self.enabled = False
    
    def log(self, metrics: dict, step: Optional[int] = None):
        """Log metrics"""
        if self.enabled:
            self.wandb.log(metrics, step=step)
    
    def log_image(self, key: str, image, caption: Optional[str] = None):
        """Log image"""
        if self.enabled:
            self.wandb.log({key: self.wandb.Image(image, caption=caption)})
    
    def log_images(self, key: str, images, captions: Optional[list] = None):
        """Log multiple images"""
        if self.enabled:
            wandb_images = [
                self.wandb.Image(img, caption=cap)
                for img, cap in zip(images, captions or [None] * len(images))
            ]
            self.wandb.log({key: wandb_images})
    
    def finish(self):
        """Finish run"""
        if self.enabled:
            self.wandb.finish()


class LoggerManager:
    """
    Manage multiple loggers (console, file, TensorBoard, W&B)
    """
    
    def __init__(
        self,
        output_dir: Path,
        experiment_name: str,
        use_tensorboard: bool = True,
        use_wandb: bool = False,
        wandb_project: Optional[str] = None,
        config: Optional[dict] = None
    ):
        """
        Args:
            output_dir: Output directory
            experiment_name: Experiment name
            use_tensorboard: Use TensorBoard
            use_wandb: Use Weights & Biases
            wandb_project: W&B project name
            config: Configuration dictionary
        """
        self.output_dir = Path(output_dir)
        self.experiment_name = experiment_name
        
        # Setup file logger
        log_file = self.output_dir / 'logs' / 'train.log'
        self.logger = setup_logger(log_file=log_file)
        
        # Setup TensorBoard
        if use_tensorboard:
            tb_dir = self.output_dir / 'tensorboard'
            self.tb_logger = TensorBoardLogger(tb_dir)
        else:
            self.tb_logger = None
        
        # Setup W&B
        if use_wandb and wandb_project:
            self.wandb_logger = WandbLogger(
                project=wandb_project,
                name=experiment_name,
                config=config
            )
        else:
            self.wandb_logger = None
    
    def info(self, message: str):
        """Log info message"""
        self.logger.info(message)
    
    def warning(self, message: str):
        """Log warning message"""
        self.logger.warning(message)
    
    def error(self, message: str):
        """Log error message"""
        self.logger.error(message)
    
    def log_metrics(self, metrics: dict, step: int, prefix: str = ''):
        """
        Log metrics to all loggers
        
        Args:
            metrics: Dictionary of metrics
            step: Current step/epoch
            prefix: Prefix for metric names (e.g., 'train/', 'val/')
        """
        # Log to console/file
        metric_str = ' | '.join([f'{k}: {v:.4f}' for k, v in metrics.items()])
        self.logger.info(f"Step {step} | {prefix}{metric_str}")
        
        # Log to TensorBoard
        if self.tb_logger:
            for key, value in metrics.items():
                self.tb_logger.log_scalar(f"{prefix}{key}", value, step)
        
        # Log to W&B
        if self.wandb_logger:
            prefixed_metrics = {f"{prefix}{k}": v for k, v in metrics.items()}
            self.wandb_logger.log(prefixed_metrics, step=step)
    
    def log_images(self, tag: str, images, step: int):
        """Log images to all loggers"""
        if self.tb_logger:
            self.tb_logger.log_images(tag, images, step)
        
        if self.wandb_logger:
            self.wandb_logger.log_images(tag, images)
    
    def close(self):
        """Close all loggers"""
        if self.tb_logger:
            self.tb_logger.close()
        
        if self.wandb_logger:
            self.wandb_logger.finish()


# Example usage
if __name__ == '__main__':
    # Simple logger
    logger = setup_logger(log_file=Path('test.log'))
    logger.info("Test message")
    
    # TensorBoard logger
    tb_logger = TensorBoardLogger(Path('runs/test'))
    tb_logger.log_scalar('loss', 0.5, step=1)
    tb_logger.close()
    
    # Full logger manager
    manager = LoggerManager(
        output_dir=Path('outputs/test'),
        experiment_name='test_run',
        use_tensorboard=True,
        use_wandb=False
    )
    manager.log_metrics({'loss': 0.5, 'iou': 0.8}, step=1, prefix='train/')
    manager.close()
    
    print("✅ Logger test passed!")

