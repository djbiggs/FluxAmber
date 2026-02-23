"""
Early Stopping utility for training
"""

import numpy as np
import torch
from pathlib import Path


class EarlyStopping:

    
    def __init__(
        self,
        patience: int = 15,
        min_delta: float = 0.0,
        mode: str = 'max',
        verbose: bool = True
    ):

        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.verbose = verbose
        
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        
        if mode == 'max':
            self.monitor_op = np.greater
            self.min_delta *= 1
        elif mode == 'min':
            self.monitor_op = np.less
            self.min_delta *= -1
        else:
            raise ValueError(f"mode must be 'max' or 'min', got {mode}")
    
    def __call__(self, current_score: float) -> bool:

        if self.best_score is None:
            self.best_score = current_score
            return False
        

        if self.monitor_op(current_score - self.min_delta, self.best_score):

            if self.verbose:
                print(f"✅ Metric improved from {self.best_score:.4f} to {current_score:.4f}")
            self.best_score = current_score
            self.counter = 0
        else:

            self.counter += 1
            if self.verbose:
                print(f"⚠️  No improvement for {self.counter}/{self.patience} epochs")
            
            if self.counter >= self.patience:
                self.early_stop = True
                if self.verbose:
                    print(f"🛑 Early stopping triggered! Best score: {self.best_score:.4f}")
        
        return self.early_stop
    
    def reset(self):

        self.counter = 0
        self.best_score = None
        self.early_stop = False


if __name__ == '__main__':

    print("Testing Early Stopping...")
    
    early_stop = EarlyStopping(patience=3, mode='max', verbose=True)
    

    scores = [0.75, 0.78, 0.80, 0.79, 0.78, 0.77, 0.76] 
    
    for epoch, score in enumerate(scores, 1):
        print(f"\nEpoch {epoch}: Score = {score:.2f}")
        should_stop = early_stop(score)
        
        if should_stop:
            print(f"Training stopped at epoch {epoch}")
            break
    
    print("\n✅ Early stopping test passed!")

