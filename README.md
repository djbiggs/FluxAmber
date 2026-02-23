# Fluxamba: Topology-Aware Anisotropic State Space Models for Geological Lineament Segmentation in Multi-Source Remote Sensing



## Overview

Fluxamba offers a lightweight and real-time solution for segmenting complex geological linear features (e.g., planetary lineaments, cracks). Unlike traditional SSMs that suffer from rigid scanning paths, Fluxamba introduces a topology-aware mechanism to align context aggregation with the target's intrinsic geometry.

<!-- <div align="center">
<img src="docs/architecture.png" width="800">
</div> -->

<!-- ### Key Features

- **Lightweight**: Only ~5M parameters with high throughput (~45 FPS on RTX 3090)
- **Structure-Aware**: Specialized modules for capturing anisotropic linear features
- **Multi-Scale**: Hierarchical encoder-decoder with adaptive feature fusion
- **State-of-the-Art**: Superior performance on planetary linear structure datasets

##  Architecture -->

<!-- Fluxamba consists of five innovative modules:

| Module | Full Name | Description |
|--------|-----------|-------------|
| **ASG** | Anisotropic Structural Gate | Captures directional features using strip convolutions |
| **PMF** | Prior-Modulated Flow | Multi-path Mamba with adaptive direction weighting |
| **HSR** | Hierarchical Spatial Rectifier | Structure-aware multi-scale feature fusion |
| **HFFU** | High-Fidelity Focus Unit | Channel-spatial attention for fine details |
| **BMF** | Boundary-Modulated Fusion | Dynamic boundary-aware segmentation head | -->

<!-- ## 📊 Performance

### LROC-Lineament Dataset
| Model | mIoU | F1 | Params (M) | FLOPs (G) | FPS |
|-------|------|-----|------------|-----------|-----|
| VM-UNet | 73.8 | 76.2 | 22.1 | 45.3 | 28.4 |
| Swin-UMamba | 75.1 | 77.4 | 19.8 | 38.7 | 32.1 |
| **Fluxamba (Ours)** | **79.2** | **81.5** | **5.2** | **12.8** | **45.3** | -->

##  Quick Start

### Installation

```bash
# Clone repository
git clone https://github.com/kbaijin/Fluxamba.git
cd Fluxamba

# Create environment
conda create -n fluxamba python=3.10
conda activate fluxamba

# Install dependencies
pip install torch torchvision  # CUDA 11.8
pip install -r requirements.txt

# Install Mamba
pip install mamba-ssm causal-conv1d
```

### Dataset Preparation

Organize your dataset as follows:
```
data/
├── train_img/        # Training images
├── train_lab/        # Training labels
├── val_img/          # Validation images
├── val_lab/          # Validation labels
├── test_img/         # Test images
└── test_lab/         # Test labels
```

### Training

```bash
# Basic training
python train.py --data-dir /path/to/dataset --epochs 100

# With custom configuration
python train.py \
    --data-dir /path/to/dataset \
    --variant tiny \
    --batch-size 16 \
    --epochs 100 \
    --lr 1e-4 \
    --amp



### Testing

```bash
# Test on dataset
python test.py \
    --checkpoint outputs/best_model.pth \
    --data-dir /path/to/dataset \
    --output-dir results

# Single image inference
python test.py \
    --checkpoint outputs/best_model.pth \
    --image /path/to/image.png \
    --output-dir results
```

### Module Control Arguments

| Argument | Description |
|----------|-------------|
| `--disable-asg` | Disable Anisotropic Structural Gate |
| `--disable-pmf` | Disable Prior-Modulated Flow |
| `--disable-hsr` | Disable Hierarchical Spatial Rectifier |
| `--disable-hffu` | Disable High-Fidelity Focus Unit |
| `--head {baseline,bmf,mfs}` | Select segmentation head |

## 📁 Project Structure

```
Fluxamba/
├── models/
│   ├── __init__.py          # Model exports
│   ├── fluxamba_net.py      # Main network
│   ├── asg.py               # Anisotropic Structural Gate
│   ├── pmf.py               # Prior-Modulated Flow
│   ├── hsr.py               # Hierarchical Spatial Rectifier
│   ├── hffu.py              # High-Fidelity Focus Unit
│   ├── bmf.py               # Boundary-Modulated Fusion Head
│   └── dam.py               # Base Mamba modules
├── utils/
│   ├── data.py              # Dataset utilities
│   ├── losses.py            # Loss functions
│   └── metrics.py           # Evaluation metrics
├── configs/
│   └── default.yaml         # Default configuration
├── train.py                 # Training script
├── test.py                  # Testing script
├── requirements.txt         # Dependencies
└── README.md               # Documentation
```

<!-- ## 📦 Pre-trained Models

| Dataset | Model | mIoU | Download |
|---------|-------|------|----------|
| LROC-Lineament | Fluxamba-Tiny | 79.2 | [Coming Soon]() |
| GeoCrack | Fluxamba-Tiny | 81.5 | [Coming Soon]() |

## 📝 Citation

If you find this work useful, please cite our paper:

```bibtex
@article{fluxamba2025,
  title={Fluxamba: A Mamba-based Lightweight Network for Linear Structure Segmentation in Planetary Remote Sensing Images},
  author={Your Name et al.},
  journal={IEEE Transactions on Geoscience and Remote Sensing},
  year={2025},
  publisher={IEEE}
}
``` -->

<!-- ## 🙏 Acknowledgements

This project builds upon the following excellent works:
- [Mamba](https://github.com/state-spaces/mamba) - State Space Models
- [PVT-v2](https://github.com/whai362/PVT) - Pyramid Vision Transformer
- [MSFMamba](https://github.com/oucailab/MSFMamba) - Reference implementation -->

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 📧 Contact

For questions, please open an issue or contact: baijin25@mails.ucas.ac.cn

## Citation

If you use Fluxamba in your work, please cite the paper as follows.

BibTeX:

```bibtex
@misc{bai2026fluxambatopologyawareanisotropicstate,
      title={Fluxamba: Topology-Aware Anisotropic State Space Models for Geological Lineament Segmentation in Multi-Source Remote Sensing}, 
      author={Jin Bai and Huiyao Zhang and Qi Wen and Shengyang Li and Xiaolin Tian and Atta ur Rahman},
      year={2026},
      eprint={2601.17288},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2601.17288}, 
}
```