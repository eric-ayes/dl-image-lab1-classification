# Lab 1: Image Classification with CNNs, Transfer Learning and Data Augmentation

Master's course project — Deep Learning for Image Processing (UAM)

## Overview

This lab covers the fundamentals of image classification using convolutional neural networks in PyTorch. It progresses from a simple custom CNN on MNIST to transfer learning and systematic data augmentation on more complex datasets (CIFAR-10 and Alien vs. Predator).

## Contents

| Notebook | Description |
|----------|-------------|
| `Image Classification (1).ipynb` | SimpleCNN on MNIST + t-SNE analysis |
| `Image Classification (2).ipynb` | AlexNet and BasicResNet on CIFAR-10 |
| `Transfer Learning (1).ipynb` | Transfer learning on Alien vs. Predator dataset |
| `Image Data Augmentation (1).ipynb` | Augmentation transformations: rotation, erasing, color jitter, crops |
| `Image Data Augmentation (2)_*.ipynb` | Comparative study of augmentation strategies |

## Key Topics

- Custom CNN design and training from scratch
- AlexNet and Residual Networks (ResNet) implementation in PyTorch
- t-SNE visualization of learned feature spaces
- Transfer learning: feature extraction with SVM vs. fine-tuning
- Systematic evaluation of data augmentation techniques

## Results Summary

### SimpleCNN — MNIST
- **99.00% validation accuracy** (epoch 9)
- No overfitting observed; training and validation losses converge smoothly

### AlexNet — CIFAR-10
- **70.11% validation accuracy** (epoch 13, 6.2M parameters)
- Overfitting onset around epoch 8

### BasicResNet — CIFAR-10
- **74.15% validation accuracy** (epoch 13, 163K parameters)
- Higher accuracy than AlexNet with ~38x fewer parameters — demonstrates the efficiency of residual connections

### Transfer Learning — Alien vs. Predator
| Strategy | Accuracy |
|----------|----------|
| Trained from scratch | 74.0% |
| Pre-trained + SVM | 92.5% |
| Fine-tuning (no augmentation) | 93.0% |
| Fine-tuning + data augmentation | 93.0% |

### Data Augmentation — Best Result
Horizontal Flip + Random Cropping → **81% accuracy** (vs. 75% baseline)

## Tech Stack

- Python · PyTorch · torchvision
- scikit-learn (SVM, t-SNE)
- matplotlib · Google Colab

## Author

Eric Ayestaran — MSc Deep Learning in Audio, Video and Image Signal Processing, UAM
