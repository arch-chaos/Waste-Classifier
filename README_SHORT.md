# Waste Classifier - Short Guide

## Files Overview
- `main.py` - Main entry point with train/predict/evaluate modes
- `simple_predictor.py` - GUI for image classification
- `simple_train.py` - Quick training script
- `run_classifier.bat` - Run the GUI application
- `src/` - Core modules (model, train, predict, data_loader)
- `models/` - Trained model file
- `data/` - Training data (organized by class)

## Key Commands
- Train: `python simple_train.py` or `python main.py --mode train`
- Run GUI: `run_classifier.bat` or `python simple_predictor.py`
- Train with custom CNN: `python main.py --mode train --model_type custom`
- Train with VGG16: `python main.py --mode train --model_type vgg16`

## Model Types
- `vgg16` - Transfer learning (recommended, usually better accuracy)
- `custom` - Custom CNN from scratch
- `resnet50` - Another transfer learning option
- `mobilenetv2` - Lightweight option

## Data Structure
```
data/
└── processed/
    ├── glass/
    ├── metal/
    ├── paper/
    ├── plastic/
    └── organic/
```

## Replacing Training Data
1. Delete current images in `data/processed/`
2. Add new images organized by category in subfolders
3. Run training script again

## Model Performance
- VGG16 transfer learning usually performs better with moderate datasets
- Custom CNN requires more data and training time
- Monitor logs and results in respective folders