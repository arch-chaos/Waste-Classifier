# Automated Waste Classification System

This project implements a deep learning-based image classification system for automatically identifying different types of street waste such as plastic, metal, glass, paper, and organic waste.

## Project Overview

With the rapid growth of urban populations, effective waste management has become a major challenge. Manual waste sorting is labor-intensive, time-consuming, and prone to human error, leading to inefficient recycling and increased environmental pollution. This project focuses on developing a deep learning–based image classification system capable of automatically identifying different types of street waste.

## Specific Objectives

- Study the application of deep learning techniques in image classification problems
- Collect, preprocess, and augment an image dataset of different street waste categories
- Design and implement a CNN-based model for multi-class waste classification
- Evaluate the model's performance using metrics such as accuracy, precision, and recall
- Develop a simple interface or script for real-time waste image prediction

## Project Structure

```
waste_classifier/
├── data/
│   ├── raw/           # Raw dataset files
│   └── processed/     # Preprocessed dataset
├── models/            # Trained model files
├── src/               # Source code for the project
├── utils/             # Utility functions
├── results/           # Output results, plots, and metrics
├── docs/              # Documentation
├── requirements.txt   # Python package dependencies
└── README.md          # Project documentation
```

## Installation

1. Clone this repository
2. Install required packages:
   ```bash
   pip install -r requirements.txt
   ```

## Dataset

The project uses a labeled image dataset consisting of various street waste categories such as plastic, metal, glass, paper, and organic waste.

## Usage

### 🎨 Modern GUI Interface (Recommended)

The project now features a **stunning modern UI** with animations, effects, and professional design!

**Quick Start:**
```bash
# Windows - Double-click this file:
run_modern_gui.bat

# Or run from command line:
python launch_modern_gui.py
```

**Features:**
- ✨ Modern dark theme with gradient effects
- 🎯 Real-time confidence visualization with animated progress bars
- 📊 Interactive category breakdown with icons
- 🔘 Smooth hover effects and transitions
- 📱 Professional two-column responsive layout
- ⚡ Live status indicators and notifications

📖 **See full details**: [UI_FEATURES.md](UI_FEATURES.md)

### Command Line Interface

1. Prepare your dataset in the `data/raw/` folder
2. Run the preprocessing script to prepare the data
3. Train the model using the training script
4. Evaluate the model performance
5. Use the prediction script for real-time classification

### Alternative Simple GUI

For a simpler interface, you can also use:
```bash
python simple_predictor.py
```

## Key Features

- Automatic classification of multiple waste types from images
- Use of deep learning (CNN) for feature extraction and prediction
- Image preprocessing and data augmentation for improved accuracy
- Performance evaluation using standard classification metrics
- Real-time prediction capability for new input images