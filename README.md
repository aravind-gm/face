# Facial Expression Recognition Project

## Project Overview
This project implements a deep learning model to classify facial expressions into 7 categories:
- Angry
- Disgust
- Fear
- Happy
- Sad
- Surprise
- Neutral

## Project Structure
```
face/
├── data/
│   ├── raw/              # Place your original datasets here
│   ├── processed/        # Preprocessed and combined data
│   └── combined/         # Final anonymized combined dataset
├── models/
│   ├── saved_models/     # Trained model checkpoints
│   └── logs/             # Training logs and metrics
├── src/
│   ├── data_preprocessing.py    # Dataset loading and preprocessing
│   ├── model.py                 # Model architecture
│   ├── train.py                 # Training script
│   ├── evaluate.py              # Evaluation script
│   └── predict.py               # Prediction script
├── notebooks/
│   └── exploration.ipynb        # Data exploration notebook
├── requirements.txt
└── README.md
```

## Setup Instructions

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Prepare Your Datasets
Place all your dataset folders in the `data/raw/` directory. Supported formats:
- Images organized in folders by emotion label
- CSV files with image paths and labels
- ZIP files containing structured datasets

### 3. Preprocess and Combine Datasets
```bash
python src/data_preprocessing.py --input_dir data/raw --output_dir data/combined
```

### 4. Train the Model
```bash
python src/train.py --data_dir data/combined --epochs 50 --batch_size 32
```

### 5. Evaluate the Model
```bash
python src/evaluate.py --model_path models/saved_models/best_model.h5 --test_dir data/combined/test
```

## Model Architecture
- Base: CNN or Transfer Learning (ResNet, VGG, EfficientNet)
- Input: 48x48 or 224x224 grayscale/RGB images
- Output: 7 classes (softmax activation)

## Group Members
- Member 1:
- Member 2:
- Member 3:
- Member 4:
- Member 5:

## Results
- Training Accuracy: TBD
- Validation Accuracy: TBD
- Test Accuracy: TBD

## Notes
- Dataset is anonymized and aggregated from individual submissions
- Model trained on combined dataset from all valid submissions
