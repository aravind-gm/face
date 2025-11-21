# Quick Start Guide
## Facial Expression Recognition Project

This guide will help you get started with the facial expression recognition project.

## 📋 Prerequisites

- Python 3.8 or higher
- At least 4GB of RAM (8GB recommended)
- 2GB of free disk space
- (Optional) NVIDIA GPU with CUDA support for faster training

## 🚀 Getting Started

### Step 1: Install Dependencies

Open Command Prompt in the project directory and run:

```cmd
pip install -r requirements.txt
```

This will install all required packages including TensorFlow, OpenCV, scikit-learn, and more.

### Step 2: Add Your Datasets

Place your facial expression datasets in the `data/raw/` folder. Supported formats:

**Option A: Organized folders**
```
data/raw/
├── dataset1/
│   ├── angry/
│   ├── happy/
│   ├── sad/
│   └── ...
└── dataset2/
    └── ...
```

**Option B: CSV files**
```csv
image_path,emotion
path/to/img1.jpg,happy
path/to/img2.jpg,sad
```

See `DATASET_INSTRUCTIONS.md` for detailed instructions.

### Step 3: Verify Setup

Run the setup script to check if everything is configured correctly:

```cmd
python setup.py
```

This will check:
- ✓ Python environment and packages
- ✓ Project directory structure
- ✓ Available datasets

## 📊 Workflow

### 1. Preprocess Data

Combine and preprocess all datasets:

```cmd
python src\data_preprocessing.py --input_dir data\raw --output_dir data\combined
```

This will:
- Load all datasets from `data/raw/`
- Normalize image sizes
- Anonymize filenames
- Split into train/val/test sets (70/15/15)

### 2. Train Model

Train the facial expression recognition model:

```cmd
python src\train.py --data_dir data\combined --epochs 50 --batch_size 32
```

**Options:**
- `--model_name`: Choose model architecture (`simple_cnn`, `resnet`, `efficientnet`, `vgg`)
- `--img_size`: Image size (default: 48)
- `--grayscale`: Use grayscale images
- `--learning_rate`: Learning rate (default: 0.001)

**Example with custom settings:**
```cmd
python src\train.py --model_name resnet --img_size 224 --epochs 100 --batch_size 16
```

### 3. Evaluate Model

Evaluate the trained model on test set:

```cmd
python src\evaluate.py --model_path models\saved_models\best_model_TIMESTAMP.h5
```

This generates:
- Classification report
- Confusion matrix
- Per-class accuracy plot

### 4. Make Predictions

**Single image:**
```cmd
python src\predict.py --model_path models\saved_models\best_model_TIMESTAMP.h5 --image_path path\to\image.jpg
```

**Batch of images:**
```cmd
python src\predict.py --model_path models\saved_models\best_model_TIMESTAMP.h5 --image_dir path\to\images
```

## 📓 Using Jupyter Notebook

For interactive development and experimentation:

1. Start Jupyter:
```cmd
jupyter notebook
```

2. Open `notebooks/facial_expression_recognition.ipynb`

3. Run cells sequentially to:
   - Load and explore data
   - Train model
   - Evaluate performance
   - Visualize results

## 🎯 Model Architectures

### Simple CNN (Default)
- Fast training
- Good for small datasets
- 48x48 grayscale images
- ~1M parameters

### ResNet50
- Transfer learning from ImageNet
- Better accuracy
- 224x224 RGB images
- ~23M parameters

### EfficientNetB0
- Balanced accuracy and efficiency
- 224x224 RGB images
- ~4M parameters

### VGG16
- Classic architecture
- Robust performance
- 224x224 RGB images
- ~14M parameters

## 📈 Expected Results

Typical performance on FER-2013 dataset:
- Simple CNN: 60-65% accuracy
- ResNet50: 70-75% accuracy
- EfficientNetB0: 72-77% accuracy

Results vary based on:
- Dataset quality and size
- Training duration
- Data augmentation
- Hyperparameter tuning

## 🐛 Troubleshooting

### "No module named 'tensorflow'"
```cmd
pip install tensorflow
```

### "CUDA out of memory"
Reduce batch size:
```cmd
python src\train.py --batch_size 16
```

### "No images found"
Check that your datasets are in `data/raw/` and properly structured.

### Training is slow
- Reduce image size: `--img_size 48`
- Use grayscale: `--grayscale`
- Reduce model complexity: `--model_name simple_cnn`

## 📚 Additional Resources

- **README.md**: Project overview
- **DATASET_INSTRUCTIONS.md**: Dataset preparation guide
- **src/**: Source code with detailed comments
- **notebooks/**: Interactive Jupyter notebooks

## 🤝 Group Collaboration

For your group project:

1. Each member submits their individual dataset
2. Coordinator combines all datasets using the preprocessing script
3. Group trains models together
4. Compare different architectures and hyperparameters
5. Select best performing model
6. Document results in the notebook

## 💡 Tips for Better Results

1. **Data Quality**: Ensure good quality, diverse images
2. **Augmentation**: Helps prevent overfitting
3. **Early Stopping**: Prevents overtraining
4. **Learning Rate**: Try different values (0.0001 - 0.01)
5. **Ensemble**: Combine multiple models for better accuracy

## 📞 Need Help?

- Check error messages carefully
- Review documentation in source files
- Run `setup.py` to verify configuration
- Ensure all dependencies are installed

---

**Good luck with your project! 🎉**
