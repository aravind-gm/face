# Dataset Instructions

## How to Add Your Datasets

This project supports multiple dataset formats. Follow the instructions below to add your datasets to the project.

### Option 1: Organized Folder Structure

If your datasets are organized in folders by emotion:

```
data/raw/
├── dataset1/
│   ├── angry/
│   │   ├── image1.jpg
│   │   ├── image2.jpg
│   │   └── ...
│   ├── happy/
│   │   ├── image1.jpg
│   │   └── ...
│   └── ... (other emotions)
├── dataset2/
│   ├── angry/
│   └── ...
```

**Steps:**
1. Copy your dataset folders into `data/raw/`
2. Ensure each emotion has its own subfolder
3. Supported emotions: angry, disgust, fear, happy, sad, surprise, neutral

### Option 2: CSV Format

If you have CSV files with image paths and labels:

```csv
image_path,emotion
path/to/image1.jpg,happy
path/to/image2.jpg,sad
...
```

**Steps:**
1. Place your CSV files in `data/raw/`
2. Ensure CSV has columns for image path and emotion label
3. Image paths can be absolute or relative to the CSV file

### Option 3: Common Public Datasets

#### FER-2013
- Download from [Kaggle](https://www.kaggle.com/datasets/msambare/fer2013)
- Extract to `data/raw/fer2013/`

#### CK+ (Extended Cohn-Kanade)
- Download from [official site](http://www.jeffcohn.net/Resources/)
- Extract to `data/raw/ck+/`

#### AffectNet
- Download from [official site](http://mohammadmahoor.com/affectnet/)
- Extract to `data/raw/affectnet/`

#### JAFFE (Japanese Female Facial Expression)
- Download from [official site](https://zenodo.org/record/3451524)
- Extract to `data/raw/jaffe/`

## Supported Image Formats

- `.jpg`, `.jpeg`
- `.png`
- `.bmp`

## Emotion Labels

The model supports 7 emotion classes:
1. **angry** (anger)
2. **disgust** (disgusted)
3. **fear** (fearful)
4. **happy** (happiness)
5. **sad** (sadness)
6. **surprise** (surprised)
7. **neutral**

The preprocessing script will automatically normalize common variations of these labels.

## After Adding Datasets

Once you've added your datasets, run:

```bash
python setup.py
```

This will check if your datasets are properly detected and guide you through the next steps.

## Preprocessing

To combine and preprocess all datasets:

```bash
python src/data_preprocessing.py --input_dir data/raw --output_dir data/combined
```

This will:
- Load all datasets from `data/raw/`
- Normalize image sizes
- Anonymize filenames
- Split into train/validation/test sets (70/15/15 by default)
- Save processed data to `data/combined/`

## Tips

1. **Multiple Datasets**: You can add as many datasets as you want. The preprocessing script will combine them all.

2. **Different Image Sizes**: Don't worry about image sizes - the preprocessing script will resize all images to a uniform size.

3. **Grayscale vs RGB**: The script can handle both. You can specify whether to use grayscale or RGB during training.

4. **Data Augmentation**: Data augmentation is applied automatically during training to improve model performance.

5. **Anonymization**: The preprocessing script anonymizes filenames to protect privacy.
