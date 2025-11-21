"""
Data Preprocessing Script for Facial Expression Recognition
Combines multiple datasets and prepares them for training
"""

import os
import shutil
import argparse
import numpy as np
import pandas as pd
import cv2
from pathlib import Path
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import json

# Define the 7 emotion classes
EMOTION_CLASSES = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']

class DatasetPreprocessor:
    def __init__(self, input_dir, output_dir, img_size=(48, 48)):
        """
        Initialize the dataset preprocessor
        
        Args:
            input_dir: Directory containing raw datasets
            output_dir: Directory to save processed data
            img_size: Target image size (height, width)
        """
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.img_size = img_size
        
        # Create output directories
        for split in ['train', 'val', 'test']:
            for emotion in EMOTION_CLASSES:
                (self.output_dir / split / emotion).mkdir(parents=True, exist_ok=True)
    
    def normalize_emotion_label(self, label):
        """
        Normalize emotion labels to standard format
        Handles both full names and abbreviations in parentheses
        """
        original_label = label
        label = label.lower().strip()
        
        # Extract content in parentheses if present (e.g., "Happy (HA)" -> extract "ha")
        if '(' in label and ')' in label:
            # Try extracting from parentheses first
            paren_content = label[label.find('(')+1:label.find(')')].lower().strip()
            label = paren_content
        
        # Remove leading numbers and dots (e.g., "1. Happy" -> "happy")
        while label and label[0].isdigit():
            label = label[1:].lstrip('. ')
        
        # Handle common variations and abbreviations
        label_mapping = {
            'anger': 'angry',
            'an': 'angry',
            'happy': 'happy',
            'ha': 'happy',
            'sadness': 'sad',
            'sad': 'sad',
            'sa': 'sad',
            'surprised': 'surprise',
            'surprise': 'surprise',
            'su': 'surprise',
            'fearful': 'fear',
            'fear': 'fear',
            'fe': 'fear',
            'disgust': 'disgust',
            'di': 'disgust',
            'neutral': 'neutral',
            'ne': 'neutral',
        }
        
        label = label_mapping.get(label, label)
        
        if label in EMOTION_CLASSES:
            return label
        else:
            # Silently ignore unknown labels
            return None
    
    def load_images_from_directory(self, directory):
        """
        Load images from directory structure: dir/emotion/image.jpg
        Also searches recursively for images with emotion-based folder names
        """
        images = []
        labels = []
        
        dir_path = Path(directory)
        
        # First, try direct emotion subdirectories (existing structure)
        subdirs = [d for d in dir_path.iterdir() if d.is_dir()]
        
        for subdir in subdirs:
            emotion = self.normalize_emotion_label(subdir.name)
            if emotion is not None:
                # Load all images in this emotion folder
                for img_path in subdir.glob('*'):
                    if img_path.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']:
                        images.append(str(img_path))
                        labels.append(emotion)
        
        # If no images found with direct structure, search recursively for emotion folders
        if len(images) == 0:
            for subdir in subdirs:
                # Search recursively in this subdirectory using os.walk
                for root, dirs, files in os.walk(subdir):
                    # Get the folder name
                    folder_name = os.path.basename(root)
                    emotion = self.normalize_emotion_label(folder_name)
                    
                    if emotion is not None:
                        for file in files:
                            if file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                                img_path = os.path.join(root, file)
                                images.append(img_path)
                                labels.append(emotion)
        
        return images, labels
    
    def load_from_csv(self, csv_path):
        """
        Load images from CSV file with format: image_path, emotion
        """
        df = pd.read_csv(csv_path)
        
        images = []
        labels = []
        
        # Try to find image and label columns
        possible_img_cols = ['image', 'image_path', 'path', 'filename']
        possible_label_cols = ['emotion', 'label', 'class']
        
        img_col = None
        label_col = None
        
        for col in df.columns:
            if col.lower() in possible_img_cols:
                img_col = col
            if col.lower() in possible_label_cols:
                label_col = col
        
        if img_col is None or label_col is None:
            print(f"Warning: Could not find image or label column in {csv_path}")
            return [], []
        
        for _, row in df.iterrows():
            emotion = self.normalize_emotion_label(row[label_col])
            if emotion is not None:
                images.append(row[img_col])
                labels.append(emotion)
        
        return images, labels
    
    def preprocess_image(self, img_path):
        """
        Load and preprocess a single image
        """
        try:
            # Read image
            img = cv2.imread(str(img_path))
            
            if img is None:
                return None
            
            # Convert to grayscale (optional, depends on your model)
            # Uncomment if you want grayscale images
            # img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            # Resize to target size
            img = cv2.resize(img, self.img_size)
            
            return img
        except Exception as e:
            print(f"Error processing {img_path}: {e}")
            return None
    
    def combine_datasets(self):
        """
        Combine all datasets from input directory
        """
        all_images = []
        all_labels = []
        
        print(f"Scanning {self.input_dir} for datasets...")
        
        # Look for dataset directories or CSV files
        for item in self.input_dir.iterdir():
            if item.is_dir():
                print(f"Loading dataset from directory: {item.name}")
                images, labels = self.load_images_from_directory(item)
                all_images.extend(images)
                all_labels.extend(labels)
                print(f"  Found {len(images)} images")
            
            elif item.suffix.lower() == '.csv':
                print(f"Loading dataset from CSV: {item.name}")
                images, labels = self.load_from_csv(item)
                all_images.extend(images)
                all_labels.extend(labels)
                print(f"  Found {len(images)} images")
        
        print(f"\nTotal images loaded: {len(all_images)}")
        print(f"Label distribution:")
        unique, counts = np.unique(all_labels, return_counts=True)
        for emotion, count in zip(unique, counts):
            print(f"  {emotion}: {count}")
        
        return all_images, all_labels
    
    def split_and_save(self, images, labels, train_ratio=0.7, val_ratio=0.15):
        """
        Split data into train/val/test and save to output directory
        """
        print("\nSplitting data into train/val/test...")
        
        # First split: separate test set
        X_temp, X_test, y_temp, y_test = train_test_split(
            images, labels, 
            test_size=1-train_ratio-val_ratio,
            stratify=labels,
            random_state=42
        )
        
        # Second split: separate train and val
        val_ratio_adjusted = val_ratio / (train_ratio + val_ratio)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp,
            test_size=val_ratio_adjusted,
            stratify=y_temp,
            random_state=42
        )
        
        # Save splits
        splits = {
            'train': (X_train, y_train),
            'val': (X_val, y_val),
            'test': (X_test, y_test)
        }
        
        stats = {}
        
        for split_name, (X, y) in splits.items():
            print(f"\nProcessing {split_name} set ({len(X)} images)...")
            
            split_stats = {}
            for img_path, label in tqdm(zip(X, y), total=len(X)):
                # Preprocess image
                img = self.preprocess_image(img_path)
                
                if img is None:
                    continue
                
                # Generate unique filename (anonymization)
                emotion_count = split_stats.get(label, 0)
                output_filename = f"{label}_{split_name}_{emotion_count:05d}.jpg"
                output_path = self.output_dir / split_name / label / output_filename
                
                # Save image
                cv2.imwrite(str(output_path), img)
                
                split_stats[label] = emotion_count + 1
            
            stats[split_name] = split_stats
            print(f"{split_name} set saved: {sum(split_stats.values())} images")
        
        # Save statistics
        with open(self.output_dir / 'dataset_stats.json', 'w') as f:
            json.dump(stats, f, indent=2)
        
        print("\nDataset preprocessing complete!")
        print(f"Data saved to: {self.output_dir}")
        
        return stats

def main():
    parser = argparse.ArgumentParser(description='Preprocess facial expression datasets')
    parser.add_argument('--input_dir', type=str, default='data/raw',
                        help='Input directory containing raw datasets')
    parser.add_argument('--output_dir', type=str, default='data/combined',
                        help='Output directory for processed data')
    parser.add_argument('--img_size', type=int, nargs=2, default=[48, 48],
                        help='Target image size (height width)')
    parser.add_argument('--train_ratio', type=float, default=0.7,
                        help='Training set ratio')
    parser.add_argument('--val_ratio', type=float, default=0.15,
                        help='Validation set ratio')
    
    args = parser.parse_args()
    
    # Create preprocessor
    preprocessor = DatasetPreprocessor(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        img_size=tuple(args.img_size)
    )
    
    # Combine datasets
    images, labels = preprocessor.combine_datasets()
    
    if len(images) == 0:
        print("No images found! Please check your input directory.")
        return
    
    # Split and save
    stats = preprocessor.split_and_save(
        images, labels,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio
    )
    
    print("\n" + "="*50)
    print("PREPROCESSING SUMMARY")
    print("="*50)
    for split_name, split_stats in stats.items():
        total = sum(split_stats.values())
        print(f"\n{split_name.upper()} SET: {total} images")
        for emotion, count in sorted(split_stats.items()):
            print(f"  {emotion}: {count}")

if __name__ == '__main__':
    main()
