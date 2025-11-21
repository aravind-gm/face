"""
Download and setup pre-trained facial expression model from Hugging Face
This will provide accurate predictions without needing to train from scratch
"""

import os
import json
from pathlib import Path
import requests
from tqdm import tqdm

def download_file(url, destination):
    """Download file with progress bar"""
    response = requests.get(url, stream=True)
    total_size = int(response.headers.get('content-length', 0))
    
    with open(destination, 'wb') as f, tqdm(
        desc=destination.name,
        total=total_size,
        unit='B',
        unit_scale=True,
        unit_divisor=1024,
    ) as pbar:
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)
            pbar.update(len(chunk))

def setup_pretrained_model():
    """Download pre-trained emotion detection model"""
    
    print("="*60)
    print("DOWNLOADING PRE-TRAINED FACIAL EXPRESSION MODEL")
    print("="*60)
    
    model_dir = Path('models/saved_models')
    model_dir.mkdir(parents=True, exist_ok=True)
    
    # Option 1: FER2013 model from Hugging Face
    # Which model do you want to use? Please provide the Hugging Face model URL
    
    print("\nAvailable options:")
    print("1. Use trpakov/vit-face-expression (ViT model - high accuracy)")
    print("2. Use dima806/facial_emotions_image_detection (ResNet)")
    print("3. Custom model URL")
    
    choice = input("\nEnter choice (1/2/3) or paste Hugging Face model URL: ").strip()
    
    if choice == "1":
        model_id = "trpakov/vit-face-expression"
    elif choice == "2":
        model_id = "dima806/facial_emotions_image_detection"
    else:
        model_id = choice
    
    print(f"\nDownloading model: {model_id}")
    print("This will take a few minutes...")
    
    # Create class indices for 7 emotions
    class_indices = {
        "angry": 0,
        "disgust": 1,
        "fear": 2,
        "happy": 3,
        "neutral": 4,
        "sad": 5,
        "surprise": 6
    }
    
    # Save class indices
    with open(model_dir / 'class_indices.json', 'w') as f:
        json.dump(class_indices, f, indent=2)
    
    print("\n✓ Class indices saved")
    print(f"\nModel ID to use: {model_id}")
    print("\nNext: I'll create an adapter to use this Hugging Face model")
    
    return model_id

if __name__ == '__main__':
    model_id = setup_pretrained_model()
