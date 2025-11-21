"""
Clean corrupted images from the dataset
"""
import os
from pathlib import Path
from PIL import Image
import shutil

def clean_dataset(dataset_dir):
    """Remove corrupted images"""
    dataset_path = Path(dataset_dir)
    removed_count = 0
    total_count = 0
    
    for split in ['train', 'val', 'test']:
        split_path = dataset_path / split
        if not split_path.exists():
            continue
        
        for emotion_dir in split_path.iterdir():
            if not emotion_dir.is_dir():
                continue
            
            for img_file in emotion_dir.glob('*'):
                if img_file.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']:
                    total_count += 1
                    try:
                        # Try to open and verify image
                        img = Image.open(img_file)
                        img.verify()
                    except Exception as e:
                        print(f"Removing corrupted image: {img_file}")
                        try:
                            img_file.unlink()
                            removed_count += 1
                        except:
                            pass
    
    print("\n" + "="*60)
    print("CLEANUP COMPLETE")
    print("="*60)
    print(f"Total images checked: {total_count}")
    print(f"Corrupted images removed: {removed_count}")
    print(f"Valid images remaining: {total_count - removed_count}")
    print("="*60)

if __name__ == '__main__':
    print("Cleaning corrupted images from dataset...")
    clean_dataset('data/clean_dataset')
