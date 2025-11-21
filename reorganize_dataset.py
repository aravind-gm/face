"""
Reorganize clean_dataset to have only proper emotion folders with all images
"""

import os
import shutil
from pathlib import Path

data_dir = r"data\clean_dataset"

# Mapping of all possible folder names to emotions
emotion_map = {
    'angry': 'angry',
    'anger': 'angry', 
    'an': 'angry',
    'disgust': 'disgust',
    'di': 'disgust',
    'fear': 'fear',
    'fe': 'fear',
    'happy': 'happy',
    'happiness': 'happy',
    'ha': 'happy',
    'neutral': 'neutral',
    'ne': 'neutral',
    'sad': 'sad',
    'sa': 'sad',
    'sadness': 'sad',
    'surprise': 'surprise',
    'surprised': 'surprise',
    'su': 'surprise',
}

def normalize_emotion(folder_name):
    """Normalize folder name to standard emotion"""
    name = folder_name.lower().strip()
    
    # Extract just the emotion part if it's a number like "1", "2", etc
    if name in ['1', '1.', '1. happy', '1.happy']:
        return 'happy'
    elif name in ['2', '2.', '2. sad', '2.sad']:
        return 'sad'
    elif name in ['3', '3.', '3. anger', '3.anger']:
        return 'angry'
    elif name in ['4', '4.', '4. surprise', '4.surprise']:
        return 'surprise'
    elif name in ['5', '5.', '5. fear', '5.fear']:
        return 'fear'
    elif name in ['6', '6.', '6. disgust', '6.disgust']:
        return 'disgust'
    elif name in ['7', '7.', '7. neutral', '7.neutral']:
        return 'neutral'
    
    # Standard mapping
    for key, value in emotion_map.items():
        if key in name:
            return value
    
    # If we can't match, skip
    return None


def reorganize_split(split_name):
    """Reorganize a train/val/test split"""
    split_dir = os.path.join(data_dir, split_name)
    if not os.path.exists(split_dir):
        print(f"Split {split_name} does not exist")
        return
    
    print(f"\nReorganizing {split_name}...")
    
    # Get all items in split directory
    items = os.listdir(split_dir)
    
    # Create temp dict to collect all images for each emotion
    emotion_images = {emotion: [] for emotion in ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']}
    
    # Collect all images
    for item in items:
        item_path = os.path.join(split_dir, item)
        
        if os.path.isdir(item_path):
            emotion = normalize_emotion(item)
            
            if emotion:
                print(f"  Processing folder: {item} -> {emotion}")
                
                # Get all images from this folder
                for img_file in os.listdir(item_path):
                    if img_file.endswith(('.jpg', '.jpeg', '.png')):
                        src = os.path.join(item_path, img_file)
                        emotion_images[emotion].append(src)
        
        elif os.path.isfile(item_path) and item.endswith(('.jpg', '.jpeg', '.png')):
            # Loose image file in split directory - skip for now
            pass
    
    # Create fresh emotion folders and move images
    for emotion, image_paths in emotion_images.items():
        emotion_dir = os.path.join(split_dir, emotion)
        
        # Remove and recreate emotion directory
        if os.path.exists(emotion_dir):
            shutil.rmtree(emotion_dir)
        os.makedirs(emotion_dir, exist_ok=True)
        
        # Move images
        for src in image_paths:
            filename = os.path.basename(src)
            dst = os.path.join(emotion_dir, filename)
            try:
                shutil.copy2(src, dst)
            except Exception as e:
                print(f"  Error copying {src}: {e}")
        
        print(f"  {emotion}: {len(image_paths)} images")
    
    # Remove all old folders that we processed
    for item in items:
        item_path = os.path.join(split_dir, item)
        if os.path.isdir(item_path) and item.lower() not in ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']:
            try:
                shutil.rmtree(item_path)
                print(f"  Removed folder: {item}")
            except Exception as e:
                print(f"  Error removing {item}: {e}")


if __name__ == '__main__':
    print("="*60)
    print("REORGANIZING CLEAN_DATASET")
    print("="*60)
    
    for split in ['train', 'val', 'test']:
        reorganize_split(split)
    
    # Print final summary
    print("\n" + "="*60)
    print("FINAL SUMMARY")
    print("="*60)
    
    for split in ['train', 'val', 'test']:
        split_dir = os.path.join(data_dir, split)
        print(f"\n{split}:")
        for emotion in sorted(os.listdir(split_dir)):
            emotion_dir = os.path.join(split_dir, emotion)
            if os.path.isdir(emotion_dir):
                count = len([f for f in os.listdir(emotion_dir) if f.endswith(('.jpg', '.jpeg', '.png'))])
                print(f"  {emotion}: {count}")
