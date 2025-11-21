"""
Test script to verify that predictions are now correct after fixing the label mapping
"""
import os
import json
import numpy as np
import cv2
from pathlib import Path
from keras import models

# Load the latest model
model_dir = Path('models/saved_models')
model_files = list(model_dir.glob('*.h5'))
latest_model = max(model_files, key=os.path.getctime)

print(f"Loading model: {latest_model.name}")
model = models.load_model(str(latest_model))

# Load class indices
class_indices_path = model_dir / 'class_indices.json'
with open(class_indices_path, 'r') as f:
    class_indices = json.load(f)

print(f"\nClass indices from JSON: {class_indices}")

# Create emotion labels mapping (index -> emotion)
emotion_labels = {v: k for k, v in class_indices.items()}
print(f"Emotion labels mapping (index -> name): {emotion_labels}")

# Test with images from different emotions
test_images_dir = Path('data/combined/test')

emotions_to_test = ['happy', 'sad', 'angry', 'fear', 'disgust', 'neutral', 'surprise']

print("\n" + "="*60)
print("TESTING PREDICTIONS")
print("="*60)

for emotion in emotions_to_test:
    emotion_dir = test_images_dir / emotion
    if emotion_dir.exists():
        # Get first image in this emotion folder
        images = list(emotion_dir.glob('*.jpg'))
        if images:
            img_path = images[0]
            
            # Load and preprocess image
            img = cv2.imread(str(img_path))
            input_shape = model.input_shape
            target_size = input_shape[1:3]
            grayscale = input_shape[-1] == 1
            
            if grayscale and len(img.shape) == 3:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                img = np.expand_dims(img, axis=-1)
            
            img = cv2.resize(img, target_size)
            img = img.astype('float32') / 255.0
            img = np.expand_dims(img, axis=0)
            
            # Predict
            predictions = model.predict(img, verbose=0)
            predicted_class = np.argmax(predictions[0])
            confidence = predictions[0][predicted_class]
            predicted_emotion = emotion_labels.get(predicted_class, f'class_{predicted_class}')
            
            status = "✓ CORRECT" if predicted_emotion == emotion else "✗ WRONG"
            print(f"{status} | True: {emotion:10s} | Predicted: {predicted_emotion:10s} | Confidence: {confidence:.4f}")
            
            # Show all probabilities
            print(f"     All probabilities: {', '.join([f'{emotion_labels[i]}: {predictions[0][i]:.4f}' for i in range(len(emotion_labels))])}")

print("="*60)
