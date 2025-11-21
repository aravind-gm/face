"""
Debug script to check actual model predictions
"""
import json
import numpy as np
import cv2
from pathlib import Path
from keras import models

# Load the latest model
model_dir = Path('models/saved_models')
model_files = list(model_dir.glob('*.h5'))
latest_model = max(model_files, key=lambda x: x.stat().st_mtime)

print(f"Loading model: {latest_model.name}")
model = models.load_model(str(latest_model))

# Load class indices
class_indices_path = model_dir / 'class_indices.json'
with open(class_indices_path, 'r') as f:
    class_indices = json.load(f)

emotion_labels = {v: k for k, v in class_indices.items()}
print(f"Emotion labels: {emotion_labels}")

# Test with one image from each emotion
test_dir = Path('data/combined/test')
print("\n" + "="*60)
print("TESTING MODEL PREDICTIONS")
print("="*60)

for emotion_name in ['angry', 'happy', 'sad', 'fear', 'disgust', 'neutral', 'surprise']:
    emotion_folder = test_dir / emotion_name
    if emotion_folder.exists():
        images = list(emotion_folder.glob('*.jpg'))
        if images:
            img_path = images[0]
            
            # Load and preprocess
            img = cv2.imread(str(img_path))
            input_shape = model.input_shape
            target_size = input_shape[1:3]
            grayscale = input_shape[-1] == 1
            
            if grayscale and len(img.shape) == 3:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                img = np.expand_dims(img, axis=-1)
            elif not grayscale and len(img.shape) == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            
            img = cv2.resize(img, target_size)
            img = img.astype('float32') / 255.0
            img = np.expand_dims(img, axis=0)
            
            # Predict
            predictions = model.predict(img, verbose=0)
            predicted_idx = np.argmax(predictions[0])
            predicted_emotion = emotion_labels[predicted_idx]
            confidence = predictions[0][predicted_idx]
            
            # Show all probabilities
            probs = ', '.join([f"{emotion_labels[i]}: {predictions[0][i]:.3f}" for i in range(len(emotion_labels))])
            
            status = "✓" if predicted_emotion == emotion_name else "✗"
            print(f"{status} True: {emotion_name:10s} | Predicted: {predicted_emotion:10s} ({confidence:.3f})")
            print(f"   Probabilities: {probs}")

print("="*60)
