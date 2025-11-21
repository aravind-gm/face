"""
Use pre-trained Hugging Face model for facial expression recognition
This provides accurate predictions immediately
"""

import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'  # Suppress TensorFlow warnings

import numpy as np
from PIL import Image
import cv2

# Try to import transformers, if not available, fall back to Keras
try:
    from transformers import pipeline
    USE_HUGGINGFACE = True
    print("Using Hugging Face pre-trained model")
except ImportError:
    USE_HUGGINGFACE = False
    print("Hugging Face not available, install with: pip install transformers")

class FacialExpressionModel:
    """Wrapper for both Hugging Face and Keras models"""
    
    def __init__(self, model_name="trpakov/vit-face-expression"):
        self.use_hf = USE_HUGGINGFACE
        
        if self.use_hf:
            print(f"Loading Hugging Face model: {model_name}")
            # Use PyTorch backend to avoid Keras 3 compatibility issues
            self.classifier = pipeline("image-classification", model=model_name, framework="pt")
            
            # Map Hugging Face labels to our 7 emotions
            self.label_mapping = {
                'angry': 'angry',
                'anger': 'angry',
                'disgust': 'disgust',
                'fear': 'fear',
                'happy': 'happy',
                'happiness': 'happy',
                'sad': 'sad',
                'sadness': 'sad',
                'surprise': 'surprise',
                'surprised': 'surprise',
                'neutral': 'neutral'
            }
            
            self.emotion_labels = {
                0: 'angry',
                1: 'disgust', 
                2: 'fear',
                3: 'happy',
                4: 'neutral',
                5: 'sad',
                6: 'surprise'
            }
        else:
            # Fallback to Keras model
            from tensorflow import keras
            from pathlib import Path
            import json
            
            model_dir = Path('models/saved_models')
            model_files = list(model_dir.glob('*.h5'))
            
            if model_files:
                latest_model = max(model_files, key=os.path.getctime)
                self.model = keras.models.load_model(str(latest_model))
                
                class_indices_path = model_dir / 'class_indices.json'
                if class_indices_path.exists():
                    with open(class_indices_path, 'r') as f:
                        class_indices = json.load(f)
                    self.emotion_labels = {v: k for k, v in class_indices.items()}
                else:
                    self.emotion_labels = {i: name for i, name in enumerate(['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral'])}
            else:
                raise ValueError("No model found! Please train a model or install transformers.")
    
    def predict(self, image):
        """
        Predict emotion from image
        Args:
            image: numpy array (OpenCV BGR format) or PIL Image
        Returns:
            dict with emotion, confidence, and all_probabilities
        """
        if self.use_hf:
            # Convert OpenCV image to PIL if needed
            if isinstance(image, np.ndarray):
                # Convert BGR to RGB
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                image = Image.fromarray(image)
            
            # Get predictions from Hugging Face
            results = self.classifier(image)
            
            # Initialize probabilities for all 7 emotions
            all_probabilities = {emotion: 0.0 for emotion in self.emotion_labels.values()}
            
            # Map Hugging Face predictions to our emotion categories
            for result in results:
                label = result['label'].lower()
                score = result['score']
                
                # Map to our emotion
                emotion = self.label_mapping.get(label, label)
                if emotion in all_probabilities:
                    all_probabilities[emotion] = max(all_probabilities[emotion], score)
            
            # Get the emotion with highest score
            predicted_emotion = max(all_probabilities.items(), key=lambda x: x[1])
            
            return {
                'emotion': predicted_emotion[0],
                'confidence': float(predicted_emotion[1]),
                'all_probabilities': all_probabilities
            }
        else:
            # Use Keras model
            # Preprocess image
            input_shape = self.model.input_shape
            grayscale = input_shape[-1] == 1
            target_size = input_shape[1:3]
            
            if grayscale and len(image.shape) == 3:
                image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                image = np.expand_dims(image, axis=-1)
            
            image = cv2.resize(image, target_size)
            image = image.astype('float32') / 255.0
            image = np.expand_dims(image, axis=0)
            
            # Predict
            predictions = self.model.predict(image, verbose=0)
            predicted_class = np.argmax(predictions[0])
            confidence = float(predictions[0][predicted_class])
            predicted_emotion = self.emotion_labels.get(predicted_class, f'class_{predicted_class}')
            
            all_probabilities = {
                self.emotion_labels.get(i, f'class_{i}'): float(predictions[0][i])
                for i in range(len(self.emotion_labels))
            }
            
            return {
                'emotion': predicted_emotion,
                'confidence': confidence,
                'all_probabilities': all_probabilities
            }

# Test the model
if __name__ == '__main__':
    print("\nTesting Facial Expression Model...")
    
    try:
        model = FacialExpressionModel()
        print("✓ Model loaded successfully!")
        print(f"  Using: {'Hugging Face' if model.use_hf else 'Keras'}")
        print(f"  Emotions: {list(model.emotion_labels.values())}")
    except Exception as e:
        print(f"✗ Error: {e}")
