"""
Prediction Script for Facial Expression Recognition
"""

import os
import argparse
import json
import numpy as np
import cv2
from pathlib import Path
import tensorflow as tf
from tensorflow import keras

def load_and_preprocess_image(image_path, target_size, grayscale=True):
    """
    Load and preprocess a single image
    
    Args:
        image_path: Path to the image
        target_size: Target size (height, width)
        grayscale: Whether to convert to grayscale
    
    Returns:
        Preprocessed image array
    """
    # Read image
    img = cv2.imread(str(image_path))
    
    if img is None:
        raise ValueError(f"Could not load image: {image_path}")
    
    # Convert to grayscale if needed
    if grayscale:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img = np.expand_dims(img, axis=-1)
    
    # Resize
    img = cv2.resize(img, target_size)
    
    # Normalize
    img = img.astype('float32') / 255.0
    
    # Add batch dimension
    img = np.expand_dims(img, axis=0)
    
    return img


def predict_single_image(model, image_path, emotion_labels, target_size, grayscale=True):
    """
    Predict emotion for a single image
    
    Args:
        model: Trained Keras model
        image_path: Path to the image
        emotion_labels: Dictionary mapping indices to emotion names
        target_size: Target image size
        grayscale: Whether to use grayscale
    
    Returns:
        Dictionary with prediction results
    """
    # Load and preprocess image
    img = load_and_preprocess_image(image_path, target_size, grayscale)
    
    # Make prediction
    predictions = model.predict(img, verbose=0)
    
    # Get predicted class and confidence
    predicted_class = np.argmax(predictions[0])
    confidence = predictions[0][predicted_class]
    predicted_emotion = emotion_labels[predicted_class]
    
    # Get all class probabilities
    all_probabilities = {
        emotion_labels[i]: float(predictions[0][i])
        for i in range(len(emotion_labels))
    }
    
    return {
        'predicted_emotion': predicted_emotion,
        'confidence': float(confidence),
        'all_probabilities': all_probabilities
    }


def predict_batch(model, image_dir, emotion_labels, target_size, grayscale=True, output_file=None):
    """
    Predict emotions for a batch of images
    
    Args:
        model: Trained Keras model
        image_dir: Directory containing images
        emotion_labels: Dictionary mapping indices to emotion names
        target_size: Target image size
        grayscale: Whether to use grayscale
        output_file: Optional path to save results
    
    Returns:
        List of prediction results
    """
    image_dir = Path(image_dir)
    results = []
    
    # Get all image files
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
    image_files = []
    for ext in image_extensions:
        image_files.extend(image_dir.glob(f'*{ext}'))
        image_files.extend(image_dir.glob(f'*{ext.upper()}'))
    
    print(f"Found {len(image_files)} images")
    
    # Predict for each image
    for img_path in image_files:
        try:
            result = predict_single_image(model, img_path, emotion_labels, target_size, grayscale)
            result['image_path'] = str(img_path)
            results.append(result)
            
            print(f"{img_path.name}: {result['predicted_emotion']} (confidence: {result['confidence']:.4f})")
        
        except Exception as e:
            print(f"Error processing {img_path}: {e}")
    
    # Save results if output file specified
    if output_file:
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to: {output_file}")
    
    return results


def main():
    parser = argparse.ArgumentParser(description='Predict facial expressions')
    
    parser.add_argument('--model_path', type=str, required=True,
                        help='Path to trained model file (.h5)')
    parser.add_argument('--image_path', type=str, default=None,
                        help='Path to a single image')
    parser.add_argument('--image_dir', type=str, default=None,
                        help='Directory containing images')
    parser.add_argument('--output_file', type=str, default=None,
                        help='Path to save prediction results (JSON)')
    
    args = parser.parse_args()
    
    # Check arguments
    if args.image_path is None and args.image_dir is None:
        print("Error: Please provide either --image_path or --image_dir")
        return
    
    # Load model
    print(f"Loading model from: {args.model_path}")
    model = keras.models.load_model(args.model_path)
    
    # Load class indices
    class_indices_path = Path(args.model_path).parent / 'class_indices.json'
    if class_indices_path.exists():
        with open(class_indices_path, 'r') as f:
            class_indices = json.load(f)
        emotion_labels = {v: k for k, v in class_indices.items()}
    else:
        emotion_labels = {i: f"class_{i}" for i in range(7)}
    
    # Determine input specifications
    input_shape = model.input_shape
    grayscale = input_shape[-1] == 1
    target_size = input_shape[1:3]
    
    print(f"Model input shape: {input_shape}")
    print(f"Emotion labels: {list(emotion_labels.values())}")
    
    # Predict
    if args.image_path:
        # Single image prediction
        print(f"\nPredicting for single image: {args.image_path}")
        result = predict_single_image(
            model, args.image_path, emotion_labels, target_size, grayscale
        )
        
        print("\n" + "="*60)
        print(f"Predicted Emotion: {result['predicted_emotion']}")
        print(f"Confidence: {result['confidence']:.4f}")
        print("\nAll Probabilities:")
        for emotion, prob in sorted(result['all_probabilities'].items(), key=lambda x: x[1], reverse=True):
            print(f"  {emotion}: {prob:.4f}")
        print("="*60)
        
        if args.output_file:
            with open(args.output_file, 'w') as f:
                json.dump(result, f, indent=2)
            print(f"\nResult saved to: {args.output_file}")
    
    else:
        # Batch prediction
        print(f"\nPredicting for images in: {args.image_dir}")
        results = predict_batch(
            model, args.image_dir, emotion_labels, target_size, grayscale, args.output_file
        )
        
        # Summary statistics
        emotion_counts = {}
        for result in results:
            emotion = result['predicted_emotion']
            emotion_counts[emotion] = emotion_counts.get(emotion, 0) + 1
        
        print("\n" + "="*60)
        print("PREDICTION SUMMARY")
        print("="*60)
        print(f"Total images: {len(results)}")
        print("\nEmotion distribution:")
        for emotion, count in sorted(emotion_counts.items()):
            print(f"  {emotion}: {count}")
        print("="*60)


if __name__ == '__main__':
    main()
