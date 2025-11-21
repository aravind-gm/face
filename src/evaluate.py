"""
Evaluation Script for Facial Expression Recognition
"""

import os
import argparse
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix

def evaluate_model(args):
    """
    Evaluate the trained model
    """
    print("="*60)
    print("FACIAL EXPRESSION RECOGNITION - EVALUATION")
    print("="*60)
    
    # Load model
    print(f"\nLoading model from: {args.model_path}")
    model = keras.models.load_model(args.model_path)
    
    # Load class indices
    class_indices_path = Path(args.model_path).parent / 'class_indices.json'
    if class_indices_path.exists():
        with open(class_indices_path, 'r') as f:
            class_indices = json.load(f)
        emotion_labels = {v: k for k, v in class_indices.items()}
    else:
        emotion_labels = {i: f"class_{i}" for i in range(7)}
    
    print(f"Class mapping: {emotion_labels}")
    
    # Determine if model uses grayscale or RGB
    input_shape = model.input_shape
    grayscale = input_shape[-1] == 1
    img_size = input_shape[1:3]
    
    print(f"Input shape: {input_shape}")
    print(f"Image size: {img_size}")
    print(f"Color mode: {'grayscale' if grayscale else 'rgb'}")
    
    # Create test data generator
    color_mode = 'grayscale' if grayscale else 'rgb'
    test_datagen = ImageDataGenerator(rescale=1./255)
    
    test_generator = test_datagen.flow_from_directory(
        args.test_dir,
        target_size=img_size,
        batch_size=args.batch_size,
        color_mode=color_mode,
        class_mode='categorical',
        shuffle=False
    )
    
    print(f"\nTest samples: {test_generator.samples}")
    
    # Evaluate model
    print("\nEvaluating model...")
    test_loss, test_accuracy = model.evaluate(test_generator, verbose=1)
    
    # Get predictions
    print("\nGenerating predictions...")
    predictions = model.predict(test_generator, verbose=1)
    y_pred = np.argmax(predictions, axis=1)
    y_true = test_generator.classes
    
    # Classification report
    print("\n" + "="*60)
    print("CLASSIFICATION REPORT")
    print("="*60)
    print(classification_report(
        y_true, y_pred,
        target_names=[emotion_labels[i] for i in range(len(emotion_labels))],
        digits=4
    ))
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    
    # Plot confusion matrix
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues',
        xticklabels=[emotion_labels[i] for i in range(len(emotion_labels))],
        yticklabels=[emotion_labels[i] for i in range(len(emotion_labels))]
    )
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    
    # Save confusion matrix
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cm_path = output_dir / 'confusion_matrix.png'
    plt.savefig(cm_path, dpi=300, bbox_inches='tight')
    print(f"\nConfusion matrix saved to: {cm_path}")
    plt.close()
    
    # Calculate per-class accuracy
    per_class_accuracy = cm.diagonal() / cm.sum(axis=1)
    
    print("\n" + "="*60)
    print("PER-CLASS ACCURACY")
    print("="*60)
    for i, acc in enumerate(per_class_accuracy):
        print(f"{emotion_labels[i]}: {acc:.4f}")
    
    # Plot per-class accuracy
    plt.figure(figsize=(10, 6))
    plt.bar(range(len(emotion_labels)), per_class_accuracy)
    plt.xticks(range(len(emotion_labels)), [emotion_labels[i] for i in range(len(emotion_labels))], rotation=45)
    plt.ylabel('Accuracy')
    plt.title('Per-Class Accuracy')
    plt.ylim([0, 1])
    plt.tight_layout()
    
    acc_path = output_dir / 'per_class_accuracy.png'
    plt.savefig(acc_path, dpi=300, bbox_inches='tight')
    print(f"Per-class accuracy plot saved to: {acc_path}")
    plt.close()
    
    # Save evaluation results
    results = {
        'test_loss': float(test_loss),
        'test_accuracy': float(test_accuracy),
        'per_class_accuracy': {emotion_labels[i]: float(acc) for i, acc in enumerate(per_class_accuracy)},
        'confusion_matrix': cm.tolist()
    }
    
    results_path = output_dir / 'evaluation_results.json'
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nEvaluation results saved to: {results_path}")
    
    print("\n" + "="*60)
    print("EVALUATION COMPLETE")
    print("="*60)
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy:.4f}")
    print(f"Average Class Accuracy: {np.mean(per_class_accuracy):.4f}")
    print("="*60)


def main():
    parser = argparse.ArgumentParser(description='Evaluate facial expression recognition model')
    
    parser.add_argument('--model_path', type=str, required=True,
                        help='Path to trained model file (.h5)')
    parser.add_argument('--test_dir', type=str, default='data/combined/test',
                        help='Directory containing test data')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size for evaluation')
    parser.add_argument('--output_dir', type=str, default='models/evaluation',
                        help='Directory to save evaluation results')
    
    args = parser.parse_args()
    
    # Check if model file exists
    if not os.path.exists(args.model_path):
        print(f"Error: Model file not found at {args.model_path}")
        return
    
    # Check if test directory exists
    if not os.path.exists(args.test_dir):
        print(f"Error: Test directory not found at {args.test_dir}")
        return
    
    # Evaluate model
    evaluate_model(args)


if __name__ == '__main__':
    main()
