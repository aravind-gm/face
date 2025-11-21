"""
Training Script for Facial Expression Recognition
"""

import os
import argparse
import json
from datetime import datetime
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, TensorBoard
from pathlib import Path

from model import get_model

def create_data_generators(data_dir, img_size=(48, 48), batch_size=32, grayscale=True):
    """
    Create data generators for training, validation, and testing
    
    Args:
        data_dir: Directory containing train/val/test folders
        img_size: Target image size
        batch_size: Batch size for training
        grayscale: Whether to use grayscale images
    
    Returns:
        train_generator, val_generator, test_generator
    """
    color_mode = 'grayscale' if grayscale else 'rgb'
    
    # Training data augmentation
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        horizontal_flip=True,
        zoom_range=0.2,
        shear_range=0.2,
        fill_mode='nearest'
    )
    
    # Validation and test data (no augmentation, only rescaling)
    val_test_datagen = ImageDataGenerator(rescale=1./255)
    
    # Create generators
    train_generator = train_datagen.flow_from_directory(
        os.path.join(data_dir, 'train'),
        target_size=img_size,
        batch_size=batch_size,
        color_mode=color_mode,
        class_mode='categorical',
        shuffle=True
    )
    
    val_generator = val_test_datagen.flow_from_directory(
        os.path.join(data_dir, 'val'),
        target_size=img_size,
        batch_size=batch_size,
        color_mode=color_mode,
        class_mode='categorical',
        shuffle=False
    )
    
    test_generator = val_test_datagen.flow_from_directory(
        os.path.join(data_dir, 'test'),
        target_size=img_size,
        batch_size=batch_size,
        color_mode=color_mode,
        class_mode='categorical',
        shuffle=False
    )
    
    return train_generator, val_generator, test_generator


def train_model(args):
    """
    Train the facial expression recognition model
    """
    # Set random seeds for reproducibility
    np.random.seed(42)
    tf.random.set_seed(42)
    
    # Create output directories
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    model_dir = Path(args.model_dir)
    log_dir = Path(args.log_dir) / timestamp
    model_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    
    print("="*60)
    print("FACIAL EXPRESSION RECOGNITION - TRAINING")
    print("="*60)
    print(f"Model: {args.model_name}")
    print(f"Image size: {args.img_size}")
    print(f"Batch size: {args.batch_size}")
    print(f"Epochs: {args.epochs}")
    print(f"Learning rate: {args.learning_rate}")
    print("="*60)
    
    # Determine input shape
    channels = 1 if args.grayscale else 3
    input_shape = (args.img_size, args.img_size, channels)
    
    # Create data generators
    print("\nLoading data...")
    train_gen, val_gen, test_gen = create_data_generators(
        args.data_dir,
        img_size=(args.img_size, args.img_size),
        batch_size=args.batch_size,
        grayscale=args.grayscale
    )
    
    num_classes = len(train_gen.class_indices)
    print(f"Number of classes: {num_classes}")
    print(f"Class mapping: {train_gen.class_indices}")
    print(f"Training samples: {train_gen.samples}")
    print(f"Validation samples: {val_gen.samples}")
    print(f"Test samples: {test_gen.samples}")
    
    # Save class indices
    with open(model_dir / 'class_indices.json', 'w') as f:
        json.dump(train_gen.class_indices, f, indent=2)
    
    # Create model
    print(f"\nCreating {args.model_name} model...")
    model = get_model(args.model_name, input_shape, num_classes)
    
    # Compile model
    optimizer = keras.optimizers.Adam(learning_rate=args.learning_rate)
    model.compile(
        optimizer=optimizer,
        loss='categorical_crossentropy',
        metrics=['accuracy', keras.metrics.Precision(), keras.metrics.Recall()]
    )
    
    print("\nModel Summary:")
    model.summary()
    
    # Callbacks
    callbacks = [
        ModelCheckpoint(
            filepath=str(model_dir / f'best_model_{timestamp}.h5'),
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        ),
        EarlyStopping(
            monitor='val_loss',
            patience=args.early_stopping_patience,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        ),
        TensorBoard(
            log_dir=str(log_dir),
            histogram_freq=1
        )
    ]
    
    # Train model
    print("\nStarting training...")
    history = model.fit(
        train_gen,
        epochs=args.epochs,
        validation_data=val_gen,
        callbacks=callbacks,
        verbose=1
    )
    
    # Save final model
    final_model_path = model_dir / f'final_model_{timestamp}.h5'
    model.save(final_model_path)
    print(f"\nFinal model saved to: {final_model_path}")
    
    # Evaluate on test set
    print("\nEvaluating on test set...")
    test_loss, test_accuracy, test_precision, test_recall = model.evaluate(test_gen)
    test_f1 = 2 * (test_precision * test_recall) / (test_precision + test_recall + 1e-7)
    
    print("\n" + "="*60)
    print("TRAINING COMPLETE")
    print("="*60)
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy:.4f}")
    print(f"Test Precision: {test_precision:.4f}")
    print(f"Test Recall: {test_recall:.4f}")
    print(f"Test F1-Score: {test_f1:.4f}")
    print("="*60)
    
    # Save training history
    history_dict = {
        'train_loss': [float(x) for x in history.history['loss']],
        'train_accuracy': [float(x) for x in history.history['accuracy']],
        'val_loss': [float(x) for x in history.history['val_loss']],
        'val_accuracy': [float(x) for x in history.history['val_accuracy']],
        'test_loss': float(test_loss),
        'test_accuracy': float(test_accuracy),
        'test_precision': float(test_precision),
        'test_recall': float(test_recall),
        'test_f1': float(test_f1)
    }
    
    with open(model_dir / f'training_history_{timestamp}.json', 'w') as f:
        json.dump(history_dict, f, indent=2)
    
    print(f"\nTraining history saved to: {model_dir / f'training_history_{timestamp}.json'}")
    print(f"TensorBoard logs: {log_dir}")
    print("\nTo view training logs, run:")
    print(f"  tensorboard --logdir {log_dir}")


def main():
    parser = argparse.ArgumentParser(description='Train facial expression recognition model')
    
    # Data parameters
    parser.add_argument('--data_dir', type=str, default='data/combined',
                        help='Directory containing train/val/test folders')
    parser.add_argument('--img_size', type=int, default=48,
                        help='Image size (assumes square images)')
    parser.add_argument('--grayscale', action='store_true',
                        help='Use grayscale images')
    
    # Model parameters
    parser.add_argument('--model_name', type=str, default='simple_cnn',
                        choices=['simple_cnn', 'resnet', 'efficientnet', 'vgg'],
                        help='Model architecture to use')
    
    # Training parameters
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size for training')
    parser.add_argument('--epochs', type=int, default=50,
                        help='Number of training epochs')
    parser.add_argument('--learning_rate', type=float, default=0.001,
                        help='Learning rate')
    parser.add_argument('--early_stopping_patience', type=int, default=10,
                        help='Early stopping patience')
    
    # Output parameters
    parser.add_argument('--model_dir', type=str, default='models/saved_models',
                        help='Directory to save trained models')
    parser.add_argument('--log_dir', type=str, default='models/logs',
                        help='Directory for TensorBoard logs')
    
    args = parser.parse_args()
    
    # Train model
    train_model(args)


if __name__ == '__main__':
    main()
