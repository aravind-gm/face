"""
Simplified Training Script for Facial Expression Recognition
Uses a lightweight CNN model that avoids TensorFlow compatibility issues
"""

import os
import argparse
import json
from datetime import datetime
import numpy as np
from pathlib import Path
import cv2
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import pickle

# Try to use TensorFlow with compatible settings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_FORCE_GPU_ALLOW_GROWTH'] = 'true'

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Sequential, Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau

def load_images_from_directory(data_dir, img_size=(48, 48), grayscale=True):
    """Load images and labels from organized directories"""
    images = []
    labels = []
    emotions = []
    
    # Load from train/val/test subdirectories
    for split in ['train', 'val', 'test']:
        split_dir = os.path.join(data_dir, split)
        if not os.path.exists(split_dir):
            continue
            
        for emotion in sorted(os.listdir(split_dir)):
            emotion_dir = os.path.join(split_dir, emotion)
            if not os.path.isdir(emotion_dir):
                continue
            
            for img_file in os.listdir(emotion_dir):
                if img_file.endswith(('.jpg', '.jpeg', '.png')):
                    img_path = os.path.join(emotion_dir, img_file)
                    try:
                        if grayscale:
                            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                        else:
                            img = cv2.imread(img_path, cv2.IMREAD_COLOR)
                        
                        if img is not None:
                            img = cv2.resize(img, img_size)
                            images.append(img)
                            labels.append(emotion)
                            if emotion not in emotions:
                                emotions.append(emotion)
                    except Exception as e:
                        print(f"Error loading {img_path}: {e}")
                        continue
    
    return np.array(images), np.array(labels), sorted(list(set(emotions)))


def create_lightweight_model(num_classes, img_size=48):
    """Create a lightweight CNN model without batch normalization"""
    model = Sequential([
        layers.Input(shape=(img_size, img_size, 1) if img_size == 48 else (img_size, img_size, 3)),
        
        # First block
        layers.Conv2D(32, 3, padding='same', activation='relu'),
        layers.MaxPooling2D(2),
        layers.Dropout(0.25),
        
        # Second block
        layers.Conv2D(64, 3, padding='same', activation='relu'),
        layers.MaxPooling2D(2),
        layers.Dropout(0.25),
        
        # Third block
        layers.Conv2D(128, 3, padding='same', activation='relu'),
        layers.MaxPooling2D(2),
        layers.Dropout(0.25),
        
        # Dense layers
        layers.Flatten(),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])
    
    return model


def train():
    parser = argparse.ArgumentParser(description='Train facial expression model')
    parser.add_argument('--data_dir', type=str, default='data/clean_dataset',
                        help='Path to dataset directory')
    parser.add_argument('--epochs', type=int, default=50,
                        help='Number of epochs to train')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size for training')
    parser.add_argument('--learning_rate', type=float, default=0.001,
                        help='Learning rate')
    parser.add_argument('--img_size', type=int, default=48,
                        help='Image size')
    
    args = parser.parse_args()
    
    print("="*60)
    print("FACIAL EXPRESSION RECOGNITION - TRAINING (SIMPLIFIED)")
    print("="*60)
    print(f"Data directory: {args.data_dir}")
    print(f"Image size: {args.img_size}x{args.img_size}")
    print(f"Batch size: {args.batch_size}")
    print(f"Epochs: {args.epochs}")
    print(f"Learning rate: {args.learning_rate}")
    print("="*60)
    
    # Load data
    print("\nLoading data...")
    X, y, emotions = load_images_from_directory(args.data_dir, 
                                               img_size=(args.img_size, args.img_size),
                                               grayscale=True)
    
    print(f"Loaded {len(X)} images")
    print(f"Emotions: {emotions}")
    
    # Preprocess images
    X = X.astype('float32') / 255.0
    if len(X.shape) == 3:
        X = np.expand_dims(X, axis=-1)  # Add channel dimension for grayscale
    
    # Encode labels
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    y_categorical = keras.utils.to_categorical(y_encoded, num_classes=len(emotions))
    
    # Create class mapping
    class_indices = {i: emotion for i, emotion in enumerate(emotions)}
    
    # Split data into train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_categorical, test_size=0.2, random_state=42, stratify=y_encoded
    )
    
    print(f"\nTrain samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    
    # Create model
    print("\nCreating model...")
    model = create_lightweight_model(len(emotions), img_size=args.img_size)
    
    # Compile model
    model.compile(
        optimizer=Adam(learning_rate=args.learning_rate),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print("\nModel summary:")
    model.summary()
    
    # Create callbacks
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    model_path = f'models/saved_models/best_model_{timestamp}.h5'
    
    os.makedirs('models/saved_models', exist_ok=True)
    os.makedirs('models/logs', exist_ok=True)
    
    callbacks = [
        ModelCheckpoint(model_path, save_best_only=True, monitor='val_accuracy', mode='max'),
        EarlyStopping(monitor='val_accuracy', patience=10, restore_best_weights=True),
        ReduceLROnPlateau(monitor='val_accuracy', factor=0.5, patience=5, min_lr=1e-6)
    ]
    
    # Train model
    print("\nStarting training...\n")
    history = model.fit(
        X_train, y_train,
        batch_size=args.batch_size,
        epochs=args.epochs,
        validation_split=0.2,
        callbacks=callbacks,
        verbose=1
    )
    
    # Evaluate on test set
    print("\nEvaluating on test set...")
    test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy:.4f}")
    
    # Save model and metadata
    print(f"\nSaving model to {model_path}")
    model.save(model_path)
    
    # Save class indices
    class_indices_path = 'class_indices.json'
    with open(class_indices_path, 'w') as f:
        json.dump(class_indices, f)
    print(f"Saved class indices to {class_indices_path}")
    
    # Save training history
    history_path = f'models/logs/training_history_{timestamp}.json'
    history_dict = {
        'loss': [float(x) for x in history.history['loss']],
        'accuracy': [float(x) for x in history.history['accuracy']],
        'val_loss': [float(x) for x in history.history['val_loss']],
        'val_accuracy': [float(x) for x in history.history['val_accuracy']],
        'test_loss': float(test_loss),
        'test_accuracy': float(test_accuracy),
        'emotions': emotions,
        'timestamp': timestamp
    }
    
    with open(history_path, 'w') as f:
        json.dump(history_dict, f, indent=2)
    print(f"Saved training history to {history_path}")
    
    print("\n" + "="*60)
    print("TRAINING COMPLETED")
    print("="*60)
    print(f"Best model saved: {model_path}")
    print(f"Test Accuracy: {test_accuracy*100:.2f}%")
    print("="*60)


if __name__ == '__main__':
    train()
