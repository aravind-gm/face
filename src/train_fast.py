"""
Fast PyTorch Training Script - Pre-loads data into memory
"""

import os
import argparse
import json
from datetime import datetime
from pathlib import Path
import cv2
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import warnings
warnings.filterwarnings('ignore')

class PreloadedDataset(Dataset):
    """Pre-loaded dataset in memory for faster training"""
    
    def __init__(self, images, labels):
        self.images = images
        self.labels = labels
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        return torch.from_numpy(self.images[idx]), self.labels[idx]


class SimpleCNN(nn.Module):
    """Simple CNN for emotion recognition"""
    
    def __init__(self, num_classes=7):
        super(SimpleCNN, self).__init__()
        
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout(0.25),
            
            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout(0.25),
            
            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout(0.25),
        )
        
        self.classifier = nn.Sequential(
            nn.Linear(128 * 6 * 6, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )
    
    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x


def load_all_images(data_dir, split='train'):
    """Pre-load all images from directory"""
    images = []
    labels = []
    emotions = []
    
    split_dir = os.path.join(data_dir, split)
    if not os.path.exists(split_dir):
        print(f"Warning: {split_dir} does not exist")
        return np.array([]), np.array([]), []
    
    for emotion in sorted(os.listdir(split_dir)):
        emotion_dir = os.path.join(split_dir, emotion)
        if not os.path.isdir(emotion_dir):
            continue
        
        if emotion not in emotions:
            emotions.append(emotion)
        
        for img_file in sorted(os.listdir(emotion_dir)):
            if img_file.endswith(('.jpg', '.jpeg', '.png')):
                img_path = os.path.join(emotion_dir, img_file)
                try:
                    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                    if img is not None:
                        img = cv2.resize(img, (48, 48))
                        img = img.astype(np.float32) / 255.0
                        img = np.expand_dims(img, axis=0)
                        
                        images.append(img)
                        labels.append(emotion)
                except:
                    pass
    
    return np.array(images), np.array(labels), sorted(list(set(emotions)))


def train_epoch(model, train_loader, criterion, optimizer, device):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    for batch_idx, (images, labels) in enumerate(train_loader):
        images = images.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels.to(device))
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels.to(device)).sum().item()
        total += labels.size(0)
        
        if (batch_idx + 1) % 10 == 0:
            print(f"  Batch {batch_idx + 1}, Loss: {loss.item():.4f}")
    
    return total_loss / len(train_loader), correct / total


def evaluate(model, val_loader, criterion, device):
    """Evaluate model"""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            correct += predicted.eq(labels).sum().item()
            total += labels.size(0)
    
    return total_loss / len(val_loader), correct / total


def main():
    parser = argparse.ArgumentParser(description='Train facial expression model with PyTorch')
    parser.add_argument('--data_dir', type=str, default='data/clean_dataset',
                        help='Path to dataset directory')
    parser.add_argument('--epochs', type=int, default=50,
                        help='Number of epochs to train')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size for training')
    parser.add_argument('--learning_rate', type=float, default=0.001,
                        help='Learning rate')
    
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    print("="*60)
    print("FACIAL EXPRESSION RECOGNITION - TRAINING (PyTorch - Fast)")
    print("="*60)
    print(f"Data directory: {args.data_dir}")
    print(f"Batch size: {args.batch_size}")
    print(f"Epochs: {args.epochs}")
    print(f"Learning rate: {args.learning_rate}")
    print("="*60)
    
    # Pre-load training data
    print("\nLoading and preprocessing training data...")
    X_train, y_train, emotions = load_all_images(args.data_dir, split='train')
    print(f"Training samples: {len(X_train)}")
    
    print("Loading and preprocessing test data...")
    X_test, y_test, _ = load_all_images(args.data_dir, split='test')
    print(f"Test samples: {len(X_test)}")
    
    print(f"Emotions: {emotions}")
    print(f"Number of classes: {len(emotions)}")
    
    # Create label encodings
    emotion_to_idx = {emotion: idx for idx, emotion in enumerate(emotions)}
    y_train_idx = torch.tensor([emotion_to_idx[label] for label in y_train])
    y_test_idx = torch.tensor([emotion_to_idx[label] for label in y_test])
    
    # Create datasets and loaders
    train_dataset = PreloadedDataset(X_train, y_train_idx)
    test_dataset = PreloadedDataset(X_test, y_test_idx)
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    
    # Create model
    print("\nCreating model...")
    model = SimpleCNN(num_classes=len(emotions)).to(device)
    
    print("Model created successfully")
    
    # Setup training
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)
    
    # Training loop
    print("\nStarting training...\n")
    best_accuracy = 0
    patience_counter = 0
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    os.makedirs('models/saved_models', exist_ok=True)
    os.makedirs('models/logs', exist_ok=True)
    
    history = {
        'train_loss': [],
        'train_accuracy': [],
        'test_loss': [],
        'test_accuracy': []
    }
    
    for epoch in range(args.epochs):
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)
        
        history['train_loss'].append(train_loss)
        history['train_accuracy'].append(train_acc)
        history['test_loss'].append(test_loss)
        history['test_accuracy'].append(test_acc)
        
        scheduler.step(test_acc)
        
        print(f"\nEpoch {epoch+1}/{args.epochs}")
        print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
        print(f"  Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.4f}")
        
        # Save best model
        if test_acc > best_accuracy:
            best_accuracy = test_acc
            patience_counter = 0
            model_path = f'models/saved_models/best_model_{timestamp}.pt'
            torch.save(model.state_dict(), model_path)
            print(f"  -> Best model saved with accuracy {test_acc:.4f}")
        else:
            patience_counter += 1
            if patience_counter >= 10:
                print(f"\nEarly stopping at epoch {epoch+1}")
                break
    
    print(f"\n\nFinal test accuracy: {history['test_accuracy'][-1]:.4f}")
    
    # Save class indices
    class_indices = {str(idx): emotion for emotion, idx in emotion_to_idx.items()}
    with open('class_indices.json', 'w') as f:
        json.dump(class_indices, f, indent=2)
    print("Saved class indices to class_indices.json")
    
    # Save training history
    history_path = f'models/logs/training_history_{timestamp}.json'
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)
    print(f"Saved training history to {history_path}")
    
    print("\n" + "="*60)
    print("TRAINING COMPLETED")
    print("="*60)
    print(f"Best model accuracy: {best_accuracy*100:.2f}%")
    print(f"Final test accuracy: {history['test_accuracy'][-1]*100:.2f}%")
    print(f"Model saved: models/saved_models/best_model_{timestamp}.pt")
    print("="*60)


if __name__ == '__main__':
    main()
