"""
Model Architecture for Facial Expression Recognition
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, applications
from tensorflow.keras.regularizers import l2

def create_simple_cnn(input_shape=(48, 48, 1), num_classes=7):
    """
    Simple CNN model for facial expression recognition
    
    Args:
        input_shape: Input image shape (height, width, channels)
        num_classes: Number of emotion classes
    
    Returns:
        Compiled Keras model
    """
    model = models.Sequential([
        # First convolutional block
        layers.Conv2D(32, (3, 3), activation='relu', padding='same', input_shape=input_shape),
        layers.BatchNormalization(),
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Second convolutional block
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Third convolutional block
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Fourth convolutional block
        layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Fully connected layers
        layers.Flatten(),
        layers.Dense(512, activation='relu', kernel_regularizer=l2(0.001)),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(256, activation='relu', kernel_regularizer=l2(0.001)),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        
        # Output layer
        layers.Dense(num_classes, activation='softmax')
    ])
    
    return model


def create_resnet_model(input_shape=(224, 224, 3), num_classes=7, trainable_layers=50):
    """
    ResNet50 transfer learning model
    
    Args:
        input_shape: Input image shape (height, width, channels)
        num_classes: Number of emotion classes
        trainable_layers: Number of layers to make trainable from the end
    
    Returns:
        Compiled Keras model
    """
    # Load pre-trained ResNet50
    base_model = applications.ResNet50(
        weights='imagenet',
        include_top=False,
        input_shape=input_shape
    )
    
    # Freeze base layers
    for layer in base_model.layers[:-trainable_layers]:
        layer.trainable = False
    
    # Add custom head
    inputs = keras.Input(shape=input_shape)
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(512, activation='relu', kernel_regularizer=l2(0.001))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(256, activation='relu', kernel_regularizer=l2(0.001))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    
    model = keras.Model(inputs, outputs)
    
    return model


def create_efficientnet_model(input_shape=(224, 224, 3), num_classes=7, trainable_layers=50):
    """
    EfficientNetB0 transfer learning model
    
    Args:
        input_shape: Input image shape (height, width, channels)
        num_classes: Number of emotion classes
        trainable_layers: Number of layers to make trainable from the end
    
    Returns:
        Compiled Keras model
    """
    # Load pre-trained EfficientNetB0
    base_model = applications.EfficientNetB0(
        weights='imagenet',
        include_top=False,
        input_shape=input_shape
    )
    
    # Freeze base layers
    for layer in base_model.layers[:-trainable_layers]:
        layer.trainable = False
    
    # Add custom head
    inputs = keras.Input(shape=input_shape)
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(512, activation='relu', kernel_regularizer=l2(0.001))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(256, activation='relu', kernel_regularizer=l2(0.001))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    
    model = keras.Model(inputs, outputs)
    
    return model


def create_vgg_model(input_shape=(224, 224, 3), num_classes=7, trainable_layers=5):
    """
    VGG16 transfer learning model
    
    Args:
        input_shape: Input image shape (height, width, channels)
        num_classes: Number of emotion classes
        trainable_layers: Number of layers to make trainable from the end
    
    Returns:
        Compiled Keras model
    """
    # Load pre-trained VGG16
    base_model = applications.VGG16(
        weights='imagenet',
        include_top=False,
        input_shape=input_shape
    )
    
    # Freeze base layers
    for layer in base_model.layers[:-trainable_layers]:
        layer.trainable = False
    
    # Add custom head
    inputs = keras.Input(shape=input_shape)
    x = base_model(inputs, training=False)
    x = layers.Flatten()(x)
    x = layers.Dense(512, activation='relu', kernel_regularizer=l2(0.001))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(256, activation='relu', kernel_regularizer=l2(0.001))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    
    model = keras.Model(inputs, outputs)
    
    return model


def get_model(model_name='simple_cnn', input_shape=(48, 48, 1), num_classes=7):
    """
    Factory function to create different model architectures
    
    Args:
        model_name: Name of the model architecture
        input_shape: Input image shape
        num_classes: Number of emotion classes
    
    Returns:
        Compiled Keras model
    """
    if model_name == 'simple_cnn':
        return create_simple_cnn(input_shape, num_classes)
    elif model_name == 'resnet':
        return create_resnet_model(input_shape, num_classes)
    elif model_name == 'efficientnet':
        return create_efficientnet_model(input_shape, num_classes)
    elif model_name == 'vgg':
        return create_vgg_model(input_shape, num_classes)
    else:
        raise ValueError(f"Unknown model name: {model_name}")


if __name__ == '__main__':
    # Test model creation
    print("Testing Simple CNN model...")
    model = create_simple_cnn()
    model.summary()
    print(f"\nTotal parameters: {model.count_params():,}")
