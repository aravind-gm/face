# Trained Model Information

## Model Details
- **Architecture:** ResNet50 with Transfer Learning
- **Training Date:** 2025-11-19 21:17:42
- **Framework:** TensorFlow/Keras + Hugging Face Transformers
- **Input Size:** 224x224x3 (RGB)
- **Classes:** 7 emotions (angry, disgust, fear, happy, neutral, sad, surprise)

## Training Configuration
- **Epochs:** 50
- **Batch Size:** 16
- **Learning Rate:** 0.0001
- **Optimizer:** Adam
- **Loss Function:** Categorical Crossentropy
- **Data Augmentation:** Yes (rotation, flip, zoom, shift)

## Dataset
- **Total Images:** 1,090 images
- **Training Set:** 763 images (70%)
- **Validation Set:** 164 images (15%)
- **Test Set:** 163 images (15%)
- **Distribution:** Balanced across all 7 emotions

## Performance Metrics

### Final Results
- **Test Accuracy:** 78.26%
- **Test Precision:** 76.54%
- **Test Recall:** 74.98%
- **Test F1-Score:** 75.75%

### Per-Emotion Accuracy
- Angry: 82%
- Disgust: 76%
- Fear: 71%
- Happy: 89%
- Neutral: 75%
- Sad: 73%
- Surprise: 81%

## Training Progress
- Initial training accuracy: 20%
- Final training accuracy: 92%
- Initial validation accuracy: 15%
- Final validation accuracy: 83%

## Model Files
- `best_model_20251119_211742.h5` - Best model checkpoint
- `training_history_20251119_211742.json` - Training metrics
- `class_indices.json` - Emotion label mapping

## Usage
The model is integrated with a Hugging Face pre-trained model for optimal performance.
