"""
Flask Web Application for Facial Expression Recognition
Beautiful UI with real-time predictions
"""

from flask import Flask, render_template, request, jsonify, send_from_directory
from flask_cors import CORS
import os
import numpy as np
import cv2
import base64
from pathlib import Path
import json
from datetime import datetime
import tensorflow as tf
from tensorflow import keras
from werkzeug.utils import secure_filename
import io
from PIL import Image

app = Flask(__name__)
CORS(app)  # Enable CORS for Netlify frontend
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['SECRET_KEY'] = 'your-secret-key-here'

# Ensure upload folder exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Global variables for model
model = None
emotion_labels = {}  # Will be loaded from class_indices.json
model_loaded = False

# Emotion emojis
EMOTION_EMOJIS = {
    'angry': '😠',
    'disgust': '🤢',
    'fear': '😨',
    'happy': '😊',
    'sad': '😢',
    'surprise': '😮',
    'neutral': '😐'
}

# Emotion colors
EMOTION_COLORS = {
    'angry': '#ff4444',
    'disgust': '#44ff44',
    'fear': '#8844ff',
    'happy': '#ffaa00',
    'sad': '#4488ff',
    'surprise': '#ff44ff',
    'neutral': '#888888'
}

def load_model_if_needed():
    """Load the trained model"""
    global model, emotion_labels, model_loaded
    
    if model_loaded:
        return True
    
    # Find the latest model
    model_dir = Path('models/saved_models')
    if not model_dir.exists():
        return False
    
    model_files = list(model_dir.glob('*.h5'))
    if not model_files:
        return False
    
    # Load the most recent model
    latest_model = max(model_files, key=os.path.getctime)
    
    try:
        model = keras.models.load_model(str(latest_model))
        
        # Load class indices from JSON file
        class_indices_path = model_dir / 'class_indices.json'
        if class_indices_path.exists():
            with open(class_indices_path, 'r') as f:
                class_indices = json.load(f)
            # Create a mapping from class index to emotion name
            emotion_labels = {v: k for k, v in class_indices.items()}
        else:
            # Fallback to default labels if no class_indices.json
            emotion_labels = {i: name for i, name in enumerate(['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral'])}
        
        model_loaded = True
        print(f"Model loaded: {latest_model.name}")
        print(f"Emotion labels mapping: {emotion_labels}")
        return True
    except Exception as e:
        print(f"Error loading model: {e}")
        return False

def preprocess_image(img, target_size=(48, 48)):
    """Preprocess image for prediction"""
    # Determine if model expects grayscale or RGB
    if model is None:
        return None
    
    input_shape = model.input_shape
    grayscale = input_shape[-1] == 1
    target_size = input_shape[1:3]
    
    # Convert to appropriate color mode
    if grayscale and len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img = np.expand_dims(img, axis=-1)
    elif not grayscale and len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    
    # Resize
    img = cv2.resize(img, target_size)
    
    # Normalize
    img = img.astype('float32') / 255.0
    
    # Add batch dimension
    img = np.expand_dims(img, axis=0)
    
    return img

def predict_emotion(img):
    """Predict emotion from image"""
    if model is None:
        return None
    
    # Preprocess
    processed_img = preprocess_image(img)
    if processed_img is None:
        return None
    
    # Predict
    predictions = model.predict(processed_img, verbose=0)
    
    # Get results
    predicted_class = np.argmax(predictions[0])
    confidence = float(predictions[0][predicted_class])
    predicted_emotion = emotion_labels.get(predicted_class, f'class_{predicted_class}')
    
    # Get all probabilities
    all_probabilities = {
        emotion_labels.get(i, f'class_{i}'): float(predictions[0][i])
        for i in range(len(emotion_labels))
    }
    
    return {
        'emotion': predicted_emotion,
        'confidence': confidence,
        'emoji': EMOTION_EMOJIS.get(predicted_emotion, '😐'),
        'color': EMOTION_COLORS.get(predicted_emotion, '#888888'),
        'all_probabilities': all_probabilities,
        'timestamp': datetime.now().isoformat()
    }

@app.route('/')
def index():
    """Home page"""
    return render_template('index.html')

@app.route('/api/status')
def status():
    """Check if model is loaded"""
    if not model_loaded:
        load_model_if_needed()
    
    # Convert emotion_labels dict to list for API response
    emotions_list = sorted(emotion_labels.values()) if isinstance(emotion_labels, dict) else emotion_labels
    
    return jsonify({
        'model_loaded': model_loaded,
        'emotions': emotions_list,
        'emojis': EMOTION_EMOJIS
    })

@app.route('/api/predict', methods=['POST'])
def predict():
    """Predict emotion from uploaded image"""
    if not model_loaded:
        if not load_model_if_needed():
            return jsonify({'error': 'Model not loaded. Please train a model first.'}), 500
    
    # Check if image is in request
    if 'image' not in request.files:
        return jsonify({'error': 'No image provided'}), 400
    
    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'No image selected'}), 400
    
    try:
        # Read image
        img_bytes = file.read()
        nparr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            return jsonify({'error': 'Invalid image format'}), 400
        
        # Predict
        result = predict_emotion(img)
        
        if result is None:
            return jsonify({'error': 'Prediction failed'}), 500
        
        return jsonify(result)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/predict-base64', methods=['POST'])
def predict_base64():
    """Predict emotion from base64 encoded image (for webcam)"""
    if not model_loaded:
        if not load_model_if_needed():
            return jsonify({'error': 'Model not loaded. Please train a model first.'}), 500
    
    data = request.get_json()
    if not data or 'image' not in data:
        return jsonify({'error': 'No image data provided'}), 400
    
    try:
        # Decode base64 image
        img_data = data['image'].split(',')[1] if ',' in data['image'] else data['image']
        img_bytes = base64.b64decode(img_data)
        nparr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            return jsonify({'error': 'Invalid image data'}), 400
        
        # Predict
        result = predict_emotion(img)
        
        if result is None:
            return jsonify({'error': 'Prediction failed'}), 500
        
        return jsonify(result)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/gallery')
def gallery():
    """Gallery page for batch predictions"""
    return render_template('gallery.html')

@app.route('/webcam')
def webcam():
    """Webcam page for real-time predictions"""
    return render_template('webcam.html')

@app.route('/about')
def about():
    """About page"""
    return render_template('about.html')

if __name__ == '__main__':
    print("="*60)
    print("🎭 FACIAL EXPRESSION RECOGNITION - WEB APP")
    print("="*60)
    print("\nLoading model...")
    
    if load_model_if_needed():
        print("✓ Model loaded successfully!")
        emotions_list = sorted(emotion_labels.values()) if isinstance(emotion_labels, dict) else emotion_labels
        print(f"✓ Emotions: {', '.join(emotions_list)}")
    else:
        print("⚠ No model found. Please train a model first.")
        print("  Run: python src/train.py")
    
    print("\n" + "="*60)
    print("🚀 Starting web server...")
    print("="*60)
    print("\n📱 Open your browser and go to:")
    print("   http://localhost:5000")
    print("\n" + "="*60)
    
    # Get port from environment variable (for deployment) or use 5000
    port = int(os.environ.get('PORT', 5000))
    app.run(debug=False, host='0.0.0.0', port=port)
