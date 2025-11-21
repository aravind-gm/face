"""
Flask Web App using Pre-trained Hugging Face Model
This version uses a pre-trained model for accurate predictions
"""

from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import os
import numpy as np
import cv2
import base64
from pathlib import Path
from datetime import datetime
from werkzeug.utils import secure_filename

# Import our model wrapper
import sys
sys.path.append('src')
from pretrained_model import FacialExpressionModel

app = Flask(__name__)
CORS(app)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024
app.config['SECRET_KEY'] = 'your-secret-key-here'

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Global model
model = None
model_loaded = False

# Emotion emojis and colors
EMOTION_EMOJIS = {
    'angry': '😠',
    'disgust': '🤢',
    'fear': '😨',
    'happy': '😊',
    'sad': '😢',
    'surprise': '😮',
    'neutral': '😐'
}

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
    """Load the model"""
    global model, model_loaded
    
    if model_loaded:
        return True
    
    try:
        # Try to load Hugging Face model first
        model = FacialExpressionModel(model_name="trpakov/vit-face-expression")
        model_loaded = True
        print("✓ Model loaded successfully!")
        return True
    except Exception as e:
        print(f"Error loading model: {e}")
        print("Installing transformers... Run: pip install transformers")
        return False

def predict_emotion(img):
    """Predict emotion from image"""
    if model is None:
        return None
    
    try:
        result = model.predict(img)
        emotion = result['emotion']
        
        return {
            'emotion': emotion,
            'confidence': result['confidence'],
            'emoji': EMOTION_EMOJIS.get(emotion, '😐'),
            'color': EMOTION_COLORS.get(emotion, '#888888'),
            'all_probabilities': result['all_probabilities'],
            'timestamp': datetime.now().isoformat()
        }
    except Exception as e:
        print(f"Prediction error: {e}")
        return None

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/status')
def status():
    if not model_loaded:
        load_model_if_needed()
    
    emotions = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
    
    return jsonify({
        'model_loaded': model_loaded,
        'emotions': emotions,
        'emojis': EMOTION_EMOJIS
    })

@app.route('/api/predict', methods=['POST'])
def predict():
    if not model_loaded:
        if not load_model_if_needed():
            return jsonify({'error': 'Model not loaded'}), 500
    
    if 'image' not in request.files:
        return jsonify({'error': 'No image provided'}), 400
    
    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'No image selected'}), 400
    
    try:
        img_bytes = file.read()
        nparr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            return jsonify({'error': 'Invalid image format'}), 400
        
        result = predict_emotion(img)
        
        if result is None:
            return jsonify({'error': 'Prediction failed'}), 500
        
        return jsonify(result)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/predict-base64', methods=['POST'])
def predict_base64():
    if not model_loaded:
        if not load_model_if_needed():
            return jsonify({'error': 'Model not loaded'}), 500
    
    data = request.get_json()
    if not data or 'image' not in data:
        return jsonify({'error': 'No image data provided'}), 400
    
    try:
        img_data = data['image'].split(',')[1] if ',' in data['image'] else data['image']
        img_bytes = base64.b64decode(img_data)
        nparr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            return jsonify({'error': 'Invalid image data'}), 400
        
        result = predict_emotion(img)
        
        if result is None:
            return jsonify({'error': 'Prediction failed'}), 500
        
        return jsonify(result)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/gallery')
def gallery():
    return render_template('gallery.html')

@app.route('/webcam')
def webcam():
    return render_template('webcam.html')

@app.route('/about')
def about():
    return render_template('about.html')

if __name__ == '__main__':
    print("="*60)
    print("🎭 FACIAL EXPRESSION RECOGNITION - WEB APP")
    print("="*60)
    print("\nLoading model...")
    
    if load_model_if_needed():
        print("✓ Model ready!")
        print("✓ Using pre-trained Hugging Face model")
        print("✓ Emotions: angry, disgust, fear, happy, neutral, sad, surprise")
    else:
        print("⚠ Install transformers: pip install transformers")
    
    print("\n" + "="*60)
    print("🚀 Starting web server...")
    print("="*60)
    print("\n📱 Open: http://localhost:5000")
    print("="*60)
    
    port = int(os.environ.get('PORT', 5000))
    app.run(debug=False, host='0.0.0.0', port=port)
