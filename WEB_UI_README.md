# 🎭 Facial Expression Recognition - Web UI

## ✨ NEW: Beautiful Web Interface!

Your project now includes a **stunning web-based UI** with amazing animations and interactive features!

## 🚀 Quick Start

### 1. Install Web Dependencies

```cmd
pip install flask flask-cors
```

Or install all dependencies:

```cmd
pip install -r requirements.txt
```

### 2. Train Your Model (if not done yet)

```cmd
python src\train.py --epochs 50
```

### 3. Launch the Web App

```cmd
python app.py
```

Then open your browser and go to:
**http://localhost:5000**

## 🌟 Features

### 🏠 Home Page
- **Drag & Drop Upload**: Simply drag images or click to browse
- **Instant Analysis**: Get emotion predictions in seconds
- **Beautiful Animations**: Smooth transitions and effects
- **Detailed Results**: See all emotion probabilities with visual bars

### 🎥 Webcam Detection
- **Real-time Analysis**: Live emotion detection from your webcam
- **Continuous Monitoring**: Auto-capture every 2 seconds
- **Confidence Circle**: Animated circular progress indicator
- **Detection History**: See your last 10 emotion detections

### 📸 Gallery Mode
- **Batch Processing**: Upload multiple images at once
- **Grid View**: Beautiful gallery layout
- **Individual Results**: Click any image for detailed analysis
- **Modal Details**: Interactive popup with full probabilities

### ℹ️ About Page
- **Project Information**: Learn about the technology
- **Model Details**: Understand how it works
- **Features Overview**: All capabilities explained

## 🎨 UI Features

### Amazing Animations
- ✨ Floating emoji background
- 🌊 Gradient shifting effects
- 💫 Glitch text effects
- 🔄 Rotating emotion icons
- 📊 Animated progress bars
- 🎯 Pulse effects on badges
- ⭐ Card hover transformations

### Interactive Elements
- 🖱️ Smooth drag & drop
- 🎬 Loading animations
- 📱 Responsive design
- 🎭 Color-coded emotions
- 📈 Real-time updates
- 🔔 Visual feedback

### Emotion Color Scheme
- 😠 Angry: Red (#ff4444)
- 🤢 Disgust: Green (#44ff44)
- 😨 Fear: Purple (#8844ff)
- 😊 Happy: Orange (#ffaa00)
- 😢 Sad: Blue (#4488ff)
- 😮 Surprise: Pink (#ff44ff)
- 😐 Neutral: Gray (#888888)

## 📱 Pages Overview

### 1. Home (/)
Main upload and analysis page with drag & drop interface.

**Features:**
- File upload zone
- Image preview
- Emotion analysis button
- Detailed results display
- All emotion probabilities

### 2. Webcam (/webcam)
Real-time emotion detection using your webcam.

**Features:**
- Start/Stop camera controls
- Live emotion display
- Circular confidence indicator
- Detection history timeline
- Auto-capture mode

### 3. Gallery (/gallery)
Batch analysis for multiple images.

**Features:**
- Multi-file selection
- Grid layout
- Individual results overlay
- Click for detailed modal
- Batch processing

### 4. About (/about)
Information about the project and technology.

**Features:**
- Technology stack
- Model architecture
- Performance details
- Future enhancements

## 🎯 How to Use

### Analyze Single Image

1. Go to **Home** page
2. Drag & drop an image or click "Browse Files"
3. Click "Analyze Emotion"
4. View results with confidence scores
5. See all emotion probabilities

### Real-time Webcam

1. Go to **Webcam** page
2. Click "Start Camera" (allow camera access)
3. Watch live emotion detection
4. See detection history
5. Click "Capture & Analyze" for manual capture

### Batch Gallery

1. Go to **Gallery** page
2. Click "Select Multiple Images"
3. Choose multiple images
4. Wait for automatic analysis
5. Click any image for detailed results

## 🛠️ Technology Stack

### Backend
- **Flask**: Web framework
- **TensorFlow/Keras**: Deep learning
- **OpenCV**: Image processing
- **NumPy**: Numerical operations

### Frontend
- **HTML5**: Structure
- **CSS3**: Styling with animations
- **JavaScript**: Interactivity
- **Font Awesome**: Icons

## 🎨 Customization

### Change Colors

Edit `static/css/style.css`:

```css
:root {
    --primary-color: #6c5ce7;
    --secondary-color: #00b894;
    --danger-color: #ff4444;
}
```

### Adjust Animations

Modify animation speeds in CSS:

```css
animation: float 20s infinite;  /* Change 20s to your preference */
```

### Add New Features

1. **Backend**: Add routes in `app.py`
2. **Frontend**: Create new HTML templates
3. **JavaScript**: Add functionality in `static/js/`

## 📊 API Endpoints

### GET /
Home page

### GET /webcam
Webcam page

### GET /gallery
Gallery page

### GET /about
About page

### GET /api/status
Check model status
```json
{
  "model_loaded": true,
  "emotions": ["angry", "disgust", ...],
  "emojis": {"angry": "😠", ...}
}
```

### POST /api/predict
Predict emotion from uploaded image

**Request:**
```
Form data with 'image' file
```

**Response:**
```json
{
  "emotion": "happy",
  "confidence": 0.95,
  "emoji": "😊",
  "color": "#ffaa00",
  "all_probabilities": {
    "happy": 0.95,
    "neutral": 0.03,
    ...
  }
}
```

### POST /api/predict-base64
Predict from base64 encoded image (for webcam)

## 🐛 Troubleshooting

### Port Already in Use
Change port in `app.py`:
```python
app.run(debug=True, host='0.0.0.0', port=5001)
```

### Model Not Loading
1. Check if model exists in `models/saved_models/`
2. Train a model first: `python src/train.py`
3. Verify model file has `.h5` extension

### Webcam Not Working
1. Grant camera permissions in browser
2. Use HTTPS if required by browser
3. Check if camera is already in use

### Slow Performance
1. Reduce image size in preprocessing
2. Use grayscale instead of RGB
3. Reduce batch size during training

## 📱 Mobile Responsive

The UI is fully responsive and works on:
- 📱 Mobile phones
- 📱 Tablets
- 💻 Laptops
- 🖥️ Desktop computers

## 🚀 Deployment Options

### Local Network
```cmd
python app.py
```
Access from any device on your network at `http://YOUR_IP:5000`

### Cloud Deployment
- **Heroku**: Easy deployment
- **AWS**: EC2 or Elastic Beanstalk
- **Google Cloud**: App Engine
- **Azure**: App Service

### Docker
Create `Dockerfile` and deploy as container.

## 🎉 Enjoy!

Your facial expression recognition project now has a **stunning, professional web interface** with:

- ✨ Beautiful animations
- 🎨 Modern design
- 📱 Responsive layout
- 🚀 Real-time detection
- 📸 Batch processing
- 🎭 Interactive features

Perfect for your group project presentation! 🎓

---

**Built with ❤️ using Flask, TensorFlow, and Modern Web Technologies**
