// Main JavaScript for Facial Expression Recognition

const uploadZone = document.getElementById('uploadZone');
const fileInput = document.getElementById('fileInput');
const previewContainer = document.getElementById('previewContainer');
const previewImage = document.getElementById('previewImage');
const analyzeBtn = document.getElementById('analyzeBtn');
const resultsCard = document.getElementById('resultsCard');
const loadingOverlay = document.getElementById('loadingOverlay');

// Emotion colors
const emotionColors = {
    'angry': '#ff4444',
    'disgust': '#44ff44',
    'fear': '#8844ff',
    'happy': '#ffaa00',
    'sad': '#4488ff',
    'surprise': '#ff44ff',
    'neutral': '#888888'
};

// Drag and drop
uploadZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    uploadZone.style.borderColor = '#00b894';
    uploadZone.style.transform = 'scale(1.02)';
});

uploadZone.addEventListener('dragleave', () => {
    uploadZone.style.borderColor = '#6c5ce7';
    uploadZone.style.transform = 'scale(1)';
});

uploadZone.addEventListener('drop', (e) => {
    e.preventDefault();
    uploadZone.style.borderColor = '#6c5ce7';
    uploadZone.style.transform = 'scale(1)';
    
    const file = e.dataTransfer.files[0];
    if (file && file.type.startsWith('image/')) {
        handleImageSelect(file);
    }
});

// File input change
fileInput.addEventListener('change', (e) => {
    const file = e.target.files[0];
    if (file) {
        handleImageSelect(file);
    }
});

// Handle image selection
function handleImageSelect(file) {
    const reader = new FileReader();
    
    reader.onload = (e) => {
        previewImage.src = e.target.result;
        uploadZone.style.display = 'none';
        previewContainer.style.display = 'block';
        analyzeBtn.style.display = 'inline-flex';
        resultsCard.style.display = 'none';
    };
    
    reader.readAsDataURL(file);
}

// Clear preview
function clearPreview() {
    uploadZone.style.display = 'block';
    previewContainer.style.display = 'none';
    analyzeBtn.style.display = 'none';
    resultsCard.style.display = 'none';
    fileInput.value = '';
}

// Analyze image
async function analyzeImage() {
    const file = fileInput.files[0];
    if (!file) return;
    
    // Show loading
    loadingOverlay.classList.add('active');
    
    const formData = new FormData();
    formData.append('image', file);
    
    try {
        const response = await fetch('/api/predict', {
            method: 'POST',
            body: formData
        });
        
        const data = await response.json();
        
        if (data.error) {
            alert('Error: ' + data.error);
            return;
        }
        
        displayResults(data);
    } catch (error) {
        alert('Error analyzing image: ' + error.message);
    } finally {
        loadingOverlay.classList.remove('active');
    }
}

// Display results
function displayResults(data) {
    // Show results card
    resultsCard.style.display = 'block';
    
    // Scroll to results
    resultsCard.scrollIntoView({ behavior: 'smooth', block: 'center' });
    
    // Update main emotion
    document.getElementById('emotionEmoji').textContent = data.emoji;
    document.getElementById('emotionEmoji').style.color = data.color;
    document.getElementById('emotionName').textContent = data.emotion.toUpperCase();
    document.getElementById('emotionName').style.color = data.color;
    
    // Update confidence
    const confidencePercent = (data.confidence * 100).toFixed(1);
    document.getElementById('confidenceFill').style.width = confidencePercent + '%';
    document.getElementById('confidenceFill').style.background = `linear-gradient(90deg, ${data.color}, ${data.color}aa)`;
    document.getElementById('confidenceText').textContent = `Confidence: ${confidencePercent}%`;
    
    // Update all emotions
    const emotionBars = document.getElementById('emotionBars');
    emotionBars.innerHTML = '';
    
    // Sort probabilities
    const sorted = Object.entries(data.all_probabilities)
        .sort((a, b) => b[1] - a[1]);
    
    sorted.forEach(([emotion, probability]) => {
        const percent = (probability * 100).toFixed(1);
        const color = emotionColors[emotion] || '#888888';
        
        const barItem = document.createElement('div');
        barItem.className = 'emotion-bar-item';
        barItem.innerHTML = `
            <div class="emotion-bar-label" style="color: ${color}">${emotion}</div>
            <div class="emotion-bar-track">
                <div class="emotion-bar-fill" style="width: ${percent}%; background: ${color}"></div>
            </div>
            <div class="emotion-bar-value">${percent}%</div>
        `;
        
        emotionBars.appendChild(barItem);
    });
}

// Check model status on load
async function checkModelStatus() {
    try {
        const response = await fetch('/api/status');
        const data = await response.json();
        
        if (!data.model_loaded) {
            console.warn('Model not loaded. Please train a model first.');
        }
    } catch (error) {
        console.error('Error checking model status:', error);
    }
}

// Initialize
checkModelStatus();
