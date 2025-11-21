// Webcam JavaScript

let stream = null;
let isCapturing = false;
const video = document.getElementById('webcam');
const canvas = document.getElementById('canvas');
const videoOverlay = document.getElementById('videoOverlay');
const startBtn = document.getElementById('startBtn');
const stopBtn = document.getElementById('stopBtn');
const captureBtn = document.getElementById('captureBtn');

// Start webcam
async function startWebcam() {
    try {
        stream = await navigator.mediaDevices.getUserMedia({ 
            video: { 
                width: 640, 
                height: 480 
            } 
        });
        
        video.srcObject = stream;
        videoOverlay.style.display = 'none';
        startBtn.style.display = 'none';
        stopBtn.style.display = 'inline-flex';
        captureBtn.style.display = 'inline-flex';
        
        // Start continuous capture
        startContinuousCapture();
    } catch (error) {
        alert('Error accessing webcam: ' + error.message);
    }
}

// Stop webcam
function stopWebcam() {
    if (stream) {
        stream.getTracks().forEach(track => track.stop());
        video.srcObject = null;
        videoOverlay.style.display = 'flex';
        startBtn.style.display = 'inline-flex';
        stopBtn.style.display = 'none';
        captureBtn.style.display = 'none';
        isCapturing = false;
    }
}

// Capture and analyze
async function captureAndAnalyze() {
    const ctx = canvas.getContext('2d');
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    ctx.drawImage(video, 0, 0);
    
    // Convert to blob
    canvas.toBlob(async (blob) => {
        const formData = new FormData();
        formData.append('image', blob, 'webcam.jpg');
        
        try {
            const response = await fetch('/api/predict', {
                method: 'POST',
                body: formData
            });
            
            const data = await response.json();
            
            if (!data.error) {
                updateLiveEmotion(data);
                addToHistory(data);
            }
        } catch (error) {
            console.error('Error:', error);
        }
    }, 'image/jpeg');
}

// Start continuous capture
function startContinuousCapture() {
    isCapturing = true;
    
    async function capture() {
        if (!isCapturing) return;
        
        // Capture every 2 seconds
        await captureAndAnalyze();
        setTimeout(capture, 2000);
    }
    
    capture();
}

// Update live emotion display
function updateLiveEmotion(data) {
    const liveEmoji = document.querySelector('.live-emoji');
    const liveEmotionName = document.getElementById('liveEmotionName');
    const confidenceValue = document.getElementById('confidenceValue');
    const confidenceCircle = document.getElementById('confidenceCircle');
    
    liveEmoji.textContent = data.emoji;
    liveEmotionName.textContent = data.emotion.toUpperCase();
    liveEmotionName.style.color = data.color;
    
    const percent = (data.confidence * 100).toFixed(0);
    confidenceValue.textContent = percent + '%';
    
    // Update circle
    const circumference = 2 * Math.PI * 45;
    const offset = circumference - (percent / 100) * circumference;
    confidenceCircle.style.strokeDasharray = circumference;
    confidenceCircle.style.strokeDashoffset = offset;
    confidenceCircle.style.stroke = data.color;
}

// Add to history
function addToHistory(data) {
    const historyList = document.getElementById('historyList');
    
    // Remove empty message
    const emptyMessage = historyList.querySelector('.empty-history');
    if (emptyMessage) {
        emptyMessage.remove();
    }
    
    const historyItem = document.createElement('div');
    historyItem.className = 'history-item';
    historyItem.style.borderLeft = `4px solid ${data.color}`;
    historyItem.innerHTML = `
        <div style="display: flex; align-items: center; gap: 1rem; padding: 1rem; background: rgba(15, 52, 96, 0.5); border-radius: 8px; margin-bottom: 0.5rem;">
            <span style="font-size: 2rem;">${data.emoji}</span>
            <div style="flex: 1;">
                <strong style="color: ${data.color}; text-transform: capitalize;">${data.emotion}</strong>
                <div style="font-size: 0.8rem; color: #b8c6db;">${(data.confidence * 100).toFixed(1)}% confidence</div>
            </div>
            <span style="font-size: 0.8rem; color: #888;">${new Date().toLocaleTimeString()}</span>
        </div>
    `;
    
    historyList.insertBefore(historyItem, historyList.firstChild);
    
    // Keep only last 10 items
    while (historyList.children.length > 10) {
        historyList.removeChild(historyList.lastChild);
    }
}

// Add CSS for confidence circle
const style = document.createElement('style');
style.textContent = `
    .live-confidence {
        margin-top: 2rem;
    }
    
    .confidence-circle {
        position: relative;
        width: 150px;
        height: 150px;
        margin: 0 auto;
    }
    
    .confidence-circle svg {
        transform: rotate(-90deg);
    }
    
    .circle-bg {
        fill: none;
        stroke: rgba(255, 255, 255, 0.1);
        stroke-width: 8;
    }
    
    .circle-fill {
        fill: none;
        stroke: #6c5ce7;
        stroke-width: 8;
        stroke-linecap: round;
        transition: stroke-dashoffset 0.5s ease, stroke 0.5s ease;
    }
    
    .circle-text {
        position: absolute;
        top: 50%;
        left: 50%;
        transform: translate(-50%, -50%);
        font-size: 1.5rem;
        font-weight: bold;
    }
`;
document.head.appendChild(style);
