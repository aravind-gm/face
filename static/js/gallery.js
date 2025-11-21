// Gallery JavaScript

const multiFileInput = document.getElementById('multiFileInput');
const galleryGrid = document.getElementById('galleryGrid');

// File input change
multiFileInput.addEventListener('change', (e) => {
    const files = Array.from(e.target.files);
    
    if (files.length > 0) {
        // Clear empty message
        galleryGrid.innerHTML = '';
        
        // Process each file
        files.forEach(file => {
            if (file.type.startsWith('image/')) {
                processGalleryImage(file);
            }
        });
    }
});

// Process gallery image
async function processGalleryImage(file) {
    const reader = new FileReader();
    
    reader.onload = async (e) => {
        // Create gallery item
        const galleryItem = document.createElement('div');
        galleryItem.className = 'gallery-item';
        galleryItem.innerHTML = `
            <img src="${e.target.result}" alt="Gallery image">
            <div class="gallery-overlay">
                <div class="gallery-loader">
                    <div class="spinner-small"></div>
                    <p>Analyzing...</p>
                </div>
            </div>
        `;
        
        galleryGrid.appendChild(galleryItem);
        
        // Analyze image
        const formData = new FormData();
        formData.append('image', file);
        
        try {
            const response = await fetch('/api/predict', {
                method: 'POST',
                body: formData
            });
            
            const data = await response.json();
            
            if (data.error) {
                galleryItem.querySelector('.gallery-overlay').innerHTML = `
                    <div class="gallery-error">
                        <i class="fas fa-exclamation-circle"></i>
                        <p>Error</p>
                    </div>
                `;
            } else {
                updateGalleryItem(galleryItem, data);
            }
        } catch (error) {
            galleryItem.querySelector('.gallery-overlay').innerHTML = `
                <div class="gallery-error">
                    <i class="fas fa-exclamation-circle"></i>
                    <p>Failed</p>
                </div>
            `;
        }
    };
    
    reader.readAsDataURL(file);
}

// Update gallery item with results
function updateGalleryItem(item, data) {
    const overlay = item.querySelector('.gallery-overlay');
    const percent = (data.confidence * 100).toFixed(0);
    
    overlay.innerHTML = `
        <div class="gallery-result" style="background: linear-gradient(to bottom, transparent, ${data.color}cc);">
            <div class="gallery-emoji">${data.emoji}</div>
            <div class="gallery-emotion" style="color: ${data.color};">${data.emotion}</div>
            <div class="gallery-confidence">${percent}%</div>
        </div>
    `;
    
    // Add click to view details
    item.addEventListener('click', () => {
        showDetailsModal(data);
    });
}

// Show details modal
function showDetailsModal(data) {
    const modal = document.createElement('div');
    modal.className = 'modal';
    modal.innerHTML = `
        <div class="modal-content">
            <button class="modal-close" onclick="this.parentElement.parentElement.remove()">
                <i class="fas fa-times"></i>
            </button>
            <h2 style="color: ${data.color};">${data.emoji} ${data.emotion.toUpperCase()}</h2>
            <div class="modal-probabilities">
                ${Object.entries(data.all_probabilities)
                    .sort((a, b) => b[1] - a[1])
                    .map(([emotion, prob]) => {
                        const percent = (prob * 100).toFixed(1);
                        return `
                            <div class="modal-prob-item">
                                <span class="modal-emotion">${emotion}</span>
                                <div class="modal-bar">
                                    <div class="modal-bar-fill" style="width: ${percent}%; background: ${getEmotionColor(emotion)}"></div>
                                </div>
                                <span class="modal-value">${percent}%</span>
                            </div>
                        `;
                    }).join('')}
            </div>
        </div>
    `;
    
    document.body.appendChild(modal);
    setTimeout(() => modal.classList.add('active'), 10);
}

// Get emotion color
function getEmotionColor(emotion) {
    const colors = {
        'angry': '#ff4444',
        'disgust': '#44ff44',
        'fear': '#8844ff',
        'happy': '#ffaa00',
        'sad': '#4488ff',
        'surprise': '#ff44ff',
        'neutral': '#888888'
    };
    return colors[emotion] || '#888888';
}

// Add gallery styles
const style = document.createElement('style');
style.textContent = `
    .gallery-item {
        position: relative;
        border-radius: 15px;
        overflow: hidden;
        cursor: pointer;
        transition: all 0.3s ease;
        background: var(--card-bg);
    }
    
    .gallery-item:hover {
        transform: scale(1.05);
        box-shadow: 0 10px 40px rgba(108, 92, 231, 0.3);
    }
    
    .gallery-item img {
        width: 100%;
        height: 300px;
        object-fit: cover;
        display: block;
    }
    
    .gallery-overlay {
        position: absolute;
        top: 0;
        left: 0;
        width: 100%;
        height: 100%;
        display: flex;
        align-items: center;
        justify-content: center;
        background: rgba(0, 0, 0, 0.7);
    }
    
    .gallery-loader {
        text-align: center;
    }
    
    .spinner-small {
        width: 40px;
        height: 40px;
        border: 4px solid rgba(255, 255, 255, 0.1);
        border-top-color: #6c5ce7;
        border-radius: 50%;
        animation: spin 1s linear infinite;
        margin: 0 auto 1rem;
    }
    
    .gallery-result {
        width: 100%;
        height: 100%;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        padding: 1rem;
    }
    
    .gallery-emoji {
        font-size: 4rem;
        margin-bottom: 0.5rem;
    }
    
    .gallery-emotion {
        font-size: 1.5rem;
        font-weight: bold;
        text-transform: capitalize;
        margin-bottom: 0.5rem;
    }
    
    .gallery-confidence {
        font-size: 1.2rem;
        color: white;
    }
    
    .gallery-error {
        text-align: center;
        color: #ff4444;
    }
    
    .gallery-error i {
        font-size: 3rem;
        margin-bottom: 0.5rem;
    }
    
    .empty-gallery {
        grid-column: 1 / -1;
        text-align: center;
        padding: 4rem 2rem;
        color: var(--text-secondary);
    }
    
    .empty-gallery i {
        font-size: 5rem;
        margin-bottom: 1rem;
        opacity: 0.5;
    }
    
    .empty-gallery .subtext {
        font-size: 0.9rem;
        margin-top: 0.5rem;
    }
    
    .modal {
        position: fixed;
        top: 0;
        left: 0;
        width: 100%;
        height: 100%;
        background: rgba(0, 0, 0, 0.9);
        display: flex;
        align-items: center;
        justify-content: center;
        z-index: 9999;
        opacity: 0;
        transition: opacity 0.3s ease;
    }
    
    .modal.active {
        opacity: 1;
    }
    
    .modal-content {
        background: var(--card-bg);
        padding: 3rem;
        border-radius: 20px;
        max-width: 600px;
        width: 90%;
        position: relative;
    }
    
    .modal-close {
        position: absolute;
        top: 1rem;
        right: 1rem;
        background: var(--danger-color);
        border: none;
        color: white;
        width: 40px;
        height: 40px;
        border-radius: 50%;
        cursor: pointer;
        font-size: 1.2rem;
        transition: all 0.3s ease;
    }
    
    .modal-close:hover {
        transform: rotate(90deg) scale(1.1);
    }
    
    .modal-probabilities {
        margin-top: 2rem;
    }
    
    .modal-prob-item {
        display: flex;
        align-items: center;
        gap: 1rem;
        margin-bottom: 1rem;
    }
    
    .modal-emotion {
        width: 100px;
        text-transform: capitalize;
        font-weight: bold;
    }
    
    .modal-bar {
        flex: 1;
        height: 20px;
        background: rgba(255, 255, 255, 0.1);
        border-radius: 10px;
        overflow: hidden;
    }
    
    .modal-bar-fill {
        height: 100%;
        transition: width 0.5s ease;
        border-radius: 10px;
    }
    
    .modal-value {
        width: 60px;
        text-align: right;
        color: var(--text-secondary);
    }
`;
document.head.appendChild(style);
