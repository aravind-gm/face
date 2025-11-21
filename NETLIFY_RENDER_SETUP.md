# 🌐 CONNECTING NETLIFY FRONTEND TO RENDER BACKEND

## 📍 Your Deployment URLs:

### Backend (Render):
```
https://neuralvision-ai.onrender.com
```

### Frontend (Netlify):
```
https://your-site-name.netlify.app
```

---

## 🔧 STEP 1: Update Frontend API Endpoint

In your **Netlify deployed files**, find all API calls and update them:

### Find these lines in your JavaScript files:

```javascript
// ❌ OLD (local)
const API_URL = 'http://localhost:5000';

// ✅ NEW (production)
const API_URL = 'https://neuralvision-ai.onrender.com';
```

### Files to update:
- `static/js/main.js`
- `static/js/webcam.js`
- `static/js/gallery.js`

### Example update in `main.js`:

```javascript
// At the top of the file
const API_URL = 'https://neuralvision-ai.onrender.com';

// Then use it in fetch calls
fetch(`${API_URL}/api/predict`, {
    method: 'POST',
    body: formData
})
```

---

## 🔧 STEP 2: Fix Render Backend Routes

Your Render app is returning 404 because routes need to serve the frontend files.

### Option A: Separate Frontend & Backend (RECOMMENDED)

**Backend (Render)**: Only API routes
**Frontend (Netlify)**: Static HTML/CSS/JS files

This is the cleanest approach!

### Option B: Serve Frontend from Backend

If you want everything on Render, you need to serve static files.

---

## 🚀 RECOMMENDED SETUP:

### 1. **Netlify Frontend Structure:**

Deploy these folders to Netlify:
```
netlify-frontend/
├── index.html
├── webcam.html
├── gallery.html
├── about.html
├── css/
│   └── style.css
└── js/
    ├── main.js (updated API_URL)
    ├── webcam.js (updated API_URL)
    └── gallery.js (updated API_URL)
```

### 2. **Render Backend:**

Keep only API endpoints on Render:
```python
# app.py on Render
@app.route('/api/status')
@app.route('/api/predict')
@app.route('/api/predict-base64')
```

---

## 📝 STEP-BY-STEP GUIDE:

### ✅ Step 1: Copy Frontend Files for Netlify

1. Create a new folder: `netlify-frontend`
2. Copy these files:
   ```
   templates/*.html → netlify-frontend/
   static/css → netlify-frontend/css/
   static/js → netlify-frontend/js/
   ```

### ✅ Step 2: Update JavaScript API URLs

In `netlify-frontend/js/main.js`:
```javascript
// Change this line at the top
const API_URL = 'https://neuralvision-ai.onrender.com';
```

In `netlify-frontend/js/webcam.js`:
```javascript
const API_URL = 'https://neuralvision-ai.onrender.com';
```

In `netlify-frontend/js/gallery.js`:
```javascript
const API_URL = 'https://neuralvision-ai.onrender.com';
```

### ✅ Step 3: Update HTML File Paths

In all `.html` files, update paths from Flask template syntax to static paths:

```html
<!-- ❌ OLD Flask template paths -->
<link rel="stylesheet" href="{{ url_for('static', filename='css/style.css') }}">
<script src="{{ url_for('static', filename='js/main.js') }}"></script>

<!-- ✅ NEW Static paths for Netlify -->
<link rel="stylesheet" href="css/style.css">
<script src="js/main.js"></script>
```

### ✅ Step 4: Deploy to Netlify

1. Go to [Netlify](https://app.netlify.com/)
2. Click "Add new site" → "Deploy manually"
3. Drag and drop the `netlify-frontend` folder
4. Get your Netlify URL: `https://your-site-name.netlify.app`

### ✅ Step 5: Test Backend API

Test Render backend directly:
```bash
curl https://neuralvision-ai.onrender.com/api/status
```

Should return:
```json
{
  "status": "running",
  "model_loaded": true
}
```

---

## 🔧 FIX RENDER 404 ERROR:

Your Render app needs a trained model! The 404 happens because routes aren't properly set up.

### Quick Fix for Render:

1. **Add a root route** in `app.py`:

```python
@app.route('/')
def api_info():
    return jsonify({
        'message': 'Facial Expression Recognition API',
        'version': '1.0',
        'endpoints': {
            '/api/status': 'Check API status',
            '/api/predict': 'Predict emotion from image',
            '/api/predict-base64': 'Predict from base64 image'
        }
    })
```

2. **Update your Render app** by pushing to GitHub or re-deploying.

---

## 🎯 FINAL ARCHITECTURE:

```
┌─────────────────────────────────────┐
│  Netlify (Frontend)                 │
│  https://your-app.netlify.app       │
│                                     │
│  - HTML Pages                       │
│  - CSS Styles                       │
│  - JavaScript (with API_URL)        │
└──────────────┬──────────────────────┘
               │
               │ API Calls
               │
               ▼
┌─────────────────────────────────────┐
│  Render (Backend API)               │
│  https://neuralvision-ai.onrender.com│
│                                     │
│  - Flask API                        │
│  - TensorFlow Model                 │
│  - Image Processing                 │
└─────────────────────────────────────┘
```

---

## 🔍 TESTING:

### Test Backend (Render):
```bash
# Status check
curl https://neuralvision-ai.onrender.com/api/status

# Test prediction
curl -X POST https://neuralvision-ai.onrender.com/api/predict \
  -F "image=@test_image.jpg"
```

### Test Frontend (Netlify):
1. Open: `https://your-app.netlify.app`
2. Upload an image
3. Check browser console for API calls
4. Verify CORS is working

---

## 🚨 COMMON ISSUES:

### Issue 1: CORS Error
**Error**: "Access to fetch has been blocked by CORS policy"

**Fix**: Ensure `flask-cors` is installed and enabled:
```python
from flask_cors import CORS
CORS(app)
```

### Issue 2: 404 on Render
**Error**: "404 Not Found"

**Fix**: Add root route in `app.py`:
```python
@app.route('/')
def home():
    return jsonify({'status': 'ok'})
```

### Issue 3: Model Not Found
**Error**: "No model found"

**Fix**: Upload trained model to Render or train on first request.

---

## 📦 FILES YOU NEED:

### For Netlify (Frontend):
- ✅ All HTML files
- ✅ CSS files
- ✅ JavaScript files (with updated API_URL)
- ❌ No Python files
- ❌ No app.py

### For Render (Backend):
- ✅ app.py
- ✅ requirements.txt
- ✅ Trained model (.h5 file)
- ❌ No HTML templates needed (unless serving from backend)

---

## 🎉 SUCCESS CHECKLIST:

- [ ] Backend API running on Render
- [ ] Root route returns JSON response
- [ ] `/api/status` returns status
- [ ] Frontend deployed to Netlify
- [ ] JavaScript API_URL updated to Render URL
- [ ] HTML paths changed from Flask to static
- [ ] CORS enabled on backend
- [ ] Test image upload works
- [ ] No CORS errors in browser console

---

## 📞 QUICK COMMANDS:

### Run Locally:
```bash
# Backend
python app.py

# Frontend (any simple server)
python -m http.server 3000
```

### Test API:
```bash
curl https://neuralvision-ai.onrender.com/api/status
```

### Deploy to Netlify:
1. Drag and drop folder
2. Or use Netlify CLI:
```bash
netlify deploy --prod
```

---

**🎯 Next Step**: Create the `netlify-frontend` folder with updated files!
