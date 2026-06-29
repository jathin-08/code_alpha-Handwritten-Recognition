// Global State
let activeTab = 'draw';
let isDrawing = false;
let lastX = 0;
let lastY = 0;
let predictionHistory = [];

// DOM Elements
const canvas = document.getElementById('drawing-canvas');
const ctx = canvas.getContext('2d');
const fileInput = document.getElementById('file-input');
const dropzone = document.getElementById('dropzone');
const previewContainer = document.getElementById('preview-container');
const uploadPreview = document.getElementById('upload-preview');
const btnPredictUpload = document.getElementById('btn-predict-upload');

const resultPlaceholder = document.getElementById('result-placeholder-view');
const resultsDisplay = document.getElementById('results-display-view');
const primaryChar = document.getElementById('primary-char');
const primaryConfidence = document.getElementById('primary-confidence');
const probabilityBarsContainer = document.getElementById('probability-bars-container');
const historyListItems = document.getElementById('history-list-items');

// Initialize canvas settings
function initCanvas() {
    // Fill canvas with white background initially (since canvas pixels are transparent by default)
    // Grayscale preprocessing relies on a white canvas background and dark stroke, which is auto-inverted to MNIST white-on-black.
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    
    ctx.strokeStyle = '#000000'; // black stroke
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    ctx.lineWidth = 16; // stroke width
    
    // Draw event listeners (Mouse)
    canvas.addEventListener('mousedown', startDrawing);
    canvas.addEventListener('mousemove', draw);
    canvas.addEventListener('mouseup', stopDrawing);
    canvas.addEventListener('mouseleave', stopDrawing);

    // Draw event listeners (Touch for tablets/phones)
    canvas.addEventListener('touchstart', (e) => {
        e.preventDefault();
        const touch = e.touches[0];
        const rect = canvas.getBoundingClientRect();
        isDrawing = true;
        [lastX, lastY] = [touch.clientX - rect.left, touch.clientY - rect.top];
    });
    canvas.addEventListener('touchmove', (e) => {
        e.preventDefault();
        if (!isDrawing) return;
        const touch = e.touches[0];
        const rect = canvas.getBoundingClientRect();
        const x = touch.clientX - rect.left;
        const y = touch.clientY - rect.top;
        
        ctx.beginPath();
        ctx.moveTo(lastX, lastY);
        ctx.lineTo(x, y);
        ctx.stroke();
        [lastX, lastY] = [x, y];
    });
    canvas.addEventListener('touchend', stopDrawing);
}

// Drawing logic
function startDrawing(e) {
    isDrawing = true;
    [lastX, lastY] = [e.offsetX, e.offsetY];
}

function draw(e) {
    if (!isDrawing) return;
    ctx.beginPath();
    ctx.moveTo(lastX, lastY);
    ctx.lineTo(e.offsetX, e.offsetY);
    ctx.stroke();
    [lastX, lastY] = [e.offsetX, e.offsetY];
}

function stopDrawing() {
    isDrawing = false;
}

function clearCanvas() {
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
}

// Tab Switching
function switchTab(tabName) {
    activeTab = tabName;
    
    // Toggle active header tab
    document.getElementById('btn-draw').classList.toggle('active', tabName === 'draw');
    document.getElementById('btn-upload').classList.toggle('active', tabName === 'upload');
    
    // Toggle active content
    document.getElementById('content-draw').classList.toggle('active', tabName === 'draw');
    document.getElementById('content-upload').classList.toggle('active', tabName === 'upload');
}

// File Upload Logic
function triggerFileInput() {
    if (previewContainer.style.display === 'none') {
        fileInput.click();
    }
}

function handleFileSelect(e) {
    const file = e.target.files[0];
    displayUploadPreview(file);
}

function displayUploadPreview(file) {
    if (!file) return;
    
    const reader = new FileReader();
    reader.onload = function(e) {
        uploadPreview.src = e.target.result;
        previewContainer.style.display = 'flex';
        btnPredictUpload.disabled = false;
    }
    reader.readAsDataURL(file);
}

function removeUpload(e) {
    e.stopPropagation(); // prevent triggering input re-click
    fileInput.value = '';
    previewContainer.style.display = 'none';
    uploadPreview.src = '#';
    btnPredictUpload.disabled = true;
}

// Drag & Drop event bindings
dropzone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropzone.classList.add('dragover');
});

dropzone.addEventListener('dragleave', () => {
    dropzone.classList.remove('dragover');
});

dropzone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropzone.classList.remove('dragover');
    const file = e.dataTransfer.files[0];
    if (file && file.type.startsWith('image/')) {
        fileInput.files = e.dataTransfer.files;
        displayUploadPreview(file);
    }
});

// Predict API Call for drawing canvas
function predictDrawing() {
    // Check if canvas is entirely white (blank canvas)
    // A quick check is to see if any pixels are not white.
    const buffer = ctx.getImageData(0, 0, canvas.width, canvas.height);
    const data = buffer.data;
    let isBlank = true;
    for (let i = 0; i < data.length; i += 4) {
        // if red, green, blue values are not 255 (meaning it's not white)
        if (data[i] !== 255 || data[i+1] !== 255 || data[i+2] !== 255) {
            isBlank = false;
            break;
        }
    }
    
    if (isBlank) {
        alert("The drawing board is blank! Please draw a character before submitting.");
        return;
    }

    const dataURL = canvas.toDataURL('image/png');
    
    fetch('/predict', {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json'
        },
        body: JSON.stringify({ image: dataURL })
    })
    .then(response => response.json())
    .then(data => {
        if (data.success) {
            renderResults(data, 'draw');
        } else {
            alert("Error: " + data.error);
        }
    })
    .catch(error => {
        console.error("Error:", error);
        alert("Failed to reach prediction server.");
    });
}

// Predict API Call for uploaded file
function predictUpload() {
    const file = fileInput.files[0];
    if (!file) return;
    
    const formData = new FormData();
    formData.append('file', file);
    
    fetch('/predict', {
        method: 'POST',
        body: formData
    })
    .then(response => response.json())
    .then(data => {
        if (data.success) {
            renderResults(data, 'upload');
        } else {
            alert("Error: " + data.error);
        }
    })
    .catch(error => {
        console.error("Error:", error);
        alert("Failed to reach prediction server.");
    });
}

// Render prediction outputs onto the UI
function renderResults(data, method) {
    // Hide placeholder, show prediction dashboard
    resultPlaceholder.style.display = 'none';
    resultsDisplay.style.display = 'flex';
    
    // Update Hero elements
    primaryChar.innerText = data.prediction;
    const confidencePct = (data.confidence * 100).toFixed(2) + '%';
    primaryConfidence.innerText = confidencePct;
    
    // Update probability breakdown list
    probabilityBarsContainer.innerHTML = '';
    
    const probs = data.probabilities;
    // Get sorted keys of top predictions
    const sortedClasses = Object.keys(probs).sort((a,b) => probs[b] - probs[a]);
    
    sortedClasses.forEach((cls, idx) => {
        const probVal = probs[cls];
        const barPct = (probVal * 100).toFixed(1) + '%';
        
        const row = document.createElement('div');
        row.className = 'prob-row';
        row.innerHTML = `
            <div class="prob-labels">
                <span>Character: <strong>${cls}</strong></span>
                <span>${barPct}</span>
            </div>
            <div class="prob-bar-container">
                <div class="prob-bar-fill bar-${idx}" style="width: 0%"></div>
            </div>
        `;
        probabilityBarsContainer.appendChild(row);
        
        // Trigger reflow to animate width transition
        setTimeout(() => {
            row.querySelector('.prob-bar-fill').style.width = barPct;
        }, 50);
    });
    
    // Push prediction to history list
    addToHistory(data.prediction, confidencePct, method);
}

// Add item to history drawer
function addToHistory(character, confidence, method) {
    predictionHistory.unshift({ character, confidence, method });
    // Limit to 4 items
    if (predictionHistory.length > 4) {
        predictionHistory.pop();
    }
    
    renderHistory();
}

function renderHistory() {
    if (predictionHistory.length === 0) {
        historyListItems.innerHTML = '<li class="empty-history">No predictions run yet</li>';
        return;
    }
    
    historyListItems.innerHTML = '';
    predictionHistory.forEach(item => {
        const li = document.createElement('li');
        li.className = 'history-item';
        li.innerHTML = `
            <div>
                <span class="char">${item.character}</span>
                <span class="method">${item.method}</span>
            </div>
            <span class="conf">${item.confidence}</span>
        `;
        historyListItems.appendChild(li);
    });
}

// Initialize on load
window.onload = function() {
    initCanvas();
};
