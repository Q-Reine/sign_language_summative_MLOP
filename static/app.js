// Main JavaScript for ASL Classifier Web App

// Initialize charts
let classDistributionChart, predictionHistoryChart, accuracyChart;

// Initialize on page load
document.addEventListener('DOMContentLoaded', function() {
    initializePrediction();
    initializeUpload();
    initializeVisualizations();
    initializeMonitoring();
    loadModelInfo();
    
    // Refresh monitoring every 5 seconds
    setInterval(loadModelInfo, 5000);
    setInterval(checkRetrainStatus, 2000);
});

// Prediction functionality
function initializePrediction() {
    const uploadArea = document.getElementById('predictUploadArea');
    const fileInput = document.getElementById('predictFileInput');
    const preview = document.getElementById('predictPreview');
    const previewImage = document.getElementById('previewImage');
    
    // Click to upload
    uploadArea.addEventListener('click', () => fileInput.click());
    
    // Drag and drop
    uploadArea.addEventListener('dragover', (e) => {
        e.preventDefault();
        uploadArea.classList.add('dragover');
    });
    
    uploadArea.addEventListener('dragleave', () => {
        uploadArea.classList.remove('dragover');
    });
    
    uploadArea.addEventListener('drop', (e) => {
        e.preventDefault();
        uploadArea.classList.remove('dragover');
        const files = e.dataTransfer.files;
        if (files.length > 0) {
            handlePredictionFile(files[0]);
        }
    });
    
    // File input change
    fileInput.addEventListener('change', (e) => {
        if (e.target.files.length > 0) {
            handlePredictionFile(e.target.files[0]);
        }
    });
}

function handlePredictionFile(file) {
    const preview = document.getElementById('predictPreview');
    const previewImage = document.getElementById('previewImage');
    const resultDiv = document.getElementById('predictionResult');
    
    // Show preview
    const reader = new FileReader();
    reader.onload = (e) => {
        previewImage.src = e.target.result;
        preview.style.display = 'block';
    };
    reader.readAsDataURL(file);
    
    // Make prediction
    const formData = new FormData();
    formData.append('image', file);
    
    resultDiv.innerHTML = '<div class="text-center"><div class="spinner-border" role="status"></div><p>Predicting...</p></div>';
    resultDiv.style.display = 'block';
    
    fetch('/api/predict', {
        method: 'POST',
        body: formData
    })
    .then(response => response.json())
    .then(data => {
        if (data.success) {
            displayPredictionResult(data);
        } else {
            resultDiv.innerHTML = `<div class="alert alert-danger">Error: ${data.error || 'Prediction failed'}</div>`;
        }
    })
    .catch(error => {
        resultDiv.innerHTML = `<div class="alert alert-danger">Error: ${error.message}</div>`;
    });
}

function displayPredictionResult(data) {
    const resultDiv = document.getElementById('predictionResult');
    const confidencePercent = (data.confidence * 100).toFixed(2);
    
    let html = `
        <div class="alert alert-success">
            <h5><i class="fas fa-check-circle"></i> Prediction Result</h5>
            <hr>
            <h3>Predicted Class: <strong>${data.predicted_class}</strong></h3>
            <p>Confidence: <strong>${confidencePercent}%</strong></p>
            <div class="progress mb-3">
                <div class="progress-bar" role="progressbar" style="width: ${confidencePercent}%">${confidencePercent}%</div>
            </div>
            <h6>Top 3 Predictions:</h6>
            <ul class="list-group">
    `;
    
    data.top3_predictions.forEach((pred, idx) => {
        const prob = (pred.probability * 100).toFixed(2);
        html += `
            <li class="list-group-item d-flex justify-content-between align-items-center">
                ${idx + 1}. ${pred.class}
                <span class="badge bg-primary rounded-pill">${prob}%</span>
            </li>
        `;
    });
    
    html += `
            </ul>
            <small class="text-muted">Timestamp: ${new Date(data.timestamp).toLocaleString()}</small>
        </div>
    `;
    
    resultDiv.innerHTML = html;
}

// Bulk upload functionality
function initializeUpload() {
    const uploadArea = document.getElementById('bulkUploadArea');
    const fileInput = document.getElementById('bulkFileInput');
    
    uploadArea.addEventListener('click', () => fileInput.click());
    
    fileInput.addEventListener('change', (e) => {
        if (e.target.files.length > 0) {
            handleBulkUpload(e.target.files);
        }
    });
}

function handleBulkUpload(files) {
    const formData = new FormData();
    const classSelect = document.getElementById('classSelect');
    const classValue = classSelect.value;
    
    if (classValue !== 'unknown') {
        formData.append('class_name', classValue);
    }
    
    for (let i = 0; i < files.length; i++) {
        formData.append('files[]', files[i]);
    }
    
    const statusDiv = document.getElementById('uploadStatus');
    statusDiv.innerHTML = '<div class="alert alert-info"><i class="fas fa-spinner fa-spin"></i> Uploading files...</div>';
    
    fetch('/api/upload_bulk', {
        method: 'POST',
        body: formData
    })
    .then(response => response.json())
    .then(data => {
        if (data.success) {
            statusDiv.innerHTML = `<div class="alert alert-success">
                <i class="fas fa-check-circle"></i> Successfully uploaded ${data.uploaded_count} file(s)
            </div>`;
            displayUploadedFiles(data.files);
        } else {
            statusDiv.innerHTML = `<div class="alert alert-danger">Error: ${data.error || 'Upload failed'}</div>`;
        }
    })
    .catch(error => {
        statusDiv.innerHTML = `<div class="alert alert-danger">Error: ${error.message}</div>`;
    });
}

function displayUploadedFiles(files) {
    const filesDiv = document.getElementById('uploadedFiles');
    let html = '<h6>Uploaded Files:</h6><ul class="list-group">';
    
    files.forEach(file => {
        html += `<li class="list-group-item">${file.filename} (Class: ${file.class})</li>`;
    });
    
    html += '</ul>';
    filesDiv.innerHTML = html;
}

// Retraining functionality
function triggerRetrain() {
    const btn = document.getElementById('retrainBtn');
    btn.disabled = true;
    btn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Starting...';
    
    fetch('/api/retrain', {
        method: 'POST'
    })
    .then(response => response.json())
    .then(data => {
        if (data.success) {
            checkRetrainStatus();
        } else {
            alert('Error: ' + (data.error || 'Failed to start retraining'));
            btn.disabled = false;
            btn.innerHTML = '<i class="fas fa-play"></i> Start Retraining';
        }
    })
    .catch(error => {
        alert('Error: ' + error.message);
        btn.disabled = false;
        btn.innerHTML = '<i class="fas fa-play"></i> Start Retraining';
    });
}

function checkRetrainStatus() {
    fetch('/api/retrain_status')
    .then(response => response.json())
    .then(data => {
        const progressBar = document.getElementById('retrainProgress');
        const statusText = document.getElementById('retrainStatusText');
        const btn = document.getElementById('retrainBtn');
        
        progressBar.style.width = data.progress + '%';
        progressBar.textContent = data.progress + '%';
        
        let statusMessage = '';
        switch(data.status) {
            case 'idle':
                statusMessage = 'Ready to retrain';
                btn.disabled = false;
                btn.innerHTML = '<i class="fas fa-play"></i> Start Retraining';
                break;
            case 'loading_data':
                statusMessage = 'Loading data...';
                btn.disabled = true;
                break;
            case 'preprocessing':
                statusMessage = 'Preprocessing data...';
                btn.disabled = true;
                break;
            case 'training':
                statusMessage = 'Training model...';
                btn.disabled = true;
                break;
            case 'saving':
                statusMessage = 'Saving model...';
                btn.disabled = true;
                break;
            case 'completed':
                statusMessage = 'Retraining completed successfully!';
                btn.disabled = false;
                btn.innerHTML = '<i class="fas fa-play"></i> Start Retraining';
                break;
            case 'error':
                statusMessage = 'Error: ' + (data.error || 'Unknown error');
                btn.disabled = false;
                btn.innerHTML = '<i class="fas fa-play"></i> Start Retraining';
                break;
        }
        
        statusText.textContent = statusMessage;
    })
    .catch(error => {
        console.error('Error checking retrain status:', error);
    });
}

// Visualizations
function initializeVisualizations() {
    loadVisualizationData();
}

function loadVisualizationData() {
    fetch('/api/stats')
    .then(response => response.json())
    .then(data => {
        createClassDistributionChart(data.class_distribution);
        createPredictionHistoryChart(data.prediction_history);
        createAccuracyChart(data.accuracy_over_time);
    })
    .catch(error => {
        console.error('Error loading visualization data:', error);
    });
}

function createClassDistributionChart(distribution) {
    const ctx = document.getElementById('classDistributionChart').getContext('2d');
    const labels = Object.keys(distribution);
    const values = Object.values(distribution);
    
    if (classDistributionChart) {
        classDistributionChart.destroy();
    }
    
    classDistributionChart = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: labels,
            datasets: [{
                label: 'Number of Predictions',
                data: values,
                backgroundColor: 'rgba(102, 126, 234, 0.6)',
                borderColor: 'rgba(102, 126, 234, 1)',
                borderWidth: 1
            }]
        },
        options: {
            responsive: true,
            scales: {
                y: {
                    beginAtZero: true
                }
            }
        }
    });
}

function createPredictionHistoryChart(history) {
    const ctx = document.getElementById('predictionHistoryChart').getContext('2d');
    const labels = history.map(h => h.date);
    const counts = history.map(h => h.count);
    
    if (predictionHistoryChart) {
        predictionHistoryChart.destroy();
    }
    
    predictionHistoryChart = new Chart(ctx, {
        type: 'line',
        data: {
            labels: labels,
            datasets: [{
                label: 'Predictions per Day',
                data: counts,
                borderColor: 'rgba(118, 75, 162, 1)',
                backgroundColor: 'rgba(118, 75, 162, 0.1)',
                tension: 0.4
            }]
        },
        options: {
            responsive: true,
            scales: {
                y: {
                    beginAtZero: true
                }
            }
        }
    });
}

function createAccuracyChart(accuracy) {
    const ctx = document.getElementById('accuracyChart').getContext('2d');
    const labels = accuracy.map(a => a.date);
    const accuracies = accuracy.map(a => a.accuracy);
    
    if (accuracyChart) {
        accuracyChart.destroy();
    }
    
    accuracyChart = new Chart(ctx, {
        type: 'line',
        data: {
            labels: labels,
            datasets: [{
                label: 'Accuracy',
                data: accuracies,
                borderColor: 'rgba(40, 167, 69, 1)',
                backgroundColor: 'rgba(40, 167, 69, 0.1)',
                tension: 0.4,
                fill: true
            }]
        },
        options: {
            responsive: true,
            scales: {
                y: {
                    beginAtZero: false,
                    min: 0.7,
                    max: 1.0
                }
            }
        }
    });
}

// Monitoring
function initializeMonitoring() {
    loadModelInfo();
}

function loadModelInfo() {
    fetch('/api/model_info')
    .then(response => response.json())
    .then(data => {
        document.getElementById('uptimeHours').textContent = data.uptime_hours.toFixed(2);
        document.getElementById('predictionCount').textContent = data.prediction_count || 0;
        document.getElementById('numClasses').textContent = data.num_classes || 29;
        
        const statusEl = document.getElementById('modelStatus');
        if (data.error) {
            statusEl.textContent = 'Error';
            statusEl.style.color = 'red';
        } else {
            statusEl.textContent = 'Active';
            statusEl.style.color = 'green';
        }
        
        // Display detailed model info
        const infoDiv = document.getElementById('modelInfo');
        infoDiv.innerHTML = `
            <p><strong>Model Path:</strong> ${data.model_path || 'N/A'}</p>
            <p><strong>Input Shape:</strong> ${data.input_shape ? JSON.stringify(data.input_shape) : 'N/A'}</p>
            <p><strong>Total Parameters:</strong> ${data.total_parameters ? data.total_parameters.toLocaleString() : 'N/A'}</p>
            <p><strong>Start Time:</strong> ${data.start_time ? new Date(data.start_time).toLocaleString() : 'N/A'}</p>
            <p><strong>Uptime:</strong> ${data.uptime_seconds ? formatUptime(data.uptime_seconds) : 'N/A'}</p>
        `;
    })
    .catch(error => {
        console.error('Error loading model info:', error);
    });
}

function formatUptime(seconds) {
    const days = Math.floor(seconds / 86400);
    const hours = Math.floor((seconds % 86400) / 3600);
    const minutes = Math.floor((seconds % 3600) / 60);
    return `${days}d ${hours}h ${minutes}m`;
}

