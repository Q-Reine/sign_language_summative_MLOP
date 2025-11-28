# ASL Alphabet Classifier - Machine Learning Pipeline

A complete end-to-end Machine Learning pipeline for American Sign Language (ASL) alphabet classification, featuring model training, deployment, monitoring, and retraining capabilities.

## 📋 Project Description

This project implements a production-ready ML pipeline for classifying ASL alphabet signs (29 classes: A-Z, space, delete, nothing) from images. The system includes:

- **Data Acquisition & Preprocessing**: Automated data loading and preprocessing pipeline
- **Model Creation**: Transfer learning with MobileNetV2 for efficient classification
- **Model Training**: Optimized training with data augmentation, early stopping, and fine-tuning
- **Model Evaluation**: Comprehensive metrics (Accuracy, Precision, Recall, F1-Score, Top-3 Accuracy)
- **API & Web Interface**: Flask-based REST API and modern web UI
- **Database Integration**: SQLite database for storing predictions, metrics, and training history
- **Model Monitoring**: Real-time uptime tracking and performance metrics
- **Retraining Pipeline**: Upload new data and trigger model retraining
- **Load Testing**: Locust-based performance testing with multiple Docker containers
- **Cloud Deployment**: Dockerized application ready for cloud deployment

## 🎯 Features

### Core Functionalities

1. **Model Prediction**: Upload a single ASL alphabet image and get instant predictions with confidence scores
2. **Data Visualizations**: 
   - Class distribution charts (from database)
   - Prediction history over time (from database)
   - Model accuracy trends (from database)
   - Feature interpretations (Hand Shape Complexity, Finger Configuration, Spatial Orientation)
3. **Bulk Data Upload**: Upload multiple images for retraining, organized by class (stored in database)
4. **Model Retraining**: Trigger retraining with newly uploaded data
5. **Model Uptime Monitoring**: Track model availability, prediction count, and system status
6. **Database Storage**: All predictions, metrics, and training history stored in SQLite

### Technical Highlights

- **Transfer Learning**: Uses pre-trained MobileNetV2 for efficient feature extraction
- **Optimization Techniques**:
  - Data Augmentation (rotation, shift, zoom, shear)
  - Early Stopping
  - Learning Rate Reduction
  - Batch Normalization
  - Dropout Regularization
  - Fine-tuning
- **Comprehensive Evaluation**: 4+ metrics (Accuracy, Loss, F1-Score, Precision, Recall, Top-3 Accuracy)
- **Database Integration**: SQLite for persistent storage of all data
- **Production Ready**: Dockerized, scalable, and monitored

## 📁 Project Structure

```
asl-classifier-final/
│
├── README.md                 # This file
├── QUICKSTART.md             # Quick setup guide
├── requirements.txt          # Python dependencies
├── Dockerfile               # Docker configuration
├── docker-compose.yml       # Multi-container setup
├── locustfile.py           # Load testing script
├── app.py                  # Flask application
├── train_model.py          # Training script
├── asl_classifier.db       # SQLite database (created automatically)
│
├── notebook/
│   └── asl_classifier.ipynb # Complete ML pipeline notebook
│
├── src/
│   ├── preprocessing.py    # Data preprocessing module
│   ├── model.py            # Model creation and training
│   ├── prediction.py       # Prediction API module
│   └── database.py         # SQLite database handler
│
├── data/
│   ├── train/              # Training data (download from Kaggle)
│   │   └── asl_alphabet_train/
│   │       ├── A/
│   │       ├── B/
│   │       ├── ...
│   │       └── nothing/
│   ├── test/               # Test data
│   │   └── asl_alphabet_test/
│   └── retrain/            # New data for retraining
│
├── models/                 # Saved models and preprocessors
│   ├── best_model.h5
│   └── preprocessor.pkl
│
├── static/                 # Static files (CSS, JS, images)
│   └── app.js
│
└── templates/              # HTML templates
    └── index.html
```

## 🚀 Setup Instructions

### Prerequisites

- Python 3.9 or higher
- Docker and Docker Compose (for containerized deployment)
- Git
- 8GB+ RAM recommended for training

### Step 1: Clone the Repository

```bash
git clone <https://github.com/Q-Reine/sign_language_summative_MLOP.git>
cd sign_language_summative_MLOP
```

### Step 2: Download the Dataset

1. Download the ASL Alphabet dataset from Kaggle: https://www.kaggle.com/datasets/grassknoted/asl-alphabet
2. Extract the dataset and place it in the following structure:
   ```
   data/
   ├── train/
   │   └── asl_alphabet_train/  # Extract here
   │       ├── A/
   │       ├── B/
   │       ├── ...
   └── test/
       └── asl_alphabet_test/    # Extract here
   ```

### Step 3: Install Dependencies

```bash
# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Step 4: Train the Model

#### Option A: Using Training Script (Recommended)

```bash
python train_model.py
```

This will:
- Load and preprocess the data
- Train the model with optimization techniques
- Evaluate the model with comprehensive metrics
- Save the model and metrics to database
- Save the model to `models/best_model.h5`

#### Option B: Using Jupyter Notebook

```bash
# Start Jupyter
jupyter notebook

# Open and run: notebook/asl_classifier.ipynb
```

### Step 5: Run the Application

#### Option A: Local Development

```bash
python app.py
```

The application will be available at: `http://localhost:5000`

The SQLite database (`asl_classifier.db`) will be created automatically on first run.

#### Option B: Docker Deployment

```bash
# Build and run with Docker Compose
docker-compose up --build

# Or build and run single container
docker build -t asl-classifier .
docker run -p 5000:5000 -v $(pwd)/models:/app/models -v $(pwd)/data:/app/data asl-classifier
```

Access the application at: `http://localhost:5000`

## 🗄️ Database Schema

The SQLite database (`asl_classifier.db`) contains the following tables:

### predictions
- Stores all prediction requests with timestamps, predicted classes, confidence scores, and top-3 predictions

### model_metrics
- Stores model evaluation metrics (accuracy, loss, precision, recall, F1-score) over time

### training_history
- Records all training and retraining sessions with status, progress, and results

### uploaded_data
- Tracks all uploaded files for retraining with metadata

### model_info
- Stores current model information (path, parameters, input shape)

## 🧪 Load Testing with Locust

### Setup

```bash
# Install Locust (if not already installed)
pip install locust
```

### Run Load Tests

```bash
# Start the application first (in one terminal)
python app.py

# Run Locust (in another terminal)
locust -f locustfile.py --host=http://localhost:5000

# Open browser to: http://localhost:8089
# Configure:
# - Number of users: 100-1000
# - Spawn rate: 10-50
# - Host: http://localhost:5000
```

### Test with Multiple Containers

```bash
# Start multiple instances
docker-compose up --scale asl-classifier=3

# Test different endpoints:
# - http://localhost:5000
# - http://localhost:5001
# - http://localhost:5002

# Run Locust against all instances
locust -f locustfile.py --host=http://localhost:5000
```

### Expected Results

- **Response Time**: < 500ms for single prediction
- **Throughput**: 50-200 requests/second (depending on hardware)
- **Success Rate**: > 99% under normal load

## 📊 Model Evaluation

The notebook includes comprehensive evaluation with:

1. **Accuracy**: Overall classification accuracy
2. **Top-3 Accuracy**: Accuracy within top 3 predictions
3. **Precision**: Per-class and weighted precision
4. **Recall**: Per-class and weighted recall
5. **F1-Score**: Harmonic mean of precision and recall
6. **Confusion Matrix**: Visual representation of predictions
7. **Per-Class Accuracy**: Individual class performance

All metrics are automatically saved to the database during training.

### Expected Performance

- **Validation Accuracy**: 85-95%
- **Top-3 Accuracy**: 95-99%
- **F1-Score**: 0.85-0.95

## 🎥 Video Demo

**Link**:   [Watch Video](https://docs.google.com/document/d/1X8s0IOEfQsE_PHruALiQ3pQuJ3YmUO5cuSX2delIN8E/edit?usp=sharing)

The video should demonstrate:
- Uploading an image and getting a prediction
- Viewing visualizations (showing real data from database)
- Uploading bulk data for retraining
- Triggering the retraining process
- Monitoring model uptime and database statistics

## 🌐 API Endpoints

## 🔗 Live Demo

- **Application (Render)**: https://asl-classifier.onrender.com
- **Swagger UI**: https://asl-classifier.onrender.com/apidocs
- **OpenAPI JSON**: https://asl-classifier.onrender.com/apispec_1.json


### Prediction

```bash
POST /api/predict
Content-Type: multipart/form-data

# Request
curl -X POST http://localhost:5000/api/predict \
  -F "image=@path/to/image.jpg"

# Response
{
  "success": true,
  "predicted_class": "A",
  "confidence": 0.95,
  "top3_predictions": [
    {"class": "A", "probability": 0.95},
    {"class": "B", "probability": 0.03},
    {"class": "C", "probability": 0.02}
  ],
  "timestamp": "2024-01-01T12:00:00"
}
```

**Note**: Prediction is automatically saved to database.

### Upload Bulk Data

```bash
POST /api/upload_bulk
Content-Type: multipart/form-data

# Request
curl -X POST http://localhost:5000/api/upload_bulk \
  -F "files[]=@image1.jpg" \
  -F "files[]=@image2.jpg" \
  -F "class_name=A"
```

**Note**: Uploaded files are tracked in database.

### Trigger Retraining

```bash
POST /api/retrain

# Response
{
  "success": true,
  "message": "Retraining started"
}
```

**Note**: Training progress and results are saved to database.

### Get Retraining Status

```bash
GET /api/retrain_status

# Response
{
  "is_training": false,
  "progress": 100,
  "status": "completed",
  "last_trained": "2024-01-01T12:00:00"
}
```

### Model Information

```bash
GET /api/model_info

# Response
{
  "model_path": "models/best_model.h5",
  "num_classes": 29,
  "uptime_hours": 24.5,
  "prediction_count": 1500,
  "total_uploads": 50,
  "total_trainings": 3,
  "avg_confidence": 0.92
}
```

### Statistics (for visualizations)

```bash
GET /api/stats

# Response
{
  "class_distribution": {"A": 150, "B": 120, ...},
  "prediction_history": [{"date": "2024-01-01", "count": 50}, ...],
  "accuracy_over_time": [{"date": "2024-01-01", "accuracy": 0.92}, ...]
}
```

All data comes from the SQLite database.

## 🔄 Retraining Process

1. **Upload Data**: Use the "Upload Data" tab to upload new images (saved to database)
2. **Organize by Class**: Images are automatically organized by class name (from filename or manual selection)
3. **Trigger Retraining**: Click "Start Retraining" button
4. **Monitor Progress**: Watch the progress bar and status updates (saved to database)
5. **Automatic Deployment**: Once complete, the new model is automatically loaded
6. **Metrics Saved**: All training metrics are automatically saved to database

The retraining process:
- Combines new data with original training data
- Preprocesses all data
- Trains model with same optimization techniques
- Saves and loads the new model automatically
- Records all metrics and training history in database

## 📈 Visualizations

The web interface includes real-time visualizations from the database:

1. **Class Distribution**: Bar chart showing prediction distribution across classes (from database)
2. **Prediction History**: Line chart of predictions over time (from database)
3. **Accuracy Over Time**: Model accuracy trends (from database)
4. **Feature Interpretations**: 
   - Hand Shape Complexity analysis
   - Finger Configuration patterns
   - Spatial Orientation features

## 🐳 Docker Deployment

### Single Container

```bash
docker build -t asl-classifier .
docker run -d -p 5000:5000 \
  -v $(pwd)/models:/app/models \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/asl_classifier.db:/app/asl_classifier.db \
  asl-classifier
```

### Multiple Containers (Load Balancing)

```bash
docker-compose up -d --scale asl-classifier=3
```

This starts 3 instances on ports 5000, 5001, and 5002.

**Note**: For multiple containers, consider using a shared database (e.g., PostgreSQL) or ensure each container has its own database file.

## 🔧 Configuration

### Environment Variables

- `FLASK_ENV`: Set to `production` for production deployment
- `FLASK_APP`: Set to `app.py`
- `DATABASE_PATH`: Path to SQLite database (default: `asl_classifier.db`)

### Model Configuration

Edit `src/model.py` to change:
- Base model (MobileNetV2, EfficientNetB0)
- Learning rate
- Batch size
- Epochs

### Database Configuration

The database is automatically initialized on first run. To reset:

```bash
# Delete the database file
rm asl_classifier.db

# Restart the application (will recreate database)
python app.py
```

## 📝 Results from Flood Request Simulation

[Add your Locust test results here]

Example format:
```
Test Configuration:
- Users: 500
- Spawn Rate: 50
- Duration: 5 minutes
- Containers: 3

Results:
- Total Requests: 45,000
- Average Response Time: 245ms
- 95th Percentile: 450ms
- Success Rate: 99.8%
- Requests/Second: 150
- Database Queries: All predictions saved successfully
```

## 🐛 Troubleshooting

### Model Not Loading

- Ensure `models/best_model.h5` exists
- Check that `models/preprocessor.pkl` exists
- Verify file permissions

### Database Issues

- Check if `asl_classifier.db` file exists and is writable
- Ensure sufficient disk space
- Check database file permissions

### Training Errors

- Check dataset path: `data/train/asl_alphabet_train`
- Ensure sufficient disk space (dataset is ~1GB)
- Verify GPU availability if using GPU

### Docker Issues

- Ensure Docker has sufficient memory (4GB+)
- Check port availability (5000, 5001, 5002)
- Verify volume mounts are working
- For database persistence, mount the database file as a volume

## 📚 Additional Resources

- [ASL Alphabet Dataset](https://www.kaggle.com/datasets/grassknoted/asl-alphabet)
- [TensorFlow Documentation](https://www.tensorflow.org/)
- [Flask Documentation](https://flask.palletsprojects.com/)
- [SQLite Documentation](https://www.sqlite.org/docs.html)
- [Locust Documentation](https://docs.locust.io/)

## 👤 Author

Queen WIHOGORA

## 📄 License

This project is for educational purposes as part of the African Leadership University Machine Learning Pipeline assignment.

## 🙏 Acknowledgments

- Kaggle for providing the ASL Alphabet dataset
- TensorFlow team for excellent ML frameworks
- Flask community for web framework

---

**Note**: This is a complete ML pipeline implementation for educational purposes. For production use, additional considerations like database integration (PostgreSQL for multi-container), authentication, and advanced monitoring should be implemented.
