"""
Flask Application for ASL Alphabet Classification
Main API and Web Interface
"""

import os
import json
import shutil
from datetime import datetime, timedelta
from flask import Flask, render_template, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename
from flasgger import Swagger, swag_from
import numpy as np
from src.prediction import ASLPredictor
from src.preprocessing import ASLDataPreprocessor
from src.model import ASLClassifier
from src.database import ASLDatabase
import threading
import time

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['RETRAIN_FOLDER'] = 'data/retrain'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['ALLOWED_EXTENSIONS'] = {'png', 'jpg', 'jpeg'}

# Global variables
predictor = ASLPredictor()
db = ASLDatabase()  # Initialize database
retraining_status = {
    'is_training': False,
    'progress': 0,
    'status': 'idle',
    'last_trained': None,
    'error': None
}

# Model uptime tracking
model_start_time = datetime.now()
prediction_count = 0

# Ensure directories exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['RETRAIN_FOLDER'], exist_ok=True)
os.makedirs('models', exist_ok=True)
os.makedirs('static', exist_ok=True)
os.makedirs('templates', exist_ok=True)

# Initialize Swagger (Flasgger) for API documentation
swagger_template = {
    "info": {
        "title": "ASL Alphabet Classifier API",
        "description": "API for image predictions, retraining and model info",
        "version": "1.0.0"
    },
    "schemes": ["http", "https"]
}
Swagger(app, template=swagger_template)


def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']


@app.route('/')
def index():
    """Main dashboard page"""
    return render_template('index.html')


@app.route('/api/predict', methods=['POST'])
@swag_from('specs/predict.yml')
def predict():
    """API endpoint for single image prediction"""
    global prediction_count
    
    if 'image' not in request.files:
        return jsonify({'error': 'No image file provided'}), 400
    
    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], 
                               f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{filename}")
        file.save(filepath)
        
        try:
            # Make prediction
            result = predictor.predict_from_path(filepath)
            prediction_count += 1
            
            # Save prediction to database
            if result.get('success'):
                db.save_prediction(
                    predicted_class=result['predicted_class'],
                    confidence=result['confidence'],
                    top3_predictions=result.get('top3_predictions', []),
                    image_path=filepath
                )
            
            # Clean up uploaded file
            os.remove(filepath)
            
            return jsonify(result)
        except Exception as e:
            return jsonify({'error': str(e)}), 500
    
    return jsonify({'error': 'Invalid file type'}), 400


@app.route('/api/upload_bulk', methods=['POST'])
@swag_from('specs/upload_bulk.yml')
def upload_bulk():
    """API endpoint for bulk data upload for retraining"""
    if 'files[]' not in request.files:
        return jsonify({'error': 'No files provided'}), 400
    
    files = request.files.getlist('files[]')
    uploaded_files = []
    
    for file in files:
        if file and allowed_file(file.filename):
            # Get class name from form data or filename
            class_name = request.form.get('class_name', 'unknown')
            if class_name == 'unknown':
                # Try to extract from filename (e.g., "A_001.jpg" -> "A")
                parts = file.filename.split('_')
                if parts:
                    class_name = parts[0].upper()
            
            # Create class directory
            class_dir = os.path.join(app.config['RETRAIN_FOLDER'], class_name)
            os.makedirs(class_dir, exist_ok=True)
            
            # Save file
            filename = secure_filename(file.filename)
            filepath = os.path.join(class_dir, filename)
            file.save(filepath)
            
            # Get file size
            file_size = os.path.getsize(filepath)
            
            # Save to database
            db.save_uploaded_file(
                filename=filename,
                class_name=class_name,
                file_path=filepath,
                file_size=file_size
            )
            
            uploaded_files.append({
                'filename': filename,
                'class': class_name,
                'path': filepath
            })
    
    return jsonify({
        'success': True,
        'uploaded_count': len(uploaded_files),
        'files': uploaded_files
    })


@app.route('/api/retrain', methods=['POST'])
@swag_from('specs/retrain.yml')
def trigger_retrain():
    """API endpoint to trigger model retraining"""
    global retraining_status
    
    if retraining_status['is_training']:
        return jsonify({
            'error': 'Model is already being trained',
            'status': retraining_status
        }), 400
    
    # Start retraining in background thread
    thread = threading.Thread(target=retrain_model)
    thread.daemon = True
    thread.start()
    
    return jsonify({
        'success': True,
        'message': 'Retraining started',
        'status': retraining_status
    })


def retrain_model():
    """Retrain the model with new data"""
    global retraining_status, predictor
    
    retraining_status['is_training'] = True
    retraining_status['status'] = 'loading_data'
    retraining_status['progress'] = 10
    retraining_status['error'] = None
        
    # Save training start to database
    db.save_training_record(status='started', progress=0)
    
    try:
        # Check if retrain data exists
        retrain_dir = app.config['RETRAIN_FOLDER']
        if not os.path.exists(retrain_dir) or not os.listdir(retrain_dir):
            raise ValueError("No retraining data found. Please upload data first.")
        
        # Load original training data
        retraining_status['status'] = 'loading_original_data'
        retraining_status['progress'] = 20
        
        original_data_dir = 'data/train/asl_alphabet_train'
        if not os.path.exists(original_data_dir):
            # Try alternative path
            original_data_dir = 'data/train'
        
        # Load and preprocess data
        preprocessor = ASLDataPreprocessor(img_size=(200, 200))
        retraining_status['status'] = 'preprocessing'
        retraining_status['progress'] = 30
        
        # Load original data
        X_train_orig, X_val_orig, y_train_orig, y_val_orig = preprocessor.load_data(
            original_data_dir, test_size=0.2
        )
        
        # Load new retraining data
        retraining_status['progress'] = 40
        X_train_new, X_val_new, y_train_new, y_val_new = preprocessor.load_data(
            retrain_dir, test_size=0.2
        )
        
        # Combine datasets
        retraining_status['status'] = 'combining_datasets'
        retraining_status['progress'] = 50
        X_train = np.concatenate([X_train_orig, X_train_new], axis=0)
        y_train = np.concatenate([y_train_orig, y_train_new], axis=0)
        X_val = np.concatenate([X_val_orig, X_val_new], axis=0)
        y_val = np.concatenate([y_val_orig, y_val_new], axis=0)
        
        # Build and train model
        retraining_status['status'] = 'training'
        retraining_status['progress'] = 60
        
        classifier = ASLClassifier(
            num_classes=len(preprocessor.class_names),
            img_size=(200, 200),
            use_pretrained=True
        )
        classifier.build_model(base_model_name='mobilenetv2')
        classifier.compile_model(learning_rate=0.001)
        
        # Train model
        retraining_status['progress'] = 70
        classifier.train(
            X_train, y_train, X_val, y_val,
            epochs=20,
            batch_size=32,
            use_augmentation=True
        )
        
        # Save model and preprocessor
        retraining_status['status'] = 'saving'
        retraining_status['progress'] = 90
        classifier.save_model('models/best_model.h5')
        preprocessor.save_preprocessor('models/preprocessor.pkl')
        
        # Evaluate final model
        final_metrics = classifier.evaluate(X_val, y_val, class_names=preprocessor.class_names)
        final_accuracy = final_metrics['test_accuracy']
        
        # Save metrics to database
        db.save_model_metrics(
            accuracy=final_accuracy,
            loss=final_metrics['test_loss'],
            top3_accuracy=final_metrics['test_top3_accuracy']
        )
        
        # Update model info in database
        db.update_model_info(
            model_path='models/best_model.h5',
            preprocessor_path='models/preprocessor.pkl',
            num_classes=len(preprocessor.class_names),
            input_shape=classifier.model.input_shape,
            total_parameters=classifier.model.count_params()
        )
        
        # Reload predictor
        predictor.load_model()
        
        retraining_status['status'] = 'completed'
        retraining_status['progress'] = 100
        retraining_status['last_trained'] = datetime.now().isoformat()
        retraining_status['is_training'] = False
        
        # Save training completion to database
        db.save_training_record(
            status='completed',
            progress=100,
            epochs=30,
            batch_size=32,
            learning_rate=0.001,
            final_accuracy=final_accuracy
        )
        
    except Exception as e:
        retraining_status['status'] = 'error'
        retraining_status['error'] = str(e)
        retraining_status['is_training'] = False
        
        # Save error to database
        db.save_training_record(
            status='error',
            progress=retraining_status['progress'],
            error_message=str(e)
        )
        
        print(f"Retraining error: {str(e)}")


@app.route('/api/retrain_status', methods=['GET'])
@swag_from('specs/retrain_status.yml')
def get_retrain_status():
    """Get current retraining status."""
    return jsonify(retraining_status)


@app.route('/api/model_info', methods=['GET'])
@swag_from('specs/model_info.yml')
def get_model_info():
    """Get model information and uptime"""
    global model_start_time, prediction_count
    
    uptime_seconds = (datetime.now() - model_start_time).total_seconds()
    uptime_hours = uptime_seconds / 3600
    
    info = predictor.get_model_info()
    
    # Get database statistics
    db_stats = db.get_statistics()
    
    # Get model info from database if available
    db_model_info = db.get_model_info()
    
    info['uptime_seconds'] = int(uptime_seconds)
    info['uptime_hours'] = round(uptime_hours, 2)
    info['prediction_count'] = db_stats.get('total_predictions', prediction_count)
    info['start_time'] = model_start_time.isoformat()
    info['total_uploads'] = db_stats.get('total_uploads', 0)
    info['total_trainings'] = db_stats.get('total_trainings', 0)
    info['avg_confidence'] = round(db_stats.get('avg_confidence', 0.0), 3)
    
    # Add database model info if available
    if db_model_info:
        info['db_model_info'] = db_model_info
    
    return jsonify(info)


@app.route('/api/stats', methods=['GET'])
@swag_from('specs/stats.yml')
def get_stats():
    """Get statistics for visualizations from database"""
    stats = {
        'class_distribution': get_class_distribution(),
        'prediction_history': get_prediction_history(),
        'accuracy_over_time': get_accuracy_over_time()
    }
    return jsonify(stats)


def get_class_distribution():
    """Get distribution of predictions across classes from database"""
    distribution = db.get_class_distribution(days=30)
    
    # If no data, return empty dict (frontend will handle)
    if not distribution:
        # Return empty dict with all class names for initialization
        class_names = predictor.get_class_names() if predictor.is_loaded else []
        distribution = {cls: 0 for cls in class_names}
    
    return distribution


def get_prediction_history():
    """Get prediction history over time from database"""
    history = db.get_prediction_history(days=30)
    
    # Format dates
    formatted_history = []
    for record in history:
        formatted_history.append({
            'date': record['date'],
            'count': record['count']
        })
    
    # If no data, return empty list
    if not formatted_history:
        return []
    
    return formatted_history


def get_accuracy_over_time():
    """Get model accuracy over time from database"""
    accuracy_data = db.get_accuracy_over_time(days=30)
    
    # Format dates and values
    formatted_accuracy = []
    for record in accuracy_data:
        formatted_accuracy.append({
            'date': record['date'],
            'accuracy': round(record['accuracy'], 3) if record['accuracy'] else 0.0
        })
    
    # If no data, return empty list
    if not formatted_accuracy:
        return []
    
    return formatted_accuracy


if __name__ == '__main__':
    # Initialize database
    print("Initializing database...")
    db.init_database()
    print("Database initialized.")
    
    # Load model on startup
    print("Loading model...")
    if predictor.load_model():
        # Update model info in database
        model_info = predictor.get_model_info()
        if model_info and not model_info.get('error'):
            db.update_model_info(
                model_path=model_info.get('model_path', 'models/best_model.h5'),
                preprocessor_path='models/preprocessor.pkl',
                num_classes=model_info.get('num_classes', 29),
                input_shape=model_info.get('input_shape', (None, 200, 200, 3)),
                total_parameters=model_info.get('total_parameters', 0)
            )
        print("Model loaded.")
    else:
        print("Warning: Model not loaded. Please train the model first.")
    
    print("Starting Flask app...")
    # Use PORT from environment (Render sets this) with a sensible default
    port = int(os.environ.get('PORT', 5000))
    # Allow enabling debug via FLASK_DEBUG env var if needed
    debug = os.environ.get('FLASK_DEBUG', 'False').lower() in ('1', 'true', 'yes')
    print(f"Starting Flask app on port {port} (debug={debug})...")
    app.run(host='0.0.0.0', port=port, debug=debug)

