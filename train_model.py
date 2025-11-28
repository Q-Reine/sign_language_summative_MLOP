"""
Training script for ASL Alphabet Classifier
Run this script to train the model from scratch
"""

import os
import sys
from src.preprocessing import ASLDataPreprocessor
from src.model import ASLClassifier
from src.database import ASLDatabase

def main():
    """Main training function"""
    
    # Configuration
    train_data_dir = 'data/train/asl_alphabet_train'
    img_size = (200, 200)
    epochs = 30
    batch_size = 32
    
    # Initialize database
    db = ASLDatabase()
    
    print("="*60)
    print("ASL Alphabet Classifier - Model Training")
    print("="*60)
    
    # Check if data directory exists
    if not os.path.exists(train_data_dir):
        print(f"\nError: Training data directory not found: {train_data_dir}")
        print("Please download the dataset from Kaggle and extract it to the correct location.")
        print("Expected structure: data/train/asl_alphabet_train/")
        sys.exit(1)
    
    # Step 1: Load and preprocess data
    print("\n[1/4] Loading and preprocessing data...")
    preprocessor = ASLDataPreprocessor(img_size=img_size, normalize=True)
    
    try:
        X_train, X_val, y_train, y_val = preprocessor.load_data(
            train_data_dir,
            test_size=0.2,
            random_state=42
        )
        print(f"✓ Data loaded successfully")
        print(f"  Training samples: {len(X_train)}")
        print(f"  Validation samples: {len(X_val)}")
        print(f"  Number of classes: {len(preprocessor.class_names)}")
    except Exception as e:
        print(f"✗ Error loading data: {str(e)}")
        sys.exit(1)
    
    # Save preprocessor
    os.makedirs('models', exist_ok=True)
    preprocessor.save_preprocessor('models/preprocessor.pkl')
    print("✓ Preprocessor saved")
    
    # Step 2: Build model
    print("\n[2/4] Building model architecture...")
    num_classes = len(preprocessor.class_names)
    classifier = ASLClassifier(
        num_classes=num_classes,
        img_size=img_size,
        use_pretrained=True
    )
    
    try:
        classifier.build_model(base_model_name='mobilenetv2')
        classifier.compile_model(learning_rate=0.001)
        print("✓ Model built and compiled")
        print(f"  Total parameters: {classifier.model.count_params():,}")
    except Exception as e:
        print(f"✗ Error building model: {str(e)}")
        sys.exit(1)
    
    # Step 3: Train model
    print("\n[3/4] Training model...")
    print("  Using optimization techniques:")
    print("    - Transfer Learning (MobileNetV2)")
    print("    - Data Augmentation")
    print("    - Early Stopping")
    print("    - Learning Rate Reduction")
    print("    - Batch Normalization & Dropout")
    
    try:
        history = classifier.train(
            X_train, y_train, X_val, y_val,
            epochs=epochs,
            batch_size=batch_size,
            use_augmentation=True
        )
        print("✓ Initial training completed")
        
        # Fine-tuning
        print("\n  Fine-tuning model...")
        classifier.fine_tune(
            X_train, y_train, X_val, y_val,
            epochs=10,
            batch_size=batch_size,
            learning_rate=1e-5
        )
        print("✓ Fine-tuning completed")
    except Exception as e:
        print(f"✗ Error training model: {str(e)}")
        sys.exit(1)
    
    # Step 4: Evaluate and save
    print("\n[4/4] Evaluating model...")
    try:
        metrics = classifier.evaluate(X_val, y_val, class_names=preprocessor.class_names)
        print(f"✓ Evaluation completed")
        print(f"\n  Validation Accuracy: {metrics['test_accuracy']*100:.2f}%")
        print(f"  Top-3 Accuracy: {metrics['test_top3_accuracy']*100:.2f}%")
        
        # Calculate additional metrics
        from sklearn.metrics import precision_score, recall_score, f1_score
        y_pred = metrics['predictions']
        y_true = metrics['true_labels']
        
        precision = precision_score(y_true, y_pred, average='weighted')
        recall = recall_score(y_true, y_pred, average='weighted')
        f1 = f1_score(y_true, y_pred, average='weighted')
        
        print(f"  Precision: {precision*100:.2f}%")
        print(f"  Recall: {recall*100:.2f}%")
        print(f"  F1-Score: {f1*100:.2f}%")
        
        # Save metrics to database
        db.save_model_metrics(
            accuracy=metrics['test_accuracy'],
            loss=metrics['test_loss'],
            precision=precision,
            recall=recall,
            f1_score=f1,
            top3_accuracy=metrics['test_top3_accuracy'],
            validation_samples=len(X_val)
        )
        
        # Update model info in database
        db.update_model_info(
            model_path='models/best_model.h5',
            preprocessor_path='models/preprocessor.pkl',
            num_classes=len(preprocessor.class_names),
            input_shape=classifier.model.input_shape,
            total_parameters=classifier.model.count_params()
        )
        
        # Save training record
        db.save_training_record(
            status='completed',
            progress=100,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=0.001,
            final_accuracy=metrics['test_accuracy']
        )
        
        print("✓ Metrics saved to database")
        
    except Exception as e:
        print(f"✗ Error evaluating model: {str(e)}")
    
    # Save model
    print("\nSaving model...")
    try:
        classifier.save_model('models/best_model.h5')
        print("✓ Model saved to models/best_model.h5")
    except Exception as e:
        print(f"✗ Error saving model: {str(e)}")
        sys.exit(1)
    
    print("\n" + "="*60)
    print("Training completed successfully!")
    print("="*60)
    print("\nNext steps:")
    print("  1. Run the application: python app.py")
    print("  2. Open browser to: http://localhost:5000")
    print("  3. Test predictions with sample images")

if __name__ == '__main__':
    main()

