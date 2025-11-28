"""
Database module for ASL Classifier
Uses SQLite for storing predictions, metrics, and training history
"""

import sqlite3
import json
from datetime import datetime
from typing import List, Dict, Optional
import os


class ASLDatabase:
    """SQLite database handler for ASL Classifier"""
    
    def __init__(self, db_path: str = None):
        """
        Initialize database connection
        
        Args:
            db_path: Path to SQLite database file. If not provided, uses `DB_PATH` env var or defaults to 'asl_classifier.db'.
        """
        # Allow overriding DB path via environment variable for persistent disks
        self.db_path = db_path or os.environ.get('DB_PATH', 'asl_classifier.db')
        self.init_database()
    
    def get_connection(self):
        """Get database connection"""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row  # Return rows as dictionaries
        return conn
    
    def init_database(self):
        """Initialize database tables"""
        conn = self.get_connection()
        cursor = conn.cursor()
        
        # Predictions table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                predicted_class TEXT NOT NULL,
                confidence REAL NOT NULL,
                top3_predictions TEXT,
                image_path TEXT,
                actual_class TEXT
            )
        ''')
        
        # Model metrics table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS model_metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                accuracy REAL,
                loss REAL,
                precision REAL,
                recall REAL,
                f1_score REAL,
                top3_accuracy REAL,
                validation_samples INTEGER
            )
        ''')
        
        # Training history table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS training_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                status TEXT NOT NULL,
                progress INTEGER DEFAULT 0,
                epochs INTEGER,
                batch_size INTEGER,
                learning_rate REAL,
                final_accuracy REAL,
                error_message TEXT
            )
        ''')
        
        # Uploaded data table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS uploaded_data (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                filename TEXT NOT NULL,
                class_name TEXT NOT NULL,
                file_path TEXT NOT NULL,
                file_size INTEGER,
                used_for_training BOOLEAN DEFAULT 0
            )
        ''')
        
        # Model info table (stores current model information)
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS model_info (
                id INTEGER PRIMARY KEY,
                model_path TEXT,
                preprocessor_path TEXT,
                num_classes INTEGER,
                input_shape TEXT,
                total_parameters INTEGER,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Create index for faster queries
        cursor.execute('''
            CREATE INDEX IF NOT EXISTS idx_predictions_timestamp 
            ON predictions(timestamp)
        ''')
        
        cursor.execute('''
            CREATE INDEX IF NOT EXISTS idx_predictions_class 
            ON predictions(predicted_class)
        ''')
        
        conn.commit()
        conn.close()
        print(f"Database initialized at {self.db_path}")
    
    def save_prediction(self, predicted_class: str, confidence: float, 
                       top3_predictions: List[Dict], image_path: str = None,
                       actual_class: str = None) -> int:
        """
        Save a prediction to database
        
        Args:
            predicted_class: Predicted class name
            confidence: Confidence score
            top3_predictions: List of top 3 predictions
            image_path: Path to image file
            actual_class: Actual class (if known)
            
        Returns:
            Prediction ID
        """
        conn = self.get_connection()
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO predictions 
            (predicted_class, confidence, top3_predictions, image_path, actual_class)
            VALUES (?, ?, ?, ?, ?)
        ''', (
            predicted_class,
            confidence,
            json.dumps(top3_predictions),
            image_path,
            actual_class
        ))
        
        prediction_id = cursor.lastrowid
        conn.commit()
        conn.close()
        
        return prediction_id
    
    def get_prediction_history(self, days: int = 30) -> List[Dict]:
        """
        Get prediction history for the last N days
        
        Args:
            days: Number of days to retrieve
            
        Returns:
            List of prediction records
        """
        conn = self.get_connection()
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT DATE(timestamp) as date, COUNT(*) as count
            FROM predictions
            WHERE timestamp >= datetime('now', '-' || ? || ' days')
            GROUP BY DATE(timestamp)
            ORDER BY date ASC
        ''', (days,))
        
        results = [dict(row) for row in cursor.fetchall()]
        conn.close()
        
        return results
    
    def get_class_distribution(self, days: int = 30) -> Dict[str, int]:
        """
        Get distribution of predictions across classes
        
        Args:
            days: Number of days to analyze
            
        Returns:
            Dictionary mapping class names to counts
        """
        conn = self.get_connection()
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT predicted_class, COUNT(*) as count
            FROM predictions
            WHERE timestamp >= datetime('now', '-' || ? || ' days')
            GROUP BY predicted_class
            ORDER BY count DESC
        ''', (days,))
        
        results = {row['predicted_class']: row['count'] 
                  for row in cursor.fetchall()}
        conn.close()
        
        return results
    
    def save_model_metrics(self, accuracy: float, loss: float,
                         precision: float = None, recall: float = None,
                         f1_score: float = None, top3_accuracy: float = None,
                         validation_samples: int = None):
        """
        Save model evaluation metrics
        
        Args:
            accuracy: Model accuracy
            loss: Model loss
            precision: Precision score
            recall: Recall score
            f1_score: F1 score
            top3_accuracy: Top-3 accuracy
            validation_samples: Number of validation samples
        """
        conn = self.get_connection()
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO model_metrics
            (accuracy, loss, precision, recall, f1_score, top3_accuracy, validation_samples)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        ''', (accuracy, loss, precision, recall, f1_score, top3_accuracy, validation_samples))
        
        conn.commit()
        conn.close()
    
    def get_accuracy_over_time(self, days: int = 30) -> List[Dict]:
        """
        Get accuracy metrics over time
        
        Args:
            days: Number of days to retrieve
            
        Returns:
            List of accuracy records
        """
        conn = self.get_connection()
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT DATE(timestamp) as date, AVG(accuracy) as accuracy
            FROM model_metrics
            WHERE timestamp >= datetime('now', '-' || ? || ' days')
            GROUP BY DATE(timestamp)
            ORDER BY date ASC
        ''', (days,))
        
        results = [dict(row) for row in cursor.fetchall()]
        conn.close()
        
        return results
    
    def save_training_record(self, status: str, progress: int = 0,
                           epochs: int = None, batch_size: int = None,
                           learning_rate: float = None, final_accuracy: float = None,
                           error_message: str = None):
        """
        Save a training/retraining record
        
        Args:
            status: Training status (started, completed, error)
            progress: Progress percentage
            epochs: Number of epochs
            batch_size: Batch size used
            learning_rate: Learning rate used
            final_accuracy: Final accuracy achieved
            error_message: Error message if failed
        """
        conn = self.get_connection()
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO training_history
            (status, progress, epochs, batch_size, learning_rate, final_accuracy, error_message)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        ''', (status, progress, epochs, batch_size, learning_rate, final_accuracy, error_message))
        
        conn.commit()
        conn.close()
    
    def get_latest_training(self) -> Optional[Dict]:
        """Get the most recent training record"""
        conn = self.get_connection()
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT * FROM training_history
            ORDER BY timestamp DESC
            LIMIT 1
        ''')
        
        row = cursor.fetchone()
        conn.close()
        
        if row:
            return dict(row)
        return None
    
    def save_uploaded_file(self, filename: str, class_name: str, 
                          file_path: str, file_size: int = None):
        """
        Save record of uploaded file
        
        Args:
            filename: Name of the file
            class_name: Class label
            file_path: Full path to file
            file_size: Size of file in bytes
        """
        conn = self.get_connection()
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO uploaded_data
            (filename, class_name, file_path, file_size)
            VALUES (?, ?, ?, ?)
        ''', (filename, class_name, file_path, file_size))
        
        conn.commit()
        conn.close()
    
    def get_uploaded_files(self, class_name: str = None) -> List[Dict]:
        """
        Get list of uploaded files
        
        Args:
            class_name: Filter by class name (optional)
            
        Returns:
            List of uploaded file records
        """
        conn = self.get_connection()
        cursor = conn.cursor()
        
        if class_name:
            cursor.execute('''
                SELECT * FROM uploaded_data
                WHERE class_name = ?
                ORDER BY timestamp DESC
            ''', (class_name,))
        else:
            cursor.execute('''
                SELECT * FROM uploaded_data
                ORDER BY timestamp DESC
            ''')
        
        results = [dict(row) for row in cursor.fetchall()]
        conn.close()
        
        return results
    
    def update_model_info(self, model_path: str, preprocessor_path: str,
                         num_classes: int, input_shape: tuple, 
                         total_parameters: int):
        """
        Update model information
        
        Args:
            model_path: Path to model file
            preprocessor_path: Path to preprocessor file
            num_classes: Number of classes
            input_shape: Input shape tuple
            total_parameters: Total number of parameters
        """
        conn = self.get_connection()
        cursor = conn.cursor()
        
        # Check if record exists
        cursor.execute('SELECT COUNT(*) FROM model_info WHERE id = 1')
        exists = cursor.fetchone()[0] > 0
        
        if exists:
            cursor.execute('''
                UPDATE model_info
                SET model_path = ?, preprocessor_path = ?, num_classes = ?,
                    input_shape = ?, total_parameters = ?, updated_at = CURRENT_TIMESTAMP
                WHERE id = 1
            ''', (model_path, preprocessor_path, num_classes, 
                  str(input_shape), total_parameters))
        else:
            cursor.execute('''
                INSERT INTO model_info
                (id, model_path, preprocessor_path, num_classes, input_shape, total_parameters)
                VALUES (1, ?, ?, ?, ?, ?)
            ''', (model_path, preprocessor_path, num_classes, 
                  str(input_shape), total_parameters))
        
        conn.commit()
        conn.close()
    
    def get_model_info(self) -> Optional[Dict]:
        """Get current model information"""
        conn = self.get_connection()
        cursor = conn.cursor()
        
        cursor.execute('SELECT * FROM model_info WHERE id = 1')
        row = cursor.fetchone()
        conn.close()
        
        if row:
            return dict(row)
        return None
    
    def get_statistics(self) -> Dict:
        """Get overall statistics"""
        conn = self.get_connection()
        cursor = conn.cursor()
        
        stats = {}
        
        # Total predictions
        cursor.execute('SELECT COUNT(*) as count FROM predictions')
        stats['total_predictions'] = cursor.fetchone()['count']
        
        # Total uploaded files
        cursor.execute('SELECT COUNT(*) as count FROM uploaded_data')
        stats['total_uploads'] = cursor.fetchone()['count']
        
        # Total training sessions
        cursor.execute('SELECT COUNT(*) as count FROM training_history')
        stats['total_trainings'] = cursor.fetchone()['count']
        
        # Average confidence
        cursor.execute('SELECT AVG(confidence) as avg FROM predictions')
        result = cursor.fetchone()
        stats['avg_confidence'] = result['avg'] if result['avg'] else 0.0
        
        conn.close()
        return stats

