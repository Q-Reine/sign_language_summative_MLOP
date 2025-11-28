"""
Prediction API Module for ASL Alphabet Classification
Handles model loading and prediction requests
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from src.preprocessing import ASLDataPreprocessor
import pickle
import json
from datetime import datetime
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ASLPredictor:
    """Handles predictions for ASL alphabet classification"""
    
    def __init__(self, model_path='models/best_model.h5', 
                 preprocessor_path='models/preprocessor.pkl'):
        """
        Initialize predictor with model and preprocessor
        
        Args:
            model_path: Path to saved model file
            preprocessor_path: Path to saved preprocessor configuration
        """
        self.model_path = model_path
        self.preprocessor_path = preprocessor_path
        self.model = None
        self.preprocessor = None
        self.is_loaded = False
        
    def load_model(self):
        """Load the trained model and preprocessor"""
        try:
            # Load model
            if os.path.exists(self.model_path):
                # Try normal load first (prefer compile=False for speed and compatibility)
                try:
                    self.model = keras.models.load_model(self.model_path, compile=False)
                    logger.info(f"Model loaded from {self.model_path}")
                except Exception as load_err:
                    # Fallback: some saved models (different Keras versions) serialize
                    # InputLayer with a 'batch_shape' kwarg which newer tf.keras InputLayer
                    # does not accept. Provide a shim that accepts 'batch_shape' and
                    # maps it to 'batch_input_shape' to allow deserialization.
                    err_msg = str(load_err)
                    logger.warning(f"Standard model load failed: {err_msg}")

                    class InputLayerShim(tf.keras.layers.InputLayer):
                        def __init__(self, *args, **kwargs):
                            if 'batch_shape' in kwargs and 'batch_input_shape' not in kwargs:
                                # convert list-like to tuple for Keras
                                try:
                                    kwargs['batch_input_shape'] = tuple(kwargs.pop('batch_shape'))
                                except Exception:
                                    kwargs['batch_input_shape'] = kwargs.pop('batch_shape')
                            super().__init__(*args, **kwargs)

                    try:
                        self.model = keras.models.load_model(
                            self.model_path,
                            compile=False,
                            custom_objects={'InputLayer': InputLayerShim}
                        )
                        logger.info(f"Model loaded with InputLayer shim from {self.model_path}")
                    except Exception as shim_err:
                        logger.error(f"Fallback model load failed: {shim_err}")
                        raise shim_err
            else:
                raise FileNotFoundError(f"Model file not found: {self.model_path}")
            
            # Load preprocessor
            if os.path.exists(self.preprocessor_path):
                self.preprocessor = ASLDataPreprocessor()
                self.preprocessor.load_preprocessor(self.preprocessor_path)
                logger.info(f"Preprocessor loaded from {self.preprocessor_path}")
            else:
                raise FileNotFoundError(f"Preprocessor file not found: {self.preprocessor_path}")
            
            self.is_loaded = True
            return True
            
        except Exception as e:
            logger.error(f"Error loading model: {str(e)}")
            self.is_loaded = False
            return False
    
    def predict_from_path(self, image_path):
        """
        Predict class for an image from file path
        
        Args:
            image_path: Path to image file
            
        Returns:
            Dictionary with prediction results
        """
        if not self.is_loaded:
            if not self.load_model():
                return {'error': 'Model not loaded'}
        
        try:
            # Preprocess image
            processed_image = self.preprocessor.preprocess_single_image(image_path)
            
            # Make prediction
            predictions = self.model.predict(processed_image, verbose=0)
            predicted_class_idx = np.argmax(predictions[0])
            confidence = float(predictions[0][predicted_class_idx])
            
            # Get class name
            predicted_class = self.preprocessor.label_to_class[predicted_class_idx]
            
            # Get top 3 predictions
            top3_indices = np.argsort(predictions[0])[-3:][::-1]
            top3_predictions = [
                {
                    'class': self.preprocessor.label_to_class[int(idx)],
                    'probability': float(predictions[0][idx])
                }
                for idx in top3_indices
            ]
            
            result = {
                'success': True,
                'predicted_class': predicted_class,
                'confidence': confidence,
                'top3_predictions': top3_predictions,
                'timestamp': datetime.now().isoformat()
            }
            
            return result
            
        except Exception as e:
            logger.error(f"Error making prediction: {str(e)}")
            return {
                'success': False,
                'error': str(e),
                'timestamp': datetime.now().isoformat()
            }
    
    def predict_from_array(self, image_array):
        """
        Predict class for an image from numpy array
        
        Args:
            image_array: Preprocessed image array
            
        Returns:
            Dictionary with prediction results
        """
        if not self.is_loaded:
            if not self.load_model():
                return {'error': 'Model not loaded'}
        
        try:
            # Ensure image has correct shape
            if len(image_array.shape) == 3:
                image_array = np.expand_dims(image_array, axis=0)
            
            # Make prediction
            predictions = self.model.predict(image_array, verbose=0)
            predicted_class_idx = np.argmax(predictions[0])
            confidence = float(predictions[0][predicted_class_idx])
            
            # Get class name
            predicted_class = self.preprocessor.label_to_class[predicted_class_idx]
            
            # Get top 3 predictions
            top3_indices = np.argsort(predictions[0])[-3:][::-1]
            top3_predictions = [
                {
                    'class': self.preprocessor.label_to_class[int(idx)],
                    'probability': float(predictions[0][idx])
                }
                for idx in top3_indices
            ]
            
            result = {
                'success': True,
                'predicted_class': predicted_class,
                'confidence': confidence,
                'top3_predictions': top3_predictions,
                'timestamp': datetime.now().isoformat()
            }
            
            return result
            
        except Exception as e:
            logger.error(f"Error making prediction: {str(e)}")
            return {
                'success': False,
                'error': str(e),
                'timestamp': datetime.now().isoformat()
            }
    
    def get_class_names(self):
        """Get list of class names"""
        if self.preprocessor:
            return self.preprocessor.class_names
        return []
    
    def get_model_info(self):
        """Get information about the loaded model"""
        if not self.is_loaded or self.model is None:
            return {'error': 'Model not loaded'}
        
        return {
            'model_path': self.model_path,
            'num_classes': len(self.preprocessor.class_names) if self.preprocessor else 0,
            'class_names': self.preprocessor.class_names if self.preprocessor else [],
            'input_shape': self.model.input_shape,
            'total_parameters': int(self.model.count_params())
        }

