"""
Model Creation and Training Module for ASL Alphabet Classification
Uses transfer learning with a pre-trained model for better performance
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, callbacks
from tensorflow.keras.applications import MobileNetV2, EfficientNetB0
from tensorflow.keras.optimizers import Adam
from sklearn.metrics import classification_report, confusion_matrix
import pickle
import json


class ASLClassifier:
    """ASL Alphabet Classifier using Transfer Learning"""
    
    def __init__(self, num_classes=29, img_size=(200, 200), use_pretrained=True):
        """
        Initialize the classifier
        
        Args:
            num_classes: Number of classes (29 for ASL: A-Z, space, delete, nothing)
            img_size: Input image size
            use_pretrained: Whether to use pre-trained weights
        """
        self.num_classes = num_classes
        self.img_size = img_size
        self.use_pretrained = use_pretrained
        self.model = None
        self.history = None
        
    def build_model(self, base_model_name='mobilenetv2'):
        """
        Build the model architecture using transfer learning
        
        Args:
            base_model_name: Base model to use ('mobilenetv2' or 'efficientnet')
        """
        # Input layer
        inputs = layers.Input(shape=(*self.img_size, 3))
        
        # Base model (pre-trained)
        if base_model_name == 'mobilenetv2':
            base_model = MobileNetV2(
                input_shape=(*self.img_size, 3),
                include_top=False,
                weights='imagenet' if self.use_pretrained else None,
                alpha=1.0
            )
        elif base_model_name == 'efficientnet':
            base_model = EfficientNetB0(
                input_shape=(*self.img_size, 3),
                include_top=False,
                weights='imagenet' if self.use_pretrained else None
            )
        else:
            raise ValueError(f"Unknown base model: {base_model_name}")
        
        # Freeze base model layers initially
        base_model.trainable = False
        
        # Add custom classification head
        x = base_model(inputs, training=False)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dropout(0.3)(x)
        x = layers.Dense(512, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.5)(x)
        outputs = layers.Dense(self.num_classes, activation='softmax')(x)
        
        self.model = models.Model(inputs, outputs)
        
        return self.model
    
    def compile_model(self, learning_rate=0.001):
        """
        Compile the model with optimizer and loss function
        
        Args:
            learning_rate: Initial learning rate
        """
        if self.model is None:
            raise ValueError("Model must be built before compilation")
        
        self.model.compile(
            optimizer=Adam(learning_rate=learning_rate),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy', 'top_3_accuracy']
        )
        
        print("Model compiled successfully")
        print(f"Total parameters: {self.model.count_params():,}")
    
    def train(self, X_train, y_train, X_val, y_val, 
              epochs=30, batch_size=32, use_augmentation=True):
        """
        Train the model
        
        Args:
            X_train: Training images
            y_train: Training labels
            X_val: Validation images
            y_val: Validation labels
            epochs: Number of training epochs
            batch_size: Batch size for training
            use_augmentation: Whether to use data augmentation
        """
        if self.model is None:
            raise ValueError("Model must be built and compiled before training")
        
        # Callbacks for training
        callbacks_list = [
            callbacks.EarlyStopping(
                monitor='val_loss',
                patience=5,
                restore_best_weights=True,
                verbose=1
            ),
            callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=3,
                min_lr=1e-7,
                verbose=1
            ),
            callbacks.ModelCheckpoint(
                'models/best_model.h5',
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            )
        ]
        
        # Data augmentation
        if use_augmentation:
            from src.preprocessing import ASLDataPreprocessor
            preprocessor = ASLDataPreprocessor(img_size=self.img_size)
            train_datagen = preprocessor.get_data_generator(augmentation=True)
            train_generator = train_datagen.flow(X_train, y_train, batch_size=batch_size)
            
            # Train with augmentation
            self.history = self.model.fit(
                train_generator,
                steps_per_epoch=len(X_train) // batch_size,
                epochs=epochs,
                validation_data=(X_val, y_val),
                callbacks=callbacks_list,
                verbose=1
            )
        else:
            # Train without augmentation
            self.history = self.model.fit(
                X_train, y_train,
                batch_size=batch_size,
                epochs=epochs,
                validation_data=(X_val, y_val),
                callbacks=callbacks_list,
                verbose=1
            )
        
        return self.history
    
    def fine_tune(self, X_train, y_train, X_val, y_val, 
                  epochs=10, batch_size=32, learning_rate=1e-5):
        """
        Fine-tune the model by unfreezing some base model layers
        
        Args:
            X_train: Training images
            y_train: Training labels
            X_val: Validation images
            y_val: Validation labels
            epochs: Number of fine-tuning epochs
            batch_size: Batch size
            learning_rate: Learning rate for fine-tuning
        """
        if self.model is None:
            raise ValueError("Model must be trained before fine-tuning")
        
        # Unfreeze top layers of base model
        base_model = self.model.layers[1]
        base_model.trainable = True
        
        # Freeze bottom layers, unfreeze top layers
        for layer in base_model.layers[:-30]:
            layer.trainable = False
        
        # Recompile with lower learning rate
        self.model.compile(
            optimizer=Adam(learning_rate=learning_rate),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy', 'top_3_accuracy']
        )
        
        # Fine-tune
        self.history = self.model.fit(
            X_train, y_train,
            batch_size=batch_size,
            epochs=epochs,
            validation_data=(X_val, y_val),
            callbacks=[
                callbacks.EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True),
                callbacks.ModelCheckpoint('models/fine_tuned_model.h5', 
                                        monitor='val_accuracy', save_best_only=True)
            ],
            verbose=1
        )
        
        return self.history
    
    def evaluate(self, X_test, y_test, class_names=None):
        """
        Evaluate the model on test data
        
        Args:
            X_test: Test images
            y_test: Test labels
            class_names: List of class names for reporting
            
        Returns:
            Dictionary with evaluation metrics
        """
        if self.model is None:
            raise ValueError("Model must be trained before evaluation")
        
        # Predictions
        y_pred_proba = self.model.predict(X_test, verbose=0)
        y_pred = np.argmax(y_pred_proba, axis=1)
        
        # Calculate metrics
        test_loss, test_accuracy, test_top3_acc = self.model.evaluate(
            X_test, y_test, verbose=0
        )
        
        # Classification report
        if class_names:
            report = classification_report(
                y_test, y_pred, 
                target_names=class_names,
                output_dict=True
            )
        else:
            report = classification_report(y_test, y_pred, output_dict=True)
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        
        metrics = {
            'test_loss': float(test_loss),
            'test_accuracy': float(test_accuracy),
            'test_top3_accuracy': float(test_top3_acc),
            'classification_report': report,
            'confusion_matrix': cm.tolist(),
            'predictions': y_pred.tolist(),
            'true_labels': y_test.tolist()
        }
        
        return metrics
    
    def save_model(self, filepath):
        """Save the trained model"""
        if self.model is None:
            raise ValueError("No model to save")
        
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        self.model.save(filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath):
        """Load a trained model"""
        self.model = keras.models.load_model(filepath)
        print(f"Model loaded from {filepath}")
        return self.model
    
    def predict(self, image):
        """
        Predict class for a single image
        
        Args:
            image: Preprocessed image array
            
        Returns:
            Predicted class index and probabilities
        """
        if self.model is None:
            raise ValueError("Model must be loaded before prediction")
        
        predictions = self.model.predict(image, verbose=0)
        predicted_class = np.argmax(predictions[0])
        confidence = float(predictions[0][predicted_class])
        
        # Get top 3 predictions
        top3_indices = np.argsort(predictions[0])[-3:][::-1]
        top3_probs = predictions[0][top3_indices]
        
        return {
            'predicted_class': int(predicted_class),
            'confidence': confidence,
            'top3_predictions': [
                {'class': int(idx), 'probability': float(prob)}
                for idx, prob in zip(top3_indices, top3_probs)
            ],
            'all_probabilities': predictions[0].tolist()
        }

