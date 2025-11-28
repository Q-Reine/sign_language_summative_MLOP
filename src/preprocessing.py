"""
Data Preprocessing Module for ASL Alphabet Classification
Handles data loading, augmentation, and preparation for training
"""

import os
import numpy as np
import cv2
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import pickle


class ASLDataPreprocessor:
    """Preprocesses ASL alphabet images for model training"""
    
    def __init__(self, img_size=(200, 200), normalize=True):
        """
        Initialize preprocessor
        
        Args:
            img_size: Tuple of (height, width) for resizing images
            normalize: Whether to normalize pixel values to [0, 1]
        """
        self.img_size = img_size
        self.normalize = normalize
        self.class_names = []
        self.label_to_class = {}
        self.class_to_label = {}
        
    def load_data(self, data_dir, test_size=0.2, random_state=42):
        """
        Load images from directory structure
        
        Args:
            data_dir: Path to training data directory
            test_size: Proportion of data to use for validation
            random_state: Random seed for reproducibility
            
        Returns:
            X_train, X_val, y_train, y_val: Training and validation sets
        """
        images = []
        labels = []
        
        # Get all class folders
        class_folders = sorted([d for d in os.listdir(data_dir) 
                               if os.path.isdir(os.path.join(data_dir, d))])
        
        self.class_names = class_folders
        self.class_to_label = {cls: idx for idx, cls in enumerate(class_folders)}
        self.label_to_class = {idx: cls for cls, idx in self.class_to_label.items()}
        
        print(f"Found {len(class_folders)} classes: {class_folders}")
        
        # Load images from each class folder
        for class_name in class_folders:
            class_path = os.path.join(data_dir, class_name)
            image_files = [f for f in os.listdir(class_path) 
                          if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            
            print(f"Loading {len(image_files)} images from class '{class_name}'")
            
            for img_file in image_files:
                img_path = os.path.join(class_path, img_file)
                img = cv2.imread(img_path)
                
                if img is not None:
                    # Resize image
                    img = cv2.resize(img, self.img_size)
                    # Convert BGR to RGB
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    
                    images.append(img)
                    labels.append(self.class_to_label[class_name])
        
        # Convert to numpy arrays
        X = np.array(images, dtype=np.float32)
        y = np.array(labels, dtype=np.int32)
        
        # Normalize pixel values
        if self.normalize:
            X = X / 255.0
        
        # Split into train and validation sets
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        print(f"Training samples: {len(X_train)}, Validation samples: {len(X_val)}")
        
        return X_train, X_val, y_train, y_val
    
    def get_data_generator(self, augmentation=True):
        """
        Create data generator with augmentation
        
        Args:
            augmentation: Whether to apply data augmentation
            
        Returns:
            ImageDataGenerator instance
        """
        if augmentation:
            datagen = ImageDataGenerator(
                rotation_range=15,
                width_shift_range=0.1,
                height_shift_range=0.1,
                shear_range=0.1,
                zoom_range=0.1,
                horizontal_flip=False,  # Don't flip ASL signs
                fill_mode='nearest'
            )
        else:
            datagen = ImageDataGenerator()
        
        return datagen
    
    def preprocess_single_image(self, image_path):
        """
        Preprocess a single image for prediction
        
        Args:
            image_path: Path to image file
            
        Returns:
            Preprocessed image array
        """
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Could not load image from {image_path}")
        
        img = cv2.resize(img, self.img_size)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = np.array(img, dtype=np.float32)
        
        if self.normalize:
            img = img / 255.0
        
        # Add batch dimension
        img = np.expand_dims(img, axis=0)
        
        return img
    
    def save_preprocessor(self, filepath):
        """Save preprocessor configuration"""
        config = {
            'img_size': self.img_size,
            'normalize': self.normalize,
            'class_names': self.class_names,
            'class_to_label': self.class_to_label,
            'label_to_class': self.label_to_class
        }
        with open(filepath, 'wb') as f:
            pickle.dump(config, f)
        print(f"Preprocessor saved to {filepath}")
    
    def load_preprocessor(self, filepath):
        """Load preprocessor configuration"""
        with open(filepath, 'rb') as f:
            config = pickle.load(f)
        
        self.img_size = config['img_size']
        self.normalize = config['normalize']
        self.class_names = config['class_names']
        self.class_to_label = config['class_to_label']
        self.label_to_class = config['label_to_class']
        
        print(f"Preprocessor loaded from {filepath}")
        return self

