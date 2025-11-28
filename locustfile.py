"""
Locust load testing script for ASL Classifier API
Simulates flood of requests to test model performance
"""

from locust import HttpUser, task, between
import random
import base64
import os


class ASLClassifierUser(HttpUser):
    """Simulates a user making predictions"""
    
    wait_time = between(1, 3)  # Wait 1-3 seconds between requests
    
    def on_start(self):
        """Called when a simulated user starts"""
        # Load a sample image for testing
        # In production, you would use actual test images
        self.sample_image_path = "test_image.jpg"
        
    @task(3)
    def predict_image(self):
        """Make a prediction request"""
        # For testing, we'll send a simple request
        # In real scenario, you'd upload an actual image
        try:
            # Try to find a test image
            test_images = []
            if os.path.exists("data/test"):
                for root, dirs, files in os.walk("data/test"):
                    for file in files:
                        if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                            test_images.append(os.path.join(root, file))
            
            if test_images:
                image_path = random.choice(test_images)
                with open(image_path, 'rb') as f:
                    files = {'image': (os.path.basename(image_path), f, 'image/jpeg')}
                    response = self.client.post("/api/predict", files=files, name="Predict")
            else:
                # Create a dummy request if no test images
                files = {'image': ('test.jpg', b'fake_image_data', 'image/jpeg')}
                response = self.client.post("/api/predict", files=files, name="Predict")
                
        except Exception as e:
            print(f"Error in predict_image: {e}")
    
    @task(1)
    def get_model_info(self):
        """Get model information"""
        self.client.get("/api/model_info", name="Model Info")
    
    @task(1)
    def get_stats(self):
        """Get statistics"""
        self.client.get("/api/stats", name="Stats")
    
    @task(1)
    def get_retrain_status(self):
        """Check retraining status"""
        self.client.get("/api/retrain_status", name="Retrain Status")


# Configuration for different load scenarios
class LightLoad(ASLClassifierUser):
    """Light load scenario"""
    wait_time = between(2, 5)
    weight = 1


class MediumLoad(ASLClassifierUser):
    """Medium load scenario"""
    wait_time = between(1, 3)
    weight = 2


class HeavyLoad(ASLClassifierUser):
    """Heavy load scenario"""
    wait_time = between(0.5, 2)
    weight = 3

