import os
import joblib
import numpy as np
from PIL import Image
import config
from src.preprocess import preprocess_image

class CharacterPredictor:
    def __init__(self):
        self.model = None
        self.label_encoder = None
        self.classes = None
        self.load_resources()

    def load_resources(self):
        """Loads model and label encoder if they exist."""
        if os.path.exists(config.MODEL_PATH) and os.path.exists(config.LABEL_ENCODER_PATH):
            try:
                # Load via joblib since it is a scikit-learn MLP Classifier
                self.model = joblib.load(config.MODEL_PATH)
                self.label_encoder = joblib.load(config.LABEL_ENCODER_PATH)
                self.classes = self.label_encoder.classes_
                print("Model and Label Encoder successfully loaded.")
            except Exception as e:
                print(f"Error loading model resources: {e}")
        else:
            print("Warning: Model or Label Encoder file not found. Predictor initialized without resources.")

    def predict(self, image_input):
        """
        Runs prediction on image input using scikit-learn MLP.
        image_input: can be PIL.Image or path to an image file.
        Returns a dictionary with predictions.
        """
        if self.model is None or self.label_encoder is None:
            self.load_resources()
            if self.model is None:
                raise FileNotFoundError("Model files have not been trained or loaded yet.")

        # 1. Open image if a string path is passed
        if isinstance(image_input, str):
            if not os.path.exists(image_input):
                raise FileNotFoundError(f"Image file not found: {image_input}")
            img = Image.open(image_input)
        else:
            img = image_input

        # 2. Preprocess image
        # Returns array of shape (28, 28, 1)
        img_arr = preprocess_image(img)
        
        # Flatten image for MLP input: shape (1, 784)
        img_arr_flat = img_arr.flatten().reshape(1, -1)

        # 3. Model Prediction (predict probability)
        preds = self.model.predict_proba(img_arr_flat)[0]
        
        # Get top class
        predicted_idx = np.argmax(preds)
        predicted_class = str(self.label_encoder.inverse_transform([predicted_idx])[0])
        confidence = float(preds[predicted_idx])

        # Get top 3 predictions
        top_indices = np.argsort(preds)[::-1][:3]
        top_probs = {}
        for idx in top_indices:
            cls_lbl = str(self.label_encoder.inverse_transform([idx])[0])
            top_probs[cls_lbl] = float(preds[idx])

        return {
            'predicted_class': predicted_class,
            'confidence': confidence,
            'probabilities': top_probs
        }

# Singleton instance to avoid loading model multiple times in Flask
_predictor_instance = None

def get_predictor():
    global _predictor_instance
    if _predictor_instance is None:
        _predictor_instance = CharacterPredictor()
    return _predictor_instance
