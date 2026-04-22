import os
import cv2
import numpy as np
import tensorflow as tf
import argparse

# Configuration
MODEL_PATH = 'saved_models/custom_cnn_best.h5'
IMG_SIZE = 224
CLASSES = ['No Tumor', 'Tumor']

def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}. Please train the model first.")
    
    print(f"Loading model from {MODEL_PATH}...")
    model = tf.keras.models.load_model(MODEL_PATH)
    return model

def preprocess_image(image_path):
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found at {image_path}")
        
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError("Failed to load image. Check format.")
        
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img / 255.0  # Normalize
    img = np.expand_dims(img, axis=0) # Add batch dimension (1, 224, 224, 3)
    
    return img

def predict_tumor(model, image_path):
    try:
        processed_img = preprocess_image(image_path)
        
        prediction = model.predict(processed_img, verbose=0)
        prob = prediction[0][0]
        
        label = CLASSES[1] if prob > 0.5 else CLASSES[0]
        confidence = prob if prob > 0.5 else 1 - prob
        
        return label, confidence
    except Exception as e:
        return f"Error: {e}", 0.0

if __name__ == "__main__":
    # Simulate a prediction on a sample image from the dataset
    # In a real scenario, this would take a user-provided image path
    
    test_dir = 'brain_tumor_dataset/yes'
    if os.path.exists(test_dir):
        sample_img = os.listdir(test_dir)[0]
        sample_path = os.path.join(test_dir, sample_img)
        
        print(f"Running prediction on sample: {sample_path}")
        
        model = load_model()
        label, conf = predict_tumor(model, sample_path)
        
        print("\n" + "="*30)
        print("PREDICTION RESULT")
        print("="*30)
        print(f"Image: {sample_img}")
        print(f"Prediction: {label}")
        print(f"Confidence: {conf*100:.2f}%")
        print("="*30)
    else:
        print("Dataset directory not found for testing.")
