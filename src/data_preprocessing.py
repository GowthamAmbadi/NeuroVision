import os
import cv2
import numpy as np
import pickle
from sklearn.model_selection import train_test_split

# Configuration
DATASET_PATH = 'brain_tumor_dataset'
IMG_SIZE = 224
CLASSES = ['no', 'yes'] # 0 = no, 1 = yes
PROCESSED_DATA_PATH = 'processed_data'

def preprocess_data():
    print("Starting Data Preprocessing...")
    
    data = []
    labels = []
    
    # 1. Load and Preprocess Images
    for label_id, class_name in enumerate(CLASSES):
        folder_path = os.path.join(DATASET_PATH, class_name)
        if not os.path.exists(folder_path):
            print(f"Warning: Folder {folder_path} does not exist!")
            continue
            
        print(f"Processing class '{class_name}'...")
        
        for img_name in os.listdir(folder_path):
            try:
                img_path = os.path.join(folder_path, img_name)
                # Read image
                img_array = cv2.imread(img_path)
                
                if img_array is None:
                    print(f"Skipping corrupt image: {img_name}")
                    continue
                
                # Resize
                img_resized = cv2.resize(img_array, (IMG_SIZE, IMG_SIZE))
                
                # Append to list
                data.append(img_resized)
                labels.append(label_id)
                
            except Exception as e:
                print(f"Error processing {img_name}: {e}")

    # Convert to Numpy Arrays
    X = np.array(data)
    y = np.array(labels)
    
    print(f"Total images processed: {len(X)}")
    
    # 2. Normalization (0-1)
    print("Normalizing pixel values...")
    X = X / 255.0
    
    # 3. Train-Test Split
    print("Splitting data (80% Train, 20% Test)...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    print(f"Training set shape: {X_train.shape}")
    print(f"Testing set shape: {X_test.shape}")
    
    # 4. Save Processed Data
    if not os.path.exists(PROCESSED_DATA_PATH):
        os.makedirs(PROCESSED_DATA_PATH)
        
    print("Saving processed data...")
    np.save(os.path.join(PROCESSED_DATA_PATH, 'X_train.npy'), X_train)
    np.save(os.path.join(PROCESSED_DATA_PATH, 'X_test.npy'), X_test)
    np.save(os.path.join(PROCESSED_DATA_PATH, 'y_train.npy'), y_train)
    np.save(os.path.join(PROCESSED_DATA_PATH, 'y_test.npy'), y_test)
    
    print("Data Preprocessing Completed Successfully!")
    print(f"Saved to {PROCESSED_DATA_PATH}/")

if __name__ == "__main__":
    preprocess_data()
