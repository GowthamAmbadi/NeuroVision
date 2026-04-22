import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Configuration
DATASET_PATH = 'brain_tumor_dataset'
OUTPUT_DIR = 'augmentation_samples'
CLASSES = ['yes', 'no']

def simulate_augmentation():
    print("Simulating Data Augmentation...")
    
    # Create output directory
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
    
    # Initialize Generator
    datagen = ImageDataGenerator(
        rotation_range=20,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True,
        fill_mode='nearest'
    )
    
    # Pick a random image from 'yes' class
    yes_path = os.path.join(DATASET_PATH, 'yes')
    if not os.path.exists(yes_path): 
        print(f"Path not found: {yes_path}")
        return

    sample_img_name = os.listdir(yes_path)[0]
    img_path = os.path.join(yes_path, sample_img_name)
    
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) # Convert to RGB
    img = cv2.resize(img, (224, 224))
    
    # Reshape to (1, 224, 224, 3)
    x = img.reshape((1,) + img.shape)
    
    # Generate batches
    i = 0
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    axes = axes.flatten()
    
    # Original
    axes[0].imshow(img)
    axes[0].set_title("Original")
    axes[0].axis('off')
    
    # Augmented
    print("Generating augmented samples...")
    for batch in datagen.flow(x, batch_size=1):
        ax = axes[i+1]
        aug_img = batch[0].astype('uint8')
        ax.imshow(aug_img)
        ax.set_title(f"Augmented {i+1}")
        ax.axis('off')
        
        i += 1
        if i >= 5: # Generate 5 augmented versions (plus 1 original = 6 plots)
            break
            
    plt.tight_layout()
    save_path = os.path.join(OUTPUT_DIR, 'augmentation_preview.png')
    plt.savefig(save_path)
    print(f"Augmentation preview saved to: {save_path}")

if __name__ == "__main__":
    simulate_augmentation()
