import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import pickle
from models import build_custom_cnn, build_vgg16_model, build_resnet50_model

# Configuration
PROCESSED_DATA_PATH = 'processed_data'
MODELS_DIR = 'saved_models'
HISTORY_DIR = 'training_history'
EPOCHS = 20
BATCH_SIZE = 16

def load_data():
    print("Loading data...")
    X_train = np.load(os.path.join(PROCESSED_DATA_PATH, 'X_train.npy'))
    X_test = np.load(os.path.join(PROCESSED_DATA_PATH, 'X_test.npy'))
    y_train = np.load(os.path.join(PROCESSED_DATA_PATH, 'y_train.npy'))
    y_test = np.load(os.path.join(PROCESSED_DATA_PATH, 'y_test.npy'))
    print(f"Data loaded: Train {X_train.shape}, Test {X_test.shape}")
    return X_train, X_test, y_train, y_test

def train_model(model, model_name, X_train, y_train, X_test, y_test):
    print(f"\nStarting training for {model_name}...")
    
    # Checkpoint callback to save best model
    checkpoint_path = os.path.join(MODELS_DIR, f'{model_name}_best.h5')
    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        filepath=checkpoint_path,
        save_best_only=True,
        monitor='val_accuracy',
        mode='max',
        verbose=1
    )
    
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=5,
        restore_best_weights=True
    )

    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[checkpoint, early_stopping],
        verbose=1
    )
    
    # Save final model
    final_model_path = os.path.join(MODELS_DIR, f'{model_name}_final.h5')
    model.save(final_model_path)
    print(f"Models saved: {checkpoint_path} and {final_model_path}")
    
    # Save history
    history_path = os.path.join(HISTORY_DIR, f'{model_name}_history.pkl')
    with open(history_path, 'wb') as f:
        pickle.dump(history.history, f)
    print(f"History saved to {history_path}")
    
    return history

def plot_history(histories):
    plt.figure(figsize=(12, 5))
    
    # Accuracy Plot
    plt.subplot(1, 2, 1)
    for name, history in histories.items():
        plt.plot(history.history['val_accuracy'], label=f'{name} Val Acc')
    plt.title('Validation Accuracy Comparison')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    
    # Loss Plot
    plt.subplot(1, 2, 2)
    for name, history in histories.items():
        plt.plot(history.history['val_loss'], label=f'{name} Val Loss')
    plt.title('Validation Loss Comparison')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    
    plot_path = os.path.join(HISTORY_DIR, 'model_comparison.png')
    plt.savefig(plot_path)
    print(f"Comparison plot saved to {plot_path}")

def main():
    if not os.path.exists(MODELS_DIR):
        os.makedirs(MODELS_DIR)
    if not os.path.exists(HISTORY_DIR):
        os.makedirs(HISTORY_DIR)
        
    X_train, X_test, y_train, y_test = load_data()
    
    histories = {}
    
    # 1. Train Custom CNN
    cnn_model = build_custom_cnn(input_shape=X_train.shape[1:])
    histories['CNN'] = train_model(cnn_model, 'custom_cnn', X_train, y_train, X_test, y_test)
    
    # 2. Train VGG16
    vgg_model = build_vgg16_model(input_shape=X_train.shape[1:])
    histories['VGG16'] = train_model(vgg_model, 'vgg16', X_train, y_train, X_test, y_test)
    
    # 3. Train ResNet50
    resnet_model = build_resnet50_model(input_shape=X_train.shape[1:])
    histories['ResNet50'] = train_model(resnet_model, 'resnet50', X_train, y_train, X_test, y_test)
    
    # Plot comparison
    plot_history(histories)
    
    print("\nAll models trained successfully!")

if __name__ == "__main__":
    main()
