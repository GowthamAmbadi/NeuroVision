import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# Configuration
PROCESSED_DATA_PATH = 'processed_data'
MODELS_DIR = 'saved_models'
RESULTS_DIR = 'evaluation_results'
CLASSES = ['No Tumor', 'Tumor']

def load_data():
    print("Loading test data...")
    X_test = np.load(os.path.join(PROCESSED_DATA_PATH, 'X_test.npy'))
    y_test = np.load(os.path.join(PROCESSED_DATA_PATH, 'y_test.npy'))
    print(f"Test data loaded: {X_test.shape}")
    return X_test, y_test

def evaluate_model(model_path, X_test, y_test, model_name):
    print(f"\nEvaluating {model_name}...")
    
    try:
        model = tf.keras.models.load_model(model_path)
    except Exception as e:
        print(f"Error loading {model_name}: {e}")
        return None

    # Predict
    y_pred_prob = model.predict(X_test)
    y_pred = (y_pred_prob > 0.5).astype(int).flatten()
    
    # Metrics
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    print(f"{model_name} Results:")
    print(f"Accuracy: {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall: {rec:.4f}")
    print(f"F1-Score: {f1:.4f}")
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=CLASSES, yticklabels=CLASSES)
    plt.title(f'Confusion Matrix - {model_name}')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    
    save_path = os.path.join(RESULTS_DIR, f'confusion_matrix_{model_name}.png')
    plt.savefig(save_path)
    print(f"Confusion matrix saved to {save_path}")
    plt.close()
    
    return {
        'Model': model_name,
        'Accuracy': acc,
        'Precision': prec,
        'Recall': rec,
        'F1-Score': f1
    }

def main():
    if not os.path.exists(RESULTS_DIR):
        os.makedirs(RESULTS_DIR)
        
    X_test, y_test = load_data()
    
    models_to_evaluate = [
        ('Custom CNN', 'custom_cnn_best.h5'),
        ('VGG16', 'vgg16_best.h5'),
        ('ResNet50', 'resnet50_best.h5')
    ]
    
    results = []
    
    for name, filename in models_to_evaluate:
        path = os.path.join(MODELS_DIR, filename)
        if os.path.exists(path):
            res = evaluate_model(path, X_test, y_test, name)
            if res:
                results.append(res)
        else:
            print(f"Model file not found: {path}")

    # Final Comparison
    print("\n" + "="*40)
    print("FINAL MODEL COMPARISON")
    print("="*40)
    print(f"{'Model':<15} | {'Acc':<8} | {'Prec':<8} | {'Rec':<8} | {'F1':<8}")
    print("-" * 55)
    
    best_model = None
    best_f1 = -1
    
    for res in results:
        print(f"{res['Model']:<15} | {res['Accuracy']:.4f}   | {res['Precision']:.4f}   | {res['Recall']:.4f}   | {res['F1-Score']:.4f}")
        if res['F1-Score'] > best_f1:
            best_f1 = res['F1-Score']
            best_model = res['Model']
            
    print("-" * 55)
    print(f"🏆 Best Performing Model (based on F1-Score): {best_model}")
    print("="*40)

if __name__ == "__main__":
    main()
