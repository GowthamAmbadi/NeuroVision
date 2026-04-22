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
REPORT_FILE = os.path.join(RESULTS_DIR, 'evaluation_report.md')

def load_data():
    X_test = np.load(os.path.join(PROCESSED_DATA_PATH, 'X_test.npy'))
    y_test = np.load(os.path.join(PROCESSED_DATA_PATH, 'y_test.npy'))
    return X_test, y_test

def evaluate_model(model_path, X_test, y_test, model_name):
    try:
        model = tf.keras.models.load_model(model_path)
    except Exception as e:
        return None

    # Predict
    y_pred_prob = model.predict(X_test, verbose=0)
    y_pred = (y_pred_prob > 0.5).astype(int).flatten()
    
    # Metrics
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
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

    # Write Report
    with open(REPORT_FILE, 'w', encoding='utf-8') as f:
        f.write("# Model Evaluation Report\n\n")
        f.write(f"| Model | Accuracy | Precision | Recall | F1-Score |\n")
        f.write(f"|-------|----------|-----------|--------|----------|\n")
        
        best_model = None
        best_f1 = -1
        
        for res in results:
            f.write(f"| {res['Model']} | {res['Accuracy']:.4f} | {res['Precision']:.4f} | {res['Recall']:.4f} | {res['F1-Score']:.4f} |\n")
            if res['F1-Score'] > best_f1:
                best_f1 = res['F1-Score']
                best_model = res['Model']
        
        f.write(f"\n\n**🏆 Best Performing Model:** {best_model} (F1: {best_f1:.4f})\n")
    
    print(f"Report written to {REPORT_FILE}")

if __name__ == "__main__":
    main()
