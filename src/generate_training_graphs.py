"""
Generate evaluation graphs: confusion matrix (gold model), accuracy/loss during training,
optional MAE, and ROC/AUC. Saves figures to disk (no Streamlit).

"""
import os
import pickle
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc

# ---------- Config ----------
PROCESSED_DATA_PATH = "processed_data"
MODELS_DIR = "saved_models"
HISTORY_DIR = "training_history"
RESULTS_DIR = "evaluation_results"
GOLD_MODEL_NAME = "custom_cnn"  # gold-stage / best model
CLASSES = ["No Tumor", "Tumor"]

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(HISTORY_DIR, exist_ok=True)


def load_test_data():
    X_test = np.load(os.path.join(PROCESSED_DATA_PATH, "X_test.npy"))
    y_test = np.load(os.path.join(PROCESSED_DATA_PATH, "y_test.npy"))
    return X_test, y_test


def load_gold_model():
    path = os.path.join(MODELS_DIR, f"{GOLD_MODEL_NAME}_best.h5")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Gold model not found: {path}")
    return tf.keras.models.load_model(path)


def load_training_history():
    path = os.path.join(HISTORY_DIR, f"{GOLD_MODEL_NAME}_history.pkl")
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


def plot_confusion_matrix_gold(y_true, y_pred, save_dir=RESULTS_DIR):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=CLASSES, yticklabels=CLASSES, ax=ax
    )
    ax.set_title("Confusion Matrix (GOLD Stage Model)")
    ax.set_ylabel("True Label")
    ax.set_xlabel("Predicted Label")
    plt.tight_layout()
    out = os.path.join(save_dir, "confusion_matrix_gold.png")
    plt.savefig(out)
    plt.close()
    print(f"Saved: {out}")


def plot_accuracy_during_training(save_dir=HISTORY_DIR):
    history = load_training_history()
    if history is None:
        print("No training history found; skip accuracy plot.")
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    epochs = range(1, len(history["accuracy"]) + 1)
    ax.plot(epochs, history["accuracy"], label="Train Accuracy", marker="o", markersize=3)
    if "val_accuracy" in history:
        ax.plot(epochs, history["val_accuracy"], label="Val Accuracy", marker="s", markersize=3)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_title("Model Accuracy During Training (GOLD Model)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    out = os.path.join(save_dir, "accuracy_during_training.png")
    plt.savefig(out)
    plt.close()
    print(f"Saved: {out}")


def plot_loss_during_training(save_dir=HISTORY_DIR):
    history = load_training_history()
    if history is None:
        print("No training history found; skip loss plot.")
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    epochs = range(1, len(history["loss"]) + 1)
    ax.plot(epochs, history["loss"], label="Train Loss", marker="o", markersize=3)
    if "val_loss" in history:
        ax.plot(epochs, history["val_loss"], label="Val Loss", marker="s", markersize=3)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss (Binary Cross-Entropy)")
    ax.set_title("Loss During Training (GOLD Model)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    out = os.path.join(save_dir, "loss_during_training.png")
    plt.savefig(out)
    plt.close()
    print(f"Saved: {out}")


def plot_mae_during_training(save_dir=HISTORY_DIR):
    """MAE during training (only if history contains 'mae' / 'val_mae')."""
    history = load_training_history()
    if history is None:
        print("No training history found; skip MAE plot.")
        return
    if "val_mae" not in history and "mae" not in history:
        print("MAE not in history (not computed during training); skip MAE plot.")
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    n = len(history.get("val_mae", history.get("mae", [])))
    epochs = range(1, n + 1)
    if "mae" in history:
        ax.plot(epochs, history["mae"], label="Train MAE", marker="o", markersize=3)
    if "val_mae" in history:
        ax.plot(epochs, history["val_mae"], label="Val MAE", marker="s", markersize=3)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean Absolute Error")
    ax.set_title("MAE During Training (GOLD Model)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    out = os.path.join(save_dir, "mae_during_training.png")
    plt.savefig(out)
    plt.close()
    print(f"Saved: {out}")


def plot_roc_and_auc(model, X_test, y_test, save_dir=RESULTS_DIR):
    y_prob = model.predict(X_test, verbose=0).flatten()
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC (AUC = {roc_auc:.3f})")
    ax.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve (GOLD Stage Model)")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    out = os.path.join(save_dir, "roc_curve_auc_gold.png")
    plt.savefig(out)
    plt.close()
    print(f"Saved: {out} (AUC = {roc_auc:.3f})")


def main():
    print("Loading test data and gold model...")
    X_test, y_test = load_test_data()
    model = load_gold_model()
    y_pred_prob = model.predict(X_test, verbose=0).flatten()
    y_pred = (y_pred_prob > 0.5).astype(int)

    print("Plotting confusion matrix (GOLD stage)...")
    plot_confusion_matrix_gold(y_test, y_pred)

    print("Plotting accuracy during training...")
    plot_accuracy_during_training()

    print("Plotting loss during training...")
    plot_loss_during_training()

    print("Plotting MAE during training (if available)...")
    plot_mae_during_training()

    print("Plotting ROC curve and AUC...")
    plot_roc_and_auc(model, X_test, y_test)

    print("Done. Check 'evaluation_results/' and 'training_history/' for graphs.")


if __name__ == "__main__":
    main()
