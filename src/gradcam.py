"""
Grad-CAM for binary Keras CNNs (e.g. Custom CNN last Conv2D before Flatten).
Heatmap shows which spatial locations most influenced the tumor logit.
"""
from __future__ import annotations

import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model


def last_conv_layer_name(model: tf.keras.Model) -> str:
    for layer in reversed(model.layers):
        if layer.__class__.__name__ == "Conv2D":
            return layer.name
    raise ValueError("No Conv2D layer found for Grad-CAM")


def compute_gradcam(
    model: tf.keras.Model,
    img_batch: np.ndarray,
    last_layer_name: str,
    target_size: int = 224,
) -> np.ndarray:
    """
    img_batch: float32 (1, H, W, 3) in [0, 1], same as training.
    Returns heatmap (target_size, target_size) float in [0, 1].
    """
    grad_model = Model(
        [model.inputs],
        [model.get_layer(last_layer_name).output, model.output],
        trainable=False,
    )

    img_tensor = tf.convert_to_tensor(img_batch, dtype=tf.float32)

    with tf.GradientTape() as tape:
        conv_out, preds = grad_model(img_tensor)
        # Binary tumor probability (sigmoid output)
        class_channel = preds[:, 0]

    grads = tape.gradient(class_channel, conv_out)
    if grads is None:
        return np.zeros((target_size, target_size), dtype=np.float32)

    pooled_grads = tf.reduce_mean(grads, axis=(1, 2))  # (1, C)
    conv_np = conv_out[0].numpy()
    wg = pooled_grads[0].numpy()
    heatmap = np.zeros(conv_np.shape[:2], dtype=np.float32)
    for i in range(wg.shape[0]):
        heatmap += wg[i] * conv_np[:, :, i]

    heatmap = np.maximum(heatmap, 0)
    if heatmap.max() > 0:
        heatmap /= heatmap.max()

    heatmap = cv2.resize(heatmap, (target_size, target_size))
    return heatmap.astype(np.float32)


def overlay_gradcam(
    rgb_uint8: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.45,
) -> np.ndarray:
    """rgb_uint8 (H,W,3), heatmap (H,W) in [0,1]. Returns RGB uint8 overlay."""
    hm = np.uint8(255 * np.clip(heatmap, 0, 1))
    jet_bgr = cv2.applyColorMap(hm, cv2.COLORMAP_JET)
    jet_rgb = cv2.cvtColor(jet_bgr, cv2.COLOR_BGR2RGB)
    base = rgb_uint8.astype(np.float32)
    blend = alpha * jet_rgb + (1.0 - alpha) * base
    return np.clip(blend, 0, 255).astype(np.uint8)
