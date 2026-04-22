from __future__ import annotations

import os
import sys
from typing import Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

# Allow `import gradcam` when running `streamlit run src/app.py` from repo root
_SRC = os.path.dirname(os.path.abspath(__file__))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from gradcam import compute_gradcam, last_conv_layer_name, overlay_gradcam

# Configuration
MODEL_PATH = "saved_models/custom_cnn_best.h5"
IMG_SIZE = 224

# Page Config — wide layout for analysis + reference column
st.set_page_config(
    page_title="Neuro Vision - Brain Tumor Detector",
    page_icon="🧠",
    layout="wide",
)


@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None
    return tf.keras.models.load_model(MODEL_PATH)


model = load_model()


def prepare_mri(image: Image.Image) -> Tuple[np.ndarray, np.ndarray]:
    """Model input (1,H,W,3) float32 [0,1] and RGB uint8 (H,W,3) for display / Grad-CAM overlay."""
    img_array = np.array(image)
    if len(img_array.shape) == 2:
        img_array = cv2.cvtColor(img_array, cv2.COLOR_GRAY2RGB)
    resized = cv2.resize(img_array, (IMG_SIZE, IMG_SIZE))
    display_rgb = np.clip(resized, 0, 255).astype(np.uint8)
    normalized = resized.astype(np.float32) / 255.0
    batch = np.expand_dims(normalized, axis=0)
    return batch, display_rgb


def render_medical_disclaimer() -> None:
    st.warning(
        "**Medical disclaimer:** This app is for **demonstration only** and is **not** a "
        "diagnosis. MRI findings must be interpreted by a qualified radiologist or physician. "
        "Do not use this output to make treatment decisions."
    )


def render_gradcam_legend() -> None:
    st.subheader("Grad-CAM color guide")
    st.markdown(
        """
        - **Red / warm:** stronger influence on the model’s **tumor vs no-tumor** score at that location.
        - **Green:** medium influence.
        - **Blue / cool:** weaker influence for this decision.

        Grad-CAM highlights **where the network looked** for this screening task; it is **not** a map of pathology by color alone.
        """
    )


def render_brain_tumor_scope() -> None:
    st.subheader("What this screening covers")
    st.markdown(
        """
        - **Binary only:** presence of a **tumor pattern vs no tumor** on the single image you uploaded (same task as training).
        - **Not included (would need other data / models):** tumor **subtype** (e.g. glioma vs meningioma), **WHO grade**, **infiltration vs mass effect**, **multifocal disease**, **post-treatment change**, or **segmentation** (tumor boundary / volume).
        - **Clinical workup** for brain tumors typically uses **multiple MRI sequences**, sometimes **contrast**, **clinical history**, and often **histology** — none of that is replaced here.
        """
    )


def render_tumor_confidence_tiers(prob: float) -> None:
    """Confidence-tiered text when tumor is predicted (no duplicate disclaimer)."""
    pct = prob * 100
    if prob >= 0.9:
        st.markdown(
            f"**Model certainty:** **High** — about **{pct:.1f}%** on the tumor label. "
            "Strong network support for “tumor” on this slice; still requires clinical correlation."
        )
    elif prob >= 0.7:
        st.markdown(
            f"**Model certainty:** **Moderate** — about **{pct:.1f}%** on the tumor label. "
            "Treat as a signal to **confirm** with a specialist, not as proof of disease."
        )
    else:
        st.markdown(
            f"**Model certainty:** **Borderline** — about **{pct:.1f}%** on the tumor label "
            "(near the 0.5 threshold). **Expert review is especially important.**"
        )
    with st.expander('What “tumor detected” means here'):
        st.markdown(
            """
            - **Binary screening** on one image — not tumor **type**, **grade**, or **anatomy**.
            - Classifiers can be **wrong** (false positives and false negatives).
            - Use only as **supplementary** information alongside normal care pathways.
            """
        )


# UI Header
st.title("🧠 Neuro Vision")
st.subheader("Brain Tumor Detection using Deep Learning")
st.markdown(
    "Upload an MRI slice (JPG/PNG). The model performs **binary screening**; the dashboard adds "
    "**Grad-CAM** (where the CNN focuses) and notes what is **not** inferred."
)

uploaded_file = st.file_uploader("Choose an MRI Image...", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded MRI", use_container_width=True)

    if st.button("Analyze MRI"):
        if model is None:
            st.error("Model not found. Train the model and save `saved_models/custom_cnn_best.h5`.")
        else:
            with st.spinner("Analyzing..."):
                try:
                    processed_img, display_rgb = prepare_mri(image)
                    prediction = model.predict(processed_img, verbose=0)
                    prob = float(prediction[0][0])

                    label = "Tumor pattern favored" if prob > 0.5 else "No-tumor pattern favored"
                    confidence = prob if prob > 0.5 else 1 - prob

                    st.write("---")
                    if prob > 0.5:
                        st.error(f"**Screening result:** {label}")
                    else:
                        st.success(f"**Screening result:** {label}")

                    m1, m2, m3 = st.columns(3)
                    m1.metric("Tumor label probability", f"{prob * 100:.2f}%")
                    m2.metric("No-tumor probability", f"{(1 - prob) * 100:.2f}%")
                    m3.metric("Decision confidence", f"{confidence * 100:.2f}%")

                    st.info(
                        f"**Interpretation:** The model’s estimated chance that this image matches the "
                        f"**tumor** class is **{prob * 100:.2f}%** (threshold 50% for a positive screen)."
                    )

                    # --- Dashboard: analysis + reference ---
                    col_left, col_right = st.columns([1.25, 1], gap="large")

                    with col_left:
                        st.subheader("Image-level analysis")
                        try:
                            conv_name = last_conv_layer_name(model)
                            heatmap = compute_gradcam(
                                model, processed_img, conv_name, target_size=IMG_SIZE
                            )
                            overlay = overlay_gradcam(display_rgb, heatmap, alpha=0.45)
                            st.image(
                                overlay,
                                caption="Grad-CAM overlay (tumor vs no-tumor relevance map)",
                                use_container_width=True,
                            )
                        except Exception as ex:
                            st.warning(f"Grad-CAM could not be computed: {ex}")

                        if prob > 0.5:
                            st.markdown("##### Tumor-class screening detail")
                            render_tumor_confidence_tiers(prob)

                        with st.expander("Bar charts (class probabilities & confidence)"):
                            fig, ax = plt.subplots(figsize=(5, 2.5))
                            classes = ["No Tumor", "Tumor"]
                            probs = [1 - prob, prob]
                            colors = ["#2ecc71", "#e74c3c"]
                            bars = ax.bar(classes, [p * 100 for p in probs], color=colors)
                            ax.set_ylim(0, 105)
                            ax.set_ylabel("Probability (%)")
                            ax.set_title("Class probabilities")
                            for b in bars:
                                ax.text(
                                    b.get_x() + b.get_width() / 2,
                                    b.get_height() + 2,
                                    f"{b.get_height():.1f}%",
                                    ha="center",
                                    fontsize=10,
                                )
                            st.pyplot(fig)
                            plt.close(fig)

                            fig2, ax2 = plt.subplots(figsize=(5, 1.0))
                            prob_pct = prob * 100 if prob > 0.5 else (1 - prob) * 100
                            bar_color = "#e74c3c" if prob > 0.5 else "#2ecc71"
                            ax2.barh([0], [prob_pct], color=bar_color, height=0.45)
                            ax2.set_xlim(0, 100)
                            ax2.set_xlabel("Confidence (%)")
                            ax2.set_yticks([])
                            ax2.set_title(f"Decision confidence: {prob_pct:.1f}%")
                            st.pyplot(fig2)
                            plt.close(fig2)

                    with col_right:
                        render_medical_disclaimer()
                        render_gradcam_legend()
                        render_brain_tumor_scope()

                except Exception as e:
                    st.error(f"Error occurred: {e}")

st.sidebar.title("About")
st.sidebar.info(
    "Custom CNN trained for **binary** brain MRI screening (tumor vs no tumor). "
    "Grad-CAM shows spatial support for the tumor logit on the resized input."
)
st.sidebar.markdown("**Reported test accuracy (project):** ~90.2%")
