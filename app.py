
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from utils.image_quality import assess_image_quality

from utils.gradcam import (
    generate_gradcam,
    create_gradcam_heatmap,
    create_gradcam_overlay,
)


# ==========================================
# PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "steelsight_cnn.keras"

CLASS_NAMES = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
]

# Final application model: SteelSight AI V1.
CONFIDENCE_THRESHOLD = 0.75
IMAGE_SIZE = (128, 128)


# ==========================================
# STREAMLIT CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="SteelSight AI",
    page_icon="🏭",
    layout="wide",
)

st.title("🏭 SteelSight AI")

st.caption(
    "Explainable steel surface defect inspection "
    "with confidence-aware human review"
)


# ==========================================
# LOAD TRAINED V1 MODEL
# ==========================================

@st.cache_resource
def load_trained_model(model_path):
    import tensorflow as tf

    return tf.keras.models.load_model(
        model_path,
        compile=False,
    )


try:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    model = load_trained_model(str(MODEL_PATH))

    # Validate model input shape.
    expected_input_shape = (None, 128, 128, 1)

    if tuple(model.input_shape) != expected_input_shape:
        raise ValueError(
            f"Unexpected model input shape: {model.input_shape}. "
            f"Expected: {expected_input_shape}"
        )

    # Validate model output shape.
    if model.output_shape[-1] != len(CLASS_NAMES):
        raise ValueError(
            f"Model has {model.output_shape[-1]} output classes, "
            f"but {len(CLASS_NAMES)} class names were configured."
        )

except Exception as exc:
    st.error("Could not load the SteelSight AI V1 model.")
    st.exception(exc)
    st.stop()


# ==========================================
# IMAGE UPLOAD
# ==========================================

uploaded_file = st.file_uploader(
    "Upload a steel surface image",
    type=["jpg", "jpeg", "png", "bmp"],
)


if uploaded_file is not None:

    # Decode uploaded image.
    file_bytes = np.frombuffer(
        uploaded_file.getvalue(),
        dtype=np.uint8,
    )

    image_bgr = cv2.imdecode(
        file_bytes,
        cv2.IMREAD_COLOR,
    )

    if image_bgr is None:
        st.error(
            "The uploaded file could not be read as an image."
        )
        st.stop()

    # ==========================================
    # GRAYSCALE CONVERSION
    # ==========================================

    gray_image = cv2.cvtColor(
        image_bgr,
        cv2.COLOR_BGR2GRAY,
    )

    st.subheader("Uploaded image")

    st.image(
        gray_image,
        caption="Grayscale input used by the CNN",
        clamp=True,
    )

    # ==========================================
    # 1. IMAGE QUALITY ASSESSMENT
    # ==========================================

    quality = assess_image_quality(gray_image)

    st.subheader("1. Image quality assessment")

    q1, q2, q3 = st.columns(3)

    q1.metric(
        "Brightness",
        quality["brightness"],
    )

    q2.metric(
        "Blur score",
        quality["blur_score"],
    )

    q3.metric(
        "Quality status",
        quality["status"],
    )

    if quality["issues"]:

        st.warning(
            "Image quality requires review: "
            + "; ".join(quality["issues"])
        )

        st.info(
            "The CNN prediction was not run because the image "
            "failed the quality gate. Retake the image or send "
            "it for human inspection."
        )

        st.stop()

    else:
        st.success("Image quality checks passed.")

    # ==========================================
    # 2. IMAGE PREPROCESSING
    # ==========================================

    # Match the V1 training preprocessing:
    # grayscale -> resize -> normalize -> add batch/channel dimensions.

    resized = cv2.resize(
        gray_image,
        IMAGE_SIZE,
    )

    normalized = (
        resized.astype(np.float32) / 255.0
    )

    input_tensor = np.expand_dims(
        normalized,
        axis=(0, -1),
    )

    # ==========================================
    # 3. CNN PREDICTION + GRAD-CAM
    # ==========================================

    st.subheader("2. Defect classification")

    try:
        heatmap, predictions = generate_gradcam(
            model,
            input_tensor,
        )

    except Exception as exc:
        st.error(
            "Prediction or Grad-CAM generation failed."
        )
        st.exception(exc)
        st.stop()

    # Validate prediction output before using it.
    if (
        predictions.ndim != 1
        or len(predictions) != len(CLASS_NAMES)
        or not np.isfinite(predictions).all()
    ):
        st.error(
            "The model returned an invalid prediction output."
        )
        st.stop()

    predicted_index = int(
        np.argmax(predictions)
    )

    confidence = float(
        np.max(predictions)
    )

    predicted_class = CLASS_NAMES[predicted_index]

    p1, p2 = st.columns(2)

    p1.metric(
        "Predicted defect",
        predicted_class.replace("_", " ").title(),
    )

    p2.metric(
        "Model confidence",
        f"{confidence * 100:.2f}%",
    )

    # ==========================================
    # 4. CONFIDENCE-AWARE HUMAN REVIEW
    # ==========================================

    st.subheader("3. Inspection decision")

    if confidence < CONFIDENCE_THRESHOLD:

        decision = "HUMAN REVIEW REQUIRED"

        st.warning(
            f"{decision} — confidence is below "
            f"{CONFIDENCE_THRESHOLD * 100:.0f}%."
        )

        st.write(
            "Reason: Low model confidence."
        )

    else:

        decision = "PREDICTION ACCEPTED"

        st.success(
            f"{decision} — image quality and "
            "confidence checks passed."
        )

    st.caption(
        "The 75% threshold is a provisional screening setting. "
        "Softmax confidence is not a calibrated probability. "
        "Prediction accepted means the prediction passed this "
        "prototype's screening rules; it is not a certification "
        "that the steel is defect-free or suitable for production."
    )

    # ==========================================
    # 5. GRAD-CAM EXPLANATION
    # ==========================================

    st.subheader("4. Grad-CAM explanation")

    # Generate a colorized heatmap matching the original image size.
    gradcam_colored = create_gradcam_heatmap(
        heatmap,
        gray_image.shape,
    )

    # Generate the heatmap overlay.
    overlay = create_gradcam_overlay(
        gray_image,
        heatmap,
    )

    # Display all three visualizations.
    c1, c2, c3 = st.columns(3)

    with c1:
        st.image(
            gray_image,
            caption="Original image",
            clamp=True,
            use_container_width=True,
        )

    with c2:
        st.image(
            gradcam_colored,
            caption="Grad-CAM heatmap",
            use_container_width=True,
        )

    with c3:
        st.image(
            overlay,
            caption="Grad-CAM overlay",
            use_container_width=True,
        )

    st.caption(
        "Grad-CAM highlights image regions that influenced "
        "the selected class score. It is a coarse explanation "
        "aid, not proof that the model is correct or that the "
        "defect has been precisely localized."
    )
