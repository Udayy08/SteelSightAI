
import cv2
import numpy as np
import tensorflow as tf


def _find_last_conv_layer(model):
    """Find the last Conv2D layer in the trained CNN."""

    conv_layers = [
        layer
        for layer in model.layers
        if isinstance(layer, tf.keras.layers.Conv2D)
    ]

    if not conv_layers:
        raise ValueError(
            "No Conv2D layer was found in the loaded model."
        )

    return conv_layers[-1].name


def generate_gradcam(model, image):
    """
    Generate Grad-CAM for the model's predicted class.

    Expected input:
        Shape: (1, 128, 128, 1)
        Type: float32
        Range: [0, 1]

    Returns:
        heatmap: Normalized 2D Grad-CAM heatmap.
        predictions: Model output scores for the input image.
    """

    image = np.asarray(image, dtype=np.float32)

    if image.shape != (1, 128, 128, 1):
        raise ValueError(
            "Invalid Grad-CAM input shape. "
            f"Expected (1, 128, 128, 1), received {image.shape}."
        )

    if not np.isfinite(image).all():
        raise ValueError(
            "Input image contains invalid numerical values."
        )

    if image.min() < 0 or image.max() > 1:
        raise ValueError(
            "Input image must be normalized to [0, 1]."
        )

    # Identify the final convolutional layer.
    last_conv_layer_name = _find_last_conv_layer(model)

    # Reconstruct the symbolic graph.
    # Compatible with the current Keras 3 setup.
    inputs = tf.keras.Input(shape=(128, 128, 1))

    x = inputs
    conv_outputs = None

    for layer in model.layers:
        x = layer(x)

        if layer.name == last_conv_layer_name:
            conv_outputs = x

    if conv_outputs is None:
        raise ValueError(
            f"Could not obtain output from layer "
            f"{last_conv_layer_name}."
        )

    grad_model = tf.keras.Model(
        inputs=inputs,
        outputs=[conv_outputs, x],
    )

    image_tensor = tf.convert_to_tensor(
        image,
        dtype=tf.float32,
    )

    # Forward pass and gradient calculation.
    with tf.GradientTape() as tape:

        conv_features, predictions = grad_model(
            image_tensor,
            training=False,
        )

        if predictions.shape.rank != 2:
            raise ValueError(
                "Expected model predictions with shape "
                "(batch_size, number_of_classes)."
            )

        if (
            predictions.shape[-1] is not None
            and predictions.shape[-1] < 2
        ):
            raise ValueError(
                "Model must output scores for at least two classes."
            )

        predicted_class = tf.argmax(
            predictions[0],
            output_type=tf.int32,
        )

        class_score = predictions[:, predicted_class]

    gradients = tape.gradient(
        class_score,
        conv_features,
    )

    if gradients is None:
        raise RuntimeError(
            "Gradients could not be calculated for Grad-CAM."
        )

    # Global average pooling of gradients.
    pooled_gradients = tf.reduce_mean(
        gradients,
        axis=(0, 1, 2),
    )

    conv_features = conv_features[0]

    # Weighted combination of feature maps.
    heatmap = tf.reduce_sum(
        conv_features * pooled_gradients,
        axis=-1,
    )

    # Retain positive activations.
    heatmap = tf.maximum(heatmap, 0)

    # Normalize safely.
    max_value = tf.reduce_max(heatmap)

    heatmap = heatmap / (
        max_value + tf.keras.backend.epsilon()
    )

    heatmap = heatmap.numpy()
    predictions = predictions.numpy()[0]

    if not np.isfinite(heatmap).all():
        raise RuntimeError(
            "Grad-CAM generated invalid heatmap values."
        )

    if not np.isfinite(predictions).all():
        raise RuntimeError(
            "Model generated invalid prediction values."
        )

    return heatmap, predictions


def resize_gradcam_heatmap(heatmap, target_shape):
    """Resize and validate a Grad-CAM heatmap."""

    if heatmap is None:
        raise ValueError("Grad-CAM heatmap is empty.")

    heatmap = np.asarray(heatmap, dtype=np.float32)

    if heatmap.ndim != 2 or heatmap.size == 0:
        raise ValueError(
            "Expected a non-empty two-dimensional heatmap."
        )

    if not np.isfinite(heatmap).all():
        raise ValueError(
            "Heatmap contains invalid numerical values."
        )

    if len(target_shape) != 2:
        raise ValueError(
            "target_shape must contain (height, width)."
        )

    target_height, target_width = target_shape

    if target_height <= 0 or target_width <= 0:
        raise ValueError(
            "Target height and width must be positive."
        )

    resized = cv2.resize(
        heatmap,
        (target_width, target_height),
        interpolation=cv2.INTER_LINEAR,
    )

    return np.clip(resized, 0, 1)


def create_gradcam_heatmap(heatmap, target_shape):
    """Create a Jet-colored standalone Grad-CAM heatmap."""

    resized = resize_gradcam_heatmap(
        heatmap,
        target_shape,
    )

    heatmap_uint8 = np.uint8(resized * 255)

    colored_heatmap = cv2.applyColorMap(
        heatmap_uint8,
        cv2.COLORMAP_JET,
    )

    return cv2.cvtColor(
        colored_heatmap,
        cv2.COLOR_BGR2RGB,
    )


def create_gradcam_overlay(original_gray, heatmap):
    """
    Create a colored Grad-CAM overlay on the original grayscale image.
    """

    if original_gray is None:
        raise ValueError("Original image is empty.")

    original_gray = np.asarray(original_gray)

    if original_gray.ndim != 2:
        raise ValueError(
            "Expected a two-dimensional grayscale image."
        )

    if original_gray.size == 0:
        raise ValueError("Original image is empty.")

    if not np.issubdtype(original_gray.dtype, np.number):
        raise ValueError(
            "Original image must contain numerical pixel values."
        )

    if not np.isfinite(original_gray).all():
        raise ValueError(
            "Original image contains invalid numerical values."
        )

    # Ensure an 8-bit grayscale display image.
    if original_gray.dtype != np.uint8:
        original_gray = np.clip(
            original_gray, 0, 255
        ).astype(np.uint8)

    original_rgb = cv2.cvtColor(
        original_gray,
        cv2.COLOR_GRAY2RGB,
    )

    colored_heatmap = create_gradcam_heatmap(
        heatmap,
        original_gray.shape,
    )

    overlay = cv2.addWeighted(
        original_rgb,
        0.6,
        colored_heatmap,
        0.4,
        0,
    )

    return overlay
