
import cv2
import numpy as np


def assess_image_quality(image):
    """
    Assess image brightness and sharpness.

    Provisional prototype thresholds:
        Brightness < 40: Too dark
        Brightness > 220: Too bright
        Laplacian variance < 30: Potentially blurry

    These are heuristic thresholds, not industrial standards.

    Returns:
        Dictionary containing brightness, blur_score,
        status, and detected issues.
    """

    if image is None:
        raise ValueError(
            "Input image is empty."
        )

    image = np.asarray(image)

    if image.size == 0:
        raise ValueError(
            "Input image contains no pixel data."
        )

    if not np.issubdtype(image.dtype, np.number):
        raise ValueError(
            "Image must contain numerical pixel values."
        )

    if not np.isfinite(image).all():
        raise ValueError(
            "Image contains invalid numerical values."
        )

    # Convert color image to grayscale if required.
    if image.ndim == 3:

        if image.shape[2] == 3:
            gray = cv2.cvtColor(
                image,
                cv2.COLOR_BGR2GRAY,
            )

        elif image.shape[2] == 4:
            gray = cv2.cvtColor(
                image,
                cv2.COLOR_BGRA2GRAY,
            )

        else:
            raise ValueError(
                "Unsupported image channel configuration."
            )

    elif image.ndim == 2:
        gray = image.copy()

    else:
        raise ValueError(
            "Expected a grayscale or color image."
        )

    # OpenCV Laplacian and thresholds are intended
    # for ordinary 8-bit image pixel values.
    if gray.dtype != np.uint8:
        gray = np.clip(
            gray, 0, 255
        ).astype(np.uint8)

    # Calculate image quality measurements.
    brightness = float(
        np.mean(gray)
    )

    blur_score = float(
        cv2.Laplacian(
            gray,
            cv2.CV_64F,
        ).var()
    )

    issues = []

    # Brightness assessment.
    if brightness < 40:
        issues.append(
            "Image is too dark"
        )

    elif brightness > 220:
        issues.append(
            "Image is too bright"
        )

    # Blur assessment.
    if blur_score < 30:
        issues.append(
            "Image may be blurry"
        )

    status = (
        "REVIEW REQUIRED"
        if issues
        else "QUALITY ACCEPTABLE"
    )

    return {
        "brightness": round(brightness, 2),
        "blur_score": round(blur_score, 2),
        "status": status,
        "issues": issues,
    }
