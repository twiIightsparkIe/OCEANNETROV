import cv2
import numpy as np

METHODS = [
    "E0_original",
    "E1_gray_world",
    "E2_clahe",
    "E3_combined",
]


def validate_image(image):
    if image is None:
        raise ValueError("Image is None")

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected BGR image")

    if image.dtype != np.uint8:
        raise ValueError("Expected uint8 image")


def gray_world(image):
    validate_image(image)

    source = image.astype(np.float32)

    means = source.mean(axis=(0, 1))

    target = float(means.mean())

    gains = target / np.maximum(means, 1.0)

    # Limit excessive amplification.
    gains = np.clip(gains, 0.5, 2.0)

    corrected = source * gains.reshape(1, 1, 3)

    return np.clip(
        corrected, 0, 255
    ).astype(np.uint8)


def clahe_enhancement(image):
    validate_image(image)

    lab = cv2.cvtColor(
        image, cv2.COLOR_BGR2LAB
    )

    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8),
    )

    enhanced_l = clahe.apply(l)

    enhanced_lab = cv2.merge(
        (enhanced_l, a, b)
    )

    return cv2.cvtColor(
        enhanced_lab,
        cv2.COLOR_LAB2BGR,
    )


def enhance(image, method):
    validate_image(image)

    if method == "E0_original":
        result = image.copy()

    elif method == "E1_gray_world":
        result = gray_world(image)

    elif method == "E2_clahe":
        result = clahe_enhancement(image)

    elif method == "E3_combined":
        result = clahe_enhancement(
            gray_world(image)
        )

    else:
        raise ValueError(
            f"Unknown method: {method}"
        )

    assert result.shape == image.shape
    assert result.dtype == np.uint8

    return result


def image_statistics(image):
    validate_image(image)

    gray = cv2.cvtColor(
        image, cv2.COLOR_BGR2GRAY
    )

    means = image.mean(axis=(0, 1))

    return {
        "mean_blue": float(means[0]),
        "mean_green": float(means[1]),
        "mean_red": float(means[2]),
        "mean_brightness": float(gray.mean()),
        "global_contrast": float(gray.std()),
        "channel_mean_imbalance": float(
            means.max() - means.min()
        ),
        "dark_pixel_percent": float(
            np.mean(gray <= 5) * 100
        ),
        "bright_pixel_percent": float(
            np.mean(gray >= 250) * 100
        ),
    }


if __name__ == "__main__":
    rng = np.random.default_rng(42)

    dummy = rng.integers(
        0, 256,
        size=(640, 640, 3),
        dtype=np.uint8,
    )

    original = dummy.copy()

    print("=" * 70)
    print("OCEAN-NET — V3D ENHANCEMENT MODULE")
    print("=" * 70)

    for method in METHODS:
        result = enhance(dummy, method)

        assert result.shape == dummy.shape
        assert result.dtype == dummy.dtype
        assert np.array_equal(dummy, original)

        if method == "E0_original":
            assert np.array_equal(result, original)

        print(method, ": PASS")

    print("Source image preservation: PASS")
    print("Image dimensions preserved: PASS")
    print("Data type preserved: PASS")
    print("Neural network inference: NO")
    print("Retraining: NO")
    print("MODULE SELF-TEST COMPLETED")
