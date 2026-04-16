"""Model loading and image prediction utilities for the Trash Classifier."""

from __future__ import annotations

from functools import lru_cache
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


# Define the class labels in the same order used during training.
CLASS_NAMES = np.array(["cardboard", "glass", "metal", "paper", "plastic", "trash"])

# Paths where the exported model files are expected to be found.
# The repository stores exported models directly under the project root.
MODEL_DIR = Path(__file__).resolve().parents[1] / "saved_models"
MODEL_KERAS_PATH = MODEL_DIR / "MobileNetV2_6class.keras"
MODEL_SAVEDMODEL_PATH = MODEL_DIR / "MobileNetV2_6class_savedmodel"


@lru_cache(maxsize=1)
def _load_model():
    """Load the trained TensorFlow model from disk and cache it for reuse."""
    import tensorflow as tf

    if MODEL_KERAS_PATH.exists():
        return tf.keras.models.load_model(MODEL_KERAS_PATH)
    if MODEL_SAVEDMODEL_PATH.exists():
        return tf.keras.models.load_model(MODEL_SAVEDMODEL_PATH)

    raise FileNotFoundError(
        "No exported 6-class model found. Expected one of:\n"
        f"- {MODEL_KERAS_PATH}\n"
        f"- {MODEL_SAVEDMODEL_PATH}\n"
        "Run training/export first."
    )


@lru_cache(maxsize=1)
def get_class_names() -> np.ndarray:
    """Return the static list of class names for the API and frontend."""
    return CLASS_NAMES


def _preprocess_pil(img: Image.Image) -> np.ndarray:
    """Convert a PIL image to the model input format used during training."""
    import tensorflow as tf

    img = ImageOps.exif_transpose(img)
    img = img.convert("RGB").resize((224, 224))
    x = np.asarray(img, dtype=np.float32)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
    x = np.expand_dims(x, axis=0)  # (1,224,224,3)
    return x


def predict_image_bytes(image_bytes: bytes) -> np.ndarray:
    """Run a prediction for an uploaded image and return class probabilities."""
    import tensorflow as tf

    img = Image.open(BytesIO(image_bytes))
    x = _preprocess_pil(img)
    model = _load_model()
    probs = np.asarray(model.predict(x, verbose=0)).reshape(-1).astype(np.float32, copy=False)

    class_names = get_class_names()
    if probs.shape[0] != len(class_names):
        raise ValueError(
            f"Unexpected model output shape {probs.shape}; expected {len(class_names)} classes."
        )
    return probs
