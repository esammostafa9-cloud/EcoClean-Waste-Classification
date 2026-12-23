"""Load the trained model and classify images. This module has no web code."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf
from PIL import Image

PACKAGE_DIR = Path(__file__).resolve().parent
MODEL_PATH = PACKAGE_DIR.parent / "model.keras"
CLASS_NAMES = json.loads((PACKAGE_DIR / "class_names.json").read_text(encoding="utf-8"))
IMG_SIZE = 224


@lru_cache(maxsize=1)
def load_model() -> keras.Model:
    """Load the model once and reuse it."""
    # safe_mode refuses model files that carry arbitrary Python code.
    model = keras.models.load_model(MODEL_PATH, compile=False, safe_mode=True)
    if model.output_shape[-1] != len(CLASS_NAMES):
        raise ValueError("The model's outputs do not match class_names.json")
    return model


def classify(image: Image.Image) -> dict[str, float]:
    """Return the probability of each class for one image."""
    # The model expects raw 0-255 RGB pixels: VGG16 preprocessing is one of its layers.
    pixels = np.asarray(image.convert("RGB"), dtype=np.float32)
    batch = tf.image.resize(pixels, [IMG_SIZE, IMG_SIZE])[tf.newaxis]
    probs = load_model().predict(batch, verbose=0)[0]
    return {name: float(p) for name, p in zip(CLASS_NAMES, probs, strict=True)}
