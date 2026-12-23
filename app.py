"""Gradio demo for the EcoClean waste classifier."""

from __future__ import annotations

import json
import logging
from functools import lru_cache
from pathlib import Path

import gradio as gr
import keras
import numpy as np
import tensorflow as tf
from PIL import Image

# Guard against decompression bombs. Pillow raises an error above twice this many pixels.
Image.MAX_IMAGE_PIXELS = 20_000_000

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model.keras"
CLASS_NAMES = json.loads((ROOT / "class_names.json").read_text(encoding="utf-8"))
IMG_SIZE = 224

log = logging.getLogger("ecoclean")


@lru_cache(maxsize=1)
def get_model() -> keras.Model:
    # safe_mode refuses model files that carry arbitrary Python code.
    model = keras.models.load_model(MODEL_PATH, compile=False, safe_mode=True)
    if model.output_shape[-1] != len(CLASS_NAMES):
        raise ValueError("The model's outputs do not match class_names.json")
    return model


def classify_waste(image: Image.Image | None) -> dict[str, float]:
    """Return the probability of each class for one image."""
    if image is None:
        raise gr.Error("Please upload an image first.")
    if not MODEL_PATH.exists():
        raise gr.Error("model.keras is missing. Export it from the notebook and place it next to app.py.")
    try:
        model = get_model()
    except Exception as exc:
        # Details go to the server log only, so visitors never see local paths.
        log.exception("Could not load the model")
        raise gr.Error("The model could not be loaded. See the server log for details.") from exc

    # The model expects raw 0-255 RGB pixels: VGG16 preprocessing is one of its layers.
    pixels = np.asarray(image.convert("RGB"), dtype=np.float32)
    batch = tf.image.resize(pixels, [IMG_SIZE, IMG_SIZE])[tf.newaxis]
    probs = model.predict(batch, verbose=0)[0]
    return {name: float(p) for name, p in zip(CLASS_NAMES, probs, strict=True)}


with gr.Blocks(title="EcoClean") as demo:
    gr.Markdown(
        "# EcoClean\n"
        "Upload a photo of a waste item to see whether the model considers it **organic** or **recyclable**. "
        "This is an educational demo, not a guide to your local recycling rules."
    )
    with gr.Row():
        image_input = gr.Image(type="pil", image_mode="RGB", label="Waste photo")
        output = gr.Label(num_top_classes=2, label="Prediction")
    gr.Button("Classify", variant="primary").click(classify_waste, inputs=image_input, outputs=output)

demo.queue(default_concurrency_limit=2, max_size=20)

if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft(primary_hue="green"), max_file_size="10mb")
