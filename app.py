"""Gradio web app for the EcoClean waste classifier."""

from __future__ import annotations

import logging

import gradio as gr
from PIL import Image

from ecoclean import classifier

# Guard against decompression bombs. Pillow raises an error above twice this many pixels.
Image.MAX_IMAGE_PIXELS = 20_000_000

log = logging.getLogger("ecoclean")


def classify_waste(image: Image.Image | None) -> dict[str, float]:
    """Classify an uploaded photo, turning failures into messages that are safe to show visitors."""
    if image is None:
        raise gr.Error("Please upload an image first.")
    if not classifier.MODEL_PATH.exists():
        raise gr.Error("model.keras is missing. Export it from the notebook and place it next to app.py.")
    try:
        classifier.load_model()
    except Exception as exc:
        # Details go to the server log only, so visitors never see local paths.
        log.exception("Could not load the model")
        raise gr.Error("The model could not be loaded. See the server log for details.") from exc
    return classifier.classify(image)


# Uploads are checked for deletion every 10 minutes and removed once they are an hour old.
with gr.Blocks(title="EcoClean", analytics_enabled=False, delete_cache=(600, 3600)) as demo:
    gr.Markdown(
        "# EcoClean\n"
        "Upload a photo of a waste item to see whether the model considers it **organic** or **recyclable**. "
        "This is an educational demo, not a guide to your local recycling rules."
    )
    with gr.Row():
        image_input = gr.Image(type="pil", image_mode="RGB", label="Waste photo")
        output = gr.Label(num_top_classes=2, label="Prediction")
    gr.Button("Classify", variant="primary").click(classify_waste, inputs=image_input, outputs=output)
    # Clear the old prediction when the photo changes, so it is never shown next to the wrong photo.
    image_input.change(lambda: None, outputs=output, queue=False, api_visibility="private")

demo.queue(default_concurrency_limit=2, max_size=20)

if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft(primary_hue="green"), max_file_size="10mb", run_history=False)
