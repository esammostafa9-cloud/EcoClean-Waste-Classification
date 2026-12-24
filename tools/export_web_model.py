"""Convert a trained model.keras into TensorFlow.js files for the browser demo in site/.

    python tools/export_web_model.py model.keras --metrics results/test_metrics.json

Without --metrics the page says that the model has no final score yet.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import keras
import numpy as np

SITE_MODEL = Path(__file__).resolve().parents[1] / "site" / "model"


def browser_layers(model: keras.Model) -> list[tuple[dict, dict[str, np.ndarray]]]:
    """List the layers used for prediction as (TensorFlow.js layer, weights) pairs.

    Augmentation and dropout do nothing at prediction time. VGG16 preprocessing is in site/classifier.js.
    """
    layers = []

    def add(kind, name, weights=(), **config):
        entry = {"class_name": kind, "config": {"name": name, **config}}
        layers.append((entry, {key: np.asarray(value) for key, value in weights}))

    for layer in model.get_layer("vgg16").layers:
        if isinstance(layer, keras.layers.Conv2D):
            add(
                "Conv2D",
                layer.name,
                [("kernel", layer.kernel), ("bias", layer.bias)],
                filters=layer.filters,
                kernel_size=list(layer.kernel_size),
                padding="same",
                activation="relu",
            )
        elif isinstance(layer, keras.layers.MaxPooling2D):
            add("MaxPooling2D", layer.name, pool_size=[2, 2], strides=[2, 2])
    add("GlobalAveragePooling2D", "average")
    hidden = next(layer for layer in model.layers if isinstance(layer, keras.layers.Dense))
    norm = next(layer for layer in model.layers if isinstance(layer, keras.layers.BatchNormalization))
    output = model.get_layer("predictions")
    add("Dense", "hidden", [("kernel", hidden.kernel)], units=hidden.units, use_bias=False)
    add(
        "BatchNormalization",
        "norm",
        [
            ("gamma", norm.gamma),
            ("beta", norm.beta),
            ("moving_mean", norm.moving_mean),
            ("moving_variance", norm.moving_variance),
        ],
        epsilon=norm.epsilon,
    )
    add("Activation", "relu", activation="relu")
    add(
        "Dense",
        "predictions",
        [("kernel", output.kernel), ("bias", output.bias)],
        units=output.units,
        activation="softmax",
    )
    layers[0][0]["config"]["batch_input_shape"] = list(model.input_shape)
    return layers


def export(model: keras.Model, out_dir: Path, metrics: dict | None = None) -> int:
    """Write model.json, weights.bin and about.json. Return the size of the weights in bytes."""
    layers = browser_layers(model)
    specs, blob = [], bytearray()
    for layer, weights in layers:
        for key, value in weights.items():
            entry = {
                "name": f"{layer['config']['name']}/{key}",
                "shape": list(value.shape),
                "dtype": "float32",
            }
            # Convolution weights are nearly all of the download, so they are stored in half the space.
            if value.ndim == 4:
                entry["quantization"] = {"dtype": "float16", "original_dtype": "float32"}
            value = value.astype("<f2" if value.ndim == 4 else "<f4")
            if not np.isfinite(value).all():
                raise ValueError(f"{entry['name']} has values that cannot be stored")
            specs.append(entry)
            blob += value.tobytes()

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "weights.bin").write_bytes(blob)
    topology = {
        "class_name": "Sequential",
        "config": {"name": "ecoclean", "layers": [layer for layer, _ in layers]},
        "keras_version": "2",
        "backend": "tensorflow",
    }
    model_json = {"modelTopology": topology, "weightSpecs": specs}
    (out_dir / "model.json").write_text(json.dumps(model_json), encoding="utf-8")
    about = {"download_bytes": len(blob), "metrics": metrics}
    (out_dir / "about.json").write_text(json.dumps(about, indent=2) + "\n", encoding="utf-8")
    return len(blob)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("model", type=Path)
    parser.add_argument("--metrics", type=Path, help="test_metrics.json from the notebook's results")
    parser.add_argument("--out", type=Path, default=SITE_MODEL)
    args = parser.parse_args()
    metrics = json.loads(args.metrics.read_text(encoding="utf-8")) if args.metrics else None
    model = keras.models.load_model(args.model, compile=False, safe_mode=True)
    print(f"Wrote {export(model, args.out, metrics) / 1e6:.1f} MB to {args.out}")


if __name__ == "__main__":
    main()
