"""Checks for the training notebook."""

import csv
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "waste_classification_vgg16.ipynb"
CELLS = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
CODE = [(i, "".join(cell["source"])) for i, cell in enumerate(CELLS) if cell["cell_type"] == "code"]


def read_csv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_notebook_is_committed_without_outputs():
    assert not [i for i, cell in enumerate(CELLS) if cell.get("outputs")]


def test_every_code_cell_is_valid_python():
    for i, source in CODE:
        compile(source, f"cell {i}", "exec")


@pytest.mark.slow
def test_notebook_runs_end_to_end(tmp_path, monkeypatch):
    """Run every cell, but cut training to one batch per phase. The metrics it prints mean nothing."""
    import keras
    from PIL import Image

    from ecoclean import classifier

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MPLBACKEND", "Agg")
    real_fit = keras.Model.fit

    def one_step_fit(self, x, **kwargs):
        kwargs["epochs"] = 1
        kwargs["validation_data"] = kwargs["validation_data"].take(1)
        return real_fit(self, x.take(1), **kwargs)

    monkeypatch.setattr(keras.Model, "fit", one_step_fit)
    namespace = {"display": print}
    for i, source in CODE:
        exec(compile(source, f"cell {i}", "exec"), namespace)

    outputs = tmp_path / "outputs"
    assert (tmp_path / "ecoclean_results.zip").exists()
    assert namespace["phase2_start"] == 1.5, (
        "The fine-tuning marker must sit right after phase 1's last epoch"
    )

    # The published results still match what the notebook finds and quotes.
    assert read_csv(outputs / "removed_duplicates.csv") == read_csv(
        ROOT / "results" / "removed_duplicates.csv"
    )
    baseline = json.loads((ROOT / "results" / "v1_baseline.json").read_text(encoding="utf-8"))
    assert namespace["V1"].items() <= baseline.items()

    # The app can use the exported model as it is.
    assert json.loads((outputs / "class_names.json").read_text(encoding="utf-8")) == classifier.CLASS_NAMES
    monkeypatch.setattr(classifier, "MODEL_PATH", outputs / "model.keras")
    classifier.load_model.cache_clear()
    try:
        assert sum(classifier.classify(Image.new("RGB", (300, 120))).values()) == pytest.approx(1.0, abs=1e-5)
    finally:
        classifier.load_model.cache_clear()
