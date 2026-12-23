"""Checks for the training notebook."""

import json
from pathlib import Path

import pytest

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "waste_classification_vgg16.ipynb"
CELLS = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
CODE = [(i, "".join(cell["source"])) for i, cell in enumerate(CELLS) if cell["cell_type"] == "code"]


def test_notebook_is_committed_without_outputs():
    assert not [i for i, cell in enumerate(CELLS) if cell.get("outputs")]


def test_every_code_cell_is_valid_python():
    for i, source in CODE:
        compile(source, f"cell {i}", "exec")


@pytest.mark.slow
def test_notebook_runs_end_to_end(tmp_path, monkeypatch):
    """Run every cell, but cut training to one batch per phase. The metrics it prints mean nothing."""
    import keras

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

    assert (tmp_path / "outputs" / "model.keras").exists()
    assert (tmp_path / "ecoclean_results.zip").exists()
