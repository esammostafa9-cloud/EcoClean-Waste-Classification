"""Tests for the classifier and the Gradio app, using a tiny stand-in model instead of trained weights."""

import urllib.request

import gradio as gr
import keras
import pytest
from PIL import Image

import app
from ecoclean import classifier


def save_model(path, n_classes=2, with_lambda=False):
    x = inputs = keras.Input((classifier.IMG_SIZE, classifier.IMG_SIZE, 3))
    if with_lambda:
        x = keras.layers.Lambda(lambda t: t * 1.0)(x)
    x = keras.layers.GlobalAveragePooling2D()(x)
    outputs = keras.layers.Dense(n_classes, activation="softmax")(x)
    keras.Model(inputs, outputs).save(path)


@pytest.fixture
def model_path(tmp_path, monkeypatch):
    path = tmp_path / "model.keras"
    monkeypatch.setattr(classifier, "MODEL_PATH", path)
    classifier.load_model.cache_clear()
    yield path
    classifier.load_model.cache_clear()


@pytest.mark.parametrize("mode", ["RGB", "RGBA", "L", "P"])
def test_returns_a_probability_per_class(model_path, mode):
    save_model(model_path)
    result = app.classify_waste(Image.new(mode, (300, 120)))
    assert list(result) == ["organic", "recyclable"]
    assert sum(result.values()) == pytest.approx(1.0, abs=1e-5)


def test_model_receives_raw_rgb_pixels(model_path, monkeypatch):
    save_model(model_path)
    batches = []
    predict = classifier.load_model().predict
    monkeypatch.setattr(
        classifier.load_model(), "predict", lambda x, **kw: batches.append(x.numpy()) or predict(x, **kw)
    )
    classifier.classify(Image.new("RGB", (300, 120), (255, 128, 0)))
    assert batches[0].shape == (1, classifier.IMG_SIZE, classifier.IMG_SIZE, 3)
    assert batches[0][0, 0, 0].tolist() == [255.0, 128.0, 0.0]


def test_missing_image_is_reported(model_path):
    with pytest.raises(gr.Error, match="upload an image"):
        app.classify_waste(None)


def test_missing_model_message_hides_local_paths(model_path):
    with pytest.raises(gr.Error, match="model.keras is missing") as error:
        app.classify_waste(Image.new("RGB", (10, 10)))
    assert str(model_path.parent) not in str(error.value)


@pytest.mark.parametrize("bad_model", [{"with_lambda": True}, {"n_classes": 3}])
def test_unsafe_or_mismatched_models_are_refused(model_path, bad_model):
    save_model(model_path, **bad_model)
    with pytest.raises(gr.Error, match="could not be loaded"):
        app.classify_waste(Image.new("RGB", (10, 10)))


def test_oversized_images_are_refused(tmp_path):
    path = tmp_path / "huge.png"
    limit, Image.MAX_IMAGE_PIXELS = Image.MAX_IMAGE_PIXELS, None
    try:
        Image.new("1", (7000, 6000)).save(path)
    finally:
        Image.MAX_IMAGE_PIXELS = limit
    with pytest.raises(Image.DecompressionBombError):
        Image.open(path)


def test_app_serves_its_page():
    _, url, _ = app.demo.launch(prevent_thread_lock=True, quiet=True)
    try:
        assert urllib.request.urlopen(url, timeout=30).status == 200
    finally:
        app.demo.close()
