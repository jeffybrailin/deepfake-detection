import numpy as np
import pytest

from src.preprocessing import (
    PreprocessSpec,
    baseline_spec,
    bgr_to_rgb,
    prepare_model_input,
    rgb_to_bgr,
)


def test_bgr_to_rgb_channel_order():
    bgr = np.zeros((6, 5, 3), dtype=np.uint8)
    bgr[:, :, 0] = 10
    bgr[:, :, 1] = 20
    bgr[:, :, 2] = 30
    rgb = bgr_to_rgb(bgr)
    assert rgb.shape == (6, 5, 3)
    assert rgb[0, 0].tolist() == [30, 20, 10]
    assert rgb_to_bgr(rgb)[0, 0].tolist() == [10, 20, 30]


def test_resize_and_dtype_contract():
    spec = baseline_spec((224, 224))
    image = np.zeros((30, 40, 3), dtype=np.uint8)
    batch = prepare_model_input(image, spec)
    assert batch.shape == (1, 224, 224, 3)
    assert batch.dtype == np.float32
    assert np.isfinite(batch).all()


def test_internal_rescaling_keeps_pixel_range():
    white = np.full((18, 19, 3), 255, dtype=np.uint8)
    batch = prepare_model_input(white, baseline_spec())
    assert float(batch.max()) == pytest.approx(255.0, abs=1.0)
    assert float(batch.min()) == pytest.approx(255.0, abs=1.0)


def test_divide_255_is_applied_once_for_external_models():
    spec = PreprocessSpec(
        image_size=(32, 32),
        color="RGB",
        dtype="float32",
        pixel_min=0.0,
        pixel_max=1.0,
        scale_mode="divide_255",
        internal_rescaling=False,
        applied_external_normalization=True,
    )
    white = np.full((8, 8, 3), 255, dtype=np.uint8)
    batch = prepare_model_input(white, spec)
    assert float(batch.max()) == pytest.approx(1.0, abs=1e-5)


def test_xception_preprocess_matches_official_range():
    spec = PreprocessSpec(
        image_size=(32, 32),
        color="RGB",
        dtype="float32",
        pixel_min=-1.0,
        pixel_max=1.0,
        scale_mode="xception",
        internal_rescaling=False,
        applied_external_normalization=True,
    )
    white = np.full((8, 8, 3), 255, dtype=np.uint8)
    black = np.zeros((8, 8, 3), dtype=np.uint8)
    assert float(prepare_model_input(white, spec).max()) == pytest.approx(1.0, abs=1e-5)
    assert float(prepare_model_input(black, spec).min()) == pytest.approx(-1.0, abs=1e-5)


def test_pixel_space_normalization_is_not_divided_again():
    tensorflow = pytest.importorskip("tensorflow")
    from src.preprocessing import infer_spec_from_model, model_expects_unnormalized_pixels

    inputs = tensorflow.keras.Input(shape=(8, 8, 3))
    normalized = tensorflow.keras.layers.Normalization(
        mean=[0.485 * 255, 0.456 * 255, 0.406 * 255],
        variance=[(0.229 * 255) ** 2, (0.224 * 255) ** 2, (0.225 * 255) ** 2],
    )(inputs)
    model = tensorflow.keras.Model(inputs, normalized)
    assert model_expects_unnormalized_pixels(model)
    spec = infer_spec_from_model(model, image_size=(8, 8))
    assert spec.scale_mode == "model_internal"
    assert spec.applied_external_normalization is False
    white = np.full((8, 8, 3), 255, dtype=np.uint8)
    assert float(prepare_model_input(white, spec).max()) > 200


def test_convnext_preprocess_input_does_not_change_pixels():
    pytest.importorskip("tensorflow")
    from keras.applications.convnext import preprocess_input

    values = np.array([[0.0, 127.0, 255.0]], dtype=np.float32)
    assert np.allclose(preprocess_input(values), values)


def test_same_tensor_is_identical():
    spec = baseline_spec((16, 16))
    image = np.arange(12 * 9 * 3, dtype=np.uint8).reshape(12, 9, 3)
    first = prepare_model_input(image, spec)
    second = prepare_model_input(image, spec)
    assert np.array_equal(first, second)
