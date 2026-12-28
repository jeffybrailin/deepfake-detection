"""One preprocessing path for training, validation, testing, and inference.

The baseline model contains layers.Rescaling(1/255). Its inputs must be RGB
float32 values in 0-255. Dividing by 255 before that layer feeds the network
near-zero pixels and is the bug this module exists to prevent.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np

from config import DEFAULT_IMAGE_SIZE


@dataclass(frozen=True)
class PreprocessSpec:
    image_size: tuple[int, int]
    color: str
    dtype: str
    pixel_min: float
    pixel_max: float
    # model_internal: the network rescales. Do not scale again.
    # divide_255: caller scales once to 0-1.
    # xception: official (x / 127.5) - 1, applied once.
    # keras_preprocess: apply the named keras.applications preprocess once.
    scale_mode: str
    keras_preprocess: str | None = None
    internal_rescaling: bool = False
    applied_external_normalization: bool = False

    def to_dict(self) -> dict:
        data = asdict(self)
        data["image_size"] = list(self.image_size)
        return data


def baseline_spec(image_size: tuple[int, int] = DEFAULT_IMAGE_SIZE) -> PreprocessSpec:
    return PreprocessSpec(
        image_size=tuple(image_size),
        color="RGB",
        dtype="float32",
        pixel_min=0.0,
        pixel_max=255.0,
        scale_mode="model_internal",
        internal_rescaling=True,
        applied_external_normalization=False,
    )


def bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected an HWC BGR image with 3 channels.")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def rgb_to_bgr(image: np.ndarray) -> np.ndarray:
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected an HWC RGB image with 3 channels.")
    return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)


def _tensorflow():
    try:
        import tensorflow as tf

        return tf
    except ImportError:
        return None


def resize_bilinear(image: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Bilinear resize. size is (height, width).

    TensorFlow's resize is used when TensorFlow is installed so inference
    matches tf.image.resize, which is what image_dataset_from_directory used
    to train the baseline. OpenCV is the fallback.
    """

    height, width = int(size[0]), int(size[1])
    tf = _tensorflow()
    if tf is not None:
        resized = tf.image.resize(
            tf.convert_to_tensor(image),
            (height, width),
            method="bilinear",
        )
        return np.asarray(resized)
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)


def iter_layers(model):
    layers = getattr(model, "layers", None)
    if not layers:
        return
    for layer in layers:
        yield layer
        yield from iter_layers(layer)


def _scale_value(layer) -> float | None:
    scale = getattr(layer, "scale", None)
    if scale is None:
        return None
    array = np.array(scale).astype(np.float64).reshape(-1)
    if array.size == 0:
        return None
    return float(array[0])


def _max_abs(value) -> float | None:
    if value is None:
        return None
    try:
        array = np.array(value).astype(np.float64).reshape(-1)
    except (TypeError, ValueError):
        return None
    if array.size == 0 or not np.isfinite(array).all():
        return None
    return float(np.max(np.abs(array)))


def model_has_input_rescaling(model) -> bool:
    for layer in iter_layers(model):
        if layer.__class__.__name__ == "Rescaling":
            return True
    return False


def model_expects_unnormalized_pixels(model) -> bool:
    """True when the graph consumes RGB values near the 0-255 range.

    That covers Rescaling(1/255) and ConvNeXt PreStem, whose Normalization
    mean is ImageNet statistics multiplied by 255. Keras 3 ConvNeXt
    preprocess_input is a documented no-op, so an external call must not
    be treated as normalization.
    """

    for layer in iter_layers(model):
        name = layer.__class__.__name__
        if name == "Rescaling":
            scale = _scale_value(layer)
            if scale is None or scale < 0.05:
                return True
        if name == "Normalization":
            magnitude = _max_abs(getattr(layer, "mean", None))
            if magnitude is not None and magnitude > 1.5:
                return True
    return False


def infer_spec_from_model(model, image_size: tuple[int, int] | None = None) -> PreprocessSpec:
    """Trust the loaded graph over a metadata file.

    A Rescaling layer means the caller must pass the layer's expected range.
    The baseline uses scale 1/255, so that range is 0-255.
    """

    input_shape = getattr(model, "input_shape", None)
    if image_size is None and isinstance(input_shape, tuple) and len(input_shape) == 4:
        image_size = (int(input_shape[1]), int(input_shape[2]))
    if image_size is None:
        image_size = DEFAULT_IMAGE_SIZE

    if model_expects_unnormalized_pixels(model):
        return PreprocessSpec(
            image_size=tuple(image_size),
            color="RGB",
            dtype="float32",
            pixel_min=0.0,
            pixel_max=255.0,
            scale_mode="model_internal",
            internal_rescaling=True,
            applied_external_normalization=False,
        )
    return PreprocessSpec(
        image_size=tuple(image_size),
        color="RGB",
        dtype="float32",
        pixel_min=0.0,
        pixel_max=1.0,
        scale_mode="divide_255",
        internal_rescaling=False,
        applied_external_normalization=True,
    )


def reconcile_spec(model, declared: PreprocessSpec | None) -> PreprocessSpec:
    """If the graph rescales, ignore a declaration that would scale again."""

    inferred = infer_spec_from_model(
        model,
        image_size=None if declared is None else declared.image_size,
    )
    if inferred.internal_rescaling:
        return inferred
    if declared is not None:
        return declared
    return inferred


def _apply_scale(image: np.ndarray, spec: PreprocessSpec) -> np.ndarray:
    if spec.scale_mode == "model_internal":
        return image
    if spec.scale_mode == "divide_255":
        return image / 255.0
    if spec.scale_mode == "xception":
        return (image / 127.5) - 1.0
    if spec.scale_mode == "keras_preprocess":
        if not spec.keras_preprocess:
            raise ValueError("keras_preprocess scale mode needs a function path.")
        module_name, _, function_name = spec.keras_preprocess.rpartition(".")
        module = __import__(module_name, fromlist=[function_name])
        function = getattr(module, function_name)
        return np.asarray(function(image), dtype=np.float32)
    raise ValueError(f"Unknown scale mode: {spec.scale_mode}")


def prepare_model_input(rgb: np.ndarray, spec: PreprocessSpec) -> np.ndarray:
    """Return a batch NHWC tensor for the model. Scaling is applied at most once."""

    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected an HWC RGB image with 3 channels.")
    image = resize_bilinear(rgb, spec.image_size)
    image = np.asarray(image, dtype=np.float32)
    image = _apply_scale(image, spec)
    image = np.nan_to_num(image, nan=0.0, posinf=spec.pixel_max, neginf=spec.pixel_min)
    batch = np.expand_dims(image, axis=0)
    if batch.dtype != np.float32:
        batch = batch.astype(np.float32)
    if batch.shape != (1, spec.image_size[0], spec.image_size[1], 3):
        raise ValueError(f"Unexpected model input shape: {batch.shape}")
    return batch


def assert_batch_contract(batch: np.ndarray, spec: PreprocessSpec) -> None:
    if batch.dtype != np.float32:
        raise AssertionError(f"dtype {batch.dtype} is not float32")
    if batch.ndim != 4 or batch.shape[1:] != (spec.image_size[0], spec.image_size[1], 3):
        raise AssertionError(f"shape {batch.shape} does not match {spec.image_size}")
    if not np.isfinite(batch).all():
        raise AssertionError("model input contains non-finite values")
    if spec.scale_mode == "model_internal":
        # A white image must still be near 255. A value near 1 means /255 ran twice.
        if float(np.max(batch)) <= 1.5 and float(np.max(batch)) > 0.0:
            raise AssertionError(
                "Pixels look pre-normalized, but the model rescales internally."
            )
