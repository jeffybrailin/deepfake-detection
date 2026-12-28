"""TensorFlow runtime helpers. Importing this module does not import TensorFlow."""

from __future__ import annotations

import random

import numpy as np


def import_tensorflow():
    import tensorflow as tf

    return tf


def configure_tensorflow(mixed_precision: bool = False) -> dict:
    """Enable GPU memory growth when a GPU exists. Mixed precision stays off on CPU."""

    tf = import_tensorflow()
    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            # Memory growth must be set before GPUs are initialized.
            pass
    enabled = False
    if mixed_precision and gpus:
        tf.keras.mixed_precision.set_global_policy("mixed_float16")
        enabled = True
    return {
        "gpus": [gpu.name for gpu in gpus],
        "mixed_precision": enabled,
    }


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf = import_tensorflow()
    tf.random.set_seed(seed)
