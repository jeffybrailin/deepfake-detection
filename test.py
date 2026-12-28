"""Run the TensorFlow application tests.

The previous file only printed PyTorch and OpenCV versions. PyTorch is not
part of this detector. Use this entry point or `python -m pytest`.
"""

from __future__ import annotations

import sys


def main():
    print("Deepfake detector tests")
    print("PyTorch is not required.")
    try:
        import tensorflow as tf

        print("TensorFlow:", tf.__version__)
        print("GPUs:", tf.config.list_physical_devices("GPU"))
    except ImportError:
        print("TensorFlow is not installed. Tests that load the Keras model will skip or fail.")
    try:
        import cv2

        print("OpenCV:", cv2.__version__)
        print("YuNet available:", hasattr(cv2, "FaceDetectorYN") or hasattr(cv2, "FaceDetectorYN_create"))
    except ImportError:
        print("OpenCV is not installed.")
    import pytest

    return pytest.main(["-q"])


if __name__ == "__main__":
    raise SystemExit(main())
