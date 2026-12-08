"""Unit tests for src.preprocessing."""

import cv2
import numpy as np
import pytest
import torch

from src.config import IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD
from src.preprocessing import (
    decode_image_bytes,
    load_image_rgb,
    resize_and_normalise,
)


def _encode_png(array: np.ndarray) -> bytes:
    """Encode a numpy array into PNG bytes via OpenCV."""
    ok, buf = cv2.imencode(".png", array)
    assert ok
    return buf.tobytes()


def test_resize_and_normalise_shape_dtype_and_range() -> None:
    """Output must be float32 (3, 224, 224) matching ImageNet normalisation."""
    white = np.full((64, 64, 3), 255, dtype=np.uint8)
    tensor_white = resize_and_normalise(white)
    assert tensor_white.shape == (3, IMAGE_SIZE, IMAGE_SIZE)
    assert tensor_white.dtype == torch.float32

    expected_white = [(1.0 - m) / s for m, s in zip(IMAGENET_MEAN, IMAGENET_STD)]
    for ch, exp in enumerate(expected_white):
        assert torch.allclose(
            tensor_white[ch], torch.full((IMAGE_SIZE, IMAGE_SIZE), exp), atol=1e-4
        )

    black = np.zeros((64, 64, 3), dtype=np.uint8)
    tensor_black = resize_and_normalise(black)
    expected_black = [(0.0 - m) / s for m, s in zip(IMAGENET_MEAN, IMAGENET_STD)]
    for ch, exp in enumerate(expected_black):
        assert torch.allclose(
            tensor_black[ch], torch.full((IMAGE_SIZE, IMAGE_SIZE), exp), atol=1e-4
        )


def test_bgr_to_rgb_conversion_pure_red() -> None:
    """A pure-red image saved in BGR must have red (channel 0) dominant."""
    # OpenCV uses BGR ordering: pure red = (B=0, G=0, R=255)
    bgr_red = np.zeros((32, 32, 3), dtype=np.uint8)
    bgr_red[:, :, 2] = 255

    png_bytes = _encode_png(bgr_red)
    rgb_from_bytes = decode_image_bytes(png_bytes)
    assert rgb_from_bytes.shape == (32, 32, 3)
    assert rgb_from_bytes[:, :, 0].mean() == pytest.approx(255.0)
    assert rgb_from_bytes[:, :, 1].mean() == pytest.approx(0.0)
    assert rgb_from_bytes[:, :, 2].mean() == pytest.approx(0.0)

    tensor = resize_and_normalise(rgb_from_bytes)
    assert tensor[0].mean() > tensor[1].mean()
    assert tensor[0].mean() > tensor[2].mean()


def test_handles_grayscale_rgba_and_tiny_images(tmp_path) -> None:
    """Grayscale, RGBA PNG, and tiny images must preprocess cleanly."""
    # Grayscale bytes
    gray = np.full((20, 20), 128, dtype=np.uint8)
    rgb_gray = decode_image_bytes(_encode_png(gray))
    assert rgb_gray.shape == (20, 20, 3)
    assert resize_and_normalise(rgb_gray).shape == (3, IMAGE_SIZE, IMAGE_SIZE)

    # RGBA bytes (BGRA for cv2.imencode)
    bgra = np.zeros((16, 16, 4), dtype=np.uint8)
    bgra[:, :, 2] = 200  # red
    bgra[:, :, 3] = 128  # semi-transparent alpha
    rgb_rgba = decode_image_bytes(_encode_png(bgra))
    assert rgb_rgba.shape == (16, 16, 3)
    assert rgb_rgba[:, :, 0].mean() == pytest.approx(200.0)
    assert resize_and_normalise(rgb_rgba).shape == (3, IMAGE_SIZE, IMAGE_SIZE)

    # Tiny 4x4 image saved on disk
    tiny_bgr = np.full((4, 4, 3), 90, dtype=np.uint8)
    tiny_path = tmp_path / "tiny.png"
    tiny_path.write_bytes(_encode_png(tiny_bgr))
    rgb_tiny = load_image_rgb(tiny_path)
    out = resize_and_normalise(rgb_tiny)
    assert out.shape == (3, IMAGE_SIZE, IMAGE_SIZE)
    assert out.dtype == torch.float32


def test_non_ascii_windows_path(tmp_path) -> None:
    """load_image_rgb must work when the file path contains non-ASCII characters."""
    bgr = np.zeros((16, 16, 3), dtype=np.uint8)
    bgr[:, :, 2] = 255
    unicode_path = tmp_path / "pipe_tést_画像.png"
    unicode_path.write_bytes(_encode_png(bgr))

    rgb = load_image_rgb(unicode_path)
    assert rgb.shape == (16, 16, 3)
    assert rgb[0, 0, 0] == 255


def test_corrupt_bytes_and_missing_file_raise_clear_errors(tmp_path) -> None:
    """Corrupt bytes, empty bytes, and missing files must raise friendly errors."""
    with pytest.raises(ValueError):
        decode_image_bytes(b"")

    with pytest.raises(ValueError):
        decode_image_bytes(b"not-a-real-image-file-12345")

    with pytest.raises(FileNotFoundError):
        load_image_rgb(tmp_path / "does_not_exist.jpg")


def test_clahe_option_preserves_shape_and_dtype() -> None:
    """Optional CLAHE preprocessing must return valid float32 tensor."""
    rgb = np.random.default_rng(42).integers(
        0, 256, size=(64, 64, 3), dtype=np.uint8
    )
    out = resize_and_normalise(rgb, use_clahe=True)
    assert out.shape == (3, IMAGE_SIZE, IMAGE_SIZE)
    assert out.dtype == torch.float32
