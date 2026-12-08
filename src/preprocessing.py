"""Image loading and shared preprocessing for training and inference.

Keeping one shared resize_and_normalise() function prevents train/inference
mismatch (Risk R8), and using np.fromfile() + cv2.imdecode() supports
Windows paths containing non-ASCII characters (Risk R10).
"""

from pathlib import Path

import cv2
import numpy as np
import torch

from src.config import IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD, USE_CLAHE


def _to_uint8(img: np.ndarray) -> np.ndarray:
    """Ensure decoded pixel values are uint8 in 0..255."""
    if img.dtype == np.uint8:
        return img
    if img.dtype == np.uint16:
        return (img >> 8).astype(np.uint8)
    return np.clip(img, 0, 255).astype(np.uint8)


def _ensure_rgb(img: np.ndarray) -> np.ndarray:
    """Convert grayscale, BGR, or BGRA arrays into 3-channel RGB uint8."""
    img = _to_uint8(img)
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    if img.ndim == 3:
        channels = img.shape[2]
        if channels == 1:
            return cv2.cvtColor(img[:, :, 0], cv2.COLOR_GRAY2RGB)
        if channels == 3:
            return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if channels == 4:
            return cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
    raise ValueError(f"Unsupported image array shape: {img.shape}")


def load_image_rgb(path: str | Path) -> np.ndarray:
    """Load an image file from disk as an RGB uint8 numpy array.

    Uses np.fromfile() instead of cv2.imread() because OpenCV's imread()
    fails on Windows paths with non-ASCII characters.
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Image file not found: {file_path}")

    try:
        raw_bytes = np.fromfile(str(file_path), dtype=np.uint8)
    except OSError as exc:
        raise ValueError(f"Could not read image file '{file_path}': {exc}") from exc

    if raw_bytes.size == 0:
        raise ValueError(f"Image file is empty (0 bytes): {file_path}")

    decoded = cv2.imdecode(raw_bytes, cv2.IMREAD_UNCHANGED)
    if decoded is None or decoded.size == 0:
        raise ValueError(f"Could not decode image file: {file_path}")

    return _ensure_rgb(decoded)


def decode_image_bytes(data: bytes) -> np.ndarray:
    """Decode uploaded image bytes (e.g., from Streamlit) into an RGB uint8 array."""
    if not data:
        raise ValueError("Empty image data. Please upload a non-empty image file.")

    buffer = np.frombuffer(data, dtype=np.uint8)
    decoded = cv2.imdecode(buffer, cv2.IMREAD_UNCHANGED)
    if decoded is None or decoded.size == 0:
        raise ValueError(
            "Unable to decode image bytes. The file may be corrupt or not a supported image."
        )

    return _ensure_rgb(decoded)


def apply_clahe_rgb(rgb: np.ndarray) -> np.ndarray:
    """Apply CLAHE contrast enhancement to the lightness channel only."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l_channel)
    merged = cv2.merge((l_enhanced, a_channel, b_channel))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)


def resize_and_normalise(
    rgb: np.ndarray,
    image_size: int = IMAGE_SIZE,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
    use_clahe: bool = USE_CLAHE,
) -> torch.Tensor:
    """Resize an RGB image and normalise it for MobileNetV3-Small.

    This is the single shared preprocessing function used by training,
    validation, evaluation, and inference.
    """
    if rgb is None or not isinstance(rgb, np.ndarray) or rgb.size == 0:
        raise ValueError("Input image array is empty or invalid.")

    if rgb.ndim == 2:
        rgb = cv2.cvtColor(_to_uint8(rgb), cv2.COLOR_GRAY2RGB)
    elif rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(
            f"Expected RGB image with shape (H, W, 3), got {rgb.shape}."
        )

    if use_clahe:
        rgb = apply_clahe_rgb(_to_uint8(rgb))

    # INTER_AREA preserves detail cleanly when downsampling concrete textures
    resized = cv2.resize(
        rgb, (image_size, image_size), interpolation=cv2.INTER_AREA
    )
    scaled = resized.astype(np.float32) / 255.0

    mean_arr = np.asarray(mean, dtype=np.float32)
    std_arr = np.asarray(std, dtype=np.float32)
    normalised = (scaled - mean_arr) / std_arr

    # PyTorch expects (C, H, W) float32 tensors
    chw = np.transpose(normalised, (2, 0, 1))
    return torch.from_numpy(np.ascontiguousarray(chw, dtype=np.float32))
