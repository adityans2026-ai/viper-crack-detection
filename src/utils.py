"""Small shared helpers for seeding, device selection, and binary metrics."""

import random

import numpy as np
import torch

from src.config import CRACK_THRESHOLD, SEED


def set_seed(seed: int = SEED) -> None:
    """Set Python, NumPy, and PyTorch random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Return CUDA device if available, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def compute_binary_metrics(
    y_true: list[int] | np.ndarray,
    crack_scores: list[float] | np.ndarray,
    crack_idx: int = 0,
    threshold: float = CRACK_THRESHOLD,
) -> dict[str, float]:
    """Compute accuracy and crack-class precision, recall, F1, and F2.

    Positive class is crack (index crack_idx). Predictions classify an image
    as crack whenever crack_score >= threshold.
    """
    y_arr = np.asarray(y_true, dtype=np.int64)
    scores_arr = np.asarray(crack_scores, dtype=np.float64)

    if y_arr.size == 0:
        return {
            "accuracy": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "f2": 0.0,
        }

    actual_crack = y_arr == crack_idx
    pred_crack = scores_arr >= threshold

    tp = int(np.sum(actual_crack & pred_crack))
    fp = int(np.sum((~actual_crack) & pred_crack))
    fn = int(np.sum(actual_crack & (~pred_crack)))
    tn = int(np.sum((~actual_crack) & (~pred_crack)))

    accuracy = (tp + tn) / len(y_arr)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        (2.0 * precision * recall) / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    # F2 weights recall 4x as heavily as precision (beta = 2 -> beta^2 = 4)
    f2 = (
        (5.0 * precision * recall) / (4.0 * precision + recall)
        if (4.0 * precision + recall) > 0
        else 0.0
    )

    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "f2": float(f2),
    }
