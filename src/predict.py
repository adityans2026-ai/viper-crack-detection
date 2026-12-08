"""Single-image inference for the VIPER crack detector (PRD Section 7.7).

Main pieces:
- decide(): the CRACK / NO_CRACK rule (kept separate so it is easy to test).
- Predictor: loads the saved model once and predicts on an RGB image array.
- A small command line:  python -m src.predict --image "path/to/image.jpg"

IMPORTANT: the "confidence" printed here is an UNCALIBRATED model score.
It is not a verified probability that a crack is present.
"""

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from src.config import (
    CRACK_THRESHOLD,
    MODEL_PATH,
    PROJECT_ROOT,
    STATUS_BANNER,
    THRESHOLD_PATH,
)
from src.model import load_checkpoint
from src.preprocessing import decode_image_bytes, load_image_rgb, resize_and_normalise
from src.utils import get_device

LABEL_CRACK = "CRACK"
LABEL_NO_CRACK = "NO_CRACK"


@dataclass
class PredictionResult:
    """What one prediction returns."""

    label: str  # "CRACK" or "NO_CRACK"
    crack_score: float  # softmax score for the crack class (0 to 1, uncalibrated)
    confidence: float  # score of the PREDICTED class (uncalibrated)
    threshold: float  # threshold that was applied to crack_score
    inference_ms: float  # time for preprocessing + model, in milliseconds


def _resolve(path) -> Path:
    """Make relative paths (like 'models/best_model.pt') relative to the project root."""
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def _check_threshold(value) -> float:
    """Return the threshold as a float, or raise if it is not between 0 and 1."""
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Threshold must be a number between 0 and 1, got {value!r}.") from exc
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"Threshold must be between 0 and 1, got {value}.")
    return value


def decide(crack_score: float, threshold: float) -> tuple[str, float]:
    """Apply the decision rule.

    CRACK if crack_score >= threshold (a score exactly equal to the threshold
    counts as CRACK). Confidence is the score of the predicted class.
    """
    if crack_score >= threshold:
        return LABEL_CRACK, crack_score
    return LABEL_NO_CRACK, 1.0 - crack_score


def _read_saved_threshold(threshold_path, run_id: str):
    """Read outputs/threshold.json. Returns (threshold or None, note).

    The saved threshold is only used if it belongs to the SAME training run as
    the loaded model (matching run_id); otherwise it could be wrong for this model.
    """
    path = _resolve(threshold_path)
    if not path.is_file():
        return None, "no threshold.json found"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        value = _check_threshold(data["threshold"])
    except (OSError, ValueError, KeyError, TypeError):
        return None, "threshold.json could not be read"
    if data.get("run_id") != run_id:
        return None, "threshold.json belongs to a different model run"
    return value, "outputs/threshold.json (tuned on validation data)"


class Predictor:
    """Loads the trained model once and classifies images as CRACK / NO_CRACK."""

    def __init__(
        self,
        checkpoint_path=MODEL_PATH,
        threshold=None,
        device=None,
        threshold_path=THRESHOLD_PATH,
    ):
        self.device = torch.device(device) if device is not None else get_device()

        # Raises FileNotFoundError with a clear message if the model is missing.
        self.model, self.metadata = load_checkpoint(_resolve(checkpoint_path), self.device)
        self.model.eval()

        # Class order comes from the checkpoint, never hard-coded (Risk R7).
        class_to_idx = self.metadata["class_to_idx"]
        if "crack" not in class_to_idx:
            raise ValueError("This checkpoint has no 'crack' class. Was it trained with this project?")
        self.crack_idx = int(class_to_idx["crack"])
        self.run_id = str(self.metadata.get("run_id", ""))

        # Threshold priority: explicit value > matching threshold.json > config default.
        if threshold is not None:
            self.threshold = _check_threshold(threshold)
            self.threshold_source = "set manually"
        else:
            saved, note = _read_saved_threshold(threshold_path, self.run_id)
            if saved is not None:
                self.threshold = saved
                self.threshold_source = note
            else:
                self.threshold = CRACK_THRESHOLD
                self.threshold_source = f"default {CRACK_THRESHOLD} from config ({note})"

    def predict_array(self, rgb: np.ndarray, threshold=None) -> PredictionResult:
        """Core method: classify one RGB image array of shape (H, W, 3).

        A live camera adapter can call this directly (convert BGR to RGB first).
        'threshold' temporarily overrides the predictor's threshold for this call.
        """
        thr = self.threshold if threshold is None else _check_threshold(threshold)

        start = time.perf_counter()
        tensor = resize_and_normalise(
            rgb,
            image_size=int(self.metadata["image_size"]),
            mean=tuple(self.metadata["mean"]),
            std=tuple(self.metadata["std"]),
            use_clahe=bool(self.metadata["use_clahe"]),
        )
        with torch.inference_mode():
            logits = self.model(tensor.unsqueeze(0).to(self.device))
            probs = torch.softmax(logits, dim=1)[0]
        crack_score = float(probs[self.crack_idx])
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        label, confidence = decide(crack_score, thr)
        return PredictionResult(
            label=label,
            crack_score=crack_score,
            confidence=confidence,
            threshold=thr,
            inference_ms=elapsed_ms,
        )

    def predict_path(self, path, threshold=None) -> PredictionResult:
        """Classify an image file on disk."""
        return self.predict_array(load_image_rgb(path), threshold=threshold)

    def predict_bytes(self, data: bytes, threshold=None) -> PredictionResult:
        """Classify an image given as bytes (for example a Streamlit upload)."""
        return self.predict_array(decode_image_bytes(data), threshold=threshold)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Classify one image as CRACK or NO_CRACK.")
    parser.add_argument("--image", required=True, help="Path to the image file.")
    parser.add_argument("--threshold", type=float, default=None,
                        help="Crack threshold between 0 and 1 (default: saved threshold).")
    parser.add_argument("--checkpoint", default=MODEL_PATH, help="Path to the model checkpoint.")
    args = parser.parse_args(argv)

    try:
        predictor = Predictor(checkpoint_path=args.checkpoint, threshold=args.threshold)
        result = predictor.predict_path(args.image)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Result          : {result.label}")
    print(f"Crack score     : {result.crack_score:.4f}")
    print(f"Confidence      : {result.confidence:.4f}  (uncalibrated model score, not a true probability)")
    print(f"Threshold used  : {result.threshold:.2f}  [{predictor.threshold_source}]")
    print(f"Inference time  : {result.inference_ms:.0f} ms on {predictor.device}")
    print(f"Note            : {STATUS_BANNER}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
