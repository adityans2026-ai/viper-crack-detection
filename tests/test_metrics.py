"""Unit and synthetic end-to-end tests for src.evaluate and metrics."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.config import CLASS_NAMES, STATUS_BANNER
from src.evaluate import (
    compute_evaluation_metrics,
    evaluate_model,
    tune_threshold_on_validation,
)
from src.train import train_model
from src.utils import compute_binary_metrics


def test_hand_computed_metrics_and_confusion_matrix_orientation() -> None:
    """Verify precision, recall, F1, F2, macro avg, and CM rows=actual/cols=pred."""
    # crack=0, no_crack=1; threshold=0.5 (crack_score >= 0.5 -> crack)
    # Actual crack (4): scores [0.90, 0.70, 0.50, 0.20] -> TP=3, FN=1
    # Actual no_crack (6): scores [0.80, 0.60, 0.40, 0.30, 0.10, 0.05] -> FP=2, TN=4
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1, 1, 1], dtype=np.int64)
    crack_scores = np.array(
        [0.90, 0.70, 0.50, 0.20, 0.80, 0.60, 0.40, 0.30, 0.10, 0.05],
        dtype=np.float64,
    )

    class_to_idx = {"crack": 0, "no_crack": 1}
    metrics = compute_evaluation_metrics(
        y_true=y_true,
        crack_scores=crack_scores,
        class_names=CLASS_NAMES,
        class_to_idx=class_to_idx,
        threshold=0.5,
    )

    assert metrics["accuracy"] == pytest.approx(0.7)
    assert metrics["crack_precision"] == pytest.approx(0.6)
    assert metrics["crack_recall"] == pytest.approx(0.75)
    assert metrics["crack_f1"] == pytest.approx(2.0 / 3.0)
    assert metrics["crack_f2"] == pytest.approx(5.0 / 7.0)

    # Confusion matrix: rows=actual [crack, no_crack], cols=predicted [crack, no_crack]
    assert metrics["confusion_matrix_labels"] == ["crack", "no_crack"]
    assert metrics["confusion_matrix"] == [[3, 1], [2, 4]]
    assert metrics["tp"] == 3
    assert metrics["fn"] == 1
    assert metrics["fp"] == 2
    assert metrics["tn"] == 4

    assert metrics["per_class"]["no_crack"]["precision"] == pytest.approx(0.8)
    assert metrics["per_class"]["no_crack"]["recall"] == pytest.approx(2.0 / 3.0)
    assert metrics["per_class"]["no_crack"]["f1"] == pytest.approx(8.0 / 11.0)
    assert metrics["macro_avg"]["precision"] == pytest.approx(0.7)
    assert metrics["macro_avg"]["recall"] == pytest.approx(17.0 / 24.0)
    assert metrics["macro_avg"]["f1"] == pytest.approx(23.0 / 33.0)
    assert 0.0 <= metrics["roc_auc"] <= 1.0
    assert 0.0 <= metrics["pr_auc"] <= 1.0

    # Shared helper in src.utils must match identically
    simple = compute_binary_metrics(y_true, crack_scores, crack_idx=0, threshold=0.5)
    assert simple["accuracy"] == pytest.approx(metrics["accuracy"])
    assert simple["precision"] == pytest.approx(metrics["crack_precision"])
    assert simple["recall"] == pytest.approx(metrics["crack_recall"])
    assert simple["f1"] == pytest.approx(metrics["crack_f1"])
    assert simple["f2"] == pytest.approx(metrics["crack_f2"])


def test_threshold_tuning_attainable_and_unattainable() -> None:
    """Validation tuning must stay in [0.05, 0.95] and handle unattainable recall."""
    # 20 crack samples, 20 no_crack samples
    y_val = np.array([0] * 20 + [1] * 20, dtype=np.int64)
    # 19 crack scores >= 0.42, 1 crack score = 0.30 -> 19/20 = 0.95 recall up to 0.42
    crack_part = [0.85] * 18 + [0.42, 0.30]
    no_crack_part = [0.20] * 18 + [0.50, 0.60]
    scores_attainable = np.array(crack_part + no_crack_part, dtype=np.float64)

    tuned, table = tune_threshold_on_validation(
        y_val=y_val,
        val_scores=scores_attainable,
        crack_idx=0,
        no_crack_idx=1,
        target_recall=0.95,
    )
    assert len(table) == 9
    assert [r["threshold"] for r in table] == [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    assert tuned["target_met"] is True
    assert tuned["threshold"] == pytest.approx(0.42)
    assert tuned["val_recall"] >= 0.95

    # Unattainable case: 2 crack samples have score 0.01 (below 0.05 search floor)
    crack_low = [0.80] * 18 + [0.01, 0.01]
    scores_unattainable = np.array(crack_low + no_crack_part, dtype=np.float64)
    tuned_low, _ = tune_threshold_on_validation(
        y_val=y_val,
        val_scores=scores_unattainable,
        crack_idx=0,
        no_crack_idx=1,
        target_recall=0.95,
    )
    assert tuned_low["target_met"] is False
    assert 0.05 <= tuned_low["threshold"] <= 0.95
    assert tuned_low["val_recall"] == pytest.approx(0.90)


def _build_synthetic_split_tree(root: Path) -> None:
    """Create tiny synthetic train/val/test folders for end-to-end evaluation."""
    rng = np.random.default_rng(7)
    for split, count in (("train", 16), ("val", 10), ("test", 10)):
        for is_crack, cls_name in ((True, "crack"), (False, "no_crack")):
            folder = root / split / cls_name
            folder.mkdir(parents=True, exist_ok=True)
            for idx in range(count):
                img = rng.integers(150, 210, size=(48, 48, 3), dtype=np.uint8)
                if is_crack:
                    cv2.line(img, (4, 4), (44, 44), (10, 10, 10), thickness=2)
                ok, buf = cv2.imencode(".jpg", img)
                assert ok
                (folder / f"img_{idx}.jpg").write_bytes(buf.tobytes())


def test_evaluate_end_to_end_on_synthetic_data(tmp_path) -> None:
    """End-to-end train + evaluate --tune-threshold writes all outputs."""
    data_dir = tmp_path / "data"
    _build_synthetic_split_tree(data_dir)
    model_path = tmp_path / "models" / "best_model.pt"
    output_dir = tmp_path / "outputs"

    history = train_model(
        data_dir=data_dir,
        model_path=model_path,
        output_dir=output_dir,
        epochs_head=1,
        epochs_finetune=1,
        batch_size=8,
        seed=42,
        pretrained=False,
        dataset_name="SYNTHETIC_EVAL",
    )

    metrics = evaluate_model(
        data_dir=data_dir,
        model_path=model_path,
        output_dir=output_dir,
        tune_threshold=True,
        batch_size=8,
    )

    threshold_file = output_dir / "threshold.json"
    metrics_file = output_dir / "metrics.json"
    cm_file = output_dir / "confusion_matrix.png"
    loss_file = output_dir / "loss_curves.png"

    assert threshold_file.is_file()
    assert metrics_file.is_file()
    assert cm_file.is_file() and cm_file.stat().st_size > 0
    assert loss_file.is_file() and loss_file.stat().st_size > 0

    thr_data = json.loads(threshold_file.read_text(encoding="utf-8"))
    met_data = json.loads(metrics_file.read_text(encoding="utf-8"))

    assert 0.05 <= thr_data["threshold"] <= 0.95
    assert thr_data["run_id"] == history["run_id"]
    assert met_data["run_id"] == history["run_id"]
    assert met_data["threshold"] == pytest.approx(thr_data["threshold"])
    assert met_data["test_count"] == 20
    assert met_data["class_counts"] == {"crack": 10, "no_crack": 10}
    assert met_data["dataset_name"] == "SYNTHETIC_EVAL"
    assert met_data["status"] == STATUS_BANNER
    assert metrics["test_count"] == 20
