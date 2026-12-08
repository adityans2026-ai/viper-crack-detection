"""Smoke test for two-phase training in src.train."""

import json
from pathlib import Path

import cv2
import numpy as np

from src.model import load_checkpoint
from src.train import train_model


def _make_synthetic_dataset(root: Path, train_per_class: int = 40) -> None:
    """Create a tiny two-class folder layout with synthetic crack/no_crack images."""
    rng = np.random.default_rng(42)

    def save_img(path: Path, is_crack: bool) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        img = rng.integers(140, 210, size=(64, 64, 3), dtype=np.uint8)
        if is_crack:
            # Draw a dark jagged line so crack/no_crack have learnable signal
            cv2.line(img, (8, 8), (56, 56), (20, 20, 20), thickness=2)
        ok, buf = cv2.imencode(".jpg", img)
        assert ok
        path.write_bytes(buf.tobytes())

    splits = {
        "train": train_per_class,
        "val": 10,
        "test": 10,
    }
    for split_name, count in splits.items():
        for idx in range(count):
            save_img(root / split_name / "crack" / f"c_{idx}.jpg", True)
            save_img(root / split_name / "no_crack" / f"u_{idx}.jpg", False)

    # Canary corrupt image in test split: training must never touch test/
    (root / "test" / "crack" / "canary_corrupt.jpg").write_bytes(b"bad-bytes")


def test_train_smoke_creates_checkpoint_and_history(tmp_path) -> None:
    """1 epoch head + 1 epoch finetune on ~40 imgs/class saves valid outputs."""
    data_dir = tmp_path / "synthetic_data"
    _make_synthetic_dataset(data_dir, train_per_class=40)

    model_path = tmp_path / "models" / "best_model.pt"
    output_dir = tmp_path / "outputs"

    history = train_model(
        data_dir=data_dir,
        model_path=model_path,
        output_dir=output_dir,
        epochs_head=1,
        epochs_finetune=1,
        batch_size=16,
        max_per_class=None,
        seed=42,
        pretrained=True,
        dataset_name="SYNTHETIC_SMOKE",
    )

    assert model_path.is_file()
    history_path = output_dir / "history.json"
    log_path = output_dir / "train_log.txt"
    assert history_path.is_file()
    assert log_path.is_file()

    loaded_history = json.loads(history_path.read_text(encoding="utf-8"))
    assert len(loaded_history["epochs"]) == 2
    assert loaded_history["epochs"][0]["phase"] == "head"
    assert loaded_history["epochs"][1]["phase"] == "finetune"
    assert loaded_history["class_counts"] == [40, 40]
    assert loaded_history["best_epoch"] in (1, 2)

    for ep in loaded_history["epochs"]:
        for key in (
            "train_loss",
            "train_acc",
            "val_loss",
            "val_acc",
            "val_crack_precision",
            "val_crack_recall",
            "val_crack_f1",
            "val_crack_f2",
            "epoch_seconds",
        ):
            assert key in ep
            assert np.isfinite(ep[key])

    model, metadata = load_checkpoint(model_path, device="cpu")
    assert metadata["run_id"] == history["run_id"]
    assert metadata["class_names"] == ["crack", "no_crack"]
    assert metadata["best_epoch"] == loaded_history["best_epoch"]
    assert "Device:" in log_path.read_text(encoding="utf-8")
