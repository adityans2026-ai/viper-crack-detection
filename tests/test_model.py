"""Unit tests for src.model."""

import pytest
import torch
import torch.nn as nn

from src.config import CLASS_NAMES, IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD, SEED
from src.model import (
    ARCHITECTURE_NAME,
    build_model,
    freeze_backbone,
    load_checkpoint,
    save_checkpoint,
    unfreeze_all,
)


def test_build_model_pretrained_shape_and_head() -> None:
    """Pretrained MobileNetV3-Small must keep dropout and output shape (1, 2)."""
    model = build_model(num_classes=2, pretrained=True)
    model.eval()

    # Classifier must retain Dropout and end with Linear(1024, 2)
    has_dropout = any(isinstance(layer, nn.Dropout) for layer in model.classifier)
    assert has_dropout
    final_layer = model.classifier[-1]
    assert isinstance(final_layer, nn.Linear)
    assert final_layer.in_features == 1024
    assert final_layer.out_features == 2

    dummy = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE)
    with torch.inference_mode():
        output = model(dummy)
    assert output.shape == (1, 2)


def test_freeze_backbone_and_unfreeze_all() -> None:
    """freeze_backbone freezes features only; unfreeze_all restores all grads."""
    model = build_model(num_classes=2, pretrained=False)

    freeze_backbone(model)
    assert all(not p.requires_grad for p in model.features.parameters())
    assert all(p.requires_grad for p in model.classifier.parameters())

    unfreeze_all(model)
    assert all(p.requires_grad for p in model.parameters())


def test_save_and_load_checkpoint_round_trip(tmp_path) -> None:
    """Reloaded checkpoint must produce identical outputs and preserve metadata."""
    model = build_model(num_classes=2, pretrained=False)
    model.eval()

    dummy = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE)
    with torch.inference_mode():
        expected_out = model(dummy)

    ckpt_path = tmp_path / "best_model.pt"
    saved_path = save_checkpoint(
        path=ckpt_path,
        model=model,
        class_names=CLASS_NAMES,
        image_size=IMAGE_SIZE,
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD,
        use_clahe=False,
        architecture=ARCHITECTURE_NAME,
        dataset_name="SDNET2018",
        seed=SEED,
        run_id="20261208_test01",
        best_epoch=4,
        best_metrics={"val_crack_f2": 0.91, "val_loss": 0.25},
    )
    assert saved_path.is_file()

    reloaded_model, metadata = load_checkpoint(ckpt_path, device="cpu")
    with torch.inference_mode():
        actual_out = reloaded_model(dummy)

    assert torch.allclose(actual_out, expected_out, atol=1e-6)
    assert metadata["class_names"] == ["crack", "no_crack"]
    assert metadata["class_to_idx"] == {"crack": 0, "no_crack": 1}
    assert metadata["idx_to_class"] == {0: "crack", 1: "no_crack"}
    assert metadata["image_size"] == IMAGE_SIZE
    assert metadata["mean"] == pytest.approx(list(IMAGENET_MEAN))
    assert metadata["std"] == pytest.approx(list(IMAGENET_STD))
    assert metadata["use_clahe"] is False
    assert metadata["architecture"] == ARCHITECTURE_NAME
    assert metadata["dataset_name"] == "SDNET2018"
    assert metadata["seed"] == SEED
    assert metadata["run_id"] == "20261208_test01"
    assert metadata["best_epoch"] == 4
    assert metadata["best_metrics"] == {"val_crack_f2": 0.91, "val_loss": 0.25}


def test_load_checkpoint_missing_file_raises_error(tmp_path) -> None:
    """Missing checkpoint file must raise FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_checkpoint(tmp_path / "missing.pt", device="cpu")
