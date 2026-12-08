"""MobileNetV3-Small model builder, freeze helpers, and checkpoint I/O."""

from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import uuid

import torch
import torch.nn as nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from src.config import (
    CLASS_NAMES,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    SEED,
    USE_CLAHE,
)

ARCHITECTURE_NAME = "mobilenet_v3_small"


def generate_run_id() -> str:
    """Create a unique UTC timestamp-based run identifier."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    short_uid = uuid.uuid4().hex[:6]
    return f"{stamp}_{short_uid}"


def build_model(
    num_classes: int = len(CLASS_NAMES),
    pretrained: bool = True,
) -> nn.Module:
    """Build MobileNetV3-Small with a 2-class linear classifier head.

    Keeps the existing Dropout layer in model.classifier and replaces only the
    final Linear(1024, 1000) layer with Linear(1024, num_classes).
    """
    weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
    model = mobilenet_v3_small(weights=weights)

    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)
    return model


def freeze_backbone(model: nn.Module) -> None:
    """Freeze feature extractor weights while keeping the classifier trainable."""
    for param in model.parameters():
        param.requires_grad = False
    for param in model.classifier.parameters():
        param.requires_grad = True


def unfreeze_all(model: nn.Module) -> None:
    """Enable gradient updates for all layers in the model."""
    for param in model.parameters():
        param.requires_grad = True


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    class_names: list[str] = CLASS_NAMES,
    image_size: int = IMAGE_SIZE,
    mean: tuple[float, float, float] | list[float] = IMAGENET_MEAN,
    std: tuple[float, float, float] | list[float] = IMAGENET_STD,
    use_clahe: bool = USE_CLAHE,
    architecture: str = ARCHITECTURE_NAME,
    dataset_name: str = "SDNET2018",
    seed: int = SEED,
    run_id: str | None = None,
    best_epoch: int = 0,
    best_metrics: dict[str, Any] | None = None,
) -> Path:
    """Save model weights alongside preprocessing and class-mapping metadata."""
    checkpoint_path = Path(path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    names = list(class_names)
    class_to_idx = {name: idx for idx, name in enumerate(names)}
    idx_to_class = {idx: name for idx, name in enumerate(names)}

    payload = {
        "model_state_dict": model.state_dict(),
        "class_names": names,
        "class_to_idx": class_to_idx,
        "idx_to_class": idx_to_class,
        "image_size": int(image_size),
        "mean": [float(v) for v in mean],
        "std": [float(v) for v in std],
        "use_clahe": bool(use_clahe),
        "architecture": str(architecture),
        "dataset_name": str(dataset_name),
        "seed": int(seed),
        "run_id": run_id or generate_run_id(),
        "best_epoch": int(best_epoch),
        "best_metrics": dict(best_metrics) if best_metrics is not None else {},
    }
    torch.save(payload, checkpoint_path)
    return checkpoint_path


def load_checkpoint(
    path: str | Path,
    device: str | torch.device | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    """Rebuild model from a saved checkpoint without downloading weights.

    Returns (model, metadata) with the model placed on target device in eval mode.
    """
    checkpoint_path = Path(path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Model checkpoint not found: {checkpoint_path}. "
            "Run training first (python -m src.train)."
        )

    target_device = (
        torch.device(device)
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )

    checkpoint = torch.load(
        checkpoint_path, map_location=target_device, weights_only=True
    )

    class_names = list(checkpoint["class_names"])
    model = build_model(num_classes=len(class_names), pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(target_device)
    model.eval()

    metadata = {
        key: value
        for key, value in checkpoint.items()
        if key != "model_state_dict"
    }
    return model, metadata
