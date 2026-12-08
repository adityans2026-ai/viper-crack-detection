"""Two-phase transfer learning training loop for MobileNetV3-Small.

Phase 1 trains only the 2-class classifier head with the backbone frozen.
Phase 2 unfreezes all layers and fine-tunes with a lower learning rate,
ReduceLROnPlateau, and early stopping on validation crack F2.

The test split is never loaded or touched during training.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau

from src.config import (
    BATCH_SIZE,
    CLASS_NAMES,
    CRACK_THRESHOLD,
    DATA_DIR,
    EARLY_STOP_PATIENCE,
    FINETUNE_EPOCHS,
    FINETUNE_LR,
    HEAD_EPOCHS,
    HEAD_LR,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    MODEL_PATH,
    NUM_WORKERS,
    OUTPUT_DIR,
    SEED,
    USE_CLAHE,
    WEIGHT_DECAY,
)
from src.dataset import build_split_loader, compute_class_weights
from src.model import (
    ARCHITECTURE_NAME,
    build_model,
    freeze_backbone,
    generate_run_id,
    save_checkpoint,
    unfreeze_all,
)
from src.utils import compute_binary_metrics, get_device, set_seed


def _run_train_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[float, float]:
    """Run one training epoch and return (average_loss, accuracy)."""
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()
        logits = model(inputs)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()

        batch_size = targets.size(0)
        total_loss += float(loss.item()) * batch_size
        preds = torch.argmax(logits, dim=1)
        total_correct += int((preds == targets).sum().item())
        total_samples += batch_size

    avg_loss = total_loss / total_samples if total_samples > 0 else 0.0
    acc = total_correct / total_samples if total_samples > 0 else 0.0
    return avg_loss, acc


def _run_val_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    crack_idx: int,
) -> dict[str, float]:
    """Evaluate one validation epoch without gradient tracking."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_targets: list[int] = []
    all_crack_scores: list[float] = []

    with torch.inference_mode():
        for inputs, targets in loader:
            inputs = inputs.to(device)
            targets = targets.to(device)

            logits = model(inputs)
            loss = criterion(logits, targets)
            probs = torch.softmax(logits, dim=1)[:, crack_idx]

            batch_size = targets.size(0)
            total_loss += float(loss.item()) * batch_size
            total_samples += batch_size

            all_targets.extend(targets.cpu().tolist())
            all_crack_scores.extend(probs.cpu().tolist())

    avg_loss = total_loss / total_samples if total_samples > 0 else 0.0
    metrics = compute_binary_metrics(
        y_true=all_targets,
        crack_scores=all_crack_scores,
        crack_idx=crack_idx,
        threshold=CRACK_THRESHOLD,
    )
    metrics["loss"] = float(avg_loss)
    return metrics


def _is_better_checkpoint(
    val_f2: float,
    val_loss: float,
    best_f2: float,
    best_loss: float,
) -> bool:
    """Best-model rule: higher validation crack F2, ties broken by lower loss."""
    if val_f2 > best_f2 + 1e-12:
        return True
    if abs(val_f2 - best_f2) <= 1e-12 and val_loss < best_loss:
        return True
    return False


def train_model(
    data_dir: str | Path = DATA_DIR,
    model_path: str | Path = MODEL_PATH,
    output_dir: str | Path = OUTPUT_DIR,
    epochs_head: int = HEAD_EPOCHS,
    epochs_finetune: int = FINETUNE_EPOCHS,
    batch_size: int = BATCH_SIZE,
    max_per_class: int | None = None,
    seed: int = SEED,
    pretrained: bool = True,
    dataset_name: str = "SDNET2018",
) -> dict:
    """Execute two-phase transfer learning and save checkpoint, history, and log."""
    set_seed(seed)
    device = get_device()
    run_id = generate_run_id()

    data_root = Path(data_dir)
    ckpt_path = Path(model_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train_log.txt"
    history_path = out_dir / "history.json"

    log_lines: list[str] = []

    def log(msg: str) -> None:
        print(msg, flush=True)
        log_lines.append(msg)

    log(f"VIPER Crack Detection Training | run_id={run_id}")
    log(f"Device: {device}")
    log(
        f"Data dir: {data_root} | max_per_class={max_per_class} | "
        f"batch_size={batch_size} | seed={seed}"
    )

    # Load train and val only; test split is never touched during training.
    train_loader, train_dataset = build_split_loader(
        data_root / "train",
        is_train=True,
        batch_size=batch_size,
        num_workers=NUM_WORKERS,
        max_per_class=max_per_class,
        seed=seed,
        use_clahe=USE_CLAHE,
    )
    val_loader, val_dataset = build_split_loader(
        data_root / "val",
        is_train=False,
        batch_size=batch_size,
        num_workers=NUM_WORKERS,
        max_per_class=None,
        seed=seed,
        use_clahe=USE_CLAHE,
    )

    class_counts = train_dataset.class_counts
    class_weights = compute_class_weights(class_counts)
    crack_idx = CLASS_NAMES.index("crack")

    log(
        f"Train samples: {len(train_dataset)} "
        f"(crack={class_counts[0]}, no_crack={class_counts[1]}) | "
        f"Val samples: {len(val_dataset)}"
    )
    log(f"Class weights (from train only): {class_weights.tolist()}")

    model = build_model(num_classes=len(CLASS_NAMES), pretrained=pretrained).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))

    best_f2 = -1.0
    best_loss = float("inf")
    best_epoch = 0
    best_metrics: dict[str, float] = {}
    epoch_history: list[dict] = []
    global_epoch = 0

    def run_phase(
        phase_name: str,
        num_epochs: int,
        lr: float,
        use_scheduler: bool,
        use_early_stop: bool,
    ) -> None:
        nonlocal best_f2, best_loss, best_epoch, best_metrics, global_epoch

        if num_epochs <= 0:
            return

        if phase_name == "head":
            freeze_backbone(model)
            trainable_params = [p for p in model.parameters() if p.requires_grad]
        else:
            unfreeze_all(model)
            trainable_params = list(model.parameters())

        optimizer = AdamW(trainable_params, lr=lr, weight_decay=WEIGHT_DECAY)
        scheduler = (
            ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
            if use_scheduler
            else None
        )

        no_improve_count = 0
        log(
            f"\n--- Phase: {phase_name} | epochs={num_epochs} | lr={lr} ---"
        )

        for phase_ep in range(1, num_epochs + 1):
            global_epoch += 1
            t0 = time.perf_counter()

            train_loss, train_acc = _run_train_epoch(
                model, train_loader, criterion, optimizer, device
            )
            val_metrics = _run_val_epoch(
                model, val_loader, criterion, device, crack_idx=crack_idx
            )
            elapsed = time.perf_counter() - t0
            current_lr = float(optimizer.param_groups[0]["lr"])

            if scheduler is not None:
                scheduler.step(val_metrics["loss"])

            improved = _is_better_checkpoint(
                val_f2=val_metrics["f2"],
                val_loss=val_metrics["loss"],
                best_f2=best_f2,
                best_loss=best_loss,
            )

            if improved:
                best_f2 = val_metrics["f2"]
                best_loss = val_metrics["loss"]
                best_epoch = global_epoch
                best_metrics = {
                    "val_loss": val_metrics["loss"],
                    "val_acc": val_metrics["accuracy"],
                    "val_crack_precision": val_metrics["precision"],
                    "val_crack_recall": val_metrics["recall"],
                    "val_crack_f1": val_metrics["f1"],
                    "val_crack_f2": val_metrics["f2"],
                }
                save_checkpoint(
                    path=ckpt_path,
                    model=model,
                    class_names=CLASS_NAMES,
                    image_size=IMAGE_SIZE,
                    mean=IMAGENET_MEAN,
                    std=IMAGENET_STD,
                    use_clahe=USE_CLAHE,
                    architecture=ARCHITECTURE_NAME,
                    dataset_name=dataset_name,
                    seed=seed,
                    run_id=run_id,
                    best_epoch=best_epoch,
                    best_metrics=best_metrics,
                )
                no_improve_count = 0
            else:
                no_improve_count += 1

            record = {
                "epoch": global_epoch,
                "phase": phase_name,
                "phase_epoch": phase_ep,
                "train_loss": float(train_loss),
                "train_acc": float(train_acc),
                "val_loss": float(val_metrics["loss"]),
                "val_acc": float(val_metrics["accuracy"]),
                "val_crack_precision": float(val_metrics["precision"]),
                "val_crack_recall": float(val_metrics["recall"]),
                "val_crack_f1": float(val_metrics["f1"]),
                "val_crack_f2": float(val_metrics["f2"]),
                "lr": current_lr,
                "epoch_seconds": round(elapsed, 2),
                "is_best": improved,
            }
            epoch_history.append(record)

            star = " *BEST*" if improved else ""
            log(
                f"Epoch {global_epoch:2d} [{phase_name:8s} {phase_ep}/{num_epochs}] "
                f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
                f"val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['accuracy']:.4f} "
                f"P={val_metrics['precision']:.4f} R={val_metrics['recall']:.4f} "
                f"F1={val_metrics['f1']:.4f} F2={val_metrics['f2']:.4f} | "
                f"lr={current_lr:.1e} time={elapsed:.2f}s{star}"
            )

            if use_early_stop and no_improve_count >= EARLY_STOP_PATIENCE:
                log(
                    f"Early stopping triggered in {phase_name} after "
                    f"{EARLY_STOP_PATIENCE} epochs without val crack F2 improvement."
                )
                break

    run_phase(
        phase_name="head",
        num_epochs=epochs_head,
        lr=HEAD_LR,
        use_scheduler=False,
        use_early_stop=False,
    )
    run_phase(
        phase_name="finetune",
        num_epochs=epochs_finetune,
        lr=FINETUNE_LR,
        use_scheduler=True,
        use_early_stop=True,
    )

    if train_dataset.skipped_count > 0 or val_dataset.skipped_count > 0:
        log(
            f"Skipped unreadable images: train={train_dataset.skipped_count}, "
            f"val={val_dataset.skipped_count}"
        )

    log(
        f"\nTraining complete. Best epoch={best_epoch}, "
        f"best val crack F2={best_f2:.4f}, best val loss={best_loss:.4f}"
    )
    log(f"Checkpoint saved to: {ckpt_path}")

    history_payload = {
        "run_id": run_id,
        "architecture": ARCHITECTURE_NAME,
        "dataset_name": dataset_name,
        "data_dir": str(data_root),
        "device": str(device),
        "seed": seed,
        "batch_size": batch_size,
        "max_per_class": max_per_class,
        "class_names": list(CLASS_NAMES),
        "class_counts": class_counts,
        "class_weights": [float(w) for w in class_weights.tolist()],
        "best_epoch": best_epoch,
        "best_metrics": best_metrics,
        "epochs": epoch_history,
    }
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history_payload, f, indent=2)
    with open(log_path, "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines) + "\n")

    return history_payload


def main() -> int:
    """CLI entry point for model training."""
    parser = argparse.ArgumentParser(
        description="Train VIPER MobileNetV3-Small crack detector."
    )
    parser.add_argument(
        "--epochs-head",
        type=int,
        default=HEAD_EPOCHS,
        help=f"Head-only epochs with frozen backbone (default: {HEAD_EPOCHS}).",
    )
    parser.add_argument(
        "--epochs-finetune",
        type=int,
        default=FINETUNE_EPOCHS,
        help=f"Fine-tuning epochs with all layers unfrozen (default: {FINETUNE_EPOCHS}).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
        help=f"Mini-batch size (default: {BATCH_SIZE}).",
    )
    parser.add_argument(
        "--max-per-class",
        type=int,
        default=None,
        help="Optional cap on training images per class for quick trial runs.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
        help=f"Random seed (default: {SEED}).",
    )
    parser.add_argument(
        "--data-dir",
        default=DATA_DIR,
        help=f"Prepared dataset root (default: {DATA_DIR}).",
    )
    parser.add_argument(
        "--model-path",
        default=MODEL_PATH,
        help=f"Output checkpoint path (default: {MODEL_PATH}).",
    )
    parser.add_argument(
        "--output-dir",
        default=OUTPUT_DIR,
        help=f"Directory for history.json and train_log.txt (default: {OUTPUT_DIR}).",
    )
    args = parser.parse_args()

    try:
        train_model(
            data_dir=args.data_dir,
            model_path=args.model_path,
            output_dir=args.output_dir,
            epochs_head=args.epochs_head,
            epochs_finetune=args.epochs_finetune,
            batch_size=args.batch_size,
            max_per_class=args.max_per_class,
            seed=args.seed,
        )
    except Exception as exc:
        print(f"ERROR: Training failed: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
