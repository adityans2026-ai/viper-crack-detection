"""Held-out evaluation, validation threshold tuning, and report generation.

Usage:
    python -m src.evaluate --tune-threshold
    python -m src.evaluate --threshold 0.40

Threshold tuning uses ONLY the validation split. The test split is evaluated
once with the selected threshold and is never used for tuning.
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import matplotlib

# Use non-interactive backend so plots save cleanly on headless or CI runs
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
import torch
from torch.utils.data import DataLoader

from src.config import (
    BATCH_SIZE,
    CRACK_THRESHOLD,
    DATA_DIR,
    MODEL_PATH,
    NUM_WORKERS,
    OUTPUT_DIR,
    SEED,
    STATUS_BANNER,
    TARGET_VAL_RECALL,
)
from src.dataset import CrackDataset
from src.model import load_checkpoint
from src.utils import get_device

THRESHOLD_MIN = 0.05
THRESHOLD_MAX = 0.95
THRESHOLD_STEP = 0.01


def collect_predictions(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    crack_idx: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Run inference on a DataLoader and return (y_true, crack_scores)."""
    model.eval()
    all_targets: list[int] = []
    all_scores: list[float] = []

    with torch.inference_mode():
        for inputs, targets in loader:
            inputs = inputs.to(device)
            logits = model(inputs)
            probs = torch.softmax(logits, dim=1)[:, crack_idx]
            all_targets.extend(targets.tolist())
            all_scores.extend(probs.cpu().tolist())

    return (
        np.asarray(all_targets, dtype=np.int64),
        np.asarray(all_scores, dtype=np.float64),
    )


def compute_threshold_row(
    y_true: np.ndarray,
    crack_scores: np.ndarray,
    crack_idx: int,
    no_crack_idx: int,
    threshold: float,
) -> dict[str, float | int]:
    """Compute precision, recall, F1, and false positives at one threshold."""
    actual_crack = y_true == crack_idx
    pred_crack = crack_scores >= threshold

    y_pred = np.where(pred_crack, crack_idx, no_crack_idx)
    tp = int(np.sum(actual_crack & pred_crack))
    fp = int(np.sum((~actual_crack) & pred_crack))
    fn = int(np.sum(actual_crack & (~pred_crack)))

    precision = float(
        precision_score(y_true, y_pred, pos_label=crack_idx, zero_division=0)
    )
    recall = float(
        recall_score(y_true, y_pred, pos_label=crack_idx, zero_division=0)
    )
    f1 = float(
        fbeta_score(
            y_true, y_pred, beta=1.0, pos_label=crack_idx, zero_division=0
        )
    )
    return {
        "threshold": round(float(threshold), 4),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def tune_threshold_on_validation(
    y_val: np.ndarray,
    val_scores: np.ndarray,
    crack_idx: int,
    no_crack_idx: int,
    target_recall: float = TARGET_VAL_RECALL,
) -> tuple[dict, list[dict]]:
    """Select the highest threshold in [0.05, 0.95] meeting target recall.

    Also builds the 0.1..0.9 summary table for inspection. If target_recall
    cannot be reached in [0.05, 0.95], selects the highest threshold that
    achieves the maximum attainable recall and marks target_met=False.
    """
    summary_thresholds = [round(0.1 * i, 1) for i in range(1, 10)]
    summary_table = [
        compute_threshold_row(y_val, val_scores, crack_idx, no_crack_idx, thr)
        for thr in summary_thresholds
    ]

    grid = [
        round(THRESHOLD_MIN + THRESHOLD_STEP * i, 2)
        for i in range(round((THRESHOLD_MAX - THRESHOLD_MIN) / THRESHOLD_STEP) + 1)
    ]
    candidates = [
        compute_threshold_row(y_val, val_scores, crack_idx, no_crack_idx, thr)
        for thr in grid
    ]

    meeting_target = [c for c in candidates if c["recall"] >= target_recall]
    if meeting_target:
        # Highest threshold that still meets recall >= target maximizes precision
        chosen = max(meeting_target, key=lambda c: c["threshold"])
        target_met = True
    else:
        max_recall = max(c["recall"] for c in candidates)
        best_recall_rows = [c for c in candidates if c["recall"] == max_recall]
        chosen = max(best_recall_rows, key=lambda c: c["threshold"])
        target_met = False

    result = {
        "threshold": float(chosen["threshold"]),
        "val_recall": float(chosen["recall"]),
        "val_precision": float(chosen["precision"]),
        "val_f1": float(chosen["f1"]),
        "val_false_positives": int(chosen["fp"]),
        "target_val_recall": float(target_recall),
        "target_met": bool(target_met),
    }
    return result, summary_table


def compute_evaluation_metrics(
    y_true: np.ndarray,
    crack_scores: np.ndarray,
    class_names: list[str],
    class_to_idx: dict[str, int],
    threshold: float,
) -> dict:
    """Compute full binary and per-class metrics with scikit-learn.

    Confusion matrix rows are actual classes and columns are predicted classes,
    ordered strictly as class_names (crack first, no_crack second).
    """
    crack_idx = class_to_idx["crack"]
    no_crack_idx = class_to_idx["no_crack"]
    ordered_labels = [crack_idx, no_crack_idx]
    ordered_names = ["crack", "no_crack"]

    pred_crack = crack_scores >= threshold
    y_pred = np.where(pred_crack, crack_idx, no_crack_idx)

    accuracy = float(accuracy_score(y_true, y_pred))
    crack_precision = float(
        precision_score(y_true, y_pred, pos_label=crack_idx, zero_division=0)
    )
    crack_recall = float(
        recall_score(y_true, y_pred, pos_label=crack_idx, zero_division=0)
    )
    crack_f1 = float(
        fbeta_score(
            y_true, y_pred, beta=1.0, pos_label=crack_idx, zero_division=0
        )
    )
    crack_f2 = float(
        fbeta_score(
            y_true, y_pred, beta=2.0, pos_label=crack_idx, zero_division=0
        )
    )

    report = classification_report(
        y_true,
        y_pred,
        labels=ordered_labels,
        target_names=ordered_names,
        output_dict=True,
        zero_division=0,
    )

    cm = confusion_matrix(y_true, y_pred, labels=ordered_labels)
    tp = int(cm[0, 0])
    fn = int(cm[0, 1])
    fp = int(cm[1, 0])
    tn = int(cm[1, 1])

    y_binary_crack = (y_true == crack_idx).astype(np.int64)
    if len(np.unique(y_binary_crack)) == 2:
        roc_auc = float(roc_auc_score(y_binary_crack, crack_scores))
        pr_auc = float(average_precision_score(y_binary_crack, crack_scores))
    else:
        roc_auc = None
        pr_auc = None

    class_counts = {
        "crack": int(np.sum(y_true == crack_idx)),
        "no_crack": int(np.sum(y_true == no_crack_idx)),
    }

    return {
        "accuracy": accuracy,
        "crack_precision": crack_precision,
        "crack_recall": crack_recall,
        "crack_f1": crack_f1,
        "crack_f2": crack_f2,
        "per_class": {
            name: {
                "precision": float(report[name]["precision"]),
                "recall": float(report[name]["recall"]),
                "f1": float(report[name]["f1-score"]),
                "support": int(report[name]["support"]),
            }
            for name in ordered_names
        },
        "macro_avg": {
            "precision": float(report["macro avg"]["precision"]),
            "recall": float(report["macro avg"]["recall"]),
            "f1": float(report["macro avg"]["f1-score"]),
        },
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_labels": ordered_names,
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "tn": tn,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "test_count": int(len(y_true)),
        "class_counts": class_counts,
        "class_order": list(class_names),
    }


def save_confusion_matrix_plot(
    cm: list[list[int]] | np.ndarray,
    labels: list[str],
    output_path: Path,
    threshold: float,
    run_id: str,
) -> Path:
    """Save an annotated confusion matrix PNG using Matplotlib."""
    cm_arr = np.asarray(cm, dtype=np.int64)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(cm_arr, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        xlabel="Predicted label",
        ylabel="Actual label",
        title=f"Confusion Matrix (threshold={threshold:.2f}, run={run_id})",
    )

    thresh_color = cm_arr.max() / 2.0 if cm_arr.size else 0.0
    for i in range(cm_arr.shape[0]):
        for j in range(cm_arr.shape[1]):
            color = "white" if cm_arr[i, j] > thresh_color else "black"
            ax.text(
                j,
                i,
                f"{cm_arr[i, j]:,}",
                ha="center",
                va="center",
                color=color,
                fontsize=12,
                fontweight="bold",
            )

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def save_loss_curves_plot(history_path: Path, output_path: Path) -> Path | None:
    """Plot training and validation loss vs epoch from history.json."""
    if not history_path.is_file():
        print(f"WARNING: History file not found ({history_path}); skipping loss_curves.png.")
        return None

    history = json.loads(history_path.read_text(encoding="utf-8"))
    epochs_data = history.get("epochs", [])
    if not epochs_data:
        print("WARNING: history.json contains no epochs; skipping loss_curves.png.")
        return None

    epoch_nums = [e["epoch"] for e in epochs_data]
    train_losses = [e["train_loss"] for e in epochs_data]
    val_losses = [e["val_loss"] for e in epochs_data]
    best_epoch = history.get("best_epoch")

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.plot(epoch_nums, train_losses, marker="o", label="Train loss")
    ax.plot(epoch_nums, val_losses, marker="s", label="Validation loss")

    if best_epoch in epoch_nums:
        best_idx = epoch_nums.index(best_epoch)
        ax.axvline(
            best_epoch,
            color="green",
            linestyle="--",
            linewidth=1.2,
            label=f"Best epoch ({best_epoch})",
        )
        ax.scatter(
            [best_epoch],
            [val_losses[best_idx]],
            color="green",
            zorder=5,
            s=60,
        )

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.set_title(f"Training & Validation Loss (run={history.get('run_id', 'unknown')})")
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.5)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def _print_threshold_table(summary_table: list[dict]) -> None:
    """Print validation metrics across thresholds 0.1..0.9."""
    print("\n=== Validation Threshold Sweep (0.1 to 0.9) ===")
    print("  thr   | precision | recall |   F1   | false_positives")
    print("  ------+-----------+--------+--------+----------------")
    for row in summary_table:
        print(
            f"  {row['threshold']:5.1f} |  {row['precision']:7.4f}  | "
            f"{row['recall']:6.4f} | {row['f1']:6.4f} | {row['fp']:14d}"
        )


def evaluate_model(
    data_dir: str | Path = DATA_DIR,
    model_path: str | Path = MODEL_PATH,
    output_dir: str | Path = OUTPUT_DIR,
    tune_threshold: bool = False,
    threshold_override: float | None = None,
    batch_size: int = BATCH_SIZE,
) -> dict:
    """Run validation threshold tuning (optional) and held-out test evaluation."""
    if threshold_override is not None and not (0.0 <= threshold_override <= 1.0):
        raise ValueError("threshold_override must be between 0.0 and 1.0.")

    device = get_device()
    model, metadata = load_checkpoint(model_path, device=device)

    class_names = list(metadata["class_names"])
    class_to_idx = {str(k): int(v) for k, v in metadata["class_to_idx"].items()}
    crack_idx = class_to_idx["crack"]
    no_crack_idx = class_to_idx["no_crack"]
    image_size = int(metadata.get("image_size", 224))
    use_clahe = bool(metadata.get("use_clahe", False))
    run_id = str(metadata.get("run_id", "unknown"))
    dataset_name = str(metadata.get("dataset_name", "SDNET2018"))

    data_root = Path(data_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    threshold_path = out_dir / "threshold.json"

    print(f"Evaluating checkpoint: {model_path}")
    print(f"Run ID: {run_id} | Dataset: {dataset_name} | Device: {device}")

    # Threshold selection (validation split only)
    if tune_threshold:
        val_dataset = CrackDataset(
            split_dir=data_root / "val",
            is_train=False,
            class_names=class_names,
            image_size=image_size,
            use_clahe=use_clahe,
            seed=SEED,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=NUM_WORKERS,
        )
        y_val, val_scores = collect_predictions(model, val_loader, device, crack_idx)
        tuned, summary_table = tune_threshold_on_validation(
            y_val=y_val,
            val_scores=val_scores,
            crack_idx=crack_idx,
            no_crack_idx=no_crack_idx,
            target_recall=TARGET_VAL_RECALL,
        )
        _print_threshold_table(summary_table)

        if not tuned["target_met"]:
            print(
                f"\nWARNING: Target validation crack recall {TARGET_VAL_RECALL:.2f} "
                f"was not achieved in [{THRESHOLD_MIN:.2f}, {THRESHOLD_MAX:.2f}]. "
                f"Using threshold={tuned['threshold']:.2f} with max attainable "
                f"validation recall={tuned['val_recall']:.4f}."
            )

        tuned_payload = {
            "threshold": tuned["threshold"],
            "val_recall": tuned["val_recall"],
            "val_precision": tuned["val_precision"],
            "val_f1": tuned["val_f1"],
            "val_false_positives": tuned["val_false_positives"],
            "target_val_recall": tuned["target_val_recall"],
            "target_met": tuned["target_met"],
            "run_id": run_id,
        }
        threshold_path.write_text(
            json.dumps(tuned_payload, indent=2), encoding="utf-8"
        )
        print(
            f"\nSaved tuned threshold to {threshold_path}: "
            f"threshold={tuned['threshold']:.2f}, "
            f"val_recall={tuned['val_recall']:.4f}, "
            f"val_precision={tuned['val_precision']:.4f}"
        )

    if threshold_override is not None:
        used_threshold = float(threshold_override)
        threshold_source = "cli_override"
    elif threshold_path.is_file():
        saved_thr = json.loads(threshold_path.read_text(encoding="utf-8"))
        if saved_thr.get("run_id") == run_id:
            used_threshold = float(saved_thr["threshold"])
            threshold_source = "threshold.json"
        else:
            print(
                f"WARNING: {threshold_path} belongs to run_id={saved_thr.get('run_id')}, "
                f"not {run_id}. Falling back to default CRACK_THRESHOLD={CRACK_THRESHOLD}."
            )
            used_threshold = float(CRACK_THRESHOLD)
            threshold_source = "default_config"
    else:
        used_threshold = float(CRACK_THRESHOLD)
        threshold_source = "default_config"

    # Held-out test evaluation (run once, never tuned on test)
    test_dataset = CrackDataset(
        split_dir=data_root / "test",
        is_train=False,
        class_names=class_names,
        image_size=image_size,
        use_clahe=use_clahe,
        seed=SEED,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
    )
    y_test, test_scores = collect_predictions(model, test_loader, device, crack_idx)

    metrics = compute_evaluation_metrics(
        y_true=y_test,
        crack_scores=test_scores,
        class_names=class_names,
        class_to_idx=class_to_idx,
        threshold=used_threshold,
    )
    metrics["threshold"] = used_threshold
    metrics["threshold_source"] = threshold_source
    metrics["dataset_name"] = dataset_name
    metrics["run_id"] = run_id
    metrics["evaluated_at_utc"] = datetime.now(timezone.utc).isoformat()
    metrics["status"] = STATUS_BANNER

    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    cm_path = save_confusion_matrix_plot(
        cm=metrics["confusion_matrix"],
        labels=metrics["confusion_matrix_labels"],
        output_path=out_dir / "confusion_matrix.png",
        threshold=used_threshold,
        run_id=run_id,
    )
    loss_path = save_loss_curves_plot(
        history_path=out_dir / "history.json",
        output_path=out_dir / "loss_curves.png",
    )

    print("\n=== Held-Out Test Evaluation ===")
    print(f"  Threshold used : {used_threshold:.2f} ({threshold_source})")
    print(
        f"  Test images    : {metrics['test_count']} "
        f"(crack={metrics['class_counts']['crack']}, "
        f"no_crack={metrics['class_counts']['no_crack']})"
    )
    print(f"  Accuracy       : {metrics['accuracy']:.4f}")
    print(f"  Crack Precision: {metrics['crack_precision']:.4f}")
    print(f"  Crack Recall   : {metrics['crack_recall']:.4f}")
    print(f"  Crack F1       : {metrics['crack_f1']:.4f}")
    print(f"  Crack F2       : {metrics['crack_f2']:.4f}")
    print(
        f"  Macro Avg      : P={metrics['macro_avg']['precision']:.4f}, "
        f"R={metrics['macro_avg']['recall']:.4f}, "
        f"F1={metrics['macro_avg']['f1']:.4f}"
    )
    print(f"  ROC-AUC        : {metrics['roc_auc']:.4f}" if metrics["roc_auc"] is not None else "  ROC-AUC        : N/A")
    print(f"  PR-AUC         : {metrics['pr_auc']:.4f}" if metrics["pr_auc"] is not None else "  PR-AUC         : N/A")
    print(
        f"  Confusion Mat  : TP={metrics['tp']}, FN={metrics['fn']}, "
        f"FP={metrics['fp']}, TN={metrics['tn']}"
    )
    print(f"  Metrics saved  : {metrics_path}")
    print(f"  Plots saved    : {cm_path}" + (f", {loss_path}" if loss_path else ""))

    return metrics


def main() -> int:
    """CLI entry point for evaluation."""
    parser = argparse.ArgumentParser(
        description="Tune threshold on val and evaluate best checkpoint on test."
    )
    parser.add_argument(
        "--tune-threshold",
        action="store_true",
        help="Find the highest validation threshold in [0.05, 0.95] meeting TARGET_VAL_RECALL.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Optional explicit decision threshold override (0.0 to 1.0).",
    )
    parser.add_argument(
        "--data-dir",
        default=DATA_DIR,
        help=f"Prepared dataset root (default: {DATA_DIR}).",
    )
    parser.add_argument(
        "--model-path",
        default=MODEL_PATH,
        help=f"Checkpoint path (default: {MODEL_PATH}).",
    )
    parser.add_argument(
        "--output-dir",
        default=OUTPUT_DIR,
        help=f"Directory for metrics.json, threshold.json, and PNG plots (default: {OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
        help=f"Evaluation mini-batch size (default: {BATCH_SIZE}).",
    )
    args = parser.parse_args()

    try:
        evaluate_model(
            data_dir=args.data_dir,
            model_path=args.model_path,
            output_dir=args.output_dir,
            tune_threshold=args.tune_threshold,
            threshold_override=args.threshold,
            batch_size=args.batch_size,
        )
    except Exception as exc:
        print(f"ERROR: Evaluation failed: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
