"""PyTorch Dataset, training augmentations, and DataLoader builders.

Reads the standard two-class folder layout (<split>/crack, <split>/no_crack)
and delegates resizing/normalisation to src.preprocessing so training and
inference stay identical (Risk R8).
"""

import logging
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.config import (
    BATCH_SIZE,
    CLASS_NAMES,
    DATA_DIR,
    IMAGE_SIZE,
    NUM_WORKERS,
    SEED,
    SUPPORTED_EXTENSIONS,
    USE_CLAHE,
)
from src.preprocessing import load_image_rgb, resize_and_normalise

logger = logging.getLogger(__name__)


def augment_rgb(
    rgb: np.ndarray, rng: random.Random | None = None
) -> np.ndarray:
    """Apply label-preserving crack augmentations to an RGB uint8 array.

    Cracks have no preferred orientation, so flips and 90-degree rotations are
    safe. Aggressive random crops are avoided so thin cracks near edges are
    not cut out.
    """
    rand = rng if rng is not None else random
    out = rgb

    if rand.random() < 0.5:
        out = cv2.flip(out, 1)  # horizontal flip
    if rand.random() < 0.5:
        out = cv2.flip(out, 0)  # vertical flip

    # Random 0, 90, 180, or 270 degree rotation
    k_90 = rand.randint(0, 3)
    if k_90 == 1:
        out = cv2.rotate(out, cv2.ROTATE_90_CLOCKWISE)
    elif k_90 == 2:
        out = cv2.rotate(out, cv2.ROTATE_180)
    elif k_90 == 3:
        out = cv2.rotate(out, cv2.ROTATE_90_COUNTERCLOCKWISE)

    # Small continuous rotation up to +-30 degrees using border reflection
    # so artificial black corners do not mimic cracks
    if rand.random() < 0.5:
        angle = rand.uniform(-30.0, 30.0)
        h, w = out.shape[:2]
        matrix = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
        out = cv2.warpAffine(
            out, matrix, (w, h), borderMode=cv2.BORDER_REFLECT_101
        )

    # Mild brightness and contrast jitter
    if rand.random() < 0.5:
        alpha = rand.uniform(0.85, 1.15)  # contrast
        beta = rand.uniform(-15.0, 15.0)  # brightness
        out = cv2.convertScaleAbs(out, alpha=alpha, beta=beta)

    # Occasional slight Gaussian blur for focus/motion variation
    if rand.random() < 0.2:
        out = cv2.GaussianBlur(out, (3, 3), sigmaX=0.8)

    return out


def scan_class_folder(
    split_dir: Path,
    class_names: list[str] = CLASS_NAMES,
    max_per_class: int | None = None,
    seed: int = SEED,
) -> list[tuple[Path, int]]:
    """Collect (image_path, label_index) pairs from a split folder."""
    if not split_dir.is_dir():
        raise FileNotFoundError(f"Split directory not found: {split_dir}")

    samples: list[tuple[Path, int]] = []
    rng = random.Random(seed)

    for label_idx, class_name in enumerate(class_names):
        class_dir = split_dir / class_name
        if not class_dir.is_dir():
            raise FileNotFoundError(
                f"Expected class folder '{class_dir}' inside '{split_dir}'."
            )

        paths = sorted(
            p
            for p in class_dir.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        )
        if max_per_class is not None and len(paths) > max_per_class:
            # Shuffle deterministically before capping so subset keeps variety
            rng.shuffle(paths)
            paths = sorted(paths[:max_per_class])

        for path in paths:
            samples.append((path, label_idx))

    return samples


def compute_class_counts(
    samples: list[tuple[Path, int]], num_classes: int = len(CLASS_NAMES)
) -> list[int]:
    """Return image count per class index in CLASS_NAMES order."""
    counts = [0] * num_classes
    for _, label in samples:
        counts[label] += 1
    return counts


def compute_class_weights(
    class_counts: list[int],
) -> torch.Tensor:
    """Compute inverse-frequency class weights from training class counts."""
    total = sum(class_counts)
    num_classes = len(class_counts)
    weights = []
    for count in class_counts:
        if count == 0:
            weights.append(0.0)
        else:
            weights.append(total / (num_classes * count))
    return torch.tensor(weights, dtype=torch.float32)


class CrackDataset(Dataset):
    """Dataset for binary crack / no_crack classification from folder layout."""

    def __init__(
        self,
        split_dir: str | Path,
        is_train: bool = False,
        class_names: list[str] = CLASS_NAMES,
        image_size: int = IMAGE_SIZE,
        use_clahe: bool = USE_CLAHE,
        max_per_class: int | None = None,
        seed: int = SEED,
    ) -> None:
        self.split_dir = Path(split_dir)
        self.is_train = is_train
        self.class_names = list(class_names)
        self.image_size = image_size
        self.use_clahe = use_clahe
        self.samples = scan_class_folder(
            self.split_dir,
            class_names=self.class_names,
            max_per_class=max_per_class,
            seed=seed,
        )
        self.class_counts = compute_class_counts(
            self.samples, num_classes=len(self.class_names)
        )
        self.skipped_files: list[Path] = []
        self._rng = random.Random(seed)

    @property
    def skipped_count(self) -> int:
        """Number of unreadable files skipped during iteration."""
        return len(self.skipped_files)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        num_samples = len(self.samples)
        if num_samples == 0:
            raise RuntimeError(f"Dataset is empty: {self.split_dir}")

        # Try current item; if unreadable, log and advance so training continues
        for offset in range(num_samples):
            current_idx = (index + offset) % num_samples
            path, label = self.samples[current_idx]
            try:
                rgb = load_image_rgb(path)
            except (FileNotFoundError, ValueError, OSError) as exc:
                if path not in self.skipped_files:
                    self.skipped_files.append(path)
                    logger.warning(
                        "Skipping unreadable image '%s': %s", path, exc
                    )
                continue

            if self.is_train:
                rgb = augment_rgb(rgb, rng=self._rng)

            tensor = resize_and_normalise(
                rgb, image_size=self.image_size, use_clahe=self.use_clahe
            )
            return tensor, label

        raise RuntimeError(
            f"All {num_samples} images in '{self.split_dir}' failed to load."
        )


def build_split_loader(
    split_dir: str | Path,
    is_train: bool = False,
    batch_size: int = BATCH_SIZE,
    num_workers: int = NUM_WORKERS,
    max_per_class: int | None = None,
    seed: int = SEED,
    use_clahe: bool = USE_CLAHE,
) -> tuple[DataLoader, CrackDataset]:
    """Create a DataLoader and its underlying CrackDataset for one split."""
    dataset = CrackDataset(
        split_dir=split_dir,
        is_train=is_train,
        max_per_class=max_per_class,
        seed=seed,
        use_clahe=use_clahe,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=is_train,
        num_workers=num_workers,
        pin_memory=False,
    )
    return loader, dataset


def build_train_val_loaders(
    data_dir: str | Path = DATA_DIR,
    batch_size: int = BATCH_SIZE,
    num_workers: int = NUM_WORKERS,
    max_per_class: int | None = None,
    seed: int = SEED,
    use_clahe: bool = USE_CLAHE,
) -> dict:
    """Build train and val DataLoaders plus training class counts and weights.

    Does not touch the test split so test data remains held out until evaluation.
    """
    root = Path(data_dir)
    train_loader, train_dataset = build_split_loader(
        root / "train",
        is_train=True,
        batch_size=batch_size,
        num_workers=num_workers,
        max_per_class=max_per_class,
        seed=seed,
        use_clahe=use_clahe,
    )
    val_loader, val_dataset = build_split_loader(
        root / "val",
        is_train=False,
        batch_size=batch_size,
        num_workers=num_workers,
        max_per_class=max_per_class,
        seed=seed,
        use_clahe=use_clahe,
    )
    class_weights = compute_class_weights(train_dataset.class_counts)
    return {
        "train_loader": train_loader,
        "val_loader": val_loader,
        "train_dataset": train_dataset,
        "val_dataset": val_dataset,
        "class_counts": train_dataset.class_counts,
        "class_weights": class_weights,
    }
