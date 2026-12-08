"""Unit tests for dataset splitting, leakage checks, and CrackDataset."""

import csv
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from src.dataset import CrackDataset, build_train_val_loaders, compute_class_weights
from src.prepare_dataset import parse_group_id, prepare_dataset, verify_no_leakage


def _write_synthetic_jpg(path: Path, seed: int) -> None:
    """Write a distinct synthetic RGB image as JPEG."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    path.write_bytes(buf.tobytes())


def _build_synthetic_sdnet(source_dir: Path) -> None:
    """Create a synthetic SDNET2018-like tree with 30 photo groups across D/P/W."""
    seed = 1
    for surface, prefix in [("D", 7000), ("P", 1), ("W", 7100)]:
        cracked_dir = source_dir / surface / f"C{surface}"
        uncracked_dir = source_dir / surface / f"U{surface}"
        for g_offset in range(10):
            photo_id = f"{prefix + g_offset:03d}" if surface == "P" else str(prefix + g_offset)
            # Same photo_id appears in both cracked and uncracked folders
            _write_synthetic_jpg(cracked_dir / f"{photo_id}-1.jpg", seed)
            seed += 1
            if g_offset == 0 and surface == "W":
                # Multi-separator sub-patch name like 7107-100_2.jpg
                _write_synthetic_jpg(cracked_dir / f"{photo_id}-100_2.jpg", seed)
                seed += 1
            for p_idx in (2, 3, 4):
                _write_synthetic_jpg(uncracked_dir / f"{photo_id}-{p_idx}.jpg", seed)
                seed += 1


def test_group_id_excludes_class_folder_and_handles_subpatches() -> None:
    """Group IDs must be '<surface>/<photo_id>' without CD/UD folder names."""
    gid_1, ok_1 = parse_group_id("D", "7001-115")
    gid_2, ok_2 = parse_group_id("D", "7001-1")
    gid_sub, ok_sub = parse_group_id("W", "7107-100_2")
    assert ok_1 and ok_2 and ok_sub
    assert gid_1 == "D/7001"
    assert gid_2 == "D/7001"
    assert gid_sub == "W/7107"


def test_prepare_dataset_no_leakage_and_reproducible(tmp_path) -> None:
    """Splits must isolate groups/MD5s, match ratios within tolerance, and repeat."""
    source_dir = tmp_path / "raw_sdnet"
    _build_synthetic_sdnet(source_dir)

    # Insert an exact duplicate image under a different group_id to verify MD5 check
    dup_source = source_dir / "D" / "UD" / "7000-2.jpg"
    dup_target = source_dir / "P" / "UP" / "999-1.jpg"
    dup_target.write_bytes(dup_source.read_bytes())

    out_1 = tmp_path / "split_1"
    passed_1, rows_1 = prepare_dataset(source_dir, out_1, seed=42)
    assert passed_1 is True

    # Verify manifest exists and contains exact 7 columns
    manifest_path = out_1 / "split_manifest.csv"
    assert manifest_path.is_file()
    with open(manifest_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == [
            "filepath",
            "original_path",
            "label",
            "surface",
            "group_id",
            "md5",
            "split",
        ]

    # Verify split ratios are close to 70/15/15
    total = len(rows_1)
    train_frac = sum(1 for r in rows_1 if r["split"] == "train") / total
    val_frac = sum(1 for r in rows_1 if r["split"] == "val") / total
    test_frac = sum(1 for r in rows_1 if r["split"] == "test") / total
    assert 0.55 <= train_frac <= 0.85
    assert 0.05 <= val_frac <= 0.30
    assert 0.05 <= test_frac <= 0.30

    # Verify reproducibility with same seed
    out_2 = tmp_path / "split_2"
    passed_2, rows_2 = prepare_dataset(source_dir, out_2, seed=42)
    assert passed_2 is True
    map_1 = {r["original_path"]: r["split"] for r in rows_1}
    map_2 = {r["original_path"]: r["split"] for r in rows_2}
    assert map_1 == map_2


def test_holdout_surface_isolates_test_surface(tmp_path) -> None:
    """--holdout-surface W must place all W images exclusively in test."""
    source_dir = tmp_path / "raw_sdnet"
    _build_synthetic_sdnet(source_dir)

    out = tmp_path / "split_holdout"
    passed, rows = prepare_dataset(source_dir, out, seed=42, holdout_surface="W")
    assert passed is True
    assert all(r["split"] == "test" for r in rows if r["surface"] == "W")
    assert all(r["surface"] == "W" for r in rows if r["split"] == "test")


def test_verify_no_leakage_catches_group_and_md5_overlap() -> None:
    """Leakage checker must fail when a group_id or MD5 appears in two splits."""
    bad_group_rows = [
        {"group_id": "D/7001", "md5": "aaa", "split": "train"},
        {"group_id": "D/7001", "md5": "bbb", "split": "test"},
    ]
    passed_g, errs_g = verify_no_leakage(bad_group_rows)
    assert passed_g is False
    assert errs_g

    bad_md5_rows = [
        {"group_id": "D/7001", "md5": "samehash", "split": "train"},
        {"group_id": "P/001", "md5": "samehash", "split": "val"},
    ]
    passed_m, errs_m = verify_no_leakage(bad_md5_rows)
    assert passed_m is False
    assert errs_m


def test_unparseable_filename_fails_without_allow_ungrouped(tmp_path) -> None:
    """Unparseable filenames must raise ValueError unless --allow-ungrouped is set."""
    source_dir = tmp_path / "raw_bad"
    _write_synthetic_jpg(source_dir / "D" / "CD" / "badname.jpg", 10)
    with pytest.raises(ValueError):
        prepare_dataset(source_dir, tmp_path / "out_fail", allow_ungrouped=False)


def test_dataset_determinism_augmentation_and_corrupt_skip(tmp_path) -> None:
    """Val transform must be deterministic; train varies; corrupt files are skipped."""
    source_dir = tmp_path / "raw_sdnet"
    _build_synthetic_sdnet(source_dir)
    split_dir = tmp_path / "prepared"
    passed, _ = prepare_dataset(source_dir, split_dir, seed=42)
    assert passed is True

    # Validation dataset is deterministic
    val_ds = CrackDataset(split_dir / "val", is_train=False, seed=42)
    t1, label_1 = val_ds[0]
    t2, label_2 = val_ds[0]
    assert label_1 == label_2
    assert torch.equal(t1, t2)

    # Training dataset applies random augmentations across calls
    train_ds = CrackDataset(split_dir / "train", is_train=True, seed=42)
    aug_1, _ = train_ds[0]
    aug_2, _ = train_ds[0]
    assert aug_1.shape == (3, 224, 224)
    assert not torch.equal(aug_1, aug_2)

    # Corrupt file in validation is skipped gracefully without crashing loader
    corrupt_file = split_dir / "val" / "crack" / "corrupt_img.jpg"
    corrupt_file.write_bytes(b"corrupt-data")
    loaders = build_train_val_loaders(split_dir, batch_size=8, seed=42)
    for _batch_x, _batch_y in loaders["val_loader"]:
        pass
    assert loaders["val_dataset"].skipped_count == 1

    # Minority class (crack=0) receives higher weight than majority class (no_crack=1)
    weights = compute_class_weights([10, 90])
    assert weights[0] > weights[1]
