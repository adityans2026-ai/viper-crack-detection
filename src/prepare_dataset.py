"""Prepare train/val/test dataset splits with group-aware leakage control.

Converts raw SDNET2018 folders (D/CD, D/UD, P/CP, P/UP, W/CW, W/UW) into:
    <output>/train/crack, <output>/train/no_crack
    <output>/val/crack,   <output>/val/no_crack
    <output>/test/crack,  <output>/test/no_crack
    <output>/split_manifest.csv

Usage:
    python -m src.prepare_dataset --source "C:/datasets/SDNET2018/data" --output "C:/datasets/viper_split"
"""

import argparse
import csv
import hashlib
import json
import os
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

from src.config import (
    CLASS_NAMES,
    DATA_DIR,
    GROUP_ID_PATTERN,
    SDNET_FOLDER_MAP,
    SDNET_SURFACES,
    SEED,
    SUPPORTED_EXTENSIONS,
)

GROUP_REGEX = re.compile(GROUP_ID_PATTERN)


def compute_md5(file_path: Path, chunk_size: int = 65536) -> str:
    """Compute the MD5 hex digest of a file."""
    digest = hashlib.md5()
    with open(file_path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def parse_group_id(
    surface: str, stem: str, allow_ungrouped: bool = False
) -> tuple[str, bool]:
    """Extract '<surface>/<photo_id>' from a filename stem without class folder.

    Returns (group_id, matched). Raises ValueError when unparseable unless
    allow_ungrouped is True.
    """
    match = GROUP_REGEX.match(stem)
    if match:
        photo_id = match.group("photo_id")
        return f"{surface}/{photo_id}", True

    if not allow_ungrouped:
        raise ValueError(
            f"Could not parse group_id from filename stem '{stem}' using "
            f"pattern '{GROUP_ID_PATTERN}'. Pass --allow-ungrouped to override."
        )

    return f"{surface}/UNGROUPED_{stem}", False


def discover_images(
    source_dir: Path,
    surfaces: list[str],
    allow_ungrouped: bool = False,
) -> tuple[list[dict], int]:
    """Scan SDNET2018 folders and build metadata records for each image."""
    allowed_surfaces = {s.upper() for s in surfaces}
    records: list[dict] = []
    ungrouped_count = 0

    for root, dirs, files in os.walk(source_dir):
        dirs.sort()
        files.sort()
        folder = Path(root)
        folder_key = folder.name.upper()
        if folder_key not in SDNET_FOLDER_MAP:
            continue

        label = SDNET_FOLDER_MAP[folder_key]
        surface = folder_key[1]  # 'D', 'P', or 'W'
        if surface not in allowed_surfaces:
            continue

        for filename in files:
            file_path = folder / filename
            if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue

            group_id, matched = parse_group_id(
                surface, file_path.stem, allow_ungrouped=allow_ungrouped
            )
            if not matched:
                ungrouped_count += 1

            records.append(
                {
                    "original_path": file_path,
                    "label": label,
                    "surface": surface,
                    "group_id": group_id,
                }
            )

    return records, ungrouped_count


def attach_md5_and_deduplicate(
    records: list[dict],
) -> tuple[list[dict], int]:
    """Compute MD5 hashes and ensure no hash spans multiple group IDs.

    If identical file content appears in different groups, duplicate copies
    outside the first group are dropped so the same image content can never
    appear in two splits.
    """
    seen_md5_group: dict[str, str] = {}
    deduped: list[dict] = []
    dropped_duplicates = 0

    for rec in records:
        md5_hash = compute_md5(rec["original_path"])
        rec["md5"] = md5_hash
        first_group = seen_md5_group.get(md5_hash)
        if first_group is None:
            seen_md5_group[md5_hash] = rec["group_id"]
            deduped.append(rec)
        elif first_group == rec["group_id"]:
            # Same group will always land in the same split
            deduped.append(rec)
        else:
            dropped_duplicates += 1

    return deduped, dropped_duplicates


def _split_train_val_indices(
    labels: list[int],
    groups: list[str],
    train_fraction: float,
    seed: int,
) -> tuple[list[int], list[int]]:
    """Split indices into train and val by group using scikit-learn."""
    unique_groups = len(set(groups))
    n_splits = 10
    if unique_groups >= n_splits:
        sgkf = StratifiedGroupKFold(
            n_splits=n_splits, shuffle=True, random_state=seed
        )
        train_folds = max(1, min(n_splits - 1, round(train_fraction * n_splits)))
        fold_indices = [
            val_idx for _, val_idx in sgkf.split(labels, labels, groups)
        ]
        train_idx = [i for f in fold_indices[:train_folds] for i in f]
        val_idx = [i for f in fold_indices[train_folds:] for i in f]
        if train_idx and val_idx:
            return train_idx, val_idx

    gss = GroupShuffleSplit(
        n_splits=1, train_size=train_fraction, random_state=seed
    )
    train_arr, val_arr = next(gss.split(labels, labels, groups))
    return train_arr.tolist(), val_arr.tolist()


def assign_splits(
    records: list[dict],
    seed: int = SEED,
    holdout_surface: str | None = None,
) -> list[dict]:
    """Assign each record to 'train', 'val', or 'test' strictly by group_id.

    Default split is 70% train / 15% val / 15% test via StratifiedGroupKFold
    (two-stage: 70/30 then 50/50 on the 30% remainder). When holdout_surface
    is provided, that entire surface becomes 'test' and the remaining surfaces
    are split into 'train' and 'val'.
    """
    if not records:
        raise ValueError("No records available to split.")

    label_to_int = {name: idx for idx, name in enumerate(CLASS_NAMES)}

    if holdout_surface is not None:
        holdout = holdout_surface.upper()
        rem_indices: list[int] = []
        for idx, rec in enumerate(records):
            if rec["surface"] == holdout:
                rec["split"] = "test"
            else:
                rem_indices.append(idx)

        if not rem_indices:
            raise ValueError(
                f"Holdout surface '{holdout}' left no images for train/val."
            )
        if len(rem_indices) == len(records):
            raise ValueError(
                f"No images found for holdout surface '{holdout}'."
            )

        rem_labels = [label_to_int[records[i]["label"]] for i in rem_indices]
        rem_groups = [records[i]["group_id"] for i in rem_indices]
        # 70 / (70 + 15) keeps the same train-to-val proportion
        tr_pos, va_pos = _split_train_val_indices(
            rem_labels, rem_groups, train_fraction=0.70 / 0.85, seed=seed
        )
        for p in tr_pos:
            records[rem_indices[p]]["split"] = "train"
        for p in va_pos:
            records[rem_indices[p]]["split"] = "val"
        return records

    labels = [label_to_int[r["label"]] for r in records]
    groups = [r["group_id"] for r in records]

    # Stage 1: 70% train, 30% temporary (val + test)
    unique_groups = len(set(groups))
    if unique_groups >= 10:
        sgkf_outer = StratifiedGroupKFold(
            n_splits=10, shuffle=True, random_state=seed
        )
        folds = [val_idx for _, val_idx in sgkf_outer.split(labels, labels, groups)]
        train_idx = [i for f in folds[:7] for i in f]
        temp_idx = [i for f in folds[7:] for i in f]
    else:
        gss_outer = GroupShuffleSplit(
            n_splits=1, test_size=0.30, random_state=seed
        )
        tr_arr, tmp_arr = next(gss_outer.split(labels, labels, groups))
        train_idx = tr_arr.tolist()
        temp_idx = tmp_arr.tolist()

    # Stage 2: split the 30% temporary pool evenly into 15% val and 15% test
    temp_labels = [labels[i] for i in temp_idx]
    temp_groups = [groups[i] for i in temp_idx]
    temp_unique_groups = len(set(temp_groups))

    if temp_unique_groups >= 2 and min(Counter(temp_labels).values(), default=0) >= 2:
        sgkf_inner = StratifiedGroupKFold(
            n_splits=2, shuffle=True, random_state=seed
        )
        val_rel, test_rel = next(
            sgkf_inner.split(temp_labels, temp_labels, temp_groups)
        )
        val_idx = [temp_idx[i] for i in val_rel.tolist()]
        test_idx = [temp_idx[i] for i in test_rel.tolist()]
    else:
        gss_inner = GroupShuffleSplit(
            n_splits=1, test_size=0.50, random_state=seed
        )
        val_rel, test_rel = next(
            gss_inner.split(temp_labels, temp_labels, temp_groups)
        )
        val_idx = [temp_idx[i] for i in val_rel.tolist()]
        test_idx = [temp_idx[i] for i in test_rel.tolist()]

    for i in train_idx:
        records[i]["split"] = "train"
    for i in val_idx:
        records[i]["split"] = "val"
    for i in test_idx:
        records[i]["split"] = "test"

    return records


def apply_max_per_class(
    records: list[dict], max_per_class: int | None, seed: int = SEED
) -> list[dict]:
    """Optionally cap total images per class while preserving split ratios."""
    if max_per_class is None:
        return records

    rng = random.Random(seed)
    split_ratios = {"train": 0.70, "val": 0.15, "test": 0.15}
    kept: list[dict] = []

    for label in CLASS_NAMES:
        for split_name, ratio in split_ratios.items():
            pool = [
                r
                for r in records
                if r["label"] == label and r["split"] == split_name
            ]
            rng.shuffle(pool)
            cap = max(1, round(max_per_class * ratio)) if pool else 0
            kept.extend(pool[:cap])

    return kept


def copy_split_files(records: list[dict], output_dir: Path) -> list[dict]:
    """Copy images into <output>/<split>/<label>/<surface>_<filename>.

    Uses file copies (never symlinks) to avoid Windows admin-rights errors.
    Clears any existing train/val/test directories first so stale runs do not
    mix into a new split.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    for split_name in ("train", "val", "test"):
        split_path = output_dir / split_name
        if split_path.exists():
            shutil.rmtree(split_path)
        for label in CLASS_NAMES:
            (split_path / label).mkdir(parents=True, exist_ok=True)

    used_targets: set[Path] = set()
    manifest_rows: list[dict] = []

    for rec in records:
        src_path: Path = rec["original_path"]
        split_name = rec["split"]
        label = rec["label"]
        surface = rec["surface"]

        # Prefix with surface letter to avoid name collisions across surfaces
        dest_dir = output_dir / split_name / label
        dest_name = f"{surface}_{src_path.name}"
        dest_path = dest_dir / dest_name
        counter = 1
        while dest_path in used_targets or dest_path.exists():
            dest_name = f"{surface}_{src_path.stem}_{counter}{src_path.suffix}"
            dest_path = dest_dir / dest_name
            counter += 1

        used_targets.add(dest_path)
        shutil.copy2(src_path, dest_path)

        manifest_rows.append(
            {
                "filepath": dest_path.relative_to(output_dir).as_posix(),
                "original_path": str(src_path),
                "label": label,
                "surface": surface,
                "group_id": rec["group_id"],
                "md5": rec["md5"],
                "split": split_name,
            }
        )

    return manifest_rows


def write_manifest(manifest_rows: list[dict], output_dir: Path) -> Path:
    """Write split_manifest.csv with the required 7 columns."""
    manifest_path = output_dir / "split_manifest.csv"
    fieldnames = [
        "filepath",
        "original_path",
        "label",
        "surface",
        "group_id",
        "md5",
        "split",
    ]
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(manifest_rows)
    return manifest_path


def verify_no_leakage(manifest_rows: list[dict]) -> tuple[bool, list[str]]:
    """Verify no group_id and no MD5 hash appears in more than one split."""
    group_splits: dict[str, set[str]] = defaultdict(set)
    md5_splits: dict[str, set[str]] = defaultdict(set)

    for row in manifest_rows:
        group_splits[row["group_id"]].add(row["split"])
        md5_splits[row["md5"]].add(row["split"])

    leaked_groups = sorted(g for g, sp in group_splits.items() if len(sp) > 1)
    leaked_hashes = sorted(h for h, sp in md5_splits.items() if len(sp) > 1)

    errors: list[str] = []
    if leaked_groups:
        errors.append(
            f"Group leakage detected in {len(leaked_groups)} group(s): "
            f"{leaked_groups[:5]}"
        )
    if leaked_hashes:
        errors.append(
            f"MD5 hash leakage detected in {len(leaked_hashes)} hash(es): "
            f"{leaked_hashes[:5]}"
        )

    return len(errors) == 0, errors


def print_dataset_summary(
    records: list[dict],
    dropped_duplicates: int,
    ungrouped_count: int,
) -> None:
    """Print per-surface unique group counts and per-split statistics."""
    surface_groups: dict[str, set[str]] = defaultdict(set)
    for rec in records:
        surface_groups[rec["surface"]].add(rec["group_id"])

    print("=== Unique Photo Groups Per Surface ===")
    for surface in sorted(surface_groups):
        print(f"  {surface}: {len(surface_groups[surface])} unique groups")
    total_groups = sum(len(v) for v in surface_groups.values())
    print(f"  Total unique groups: {total_groups}")

    print("\n=== Duplicate & Grouping Checks ===")
    print(f"  Cross-group exact MD5 duplicates dropped: {dropped_duplicates}")
    print(f"  Unparseable filenames (ungrouped): {ungrouped_count}")

    print("\n=== Split Statistics ===")
    for split_name in ("train", "val", "test"):
        split_recs = [r for r in records if r["split"] == split_name]
        total = len(split_recs)
        cracks = sum(1 for r in split_recs if r["label"] == "crack")
        no_cracks = total - cracks
        crack_pct = (100.0 * cracks / total) if total > 0 else 0.0
        unique_groups = len({r["group_id"] for r in split_recs})
        print(
            f"  {split_name:5s}: {total:6d} images "
            f"(crack={cracks:5d}, no_crack={no_cracks:5d}, "
            f"crack%={crack_pct:5.2f}%, unique_groups={unique_groups:3d})"
        )


def prepare_dataset(
    source_dir: Path,
    output_dir: Path,
    seed: int = SEED,
    max_per_class: int | None = None,
    surfaces: list[str] | None = None,
    allow_ungrouped: bool = False,
    holdout_surface: str | None = None,
) -> tuple[bool, list[dict]]:
    """Run the full dataset preparation pipeline and return (passed, manifest)."""
    selected_surfaces = surfaces if surfaces is not None else list(SDNET_SURFACES)

    records, ungrouped_count = discover_images(
        source_dir, surfaces=selected_surfaces, allow_ungrouped=allow_ungrouped
    )
    if not records:
        raise ValueError(
            f"No supported images found under '{source_dir}' for surfaces {selected_surfaces}."
        )

    if ungrouped_count > 0:
        print(
            f"WARNING: --allow-ungrouped was set and {ungrouped_count} files "
            "could not be parsed for a group_id. Data leakage cannot be excluded!"
        )

    records, dropped_duplicates = attach_md5_and_deduplicate(records)
    records = assign_splits(
        records, seed=seed, holdout_surface=holdout_surface
    )
    records = apply_max_per_class(records, max_per_class=max_per_class, seed=seed)

    print_dataset_summary(records, dropped_duplicates, ungrouped_count)

    manifest_rows = copy_split_files(records, output_dir)
    manifest_path = write_manifest(manifest_rows, output_dir)

    metadata = {
        "source_dir": str(source_dir),
        "output_dir": str(output_dir),
        "seed": seed,
        "max_per_class": max_per_class,
        "surfaces": selected_surfaces,
        "holdout_surface": holdout_surface,
        "allow_ungrouped": allow_ungrouped,
        "ungrouped_count": ungrouped_count,
        "dropped_cross_group_duplicates": dropped_duplicates,
        "total_copied_images": len(manifest_rows),
    }
    with open(output_dir / "split_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    passed, errors = verify_no_leakage(manifest_rows)
    print(f"\nManifest written: {manifest_path}")
    if passed:
        print("LEAKAGE CHECK: PASS (0 overlapping group_ids, 0 overlapping MD5 hashes)")
    else:
        print("LEAKAGE CHECK: FAIL")
        for err in errors:
            print(f"  - {err}")

    return passed, manifest_rows


def main() -> int:
    """CLI entry point for dataset preparation."""
    parser = argparse.ArgumentParser(
        description="Prepare group-split train/val/test folders from SDNET2018."
    )
    parser.add_argument(
        "--source",
        required=True,
        help="Path to raw SDNET2018 folder (containing D/P/W or CD/UD folders).",
    )
    parser.add_argument(
        "--output",
        default=DATA_DIR,
        help=f"Output root directory for splits (default: {DATA_DIR}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
        help=f"Random seed for group splitting (default: {SEED}).",
    )
    parser.add_argument(
        "--max-per-class",
        type=int,
        default=None,
        help="Optional cap on final image count per class.",
    )
    parser.add_argument(
        "--surfaces",
        nargs="+",
        default=list(SDNET_SURFACES),
        help="Surface codes to include (default: D P W).",
    )
    parser.add_argument(
        "--allow-ungrouped",
        action="store_true",
        help="Allow files whose filename does not match the group_id regex (not recommended).",
    )
    parser.add_argument(
        "--holdout-surface",
        choices=list(SDNET_SURFACES),
        default=None,
        help="Optional surface code (D, P, or W) to hold out entirely as the test set.",
    )
    args = parser.parse_args()

    source_dir = Path(args.source).expanduser().resolve()
    output_dir = Path(args.output).expanduser().resolve()
    if not source_dir.is_dir():
        print(f"ERROR: Source directory does not exist: {source_dir}")
        return 1

    try:
        passed, _ = prepare_dataset(
            source_dir=source_dir,
            output_dir=output_dir,
            seed=args.seed,
            max_per_class=args.max_per_class,
            surfaces=args.surfaces,
            allow_ungrouped=args.allow_ungrouped,
            holdout_surface=args.holdout_surface,
        )
    except Exception as exc:
        print(f"ERROR: {exc}")
        return 1

    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
