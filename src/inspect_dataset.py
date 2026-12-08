"""Inspect a raw crack-detection dataset folder before preparing splits.

Usage (from the project root, with .venv activated):
    python -m src.inspect_dataset --source "D:/datasets/SDNET2018"

This script reads the real folder structure on disk without modifying files,
prints image counts per folder, shows 20 sample filenames across folders, and
tests a candidate group-ID extraction rule so we can confirm Assumptions A2
and A3 before writing src/prepare_dataset.py.
"""

import argparse
import os
import re
import sys
from pathlib import Path

from src.config import (
    GROUP_ID_PATTERN,
    SDNET_FOLDER_MAP,
    SDNET_SURFACES,
    SUPPORTED_EXTENSIONS,
)

# Compiled pattern from config:
# Extracts photo ID before '-' or '_' and trailing patch digits
# (for example: "7001-115.jpg" -> photo_id "7001", patch "115").
CANDIDATE_PHOTO_RE = re.compile(GROUP_ID_PATTERN)


def is_image_file(filename: str) -> bool:
    """Return True if filename has a supported image extension."""
    return Path(filename).suffix.lower() in SUPPORTED_EXTENSIONS


def collect_folder_summary(source_dir: Path) -> list[tuple[Path, list[Path]]]:
    """Walk source_dir in sorted order and return (folder, image_files) pairs."""
    folders: list[tuple[Path, list[Path]]] = []
    for root, dirs, files in os.walk(source_dir):
        # Sort directories and files so output is deterministic
        dirs.sort()
        files.sort()
        folder_path = Path(root)
        images = [folder_path / f for f in files if is_image_file(f)]
        folders.append((folder_path, images))
    return folders


def print_folder_tree(
    source_dir: Path, folders: list[tuple[Path, list[Path]]]
) -> int:
    """Print the folder tree with image counts and return total image count."""
    print("=== Folder Tree & Image Counts ===")
    print(f"Source root: {source_dir}")
    total_images = 0

    for folder_path, images in folders:
        rel = folder_path.relative_to(source_dir)
        if str(rel) == ".":
            depth = 0
            label = source_dir.name
        else:
            depth = len(rel.parts)
            label = rel.name

        indent = "  " * depth
        count = len(images)
        total_images += count
        print(f"{indent}{label}/  ({count} images)")

    print(f"\nTotal supported images found: {total_images}\n")
    return total_images


def pick_round_robin_samples(
    folders: list[tuple[Path, list[Path]]], max_samples: int
) -> list[Path]:
    """Pick up to max_samples images evenly across all non-empty folders."""
    non_empty = [images for _, images in folders if images]
    if not non_empty:
        return []

    samples: list[Path] = []
    index = 0
    while len(samples) < max_samples:
        added_this_round = False
        for images in non_empty:
            if index < len(images):
                samples.append(images[index])
                added_this_round = True
                if len(samples) >= max_samples:
                    break
        if not added_this_round:
            break
        index += 1
    return samples


def extract_surface(source_dir: Path, image_path: Path) -> str:
    """Return surface letter (D, P, or W) for an image inside source_dir."""
    rel_parts = image_path.relative_to(source_dir).parts[:-1]
    for part in rel_parts:
        upper = part.upper()
        if upper in SDNET_FOLDER_MAP:
            return upper[1]
        if upper in SDNET_SURFACES:
            return upper
    return rel_parts[0] if rel_parts else "UNKNOWN"


def propose_group_id(source_dir: Path, image_path: Path) -> tuple[str, bool]:
    """Build group_id as '<surface>/<photo_id>' (without the class folder).

    Cracked and uncracked patches from the same source photo sit in different
    folders (for example D/CD/7001-115.jpg and D/UD/7001-1.jpg), so omitting
    the class folder ensures they share group_id 'D/7001' and never leak
    across splits.
    """
    surface = extract_surface(source_dir, image_path)
    stem = image_path.stem
    match = CANDIDATE_PHOTO_RE.match(stem)
    if match:
        photo_id = match.group("photo_id")
        return f"{surface}/{photo_id}", True
    return f"{surface}/{stem} [NO_PATCH_SUFFIX_MATCH]", False


def main() -> int:
    """Parse CLI arguments and inspect the dataset directory."""
    parser = argparse.ArgumentParser(
        description="Inspect a raw SDNET2018 (or similar) dataset directory."
    )
    parser.add_argument(
        "--source",
        required=True,
        help="Path to the downloaded raw dataset folder.",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=20,
        help="Number of sample filenames to print across folders (default: 20).",
    )
    args = parser.parse_args()

    source_dir = Path(args.source).expanduser().resolve()
    if not source_dir.exists() or not source_dir.is_dir():
        print(f"ERROR: Source directory does not exist: {source_dir}")
        return 1

    folders = collect_folder_summary(source_dir)
    total_images = print_folder_tree(source_dir, folders)

    if total_images == 0:
        print(
            "No supported images found "
            f"(expected extensions: {', '.join(SUPPORTED_EXTENSIONS)})."
        )
        return 1

    samples = pick_round_robin_samples(folders, args.samples)
    print(f"=== {len(samples)} Sample Filenames Across Folders ===")
    for i, path in enumerate(samples, start=1):
        print(f"{i:2d}. {path.relative_to(source_dir).as_posix()}")

    print("\n=== Group-ID Rule Test ===")
    print(
        "Rule: '<surface>/<photo_id>' (no CD/UD class folder), where stem "
        "matches GROUP_ID_PATTERN (photo_id before first '-' or '_')."
    )
    print(
        "Check whether patches from the same original photo share the same "
        "group ID below:\n"
    )

    matched_count = 0
    unique_groups: set[str] = set()
    for path in samples:
        rel_path = path.relative_to(source_dir).as_posix()
        group_id, matched = propose_group_id(source_dir, path)
        if matched:
            matched_count += 1
        unique_groups.add(group_id)
        status = "OK" if matched else "UNMATCHED"
        print(f"  [{status:9s}] {rel_path}  ->  group_id = {group_id}")

    print(
        f"\nMatched pattern: {matched_count}/{len(samples)} samples | "
        f"Unique groups in samples: {len(unique_groups)}"
    )
    print(
        "\nNext step: Copy and share this output so we can confirm the folder "
        "mapping (A2) and lock in the group-ID regex (A3)."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
