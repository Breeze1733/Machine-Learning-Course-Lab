"""Create a reproducible 100-image non-face set from CIFAR-10 batches.

The extracted images remain in their original 32 x 32 RGB form.  The main
experiment performs the required grayscale conversion and 24 x 24 resize so
that preprocessing is exercised by the same code path for every sample.
"""

from __future__ import annotations

import argparse
import csv
import pickle
import shutil
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import cv2
import numpy as np


DEFAULT_CLASS_NAMES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]


def _batch_value(batch: Dict[object, object], key: str):
    if key in batch:
        return batch[key]
    byte_key = key.encode("ascii")
    if byte_key in batch:
        return batch[byte_key]
    raise KeyError(f"CIFAR batch does not contain {key!r}")


def load_batches(batch_dir: Path) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    batch_paths = sorted(batch_dir.glob("data_batch_*"))
    if not batch_paths:
        raise FileNotFoundError(f"No CIFAR data_batch_* files found in {batch_dir}")

    images: List[np.ndarray] = []
    labels: List[np.ndarray] = []
    sources: List[str] = []
    for batch_path in batch_paths:
        with batch_path.open("rb") as stream:
            batch = pickle.load(stream, encoding="latin1")
        data = np.asarray(_batch_value(batch, "data"), dtype=np.uint8)
        batch_labels = np.asarray(_batch_value(batch, "labels"), dtype=np.int64)
        if data.ndim != 2 or data.shape[1] != 3072:
            raise ValueError(f"Unexpected CIFAR data shape in {batch_path}: {data.shape}")
        rgb = data.reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
        images.append(rgb)
        labels.append(batch_labels)
        sources.extend([batch_path.name] * len(rgb))
    return np.concatenate(images), np.concatenate(labels), sources


def balanced_indices(labels: np.ndarray, per_class: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    selected: List[int] = []
    for label in sorted(np.unique(labels).tolist()):
        candidates = np.flatnonzero(labels == label)
        if len(candidates) < per_class:
            raise ValueError(
                f"Class {label} has only {len(candidates)} images; {per_class} requested"
            )
        selected.extend(rng.choice(candidates, size=per_class, replace=False).tolist())
    return np.asarray(selected, dtype=np.int64)


def clean_generated_output(out_dir: Path) -> None:
    """Clean only the dedicated generated-image directory."""
    resolved = out_dir.resolve()
    if resolved.name.lower() != "images":
        raise ValueError(
            "For safety, --out must name a dedicated directory called 'images'"
        )
    if resolved.exists():
        shutil.rmtree(resolved)
    resolved.mkdir(parents=True, exist_ok=True)


def write_selection(
    images: np.ndarray,
    labels: np.ndarray,
    sources: Iterable[str],
    selected: np.ndarray,
    out_dir: Path,
) -> None:
    source_list = list(sources)
    manifest_path = out_dir / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["dest_file", "source_batch", "source_global_index", "cifar_label", "class_name"]
        )
        for sequence, source_index in enumerate(selected):
            label = int(labels[source_index])
            class_name = (
                DEFAULT_CLASS_NAMES[label]
                if 0 <= label < len(DEFAULT_CLASS_NAMES)
                else f"class_{label}"
            )
            filename = f"nonface_{sequence:03d}_{class_name}.png"
            # OpenCV writes BGR; CIFAR stores RGB.
            bgr = cv2.cvtColor(images[source_index], cv2.COLOR_RGB2BGR)
            if not cv2.imwrite(str(out_dir / filename), bgr):
                raise OSError(f"Failed to write {out_dir / filename}")
            writer.writerow(
                [filename, source_list[source_index], int(source_index), label, class_name]
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract a balanced non-face image subset from CIFAR-10"
    )
    parser.add_argument(
        "--batch-dir",
        type=Path,
        default=Path("data/nonfaces"),
        help="Directory containing CIFAR-10 data_batch_* files",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/nonfaces/images"),
        help="Dedicated output directory; its final name must be 'images'",
    )
    parser.add_argument("--per-class", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.per_class <= 0:
        raise ValueError("--per-class must be positive")
    batch_dir = args.batch_dir.expanduser().resolve()
    out_dir = args.out.expanduser().resolve()
    images, labels, sources = load_batches(batch_dir)
    selected = balanced_indices(labels, args.per_class, args.seed)
    clean_generated_output(out_dir)
    write_selection(images, labels, sources, selected, out_dir)

    counts = {int(label): int(np.sum(labels[selected] == label)) for label in np.unique(labels[selected])}
    print(f"Source batches: {batch_dir}")
    print(f"Output: {out_dir}")
    print(f"Images written: {len(selected)}")
    print(f"Class counts: {counts}")
    print(f"Manifest: {out_dir / 'manifest.csv'}")


if __name__ == "__main__":
    main()
