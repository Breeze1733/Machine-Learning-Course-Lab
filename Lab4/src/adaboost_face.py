"""Manual Haar-feature AdaBoost face classifier with an OpenCV comparison.

The AdaBoost core is explicit: class-balanced sample weights, exhaustive
decision-stump selection, exponential weight updates, and weighted voting are
implemented here. OpenCV supplies image IO, integral images, and the separate
pretrained-cascade baseline only.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
import numpy as np


BLUE = "#4682B4"
RED = "#FF6347"
GREEN = "#2CA02C"
FILL_ALPHA = 0.65
FEATURE_KINDS = ("two_h", "two_v", "three_h", "three_v", "four")
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".pgm")

plt.rcParams.update(
    {
        "figure.dpi": 130,
        "savefig.dpi": 300,
        "font.size": 10,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


@dataclass(frozen=True)
class DatasetSplit:
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    train_paths: List[str]
    val_paths: List[str]


@dataclass(frozen=True)
class HaarFeature:
    kind: str
    x: int
    y: int
    w: int
    h: int


@dataclass
class Stump:
    feature_index: int
    threshold: float
    polarity: int
    alpha: float


@dataclass
class AdaBoostModel:
    stumps: List[Stump]
    feature_min: np.ndarray
    feature_max: np.ndarray
    features_meta: List[HaarFeature]


def imread_gray(path: str) -> Optional[np.ndarray]:
    return cv2.imread(path, cv2.IMREAD_GRAYSCALE)


def preprocess_image(img: np.ndarray, size: Tuple[int, int] = (24, 24)) -> np.ndarray:
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA)


def load_images_from_folder(folder: str) -> List[str]:
    root = Path(folder)
    if not root.is_dir():
        return []
    return sorted(
        str(path)
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def _stratified_records(
    face_files: Sequence[str],
    nonface_files: Sequence[str],
    split_ratio: float,
    seed: int,
) -> Tuple[List[Tuple[str, int]], List[Tuple[str, int]]]:
    if not 0.0 < split_ratio < 1.0:
        raise ValueError("split_ratio must be between 0 and 1")
    if not face_files or not nonface_files:
        raise ValueError(
            f"Both classes are required; found {len(face_files)} faces and "
            f"{len(nonface_files)} non-faces"
        )
    rng = np.random.default_rng(seed)
    face_order = rng.permutation(len(face_files))
    nonface_order = rng.permutation(len(nonface_files))
    n_train_face = int(len(face_files) * split_ratio)
    n_train_nonface = int(len(nonface_files) * split_ratio)
    if min(n_train_face, n_train_nonface) == 0:
        raise ValueError("The training split must contain both classes")
    train_records = [
        (face_files[index], 1) for index in face_order[:n_train_face]
    ] + [
        (nonface_files[index], -1) for index in nonface_order[:n_train_nonface]
    ]
    val_records = [
        (face_files[index], 1) for index in face_order[n_train_face:]
    ] + [
        (nonface_files[index], -1) for index in nonface_order[n_train_nonface:]
    ]
    rng.shuffle(train_records)
    rng.shuffle(val_records)
    return train_records, val_records


def _preprocess_records(
    records: Sequence[Tuple[str, int]], size: Tuple[int, int]
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    images: List[np.ndarray] = []
    labels: List[int] = []
    paths: List[str] = []
    for path, label in records:
        image = imread_gray(path)
        if image is None:
            print(f"[WARN] Skipping unreadable image: {path}")
            continue
        images.append(preprocess_image(image, size))
        labels.append(label)
        paths.append(path)
    if not images:
        raise ValueError("No readable images were found")
    return np.stack(images), np.asarray(labels, dtype=np.int8), paths


def load_dataset(
    data_root: str,
    size: Tuple[int, int] = (24, 24),
    split_ratio: float = 0.7,
    seed: int = 42,
) -> DatasetSplit:
    faces_dir = os.path.join(data_root, "faces")
    nonfaces_dir = os.path.join(data_root, "nonfaces")
    face_files = load_images_from_folder(faces_dir)
    nonface_files = load_images_from_folder(nonfaces_dir)
    train_records, val_records = _stratified_records(
        face_files, nonface_files, split_ratio, seed
    )
    X_train, y_train, train_paths = _preprocess_records(train_records, size)
    X_val, y_val, val_paths = _preprocess_records(val_records, size)
    return DatasetSplit(X_train, y_train, X_val, y_val, train_paths, val_paths)


def export_npz(save_path: str, split: DatasetSplit) -> None:
    np.savez_compressed(
        save_path,
        X_train=split.X_train,
        y_train=split.y_train,
        X_val=split.X_val,
        y_val=split.y_val,
    )


def _enumerate_kind(kind: str, window_size: Tuple[int, int]) -> List[HaarFeature]:
    width, height = window_size
    features: List[HaarFeature] = []
    if kind == "two_h":
        sizes = ((w, h) for h in range(1, height + 1) for w in range(2, width + 1, 2))
    elif kind == "two_v":
        sizes = ((w, h) for h in range(2, height + 1, 2) for w in range(1, width + 1))
    elif kind == "three_h":
        sizes = ((w, h) for h in range(1, height + 1) for w in range(3, width + 1, 3))
    elif kind == "three_v":
        sizes = ((w, h) for h in range(3, height + 1, 3) for w in range(1, width + 1))
    elif kind == "four":
        sizes = (
            (w, h)
            for h in range(2, height + 1, 2)
            for w in range(2, width + 1, 2)
        )
    else:
        raise ValueError(f"Unknown Haar feature kind: {kind}")
    for feature_width, feature_height in sizes:
        for y in range(height - feature_height + 1):
            for x in range(width - feature_width + 1):
                features.append(HaarFeature(kind, x, y, feature_width, feature_height))
    return features


def generate_haar_features(
    window_size: Tuple[int, int] = (24, 24),
    desired_count: int = 2000,
    seed: int = 42,
) -> List[HaarFeature]:
    """Return a seeded, approximately balanced sample of five Haar families."""
    if desired_count < 1000:
        raise ValueError("At least 1000 Haar features are required")
    rng = np.random.default_rng(seed)
    base, remainder = divmod(desired_count, len(FEATURE_KINDS))
    selected: List[HaarFeature] = []
    for family_index, kind in enumerate(FEATURE_KINDS):
        candidates = _enumerate_kind(kind, window_size)
        quota = base + int(family_index < remainder)
        if quota > len(candidates):
            raise ValueError(f"Requested {quota} {kind} features; only {len(candidates)} exist")
        indices = np.sort(rng.choice(len(candidates), size=quota, replace=False))
        selected.extend(candidates[int(index)] for index in indices)
    rng.shuffle(selected)
    return selected


def integral_sum(ii: np.ndarray, x: int, y: int, w: int, h: int) -> float:
    x2, y2 = x + w, y + h
    return float(ii[y2, x2] - ii[y, x2] - ii[y2, x] + ii[y, x])


def compute_feature_value(ii: np.ndarray, feature: HaarFeature) -> float:
    x, y, w, h = feature.x, feature.y, feature.w, feature.h
    if feature.kind == "two_h":
        half = w // 2
        return integral_sum(ii, x, y, half, h) - integral_sum(ii, x + half, y, half, h)
    if feature.kind == "two_v":
        half = h // 2
        return integral_sum(ii, x, y, w, half) - integral_sum(ii, x, y + half, w, half)
    if feature.kind == "three_h":
        third = w // 3
        return (
            integral_sum(ii, x, y, third, h)
            - integral_sum(ii, x + third, y, third, h)
            + integral_sum(ii, x + 2 * third, y, third, h)
        )
    if feature.kind == "three_v":
        third = h // 3
        return (
            integral_sum(ii, x, y, w, third)
            - integral_sum(ii, x, y + third, w, third)
            + integral_sum(ii, x, y + 2 * third, w, third)
        )
    if feature.kind == "four":
        half_w, half_h = w // 2, h // 2
        return (
            integral_sum(ii, x, y, half_w, half_h)
            + integral_sum(ii, x + half_w, y + half_h, half_w, half_h)
            - integral_sum(ii, x + half_w, y, half_w, half_h)
            - integral_sum(ii, x, y + half_h, half_w, half_h)
        )
    raise ValueError(f"Unknown Haar feature kind: {feature.kind}")


def compute_features(images: np.ndarray, features: Sequence[HaarFeature]) -> np.ndarray:
    matrix = np.empty((len(images), len(features)), dtype=np.float32)
    for row, image in enumerate(images):
        integral = cv2.integral(image, sdepth=cv2.CV_64F)
        matrix[row] = [compute_feature_value(integral, feature) for feature in features]
    return matrix


def normalize_features(
    matrix: np.ndarray,
    feature_min: Optional[np.ndarray] = None,
    feature_max: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if feature_min is None or feature_max is None:
        feature_min = matrix.min(axis=0)
        feature_max = matrix.max(axis=0)
    denominator = np.maximum(feature_max - feature_min, 1e-9)
    normalized = np.clip((matrix - feature_min) / denominator, 0.0, 1.0)
    return normalized.astype(np.float32), feature_min, feature_max


def stump_train_weighted_feature(
    x: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
    order: Optional[np.ndarray] = None,
) -> Tuple[float, int, float]:
    """Find the exact best decision-stump boundary for one feature."""
    if order is None:
        order = np.argsort(x, kind="mergesort")
    x_sorted = x[order]
    y_sorted = y[order]
    weight_sorted = weights[order]
    positive = weight_sorted * (y_sorted == 1)
    negative = weight_sorted * (y_sorted == -1)
    prefix_positive = np.concatenate(([0.0], np.cumsum(positive)))
    prefix_negative = np.concatenate(([0.0], np.cumsum(negative)))
    total_positive = prefix_positive[-1]
    total_negative = prefix_negative[-1]
    boundaries = np.concatenate(
        (
            np.array([0], dtype=np.int64),
            np.flatnonzero(np.diff(x_sorted) > 0) + 1,
            np.array([len(x_sorted)], dtype=np.int64),
        )
    )
    left_positive = prefix_positive[boundaries]
    left_negative = prefix_negative[boundaries]
    error_positive_left = left_negative + (total_positive - left_positive)
    error_positive_right = left_positive + (total_negative - left_negative)
    left_choice = int(np.argmin(error_positive_left))
    right_choice = int(np.argmin(error_positive_right))
    if error_positive_left[left_choice] <= error_positive_right[right_choice]:
        boundary = int(boundaries[left_choice])
        polarity = 1
        error = float(error_positive_left[left_choice])
    else:
        boundary = int(boundaries[right_choice])
        polarity = -1
        error = float(error_positive_right[right_choice])
    if boundary == 0:
        threshold = float(np.nextafter(x_sorted[0], -np.inf))
    elif boundary == len(x_sorted):
        threshold = float(np.nextafter(x_sorted[-1], np.inf))
    else:
        threshold = float((x_sorted[boundary - 1] + x_sorted[boundary]) / 2.0)
    return threshold, polarity, error


def stump_predict(x: np.ndarray, threshold: float, polarity: int) -> np.ndarray:
    return np.where(polarity * x < polarity * threshold, 1, -1).astype(np.int8)


def labels_from_scores(scores: np.ndarray) -> np.ndarray:
    return np.where(scores >= 0.0, 1, -1).astype(np.int8)


def confusion_counts(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, int]:
    return {
        "tp": int(np.sum((y_true == 1) & (y_pred == 1))),
        "fp": int(np.sum((y_true == -1) & (y_pred == 1))),
        "fn": int(np.sum((y_true == 1) & (y_pred == -1))),
        "tn": int(np.sum((y_true == -1) & (y_pred == -1))),
    }


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, object]:
    counts = confusion_counts(y_true, y_pred)
    tp, fp, fn, tn = (counts[key] for key in ("tp", "fp", "fn", "tn"))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    accuracy = (tp + tn) / len(y_true) if len(y_true) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
        "specificity": specificity,
        "counts": counts,
        "n_samples": int(len(y_true)),
    }


def adaboost_train(
    X: np.ndarray,
    y: np.ndarray,
    rounds: int,
    X_val: Optional[np.ndarray] = None,
    y_val: Optional[np.ndarray] = None,
) -> Tuple[List[Stump], Dict[str, object]]:
    """Train AdaBoost using class-balanced initial weights and decision stumps."""
    if rounds <= 0:
        raise ValueError("rounds must be positive")
    n_samples, n_features = X.shape
    positive_count = int(np.sum(y == 1))
    negative_count = int(np.sum(y == -1))
    if positive_count == 0 or negative_count == 0:
        raise ValueError("AdaBoost training requires both classes")
    weights = np.empty(n_samples, dtype=np.float64)
    weights[y == 1] = 0.5 / positive_count
    weights[y == -1] = 0.5 / negative_count
    sorted_orders = np.argsort(X, axis=0, kind="stable")
    train_scores = np.zeros(n_samples, dtype=np.float64)
    val_scores = np.zeros(len(y_val), dtype=np.float64) if y_val is not None else None
    stumps: List[Stump] = []
    history: Dict[str, object] = {
        "rounds_requested": int(rounds),
        "train_error": [],
        "val_precision": [],
        "val_recall": [],
        "val_accuracy": [],
        "val_counts": [],
        "weight_max": [],
        "weight_entropy": [],
        "effective_sample_size": [],
        "round_info": [],
        "initial_class_weight_mass": {"face": 0.5, "nonface": 0.5},
        "stop_reason": "round_limit",
    }
    for round_index in range(rounds):
        best_index, best_threshold, best_polarity, best_error = -1, 0.0, 1, math.inf
        for feature_index in range(n_features):
            threshold, polarity, error = stump_train_weighted_feature(
                X[:, feature_index], y, weights, sorted_orders[:, feature_index]
            )
            if error < best_error:
                best_index, best_threshold = feature_index, threshold
                best_polarity, best_error = polarity, error
        if best_index < 0 or best_error >= 0.5 - 1e-12:
            history["stop_reason"] = "no_weak_learner_better_than_chance"
            break
        clipped_error = float(np.clip(best_error, 1e-12, 1.0 - 1e-12))
        alpha = 0.5 * math.log((1.0 - clipped_error) / clipped_error)
        stump = Stump(best_index, best_threshold, best_polarity, alpha)
        stumps.append(stump)
        train_prediction = stump_predict(X[:, best_index], best_threshold, best_polarity)
        train_scores += alpha * train_prediction
        weights *= np.exp(-alpha * y * train_prediction)
        weights /= weights.sum()
        train_labels = labels_from_scores(train_scores)
        history["train_error"].append(float(np.mean(train_labels != y)))
        history["weight_max"].append(float(weights.max()))
        history["weight_entropy"].append(
            float(-np.sum(weights * np.log(np.maximum(weights, 1e-300))))
        )
        history["effective_sample_size"].append(float(1.0 / np.sum(weights**2)))
        history["round_info"].append(
            {
                "round": round_index + 1,
                "feature_index": best_index,
                "feature_kind": "",
                "threshold": best_threshold,
                "polarity": best_polarity,
                "alpha": alpha,
                "weighted_error": float(best_error),
            }
        )
        if X_val is not None and y_val is not None and val_scores is not None:
            val_scores += alpha * stump_predict(X_val[:, best_index], best_threshold, best_polarity)
            metrics = classification_metrics(y_val, labels_from_scores(val_scores))
            history["val_precision"].append(float(metrics["precision"]))
            history["val_recall"].append(float(metrics["recall"]))
            history["val_accuracy"].append(float(metrics["accuracy"]))
            history["val_counts"].append(metrics["counts"])
    history["rounds_executed"] = len(stumps)
    return stumps, history


def adaboost_predict_raw(X: np.ndarray, stumps: Sequence[Stump]) -> np.ndarray:
    scores = np.zeros(len(X), dtype=np.float64)
    for stump in stumps:
        scores += stump.alpha * stump_predict(X[:, stump.feature_index], stump.threshold, stump.polarity)
    return scores


def load_opencv_cascade() -> cv2.CascadeClassifier:
    cascade_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
    cascade = cv2.CascadeClassifier(cascade_path)
    if cascade.empty():
        raise FileNotFoundError(f"Could not load cascade: {cascade_path}")
    return cascade


def detect_opencv_faces(
    path: str, cascade: cv2.CascadeClassifier
) -> Tuple[Optional[np.ndarray], np.ndarray]:
    image = cv2.imread(path)
    if image is None:
        return None, np.empty((0, 4), dtype=np.int32)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    boxes = cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=3,
        flags=cv2.CASCADE_SCALE_IMAGE,
        minSize=(24, 24),
    )
    return image, np.asarray(boxes, dtype=np.int32).reshape(-1, 4)


def opencv_cascade_eval(
    paths: Sequence[str], y_true: np.ndarray
) -> Tuple[Dict[str, object], np.ndarray]:
    cascade = load_opencv_cascade()
    predictions: List[int] = []
    for path in paths:
        _, boxes = detect_opencv_faces(path, cascade)
        predictions.append(1 if len(boxes) else -1)
    y_pred = np.asarray(predictions, dtype=np.int8)
    metrics = classification_metrics(y_true, y_pred)
    metrics.update(
        {
            "cascade": "haarcascade_frontalface_default.xml",
            "scale_factor": 1.1,
            "min_neighbors": 3,
        }
    )
    return metrics, y_pred


def finish_axes(axis: plt.Axes, grid_axis: str = "both") -> None:
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.grid(True, axis=grid_axis, color="0.90", linewidth=0.55, zorder=0)


def save_figure(figure: plt.Figure, out_dir: str, stem: str) -> None:
    figure.savefig(os.path.join(out_dir, f"{stem}.png"), dpi=300, bbox_inches="tight")
    figure.savefig(os.path.join(out_dir, f"{stem}.pdf"), bbox_inches="tight")
    plt.close(figure)


def plot_training_curves(history: Dict[str, object], out_dir: str) -> None:
    rounds = np.arange(1, len(history["train_error"]) + 1)
    round_info = history.get("round_info", [])
    alphas = [float(item["alpha"]) for item in round_info]
    family_counts = [
        sum(item.get("feature_kind") == kind for item in round_info)
        for kind in FEATURE_KINDS
    ]

    # A compact 2 x 2 dashboard presents four complementary Lab 4 diagnostics.
    figure, axes = plt.subplots(2, 2, figsize=(3.55, 3.35))

    axes[0, 0].plot(rounds, history["train_error"], color=BLUE, linewidth=1.45)
    axes[0, 0].set(
        title="(a) Train error", ylabel="Error", xlim=(1, max(1, len(rounds))),
        ylim=(0, max(0.006, 1.12 * max(history["train_error"], default=0.0))),
    )
    finish_axes(axes[0, 0])

    axes[0, 1].plot(
        rounds, history["val_precision"], color=RED, linewidth=1.35, label="Precision"
    )
    axes[0, 1].plot(
        rounds, history["val_recall"], color=GREEN, linewidth=1.35, label="Recall"
    )
    axes[0, 1].set(
        title="(b) Validation", ylabel="Score", xlim=(1, max(1, len(rounds))),
        ylim=(0.94, 1.005), yticks=(0.96, 0.98, 1.00),
    )
    finish_axes(axes[0, 1])
    axes[0, 1].legend(frameon=False, loc="lower left", fontsize=6.2)

    axes[1, 0].plot(rounds[: len(alphas)], alphas, color=BLUE, linewidth=1.25)
    axes[1, 0].set(
        title="(c) Stump vote weight", xlabel="Round", ylabel=r"$\alpha_t$",
        xlim=(1, max(1, len(rounds))),
    )
    finish_axes(axes[1, 0])

    family_labels = ("2H", "2V", "3H", "3V", "4B")
    axes[1, 1].bar(
        np.arange(len(family_counts)), family_counts, color=BLUE,
        alpha=FILL_ALPHA, edgecolor="white", zorder=3,
    )
    axes[1, 1].set(
        title="(d) Selected features", xlabel="Haar family", ylabel="Count",
        xticks=np.arange(len(family_labels)), xticklabels=family_labels,
    )
    finish_axes(axes[1, 1], "y")

    for axis in axes.flat:
        axis.title.set_fontsize(8)
        axis.xaxis.label.set_size(7)
        axis.yaxis.label.set_size(7)
        axis.tick_params(labelsize=6.3, length=2.5)
    figure.tight_layout(pad=0.55, h_pad=0.8, w_pad=0.7)
    save_figure(figure, out_dir, "training_curves")


def plot_preprocessing_examples(split: DatasetSplit, out_dir: str) -> None:
    faces = split.X_train[split.y_train == 1][:4]
    nonfaces = split.X_train[split.y_train == -1][:4]
    figure, axes = plt.subplots(2, 4, figsize=(6.6, 3.1))
    for column, image in enumerate(faces):
        axes[0, column].imshow(image, cmap="gray", vmin=0, vmax=255)
        axes[0, column].set_title("Face", fontsize=9)
    for column, image in enumerate(nonfaces):
        axes[1, column].imshow(image, cmap="gray", vmin=0, vmax=255)
        axes[1, column].set_title("Non-face", fontsize=9)
    for axis in axes.flat:
        axis.set_xticks([])
        axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_color("0.80")
            spine.set_linewidth(0.6)
    figure.suptitle("Grayscale 24 x 24 preprocessing examples", fontsize=10)
    figure.tight_layout(rect=(0, 0, 1, 0.94), w_pad=0.5, h_pad=0.6)
    save_figure(figure, out_dir, "preprocessing_examples")


def _feature_rectangles(feature: HaarFeature) -> List[Tuple[int, int, int, int, str]]:
    x, y, w, h = feature.x, feature.y, feature.w, feature.h
    if feature.kind == "two_h":
        return [(x, y, w // 2, h, BLUE), (x + w // 2, y, w // 2, h, RED)]
    if feature.kind == "two_v":
        return [(x, y, w, h // 2, BLUE), (x, y + h // 2, w, h // 2, RED)]
    if feature.kind == "three_h":
        third = w // 3
        return [(x, y, third, h, BLUE), (x + third, y, third, h, RED), (x + 2 * third, y, third, h, BLUE)]
    if feature.kind == "three_v":
        third = h // 3
        return [(x, y, w, third, BLUE), (x, y + third, w, third, RED), (x, y + 2 * third, w, third, BLUE)]
    half_w, half_h = w // 2, h // 2
    return [
        (x, y, half_w, half_h, BLUE),
        (x + half_w, y, half_w, half_h, RED),
        (x, y + half_h, half_w, half_h, RED),
        (x + half_w, y + half_h, half_w, half_h, BLUE),
    ]


def plot_haar_feature_examples(face_image: np.ndarray, out_dir: str) -> None:
    examples = [
        HaarFeature("two_h", 4, 6, 16, 8),
        HaarFeature("two_v", 5, 4, 14, 16),
        HaarFeature("three_h", 3, 7, 18, 8),
        HaarFeature("three_v", 5, 3, 14, 18),
        HaarFeature("four", 4, 4, 16, 16),
    ]
    titles = ["Two horizontal", "Two vertical", "Three horizontal", "Three vertical", "Four block"]
    figure, axes = plt.subplots(1, 5, figsize=(7.2, 1.8))
    for axis, feature, title in zip(axes, examples, titles):
        axis.imshow(face_image, cmap="gray", vmin=0, vmax=255)
        for x, y, width, height, color in _feature_rectangles(feature):
            axis.add_patch(
                Rectangle(
                    (x - 0.5, y - 0.5), width, height, facecolor=color,
                    edgecolor="white", linewidth=0.7, alpha=0.38,
                )
            )
        axis.set_title(title, fontsize=8)
        axis.set_xticks([])
        axis.set_yticks([])
    figure.tight_layout(w_pad=0.45)
    save_figure(figure, out_dir, "haar_feature_examples")


def plot_model_comparison(
    adaboost_metrics: Dict[str, object],
    opencv_metrics: Dict[str, object],
    out_dir: str,
) -> None:
    metrics = ("precision", "recall", "f1", "accuracy")
    labels = ("Precision", "Recall", "F1", "Accuracy")
    x = np.arange(len(metrics))
    width = 0.34
    figure, axis = plt.subplots(figsize=(4.9, 3.0))
    ada_values = [100 * float(adaboost_metrics[key]) for key in metrics]
    cv_values = [100 * float(opencv_metrics[key]) for key in metrics]
    bars_a = axis.bar(
        x - width / 2, ada_values, width, color=BLUE, alpha=FILL_ALPHA,
        edgecolor="white", label="Manual AdaBoost", zorder=3,
    )
    bars_b = axis.bar(
        x + width / 2, cv_values, width, color=RED, alpha=FILL_ALPHA,
        edgecolor="white", label="OpenCV cascade", zorder=3,
    )
    axis.bar_label(bars_a, fmt="%.1f", fontsize=7, padding=2)
    axis.bar_label(bars_b, fmt="%.1f", fontsize=7, padding=2)
    axis.set(ylabel="Score (%)", xticks=x, xticklabels=labels, ylim=(0, 112))
    finish_axes(axis, "y")
    handles, legend_labels = axis.get_legend_handles_labels()
    figure.suptitle("Validation performance comparison", fontsize=11, y=0.98)
    figure.legend(
        handles,
        legend_labels,
        frameon=False,
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.91),
    )
    figure.subplots_adjust(left=0.14, right=0.98, bottom=0.16, top=0.74)
    save_figure(figure, out_dir, "model_performance_comparison")


def plot_confusion_matrices(
    adaboost_counts: Dict[str, int],
    opencv_counts: Dict[str, int],
    out_dir: str,
) -> None:
    matrices = [
        np.array([[adaboost_counts["tn"], adaboost_counts["fp"]], [adaboost_counts["fn"], adaboost_counts["tp"]]]),
        np.array([[opencv_counts["tn"], opencv_counts["fp"]], [opencv_counts["fn"], opencv_counts["tp"]]]),
    ]
    colormap = LinearSegmentedColormap.from_list("white_to_steelblue", ["#FFFFFF", BLUE])
    maximum = max(int(matrix.max()) for matrix in matrices)
    figure, axes = plt.subplots(1, 2, figsize=(5.2, 2.5))
    for axis, matrix, title in zip(axes, matrices, ("Manual AdaBoost", "OpenCV cascade")):
        axis.imshow(matrix, cmap=colormap, vmin=0, vmax=maximum)
        for row in range(2):
            for column in range(2):
                axis.text(column, row, str(matrix[row, column]), ha="center", va="center", color="black")
        axis.set(
            title=title, xlabel="Predicted class", ylabel="True class",
            xticks=(0, 1), yticks=(0, 1),
            xticklabels=("Non-face", "Face"), yticklabels=("Non-face", "Face"),
        )
        axis.tick_params(labelsize=8)
        axis.grid(False)
    figure.tight_layout(w_pad=1.8)
    save_figure(figure, out_dir, "model_confusion_matrices")


def plot_opencv_detection_examples(face_paths: Sequence[str], out_dir: str) -> None:
    cascade = load_opencv_cascade()
    results = []
    for path in face_paths:
        image, boxes = detect_opencv_faces(path, cascade)
        if image is not None:
            results.append((path, image, boxes))
    detected = [item for item in results if len(item[2])]
    missed = [item for item in results if not len(item[2])]
    selected = (detected[:3] + missed[:3])[:6]
    if len(selected) < 6:
        used = {item[0] for item in selected}
        selected.extend(item for item in results if item[0] not in used)
        selected = selected[:6]
    if not selected:
        return
    # Keep two rows like the original montage, but shrink it to one column.
    figure, axes = plt.subplots(2, 3, figsize=(3.55, 2.10))
    for axis, (_, image, boxes) in zip(axes.flat, selected):
        axis.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        for x, y, width, height in boxes:
            axis.add_patch(Rectangle((x, y), width, height, fill=False, edgecolor=GREEN, linewidth=0.9))
        axis.set_title(
            "Detected" if len(boxes) else "Missed",
            color=GREEN if len(boxes) else RED,
            fontsize=6.8,
            pad=1.5,
        )
        axis.set_xticks([])
        axis.set_yticks([])
    for axis in axes.flat[len(selected):]:
        axis.axis("off")
    figure.tight_layout(pad=0.05, w_pad=0.16, h_pad=0.25)
    save_figure(figure, out_dir, "opencv_detection_examples")


def create_opencv_composite_scene(face_paths: Sequence[str], out_dir: str) -> int:
    selected_paths = list(face_paths[:4])
    if not selected_paths:
        return 0
    tile_size, gap = 160, 12
    canvas = np.full((2 * tile_size + 3 * gap, 2 * tile_size + 3 * gap, 3), 238, dtype=np.uint8)
    for index, path in enumerate(selected_paths):
        image = cv2.imread(path)
        if image is None:
            continue
        tile = cv2.resize(image, (tile_size, tile_size), interpolation=cv2.INTER_AREA)
        row, column = divmod(index, 2)
        y = gap + row * (tile_size + gap)
        x = gap + column * (tile_size + gap)
        canvas[y:y + tile_size, x:x + tile_size] = tile
    cascade = load_opencv_cascade()
    gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    boxes = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3, minSize=(24, 24))
    figure, axis = plt.subplots(figsize=(3.7, 3.7))
    axis.imshow(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    for x, y, width, height in boxes:
        axis.add_patch(Rectangle((x, y), width, height, fill=False, edgecolor=GREEN, linewidth=1.5))
    axis.set_title(f"Controlled four-face composite: {len(boxes)} detections", fontsize=10)
    axis.set_xticks([])
    axis.set_yticks([])
    figure.tight_layout()
    save_figure(figure, out_dir, "opencv_composite_scene")
    return int(len(boxes))


def write_json(path: str, value: object) -> None:
    with open(path, "w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)


def write_metrics_csv(
    path: str, adaboost_metrics: Dict[str, object], opencv_metrics: Dict[str, object]
) -> None:
    fieldnames = [
        "model", "precision", "recall", "f1", "accuracy", "specificity",
        "tp", "fp", "fn", "tn",
    ]
    with open(path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for name, metrics in (("manual_adaboost", adaboost_metrics), ("opencv_cascade", opencv_metrics)):
            writer.writerow(
                {
                    "model": name,
                    **{key: metrics[key] for key in ("precision", "recall", "f1", "accuracy", "specificity")},
                    **metrics["counts"],
                }
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Manual Haar-feature AdaBoost face classifier")
    parser.add_argument("--data-root", default="./data")
    parser.add_argument("--split-ratio", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rounds", type=int, default=50)
    parser.add_argument("--features", type=int, default=2000)
    parser.add_argument("--save-dir", default="./outputs")
    parser.add_argument("--opencv-eval", action="store_true")
    parser.add_argument("--export-npz", action="store_true")
    args = parser.parse_args()
    if args.features < 1000:
        parser.error("--features must be at least 1000")
    if args.rounds <= 0:
        parser.error("--rounds must be positive")
    os.makedirs(args.save_dir, exist_ok=True)
    total_start = time.perf_counter()

    print(f"[INFO] Loading data from {Path(args.data_root).resolve()}")
    split = load_dataset(args.data_root, split_ratio=args.split_ratio, seed=args.seed)
    print(
        "[DATA] train=%d (face=%d, non-face=%d), validation=%d (face=%d, non-face=%d)"
        % (
            len(split.y_train), np.sum(split.y_train == 1), np.sum(split.y_train == -1),
            len(split.y_val), np.sum(split.y_val == 1), np.sum(split.y_val == -1),
        )
    )
    if args.export_npz:
        export_npz(os.path.join(args.save_dir, "dataset_24x24_gray.npz"), split)

    features_meta = generate_haar_features((24, 24), args.features, args.seed)
    family_counts = {kind: sum(feature.kind == kind for feature in features_meta) for kind in FEATURE_KINDS}
    print(f"[INFO] Haar features: {family_counts}")
    feature_start = time.perf_counter()
    X_train_features = compute_features(split.X_train, features_meta)
    X_val_features = compute_features(split.X_val, features_meta)
    X_train, feature_min, feature_max = normalize_features(X_train_features)
    X_val, _, _ = normalize_features(X_val_features, feature_min, feature_max)
    feature_seconds = time.perf_counter() - feature_start
    print(f"[TIME] Feature extraction and normalization: {feature_seconds:.3f} s")

    training_start = time.perf_counter()
    stumps, history = adaboost_train(X_train, split.y_train, args.rounds, X_val, split.y_val)
    for round_info in history["round_info"]:
        round_info["feature_kind"] = features_meta[round_info["feature_index"]].kind
    training_seconds = time.perf_counter() - training_start
    if not stumps:
        raise RuntimeError("AdaBoost did not select any weak classifier")
    print(f"[TIME] AdaBoost training: {training_seconds:.3f} s")

    model = AdaBoostModel(stumps, feature_min, feature_max, features_meta)
    adaboost_scores = adaboost_predict_raw(X_val, model.stumps)
    adaboost_predictions = labels_from_scores(adaboost_scores)
    adaboost_metrics = classification_metrics(split.y_val, adaboost_predictions)
    adaboost_metrics.update(
        {"rounds_requested": args.rounds, "rounds_executed": len(stumps), "feature_count": len(features_meta)}
    )
    write_json(os.path.join(args.save_dir, "training_history.json"), history)
    write_json(os.path.join(args.save_dir, "adaboost_eval.json"), adaboost_metrics)
    write_json(
        os.path.join(args.save_dir, "adaboost_model.json"),
        {
            "image_size": [24, 24],
            "stumps": [asdict(stump) for stump in model.stumps],
            "feature_min": model.feature_min.tolist(),
            "feature_max": model.feature_max.tolist(),
            "features_meta": [asdict(feature) for feature in model.features_meta],
        },
    )
    write_json(
        os.path.join(args.save_dir, "haar_feature_summary.json"),
        {"total": len(features_meta), "family_counts": family_counts, "seed": args.seed},
    )
    plot_training_curves(history, args.save_dir)
    plot_preprocessing_examples(split, args.save_dir)
    face_example = split.X_train[np.flatnonzero(split.y_train == 1)[0]]
    plot_haar_feature_examples(face_example, args.save_dir)

    opencv_metrics: Optional[Dict[str, object]] = None
    opencv_predictions: Optional[np.ndarray] = None
    if args.opencv_eval:
        print("[INFO] Evaluating OpenCV frontal-face cascade on the same validation files")
        opencv_metrics, opencv_predictions = opencv_cascade_eval(split.val_paths, split.y_val)
        face_validation_paths = [path for path, label in zip(split.val_paths, split.y_val) if label == 1]
        plot_opencv_detection_examples(face_validation_paths, args.save_dir)
        composite_count = create_opencv_composite_scene(face_validation_paths, args.save_dir)
        opencv_metrics["controlled_composite_detected_faces"] = composite_count
        opencv_metrics["controlled_composite_expected_faces"] = min(4, len(face_validation_paths))
        write_json(os.path.join(args.save_dir, "opencv_eval.json"), opencv_metrics)
        write_metrics_csv(os.path.join(args.save_dir, "metrics_comparison.csv"), adaboost_metrics, opencv_metrics)
        plot_model_comparison(adaboost_metrics, opencv_metrics, args.save_dir)
        plot_confusion_matrices(adaboost_metrics["counts"], opencv_metrics["counts"], args.save_dir)

    with open(
        os.path.join(args.save_dir, "validation_predictions.csv"),
        "w", newline="", encoding="utf-8",
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(["file", "true_label", "adaboost_score", "adaboost_prediction", "opencv_prediction"])
        for index, path in enumerate(split.val_paths):
            writer.writerow(
                [
                    os.path.relpath(path, args.data_root), int(split.y_val[index]),
                    float(adaboost_scores[index]), int(adaboost_predictions[index]),
                    "" if opencv_predictions is None else int(opencv_predictions[index]),
                ]
            )

    summary = {
        "environment": {
            "python": platform.python_version(), "numpy": np.__version__,
            "opencv": cv2.__version__, "matplotlib": matplotlib.__version__,
        },
        "parameters": {
            "seed": args.seed, "split_ratio": args.split_ratio, "rounds": args.rounds,
            "features": args.features, "image_size": [24, 24],
        },
        "dataset": {
            "train_total": int(len(split.y_train)),
            "train_faces": int(np.sum(split.y_train == 1)),
            "train_nonfaces": int(np.sum(split.y_train == -1)),
            "validation_total": int(len(split.y_val)),
            "validation_faces": int(np.sum(split.y_val == 1)),
            "validation_nonfaces": int(np.sum(split.y_val == -1)),
        },
        "haar_feature_families": family_counts,
        "timing_seconds": {
            "feature_extraction_and_normalization": feature_seconds,
            "adaboost_training": training_seconds,
            "total": time.perf_counter() - total_start,
        },
        "manual_adaboost": adaboost_metrics,
        "opencv_cascade": opencv_metrics,
    }
    write_json(os.path.join(args.save_dir, "experiment_summary.json"), summary)
    print(
        "[RESULT] Manual AdaBoost precision=%.4f recall=%.4f accuracy=%.4f (%s)"
        % (adaboost_metrics["precision"], adaboost_metrics["recall"], adaboost_metrics["accuracy"], adaboost_metrics["counts"])
    )
    if opencv_metrics is not None:
        print(
            "[RESULT] OpenCV cascade precision=%.4f recall=%.4f accuracy=%.4f (%s)"
            % (opencv_metrics["precision"], opencv_metrics["recall"], opencv_metrics["accuracy"], opencv_metrics["counts"])
        )
    print(f"[DONE] Outputs: {Path(args.save_dir).resolve()}")


if __name__ == "__main__":
    main()
