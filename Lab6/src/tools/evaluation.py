import csv

import cv2
import matplotlib
import numpy as np

from preprocessing.data import iter_detections, read_image
from .detector import overlap

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


SCORE_THRESHOLD = 0.65


def draw_detection(image, boxes, scores, points, path):
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    for index, (box, score) in enumerate(zip(boxes, scores)):
        x1, y1, x2, y2 = np.rint(box).astype(int)
        cv2.rectangle(image, (x1, y1), (x2, y2), (55, 225, 50), 2)
        cv2.putText(image, f"{score:.2f}", (x1, max(12, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.43, (55, 225, 50), 1, cv2.LINE_AA)
        if points is not None:
            for point in np.rint(points[index]).astype(int):
                cv2.circle(image, tuple(point), 2, (35, 80, 250), -1, cv2.LINE_AA)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(cv2.imencode(path.suffix, image)[1].tobytes())


def match_predictions(boxes, scores, targets, ignored):
    order = np.argsort(-scores, kind="stable")
    boxes, scores = boxes[order], scores[order]
    ious = overlap(boxes[:, None], targets)
    hits = ious.max(axis=1, initial=0) >= 0.5
    correct = np.zeros(len(boxes), dtype=bool)
    if hits.any():
        _, first = np.unique(ious[hits].argmax(axis=1), return_index=True)
        correct[np.flatnonzero(hits)[first]] = True
    keep = hits.copy()
    keep[~hits] = (overlap(boxes[~hits, None], ignored) < 0.5).all(axis=1)
    return np.column_stack((scores[keep], correct[keep]))


def evaluate(detector, records, examples=None, proposals=None, *, score_threshold=SCORE_THRESHOLD):
    # Match detections to ground truth one-to-one at IoU 0.5, highest confidence first.
    ranked = []
    ground_truth = 0
    selected = {"group": [], "profile": [], "blur": []}
    detections = iter_detections(records, detector, proposals=proposals)
    for image_index, ((_, boxes, scores, points), record) in enumerate(zip(detections, records), start=1):
        ground_truth += len(record.boxes)
        matches = match_predictions(boxes, scores, record.boxes, record.ignored)
        ranked.append(matches)
        if examples is not None:
            image_tp = int(matches[matches[:, 0] >= score_threshold, 1].sum())
            visible = int((scores >= score_threshold).sum())
            scenes = {"group": len(record.boxes) >= 3, "profile": record.profile,
                      "blur": record.blurred}
            for scene, fits in scenes.items():
                if fits:
                    # For pose and blur, prefer a few faces so the relevant details are visible.
                    simple_scene = scene == "group" or len(record.boxes) <= 3
                    rank = (image_tp > 0, simple_scene, image_tp, -visible)
                    candidates = selected[scene]
                    candidates.append((rank, record.path, boxes, scores, points))
                    candidates.sort(key=lambda example: example[0], reverse=True)
                    del candidates[3:]
        if image_index % 500 == 0:
            print(f"  evaluated {image_index}/{len(records)} images", flush=True)

    if not ground_truth:
        raise ValueError("Evaluation needs at least one annotated face.")
    values = np.concatenate(ranked)
    values = values[np.argsort(-values[:, 0], kind="stable")]
    true_positives = np.cumsum(values[:, 1], dtype=np.float64)
    recall = true_positives / ground_truth
    precision = true_positives / np.arange(1, len(values) + 1)
    recall = np.r_[0, recall, 1]
    precision = np.r_[0, precision, 0]
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    ap = float(np.sum(np.diff(recall) * envelope[1:]))

    operating = values[:, 0] >= score_threshold
    tp = int(values[operating, 1].sum())
    fp = int(operating.sum()) - tp
    fn = ground_truth - tp
    if examples is not None:
        used = set()
        for scene, candidates in selected.items():
            example = next((item for item in candidates if item[1] not in used), None)
            if example is None:
                continue
            _, path, boxes, scores, points = example
            used.add(path)
            keep = scores >= score_threshold
            draw_detection(read_image(path), boxes[keep], scores[keep],
                           points[keep] if points is not None else None,
                           examples / f"{scene}.jpg")

    return {
        "images": len(records), "faces": ground_truth, "ap50": ap, "score_threshold": score_threshold,
        "tp": tp, "fp": fp, "fn": fn, "miss_rate": fn / ground_truth,
        "false_detection_rate": fp / (tp + fp) if tp + fp else None,
    }


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_training(history, output):
    figure, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    for stage in dict.fromkeys(row["stage"] for row in history):
        rows = [row for row in history if row["stage"] == stage]
        epochs = [row["epoch"] for row in rows]
        line, = axes[0, 0].plot(epochs, [row["train_loss"] for row in rows], label=stage)
        color = line.get_color()
        axes[0, 0].plot(epochs, [row["val_loss"] for row in rows], "--", color=color)
        axes[0, 1].plot(epochs, [row["train_accuracy"] for row in rows], color=color)
        axes[0, 1].plot(epochs, [row["val_accuracy"] for row in rows], "--", color=color)
        ap = [(row["epoch"], row["val_ap50"]) for row in rows if row["val_ap50"] is not None]
        nme = [(row["epoch"], row["val_landmark_nme"])
               for row in rows if row["val_landmark_nme"] is not None]
        if ap:
            axes[1, 0].plot(*zip(*ap), "o-", color=color)
        if nme:
            axes[1, 1].plot(*zip(*nme), "o-", color=color)
    titles = ("Multi-task loss", "Patch accuracy", "Validation image AP@0.50",
              "Validation landmark NME")
    for axis, title in zip(axes.flat, titles):
        axis.set(title=title, xlabel="Epoch")
        axis.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=8))
        axis.grid(alpha=0.25)
    measured_epochs = sorted({row["epoch"] for row in history if row["val_ap50"] is not None})
    if len(measured_epochs) <= 8:
        axes[1, 0].set_xticks(measured_epochs)
        axes[1, 1].set_xticks(measured_epochs)
    axes[0, 1].set_ylim(0, 1)
    axes[1, 0].set_ylim(0, 1)
    axes[0, 0].legend()
    figure.suptitle("MTCNN  |  Loss and accuracy use solid lines for training and dashed lines for validation")
    figure.savefig(output, dpi=160)
    plt.close(figure)
