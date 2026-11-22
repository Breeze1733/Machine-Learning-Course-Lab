import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from http.client import HTTPException
from itertools import islice, repeat
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen
from zipfile import ZipFile

import cv2
import numpy as np
import torch
from torch.utils.data import TensorDataset

from tools.detector import crop, overlap, square_boxes


WIDER_URL = "https://huggingface.co/datasets/CUHK-CSE/wider_face/resolve/main/data"
LANDMARK_URL = "https://mmlab.ie.cuhk.edu.hk/archive/CNN/data/train.zip"
LANDMARK_LISTS = ("trainImageList.txt", "testImageList.txt")


def download_archive(url, archive):
    request = Request(url, headers={"User-Agent": "Lab6-MTCNN", "Accept-Encoding": "identity"})
    mib = 1024 * 1024
    for attempt in range(1, 4):
        try:
            print(f"Downloading {archive.name} ({attempt}/3)", flush=True)
            with urlopen(request, timeout=120) as response, archive.open("wb") as stream:
                received, next_report = 0, 128 * mib
                for block in iter(lambda: response.read(mib), b""):
                    stream.write(block)
                    received += len(block)
                    if received >= next_report:
                        print(f"  {archive.name}: {received // mib} MiB", flush=True)
                        next_report += 128 * mib
                size = response.headers.get("Content-Length")
                if size is not None and received != int(size):
                    raise OSError(f"Incomplete download: expected {size} bytes, received {received}")
            return
        except (OSError, HTTPException) as error:
            if attempt == 3:
                raise RuntimeError(f"Could not download {url}") from error
            print(f"Retrying {archive.name}: {error}", flush=True)


def install_dataset(destination, url, expected, *, wrapped=True):
    root = destination.parent
    root.mkdir(parents=True, exist_ok=True)
    filename = url.rsplit("/", 1)[-1]
    archive = root / filename
    # Extract into a temporary directory before making the dataset available to callers.
    with TemporaryDirectory(prefix=".lab6-data-", dir=root) as workspace:
        temporary = Path(workspace)
        if not archive.is_file():
            archive = temporary / filename
            download_archive(url, archive)
        print(f"Extracting {filename} to {destination}", flush=True)
        staging = temporary / "extracted"
        with ZipFile(archive) as package:
            package.extractall(staging)
        source = staging / destination.name if wrapped else staging
        if any(not (source / item).exists() for item in expected):
            raise ValueError(f"{filename} does not have the expected {destination.name} layout")
        if not destination.exists():
            try:
                source.rename(destination)
                return
            except FileExistsError:
                pass
        # A partial extraction can be repaired while preserving files already supplied by the user.
        for item in source.rglob("*"):
            if item.is_file():
                target = destination / item.relative_to(source)
                if not target.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    try:
                        item.rename(target)
                    except FileExistsError:
                        pass


def ensure_dataset_files(paths, destination, url, expected, *, wrapped=True):
    if any(not path.is_file() for path in paths):
        install_dataset(destination, url, expected, wrapped=wrapped)
        missing = next((path for path in paths if not path.is_file()), None)
        if missing is not None:
            raise FileNotFoundError(f"Missing dataset file after extracting {url}: {missing}")


@dataclass
class WiderImage:
    path: Path
    boxes: np.ndarray
    ignored: np.ndarray
    blurred: bool
    profile: bool


def load_wider(root, split, *, download=False):
    images = root / f"WIDER_{split}" / "images"
    annotations = root / "wider_face_split" / f"wider_face_{split}_bbx_gt.txt"
    if download:
        ensure_dataset_files([annotations], annotations.parent, f"{WIDER_URL}/wider_face_split.zip",
                             (annotations.name,))
    elif not images.is_dir():
        raise FileNotFoundError(f"Extract WIDER_{split}.zip under {root}")
    rows = [line.strip() for line in annotations.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    records = []
    index = 0
    while index < len(rows):
        path = images / rows[index]
        count = int(rows[index + 1])
        index += 2
        boxes, ignored = [], []
        blurred = profile = False
        for row in rows[index:index + count]:
            x, y, w, h, blur, _, _, invalid, _, pose = map(int, row.split())
            if w > 0 and h > 0:
                (ignored if invalid else boxes).append((x, y, x + w, y + h))
                blurred |= not invalid and blur == 2
                profile |= not invalid and pose == 1
        index += count
        # Some zero-face images have a placeholder row after the zero count.
        if count == 0 and index < len(rows) and rows[index].split()[0].lstrip("-").isdigit():
            index += 1
        records.append(WiderImage(path, np.asarray(boxes, dtype=np.float32).reshape(-1, 4),
                                  np.asarray(ignored, dtype=np.float32).reshape(-1, 4),
                                  blurred, profile))
    if download:
        ensure_dataset_files([record.path for record in records], images.parent,
                             f"{WIDER_URL}/WIDER_{split}.zip", ("images",))
    return records


def load_landmarks(root, training, *, download=False):
    filename = LANDMARK_LISTS[0 if training else 1]
    if download:
        ensure_dataset_files([root / filename], root, LANDMARK_URL, LANDMARK_LISTS, wrapped=False)
    records = []
    for row in (root / filename).read_text(encoding="utf-8-sig").splitlines():
        if row.strip():
            name, *values = row.split()
            left, right, top, bottom, *points = map(float, values)
            path = root / name.replace("\\", "/")
            box = np.array([left, top, right, bottom], dtype=np.float32)
            records.append((path, box, np.array(points, dtype=np.float32).reshape(5, 2)))
    if download:
        ensure_dataset_files([path for path, _, _ in records], root, LANDMARK_URL, LANDMARK_LISTS, wrapped=False)
    return records


def read_image(path):
    # imdecode and Path also work with non-ASCII Windows paths.
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot decode {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def iter_detections(records, detector, *, mining=False, proposals=None):
    def process(item):
        record, candidates = item
        image = read_image(record.path)
        return image, *detector.detect(image, mining=mining, candidates=candidates)

    items = iter(zip(records, proposals if proposals is not None else repeat(None)))
    if detector.device.type != "cpu":
        yield from map(process, items)
        return

    # Independent images parallelize better than the small convolutions within a single image.
    workers = max(1, min(7, (os.cpu_count() or 1) // 2))
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with ThreadPoolExecutor(max_workers=workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
            while batch := list(islice(items, 2 * workers)):
                yield from pool.map(process, batch)
    finally:
        torch.set_num_threads(previous_threads)


def sample_records(records, limit, seed):
    order = np.random.default_rng(seed).permutation(len(records))
    return [records[i] for i in (order[:limit] if limit else order)]


def jitter_box(box, rng):
    width, height = box[2:] - box[:2]
    center = (box[:2] + box[2:]) / 2 + rng.uniform(-0.18, 0.18, 2) * (width, height)
    side = max(12, int(max(width, height) * rng.uniform(0.8, 1.2)))
    start = np.floor(center - side / 2).astype(int)
    return np.array([*start, *(start + side)], dtype=np.float32)


def random_boxes(image, faces, rng):
    for face in faces[rng.permutation(len(faces))[:8]]:
        if (face[2:] - face[:2]).min() >= 12:
            yield square_boxes(face[None])[0]
            for _ in range(8):
                yield jitter_box(face, rng)
    height, width = image.shape[:2]
    max_size = min(height, width)
    if max_size >= 12:
        for _ in range(50):
            side = int(np.exp(rng.uniform(np.log(12), np.log(max_size))))
            side = max(12, side)
            x = rng.integers(width - side + 1)
            y = rng.integers(height - side + 1)
            yield np.array([x, y, x + side, y + side], dtype=np.float32)


def detection_patches(records, size, rng, detector=None):
    limits = {0: 18, 1: 6, -1: 6}
    patches = {label: [] for label in limits}
    detections = iter_detections(records, detector, mining=True) if detector is not None else None
    for index, record in enumerate(records, start=1):
        if detector is None:
            image = read_image(record.path)
            candidates = np.asarray(list(random_boxes(image, record.boxes, rng)),
                                    dtype=np.float32).reshape(-1, 4)
        else:
            image, boxes, _, _ = next(detections)
            candidates = square_boxes(boxes)
        ious = overlap(candidates[:, None], record.boxes)
        best = ious.argmax(axis=1) if len(record.boxes) else np.zeros(len(candidates), dtype=int)
        max_iou = ious.max(axis=1, initial=0)
        ignored = (overlap(candidates[:, None], record.ignored) >= 0.3).any(axis=1)
        masks = {0: (max_iou < 0.3) & ~ignored, 1: max_iou >= 0.65,
                 -1: (max_iou >= 0.4) & (max_iou < 0.65)}
        for label, mask in masks.items():
            for candidate_index in np.flatnonzero(mask)[:limits[label]]:
                box = candidates[candidate_index]
                target = np.zeros(4, dtype=np.float32)
                if label:
                    target = (record.boxes[best[candidate_index]] - box) / np.tile(box[2:] - box[:2], 2)
                patches[label].append((crop(image, box, size), label, target, np.zeros((5, 2), np.float32)))
        if index % 500 == 0:
            print(f"  cropped {index}/{len(records)} images", flush=True)
    if detections is not None:
        detections.close()
    # Keep exactly 1:3 positives to negatives for PNet. Part faces train only the box head.
    positives = min(len(patches[1]), len(patches[0]) // 3) if detector is None else len(patches[1])
    selected = []
    for label, count in ((1, positives), (0, 3 * positives), (-1, len(patches[-1]))):
        items = patches[label]
        selected.extend(items[i] for i in rng.permutation(len(items))[:count])
    return selected


def landmark_patches(records, rng, training):
    samples = []
    for path, box, points in records:
        if (box[2:] <= box[:2]).any():
            continue
        image = read_image(path)
        candidates = [square_boxes(box[None])[0]]
        if training:
            candidates.extend(jitter_box(box, rng) for _ in range(2))
        for candidate in candidates:
            target = (points - candidate[:2]) / (candidate[2:] - candidate[:2])
            if (target < 0).any() or (target > 1).any() or overlap(candidate, box[None])[0] < 0.5:
                continue
            samples.append((crop(image, candidate, 48), -2, np.zeros(4, np.float32), target))
    return samples


def patch_dataset(samples):
    patches, labels, boxes, points = zip(*samples)
    return TensorDataset(torch.from_numpy(np.stack(patches)), torch.tensor(labels),
                         torch.from_numpy(np.stack(boxes)), torch.from_numpy(np.stack(points)))
