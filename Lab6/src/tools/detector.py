import cv2
import numpy as np
import torch

from models import STAGES


def input_tensor(images, device):
    return images.to(device=device, dtype=torch.float32).permute(0, 3, 1, 2) / 127.5 - 1


def overlap(box, boxes, use_min=False):
    intersection = np.maximum(0, np.minimum(box[..., 2:], boxes[..., 2:]) -
                              np.maximum(box[..., :2], boxes[..., :2])).prod(axis=-1)
    area = (box[..., 2:] - box[..., :2]).prod(axis=-1)
    areas = (boxes[..., 2:] - boxes[..., :2]).prod(axis=-1)
    denominator = np.minimum(area, areas) if use_min else area + areas - intersection
    return intersection / np.maximum(denominator, 1e-6)


def nms(boxes, scores, threshold, use_min=False):
    if not use_min and len(boxes):
        rectangles = np.concatenate((boxes[:, :2], boxes[:, 2:] - boxes[:, :2]), axis=1)
        return np.asarray(cv2.dnn.NMSBoxes(rectangles.tolist(), scores.tolist(), 0, threshold),
                          dtype=int)
    order = np.argsort(-scores, kind="stable")
    keep = []
    while len(order):
        index = order[0]
        keep.append(index)
        rest = order[1:]
        order = rest[overlap(boxes[index], boxes[rest], use_min) <= threshold]
    return np.array(keep, dtype=int)


def square_boxes(boxes):
    sides = np.ceil((boxes[:, 2:] - boxes[:, :2]).max(axis=1, keepdims=True))
    start = np.floor((boxes[:, :2] + boxes[:, 2:] - sides) / 2)
    return np.concatenate((start, start + sides), axis=1).astype(np.float32)


def crop(image, box, size):
    x1, y1, x2, y2 = map(int, box)
    height, width = image.shape[:2]
    left, top = max(0, x1), max(0, y1)
    right, bottom = min(width, x2), min(height, y2)
    patch = image[top:bottom, left:right]
    if patch.size == 0:
        return np.zeros((size, size, 3), dtype=np.uint8)
    if (left, top, right, bottom) != (x1, y1, x2, y2):
        patch = cv2.copyMakeBorder(patch, top - y1, y2 - bottom,
                                   left - x1, x2 - right, cv2.BORDER_CONSTANT)
    return cv2.resize(patch, (size, size), interpolation=cv2.INTER_LINEAR)


def calibrate(boxes, offsets):
    sizes = boxes[:, 2:] - boxes[:, :2]
    return boxes + offsets * np.tile(sizes, (1, 2))


class Detector:
    def __init__(self, models, device, min_face=24, thresholds=(0.5, 0.5, 0.5)):
        self.models = models
        self.device = device
        self.min_face = min_face
        self.thresholds = thresholds

    def proposals(self, image):
        height, width = image.shape[:2]
        scale = 12 / self.min_face
        boxes, scores, offsets = [], [], []
        while int(min(height, width) * scale) >= 12:
            scaled_width, scaled_height = int(width * scale), int(height * scale)
            resized = cv2.resize(image, (scaled_width, scaled_height))
            logits, regression, _ = self.models[0](
                input_tensor(torch.from_numpy(resized[None]), self.device)
            )
            probability = logits.softmax(dim=1)[0, 1].cpu().numpy()
            y, x = np.where(probability >= self.thresholds[0])
            if len(x):
                confidence = probability[y, x]
                # Cap each pyramid level before NMS to bound work on crowded images.
                if len(x) > 1000:
                    top = np.argpartition(confidence, -1000)[-1000:]
                    x, y, confidence = x[top], y[top], confidence[top]
                origin = 2 * np.column_stack((x, y))
                ratio = np.array([scaled_width / width, scaled_height / height])
                anchors = np.column_stack((origin / ratio, (origin + 12) / ratio))
                keep = nms(anchors, confidence, 0.5)
                boxes.append(anchors[keep])
                scores.append(confidence[keep])
                offsets.append(regression[0].permute(1, 2, 0).cpu().numpy()[y[keep], x[keep]])
            scale *= 0.709
        if not boxes:
            return np.empty((0, 4), dtype=np.float32), np.empty(0, dtype=np.float32)
        boxes, scores, offsets = map(np.concatenate, (boxes, scores, offsets))
        keep = nms(boxes, scores, 0.7)
        return calibrate(boxes[keep], offsets[keep]).astype(np.float32), scores[keep]

    def refine(self, image, boxes, stage):
        boxes = square_boxes(boxes)
        scores, offsets, landmarks = [], [], []
        for start in range(0, len(boxes), 256):
            batch = boxes[start:start + 256]
            patches = np.stack([crop(image, box, STAGES[stage][1]) for box in batch])
            logits, regression, points = self.models[stage](
                input_tensor(torch.from_numpy(patches), self.device)
            )
            scores.append(logits.softmax(dim=1)[:, 1].cpu().numpy())
            offsets.append(regression.cpu().numpy())
            if points is not None:
                landmarks.append(points.cpu().numpy().reshape(-1, 5, 2))
        scores = np.concatenate(scores)
        keep = scores >= self.thresholds[stage]
        if landmarks:
            landmarks = np.concatenate(landmarks)[keep]
            landmarks = boxes[keep, None, :2] + landmarks * (
                boxes[keep, None, 2:] - boxes[keep, None, :2]
            )
        else:
            landmarks = None
        return calibrate(boxes[keep], np.concatenate(offsets)[keep]), scores[keep], landmarks

    @torch.inference_mode()
    def detect(self, image, mining=False, candidates=None):
        for model in self.models:
            model.eval()
        if candidates is None:
            boxes, scores = self.proposals(image)
            first_stage = 0
        else:
            boxes = candidates
            scores = np.empty(0, dtype=np.float32)
            first_stage = len(self.models) - 1
        points = None
        height, width = image.shape[:2]
        for stage in range(first_stage, len(self.models)):
            if stage:
                if not len(boxes):
                    break
                boxes, scores, points = self.refine(image, boxes, stage)
            size = boxes[:, 2:] - boxes[:, :2]
            keep = ((size > 1).all(axis=1) &
                    (size < 2 * max(height, width)).all(axis=1) &
                    (boxes[:, :2] < (width, height)).all(axis=1) &
                    (boxes[:, 2:] > 0).all(axis=1))
            boxes, scores = boxes[keep], scores[keep]
            if points is not None:
                points = points[keep]
            if stage:
                keep = nms(boxes, scores, 0.7, use_min=stage == 2)
                boxes, scores = boxes[keep], scores[keep]
                if points is not None:
                    points = points[keep]
        if not mining:
            boxes = np.clip(boxes, 0, (width, height, width, height))
        return boxes, scores, points
