import csv
import json
from time import perf_counter

import numpy as np
import torch

from checkpoint import save_checkpoint
from config import make_parser, positive_int, select_device
from models import STAGES, STAGE_NAMES, load_models
from models.lossfn import multitask_loss
from preprocessing.data import (detection_patches, iter_detections, landmark_patches, load_landmarks,
                                load_wider, patch_dataset, sample_records)
from tools.detector import Detector, input_tensor
from tools.evaluation import evaluate, plot_training, write_csv


def run_epoch(model, dataset, batch_size, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    totals = torch.zeros(5, device=device)
    order = torch.randperm(len(dataset)) if training else torch.arange(len(dataset))
    amp = training and device.type == "xpu" and torch.xpu.is_bf16_supported()
    for indices in order.split(batch_size):
        pixels, labels, box_targets, point_targets = dataset[indices]
        if training and torch.rand(()).item() < 0.5:
            pixels = pixels.flip(2)
            box_targets = box_targets[:, [2, 1, 0, 3]]
            box_targets[:, 0::2].neg_()
            point_targets = point_targets[:, [1, 0, 2, 4, 3]]
            point_targets[:, :, 0] = 1 - point_targets[:, :, 0]
        labels = labels.to(device)
        box_targets, point_targets = box_targets.to(device), point_targets.to(device)
        images = input_tensor(pixels, device)
        with torch.set_grad_enabled(training), torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            logits, boxes, points = model(images)
            logits, boxes = logits.flatten(1).float(), boxes.flatten(1).float()
            loss, classification, landmark, difference = multitask_loss(
                logits, boxes, points, labels, box_targets, point_targets
            )
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        totals[0] += loss.detach() * len(labels)
        totals[1] += ((logits.detach().argmax(dim=1) == labels) & classification).sum()
        totals[2] += classification.sum()
        if points is not None and not training:
            error = difference.norm(dim=2).mean(dim=1)
            eye_distance = (point_targets[:, 1] - point_targets[:, 0]).norm(dim=1)
            valid = landmark & (eye_distance > 1e-6)
            totals[3] += (error / eye_distance.clamp_min(1e-6) * valid).sum()
            totals[4] += valid.sum()
    loss_sum, correct, classified, nme_sum, landmark_count = totals.cpu().tolist()
    return (loss_sum / len(dataset), correct / classified if classified else None,
            nme_sum / landmark_count if landmark_count else None)


def make_dataset(records, size, rng, miner, training, landmarks=()):
    samples = detection_patches(records, size, rng, miner)
    labels = np.array([sample[1] for sample in samples], dtype=int)
    positive = np.count_nonzero(labels == 1)
    negative = np.count_nonzero(labels == 0)
    if positive == 0 or negative == 0:
        raise ValueError(f"No usable face/background balance for {size}x{size} patches "
                         f"({positive} faces, {negative} background). Use more images or train the previous stage longer.")
    points = landmark_patches(landmarks, rng, training)
    if landmarks and not points:
        raise ValueError("No usable landmark patches found.")
    samples.extend(points)
    print(f"  {'train' if training else 'validation'} patches: "
          f"{positive} face, {negative} background, "
          f"{np.count_nonzero(labels == -1)} part face, {len(points)} landmark", flush=True)
    return patch_dataset(samples)


def read_training_history(path):
    if not path.exists():
        return []
    history = []
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            stage, epoch = row.pop("stage"), int(row.pop("epoch"))
            metrics = {key: float(value) if value else None for key, value in row.items()}
            history.append({"stage": stage, "epoch": epoch, **metrics})
    return history


def train_stage(name, args, device):
    stage = STAGE_NAMES.index(name)
    network, size = STAGES[stage]
    scan_device = torch.device("cpu") if device.type == "xpu" else device
    previous = load_models(args.output, scan_device, count=stage)
    args.output.mkdir(parents=True, exist_ok=True)
    settings_path = args.output / "run.json"
    settings = {
        "data": str(args.data.resolve()), "limit": args.limit, "landmark_limit": args.landmark_limit,
        "seed": args.seed, "min_face": args.min_face, "batch_size": args.batch_size, "epochs": args.epochs,
    }
    if settings_path.exists():
        if json.loads(settings_path.read_text(encoding="utf-8")) != settings:
            raise ValueError("Use the same training settings for all three stages, or use another --output.")
    else:
        settings_path.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")

    checkpoint_path = args.output / f"{name}_checkpoint.pt"
    weights_path = args.output / f"{name}.pt"
    if weights_path.is_file():
        print(f"{name.upper()} weights are already available at {weights_path}", flush=True)
        return
    checkpoint = (torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                  if checkpoint_path.exists() else None)
    rows = checkpoint["rows"] if checkpoint else []
    history_path = args.output / "training.csv"
    history = [row for row in read_training_history(history_path) if row["stage"] != name]
    if len(rows) == args.epochs:
        write_csv(history_path, history + rows)
        plot_training(history + rows, args.output / "training.png")
        save_checkpoint(checkpoint["best_weights"], weights_path)
        print(f"{name.upper()} weights recovered from epoch {checkpoint['best_epoch']}", flush=True)
        return
    if any((args.output / f"{later}.pt").is_file() for later in STAGE_NAMES[stage + 1:]):
        raise ValueError(f"Later-stage weights depend on {name.upper()}. Use a new --output to retrain it.")

    wider = sample_records(load_wider(args.data, "train", download=True), args.limit, args.seed)
    split = int(len(wider) * 0.8)
    if split == 0 or split == len(wider):
        raise ValueError("At least two WIDER images are needed for the 80/20 split.")
    train_records, val_records = wider[:split], wider[split:]
    point_train, point_val = (), ()
    if name == "onet":
        landmark_root = args.data / "train"
        point_train = sample_records(load_landmarks(landmark_root, True, download=True), args.landmark_limit, args.seed)
        point_val_limit = max(1, args.landmark_limit // 5) if args.landmark_limit else 0
        point_val = sample_records(load_landmarks(landmark_root, False, download=True), point_val_limit, args.seed)
    print(f"Training: {device} | Image scans: {scan_device} | "
          f"WIDER: {len(train_records)} train, {len(val_records)} validation | "
          f"Landmark images: {len(point_train)} train, {len(point_val)} validation", flush=True)

    torch.manual_seed(args.seed + stage)
    model = network().to(device=scan_device, memory_format=torch.channels_last)
    rng = np.random.default_rng(args.seed + stage)
    print(f"Preparing {name.upper()} ({size}x{size})", flush=True)
    prepared_at = perf_counter()
    miner = Detector(previous, scan_device, args.min_face, (0.4, 0.35, 0.35)) if previous else None
    train_dataset = make_dataset(train_records, size, rng, miner, True, point_train)
    val_dataset = make_dataset(val_records, size, rng, miner, False, point_val)
    proposals = None
    if previous:
        prefix = Detector(previous, scan_device, args.min_face, (0.5,) * stage)
        proposals = [boxes for _, boxes, _, _ in iter_detections(val_records, prefix, mining=True)]
    print(f"  prepared in {perf_counter() - prepared_at:.1f} s", flush=True)

    evaluation_model = (model if scan_device == device else
                        network().to(device=scan_device, memory_format=torch.channels_last))
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, foreach=device.type != "cpu")
    best_ap, best_epoch, best_weights = -1.0, None, None
    if checkpoint:
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        best_ap, best_epoch = checkpoint["best_ap"], checkpoint["best_epoch"]
        best_weights = checkpoint["best_weights"]
        print(f"  resuming at epoch {len(rows) + 1}", flush=True)
    # The active stage uses a lower score threshold to retain predictions for the PR curve.
    detector = Detector([*previous, evaluation_model], scan_device, args.min_face,
                        (0.5,) * stage + (0.35,))
    for epoch in range(len(rows) + 1, args.epochs + 1):
        torch.manual_seed(args.seed + 1000 * stage + epoch)
        started = perf_counter()
        train_loss, train_accuracy, _ = run_epoch(model, train_dataset, args.batch_size, device, optimizer)
        val_loss, val_accuracy, nme = run_epoch(model, val_dataset, args.batch_size, device)
        ap = None
        if epoch % 5 == 0 or epoch == args.epochs:
            if evaluation_model is not model:
                evaluation_model.load_state_dict(model.state_dict())
            ap = evaluate(detector, val_records, proposals=proposals)["ap50"]
            if ap > best_ap:
                best_ap, best_epoch = ap, epoch
                best_weights = {key: value.detach().cpu().clone()
                                for key, value in model.state_dict().items()}
        rows.append({
            "stage": name, "epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
            "train_accuracy": train_accuracy, "val_accuracy": val_accuracy,
            "val_ap50": ap, "val_landmark_nme": nme if ap is not None else None,
        })
        save_checkpoint({"rows": rows, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                         "best_ap": best_ap, "best_epoch": best_epoch, "best_weights": best_weights},
                        checkpoint_path)
        write_csv(history_path, history + rows)
        message = (f"{name.upper()} {epoch:02d}/{args.epochs} "
                   f"loss {train_loss:.4f}/{val_loss:.4f} "
                   f"accuracy {train_accuracy:.3f}/{val_accuracy:.3f}")
        if ap is not None:
            message += f" AP50 {ap:.4f}"
            if nme is not None:
                message += f" landmark NME {nme:.4f}"
        print(f"{message} ({perf_counter() - started:.1f} s)", flush=True)
    plot_training(history + rows, args.output / "training.png")
    save_checkpoint(best_weights, weights_path)
    print(f"{name.upper()} best epoch {best_epoch}, AP50 {best_ap:.4f}", flush=True)


def main(stage):
    parser = make_parser(f"Train the {stage.upper()} stage of MTCNN.", training=True)
    parser.add_argument("--landmark-limit", type=positive_int, default=0,
                        help="maximum landmark training images used by ONet")
    parser.add_argument("--epochs", type=positive_int, default=20, help="epochs for this stage")
    parser.add_argument("--batch-size", type=positive_int, default=32)
    args = parser.parse_args()
    train_stage(stage, args, select_device(args.device, training=True))
