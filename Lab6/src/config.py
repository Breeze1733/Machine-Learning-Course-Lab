import argparse
import os
from pathlib import Path

import cv2
import torch

from tools.evaluation import SCORE_THRESHOLD


ROOT = Path(__file__).resolve().parent


def positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("expected an integer greater than zero")
    return value


def probability(text):
    value = float(text)
    if not 0 <= value <= 1:
        raise argparse.ArgumentTypeError("expected a probability between zero and one")
    return value


def make_parser(description, *, training=False, use_data=True):
    parser = argparse.ArgumentParser(description=description)
    output_name = "retrain" if training else "full"
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / output_name)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda", "xpu"))
    parser.add_argument("--min-face", type=positive_int, default=24 if training else 16,
                        help="minimum face size in pixels (default: %(default)s)")
    if use_data:
        parser.add_argument("--data", type=Path, default=ROOT / "data")
        parser.add_argument("--limit", type=positive_int, default=0, help="maximum WIDER images")
        parser.add_argument("--seed", type=int, default=42)
    if not training:
        parser.add_argument("--pnet-threshold", type=probability, default=0.70,
                            help="PNet candidate threshold (default: %(default)s)")
        parser.add_argument("--rnet-threshold", type=probability, default=0.47,
                            help="RNet candidate threshold (default: %(default)s)")
        parser.add_argument("--score-threshold", type=probability, default=SCORE_THRESHOLD,
                            help="final ONet confidence threshold (default: %(default)s)")
    return parser


def select_device(name, *, training=False):
    if name == "auto":
        if torch.cuda.is_available():
            name = "cuda"
        elif training and torch.xpu.is_available():
            name = "xpu"
        else:
            name = "cpu"
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    cv2.setNumThreads(1)
    return torch.device(name)
