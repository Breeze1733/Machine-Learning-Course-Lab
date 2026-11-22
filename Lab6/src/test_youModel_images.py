from pathlib import Path

from config import make_parser, select_device
from models import load_models
from preprocessing.data import read_image
from tools.detector import Detector
from tools.evaluation import draw_detection


def main():
    parser = make_parser("Detect faces and landmarks in an image or folder.", use_data=False)
    parser.add_argument("input", type=Path)
    args = parser.parse_args()
    device = select_device(args.device)
    thresholds = (args.pnet_threshold, args.rnet_threshold, args.score_threshold)
    detector = Detector(load_models(args.output, device), device, args.min_face, thresholds)
    paths = sorted(args.input.iterdir()) if args.input.is_dir() else [args.input]
    paths = [path for path in paths if path.is_file() and path.suffix.lower() in
             (".jpg", ".jpeg", ".png", ".bmp", ".webp")]
    if not paths:
        raise ValueError(f"No supported images found at {args.input}")
    for path in paths:
        image = read_image(path)
        boxes, scores, points = detector.detect(image)
        output = args.output / "detections" / f"{path.name}.png"
        draw_detection(image, boxes, scores, points, output)
        print(f"{path.name}: {len(boxes)} face(s) -> {output}")


if __name__ == "__main__":
    main()
