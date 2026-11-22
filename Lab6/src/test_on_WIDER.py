from config import make_parser, select_device
from models import load_models
from preprocessing.data import load_wider, sample_records
from tools.detector import Detector
from tools.evaluation import evaluate, write_csv


def main():
    args = make_parser("Evaluate the trained MTCNN on WIDER Face.").parse_args()
    device = select_device(args.device)
    thresholds = (args.pnet_threshold, args.rnet_threshold, min(0.35, args.score_threshold))
    detector = Detector(load_models(args.output, device), device, args.min_face, thresholds)
    records = sample_records(load_wider(args.data, "val", download=True), args.limit, args.seed)
    metrics = evaluate(detector, records, args.output / "test_examples", score_threshold=args.score_threshold)
    metrics["min_face"] = args.min_face
    metrics["pnet_threshold"] = args.pnet_threshold
    metrics["rnet_threshold"] = args.rnet_threshold
    write_csv(args.output / "test_metrics.csv", [metrics])
    for key, value in metrics.items():
        print(f"{key} = {value}")


if __name__ == "__main__":
    main()
