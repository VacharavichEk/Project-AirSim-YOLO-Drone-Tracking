"""Train an Ultralytics YOLO detector from a portable dataset configuration."""

import argparse
import os
from multiprocessing import freeze_support
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a YOLO detector from data.yaml."
    )
    parser.add_argument(
        "data",
        type=Path,
        help="Path to data.yaml or a dataset directory containing data.yaml.",
    )
    parser.add_argument(
        "--model",
        required=True,
        help=(
            "Ultralytics detection model name, model YAML, or local checkpoint "
            "path. Examples: yolo26n.pt, yolo26n.yaml, or path/to/best.pt."
        ),
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=130,
        help="Maximum training epochs. Default: 130",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Training image size. Default: 640",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=32,
        help="Training batch size. Reduce this if GPU memory is limited. Default: 32",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=40,
        help="Early-stopping patience in epochs. Default: 40",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Training device, such as auto, cpu, 0, or 0,1. Default: auto",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="Data-loader workers. Zero is the safest Windows default.",
    )
    parser.add_argument(
        "--project",
        type=Path,
        default=Path("runs"),
        help="Training output root. Default: runs",
    )
    parser.add_argument(
        "--name",
        default="yolo_training",
        help="Training run name. Default: yolo_training",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed. Default: 0",
    )
    parser.add_argument(
        "--cache",
        choices=("false", "ram", "disk"),
        default="false",
        help="Dataset caching mode. Default: false",
    )
    parser.add_argument(
        "--exist-ok",
        action="store_true",
        help="Allow an existing project/name output directory.",
    )
    return parser.parse_args()


def resolve_dataset_path(data_path):
    path = data_path.expanduser()
    if path.is_dir():
        path = path / "data.yaml"
    if not path.is_file():
        raise FileNotFoundError(
            f"Could not find a dataset configuration at: {path}"
        )
    return path.resolve()


def resolve_device(device):
    return None if device.casefold() == "auto" else device


def main():
    args = parse_args()
    dataset_path = resolve_dataset_path(args.data)

    if args.epochs < 1:
        raise ValueError("--epochs must be at least 1.")
    if args.imgsz < 1:
        raise ValueError("--imgsz must be at least 1.")
    if args.batch < 1:
        raise ValueError("--batch must be at least 1.")
    if args.patience < 0:
        raise ValueError("--patience must be non-negative.")
    if args.workers < 0:
        raise ValueError("--workers must be non-negative.")

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

    from ultralytics import YOLO

    cache = False if args.cache == "false" else args.cache
    model = YOLO(args.model)
    print(f"Dataset: {dataset_path}")
    print(f"Base model: {args.model}")
    print(f"Output: {args.project / args.name}")

    model.train(
        data=str(dataset_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=args.patience,
        device=resolve_device(args.device),
        workers=args.workers,
        project=str(args.project),
        name=args.name,
        exist_ok=args.exist_ok,
        seed=args.seed,
        deterministic=True,
        verbose=True,
        amp=True,
        cache=cache,
        mosaic=0.25,
        close_mosaic=20,
        degrees=5,
        translate=0.10,
        scale=0.50,
        fliplr=0.5,
        flipud=0.0,
        hsv_h=0.015,
        hsv_s=0.35,
        hsv_v=0.25,
        optimizer="auto",
        cos_lr=True,
        plots=True,
    )
    return 0


if __name__ == "__main__":
    freeze_support()
    raise SystemExit(main())
