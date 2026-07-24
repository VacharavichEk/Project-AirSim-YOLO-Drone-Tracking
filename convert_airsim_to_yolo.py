"""Convert one collected Project AirSim run into a YOLO training dataset."""

import argparse
import json
import math
import random
import shutil
from pathlib import Path


DEFAULT_OUTPUT_ROOT = Path("converted_dataset")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Convert a collected Project AirSim run containing images/ and "
            "labels/ into a YOLO train/validation/test directory."
        ),
        epilog=(
            "For trustworthy evaluation, reserve complete independent "
            "collection runs for validation or testing. Splitting frames from "
            "one run cannot measure generalization to a new run."
        ),
    )
    parser.add_argument(
        "source",
        type=Path,
        help="Collected run directory containing images/ and labels/.",
    )
    parser.add_argument(
        "-o",
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help=f"Parent output directory. Default: {DEFAULT_OUTPUT_ROOT}",
    )
    parser.add_argument(
        "-n",
        "--name",
        help="Output dataset name. Default: source run directory name.",
    )
    parser.add_argument(
        "--names",
        help=(
            "Comma-separated class names. When omitted, classes.txt from the "
            "source run is used, then class_0,class_1,... as a fallback."
        ),
    )
    parser.add_argument(
        "--val",
        type=float,
        default=0.2,
        help="Validation split ratio. Default: 0.2",
    )
    parser.add_argument(
        "--test",
        type=float,
        default=0.0,
        help="Test split ratio. Default: 0.0",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed used by --split-strategy random. Default: 42",
    )
    parser.add_argument(
        "--split-strategy",
        choices=("sequential", "random"),
        default="sequential",
        help=(
            "Frame split strategy. Sequential reduces adjacent-frame mixing; "
            "random reproduces a conventional shuffled split. Default: sequential"
        ),
    )
    parser.add_argument(
        "--allow-missing-labels",
        action="store_true",
        help="Treat images without label files as background images.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing output dataset with the same name.",
    )
    return parser.parse_args()


def clean_name(name):
    cleaned = "".join(
        character if character.isalnum() or character in "-_" else "_"
        for character in name
    )
    return cleaned.strip("_") or "airsim_dataset"


def validate_ratios(val_ratio, test_ratio):
    if not 0.0 <= val_ratio < 1.0:
        raise ValueError("--val must be at least 0 and less than 1.")
    if not 0.0 <= test_ratio < 1.0:
        raise ValueError("--test must be at least 0 and less than 1.")
    if val_ratio + test_ratio >= 1.0:
        raise ValueError("--val plus --test must be less than 1.")


def find_image_label_pairs(source_dir):
    image_dir = source_dir / "images"
    label_dir = source_dir / "labels"
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Missing images directory: {image_dir}")
    if not label_dir.is_dir():
        raise FileNotFoundError(f"Missing labels directory: {label_dir}")

    images = sorted(
        path
        for path in image_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not images:
        raise FileNotFoundError(f"No supported images found in: {image_dir}")

    pairs = []
    missing_labels = []
    for image_path in images:
        label_path = label_dir / f"{image_path.stem}.txt"
        if not label_path.is_file():
            missing_labels.append(image_path.name)
        pairs.append((image_path, label_path))

    return pairs, missing_labels


def validate_label_file(label_path):
    class_ids = set()
    errors = []

    for line_number, raw_line in enumerate(
        label_path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        line = raw_line.strip()
        if not line:
            continue

        parts = line.split()
        location = f"{label_path}:{line_number}"
        if len(parts) != 5:
            errors.append(
                f"{location}: expected 5 fields, found {len(parts)}"
            )
            continue

        try:
            class_id = int(parts[0])
        except ValueError:
            errors.append(f"{location}: class ID is not an integer")
            continue

        try:
            coordinates = tuple(float(value) for value in parts[1:])
        except ValueError:
            errors.append(f"{location}: box coordinates are not numeric")
            continue

        if class_id < 0:
            errors.append(f"{location}: class ID must be non-negative")
            continue
        if not all(math.isfinite(value) for value in coordinates):
            errors.append(f"{location}: coordinates must be finite")
            continue
        if not all(0.0 <= value <= 1.0 for value in coordinates):
            errors.append(
                f"{location}: normalized coordinates must be from 0 to 1"
            )
            continue
        if coordinates[2] <= 0.0 or coordinates[3] <= 0.0:
            errors.append(
                f"{location}: box width and height must be greater than 0"
            )
            continue
        x_center, y_center, box_width, box_height = coordinates
        if (
            x_center - box_width / 2.0 < 0.0
            or x_center + box_width / 2.0 > 1.0
            or y_center - box_height / 2.0 < 0.0
            or y_center + box_height / 2.0 > 1.0
        ):
            errors.append(
                f"{location}: bounding box extends outside the image"
            )
            continue

        class_ids.add(class_id)

    return class_ids, errors


def validate_labels(pairs):
    class_ids = set()
    errors = []
    for _image_path, label_path in pairs:
        if not label_path.is_file():
            continue
        file_class_ids, file_errors = validate_label_file(label_path)
        class_ids.update(file_class_ids)
        errors.extend(file_errors)
    return class_ids, errors


def read_class_names(source_dir, class_ids, raw_names):
    if raw_names:
        names = [name.strip() for name in raw_names.split(",") if name.strip()]
    else:
        classes_path = source_dir / "classes.txt"
        if classes_path.is_file():
            names = [
                line.strip()
                for line in classes_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        else:
            max_class_id = max(class_ids) if class_ids else 0
            names = [
                f"class_{class_id}"
                for class_id in range(max_class_id + 1)
            ]

    if not names:
        raise ValueError("At least one class name is required.")
    if len({name.casefold() for name in names}) != len(names):
        raise ValueError("Class names must be unique (case-insensitive).")

    expected_class_ids = list(range(len(names)))
    observed_class_ids = sorted(class_ids)
    unexpected = [
        class_id
        for class_id in observed_class_ids
        if class_id not in expected_class_ids
    ]
    if unexpected:
        raise ValueError(
            "Label class IDs exceed the class-name mapping: "
            f"{unexpected}; class names define IDs {expected_class_ids}."
        )

    return names


def split_pairs(pairs, val_ratio, test_ratio, strategy, seed):
    selected_pairs = list(pairs)
    if strategy == "random":
        random.Random(seed).shuffle(selected_pairs)

    total = len(selected_pairs)
    test_count = round(total * test_ratio)
    val_count = round(total * val_ratio)
    train_count = total - val_count - test_count

    if train_count < 1:
        raise ValueError("The selected ratios leave no training images.")
    if val_ratio > 0.0 and val_count < 1:
        raise ValueError(
            "The dataset is too small to create the requested validation split."
        )
    if test_ratio > 0.0 and test_count < 1:
        raise ValueError(
            "The dataset is too small to create the requested test split."
        )

    splits = {
        "train": selected_pairs[:train_count],
        "val": selected_pairs[train_count : train_count + val_count],
    }
    if test_count:
        splits["test"] = selected_pairs[train_count + val_count :]
    return splits


def prepare_output_dir(output_root, dataset_name, overwrite):
    output_root = output_root.expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    dataset_dir = output_root / clean_name(dataset_name)

    if dataset_dir.parent != output_root:
        raise ValueError("Output dataset must remain inside --output-root.")

    if dataset_dir.exists():
        if not overwrite:
            raise FileExistsError(
                f"Output directory already exists: {dataset_dir}\n"
                "Use --overwrite or choose another name with --name."
            )
        shutil.rmtree(dataset_dir)

    dataset_dir.mkdir()
    return dataset_dir


def copy_split(dataset_dir, split_name, pairs):
    image_output = dataset_dir / "images" / split_name
    label_output = dataset_dir / "labels" / split_name
    image_output.mkdir(parents=True)
    label_output.mkdir(parents=True)

    for image_path, label_path in pairs:
        shutil.copy2(image_path, image_output / image_path.name)
        target_label = label_output / f"{image_path.stem}.txt"
        if label_path.is_file():
            shutil.copy2(label_path, target_label)
        else:
            target_label.write_text("", encoding="utf-8")


def write_dataset_metadata(dataset_dir, splits, names):
    yaml_lines = [
        "train: images/train",
        "val: images/val",
    ]
    if "test" in splits:
        yaml_lines.append("test: images/test")

    yaml_lines.extend(
        [
            f"nc: {len(names)}",
            "names:",
            *[
                f"  {class_id}: {json.dumps(class_name)}"
                for class_id, class_name in enumerate(names)
            ],
        ]
    )

    yaml_path = dataset_dir / "data.yaml"
    yaml_path.write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")
    (dataset_dir / "classes.txt").write_text(
        "\n".join(names) + "\n",
        encoding="utf-8",
    )
    return yaml_path


def convert_dataset(args):
    validate_ratios(args.val, args.test)

    source_dir = args.source.expanduser().resolve()
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Source run does not exist: {source_dir}")

    pairs, missing_labels = find_image_label_pairs(source_dir)
    if missing_labels and not args.allow_missing_labels:
        examples = ", ".join(missing_labels[:5])
        raise ValueError(
            f"{len(missing_labels)} images have no label file. "
            f"Examples: {examples}. Use --allow-missing-labels only when "
            "these images are intentionally background-only."
        )

    class_ids, label_errors = validate_labels(pairs)
    if label_errors:
        examples = "\n".join(f"  {error}" for error in label_errors[:10])
        raise ValueError(
            f"Found {len(label_errors)} invalid label lines:\n{examples}"
        )

    names = read_class_names(source_dir, class_ids, args.names)
    splits = split_pairs(
        pairs,
        args.val,
        args.test,
        args.split_strategy,
        args.seed,
    )
    dataset_dir = prepare_output_dir(
        args.output_root,
        args.name or source_dir.name,
        args.overwrite,
    )

    for split_name, split_items in splits.items():
        copy_split(dataset_dir, split_name, split_items)

    yaml_path = write_dataset_metadata(dataset_dir, splits, names)
    return yaml_path, splits, missing_labels


def main():
    args = parse_args()
    yaml_path, splits, missing_labels = convert_dataset(args)

    print(f"Dataset written to: {yaml_path.parent}")
    print(f"YOLO data.yaml: {yaml_path}")
    for split_name, split_items in splits.items():
        print(f"{split_name}: {len(split_items)} images")
    if missing_labels:
        print(
            f"Background images created from missing labels: "
            f"{len(missing_labels)}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
