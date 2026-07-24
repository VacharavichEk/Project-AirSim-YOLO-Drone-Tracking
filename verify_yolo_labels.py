"""Validate YOLO labels and optionally render preview images."""

import argparse
import math
from pathlib import Path

import cv2


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
BOX_COLOR = (139, 0, 0)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Validate labels in a collected YOLO run directory."
    )
    parser.add_argument(
        "run",
        nargs="?",
        type=Path,
        help=(
            "Run directory containing images/ and labels/. When omitted, "
            "the newest yolo_test/run_### beside this script is used."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Preview output directory. Default: <run>/preview",
    )
    parser.add_argument(
        "--no-preview",
        action="store_true",
        help="Validate labels without writing preview images.",
    )
    return parser.parse_args()


def get_run_number(run_dir):
    name = run_dir.name
    if not name.startswith("run_"):
        return None

    number_text = name[4:]
    if not number_text.isdigit():
        return None

    return int(number_text)


def find_newest_run(yolo_dir):
    run_dirs = []
    for item in yolo_dir.iterdir():
        if not item.is_dir():
            continue

        run_number = get_run_number(item)
        if run_number is not None:
            run_dirs.append((run_number, item))

    if not run_dirs:
        return None

    run_dirs.sort(key=lambda item: item[0])
    return run_dirs[-1][1]


def resolve_run_dir(run_argument):
    if run_argument is None:
        yolo_dir = Path(__file__).parent / "yolo_test"
        if not yolo_dir.is_dir():
            raise FileNotFoundError(f"No yolo_test folder found: {yolo_dir}")
        run_dir = find_newest_run(yolo_dir)
        if run_dir is None:
            raise FileNotFoundError(f"No run_### folders found in: {yolo_dir}")
        return run_dir

    run_path = run_argument.expanduser()
    if not run_path.is_dir():
        raise FileNotFoundError(f"Run path does not exist: {run_path}")

    if (run_path / "images").is_dir() and (run_path / "labels").is_dir():
        return run_path

    run_dir = find_newest_run(run_path)
    if run_dir is None:
        raise ValueError(
            f"Path is neither a run directory nor a folder containing "
            f"run_### directories: {run_path}"
        )
    return run_dir


def read_class_names(run_dir):
    classes_path = run_dir / "classes.txt"
    if not classes_path.is_file():
        return {}

    class_names = [
        line.strip()
        for line in classes_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return dict(enumerate(class_names))


def parse_label_line(raw_line, label_path, line_number, class_names):
    parts = raw_line.strip().split()
    location = f"{label_path}:{line_number}"

    if len(parts) != 5:
        return None, f"{location}: expected 5 fields, found {len(parts)}"

    try:
        class_id = int(parts[0])
    except ValueError:
        return None, f"{location}: class ID is not an integer"

    try:
        x_center, y_center, box_width, box_height = (
            float(value) for value in parts[1:]
        )
    except ValueError:
        return None, f"{location}: box coordinates are not numeric"

    coordinates = (x_center, y_center, box_width, box_height)
    if not all(math.isfinite(value) for value in coordinates):
        return None, f"{location}: box coordinates must be finite"
    if class_id < 0:
        return None, f"{location}: class ID must be non-negative"
    if class_names and class_id not in class_names:
        return None, (
            f"{location}: class ID {class_id} is absent from classes.txt"
        )
    if not all(0.0 <= value <= 1.0 for value in coordinates):
        return None, f"{location}: normalized coordinates must be from 0 to 1"
    if box_width <= 0.0 or box_height <= 0.0:
        return None, f"{location}: box width and height must be greater than 0"
    if (
        x_center - box_width / 2.0 < 0.0
        or x_center + box_width / 2.0 > 1.0
        or y_center - box_height / 2.0 < 0.0
        or y_center + box_height / 2.0 > 1.0
    ):
        return None, f"{location}: bounding box extends outside the image"

    return (class_id, x_center, y_center, box_width, box_height), None


def load_validated_boxes(label_path, class_names):
    boxes = []
    errors = []
    for line_number, raw_line in enumerate(
        label_path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        if not raw_line.strip():
            continue
        box, error = parse_label_line(
            raw_line,
            label_path,
            line_number,
            class_names,
        )
        if error is not None:
            errors.append(error)
        else:
            boxes.append(box)
    return boxes, errors


def draw_yolo_boxes(image, boxes, class_names):
    image_height, image_width = image.shape[:2]

    for class_id, x_center, y_center, box_width, box_height in boxes:
        x_center *= image_width
        y_center *= image_height
        box_width *= image_width
        box_height *= image_height

        x_min = int(round(x_center - box_width / 2))
        y_min = int(round(y_center - box_height / 2))
        x_max = int(round(x_center + box_width / 2))
        y_max = int(round(y_center + box_height / 2))

        x_min = max(0, min(image_width - 1, x_min))
        y_min = max(0, min(image_height - 1, y_min))
        x_max = max(0, min(image_width - 1, x_max))
        y_max = max(0, min(image_height - 1, y_max))

        cv2.rectangle(image, (x_min, y_min), (x_max, y_max), BOX_COLOR, 2)

        label = class_names.get(class_id, f"class_{class_id}")
        text_y = max(15, y_min - 6)
        cv2.putText(
            image,
            label,
            (x_min, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            BOX_COLOR,
            1,
            cv2.LINE_AA,
        )


def verify_run(run_dir, output_dir, write_previews):
    image_dir = run_dir / "images"
    label_dir = run_dir / "labels"
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Missing images directory: {image_dir}")
    if not label_dir.is_dir():
        raise FileNotFoundError(f"Missing labels directory: {label_dir}")

    class_names = read_class_names(run_dir)
    images = sorted(
        path
        for path in image_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not images:
        raise FileNotFoundError(f"No supported images found in: {image_dir}")

    if write_previews:
        output_dir.mkdir(parents=True, exist_ok=True)

    image_stems = {path.stem for path in images}
    label_paths = sorted(label_dir.glob("*.txt"))
    orphan_labels = [
        path.name for path in label_paths if path.stem not in image_stems
    ]
    missing_labels = []
    unreadable_images = []
    invalid_labels = []
    previews_saved = 0

    for image_path in images:
        label_path = label_dir / f"{image_path.stem}.txt"
        if not label_path.is_file():
            missing_labels.append(image_path.name)
            continue

        boxes, errors = load_validated_boxes(label_path, class_names)
        invalid_labels.extend(errors)

        image = cv2.imread(str(image_path))
        if image is None:
            unreadable_images.append(image_path.name)
            continue

        if not write_previews:
            continue

        draw_yolo_boxes(image, boxes, class_names)
        if not cv2.imwrite(str(output_dir / image_path.name), image):
            unreadable_images.append(
                f"{image_path.name} (preview write failed)"
            )
            continue
        previews_saved += 1

    print(f"Checked run folder: {run_dir}")
    print(f"Images found: {len(images)}")
    print(f"Labels found: {len(label_paths)}")
    print(f"Preview images saved: {previews_saved}")
    print(f"Missing labels: {len(missing_labels)}")
    print(f"Orphan labels: {len(orphan_labels)}")
    print(f"Invalid label lines: {len(invalid_labels)}")
    print(f"Unreadable images/write failures: {len(unreadable_images)}")

    for heading, entries in (
        ("Images missing labels", missing_labels),
        ("Labels missing images", orphan_labels),
        ("Invalid labels", invalid_labels),
        ("Unreadable images/write failures", unreadable_images),
    ):
        if entries:
            print(f"\n{heading}:")
            for entry in entries:
                print(f"  {entry}")

    return not (
        missing_labels
        or orphan_labels
        or invalid_labels
        or unreadable_images
    )


def main():
    args = parse_args()
    run_dir = resolve_run_dir(args.run)
    output_dir = args.output_dir or run_dir / "preview"
    is_valid = verify_run(
        run_dir,
        output_dir,
        write_previews=not args.no_preview,
    )
    return 0 if is_valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
