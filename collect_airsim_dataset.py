"""
Manual drone flight with segmentation-based YOLO dataset gathering.

The RGB callback saves the RGB image and creates labels from the latest
segmentation frame. Drone movement is manual.

Target objects are normally read from dataset_targets.csv. Each row needs
only an Unreal object name and a class name. Targets can also be supplied
without editing files:

    python collect_airsim_dataset.py --target "Exact_Unreal_Object_Name" class_0
"""

import argparse
import asyncio
import csv
import ctypes
import math
import re
import threading
import time
from contextlib import suppress
from pathlib import Path

import cv2
import numpy as np

from projectairsim import ProjectAirSimClient, Drone, World
from projectairsim.drone import YawControlMode
from projectairsim.image_utils import ImageDisplay, segmentation_id_to_color
from projectairsim.utils import projectairsim_log


# ------------------------------------------------------------------------------
# Manual control tuning
# ------------------------------------------------------------------------------

FORWARD_SPEED_MPS = 4.0
RIGHT_SPEED_MPS = 3.0
YAW_RATE_DEG_S = 20.0
VERTICAL_SPEED_MPS = 1.0
BOOST_MULTIPLIER = 2.0
COMMAND_FPS = 20.0
ALTITUDE_NED_M = -10.0  # Initial climb target. Negative NED Z is up.

# Smooth ramping for W/S and Left/Right arrow movement
FORWARD_ACCEL_MPS2 = 1.8
FORWARD_BRAKE_MPS2 = 2.8
RIGHT_ACCEL_MPS2 = 1.5
RIGHT_BRAKE_MPS2 = 2.5


# ------------------------------------------------------------------------------
# Dataset settings
# ------------------------------------------------------------------------------

CAPTURE_IMAGES = True
SAVE_EVERY_N_FRAMES = 10
SAVE_DEBUG_OVERLAY = True
SCENE_CONFIG = "scene_basic_drone.jsonc"
DEFAULT_SIM_CONFIG_DIR = Path(__file__).with_name("sim_config")
DRONE_NAME = "Drone1"

DEFAULT_TARGETS_FILE = Path(__file__).with_name("dataset_targets.csv")
DEFAULT_SEGMENTATION_ID_START = 10

DEBUG_CLASS_COLORS = [
    (255, 0, 0),
    (0, 255, 0),
    (0, 165, 255),
    (255, 0, 255),
    (255, 255, 0),
    (0, 255, 255),
]


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Manually fly a Project AirSim drone and generate a YOLO dataset."
        )
    )
    parser.add_argument(
        "--targets-file",
        type=Path,
        default=DEFAULT_TARGETS_FILE,
        help=(
            "CSV containing object_name,class_name columns. "
            f"Default: {DEFAULT_TARGETS_FILE.name}"
        ),
    )
    parser.add_argument(
        "--target",
        action="append",
        nargs=2,
        metavar=("OBJECT_NAME", "CLASS_NAME"),
        help=(
            "Target object and class. Repeat --target for multiple objects. "
            "When provided, these entries replace --targets-file."
        ),
    )
    parser.add_argument(
        "--segmentation-id-start",
        type=int,
        default=DEFAULT_SEGMENTATION_ID_START,
        help=(
            "First automatically assigned segmentation ID. "
            f"Default: {DEFAULT_SEGMENTATION_ID_START}"
        ),
    )
    parser.add_argument(
        "--sim-config-dir",
        type=Path,
        default=DEFAULT_SIM_CONFIG_DIR,
        help=(
            "Directory containing Project AirSim JSONC configs. Default: "
            "sim_config beside this script."
        ),
    )
    parser.add_argument(
        "--scene-config",
        default=SCENE_CONFIG,
        help=(
            "Project AirSim scene config filename under sim_config/. "
            f"Default: {SCENE_CONFIG}"
        ),
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print per-frame bounding-box and label details.",
    )
    return parser.parse_args()


def read_target_rows(targets_file):
    """Read object_name and class_name values from a CSV file."""
    targets_file = targets_file.expanduser()
    if not targets_file.is_file():
        raise FileNotFoundError(
            f"Target CSV not found: {targets_file}\n"
            "Create it with columns object_name,class_name or use --target."
        )

    with targets_file.open(newline="", encoding="utf-8-sig") as csv_file:
        reader = csv.DictReader(csv_file)
        required_columns = {"object_name", "class_name"}
        available_columns = set(reader.fieldnames or [])
        missing_columns = required_columns - available_columns
        if missing_columns:
            missing = ", ".join(sorted(missing_columns))
            raise ValueError(
                f"Target CSV is missing required column(s): {missing}"
            )

        rows = [
            (
                row.get("object_name") or "",
                row.get("class_name") or "",
            )
            for row in reader
            if (row.get("object_name") or "").strip()
            or (row.get("class_name") or "").strip()
        ]

    if not rows:
        raise ValueError(f"Target CSV contains no targets: {targets_file}")

    return rows


def build_target_objects(target_rows, segmentation_id_start):
    """Assign YOLO class IDs and segmentation IDs to simple target rows."""
    if not 0 <= segmentation_id_start <= 255:
        raise ValueError("--segmentation-id-start must be from 0 to 255.")

    normalized_rows = []
    canonical_class_names = {}
    for raw_object_name, raw_class_name in target_rows:
        object_name = str(raw_object_name).strip()
        class_name = str(raw_class_name).strip()
        if not object_name or not class_name:
            raise ValueError(
                "Every target must have both an object_name and class_name."
            )
        class_key = class_name.casefold()
        canonical_class_names.setdefault(class_key, class_name)
        normalized_rows.append((object_name, class_key))

    numbered_classes = {
        class_key: re.fullmatch(r"class_(\d+)", class_name)
        for class_key, class_name in canonical_class_names.items()
    }
    if all(numbered_classes.values()):
        class_ids_by_name = {
            class_key: int(match.group(1))
            for class_key, match in numbered_classes.items()
        }
        found_ids = sorted(class_ids_by_name.values())
        expected_ids = list(range(len(found_ids)))
        if found_ids != expected_ids:
            raise ValueError(
                "Numbered class names must start at class_0 with no gaps. "
                f"Found IDs {found_ids}; expected {expected_ids}."
            )
    else:
        class_ids_by_name = {
            class_key: class_id
            for class_id, class_key in enumerate(canonical_class_names)
        }

    targets = []

    for target_index, (object_name, class_key) in enumerate(normalized_rows):
        class_name = canonical_class_names[class_key]

        segmentation_id = segmentation_id_start + target_index
        if segmentation_id > 255:
            raise ValueError(
                "Too many targets for the selected segmentation ID start. "
                "The highest segmentation ID must not exceed 255."
            )

        targets.append(
            {
                "object_name": object_name,
                "class_id": class_ids_by_name[class_key],
                "class_name": class_name,
                "segmentation_id": segmentation_id,
            }
        )

    return targets


def target_objects_from_args(args):
    """Load command-line targets or fall back to the target CSV."""
    target_rows = args.target or read_target_rows(args.targets_file)
    return build_target_objects(
        target_rows,
        args.segmentation_id_start,
    )


def prepare_target_objects(targets):
    """Validate target input and build lookup dictionaries."""
    if not isinstance(targets, (list, tuple)) or not targets:
        raise ValueError("At least one target object is required.")

    required_fields = {
        "object_name",
        "class_id",
        "class_name",
        "segmentation_id",
    }
    target_object_classes = {}
    target_segmentation_ids = {}
    target_class_names = {}
    used_segmentation_ids = set()

    for target_index, target in enumerate(targets, start=1):
        if not isinstance(target, dict):
            raise TypeError(
                f"Target entry {target_index} must be a dictionary."
            )

        missing_fields = required_fields - target.keys()
        if missing_fields:
            missing = ", ".join(sorted(missing_fields))
            raise ValueError(
                f"Target entry {target_index} is missing: {missing}"
            )

        object_name = str(target["object_name"]).strip()
        class_name = str(target["class_name"]).strip()
        class_id = target["class_id"]
        segmentation_id = target["segmentation_id"]

        if not object_name:
            raise ValueError(
                f"Target entry {target_index} has an empty object_name."
            )
        if not class_name:
            raise ValueError(
                f"Target entry {target_index} has an empty class_name."
            )
        if isinstance(class_id, bool) or not isinstance(class_id, int) or class_id < 0:
            raise ValueError(
                f"Target entry {target_index} class_id must be "
                "a non-negative integer."
            )
        if (
            isinstance(segmentation_id, bool)
            or not isinstance(segmentation_id, int)
            or not 0 <= segmentation_id <= 255
        ):
            raise ValueError(
                f"Target entry {target_index} segmentation_id must be "
                "an integer from 0 to 255."
            )
        if object_name in target_object_classes:
            raise ValueError(f"Duplicate target object_name: {object_name}")
        if segmentation_id in used_segmentation_ids:
            raise ValueError(
                f"Duplicate target segmentation_id: {segmentation_id}"
            )
        if (
            class_id in target_class_names
            and target_class_names[class_id] != class_name
        ):
            raise ValueError(
                f"class_id {class_id} uses both "
                f"'{target_class_names[class_id]}' and '{class_name}'."
            )

        target_object_classes[object_name] = class_id
        target_segmentation_ids[object_name] = segmentation_id
        target_class_names[class_id] = class_name
        used_segmentation_ids.add(segmentation_id)

    class_ids = sorted(target_class_names)
    expected_class_ids = list(range(len(class_ids)))
    if class_ids != expected_class_ids:
        raise ValueError(
            "YOLO class IDs must start at 0 with no gaps. "
            f"Found {class_ids}; expected {expected_class_ids}."
        )

    return (
        target_object_classes,
        target_segmentation_ids,
        target_class_names,
    )


# ------------------------------------------------------------------------------
# Windows global keyboard input
# ------------------------------------------------------------------------------

USER32 = getattr(ctypes, "windll", None)
USER32 = None if USER32 is None else USER32.user32

VK_ESCAPE = 0x1B
VK_SPACE = 0x20
VK_SHIFT = 0x10
VK_CONTROL = 0x11
VK_LEFT = 0x25
VK_RIGHT = 0x27


def is_key_down(virtual_key):
    if USER32 is None:
        return False
    return bool(USER32.GetAsyncKeyState(virtual_key) & 0x8000)


def command_from_global_keys():
    """Read keyboard state even when the Unreal Engine window is focused."""
    if USER32 is None:
        return None

    forward_speed = 0.0
    right_speed = 0.0
    down_speed = 0.0
    yaw_rate = 0.0
    speed_multiplier = BOOST_MULTIPLIER if is_key_down(VK_SHIFT) else 1.0

    if is_key_down(ord("Q")) or is_key_down(VK_ESCAPE):
        return forward_speed, right_speed, down_speed, yaw_rate, True

    if is_key_down(ord("W")):
        forward_speed += FORWARD_SPEED_MPS * speed_multiplier
    if is_key_down(ord("S")):
        forward_speed -= FORWARD_SPEED_MPS * speed_multiplier

    if is_key_down(VK_LEFT):
        right_speed -= RIGHT_SPEED_MPS * speed_multiplier
    if is_key_down(VK_RIGHT):
        right_speed += RIGHT_SPEED_MPS * speed_multiplier

    if is_key_down(VK_SPACE):
        down_speed -= VERTICAL_SPEED_MPS * speed_multiplier
    if is_key_down(VK_CONTROL):
        down_speed += VERTICAL_SPEED_MPS * speed_multiplier

    if is_key_down(ord("A")):
        yaw_rate -= math.radians(YAW_RATE_DEG_S * speed_multiplier)
    if is_key_down(ord("D")):
        yaw_rate += math.radians(YAW_RATE_DEG_S * speed_multiplier)

    return forward_speed, right_speed, down_speed, yaw_rate, False


def command_from_cv_key(key):
    """OpenCV fallback. Best with one held key at a time."""
    forward_speed = 0.0
    right_speed = 0.0
    down_speed = 0.0
    yaw_rate = 0.0

    if key == -1:
        return forward_speed, right_speed, down_speed, yaw_rate, False

    key_byte = key & 0xFF
    if key_byte == 27 or key_byte in (ord("q"), ord("Q")):
        return forward_speed, right_speed, down_speed, yaw_rate, True

    if key_byte in (ord("w"), ord("W")):
        forward_speed = FORWARD_SPEED_MPS
    elif key_byte in (ord("s"), ord("S")):
        forward_speed = -FORWARD_SPEED_MPS
    elif key in (2424832, 65361):
        right_speed = -RIGHT_SPEED_MPS
    elif key in (2555904, 65363):
        right_speed = RIGHT_SPEED_MPS
    elif key_byte == ord(" "):
        down_speed = -VERTICAL_SPEED_MPS
    elif key in (17, 2621440, 65507, 65508):
        down_speed = VERTICAL_SPEED_MPS
    elif key_byte in (ord("a"), ord("A")):
        yaw_rate = -math.radians(YAW_RATE_DEG_S)
    elif key_byte in (ord("d"), ord("D")):
        yaw_rate = math.radians(YAW_RATE_DEG_S)

    return forward_speed, right_speed, down_speed, yaw_rate, False

def ramp_toward(current, target, rate, dt):
    """Move current value toward target by rate per second."""
    if current < target:
        return min(target, current + rate * dt)
    if current > target:
        return max(target, current - rate * dt)
    return current

async def manual_control_loop(drone, stop_event):
    period = 1.0 / COMMAND_FPS
    command_duration = max(0.05, period * 2.0)

    last_cv_key = -1
    last_cv_key_time = 0.0
    cv_key_hold_sec = 0.25

    current_forward_speed = 0.0
    current_right_speed = 0.0
    last_loop_time = time.perf_counter()

    initial_climb_end_time = None
    if ALTITUDE_NED_M is not None:
        initial_climb_duration = abs(ALTITUDE_NED_M) / max(VERTICAL_SPEED_MPS, 0.1)
        initial_climb_end_time = time.perf_counter() + initial_climb_duration

    print("\nManual controls:")
    print("  W/S = smooth forward/backward")
    print("  Left/Right arrows = smooth strafe sideways")
    print("  A/D = yaw left/right")
    print("  Space = climb")
    print("  Ctrl = descend")
    print("  Shift = boost speed")
    print("  Q or Esc = land and exit")

    if USER32 is not None:
        print("Using Windows keyboard input. The Unreal Engine window can stay focused.")
    else:
        print("Using OpenCV keyboard input. Click an OpenCV image window first.")

    while not stop_event.is_set():
        loop_start = time.perf_counter()
        dt = max(0.0, loop_start - last_loop_time)
        last_loop_time = loop_start

        cv_key = cv2.waitKeyEx(1)

        command = command_from_global_keys()
        if command is None:
            if cv_key != -1:
                last_cv_key = cv_key
                last_cv_key_time = time.perf_counter()

            if time.perf_counter() - last_cv_key_time > cv_key_hold_sec:
                last_cv_key = -1

            command = command_from_cv_key(last_cv_key)

        target_forward_speed, target_right_speed, down_speed, yaw_rate, should_exit = command

        if should_exit:
            stop_event.set()
            break

        # Initial climb still works, unless the user manually climbs/descends.
        if (
            initial_climb_end_time is not None
            and time.perf_counter() < initial_climb_end_time
            and down_speed == 0.0
        ):
            down_speed = -VERTICAL_SPEED_MPS
        elif initial_climb_end_time is not None:
            initial_climb_end_time = None

        # Use faster braking when releasing keys or reversing direction.
        forward_rate = (
            FORWARD_BRAKE_MPS2
            if target_forward_speed == 0.0
            or target_forward_speed * current_forward_speed < 0.0
            else FORWARD_ACCEL_MPS2
        )

        right_rate = (
            RIGHT_BRAKE_MPS2
            if target_right_speed == 0.0
            or target_right_speed * current_right_speed < 0.0
            else RIGHT_ACCEL_MPS2
        )

        current_forward_speed = ramp_toward(
            current_forward_speed,
            target_forward_speed,
            forward_rate,
            dt,
        )

        current_right_speed = ramp_toward(
            current_right_speed,
            target_right_speed,
            right_rate,
            dt,
        )

        await drone.move_by_velocity_body_frame_async(
            v_forward=current_forward_speed,
            v_right=current_right_speed,
            v_down=down_speed,
            duration=command_duration,
            yaw_control_mode=YawControlMode.MaxDegreeOfFreedom,
            yaw_is_rate=True,
            yaw=yaw_rate,
        )

        elapsed = time.perf_counter() - loop_start
        if elapsed < period:
            await asyncio.sleep(period - elapsed)
        else:
            await asyncio.sleep(0)


async def stop_drone_motion(drone):
    with suppress(Exception):
        await drone.move_by_velocity_body_frame_async(
            v_forward=0.0,
            v_right=0.0,
            v_down=0.0,
            duration=max(0.1, 2.0 / COMMAND_FPS),
            yaw_control_mode=YawControlMode.MaxDegreeOfFreedom,
            yaw_is_rate=True,
            yaw=0.0,
        )


# ------------------------------------------------------------------------------
# Dataset helper functions
# ------------------------------------------------------------------------------

def skip_unsupported_ned_trajectory_import():
    """Work around World initialization when trajectory import is unavailable."""
    def import_ned_trajectory_not_used(self, *args, **kwargs):
        return True

    World.import_ned_trajectory = import_ned_trajectory_not_used


def camera_message_to_bgr_image(image_msg):
    image_width = image_msg["width"]
    image_height = image_msg["height"]
    image_array = np.frombuffer(image_msg["data"], dtype=np.uint8)
    return image_array.reshape((image_height, image_width, 3))


def copy_image_message(image_msg):
    if image_msg is None:
        return None

    copied = dict(image_msg)
    copied["data"] = bytes(image_msg["data"])
    return copied


def segmentation_color_candidates(segmentation_id):
    color = segmentation_id_to_color(segmentation_id)
    return [
        np.array([color.r, color.g, color.b], dtype=np.uint8),
        np.array([color.b, color.g, color.r], dtype=np.uint8),
    ]


def find_segmentation_bbox(
    seg_img,
    color_candidates,
    x_min,
    y_min,
    x_max,
    y_max,
    min_width,
    min_height,
    min_pixels,
):
    image_height, image_width = seg_img.shape[:2]
    crop_x_min = max(0, int(round(x_min)))
    crop_y_min = max(0, int(round(y_min)))
    crop_x_max = min(image_width, int(round(x_max)))
    crop_y_max = min(image_height, int(round(y_max)))

    if crop_x_max <= crop_x_min or crop_y_max <= crop_y_min:
        return None

    crop = seg_img[crop_y_min:crop_y_max, crop_x_min:crop_x_max]
    mask = np.zeros(crop.shape[:2], dtype=bool)
    for color in color_candidates:
        mask |= np.all(crop == color, axis=2)

    if int(mask.sum()) < min_pixels:
        return None

    ys, xs = np.where(mask)
    refined_x_min = crop_x_min + int(xs.min())
    refined_y_min = crop_y_min + int(ys.min())
    refined_x_max = crop_x_min + int(xs.max()) + 1
    refined_y_max = crop_y_min + int(ys.max()) + 1

    if (
        refined_x_max - refined_x_min < min_width
        or refined_y_max - refined_y_min < min_height
    ):
        return None

    return refined_x_min, refined_y_min, refined_x_max, refined_y_max


def make_run_dirs():
    output_dir = Path(__file__).parent / "yolo_test"
    run_idx = 1
    while (output_dir / f"run_{run_idx:03d}").exists():
        run_idx += 1

    run_dir = output_dir / f"run_{run_idx:03d}"
    image_dir = run_dir / "images"
    label_dir = run_dir / "labels"
    debug_overlay_dir = run_dir / "debug_overlay"

    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    if SAVE_DEBUG_OVERLAY:
        debug_overlay_dir.mkdir(parents=True, exist_ok=True)

    return run_dir, image_dir, label_dir, debug_overlay_dir


def write_class_names(run_dir, target_class_names):
    """Write one YOLO class name per line in class-ID order."""
    classes_path = run_dir / "classes.txt"
    class_names = [
        target_class_names[class_id]
        for class_id in range(len(target_class_names))
    ]
    classes_path.write_text("\n".join(class_names) + "\n", encoding="utf-8")
    return classes_path


def segmentation_mask_to_bbox(
    seg_img,
    color_candidates,
    min_width,
    min_height,
    min_pixels,
):
    image_height, image_width = seg_img.shape[:2]
    return find_segmentation_bbox(
        seg_img,
        color_candidates,
        0,
        0,
        image_width,
        image_height,
        min_width,
        min_height,
        min_pixels,
    )


def segmentation_to_yolo_labels(
    seg_img,
    target_object_classes,
    target_segmentation_colors_by_object,
    min_width,
    min_height,
    min_pixels,
    verbose=False,
):
    image_height, image_width = seg_img.shape[:2]
    label_lines = []
    boxes = []

    for target_object_id, color_candidates in target_segmentation_colors_by_object.items():
        target_class_id = target_object_classes[target_object_id]
        bbox = segmentation_mask_to_bbox(
            seg_img,
            color_candidates,
            min_width,
            min_height,
            min_pixels,
        )
        if verbose:
            print(
                f"checking {target_object_id} "
                f"class={target_class_id} bbox={bbox}"
            )
        if bbox is None:
            continue

        x_min, y_min, x_max, y_max = bbox
        box_width = x_max - x_min
        box_height = y_max - y_min

        x_center = ((x_min + x_max) / 2) / image_width
        y_center = ((y_min + y_max) / 2) / image_height
        width = box_width / image_width
        height = box_height / image_height

        label_lines.append(
            f"{target_class_id} {x_center:.6f} {y_center:.6f} "
            f"{width:.6f} {height:.6f}"
        )
        boxes.append((target_class_id, x_center, y_center, width, height))

    return label_lines, boxes


def draw_debug_overlay(rgb_img, boxes, target_class_names):
    overlay = rgb_img.copy()
    image_height, image_width = overlay.shape[:2]

    for target_class_id, x_center, y_center, width, height in boxes:
        x_min = int(round((x_center - width / 2) * image_width))
        y_min = int(round((y_center - height / 2) * image_height))
        x_max = int(round((x_center + width / 2) * image_width))
        y_max = int(round((y_center + height / 2) * image_height))

        x_min = max(0, min(image_width - 1, x_min))
        y_min = max(0, min(image_height - 1, y_min))
        x_max = max(0, min(image_width - 1, x_max))
        y_max = max(0, min(image_height - 1, y_max))

        color = DEBUG_CLASS_COLORS[target_class_id % len(DEBUG_CLASS_COLORS)]
        cv2.rectangle(overlay, (x_min, y_min), (x_max, y_max), color, 2)
        label = target_class_names.get(
            target_class_id,
            f"class_{target_class_id}",
        )
        text_y = max(15, y_min - 6)
        cv2.putText(
            overlay,
            label,
            (x_min, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )

    return overlay


def save_rgb_and_labels(
    frame_name,
    rgb,
    seg,
    image_dir,
    label_dir,
    debug_overlay_dir,
    target_object_classes,
    target_segmentation_colors_by_object,
    target_class_names,
    min_width,
    min_height,
    min_pixels,
    verbose=False,
):
    rgb_img = camera_message_to_bgr_image(rgb)
    image_path = image_dir / f"{frame_name}.jpg"
    label_path = label_dir / f"{frame_name}.txt"
    debug_overlay_path = debug_overlay_dir / f"{frame_name}.jpg"

    cv2.imwrite(str(image_path), rgb_img)

    label_lines = []
    boxes = []
    if verbose:
        print(f"seg available={seg is not None}")

    if seg is None:
        print("No segmentation frame available")
    else:
        seg_img = camera_message_to_bgr_image(seg)

        if seg_img.shape[:2] != rgb_img.shape[:2]:
            print(
                "Resizing segmentation frame from "
                f"{seg_img.shape[1]}x{seg_img.shape[0]} to "
                f"{rgb_img.shape[1]}x{rgb_img.shape[0]}"
            )
            seg_img = cv2.resize(
                seg_img,
                (rgb_img.shape[1], rgb_img.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )

        label_lines, boxes = segmentation_to_yolo_labels(
            seg_img,
            target_object_classes,
            target_segmentation_colors_by_object,
            min_width,
            min_height,
            min_pixels,
            verbose,
        )

    label_content = "\n".join(label_lines)
    if label_content:
        label_path.write_text(label_content + "\n", encoding="utf-8")
    else:
        label_path.write_text("", encoding="utf-8")

    if SAVE_DEBUG_OVERLAY:
        debug_overlay = draw_debug_overlay(
            rgb_img,
            boxes,
            target_class_names,
        )
        cv2.imwrite(str(debug_overlay_path), debug_overlay)

    if verbose:
        print(f"Saved image: {image_path}")
        print(f"Saved label: {label_path}")
        if SAVE_DEBUG_OVERLAY:
            print(f"Saved debug overlay: {debug_overlay_path}")
        print(f"Label content: {label_content if label_content else '<empty>'}")


async def main(
    target_objects,
    sim_config_dir,
    scene_config,
    verbose=False,
):
    (
        target_object_classes,
        target_segmentation_ids,
        target_class_names,
    ) = prepare_target_objects(target_objects)

    print("Configured dataset targets:")
    for target in target_objects:
        print(
            f"  class {target['class_id']} ({target['class_name']}): "
            f"{target['object_name']} "
            f"[segmentation ID {target['segmentation_id']}]"
        )

    client = ProjectAirSimClient()
    image_display = ImageDisplay()
    drone = None
    armed = False
    api_control_enabled = False
    control_task = None
    stop_event = asyncio.Event()

    try:
        client.connect()

        skip_unsupported_ned_trajectory_import()

        world = World(
            client,
            scene_config,
            delay_after_load_sec=2,
            sim_config_path=str(sim_config_dir.expanduser().resolve()),
        )

        target_segmentation_colors_by_object = {}
        for target_object_id, segmentation_id in target_segmentation_ids.items():
            segmentation_set = world.set_segmentation_id_by_name(
                target_object_id,
                segmentation_id,
                False,
                True,
            )
            if not segmentation_set:
                raise ValueError(
                    f"Project AirSim could not find target object: "
                    f"{target_object_id}. Check dataset_targets.csv and the "
                    "active Unreal scene."
                )
            target_segmentation_colors_by_object[target_object_id] = (
                segmentation_color_candidates(segmentation_id)
            )
            print(
                f"Segmentation ID {segmentation_id} set for "
                f"{target_object_id}: {segmentation_set}"
            )

        drone = Drone(client, world, DRONE_NAME)

        chase_cam_window = "ChaseCam"
        image_display.add_chase_cam(chase_cam_window)
        client.subscribe(
            drone.sensors["Chase"]["scene_camera"],
            lambda _, chase: image_display.receive(chase, chase_cam_window),
        )

        rgb_name = "RGB-Image"
        image_display.add_image(rgb_name, subwin_idx=0)
        collect_dataset = CAPTURE_IMAGES
        if collect_dataset:
            (
                run_dir,
                image_dir,
                label_dir,
                debug_overlay_dir,
            ) = make_run_dirs()
            classes_path = write_class_names(run_dir, target_class_names)
            print(f"Saving YOLO dataset to: {run_dir}")
            print(f"Saving YOLO class names to: {classes_path}")
        else:
            image_dir = None
            label_dir = None
            debug_overlay_dir = None
            print("Dataset collection disabled; images and labels will not be saved.")

        min_box_width_pixels = 2
        min_box_height_pixels = 2
        min_segmentation_pixels = 1
        received_rgb_count = 0
        latest_seg = None
        latest_seg_lock = threading.Lock()
        saved_count = 0

        def receive_segmentation(_, seg):
            nonlocal latest_seg
            with latest_seg_lock:
                latest_seg = seg

        def show_rgb_and_save_label(_, rgb):
            nonlocal received_rgb_count, saved_count

            image_display.receive(rgb, rgb_name)

            if not collect_dataset:
                return

            received_rgb_count += 1
            if received_rgb_count % SAVE_EVERY_N_FRAMES != 0:
                return

            with latest_seg_lock:
                seg = copy_image_message(latest_seg)

            saved_count += 1
            frame_name = f"frame_{saved_count:06d}"
            save_rgb_and_labels(
                frame_name,
                rgb,
                seg,
                image_dir,
                label_dir,
                debug_overlay_dir,
                target_object_classes,
                target_segmentation_colors_by_object,
                target_class_names,
                min_box_width_pixels,
                min_box_height_pixels,
                min_segmentation_pixels,
                verbose,
            )

        client.subscribe(
            drone.sensors["DownCamera"]["scene_camera"],
            show_rgb_and_save_label,
        )

        client.subscribe(
            drone.sensors["DownCamera"]["segmentation_camera"],
            receive_segmentation,
        )

        depth_name = "Depth-Image"
        image_display.add_image(depth_name, subwin_idx=2)
        client.subscribe(
            drone.sensors["DownCamera"]["depth_camera"],
            lambda _, depth: image_display.receive(depth, depth_name),
        )

        image_display.start()

        drone.enable_api_control()
        api_control_enabled = True
        drone.arm()
        armed = True

        projectairsim_log().info("takeoff_async: starting")
        takeoff_task = await drone.takeoff_async()
        await takeoff_task
        projectairsim_log().info("takeoff_async: completed")

        control_task = asyncio.create_task(manual_control_loop(drone, stop_event))
        await control_task

    except KeyboardInterrupt:
        print("Interrupted by user.")
    except Exception as err:
        projectairsim_log().error(f"Exception occurred: {err}", exc_info=True)
        raise
    finally:
        stop_event.set()

        if control_task is not None and not control_task.done():
            control_task.cancel()
            with suppress(asyncio.CancelledError):
                await control_task

        if drone is not None:
            await stop_drone_motion(drone)

            if armed:
                with suppress(Exception):
                    projectairsim_log().info("land_async: starting")
                    land_task = await drone.land_async()
                    await land_task
                    projectairsim_log().info("land_async: completed")
                with suppress(Exception):
                    drone.disarm()

            if api_control_enabled:
                with suppress(Exception):
                    drone.disable_api_control()

        with suppress(Exception):
            client.disconnect()
        with suppress(Exception):
            image_display.stop()
        with suppress(Exception):
            cv2.destroyAllWindows()

        print("Cleaned up Project AirSim connection and OpenCV windows.")


if __name__ == "__main__":
    parsed_args = parse_args()
    configured_targets = target_objects_from_args(parsed_args)
    asyncio.run(
        main(
            configured_targets,
            parsed_args.sim_config_dir,
            parsed_args.scene_config,
            parsed_args.verbose,
        )
    )
