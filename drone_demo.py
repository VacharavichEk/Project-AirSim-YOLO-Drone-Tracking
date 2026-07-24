"""YOLO target following for Project AirSim.

The controller searches for a target, tracks it, accelerates into pursuit,
dives when the target box is large enough, and briefly holds position while
trying to reacquire a lost target.
"""

import argparse
import asyncio
import math
import os
import threading
import time
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from projectairsim import Drone, ProjectAirSimClient, World
from projectairsim.drone import YawControlMode

# -----------------------------------------------------------------------------
# AirSim Configuration
# -----------------------------------------------------------------------------

DEFAULT_SCENE_CONFIG = "scene_basic_drone.jsonc"
DEFAULT_SIM_CONFIG_DIR = Path(__file__).with_name("sim_config")
DRONE_NAME = "Drone1"
CAMERA_SENSOR = "DownCamera"
CAMERA_TOPIC = "scene_camera"
CAMERA_START_TIMEOUT_SEC = 10.0
CONTROL_FPS = 25.0
COMMAND_DURATION_SEC = 0.2

# -----------------------------------------------------------------------------
# Controller Settings
# -----------------------------------------------------------------------------

MODEL_PATH_ENV = os.getenv("YOLO_MODEL_PATH")
DEFAULT_MODEL_PATH = Path(MODEL_PATH_ENV).expanduser() if MODEL_PATH_ENV else None
DEFAULT_TARGET_CLASS_NAME = "class_1"
CONFIDENCE_THRESHOLD = 0.2
TRACKER_TYPE = "bytetrack.yaml"

FRAME_WIDTH = 640
FRAME_HEIGHT = 360
FRAME_CENTER_X = FRAME_WIDTH / 2.0

SEARCH = "SEARCH"
TRACK = "TRACK"
PURSUE = "PURSUE"
DIVE = "DIVE"
HOLD = "HOLD"

# MODE_CFG inputs:
# alt: target altitude in meters; HOLD captures its altitude when target is lost.
# spd: target forward speed in m/s.
# vert: (kp, kd, max_descent_mps, max_climb_mps) for altitude control.
# yaw / lat: (kp, kd) for horizontal PD control.
MODE_CFG = {
    SEARCH: {"alt": 16.0, "spd": 0.0, "vert": (0.8, 0.2, 3, 3)},
    TRACK: {"alt": 10.0, "spd": 7.0, "vert": (1, 0.3, 3, 3), "yaw": (70, 20), "lat": (10, 2)},
    PURSUE: {"alt": 5.0, "spd": 15.0, "vert": (8, 3, 3, 3), "yaw": (95.0, 35.0), "lat": (90, 3)},
    DIVE: {"alt": 2.0, "spd": 18.0, "vert": (8, 3, 3, 3), "yaw": (95.0, 35.0), "lat": (90, 3)},
    HOLD: {"alt": None, "spd": 7.0, "vert": (5, 2, 3, 3)},
}

SEARCH_YAW_RATE = 18.0  # deg/s
SMOOTHING_ALPHA = 0.8
VERTICAL_D_SMOOTHING_ALPHA = 0.5
MAX_FORWARD_ACCEL_MPS2 = 3

SAFE_ALT = 1.5 # meters

YAW_DEAD_ZONE_PX = 5.0
MAX_YAW_RATE_DEG_S = 300.0
LATERAL_DEAD_ZONE_PX = 2.0
MAX_RIGHT_SPEED_MPS = 50

TARGET_ACQUIRE_CONFIRM_FRAMES = 1
PURSUIT_LOCK_TIME_SEC = 1
DIVE_MIN_TRACK_TIME_SEC = 1
DIVE_AREA_RATIO = 0.006
DIVE_RELEASE_AREA_RATIO = 0.004
DIVE_CONFIRM_FRAMES = 2
REACQUIRE_DISTANCE_RATIO = 0.25
TARGET_LOST_CONFIRM_FRAMES = 9

FRAME_STALE_TIMEOUT_SEC = 0.3
POSE_STALE_TIMEOUT_SEC = 0.3
TARGET_OBSERVATION_TIMEOUT_SEC = 0.5

DISPLAY_WINDOW_NAME = "ProjectAirSim YOLO Follow"
DISPLAY_WINDOW_WIDTH = 640
DISPLAY_WINDOW_HEIGHT = 360


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run YOLO target tracking in Project AirSim."
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help=(
            "Path to compatible Ultralytics object-detection weights. "
            "Required unless YOLO_MODEL_PATH is set. Train weights with "
            "train_yolo.py or provide your own compatible model."
        ),
    )
    parser.add_argument(
        "--target-class",
        default=DEFAULT_TARGET_CLASS_NAME,
        help=f"YOLO class name to follow. Default: {DEFAULT_TARGET_CLASS_NAME}",
    )
    parser.add_argument(
        "--target-class-id",
        type=int,
        default=None,
        help=(
            "Optional fallback class ID when --target-class is absent from "
            "model metadata. No fallback is used by default."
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
        default=DEFAULT_SCENE_CONFIG,
        help=(
            "Project AirSim scene config filename under sim_config/. "
            f"Default: {DEFAULT_SCENE_CONFIG}"
        ),
    )
    return parser.parse_args()


# -----------------------------------------------------------------------------
# Controller State
# -----------------------------------------------------------------------------


@dataclass
class Detection:
    box: tuple
    confidence: float
    track_id: int | None = None


@dataclass
class TargetObservation:
    center_x: float | None = None
    center_y: float | None = None
    box: tuple | None = None
    confidence: float = 0.0
    track_id: int | None = None
    area_ratio: float = 0.0
    frame_timestamp: float = 0.0
    processed_timestamp: float = 0.0
    fallback_detection: Detection | None = None


@dataclass
class TargetState:
    observation: TargetObservation | None = None


@dataclass
class ModeState:
    mode: str = SEARCH
    entered_at: float = 0.0
    hold_alt: float = MODE_CFG[SEARCH]["alt"]
    selected_track_id: int | None = None
    locked_track_id: int | None = None
    reference_center: tuple[float, float] | None = None
    selected_started_at: float | None = None
    tracking_started_at: float | None = None
    acquired_frames: int = 0
    missing_frames: int = 0
    dive_acquire_frames: int = 0
    dive_release_frames: int = 0


@dataclass
class CommandState:
    mode: str = SEARCH
    forward_speed: float = 0.0  # m/s
    yaw_rate: float = SEARCH_YAW_RATE  # deg/s
    right_speed: float = 0.0  # m/s
    target_altitude: float = MODE_CFG[SEARCH]["alt"]
    altitude_command: float = MODE_CFG[SEARCH]["alt"]
    current_altitude: float | None = None
    horizontal_error: float = 0.0
    target_seen: bool = False
    selected_track_id: int | None = None
    locked_track_id: int | None = None
    reference_center: tuple[float, float] | None = None
    lock_time: float = 0.0
    missing_frames: int = 0
    area_ratio: float = 0.0


# -----------------------------------------------------------------------------
# Detection and Target Selection
# -----------------------------------------------------------------------------


def box_center(box):
    """Return the center of a box as (x, y)."""
    return (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0


def box_area_ratio(box):
    """Return bounding-box area as a fraction of the image area."""
    width = max(0.0, box[2] - box[0])
    height = max(0.0, box[3] - box[1])
    return width * height / float(FRAME_WIDTH * FRAME_HEIGHT)


def set_observation_target(observation, detection):
    """Copy a selected detection into an observation."""
    observation.center_x, observation.center_y = box_center(detection.box)
    observation.box = detection.box
    observation.confidence = detection.confidence
    observation.track_id = detection.track_id
    observation.area_ratio = box_area_ratio(detection.box)


def best_detection(detections):
    """Return the highest-confidence detection nearest the frame center."""
    if not detections:
        return None

    return max(
        detections,
        key=lambda detection: (
            detection.confidence,
            -math.dist(box_center(detection.box), (FRAME_CENTER_X, FRAME_HEIGHT / 2.0)),
        ),
    )


def detection_by_track_id(detections, track_id):
    if track_id is None:
        return None
    return next(
        (detection for detection in detections if detection.track_id == track_id),
        None,
    )


def nearest_detection(detections, reference_center):
    if not detections or reference_center is None:
        return None

    target = min(
        detections,
        key=lambda detection: math.dist(box_center(detection.box), reference_center),
    )
    max_distance = (
        REACQUIRE_DISTANCE_RATIO
        * math.hypot(FRAME_WIDTH, FRAME_HEIGHT)
    )
    if math.dist(box_center(target.box), reference_center) > max_distance:
        return None
    return target


def select_target(
    detections,
    selected_track_id,
    locked_track_id,
    reference_center,
    mode,
):
    """Select the same tracked target, with a nearest-box fallback."""
    if mode == DIVE:
        return (
            detection_by_track_id(detections, locked_track_id)
            or nearest_detection(detections, reference_center)
        )

    if mode == PURSUE:
        target = (
            detection_by_track_id(detections, selected_track_id)
            or nearest_detection(detections, reference_center)
        )
        if target is not None or selected_track_id is not None:
            return target

    if mode in (TRACK, HOLD):
        target = (
            detection_by_track_id(detections, selected_track_id)
            or nearest_detection(detections, reference_center)
        )
        if target is not None:
            return target

    return best_detection(detections)


def model_class_names(model):
    if isinstance(model.names, dict):
        return [(int(class_id), str(name)) for class_id, name in model.names.items()]
    return [(class_id, str(name)) for class_id, name in enumerate(model.names)]


def find_target_class_id(model, target_class_name, target_class_id_fallback):
    names = model_class_names(model)
    for class_id, class_name in names:
        if class_name == target_class_name:
            return class_id

    if (
        target_class_id_fallback is not None
        and target_class_id_fallback
        in {class_id for class_id, _ in names}
    ):
        print(
            f"Target class '{target_class_name}' was not found; "
            f"using class ID {target_class_id_fallback}."
        )
        return target_class_id_fallback

    available = ", ".join(f"{class_id}: {name}" for class_id, name in names)
    raise ValueError(
        f"Target class '{target_class_name}' was not found. "
        f"Available classes: {available or '<none>'}"
    )


def detections_from_result(result):
    """Convert a YOLO result into Detection objects."""
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return []

    coordinates = boxes.xyxy.detach().cpu().numpy()
    confidences = boxes.conf.detach().cpu().numpy()
    if boxes.id is None:
        track_ids = [None] * len(coordinates)
    else:
        track_ids = boxes.id.detach().cpu().numpy()

    detections = []
    for index, coordinate in enumerate(coordinates):
        box = tuple(float(value) for value in coordinate)
        if box[2] - box[0] <= 1.0 or box[3] - box[1] <= 1.0:
            continue

        if track_ids[index] is None:
            track_id = None
        else:
            track_id = int(track_ids[index])

        detections.append(
            Detection(
                box=box,
                confidence=float(confidences[index]),
                track_id=track_id,
            )
        )

    return detections


def track_frame(model, frame, target_class_id):
    """Run YOLO tracking on one frame."""
    result = model.track(
        source=frame,
        conf=CONFIDENCE_THRESHOLD,
        classes=[target_class_id],
        persist=True,
        tracker=TRACKER_TYPE,
        verbose=False,
    )[0]
    return result, detections_from_result(result)


# -----------------------------------------------------------------------------
# Math and Response Functions
# -----------------------------------------------------------------------------


def clamp(value, low, high):
    """Keep value between low and high."""
    return max(low, min(value, high))


def smooth(previous, target, alpha):
    """Move part of the remaining distance from previous toward target."""
    return previous + alpha * (target - previous)


def smooth_forward(previous, target, dt):
    """Smooth forward speed while limiting acceleration."""
    smoothed_speed = smooth(previous, target, SMOOTHING_ALPHA)
    if target <= previous:
        return smoothed_speed

    max_speed = previous + MAX_FORWARD_ACCEL_MPS2 * max(dt, 1.0 / CONTROL_FPS)
    return min(smoothed_speed, max_speed)


def normalized_horizontal_error(target_center_x, dead_zone_px):
    """Convert horizontal pixel offset into a normalized error."""
    error_px = target_center_x - FRAME_CENTER_X
    if abs(error_px) <= dead_zone_px:
        return 0.0
    return clamp(error_px / FRAME_CENTER_X, -1.0, 1.0)


def pd_response(error, previous_error, dt, kp, kd, max_output):
    """Calculate a limited PD response from current and previous error."""
    if previous_error is None or dt <= 0.0:
        error_rate = 0.0
    else:
        error_rate = (error - previous_error) / dt

    output = clamp(kp * error + kd * error_rate, -max_output, max_output)
    return error, error_rate, output


def yaw_response(target_center_x, previous_error, dt, kp, kd):
    """Convert horizontal target position into a yaw-rate command."""
    error = normalized_horizontal_error(target_center_x, YAW_DEAD_ZONE_PX)
    return pd_response(
        error,
        previous_error,
        dt,
        kp,
        kd,
        MAX_YAW_RATE_DEG_S,
    )


def lateral_response(target_center_x, previous_error, dt, kp, kd):
    """Convert horizontal target position into a right-velocity command."""
    error = normalized_horizontal_error(target_center_x, LATERAL_DEAD_ZONE_PX)
    return pd_response(
        error,
        previous_error,
        dt,
        kp,
        kd,
        MAX_RIGHT_SPEED_MPS,
    )


def altitude_response(current, target, previous_error, filtered_error_rate, dt, kp, kd, max_descent, max_climb):
    """Create an altitude command from measured altitude and descent momentum."""
    error = current - target
    if abs(error) <= 0.05:
        control_error = 0.0
        raw_error_rate = 0.0
        filtered_error_rate = 0.0
    else:
        control_error = error
        if previous_error is None or dt <= 0.0:
            raw_error_rate = 0.0
        else:
            raw_error_rate = clamp(
                (error - previous_error) / dt,
                -20.0,
                20.0,
            )
        filtered_error_rate = smooth(
            filtered_error_rate,
            raw_error_rate,
            VERTICAL_D_SMOOTHING_ALPHA,
        )

    vertical_rate = clamp(
        kp * control_error + kd * filtered_error_rate,
        -max_climb,
        max_descent,
    )
    next_altitude = current - vertical_rate * max(dt, 0.0)
    altitude_command = smooth(current, next_altitude, SMOOTHING_ALPHA)
    if vertical_rate < 0.0:
        climb_target = max(current, target) - vertical_rate
        altitude_command = smooth(current, climb_target, SMOOTHING_ALPHA)
    return clamp(altitude_command, target, MODE_CFG[SEARCH]["alt"]), error, filtered_error_rate


# -----------------------------------------------------------------------------
# Mode Transitions
# -----------------------------------------------------------------------------


def reset_target_lock(state, observation, now):
    state.selected_track_id = observation.track_id
    state.locked_track_id = None
    state.reference_center = (observation.center_x, observation.center_y)
    if observation.track_id is None:
        state.selected_started_at = None
    else:
        state.selected_started_at = now
    state.tracking_started_at = now
    state.missing_frames = 0
    state.dive_acquire_frames = 0
    state.dive_release_frames = 0


def update_target_identity(state, observation, now):
    state.reference_center = (observation.center_x, observation.center_y)
    if observation.track_id is not None:
        if observation.track_id != state.selected_track_id:
            state.selected_track_id = observation.track_id
            state.selected_started_at = now
        elif state.selected_started_at is None:
            state.selected_started_at = now

        if state.mode == DIVE:
            state.locked_track_id = observation.track_id


def enter_search(state, now):
    state.mode = SEARCH
    state.entered_at = now
    state.selected_track_id = None
    state.locked_track_id = None
    state.reference_center = None
    state.selected_started_at = None
    state.tracking_started_at = None
    state.acquired_frames = 0
    state.missing_frames = 0
    state.dive_acquire_frames = 0
    state.dive_release_frames = 0


def update_mode(state, observation, current_altitude, now):
    """Apply mode transitions for one newly processed detection frame."""
    target_seen = observation.center_x is not None

    if not target_seen:
        state.acquired_frames = 0
        state.dive_acquire_frames = 0
        state.dive_release_frames = 0

        if state.mode == SEARCH:
            state.missing_frames = 0
            return

        state.missing_frames += 1
        if state.missing_frames < TARGET_LOST_CONFIRM_FRAMES:
            return

        state.missing_frames = 0
        if state.mode == TRACK:
            state.mode = HOLD
            state.entered_at = now
            state.hold_alt = current_altitude
        elif state.mode == PURSUE:
            enter_search(state, now)
        elif state.mode == DIVE:
            if observation.fallback_detection is None:
                enter_search(state, now)
            else:
                set_observation_target(
                    observation,
                    observation.fallback_detection,
                )
                state.mode = TRACK
                state.entered_at = now
                reset_target_lock(state, observation, now)
        elif state.mode == HOLD:
            enter_search(state, now)
        return

    state.missing_frames = 0

    if state.mode == SEARCH:
        state.acquired_frames += 1
        if state.acquired_frames >= TARGET_ACQUIRE_CONFIRM_FRAMES:
            state.mode = TRACK
            state.entered_at = now
            reset_target_lock(state, observation, now)
        return

    if state.mode == HOLD:
        state.mode = TRACK
        state.entered_at = now
        state.acquired_frames = TARGET_ACQUIRE_CONFIRM_FRAMES
        reset_target_lock(state, observation, now)
        return

    update_target_identity(state, observation, now)

    if state.mode == DIVE:
        if observation.area_ratio < DIVE_RELEASE_AREA_RATIO:
            state.dive_release_frames += 1
        else:
            state.dive_release_frames = 0

        if state.dive_release_frames >= DIVE_CONFIRM_FRAMES:
            state.mode = PURSUE
            state.entered_at = now
            state.locked_track_id = None
            state.dive_acquire_frames = 0
            state.dive_release_frames = 0
        return

    if state.tracking_started_at is None:
        state.tracking_started_at = now

    if state.selected_started_at is None:
        target_lock_time = 0.0
    else:
        target_lock_time = now - state.selected_started_at

    if (
        state.mode == TRACK
        and state.selected_track_id is not None
        and target_lock_time >= PURSUIT_LOCK_TIME_SEC
    ):
        state.mode = PURSUE
        state.entered_at = now

    track_time = now - state.tracking_started_at
    if (
        state.mode in (TRACK, PURSUE)
        and track_time >= DIVE_MIN_TRACK_TIME_SEC
        and observation.area_ratio >= DIVE_AREA_RATIO
    ):
        state.dive_acquire_frames += 1
    else:
        state.dive_acquire_frames = 0

    if state.dive_acquire_frames >= DIVE_CONFIRM_FRAMES:
        state.mode = DIVE
        state.entered_at = now
        state.locked_track_id = observation.track_id
        state.dive_acquire_frames = 0
        state.dive_release_frames = 0


def target_altitude_for_mode(state):
    if state.mode == HOLD:
        return state.hold_alt
    return MODE_CFG[state.mode]["alt"]


def lock_time(state, now):
    if state.selected_started_at is None:
        return 0.0
    return max(0.0, now - state.selected_started_at)


# -----------------------------------------------------------------------------
# Tracking and Control Loops
# -----------------------------------------------------------------------------


def draw_overlay(
    frame,
    target,
    detections,
    command_state,
    inference_fps,
    yolo_loop_fps,
):
    """Draw detections and controller state using the yolofollow layout."""
    frame_center = (FRAME_WIDTH // 2, FRAME_HEIGHT // 2)
    cv2.circle(frame, frame_center, 4, (255, 255, 255), -1)

    for detection in detections:
        x1, y1, x2, y2 = detection.box
        cv2.rectangle(
            frame,
            (int(x1), int(y1)),
            (int(x2), int(y2)),
            (160, 160, 160),
            1,
        )

    if target is not None:
        x1, y1, x2, y2 = target.box
        target_x, target_y = box_center(target.box)
        target_center = (int(target_x), int(target_y))
        cv2.rectangle(
            frame,
            (int(x1), int(y1)),
            (int(x2), int(y2)),
            (0, 255, 0),
            2,
        )
        cv2.circle(frame, target_center, 4, (0, 255, 255), -1)
        cv2.line(frame, frame_center, target_center, (0, 255, 255), 1)

    if target is None:
        confidence = "-"
        track_id = "-"
    else:
        confidence = f"{target.confidence:.2f}"
        if target.track_id is None:
            track_id = "-"
        else:
            track_id = str(target.track_id)

    if command_state.selected_track_id is None:
        selected_id = "-"
    else:
        selected_id = str(command_state.selected_track_id)

    if command_state.locked_track_id is None:
        locked_id = "-"
    else:
        locked_id = str(command_state.locked_track_id)

    if command_state.current_altitude is None:
        current_altitude = 0.0
        altitude_error = 0.0
    else:
        current_altitude = command_state.current_altitude
        altitude_error = command_state.target_altitude - current_altitude

    lines = [
        (
            f"{command_state.mode} | fwd {command_state.forward_speed:.2f} "
            f"yaw {command_state.yaw_rate:+.1f}deg/s "
            f"right {command_state.right_speed:+.2f}"
        ),
        (
            f"alt {current_altitude:.2f}/{command_state.target_altitude:.1f}m "
            f"cmd {command_state.altitude_command:.2f}m"
        ),
        (
            f"err x {command_state.horizontal_error:+.0f}px "
            f"alt {altitude_error:+.2f}m"
        ),
        (
            f"conf {confidence} id {track_id} "
            f"selected {selected_id} locked {locked_id}"
        ),
        (
            f"lock {command_state.lock_time:.1f}s | area "
            f"{command_state.area_ratio:.4f}/{DIVE_AREA_RATIO:.4f}"
        ),
        f"fps yolo {inference_fps:.1f} loop {yolo_loop_fps:.1f}",
    ]

    for index, text in enumerate(lines):
        cv2.putText(
            frame,
            text,
            (5, 13 + index * 13),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.32,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )


async def send_follow_command(drone, command_state):
    await drone.move_by_velocity_body_frame_z_async(
        v_forward=float(command_state.forward_speed),
        v_right=float(command_state.right_speed),
        z=-float(command_state.altitude_command),
        duration=COMMAND_DURATION_SEC,
        yaw_control_mode=YawControlMode.MaxDegreeOfFreedom,
        yaw_is_rate=True,
        yaw=math.radians(float(command_state.yaw_rate)),
    )


async def control_command_loop(drone, command_state, pose_buffer, target_state):
    period = 1.0 / CONTROL_FPS
    state = ModeState(entered_at=time.monotonic())
    current_altitude = MODE_CFG[SEARCH]["alt"]
    previous_yaw_error = None
    previous_lateral_error = None
    last_observation_timestamp = 0.0
    last_target_frame_timestamp = 0.0
    previous_altitude_error = None
    filtered_altitude_error_rate = 0.0
    last_pose_timestamp = 0.0

    while True:
        loop_started = time.monotonic()
        previous_mode = state.mode

        pose, pose_timestamp = pose_buffer.snapshot()
        stale_pose = (
            pose is None
            or loop_started - pose_timestamp > POSE_STALE_TIMEOUT_SEC
        )
        new_pose = not stale_pose and pose_timestamp > last_pose_timestamp
        if new_pose:
            current_altitude = altitude_from_pose(pose)

        observation = target_state.observation
        new_observation = (
            observation is not None
            and observation.frame_timestamp > last_observation_timestamp
        )
        if new_observation:
            last_observation_timestamp = observation.frame_timestamp
            update_mode(state, observation, current_altitude, loop_started)

        if state.mode != previous_mode:
            previous_altitude_error = None
            filtered_altitude_error_rate = 0.0
            if not stale_pose:
                command_state.altitude_command = max(SAFE_ALT, current_altitude)

        target_altitude = max(SAFE_ALT, target_altitude_for_mode(state))
        if new_pose:
            if previous_altitude_error is None:
                pose_dt = 0.0
            else:
                pose_dt = max(0.0, pose_timestamp - last_pose_timestamp)

            kp, kd, max_descent, max_climb = MODE_CFG[state.mode]["vert"]
            (
                command_state.altitude_command,
                previous_altitude_error,
                filtered_altitude_error_rate,
            ) = altitude_response(
                current_altitude,
                target_altitude,
                previous_altitude_error,
                filtered_altitude_error_rate,
                pose_dt,
                kp,
                kd,
                max_descent,
                max_climb,
            )
            last_pose_timestamp = pose_timestamp

        stale_observation = (
            observation is None
            or loop_started - observation.processed_timestamp
            > TARGET_OBSERVATION_TIMEOUT_SEC
        )
        target_seen = (
            observation is not None
            and observation.center_x is not None
            and not stale_observation
        )

        if state.mode == SEARCH:
            command_state.forward_speed = smooth(
                command_state.forward_speed,
                MODE_CFG[SEARCH]["spd"],
                SMOOTHING_ALPHA,
            )
            command_state.right_speed = smooth(
                command_state.right_speed,
                0.0,
                SMOOTHING_ALPHA,
            )
            command_state.yaw_rate = SEARCH_YAW_RATE
            previous_yaw_error = None
            previous_lateral_error = None
            last_target_frame_timestamp = 0.0
        elif state.mode == HOLD:
            command_state.forward_speed = smooth_forward(
                command_state.forward_speed,
                MODE_CFG[HOLD]["spd"],
                period,
            )
            command_state.right_speed = smooth(
                command_state.right_speed,
                0.0,
                SMOOTHING_ALPHA,
            )
            previous_yaw_error = None
            previous_lateral_error = None
            last_target_frame_timestamp = 0.0
        elif stale_observation:
            previous_yaw_error = None
            previous_lateral_error = None
            last_target_frame_timestamp = 0.0
        elif new_observation and target_seen:
            config = MODE_CFG[state.mode]
            if last_target_frame_timestamp == 0.0:
                frame_dt = 0.0
            else:
                frame_dt = max(
                    0.0,
                    observation.frame_timestamp - last_target_frame_timestamp,
                )

            command_state.forward_speed = smooth_forward(
                command_state.forward_speed,
                config["spd"],
                frame_dt,
            )

            yaw_kp, yaw_kd = config["yaw"]
            yaw_error, _, desired_yaw_rate = yaw_response(
                observation.center_x,
                previous_yaw_error,
                frame_dt,
                yaw_kp,
                yaw_kd,
            )
            command_state.yaw_rate = smooth(
                command_state.yaw_rate,
                desired_yaw_rate,
                SMOOTHING_ALPHA,
            )
            previous_yaw_error = yaw_error

            lateral_kp, lateral_kd = config["lat"]
            lateral_error, _, desired_right_speed = lateral_response(
                observation.center_x,
                previous_lateral_error,
                frame_dt,
                lateral_kp,
                lateral_kd,
            )
            command_state.right_speed = smooth(
                command_state.right_speed,
                desired_right_speed,
                SMOOTHING_ALPHA,
            )
            previous_lateral_error = lateral_error
            last_target_frame_timestamp = observation.frame_timestamp

        command_state.mode = state.mode
        command_state.target_altitude = target_altitude
        if stale_pose:
            command_state.current_altitude = None
        else:
            command_state.current_altitude = current_altitude

        if observation is None or observation.center_x is None:
            command_state.horizontal_error = 0.0
        else:
            command_state.horizontal_error = (
                observation.center_x - FRAME_CENTER_X
            )

        command_state.target_seen = target_seen
        command_state.selected_track_id = state.selected_track_id
        command_state.locked_track_id = state.locked_track_id
        command_state.reference_center = state.reference_center
        command_state.lock_time = lock_time(state, loop_started)
        command_state.missing_frames = state.missing_frames
        if target_seen:
            command_state.area_ratio = observation.area_ratio
        else:
            command_state.area_ratio = 0.0

        await send_follow_command(drone, command_state)

        elapsed = time.monotonic() - loop_started
        await asyncio.sleep(max(0.0, period - elapsed))


async def tracking_loop(
    model,
    target_class_id,
    frame_buffer,
    target_state,
    command_state,
    yolo_ready,
):
    last_frame_timestamp = 0.0
    cv2.namedWindow(DISPLAY_WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(
        DISPLAY_WINDOW_NAME,
        DISPLAY_WINDOW_WIDTH,
        DISPLAY_WINDOW_HEIGHT,
    )

    while True:
        loop_started = time.perf_counter()
        frame, timestamp, frame_error = frame_buffer.snapshot()
        if frame_error is not None:
            raise RuntimeError(f"Camera conversion error: {frame_error}")

        stale_frame = (
            frame is not None
            and time.monotonic() - timestamp > FRAME_STALE_TIMEOUT_SEC
        )

        if frame is not None and not stale_frame and timestamp > last_frame_timestamp:
            last_frame_timestamp = timestamp
            inference_started = time.perf_counter()
            _result, detections = await asyncio.to_thread(
                track_frame,
                model,
                frame,
                target_class_id,
            )
            inference_time = time.perf_counter() - inference_started

            target = select_target(
                detections,
                command_state.selected_track_id,
                command_state.locked_track_id,
                command_state.reference_center,
                command_state.mode,
            )
            now = time.monotonic()
            observation = TargetObservation(
                frame_timestamp=timestamp,
                processed_timestamp=now,
                fallback_detection=best_detection(detections),
            )

            if target is not None:
                set_observation_target(observation, target)

            target_state.observation = observation

            if inference_time > 0.0:
                inference_fps = 1.0 / inference_time
            else:
                inference_fps = 0.0

            yolo_loop_time = time.perf_counter() - loop_started
            if yolo_loop_time > 0.0:
                yolo_loop_fps = 1.0 / yolo_loop_time
            else:
                yolo_loop_fps = 0.0

            display_frame = frame.copy()
            draw_overlay(
                display_frame,
                target,
                detections,
                command_state,
                inference_fps,
                yolo_loop_fps,
            )
            cv2.imshow(DISPLAY_WINDOW_NAME, display_frame)
            if not yolo_ready.is_set():
                yolo_ready.set()

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

        await asyncio.sleep(0.01)


# -----------------------------------------------------------------------------
# Drone Control Functions
# -----------------------------------------------------------------------------


async def takeoff(drone):
    print("Taking off...")
    takeoff_task = await drone.takeoff_async()
    await takeoff_task
    print("Takeoff complete.")


async def move_to_search_altitude(drone, altitude):
    print("Moving to search altitude...")
    altitude_task = await drone.move_by_velocity_z_async(
        v_north=0.0,
        v_east=0.0,
        z=-altitude,
        duration=5,
        yaw_control_mode=YawControlMode.MaxDegreeOfFreedom,
        yaw_is_rate=True,
        yaw=0.0,
    )
    await altitude_task
    print("Reached search altitude.")


async def land(drone):
    print("Landing...")
    land_task = await drone.land_async()
    await land_task
    print("Landing complete.")


async def cleanup_projectairsim(
    client,
    drone,
    control_task,
    tracking_task,
    armed,
    api_control_enabled,
):
    for task in (control_task, tracking_task):
        if task is not None:
            task.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await task

    if drone is not None:
        if armed:
            with suppress(Exception):
                await land(drone)
            with suppress(Exception):
                drone.disarm()
                print("Drone disarmed.")

        if api_control_enabled:
            with suppress(Exception):
                drone.disable_api_control()

    with suppress(Exception):
        client.disconnect()

    cv2.destroyAllWindows()


# -----------------------------------------------------------------------------
# Camera Utilities
# -----------------------------------------------------------------------------


def camera_topic(drone):
    if CAMERA_SENSOR not in drone.sensors:
        raise KeyError(f"Camera not found: {CAMERA_SENSOR}.")

    topics = drone.sensors[CAMERA_SENSOR]
    if CAMERA_TOPIC not in topics:
        raise KeyError(f"Camera topic not found: {CAMERA_TOPIC}.")

    return topics[CAMERA_TOPIC]


def camera_message_to_frame(message):
    """Convert a camera message to an OpenCV frame."""
    width = int(message["width"])
    height = int(message["height"])
    image_data = np.frombuffer(message["data"], dtype=np.uint8)

    expected_size = width * height * 3
    if image_data.size != expected_size:
        raise ValueError(
            f"Unexpected image data size: {image_data.size}, "
            f"expected: {expected_size}"
        )

    return image_data.reshape((height, width, 3)).copy()


class LatestFrameBuffer:
    def __init__(self):
        self.lock = threading.Lock()
        self.frame = None
        self.timestamp = 0.0
        self.error = None

    def update(self, frame):
        with self.lock:
            self.frame = frame
            self.timestamp = time.monotonic()

    def set_error(self, error):
        with self.lock:
            self.error = str(error)

    def snapshot(self):
        with self.lock:
            return self.frame, self.timestamp, self.error


class LatestPoseBuffer:
    def __init__(self):
        self.lock = threading.Lock()
        self.pose = None
        self.timestamp = 0.0

    def update(self, pose):
        with self.lock:
            self.pose = pose
            self.timestamp = time.monotonic()

    def snapshot(self):
        with self.lock:
            return self.pose, self.timestamp


def camera_callback(frame_buffer):
    def receive_frame(_topic, message):
        try:
            frame_buffer.update(camera_message_to_frame(message))
        except Exception as error:
            frame_buffer.set_error(error)

    return receive_frame


def pose_callback(pose_buffer):
    def receive_pose(_topic, message):
        pose_buffer.update(message)

    return receive_pose


def altitude_from_pose(pose):
    if pose is None:
        return None
    return -float(pose["position"]["z"])


async def wait_for_first_frame(frame_buffer):
    wait_started = time.monotonic()

    while True:
        frame, _timestamp, frame_error = frame_buffer.snapshot()
        if frame_error is not None:
            raise RuntimeError(f"Camera conversion error: {frame_error}")
        if frame is not None:
            return frame
        if time.monotonic() - wait_started > CAMERA_START_TIMEOUT_SEC:
            raise TimeoutError("No camera frame received.")
        await asyncio.sleep(0.05)


async def setup_camera(client, drone):
    topic = camera_topic(drone)
    frame_buffer = LatestFrameBuffer()

    client.subscribe(topic, camera_callback(frame_buffer))
    print(f"Subscribed to camera topic: {topic}")

    first_frame = await wait_for_first_frame(frame_buffer)
    print(f"First camera frame received: {first_frame.shape}")

    if first_frame.shape[:2] != (FRAME_HEIGHT, FRAME_WIDTH):
        raise ValueError(
            f"Expected {FRAME_WIDTH}x{FRAME_HEIGHT}, "
            f"got {first_frame.shape[1]}x{first_frame.shape[0]}"
        )
    return frame_buffer


def setup_pose(client, drone):
    pose_buffer = LatestPoseBuffer()
    topic = drone.robot_info["actual_pose"]

    client.subscribe(topic, pose_callback(pose_buffer))
    print(f"Subscribed to pose topic: {topic}")
    return pose_buffer


# -----------------------------------------------------------------------------
# ProjectAirSim Runner
# -----------------------------------------------------------------------------


def resolve_model_path(model_path):
    if model_path is None:
        raise ValueError(
            "No YOLO model supplied. Train one with train_yolo.py, then pass "
            "its weights with --model PATH, or set YOLO_MODEL_PATH."
        )

    model_path = model_path.expanduser()
    if not model_path.is_file():
        raise FileNotFoundError(
            f"YOLO model file not found: {model_path}\n"
            "Train one with train_yolo.py or provide compatible weights with "
            "--model PATH (or set YOLO_MODEL_PATH)."
        )

    return model_path


async def run_projectairsim(
    model_path,
    target_class_name,
    target_class_id_fallback,
    sim_config_dir,
    scene_config,
):
    model_path = resolve_model_path(model_path)

    model = YOLO(str(model_path))
    target_class_id = find_target_class_id(
        model,
        target_class_name,
        target_class_id_fallback,
    )
    command_state = CommandState()
    target_state = TargetState()
    yolo_ready = asyncio.Event()

    client = ProjectAirSimClient()
    drone = None
    api_control_enabled = False
    armed = False
    control_task = None
    tracking_task = None

    try:
        client.connect()
        world = World(
            client,
            scene_config,
            delay_after_load_sec=2,
            sim_config_path=str(sim_config_dir.expanduser().resolve()),
        )
        drone = Drone(client, world, DRONE_NAME)
        frame_buffer = await setup_camera(client, drone)
        pose_buffer = setup_pose(client, drone)

        drone.enable_api_control()
        api_control_enabled = True
        print("Drone API control enabled.")
        drone.arm()
        armed = True
        print("Drone armed.")

        await takeoff(drone)
        await move_to_search_altitude(drone, MODE_CFG[SEARCH]["alt"])

        tracking_task = asyncio.create_task(
            tracking_loop(
                model,
                target_class_id,
                frame_buffer,
                target_state,
                command_state,
                yolo_ready,
            )
        )

        ready_task = asyncio.create_task(yolo_ready.wait())
        finished_tasks, _ = await asyncio.wait(
            (tracking_task, ready_task),
            return_when=asyncio.FIRST_COMPLETED,
        )
        if tracking_task in finished_tasks:
            ready_task.cancel()
            with suppress(asyncio.CancelledError):
                await ready_task
            tracking_task.result()
            return

        ready_task.result()
        print("YOLO display ready. Starting SEARCH mode.")

        control_task = asyncio.create_task(
            control_command_loop(
                drone,
                command_state,
                pose_buffer,
                target_state,
            )
        )

        print(f"Connected to ProjectAirSim. Drone '{DRONE_NAME}' is ready.")
        finished_tasks, _ = await asyncio.wait(
            (control_task, tracking_task),
            return_when=asyncio.FIRST_COMPLETED,
        )
        for task in finished_tasks:
            task.result()
    finally:
        await cleanup_projectairsim(
            client,
            drone,
            control_task,
            tracking_task,
            armed,
            api_control_enabled,
        )


if __name__ == "__main__":
    cli_args = parse_args()
    try:
        model_path = resolve_model_path(cli_args.model)
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"Error: {exc}") from None

    asyncio.run(
        run_projectairsim(
            model_path,
            cli_args.target_class,
            cli_args.target_class_id,
            cli_args.sim_config_dir,
            cli_args.scene_config,
        )
    )
