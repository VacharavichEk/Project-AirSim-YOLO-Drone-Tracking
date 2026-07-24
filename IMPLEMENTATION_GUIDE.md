# Implementing the workflow in your own Unreal environment

This guide explains how to adapt the repository to a different Unreal Engine
scene and Project AirSim drone, create a dataset, train a compatible YOLO
detector, load the trained checkpoint, and tune the simulated drone response.

The workflow is:

```text
Unreal scene and Project AirSim config
              |
              v
collect_airsim_dataset.py
              |
              v
images + YOLO labels + debug overlays
              |
              v
verify_yolo_labels.py
              |
              v
convert_airsim_to_yolo.py
              |
              v
portable data.yaml + train/val folders
              |
              v
train_yolo.py
              |
              v
runs/<name>/weights/best.pt
              |
              v
drone_demo.py --model ... --target-class ...
```

> [!WARNING]
> The controller sends autonomous movement commands. Use it only in simulation.
> Begin with low speeds, conservative altitudes, and the aggressive `DIVE`
> behavior disabled or neutralized. This code has not been validated for real
> aircraft.

## 1. Prepare Project AirSim and your Unreal environment

Install Project AirSim and either use a pre-built environment or build a custom
Unreal environment. The repository README links to the current official setup
instructions:

- [Project AirSim configuration overview](https://iamaisim.github.io/ProjectAirSim/config.html)
- [Robot configuration](https://iamaisim.github.io/ProjectAirSim/config_robot.html)
- [Camera capture settings and annotations](https://iamaisim.github.io/ProjectAirSim/sensors/camera_capture_settings.html)

The included JSONC files are examples. They configure a drone and its sensors,
but they do not contain or recreate the Unreal world, meshes, textures, target
actors, or other scene assets.

### Scene requirements

Your scene config must contain a robot actor and reference a robot config:

```jsonc
{
  "type": "robot",
  "name": "Drone1",
  "robot-config": "robot_quadrotor_fastphysics.jsonc"
}
```

The default scripts expect:

| Contract | Default | Where to change it |
|---|---|---|
| Scene config | `scene_basic_drone.jsonc` | `--scene-config` |
| Config directory | `sim_config/` | `--sim-config-dir` |
| Robot actor name | `Drone1` | `DRONE_NAME` in both simulation scripts |
| Detection camera | `DownCamera` | `CAMERA_SENSOR` in `drone_demo.py` |
| Camera topic | `scene_camera` | `CAMERA_TOPIC` in `drone_demo.py` |
| RGB resolution | 640 x 360 | Robot JSONC and `FRAME_WIDTH`/`FRAME_HEIGHT` |

The easiest adaptation is to retain `Drone1` and `DownCamera`. If you rename
either one, make the corresponding code change before running.

### Camera requirements

For dataset collection, the camera should have these enabled capture types:

- Image type `0`: RGB scene camera.
- Image type `3`: segmentation camera.
- Image type `2`: depth-perspective camera, if retaining the collector's depth
  preview.

The RGB and segmentation streams should use the same resolution. The checked-in
config uses 640 x 360. If you change that resolution, also update
`FRAME_WIDTH` and `FRAME_HEIGHT` in `drone_demo.py`; target centering and
bounding-box area calculations use those values.

Set the camera `origin` and field of view so the target appears in the expected
part of the image. A downward-looking camera, forward-looking camera, and
gimballed camera can require very different controller gains and target-area
thresholds.

### Target actor requirements

Project AirSim annotation and segmentation APIs identify targets by their exact
Unreal actor/object names. Names are case-sensitive and scene-specific.

For every target:

1. Find the exact actor name in your Unreal environment.
2. Add it to `dataset_targets.csv`.
3. Add the same name to
   `sim_config/robot_quadrotor_fastphysics.jsonc` under
   `annotation-settings.object-ids`.
4. Assign it to `class_0`, `class_1`, or another contiguous `class_N`.

Example:

```csv
object_name,class_name
BP_MyCivilianVehicle_C_0,class_0
BP_MyTargetVehicle_C_0,class_1
BP_MySecondTargetVehicle_C_0,class_1
```

Several actors may share one class. Numbered classes must begin with `class_0`
and have no gaps. See [DATASET_TARGETS.md](DATASET_TARGETS.md) for the complete
format.

The collector reports an error if Project AirSim cannot assign a segmentation
ID to an actor. Treat that as an object-name or active-scene mismatch rather
than continuing with an incomplete dataset.

## 2. Collect a dataset

Start the Unreal/Project AirSim environment first. Then run:

```powershell
python collect_airsim_dataset.py
```

For another config directory or scene:

```powershell
python collect_airsim_dataset.py `
  --sim-config-dir ".\my_sim_config" `
  --scene-config "scene_my_drone.jsonc"
```

Targets may also be supplied directly:

```powershell
python collect_airsim_dataset.py `
  --target "BP_MyCivilianVehicle_C_0" class_0 `
  --target "BP_MyTargetVehicle_C_0" class_1
```

Manual controls:

- `W` / `S`: forward or backward
- Left / Right arrows: strafe
- `A` / `D`: yaw
- Space / Ctrl: climb or descend
- Shift: speed boost
- `Q` or Esc: land and exit

Each run is saved below `yolo_test/run_###`:

```text
run_001/
|-- classes.txt
|-- images/
|-- labels/
`-- debug_overlay/
```

The files in `debug_overlay/` show the boxes produced during collection. They
are for inspection and are not training images. Empty label files are valid
background images when no configured target is visible.

### Collect useful variation

Collect more than a single repeated orbit. Vary:

- Target distance, image size, and position.
- Drone altitude and camera angle.
- Target orientation and partial occlusion.
- Lighting, shadows, weather, and background.
- Target motion and drone motion.
- Scenes that contain no target.

Avoid building validation data entirely from frames adjacent to the training
frames. Consecutive video frames are highly correlated and can make validation
metrics look better than real generalization.

## 3. Verify saved labels

The collector's debug overlays show the boxes held in memory while collecting.
The verifier independently reads the saved images and label text files back
from disk.

```powershell
python verify_yolo_labels.py "yolo_test\run_001" --no-preview
```

Omit `--no-preview` to redraw the saved text labels into a new `preview/`
directory:

```powershell
python verify_yolo_labels.py "yolo_test\run_001"
```

Do not train until the command reports zero missing labels, orphan labels,
invalid lines, and unreadable images.

## 4. Convert the run to a training dataset

```powershell
python convert_airsim_to_yolo.py "yolo_test\run_001"
```

The default result is:

```text
converted_dataset/run_001/
|-- classes.txt
|-- data.yaml
|-- images/
|   |-- train/
|   `-- val/
`-- labels/
    |-- train/
    `-- val/
```

Example with explicit ratios and name:

```powershell
python convert_airsim_to_yolo.py "yolo_test\run_001" `
  --name my_vehicle_dataset `
  --val 0.20 `
  --test 0.10 `
  --split-strategy sequential
```

`sequential` is the default because it reduces random mixing of adjacent
frames, although it does not replace evaluation on a completely independent
flight or scene. Use `--overwrite` only when intentionally replacing an
existing converted dataset.

## 5. Choose and import a YOLO model for training

`train_yolo.py` passes the value of `--model` to
`ultralytics.YOLO(...)` and trains it against the converted `data.yaml`.
The option is required: this repository does not distribute model weights and
does not silently select a checkpoint. Supply an official Ultralytics model
name, a compatible local checkpoint, or a model YAML for training from
scratch.
Use an Ultralytics **object-detection** model because the dataset contains
bounding boxes and `drone_demo.py` reads `result.boxes`.

### Recommended YOLO26 detection choices

| Model | General tradeoff |
|---|---|
| `yolo26n.pt` | Nano: smallest and fastest; best starting point |
| `yolo26s.pt` | Small: more capacity with moderate extra compute |
| `yolo26m.pt` | Medium: higher compute and memory requirements |
| `yolo26l.pt` | Large: heavier training and inference |
| `yolo26x.pt` | Extra-large: highest resource demand |

The best model is not automatically the largest. The drone must run inference
fast enough to keep observations within the stale-frame timeouts. Begin with
`yolo26n.pt`, measure inference speed and validation quality, and move upward
only when the hardware and control latency allow it.

Do not pass classification, pose, depth, segmentation, semantic-segmentation,
or oriented-box variants such as `yolo26n-cls.pt`, `yolo26n-pose.pt`, or
`yolo26n-seg.pt` without rewriting the dataset and inference code for that
task.

Other Ultralytics detection checkpoints may work, but YOLO26 detection models
are the recommended family for this repository. The historical experiment
documented in `MODEL_CARD.md` used YOLO26n; the other sizes have not been
individually validated here.

### Option A: download a pretrained model automatically

Recommended:

```powershell
python train_yolo.py "converted_dataset\run_001\data.yaml" `
  --model yolo26n.pt
```

When the named checkpoint is not already cached, Ultralytics downloads it on
first use, so the first run requires internet access.

### Option B: use a local pretrained checkpoint

Download or copy the detection checkpoint yourself and pass its path:

```powershell
python train_yolo.py "converted_dataset\run_001\data.yaml" `
  --model "<path-to-weights>\yolo26s.pt"
```

The same approach can fine-tune an existing custom Ultralytics `.pt`
checkpoint:

```powershell
python train_yolo.py "converted_dataset\run_001\data.yaml" `
  --model "<path-to-weights>\previous_best.pt"
```

### Option C: train an architecture from scratch

An Ultralytics model YAML builds the architecture with randomly initialized
weights:

```powershell
python train_yolo.py "converted_dataset\run_001\data.yaml" `
  --model yolo26n.yaml
```

Pretrained `.pt` weights are normally the better starting point for a modest
custom dataset. Training from scratch generally needs more data and compute.
An exported ONNX, TensorRT, or OpenVINO model is an inference artifact, not the
training input expected by this script.

Official references:

- [YOLO26 detection models](https://docs.ultralytics.com/models/yolo26/)
- [Ultralytics training guide](https://docs.ultralytics.com/modes/train/)
- [Ultralytics Python usage](https://docs.ultralytics.com/usage/python/)

## 6. Train and find the output checkpoint

Start with conservative settings:

```powershell
python train_yolo.py "converted_dataset\run_001\data.yaml" `
  --model yolo26n.pt `
  --epochs 130 `
  --imgsz 640 `
  --batch 16 `
  --device auto `
  --name my_first_run
```

Device examples:

- `--device auto`: automatically select GPU when available, otherwise CPU.
- `--device 0`: first CUDA GPU.
- `--device 0,1`: two CUDA GPUs.
- `--device cpu`: CPU training, usually much slower.

Reduce `--batch` if GPU memory is exhausted. `--workers 0` is the conservative
Windows setting used by default. Use `--cache ram` only when the complete
dataset fits comfortably in memory, or `--cache disk` when additional disk use
is acceptable.

The checkpoint normally used for inference is:

```text
runs/my_first_run/weights/best.pt
```

`best.pt` is selected from validation performance. `last.pt` contains the final
epoch. Inspect the generated plots and metrics rather than assuming training
was successful merely because it completed.
All generated model weights are excluded by `.gitignore`; keep them outside
version control or distribute them separately under appropriate terms.

## 7. Load the trained model into the simulated drone

Pass the new checkpoint and the class to follow:

```powershell
python drone_demo.py `
  --model "runs\my_first_run\weights\best.pt" `
  --target-class class_1
```

The model may be stored anywhere on the local machine. This repository does not
use a default weights file. Either:

- Pass its path with `--model`.
- Set `YOLO_MODEL_PATH` to the checkpoint path.
- Use `--target-class-id 1` only as an intentional fallback when model metadata
  does not contain the requested class name.

If no model is supplied, `drone_demo.py` exits before connecting to the
simulator and explains how to train or provide compatible weights.

The detector class mapping must match the dataset mapping. For example, if the
model stores `{0: "class_0", 1: "class_1"}`, the command must use one of those
exact names.

The demo performs this loop:

1. Subscribe to the configured RGB camera.
2. Run YOLO tracking for only the selected class.
3. Select or reacquire a target using track IDs and box proximity.
4. Convert horizontal image error into yaw and lateral velocity.
5. Select forward speed and altitude from the current behavior mode.
6. Send body-frame velocity, altitude, and yaw-rate commands to Project AirSim.

## 8. Adapt and tune the drone controller

Controller tuning is currently performed by editing the constants near the top
of `drone_demo.py`. Tune the robot JSONC and Python controller separately:

- Robot JSONC: physical mass/inertia, rotors, flight controller, camera mount,
  field of view, resolution, and capture interval.
- Python: target selection, state transitions, velocity targets, altitude
  targets, PD gains, dead zones, smoothing, and safety limits.

If the robot config does not use a compatible velocity-command controller,
adapt `send_follow_command()` to the control API used by your simulated robot.

### Behavior modes

| Mode | Purpose |
|---|---|
| `SEARCH` | Hold search altitude and rotate to find a target |
| `TRACK` | Center a newly acquired target at moderate speed |
| `PURSUE` | Accelerate after a stable tracked ID has been held |
| `DIVE` | Use the closest/large-box response and lower altitude |
| `HOLD` | Briefly retain altitude after losing a tracked target |

### Main response configuration

`MODE_CFG` contains one dictionary per mode:

```python
TRACK: {
    "alt": 10.0,
    "spd": 7.0,
    "vert": (1.0, 0.3, 3.0, 3.0),
    "yaw": (70.0, 20.0),
    "lat": (10.0, 2.0),
}
```

| Field | Meaning |
|---|---|
| `alt` | Positive target altitude in meters above the local origin |
| `spd` | Forward body-frame velocity target in m/s |
| `vert` | `(kp, kd, max_descent_mps, max_climb_mps)` |
| `yaw` | `(kp, kd)` for horizontal-error-to-yaw response |
| `lat` | `(kp, kd)` for horizontal-error-to-lateral-velocity response |

The code converts positive altitude to negative NED Z when sending the Project
AirSim command. Confirm the local origin and ground height in your own scene
before changing altitude targets.

### Other important settings

| Setting | Effect |
|---|---|
| `CONFIDENCE_THRESHOLD` | Minimum detector confidence |
| `SEARCH_YAW_RATE` | Search rotation rate in degrees/s |
| `SMOOTHING_ALPHA` | Response interpolation; smaller is smoother/slower |
| `MAX_FORWARD_ACCEL_MPS2` | Forward acceleration cap |
| `SAFE_ALT` | Minimum commanded altitude |
| `YAW_DEAD_ZONE_PX` | Horizontal error ignored by yaw control |
| `MAX_YAW_RATE_DEG_S` | Yaw-rate cap |
| `LATERAL_DEAD_ZONE_PX` | Horizontal error ignored by lateral control |
| `MAX_RIGHT_SPEED_MPS` | Lateral velocity cap |
| `PURSUIT_LOCK_TIME_SEC` | Stable track time before `PURSUE` |
| `DIVE_MIN_TRACK_TIME_SEC` | Minimum tracking time before `DIVE` |
| `DIVE_AREA_RATIO` | Box/frame area needed to enter `DIVE` |
| `DIVE_RELEASE_AREA_RATIO` | Area below which `DIVE` is released |
| `TARGET_LOST_CONFIRM_FRAMES` | Missing frames before loss behavior |
| `REACQUIRE_DISTANCE_RATIO` | Maximum proximity for target reacquisition |
| `FRAME_STALE_TIMEOUT_SEC` | Maximum acceptable camera-frame age |
| `POSE_STALE_TIMEOUT_SEC` | Maximum acceptable pose age |
| `TARGET_OBSERVATION_TIMEOUT_SEC` | Maximum processed-detection age |

A larger `DIVE_AREA_RATIO` waits until the target occupies more of the image.
A smaller value enters `DIVE` farther away. Thresholds are fractions of the
complete image area, not pixel counts.

### PD and smoothing guidance

- Increase proportional gain (`kp`) for a faster correction.
- Excessive `kp` commonly produces overshoot or oscillation.
- Derivative gain (`kd`) adds damping but can amplify noisy or irregular
  detections.
- Increase dead zones to reduce chatter near the image center.
- Decrease `SMOOTHING_ALPHA` for a slower, smoother response.
- Lower velocity and yaw caps before changing gains.
- Stale timeouts must exceed normal camera plus inference latency. The current
  controller suppresses new correction updates when an observation is stale,
  but it is not a real-aircraft failsafe and should not be treated as one.

Do not copy gains directly between drones with different mass, inertia, rotor
response, camera orientation, field of view, resolution, or command rate.

### Conservative tuning order

1. Save a copy of the original settings.
2. Confirm manual flight, takeoff, hover, landing, and emergency exit.
3. Set all forward speeds and lateral/yaw caps very low.
4. Keep `DIVE` altitude and speed no more aggressive than `PURSUE` while
   tuning.
5. Verify the correct class and box are selected while the drone is stationary.
6. Tune yaw centering at low speed.
7. Tune lateral centering.
8. Tune altitude response with conservative climb/descent limits.
9. Increase `TRACK` speed gradually.
10. Tune the `TRACK` to `PURSUE` transition.
11. Tune `DIVE` last, with adequate simulated clearance.
12. Test target loss, stale frames, false detections, and landing behavior.

Change one group of parameters at a time and record the result. The OpenCV
overlay reports current mode, forward speed, yaw rate, lateral speed, altitude,
horizontal error, confidence, selected track ID, lock time, area ratio, and
inference rate.

## 9. Common integration failures

| Symptom | Likely cause |
|---|---|
| Target object cannot be found | Actor name differs from the active Unreal scene |
| RGB works but no labels appear | Segmentation capture or segmentation IDs are not configured |
| No camera frames | Camera ID/topic mismatch or capture type disabled |
| Boxes are shifted or scaled | RGB and segmentation resolution or aspect ratio differs |
| Target class is missing | Dataset/model class names do not match `--target-class` |
| Control feels delayed | Model is too slow or stale timeouts are too short |
| Drone oscillates | Gains/caps are too high or dead zones too small |
| Drone enters `DIVE` too early | `DIVE_AREA_RATIO` is too small |
| Training cannot find images | Use the generated portable `data.yaml` without adding an absolute `path` |
| GPU runs out of memory | Reduce `--batch`, use a smaller model, or reduce `--imgsz` |

## 10. Replication checklist

Before calling an adaptation complete, verify:

- [ ] Project AirSim client and environment start successfully.
- [ ] Scene robot name matches `DRONE_NAME`.
- [ ] Camera ID/topic and image dimensions match the script.
- [ ] RGB and segmentation capture types are enabled.
- [ ] CSV and robot JSONC contain the same exact target actor names.
- [ ] Collector assigns every segmentation ID successfully.
- [ ] Label verifier reports zero issues.
- [ ] Converted `data.yaml` passes Ultralytics loading.
- [ ] Training and validation use the intended class mapping.
- [ ] `best.pt` loads with the expected class names.
- [ ] Stationary detection works before autonomous movement.
- [ ] Speeds, gains, limits, and transitions are retuned for the new drone.
- [ ] Target-loss and landing behavior are tested.
