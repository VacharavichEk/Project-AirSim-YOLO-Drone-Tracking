# Project AirSim YOLO Drone Tracking

This repository contains a Project AirSim workflow for:

1. Collecting object-detection images and YOLO labels from a simulated drone.
2. Validating the collected labels.
3. Converting a collection run into a portable YOLO dataset.
4. Training an Ultralytics YOLO26 detector.
5. Running an autonomous target-following demonstration in simulation.

Trained model weights are not distributed in this repository. Users must train
their own detector or provide compatible Ultralytics object-detection weights.
[MODEL_CARD.md](MODEL_CARD.md) preserves the original experiment's settings,
metrics, and limitations for reference.

To adapt the complete workflow to another Unreal scene, drone, camera, target
set, or YOLO model, follow
[IMPLEMENTATION_GUIDE.md](IMPLEMENTATION_GUIDE.md). It covers the integration
contract, dataset workflow, model selection and import, and staged controller
tuning.

> [!WARNING]
> `drone_demo.py` sends autonomous movement commands. It is intended only for
> Project AirSim simulation and has not been validated for a real aircraft.

## Repository contents

```text
.
|-- collect_airsim_dataset.py
|-- convert_airsim_to_yolo.py
|-- dataset_targets.csv
|-- DATASET_TARGETS.md
|-- drone_demo.py
|-- IMPLEMENTATION_GUIDE.md
|-- MODEL_CARD.md
|-- requirements.txt
|-- sim_config/
|   |-- robot_quadrotor_fastphysics.jsonc
|   `-- scene_basic_drone.jsonc
|-- train_yolo.py
`-- verify_yolo_labels.py
```

Generated datasets, previews, and training runs are deliberately excluded from
the repository. Model-weight formats such as `.pt`, `.pth`, `.onnx`, `.engine`,
and `.torchscript` are also ignored.

## Prerequisites

- Python 3.8 or newer.
- [Project AirSim](https://github.com/iamaisim/ProjectAirSim), including its
  Python client and a compatible simulation environment.
- A graphical desktop for the OpenCV preview and manual collection controls.
- An NVIDIA GPU is recommended for training but is not required by the tools.

The Project AirSim simulator or Unreal environment is not included in this
repository.

## Project AirSim and Unreal Engine setup

This repository supplies client scripts and JSONC configuration files; it does
not supply Project AirSim, Unreal Engine, a simulation executable, or the
original Unreal scene and assets.

The project was developed against the Project AirSim Python client package
version `0.2.0`. Because upstream installation requirements can change, check
the official [Project AirSim repository](https://github.com/iamaisim/ProjectAirSim)
and [system requirements](https://github.com/iamaisim/ProjectAirSim/blob/main/docs/system_specs.md)
before installing.

Choose one Project AirSim setup:

### Option A: use a pre-built environment

This is the quickest way to run Project AirSim without building its simulation
components yourself. Follow the official
[pre-built environment instructions](https://github.com/iamaisim/ProjectAirSim/blob/main/docs/development/use_prebuilt.md).

A pre-built environment will not normally contain the exact actors used during
this project's development. Update the target object IDs as described below.

### Option B: build or customize an Unreal environment

Use this option to create or modify the Unreal scene. At the time this README
was written, the upstream Project AirSim guide listed Unreal Engine `5.2` and
`5.7` as supported versions. Confirm the current supported version before
installing Unreal Engine, then follow the official
[source-development instructions](https://github.com/iamaisim/ProjectAirSim/blob/main/docs/development/use_source.md).

After obtaining a Project AirSim checkout, install its Python client into the
same virtual environment used by this repository:

```powershell
python -m pip install -e "<path-to-ProjectAirSim>\client\python\projectairsim"
```

The included `scene_basic_drone.jsonc` configures the simulated drone, while
`robot_quadrotor_fastphysics.jsonc` configures its physics, cameras, and
annotation object IDs. These files do not create the Unreal world or its target
actors.

Before running the simulation scripts:

1. Start the compatible Project AirSim/Unreal environment.
2. Find the exact target actor names in that environment.
3. Replace the example names in `dataset_targets.csv`.
4. Put the same names in
   `sim_config/robot_quadrotor_fastphysics.jsonc` under
   `annotation-settings.object-ids`.
5. Keep the environment running while starting `collect_airsim_dataset.py` or
   `drone_demo.py`.

The checked-in actor IDs are examples from the original development scene and
will not normally exist in another Unreal environment.

## Python installation

Create and activate a virtual environment:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Install the Project AirSim Python client using the command in the preceding
section before running the two simulation scripts.

## Configure the simulated targets

`dataset_targets.csv` maps exact Unreal actor names to YOLO classes:

```csv
object_name,class_name
Exact_Unreal_Object_Name,class_0
Another_Unreal_Object_Name,class_1
```

The checked-in actor names are specific to the scene used for this project.
For another environment, update both:

- `dataset_targets.csv`
- `annotation-settings.object-ids` in
  `sim_config/robot_quadrotor_fastphysics.jsonc`

See [DATASET_TARGETS.md](DATASET_TARGETS.md) for the complete format and
command-line alternatives.

## 1. Collect an AirSim dataset

Using `dataset_targets.csv`:

```powershell
python collect_airsim_dataset.py
```

Or provide target mappings without editing the CSV:

```powershell
python collect_airsim_dataset.py `
  --target "Exact_Unreal_Object_Name" class_0 `
  --target "Another_Unreal_Object_Name" class_1
```

Manual controls:

- `W` / `S`: move forward or backward
- Left / Right arrows: strafe
- `A` / `D`: yaw
- Space / Ctrl: climb or descend
- Shift: speed boost
- `Q` or Esc: land and exit

Each run is written to `yolo_test/run_###` with `images/`, `labels/`,
`debug_overlay/`, and `classes.txt`.

## 2. Verify the labels

Validate a specific collection run without producing preview images:

```powershell
python verify_yolo_labels.py "yolo_test\run_001" --no-preview
```

To create annotated previews, omit `--no-preview`. The command reports missing
labels, orphan labels, malformed lines, out-of-range boxes, unknown class IDs,
and unreadable images. It returns a nonzero exit code when a problem is found.

If the run path is omitted, the newest local `yolo_test/run_###` is checked.

## 3. Convert a run into a YOLO dataset

```powershell
python convert_airsim_to_yolo.py "yolo_test\run_001"
```

The default output is `converted_dataset/run_001`. It contains portable
relative paths in `data.yaml`.

Useful options:

```powershell
python convert_airsim_to_yolo.py "yolo_test\run_001" `
  --val 0.20 `
  --test 0.10 `
  --split-strategy sequential `
  --name my_dataset
```

For a trustworthy evaluation, collect independent runs for validation and
testing. Splitting adjacent frames from one flight can overestimate
generalization.

## 4. Train a detector

```powershell
python train_yolo.py "converted_dataset\run_001\data.yaml" --model yolo26n.pt
```

`--model` is required. It may be an Ultralytics detection model name, a local
checkpoint path, or a model YAML such as `yolo26n.yaml` for training from
scratch. When a named pretrained checkpoint is not cached locally,
Ultralytics may download it when the command is run.

Training settings can be changed without editing the script:

```powershell
python train_yolo.py "converted_dataset\run_001\data.yaml" `
  --model yolo26n.pt `
  --epochs 130 `
  --batch 16 `
  --device 0 `
  --name experiment_01
```

Results are written below `runs/` by default. The usual inference checkpoint is
`runs\experiment_01\weights\best.pt`; generated weights remain ignored by Git.

## 5. Run the drone demonstration

Train a model first or obtain compatible Ultralytics object-detection weights.
Then provide the path explicitly:

```powershell
python drone_demo.py `
  --model ".\runs\experiment_01\weights\best.pt" `
  --target-class class_1
```

Alternatively, set `YOLO_MODEL_PATH` for the current PowerShell session:

```powershell
$env:YOLO_MODEL_PATH = ".\runs\experiment_01\weights\best.pt"
python drone_demo.py --target-class class_1
```

Press `Q` in the OpenCV display to stop the demonstration and land the drone.
If neither `--model` nor `YOLO_MODEL_PATH` is supplied, the script exits with a
short message explaining how to train or provide weights.

## Classes

The class mapping is:

```text
0: class_0
1: class_1
```

These names are intentionally generic. Their real-world interpretation depends
on the actor mappings and dataset used for training. Do not rename a class
without updating the targets, collected `classes.txt`, converted `data.yaml`,
and model selection consistently.

## Licenses and attribution

This repository is distributed under the GNU Affero General Public License
v3.0; see [LICENSE](LICENSE).

The Project AirSim configuration files retain Project AirSim's MIT license.
See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and
[`LICENSES/ProjectAirSim-MIT.txt`](LICENSES/ProjectAirSim-MIT.txt).

Ultralytics offers AGPL-3.0 and Enterprise licensing options. Organizations
that cannot comply with AGPL-3.0 should obtain appropriate licensing before
using or redistributing Ultralytics software or models.
