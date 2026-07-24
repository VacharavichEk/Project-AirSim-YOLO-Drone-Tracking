# Third-party notices

This project depends on software and configuration formats maintained by other
projects. Their trademarks and copyrights remain with their respective
owners.

## Project AirSim

The files below are derived from the Project AirSim example configuration:

- `sim_config/scene_basic_drone.jsonc`
- `sim_config/robot_quadrotor_fastphysics.jsonc`

Project AirSim:

- Source: <https://github.com/iamaisim/ProjectAirSim>
- Copyright (C) Microsoft Corporation
- Copyright (C) 2025 IAMAI CONSULTING CORP
- License: MIT

The Project AirSim MIT license text is included at
`LICENSES/ProjectAirSim-MIT.txt`.

Project AirSim itself, its Python client, Unreal Engine environment, and
simulation binaries are not redistributed in this repository.

## Ultralytics

The Python code imports the `ultralytics` package for YOLO training,
inference, and tracking. The historical training results documented in
`MODEL_CARD.md` were produced with an Ultralytics YOLO26n base model. Trained
model weights are not redistributed in this repository.

- Source: <https://github.com/ultralytics/ultralytics>
- Documentation: <https://docs.ultralytics.com>
- License information: <https://www.ultralytics.com/license>
- Open-source license: GNU Affero General Public License v3.0

Ultralytics also offers an Enterprise license. Users are responsible for
selecting and complying with the license appropriate to their use.

## Other Python dependencies

NumPy and OpenCV are installed as dependencies but are not copied into this
repository. Their applicable license texts are supplied with their
distributions.
