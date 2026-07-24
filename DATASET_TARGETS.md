# Configuring dataset targets

`collect_airsim_dataset.py` reads target objects from `dataset_targets.csv`.
This keeps scene-specific Unreal object names out of the Python code.

## CSV format

The file has two columns:

```csv
object_name,class_name
Exact_Unreal_Object_Name,class_0
Another_Unreal_Object_Name,class_1
```

- `object_name` is the exact actor/object name in the Unreal scene. Object
  names are scene-specific and are case-sensitive.
- `class_name` is the YOLO class assigned to that object.
- Multiple objects may use the same class name.
- Names in the `class_N` format map directly to numeric ID `N`, regardless
  of row order. IDs must start at `class_0` with no gaps.
- Other class names receive IDs in order of first appearance.
- Segmentation IDs are assigned automatically, starting at `10`.

The checked-in CSV is an example for the accompanying Project AirSim scene.
Users of another scene must replace its object names with names from their
own Unreal World Outliner or simulation configuration.

At startup, the collector prints every object/class mapping and whether
Project AirSim accepted the segmentation assignment. A failed assignment
usually means the object name does not exist in the active scene.

## Command-line input

Targets can be supplied without editing the CSV. Repeat `--target` for each
object:

```powershell
python collect_airsim_dataset.py `
  --target "Exact_Unreal_Object_Name" "class_0" `
  --target "Another_Unreal_Object_Name" "class_1"
```

Command-line targets replace the CSV for that run. To change the first
automatically assigned segmentation ID:

```powershell
python collect_airsim_dataset.py `
  --segmentation-id-start 20 `
  --target "Exact_Unreal_Object_Name" "class_0"
```

If RGB annotation object IDs are enabled in
`sim_config/robot_quadrotor_fastphysics.jsonc`, keep that configuration
aligned with the target objects used by the scene.
