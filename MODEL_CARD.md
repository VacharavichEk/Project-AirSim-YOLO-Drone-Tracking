# Historical YOLO26n training-run card

## Summary

This document records a two-class Ultralytics YOLO26n object-detection
experiment trained on images collected in a Project AirSim simulation.

**Trained weights are not distributed in this repository.** Users must reproduce
the training run or provide their own compatible Ultralytics object-detection
weights.

The results are retained as historical reference data, not as evidence that a
newly trained model will achieve the same performance.

## Model details

| Property | Value |
|---|---|
| Task | Object detection |
| Architecture | Ultralytics YOLO26n |
| Weights availability | Not distributed |
| Classes | `class_0`, `class_1` |
| Training epochs | 130 |

## Class mapping

```text
0: class_0
1: class_1
```

The names are intentionally generic. The semantic meaning of each class is
defined by the scene-specific objects in `dataset_targets.csv` and by the
dataset used during training.

## Final-epoch validation metrics

The following values are from epoch 130 of the saved training run:

| Metric | Value |
|---|---:|
| Precision | 0.88906 |
| Recall | 0.78905 |
| mAP@0.50 | 0.86980 |
| mAP@0.50:0.95 | 0.55326 |

These metrics describe performance on that run's validation split. They do not
guarantee performance in a new scene, with different lighting, at a different
camera angle, or on real-world imagery.

## Intended use

- Documenting a Project AirSim training experiment.
- Providing reference metrics for reproduction attempts.
- Demonstrating the expected class mapping for the repository workflow.

## Out-of-scope use

- Controlling real aircraft or vehicles.
- Safety-critical decisions.
- Surveillance, targeting, or any application where a false detection could
  harm a person or property.
- General-purpose detection outside the scenes represented by the training
  data without additional evaluation.

## Limitations

- Training data was generated in simulation and may contain a substantial
  simulation-to-reality gap.
- Consecutive video frames can be highly correlated.
- Only two generic classes are represented.
- Performance can change with scene assets, textures, scale, occlusion,
  lighting, weather, and camera configuration.
- The validation metrics do not constitute an independent real-world test.

## Reproducing and evaluating

Use `collect_airsim_dataset.py` to collect new runs, then:

```powershell
python verify_yolo_labels.py "yolo_test\run_001" --no-preview
python convert_airsim_to_yolo.py "yolo_test\run_001"
python train_yolo.py "converted_dataset\run_001\data.yaml" `
  --model yolo26n.pt
```

For evaluation, reserve complete independent collection runs rather than
randomly splitting adjacent frames from the same flight.

## Licensing

The recorded experiment used Ultralytics YOLO. No checkpoint is distributed
here. Ultralytics states that its software and models are available under
AGPL-3.0 or an Enterprise license. Review `LICENSE` and
`THIRD_PARTY_NOTICES.md` before use in an organization or redistribution of
weights produced with Ultralytics.
