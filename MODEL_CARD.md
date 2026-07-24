# BM-21 YOLO26n model card

## Summary

`BM-21_yolo26n.pt` is a two-class Ultralytics YOLO26n object-detection
checkpoint trained on images collected in a Project AirSim simulation.

It is provided as an experimental demonstration model, not as a safety-rated
perception system.

Machine-local training paths were removed from the publishing checkpoint. Its
learned tensors and class mapping were verified against the original checkpoint
after sanitization.

## Model details

| Property | Value |
|---|---|
| Task | Object detection |
| Architecture | Ultralytics YOLO26n |
| Model file | `BM-21_yolo26n.pt` |
| File size | 5,419,919 bytes |
| Classes | `class_0`, `class_1` |
| Training epochs | 130 |
| SHA-256 | `A57B0E6D48EE7E2781CA875BD4774DFFB930527DB96934CE53435B25B9674DA6` |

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

- Project AirSim demonstrations and experiments.
- Testing the included target-following controller in simulation.
- Serving as an example checkpoint for the repository workflow.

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
python train_yolo.py "converted_dataset\run_001\data.yaml"
```

For evaluation, reserve complete independent collection runs rather than
randomly splitting adjacent frames from the same flight.

## Licensing

This checkpoint was produced with Ultralytics YOLO. Ultralytics states that its
software and models are available under AGPL-3.0 or an Enterprise license.
Review `LICENSE` and `THIRD_PARTY_NOTICES.md` before redistribution or use in
an organization.
