# Version 1 interchange formats

Generate all three examples with `python -m scenelm smoke --output outputs/example`. The directory must be new. All sample content is synthetic.

## Geometry

`metadata.json` has `version` 1, `n_frames` and `depth_unit` set to `m` or `relative`. `camera.json` stores depth width and height, and a `frames` object keyed by zero-based six-digit indices. Each frame has a 3 × 3 pinhole matrix `K` and a homogeneous 4 × 4 rigid `T_w2c` world-to-camera transform. Use the OpenCV camera convention with x right, y down, z forward.

- `frames/000000.jpg` contains registered RGB. Scale its pixel coordinates to depth resolution when sizes differ.
- `depth/000000.npy` contains a floating-point H × W array of camera-space z-depth. Pixel (u, v) indexes depth[v, u]. Invalid or nonpositive values cannot be lifted.
- Camera translations, depth and `xyz_world` must share units. A sequence in relative units needs a scale reference for metric evaluation.

For pixel (4, 4) in the example, the optical centre has depth 2. The camera is at world x = 1. Inverting the world-to-camera transform gives (1, 0, 2).

```python
from pathlib import Path
from scenelm.formats import read_scene, world_point
from oval.packed import records

root = Path("outputs/example")
print(world_point(root, 0, 4, 4))
print(read_scene(root / "scene_state.json"))
for row in records(root / "packed.jsonl", root):
    print(row["objects"])
```

## Custom RGB-D inputs

The `rgbd` command and `read_rgbd` accept the geometry directory above. For your own recordings, you can omit `metadata.json` when working in metres, use numeric frame names ordered by index, substitute PNG for RGB JPEG or depth NPY, and supply 3 × 4 poses or `T_c2w` instead of `T_w2c`. The filenames must match the keys in `camera.json`. Register colour and depth to the same field of view and orientation before running. The model uses RGB coordinates normalized to [0, 1000] and transfers them to the depth grid. Intrinsics always refer to the depth grid.

For short recordings, save a single NumPy archive. Each array must be numeric and pickle-free. The reader loads the whole archive into memory. Use a folder or a live stream for long sequences.

| Key | Shape | Contents |
| --- | --- | --- |
| `rgb` | N × H × W × 3 | RGB uint8, in capture order |
| `depth` | N × Hd × Wd | Registered z-depth, integers in mm or floats in m |
| `K` | 3 × 3 or N × 3 × 3 | Shared or per-frame pinhole intrinsics at Wd × Hd |
| `T_w2c` or `T_c2w` | N × 4 × 4 or N × 3 × 4 | Exactly one pose convention, translations in m |

```python
import numpy as np

np.savez("capture.npz", rgb=rgb, depth=depth_mm, K=intrinsics, T_c2w=camera_to_world)
```

Use `--depth-scale` to override the default multiplier applied to raw depth, e.g. `--depth-scale 0.001` for floating-point millimetres. It does not rescale pose translations. Convert Euclidean ray lengths to z-depth first. Missing, nonfinite and nonpositive depths at detection points prevent those detections from entering the map. Check `invalid_depth` in the per-frame log.

## Map

The v1 sequence metadata versions the associated map. Keep `scene_state.json` a JSON array so existing map consumers can read it. Each object has a unique nonempty string `id`, a `label`, three finite `xyz_world` numbers and inclusive zero-based `first_seen_frame` and `last_seen_frame`. The description may be null. Additional observation fields include `first_seen_uv` and `last_seen_uv` in depth pixels, `seen_frames` and `n_observations`. The CLI writes `scene_metadata.json` with version, depth unit and frame count. Each line of `steps.jsonl` summarizes the projected context, additions, edits, removals and invalid depth count for a frame. Use the original geometry to rerun inference. The reference reader checks the required fields only.

## OVAL training rows

Each UTF-8 JSONL line has `version` 1, `dataset_name`, an `image` path relative to the supplied dataset root and an `objects` array. Paths must resolve within the root. The reader accepts an empty array to retain rejection-only records. The trainer filters rows without accepted objects from the training split.

- `objects` contains accepted annotations.
- `removed_objects` contains rejected annotations for correction and removal supervision.
- `skipped_objects` contains annotations excluded from training, including unparseable judgments.

OVAL records the dataset's `duplicate_verdict` in each row. See [quality checks](oval.md#quality-checks) for how it affects supervision.

Each annotation has label `l`, normalized integer pair `u` in [0, 1000] and an optional short description `s`. Additional provenance fields may be retained. A packed `u` is independent of image resolution. The map observation fields use actual depth pixels.

The reader accepts JSONL and loads depth arrays with pickle disabled.
