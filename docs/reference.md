# SceneLM v1.0 reference

## Models

[models.json](../scenelm/reference/v1/models.json) lists the public checkpoints, revisions, prompts and checksums. SceneLM sets `min_pixels=784` and `max_pixels=100352` for every size. Set these explicitly when serving the model yourself, including 8B.

Inspect a local checkpoint or verify an unmodified v1.0 download. Replace `2B` with your model size.

```bash
scenelm metadata 2B --checkpoint "$CHECKPOINT_DIR"
scenelm verify 2B "$CHECKPOINT_DIR"
```

## Dataset splits and geometry

`scenelm reference` checks the [ScanNet](../scenelm/reference/v1/scannet.csv) and [HM3D](../scenelm/reference/v1/hm3d.csv) splits and prints sequence and frame counts. ScanNet holds out all captures of the evaluation rooms. HM3D excludes all 37 IRef-VLA evaluation scenes from training.

For [FARM retrieval](../evaluation/farm/README.md), use dataset poses and 640 × 480 depth. Keep points in the benchmark world frame in metres.

| Dataset | Frame stride | Depth and poses | Up axis |
| --- | ---: | --- | --- |
| ScanNet | 20 | Divide integer depth by 1,000 | Z |
| HM3D | 4 | Convert OpenGL poses to OpenCV world-to-camera transforms | Y |

See the [FARM settings](../scenelm/reference/v1/farm.json) for per-scene frame counts and retrieval parameters.
