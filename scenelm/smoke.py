"""A synthetic RGB-D, scene and training example. No model or external data required."""

import json
from pathlib import Path

import numpy as np
from PIL import Image

from oval.packed import records
from scenelm.formats import read_scene, world_point


def _write(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, allow_nan=False) + "\n", encoding="utf-8")


def make_example(directory: Path) -> None:
    """Write a new fixture without overwriting an existing example."""
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "frames").mkdir()
    (directory / "depth").mkdir()
    rgb = np.zeros((8, 8, 3), dtype=np.uint8)
    rgb[2:7, 2:7, 0] = 240
    Image.fromarray(rgb).save(directory / "frames/000000.jpg", quality=100, subsampling=0)
    np.save(directory / "depth/000000.npy", np.full((8, 8), 2, dtype=np.float32))
    frame = {
        "K": [[8, 0, 4], [0, 8, 4], [0, 0, 1]],
        "T_w2c": [[1, 0, 0, -1], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
    }
    _write(directory / "camera.json", {"width": 8, "height": 8, "frames": {"000000": frame}})
    _write(directory / "metadata.json", {"version": 1, "depth_unit": "m", "n_frames": 1})
    _write(
        directory / "scene_state.json",
        [
            {
                "id": "box-1",
                "label": "box",
                "description": "red box",
                "xyz_world": [1, 0, 2],
                "first_seen_frame": 0,
                "last_seen_frame": 0,
                "seen_frames": [0],
                "first_seen_uv": [4, 4],
                "last_seen_uv": [4, 4],
                "n_observations": 1,
            }
        ],
    )
    _write(
        directory / "packed.jsonl",
        {
            "version": 1,
            "image": "frames/000000.jpg",
            "dataset_name": "synthetic",
            "objects": [{"l": "box", "u": [500, 500], "s": "red box"}],
            "removed_objects": [{"l": "chair", "u": [100, 100]}],
            "skipped_objects": [{"l": "box", "u": [505, 505], "reason": "Duplicate"}],
        },
    )


def check_example(directory: Path) -> dict:
    (row,) = records(directory / "packed.jsonl", directory)
    (obj,) = read_scene(directory / "scene_state.json")
    point = world_point(directory, 0, 4, 4)
    if not np.allclose(point, obj["xyz_world"]) or not np.allclose(point, [1, 0, 2]):
        raise ValueError("Unexpected world coordinates")
    if row["objects"][0]["l"] != obj["label"] or row["objects"][0]["u"] != [500, 500]:
        raise ValueError("Packed object and scene disagree")
    return {"synthetic_xyz": point.tolist()}
