"""Version 1 geometry and map interchange checks."""

import json
from pathlib import Path

import numpy as np
from PIL import Image


def _array(value, shape: tuple[int, ...], name: str) -> np.ndarray:
    arr = np.asarray(value)
    if arr.shape != shape or arr.dtype.kind not in "iuf" or not np.isfinite(arr).all():
        raise ValueError(f"Expected finite {name} with shape {shape}")
    return arr.astype(float)


def world_point(sequence: Path, index: int, u: int, v: int) -> np.ndarray:
    """Read one registered RGB-D frame and lift a depth pixel to world coordinates."""
    metadata = json.loads((sequence / "metadata.json").read_text(encoding="utf-8"))
    if metadata.get("version") != 1 or metadata.get("depth_unit") not in {"m", "relative"}:
        raise ValueError("Invalid geometry version or depth unit")
    camera = json.loads((sequence / "camera.json").read_text(encoding="utf-8"))
    width, height = camera["width"], camera["height"]
    if not 0 <= u < width or not 0 <= v < height:
        raise ValueError("Pixel outside depth resolution")
    if len(camera["frames"]) != metadata["n_frames"] or not 0 <= index < metadata["n_frames"]:
        raise ValueError("Invalid frame count or index")
    key = f"{index:06d}"
    frame = camera["frames"][key]
    k = _array(frame["K"], (3, 3), "K")
    if min(k[0, 0], k[1, 1]) <= 0 or not np.allclose(k[2], [0, 0, 1]) or abs(np.linalg.det(k)) < 1e-12:
        raise ValueError("Invalid camera intrinsics")
    pose = _array(frame["T_w2c"], (4, 4), "T_w2c")
    rotation = pose[:3, :3]
    if (
        not np.allclose(pose[3], [0, 0, 0, 1])
        or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5)
        or not np.isclose(np.linalg.det(rotation), 1)
    ):
        raise ValueError("Expected a rigid world-to-camera transform")
    with Image.open(sequence / "frames" / f"{key}.jpg") as rgb:
        if rgb.mode != "RGB":
            raise ValueError("Expected RGB frame")
        rgb.verify()
    depth = np.load(sequence / "depth" / f"{key}.npy", allow_pickle=False)
    if depth.shape != (height, width) or depth.dtype.kind != "f":
        raise ValueError("Expected a floating-point depth map at camera resolution")
    z = depth[v, u]
    if not np.isfinite(z) or z <= 0:
        raise ValueError("No valid depth at this pixel")
    camera_point = np.linalg.solve(k, [u, v, 1.0]) * z
    return rotation.T @ (camera_point - pose[:3, 3])


def read_scene(path: Path) -> list[dict]:
    """Preserve the list layout used by scene_state.json and FARM."""
    entries = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(entries, list):
        raise ValueError("Expected a scene array")
    ids = set()
    for obj in entries:
        if not isinstance(obj, dict) or any(
            not isinstance(obj.get(k), str) or not obj[k].strip() for k in ("id", "label")
        ):
            raise ValueError("Expected a scene ID and label")
        if obj["id"] in ids:
            raise ValueError("Duplicate scene ID")
        ids.add(obj["id"])
        _array(obj.get("xyz_world"), (3,), "xyz_world")
        if obj.get("description") is not None and not isinstance(obj["description"], str):
            raise ValueError("Invalid description")
        first, last = obj.get("first_seen_frame"), obj.get("last_seen_frame")
        if type(first) is not int or type(last) is not int or not 0 <= first <= last:
            raise ValueError("Invalid observation range")
    return entries
