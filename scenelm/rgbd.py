"""Registered RGB-D input and camera geometry. Depth is z, not ray distance."""

import json
from pathlib import Path

import numpy as np
from PIL import Image

from .formats import _array
from .model import rgb_image


def transform(value):
    pose = np.asarray(value, dtype=float)
    if pose.shape == (3, 4):
        pose = np.vstack([pose, [0, 0, 0, 1]])
    pose = _array(pose, (4, 4), "T_w2c")
    rotation = pose[:3, :3]
    if (
        not np.allclose(pose[3], [0, 0, 0, 1])
        or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4)
        or not np.isclose(np.linalg.det(rotation), 1, atol=1e-4)
    ):
        raise ValueError("Expected a rigid world-to-camera transform")
    return pose


class Camera:
    def __init__(self, depth, K, T_w2c):
        self.depth = np.asarray(depth)
        if self.depth.ndim != 2 or min(self.depth.shape) < 2 or self.depth.dtype.kind != "f":
            raise ValueError("Expected H x W floating-point z-depth")
        self.K = _array(K, (3, 3), "K")
        if (
            min(self.K[0, 0], self.K[1, 1]) <= 0
            or not np.allclose(self.K[2], [0, 0, 1])
            or abs(np.linalg.det(self.K)) < 1e-12
        ):
            raise ValueError("Invalid camera intrinsics")
        self.pose = transform(T_w2c)
        self.size = np.array(self.depth.shape[::-1]) - 1

    def sample(self, uv):
        u, v = np.rint(uv).astype(int)
        return float(self.depth[v, u])

    def lift(self, uv):
        z = self.sample(uv)
        if not np.isfinite(z) or z <= 0:
            return None
        camera = np.linalg.solve(self.K, [*np.rint(uv), 1.0]) * z
        return self.pose[:3, :3].T @ (camera - self.pose[:3, 3])

    def visible(self, xyz, abs_tol):
        camera = self.pose[:3, :3] @ xyz + self.pose[:3, 3]
        if camera[2] <= 0:
            return None
        uv = (self.K @ camera)[:2] / camera[2]
        if not np.all((uv >= 0) & (uv <= self.size)):
            return None
        z = self.sample(uv)
        if np.isfinite(z) and z > 0 and abs(z - camera[2]) < max(abs_tol, 0.05 * max(camera[2], z)):
            return uv
        return None


def _depth(data, scale):
    values = np.asarray(data)
    if values.dtype.kind not in "uif":
        raise ValueError("Depth must be a numeric array")
    if scale is None:
        scale = 0.001 if values.dtype.kind in "ui" else 1.0
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Depth scale must be a positive multiplier")
    return values.astype(np.float32) * scale


def _pose(data, index=None):
    keys = [key for key in ("T_w2c", "T_c2w") if key in data]
    if len(keys) != 1:
        raise ValueError("Provide exactly one of T_w2c or T_c2w")
    key = keys[0]
    value = data[key] if index is None else data[key][index]
    pose = transform(value)
    return pose if key == "T_w2c" else np.linalg.inv(pose)


def depth_unit(path):
    """Calibrated recordings default to metres. Estimated geometry declares its scale."""
    metadata = Path(path) / "metadata.json"
    return json.loads(metadata.read_text()).get("depth_unit", "m") if metadata.is_file() else "m"


def read_rgbd(path: Path, depth_scale=None):
    """Yield (RGB image, depth, intrinsics, world-to-camera) in capture order."""
    path = Path(path)
    if path.suffix.lower() == ".npz" and path.is_file():
        with np.load(path, allow_pickle=False) as source:
            arrays = {key: source[key] for key in ("rgb", "depth", "K", "T_w2c", "T_c2w") if key in source}
        if not {"rgb", "depth", "K"} <= arrays.keys():
            raise ValueError("Expected rgb, depth and K arrays in the NPZ")
        n = len(arrays["rgb"])
        K = arrays["K"]
        if not n or any(len(v) != n for k, v in arrays.items() if k != "K" or K.ndim != 2):
            raise ValueError("RGB, depth, calibration and pose counts must agree and be nonzero")
        for i in range(n):
            yield (
                rgb_image(arrays["rgb"][i]),
                _depth(arrays["depth"][i], depth_scale),
                K if K.ndim == 2 else K[i],
                _pose(arrays, i),
            )
        return

    if not (path / "camera.json").is_file():
        raise ValueError("Expected a sequence with camera.json, frames/ and depth/, or an RGB-D .npz file")
    camera = json.loads((path / "camera.json").read_text())
    if not camera["frames"]:
        raise ValueError("Camera file has no frames")
    for key in sorted(camera["frames"], key=int):
        if not key.isascii() or not key.isdigit():
            raise ValueError("Frame IDs must be numeric")
        frame = camera["frames"][key]
        color = path / "frames" / f"{key}.jpg"
        if not color.exists():
            color = color.with_suffix(".png")
        depth_path = path / "depth" / f"{key}.npy"
        if depth_path.exists():
            array = np.load(depth_path, allow_pickle=False)
        else:
            with Image.open(depth_path.with_suffix(".png")) as png:
                array = np.asarray(png)
        if array.shape != (camera["height"], camera["width"]):
            raise ValueError(f"Depth dimensions differ from camera.json at frame {key}")
        yield rgb_image(color), _depth(array, depth_scale), frame["K"], _pose(frame)
