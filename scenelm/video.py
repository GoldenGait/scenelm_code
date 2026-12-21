"""Sample video with FFmpeg, estimate poses and depth, and align overlapping DA3 windows."""

import gc
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
from PIL import Image

from .alignment import apply_similarity_to_w2c, estimate_world_similarity
from .rgbd import Camera, transform

DEPTH_MODELS = {
    "small": ("depth-anything/DA3-SMALL", "e08cab65ca0ec38e7826075418411ab90cab4da3"),
    "nested": ("depth-anything/DA3NESTED-GIANT-LARGE-1.1", "b2359bdf726fb44ef62acca04d629dcf158053e7"),
}


def _sample(video, folder, fps, limit):
    binary = shutil.which("ffmpeg")
    if not binary:
        try:
            import imageio_ffmpeg
        except ImportError as exc:
            raise RuntimeError("Install FFmpeg or the video extra") from exc
        binary = imageio_ffmpeg.get_ffmpeg_exe()
    command = [
        binary,
        "-nostdin",
        "-loglevel",
        "error",
        "-i",
        str(video.resolve()),
        "-map_metadata",
        "-1",
        "-vf",
        f"fps={fps}:round=up",
        "-q:v",
        "2",
        "-start_number",
        "0",
    ]
    if limit:
        command.extend(["-frames:v", str(limit)])
    subprocess.run([*command, str(folder / "%06d.jpg")], check=True)
    paths = sorted(folder.glob("*.jpg"))
    if len(paths) < 2:
        raise ValueError("Video needs at least two sampled frames. Increase --fps or use the image command.")
    return paths


def _load_depth(name, device):
    try:
        import torch
        from depth_anything_3.api import DepthAnything3
    except ImportError as exc:
        raise RuntimeError("Install the video extra with pip install -e '.[video]'") from exc
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    repo, revision = DEPTH_MODELS[name]
    return DepthAnything3.from_pretrained(repo, revision=revision).to(device).eval()


def _estimate(paths, directory, model, chunk_size, overlap, resolution):
    frames = {}
    poses = []
    width = height = None
    # Shift the last window back so it has the full set of views whenever possible.
    starts = list(range(0, max(1, len(paths) - chunk_size + 1), chunk_size - overlap))
    if starts[-1] + chunk_size < len(paths):
        starts.append(len(paths) - chunk_size)
    for start in starts:
        images = []
        for path in paths[start : start + chunk_size]:
            with Image.open(path) as image:
                images.append(image.convert("RGB"))
        prediction = model.inference(images, ref_view_strategy="middle", process_res=resolution)
        extrinsics = [transform(matrix) for matrix in prediction.extrinsics]
        if len(extrinsics) != len(images):
            raise ValueError("DA3 returned an unexpected number of poses")
        common = len(poses) - start
        scale = 1.0
        if common:
            scale, rotation, translation = estimate_world_similarity(extrinsics[:common], poses[start:])
            extrinsics = [apply_similarity_to_w2c(pose, scale, rotation, translation) for pose in extrinsics]
        for i in range(common, len(images)):
            key = f"{start + i:06d}"
            depth = np.asarray(prediction.depth[i], dtype=np.float32) * scale
            camera = Camera(depth, prediction.intrinsics[i], extrinsics[i])
            if width is not None and depth.shape != (height, width):
                raise ValueError("Depth resolution changed within the sequence")
            height, width = depth.shape
            np.save(directory / "depth" / f"{key}.npy", depth, allow_pickle=False)
            poses.append(camera.pose)
            frames[key] = {"K": camera.K.tolist(), "T_w2c": camera.pose.tolist()}
    return {"width": width, "height": height, "frames": frames}


def prepare_video(
    video, output, *, fps=1.0, limit=0, depth_model="small", device="auto", chunk_size=8, overlap=3, resolution=504
):
    """Return a reusable geometry directory. Never reuse another input's geometry."""
    video, output = Path(video), Path(output)
    if not np.isfinite(fps) or fps <= 0 or limit < 0 or not 2 <= overlap < chunk_size or resolution < 56:
        raise ValueError("Require fps > 0, limit >= 0, 2 <= overlap < chunk_size and resolution >= 56")
    digest = hashlib.sha256()
    with video.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    recipe = {
        "video_sha256": digest.hexdigest(),
        "fps": fps,
        "limit": limit,
        "model": DEPTH_MODELS[depth_model][0],
        "revision": DEPTH_MODELS[depth_model][1],
        "chunk_size": chunk_size,
        "overlap": overlap,
        "resolution": resolution,
        "alignment": "pose_aware_sim3",
        "reference": "middle",
    }
    if output.exists():
        meta = output / "metadata.json"
        if meta.is_file():
            previous = json.loads(meta.read_text())
            if (
                previous.get("recipe") == recipe
                and (output / "camera.json").is_file()
                and all(
                    (output / "frames" / f"{i:06d}.jpg").is_file() and (output / "depth" / f"{i:06d}.npy").is_file()
                    for i in range(previous["n_frames"])
                )
            ):
                return output
        raise ValueError("Geometry directory is incomplete or settings changed. Choose a new --output.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        directory = Path(tmp) / "geometry"
        (directory / "frames").mkdir(parents=True)
        (directory / "depth").mkdir()
        paths = _sample(video, directory / "frames", fps, limit)
        # Keep third-party progress logs separate from the CLI JSON result.
        with redirect_stdout(sys.stderr):
            model = _load_depth(depth_model, device)
            try:
                camera = _estimate(paths, directory, model, chunk_size, overlap, resolution)
            finally:
                del model
                gc.collect()
                torch = sys.modules.get("torch")
                if torch and torch.cuda.is_available():
                    torch.cuda.empty_cache()
        metadata = {
            "version": 1,
            "depth_unit": "m" if depth_model == "nested" else "relative",
            "n_frames": len(paths),
            "recipe": recipe,
        }
        (directory / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        (directory / "camera.json").write_text(json.dumps(camera, allow_nan=False) + "\n")
        directory.rename(output)
    return output
