"""File adapter for the separately checked-out public FARM benchmark."""

import hashlib
import json
import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .queries import REFERENCE

RECIPE = REFERENCE["retrieval"]


def configure(root):
    if not root or not (root / "src/scene_graph").is_dir():
        raise ValueError("Set FARM_ROOT or --farm to the pinned public FARM-Project checkout")
    root = root.resolve()
    # Check the actual source bytes. The same pin works in a read-only archive without Git.
    files = sorted(path.relative_to(root) for path in (root / "src/scene_graph").rglob("*.py"))
    files.extend([Path("scripts/eval_iref_vla.py"), Path("scripts/eval_referit3d_spatial.py")])
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.as_posix().encode() + b"\0" + hashlib.sha256((root / path).read_bytes()).digest())
    if digest.hexdigest() != RECIPE["source_sha256"]:
        raise ValueError(f"Expected FARM-Project commit {RECIPE['revision']}")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(root / "src"))
    import scene_graph

    if not Path(scene_graph.__file__).resolve().is_relative_to(root):
        raise ValueError("Another scene_graph installation was loaded")
    # Keep experimental predicate overrides and alternative embedding tasks out of paper runs.
    for key in (
        "FARM_ANCHOR_POOL_SIM_RATIO",
        "FARM_ANCHOR_PROXIMITY_SELECTION",
        "FARM_DIRECTIONAL_PROXIMITY_TAU",
        "FARM_DIRECTIONAL_DISTANCE_SIGMA",
        "QWEN3_EMBED_TASK",
    ):
        os.environ.pop(key, None)
    os.environ.update(RECIPE["environment"])


def check_services(parser=True):
    """Catch a missing model before FARM can silently fall back to semantic search."""
    import requests

    services = [("VLLM_EMBED", "VLLM_EMBED_MODEL", 8002)]
    if parser:
        services.append(("VLLM", "VLLM_VL_MODEL", 8000))
    for prefix, model, port in services:
        url = os.getenv(prefix + "_BASE_URL", f"http://localhost:{port}/v1").rstrip("/")
        key = os.getenv(prefix + "_API_KEY")
        response = requests.get(url + "/models", headers={"Authorization": f"Bearer {key}"} if key else {}, timeout=15)
        response.raise_for_status()
        expected = RECIPE["environment"][model]
        if expected not in {item["id"] for item in response.json()["data"]}:
            raise ValueError(f"Expected {expected} on {prefix}_BASE_URL")


def objects(rows):
    """Retain source ordering. FARM object IDs are dense indices after filtering."""
    points, captions, categories = [], [], []
    for row in rows:
        label = str(row.get("label") or "").strip()
        description = str(row.get("description") or "").strip()
        caption = ". ".join(part for part in (label, description) if part)
        try:
            point = np.asarray(row.get("xyz_world"), dtype=np.float32)
        except (TypeError, ValueError):
            continue
        if caption and point.shape == (3,) and np.isfinite(point).all():
            points.append(point)
            captions.append(caption)
            categories.append(label or caption)
    if not points:
        raise ValueError("Map contains no finite, captioned SceneLM objects")
    return np.stack(points), captions, categories


def convert(source, destination, embedder, dataset):
    import torch
    from scene_graph.scene_state_io import save_scene_state

    metadata = source.with_name("scene_metadata.json")
    if metadata.is_file() and json.loads(metadata.read_text()).get("depth_unit") == "relative":
        raise ValueError("FARM requires metric maps registered to the dataset world frame")
    rows = json.loads(source.read_text())
    if not isinstance(rows, list):
        raise ValueError("Expected a SceneLM scene_state.json array")
    points, captions, categories = objects(rows)
    n = len(points)
    vectors = np.asarray(embedder.encode_document_batch(captions), dtype=np.float32)
    if (
        vectors.shape != (n, RECIPE["embedding_dim"])
        or not np.isfinite(vectors).all()
        or np.any(np.linalg.norm(vectors, axis=1) == 0)
    ):
        raise ValueError("Missing or malformed Qwen3 document embeddings. Check the embedder service.")
    embeddings = vectors.tolist()
    # FARM reads vertical_axis from the state itself. Keep world coordinates unchanged.
    cov = torch.tensor([1, 0, 0, 1, 0, 1], dtype=torch.float32) * RECIPE["sigma_m"] ** 2
    state = dict(
        vertical_axis=RECIPE["vertical_axis_metadata"][dataset],
        means=torch.from_numpy(points),
        cov6=cov.repeat(n, 1),
        count=torch.ones(n, dtype=torch.int32),
        active=torch.ones(n, dtype=torch.bool),
        features=torch.zeros(n, 1),
        class_ids=torch.zeros(n, dtype=torch.long),
        object_id=torch.arange(n),
        object_category=categories,
        object_caption=captions,
        object_caption_decision=["scene_lm"] * n,
        object_caption_embedding=embeddings,
        object_caption_history=[[t] for t in captions],
        object_caption_embedding_history=[[v] for v in embeddings],
        object_voxel_keys_flat=torch.empty(0, dtype=torch.long),
        object_voxel_keys_offsets=torch.zeros(n + 1, dtype=torch.long),
        object_voxel_levels=torch.zeros(n, dtype=torch.int8),
    )
    save_scene_state(
        destination, state, feature_dim=1, extra_metadata={"source": "scene_lm", "scene_id": destination.stem}
    )
    print(f"{destination.stem}  {n}/{len(rows)} objects", flush=True)


@contextmanager
def prediction_states(directory, dataset, scenes):
    """Supply the correct axis to FARM, including when reusing older converted maps."""
    import torch

    axis = RECIPE["vertical_axis_metadata"][dataset]
    with TemporaryDirectory(dir=directory.parent) as tmp:
        for scene in scenes:
            path = directory / f"{scene}.pt"
            payload = torch.load(path, map_location="cpu", weights_only=True)
            state = payload.get("state", payload)
            current = state.get("vertical_axis")
            if current is not None and current != axis:
                raise ValueError(f"{scene} has vertical axis {current!r}, expected {axis!r} for {dataset}")
            dest = Path(tmp) / path.name
            if current is None:
                # Upgrade a temporary copy without re-embedding or modifying a saved state.
                state["vertical_axis"] = axis
                torch.save(payload, dest)
            else:
                dest.symlink_to(path.resolve())
        yield Path(tmp)


def predict(root, dataset, scenes, data, output):
    if dataset == "scannet":
        script = "eval_referit3d_spatial.py"
        specific = ["--no-vlm"]
    else:
        script = "eval_iref_vla.py"
        specific = ["--grounding-mode", "spatial", "--iref-vla-root", str(data / "iref_vla/HM3D")]
    command = [
        sys.executable,
        "-B",
        str(root / "scripts" / script),
        "--phase",
        "predict",
        "--predictions-path",
        str(output / "predictions.json"),
        "--uid-filter",
        str(output / "uids.json"),
        "--no-resume",
        *specific,
    ]
    for key, value in RECIPE["flags"].items():
        command.extend(["--" + key, str(value)])
    for scene in scenes:
        command.extend(["--scene", scene])
    env = dict(
        os.environ,
        # Unlike the ScanNet script, FARM's HM3D script expects its package on PYTHONPATH.
        PYTHONPATH=os.pathsep.join(filter(None, [str(root / "src"), os.getenv("PYTHONPATH")])),
        REFERIT3D_DIR=str(data / "referit3d"),
        SCANNET_SCANS_DIR=str(data / "scannet/scans"),
        IREF_VLA_ROOT=str(data / "iref_vla/HM3D"),
        PYTHONDONTWRITEBYTECODE="1",
    )
    with prediction_states(output / "states", dataset, scenes) as states:
        subprocess.run([*command, "--scenes-dir", str(states)], env=env, check=True)
