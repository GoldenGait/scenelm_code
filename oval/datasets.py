"""Training image discovery. Every adapter yields dataset-relative paths."""

import json
from itertools import islice
from pathlib import Path

from scenelm.reference import split_members

from .recipe import REFERENCE

DATASETS = sorted({"folder", *(entry["dataset"] for entry in REFERENCE["inputs"])})
PATTERNS = {
    "folder": "**/*",
    "coco2017": "{split}2017/*.jpg",
    "navila": "full_train/raw_frames/*/*",
    "grandtourfrontier": "RGB_rectified/*.png",
}
SEQUENCES = {
    "scannet": "scans/{sequence}/color/*.jpg",
    "hm3d": "{sequence}/color/*.jpg",
    "matterport3d": "v1/scans/{sequence}/undistorted_color_images/*.jpg",
}
MIME = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp"}


def paths(root, dataset, split):
    if dataset in SEQUENCES:
        if dataset in {"scannet", "hm3d"}:
            names = split_members(dataset)["train"]
        else:
            names = Path(__file__).with_name(dataset + ".txt").read_text().splitlines()
        for name in sorted(names):
            for p in sorted(root.glob(SEQUENCES[dataset].format(sequence=name))):
                yield p.relative_to(root).as_posix()
    elif dataset == "nuimages":
        tables = root / "v1.0-train"
        keys = {s["key_camera_token"] for s in json.loads((tables / "sample.json").read_text())}
        samples = [s["filename"] for s in json.loads((tables / "sample_data.json").read_text()) if s["token"] in keys]
        if len(samples) != len(keys):
            raise ValueError("Incomplete nuImages key-camera table")
        yield from sorted(samples)
    elif dataset in {"nuscenes", "sunrgbd"}:
        filename = "train13.txt" if dataset == "sunrgbd" else "train-images.txt"
        for line in (root / filename).read_text().splitlines():
            if line.strip():
                yield line.split()[0] if dataset == "sunrgbd" else line.strip()
    else:
        for p in sorted(root.glob(PATTERNS[dataset].format(split=split))):
            if p.suffix.lower() in MIME and p.is_file():
                yield p.relative_to(root).as_posix()


def inputs(root, dataset, split, limit, shard, shards):
    if not root.is_dir():
        raise ValueError("Expected a data directory")
    if limit < 0 or not 0 <= shard < shards:
        raise ValueError("Require limit >= 0 and 0 <= shard < shards")
    selected = islice(paths(root, dataset, split), limit or None)
    yield from islice(selected, shard, None, shards)
