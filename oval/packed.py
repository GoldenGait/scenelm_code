"""Streaming reader for the portable OVAL JSONL training format."""

import json
from collections.abc import Iterator
from pathlib import Path


def image_path(root: Path, image: str) -> Path:
    if (
        not isinstance(image, str)
        or not image
        or Path(image).is_absolute()
        or "\\" in image
        or ".." in Path(image).parts
    ):
        raise ValueError("Expected a relative image path")
    root = root.resolve()
    path = (root / image).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Image escapes the dataset root")
    if not path.is_file():
        raise FileNotFoundError(image)
    return path


def validate(row: dict, root: Path) -> None:
    if not isinstance(row, dict) or row.get("version") != 1:
        raise ValueError("Expected packed format version 1")
    for key in ("dataset_name", "image"):
        if not isinstance(row.get(key), str) or not row[key].strip():
            raise ValueError(f"Missing {key}")
    image_path(root, row["image"])
    for key in ("objects", "removed_objects", "skipped_objects"):
        objects = row.get(key, [] if key != "objects" else None)
        if not isinstance(objects, list):
            raise ValueError(f"Expected {key} array")
        for obj in objects:
            if not isinstance(obj, dict) or not isinstance(obj.get("l"), str) or not obj["l"].strip():
                raise ValueError("Missing object label")
            if obj.get("s") is not None and not isinstance(obj["s"], str):
                raise ValueError("Invalid short description")
            uv = obj.get("u")
            if not isinstance(uv, list) or len(uv) != 2 or any(type(x) is not int or not 0 <= x <= 1000 for x in uv):
                raise ValueError("Expected integer [u, v] in 0..1000")


def records(path: Path, dataset_root: Path) -> Iterator[dict]:
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
                validate(row, dataset_root)
            except (ValueError, OSError) as exc:
                raise ValueError(f"{path.name} line {number} — {exc}") from exc
            yield row
