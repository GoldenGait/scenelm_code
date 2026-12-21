"""Read the v1 reference without loading training frameworks or remote files."""

import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).parent / "reference" / "v1"
METADATA_FILENAME = "scenelm_metadata.json"


def manifest(name: str) -> dict:
    if name not in {"models", "training", "oval", "farm"}:
        raise ValueError(f"Unknown manifest {name!r}")
    data = json.loads((ROOT / f"{name}.json").read_text(encoding="utf-8"))
    if data["version"] != 1:
        raise ValueError("Unsupported reference version")
    return data


def _read_metadata(checkpoint: Path) -> dict:
    file = checkpoint / METADATA_FILENAME
    if not file.exists():
        # Older v1.0 checkpoints used the project's original filename.
        file = checkpoint / "abzu_metadata.json"
    if not file.is_file():
        raise ValueError(f"Missing {METADATA_FILENAME}. Use a complete SceneLM v1.0 checkpoint.")
    saved = json.loads(file.read_text(encoding="utf-8"))
    if not isinstance(saved, dict):
        raise ValueError(f"Expected a JSON object in {file.name}")
    return saved


def inference_metadata(size: str | None = None, checkpoint: Path | None = None) -> dict:
    """Expose only inference fields. Refuse to mix v1 settings with a different checkpoint."""
    models = manifest("models")
    saved = _read_metadata(checkpoint) if checkpoint is not None else None
    if size is None:
        if saved is None:
            raise ValueError("Provide a model size or checkpoint")
        sizes = {model["base_model"]: name for name, model in models["models"].items()}
        size = sizes.get(saved.get("base_model"))
        if size is None:
            raise ValueError("Unrecognized SceneLM v1.0 base model")
    model = models["models"][size]
    training = manifest("training")
    expected = {
        **models["inference"],
        "base_model": model["base_model"],
        "shuffle_object_order": training["profiles"][size]["shuffle_object_order"],
        "edit_task_weight": training["common"]["edit_task_weight"],
    }
    if saved is not None:
        for key, value in expected.items():
            if saved.get(key) != value:
                raise ValueError(f"Missing or incompatible checkpoint field {key}")
    return expected


def verify_checkpoint(size: str, directory: Path) -> None:
    """Stream the v1 source checkpoint files without loading the model or unpickling anything."""
    inference_metadata(size, directory)
    for filename, expected in manifest("models")["models"][size]["sha256"].items():
        digest = hashlib.sha256()
        with (directory / filename).open("rb") as stream:
            for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(f"Checkpoint checksum mismatch for {filename}")


def split_members(dataset: str) -> dict[str, set[str]]:
    """Load scene IDs and check training membership against the FARM exclusions."""
    reference = manifest("farm")
    frames = reference["geometry"][dataset]["frames"]
    members = {"train": set(), "val": set()}
    with (ROOT / f"{dataset}.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            scene, split = row["sequence"], row["split"]
            if not scene or split not in members or scene in members["train"] or scene in members["val"]:
                raise ValueError(f"Invalid or duplicate split entry {scene}")
            members[split].add(scene)
    if dataset == "scannet":
        rooms = {scan.split("_")[0] for scan in frames}
        overlap = {scan for scan in members["train"] if scan.split("_")[0] in rooms}
        if not frames.keys() <= members["val"]:
            raise ValueError("Missing FARM ScanNet validation scan")
    else:
        exclusions = set(reference["hm3d_exclude"])
        if not frames.keys() <= exclusions:
            raise ValueError("Incomplete HM3D exclusions")
        overlap = exclusions.intersection(members["train"])
    if overlap:
        raise ValueError(f"Training contains held-out sequences {sorted(overlap)}")
    return members


def summary() -> dict:
    packs = manifest("oval")
    training = manifest("training")
    if packs["dataset_use"] != training["common"]["dataset_use"]:
        raise ValueError("Training source mismatch")
    splits = {
        dataset: {name: len(ids) for name, ids in split_members(dataset).items()} for dataset in ("scannet", "hm3d")
    }
    return {
        "model": manifest("models")["reference_model"],
        "splits": splits,
        "farm_frames": {k: sum(v["frames"].values()) for k, v in manifest("farm")["geometry"].items()},
    }
