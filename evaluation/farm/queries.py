"""Recover the exact paper split from local datasets without bundling annotations."""

import hashlib
import json
from pathlib import Path

from scenelm.reference import manifest

REFERENCE = manifest("farm")


def select(rows, spec):
    """Resolve zero-based positions in the lexicographically sorted UID population."""
    targets = {row.uid: int(row.target_id) for row in rows}
    ids = sorted(targets)
    if len(targets) != len(rows) or len(ids) != spec["population"]:
        raise ValueError("Incorrect query population. Check the input dataset version and files.")
    indices = spec["indices"]
    chosen = ids if indices == "all" else [ids[i] for i in indices]
    digest = hashlib.sha256("\n".join(chosen).encode()).hexdigest()
    if digest != spec["sha256"]:
        raise ValueError("Query selection differs from the paper. Check dataset and CSV ordering.")
    return {uid: targets[uid] for uid in chosen}


def split(dataset):
    selectors = json.loads(Path(__file__).with_name(dataset + ".json").read_text())
    if selectors.keys() != REFERENCE["geometry"][dataset]["frames"].keys():
        raise ValueError("Unexpected benchmark scenes")
    return selectors


def queries(dataset, data, scenes):
    selectors = split(dataset)
    expected = {}
    if dataset == "scannet":
        from scene_graph.eval.referit3d.dataset import load_all

        root = data / "referit3d"
        scans = {scene: [] for scene in scenes}
        for row in load_all(nr3d_path=root / "nr3d.csv", sr3d_path=root / "sr3d+.csv"):
            if row.scan_id in scans:
                scans[row.scan_id].append(row)
    else:
        from scene_graph.eval.iref_vla.dataset import load_scene_statements
    for scene in scenes:
        rows = (
            scans[scene] if dataset == "scannet" else load_scene_statements(scene, dataset_root=data / "iref_vla/HM3D")
        )
        for uid, target in select(rows, selectors[scene]).items():
            if uid in expected:
                raise ValueError(f"Duplicate query {uid}")
            expected[uid] = (scene, target)
    if len(scenes) == len(selectors):
        digest = hashlib.sha256("\n".join(sorted(expected)).encode()).hexdigest()
        if (
            digest != REFERENCE["retrieval"]["uid_sha256"][dataset]
            or len(expected) != REFERENCE["point_in_box"][dataset]["queries"]
        ):
            raise ValueError("Incomplete or altered benchmark split")
    return expected


def ground_truth(dataset, data, scene):
    if dataset == "scannet":
        from scene_graph.eval.referit3d.scannet_gt import load_scene_gt

        # Read the mesh and segmentation directly. Do not load pickled caches or write next to scans.
        return load_scene_gt(scene, scans_dir=data / "scannet/scans", use_cache=False)
    from scene_graph.eval.iref_vla.iref_vla_gt import load_scene_objects

    return load_scene_objects(scene, dataset_root=data / "iref_vla/HM3D")
