"""Incremental SceneLM mapping for streams and recorded RGB-D."""

import json
from pathlib import Path

import numpy as np

from .model import SceneLM, rgb_image, valid_point
from .rgbd import Camera


class SceneGraphBuilder:
    """Map one registered RGB-D frame at a time with a reusable SceneLM instance."""

    def __init__(self, model: SceneLM, *, depth_unit="m"):
        if depth_unit not in ("m", "relative"):
            raise ValueError("depth_unit must be m or relative")
        self.model = model
        self.depth_unit = depth_unit
        self.reset()

    def reset(self):
        self.scene_state = []
        self.last_step = None
        self.n_frames_processed = 0
        self._next_id = 1

    def _context(self, camera):
        visible = []
        # A fixed tolerance in metres only applies to metric input.
        abs_tol = 0.25 if self.depth_unit == "m" else 0
        for original in self.scene_state:
            uv = camera.visible(original["xyz_world"], abs_tol)
            if uv is None:
                continue
            norm = np.rint(uv / camera.size * 1000).astype(int).tolist()
            visible.append((original, uv, norm))
        band = 40 if self.model.order == "structured_quantized_40" else 1
        visible.sort(key=lambda item: (item[2][1] // band, item[2][0]))
        rows = [
            {"id": i, "l": obj["label"], "u": norm, "s": obj["description"] or ""}
            for i, (obj, _, norm) in enumerate(visible, 1)
        ]
        return visible, rows

    def process_frame(self, rgb, depth, K, pose_w2c):
        """Return the current scene. Both requests see the same projected, ordered context."""
        image = rgb_image(rgb)
        camera = Camera(depth, K, pose_w2c)
        visible, context = self._context(camera)
        detections = self.model.detect(image, context)
        edits = self.model.edit(image, context) if context else []
        index = self.n_frames_processed
        for obj, uv, _ in visible:
            n = obj["n_observations"]
            obj["xyz_world"] = ((np.asarray(obj["xyz_world"]) * n + camera.lift(uv)) / (n + 1)).tolist()
            obj["n_observations"] += 1
            obj["last_seen_frame"] = index
            obj["last_seen_uv"] = uv.tolist()
            obj["seen_frames"].append(index)

        removed, edited, added = set(), set(), []
        for action in edits:
            cid = action.get("id")
            if isinstance(cid, str) and cid.isdecimal():
                cid = int(cid)
            if type(cid) is not int or not 1 <= cid <= len(visible):
                continue
            obj = visible[cid - 1][0]
            oid = obj["id"]
            if oid in removed:
                continue
            if action.get("remove") is True:
                removed.add(oid)
                continue
            if isinstance(action.get("l"), str) and action["l"].strip():
                obj["label"] = action["l"].strip()
                edited.add(oid)
            if valid_point(action.get("u")):
                uv = camera.size * action["u"] / 1000
                xyz = camera.lift(uv)
                if xyz is not None:
                    obj.update(xyz_world=xyz.tolist(), last_seen_uv=uv.tolist(), n_observations=1)
                    edited.add(oid)

        self.scene_state = [obj for obj in self.scene_state if obj["id"] not in removed]
        for detection in detections:
            uv = camera.size * detection["object_uv"] / 1000
            xyz = camera.lift(uv)
            if xyz is None:
                continue
            oid = str(self._next_id)
            self._next_id += 1
            self.scene_state.append(
                {
                    "id": oid,
                    "label": detection["label"],
                    "description": detection["description"],
                    "xyz_world": xyz.tolist(),
                    "first_seen_frame": index,
                    "last_seen_frame": index,
                    "first_seen_uv": uv.tolist(),
                    "last_seen_uv": uv.tolist(),
                    "seen_frames": [index],
                    "n_observations": 1,
                }
            )
            added.append(oid)
        self.n_frames_processed += 1
        self.last_step = {
            "frame_idx": index,
            "context_ids": [obj["id"] for obj, _, _ in visible],
            "added": added,
            "edited": sorted(edited - removed),
            "removed": sorted(removed),
            "invalid_depth": len(detections) - len(added),
            "n_total_after": len(self.scene_state),
        }
        return self.scene_state

    def save(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "scene_state.json").write_text(json.dumps(self.scene_state, indent=2, allow_nan=False) + "\n")
        (directory / "scene_metadata.json").write_text(
            json.dumps(
                {
                    "version": 1,
                    "depth_unit": self.depth_unit,
                    "n_frames": self.n_frames_processed,
                },
                indent=2,
            )
            + "\n"
        )
