"""Point-in-box retrieval, with one vote per locked query."""

import math
from collections import Counter

import numpy as np


def first_hit(ranked, box):
    """Mirror the evaluation's float32 box arithmetic, including the zero-inflation round trip."""
    bounds = np.asarray([box.bbox_min, box.bbox_max], dtype=np.float32)
    if bounds.shape != (2, 3) or not np.isfinite(bounds).all() or (bounds[0] > bounds[1]).any():
        raise ValueError("Invalid ground-truth AABB")
    center = (bounds[0] + bounds[1]) * 0.5
    half = (bounds[1] - bounds[0]) * 0.5
    candidates = np.asarray([[r["bbox_min"], r["bbox_max"]] for r in ranked], dtype=np.float32)
    if (
        candidates.shape != (len(ranked), 2, 3)
        or not np.isfinite(candidates).all()
        or (candidates[:, 0] > candidates[:, 1]).any()
    ):
        raise ValueError("Invalid candidate AABB")
    points = (candidates[:, 0] + candidates[:, 1]) * 0.5
    inside = np.all((points >= center - half) & (points <= center + half), axis=1)
    hits = np.flatnonzero(inside)
    return int(hits[0]) + 1 if hits.size else 0


def score(records, expected, load_boxes):
    """Require exact UID, scene and target coverage. Invalid predictions cannot reduce the denominator."""
    if not expected:
        raise ValueError("Empty query set")
    seen = set()
    boxes = {}
    ranks = Counter()
    for record in records:
        uid = record["uid"]
        if uid not in expected or uid in seen:
            raise ValueError(f"Unexpected or duplicate query {uid}")
        seen.add(uid)
        scene, target = expected[uid]
        if (record.get("scan_id") or record.get("scene_id")) != scene or int(record["target_id"]) != target:
            raise ValueError(f"Wrong scene or target for {uid}")
        ranked = record.get("ranked")
        if record.get("error") or not isinstance(ranked, list) or not 1 <= len(ranked) <= 20:
            raise ValueError(f"Invalid or failed ranking for {uid}")
        if scene not in boxes:
            boxes[scene] = load_boxes(scene)
        if target not in boxes[scene]:
            raise ValueError(f"Missing ground truth for {uid}")
        ranks[first_hit(ranked, boxes[scene][target])] += 1
    n = len(seen)
    if n != len(expected):
        raise ValueError(f"Missing {len(expected) - n} of {len(expected)} queries")

    def recall(k):
        return sum(count for rank, count in ranks.items() if 0 < rank <= k) / n

    return {
        "queries": n,
        "acc@1": recall(1),
        "recall@5": recall(5),
        "recall@10": recall(10),
        "mrr": math.fsum(count / rank for rank, count in ranks.items() if rank) / n,
        "frac_top1_inside": recall(1),
    }
