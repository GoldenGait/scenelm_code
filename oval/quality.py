"""Judge each label and point, then separate accepted, rejected and skipped objects."""

import base64
import json
import re
from concurrent.futures import ThreadPoolExecutor

from .recipe import JUDGE


def decision(text):
    """Parse the binary judge's JSON, including a fenced response or single-item array."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S | re.I).strip()
    decoder = json.JSONDecoder()
    for start in reversed([i for i, ch in enumerate(text) if ch == "{"]):
        try:
            row, _ = decoder.raw_decode(text[start:])
        except ValueError:
            continue
        if isinstance(row, dict) and type(row.get("ok")) is bool:
            return ("good" if row["ok"] else "bad"), str(row.get("reason", ""))
    # The training parser also recovered explicit verdicts in truncated JSON
    # and boolean literals with Python capitalization.
    flag = re.search(r'"ok"\s*:\s*(true|false)\b', text, re.I)
    if flag:
        reason = re.search(r'"reason"\s*:\s*"((?:\\.|[^"\\])*)', text, re.S)
        return ("good" if flag[1].lower() == "true" else "bad"), reason[1].strip() if reason else ""
    raise ValueError("Missing binary point-label verdict")


def judge_one(client, model, uri, obj):
    x, y = obj["u"]
    prompt = JUDGE["user_template"].format(label=obj["l"], x=x, y=y)
    messages = [
        {"role": "system", "content": JUDGE["system_prompt"]},
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": uri}},
                {"type": "text", "text": prompt},
            ],
        },
    ]
    for attempt in range(JUDGE["per_object_retries"]):
        try:
            response = client(
                model=model,
                messages=messages,
                max_tokens=JUDGE["per_object_max_tokens"],
                temperature=JUDGE["temperature"],
                top_p=JUDGE["top_p"],
            )
            verdict, reason = decision(response)
            break
        except ValueError:
            verdict, reason = "skip", "parse_failure"
        except OSError:
            if attempt + 1 == JUDGE["per_object_retries"]:
                raise
    return dict(obj, verdict=verdict, reason=reason)


def deduplicate(rows, duplicate_verdict):
    """Greedy, non-transitive suppression. Only a surviving good point can suppress another."""
    result = [dict(row) for row in rows]
    threshold = JUDGE["dedup_distance_thresh_norm"] ** 2
    survivors = {}
    for obj in sorted(result, key=lambda o: o["id"]):
        if obj["verdict"] != "good":
            continue
        anchors = survivors.setdefault(obj["l"].strip().lower(), [])
        x, y = obj["u"]
        for other in anchors:
            a, b = other["u"]
            if (x - a) ** 2 + (y - b) ** 2 <= threshold:
                obj.update(verdict=duplicate_verdict, reason="Duplicate", duplicate_of=other["id"])
                break
        else:
            anchors.append(obj)
    return result


def judge(client, model, image_bytes, mime, objects, settings, workers):
    if not objects:
        return []
    uri = f"data:{mime};base64," + base64.b64encode(image_bytes).decode("ascii")
    # Request in spatial order but retain the wrapped-sample IDs for suppression and packing.
    objects = sorted(objects, key=lambda o: (o["u"][1], o["u"][0]))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(lambda obj: judge_one(client, model, uri, obj), objects))
    if settings["dedup_stage"] == "inline":
        return deduplicate(rows, settings["duplicate_verdict"])
    return rows


def pack(image, settings, objects, judgments):
    by_id = {o["id"]: o for o in judgments}
    if len(by_id) != len(judgments) or len(objects) != len(judgments):
        raise ValueError("Incomplete or duplicate judgment IDs")
    for i, obj in enumerate(objects):
        if obj["id"] != i or i not in by_id or any(by_id[i][k] != obj[k] for k in ("l", "u", "s")):
            raise ValueError("Mismatched judgment and source object")
    if not objects:
        return None
    rows = [by_id[i] for i in range(len(objects))]
    if settings["dedup_stage"] == "postprocess":
        rows = deduplicate(rows, settings["duplicate_verdict"])
    record = {
        "version": 1,
        "dataset_name": settings["dataset"],
        "split": settings["split"],
        "image": image,
        "duplicate_verdict": settings["duplicate_verdict"],
        "objects": [],
        "removed_objects": [],
        "skipped_objects": [],
    }
    buckets = {"good": "objects", "bad": "removed_objects", "skip": "skipped_objects"}
    for obj in rows:
        record[buckets[obj["verdict"]]].append({k: v for k, v in obj.items() if k != "verdict"})
    return record
