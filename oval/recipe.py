"""Settings shared by the generation stages and the local run manifest."""

import json
from pathlib import Path

from scenelm.reference import manifest

DAM_REVISION = "503eff61db0f489c606b204d6f05cb6c5dbf5486"
YOLO_SHA256 = "11ed868fab55266727066b4dc39feaf38d412aa0b1a75dfd4ff61a7f370868b1"
PUBLIC_SHA256 = "6591e328fc0012a00beba95710d159c26b0e2dd728ee04b0c8eca1fa0ff859f2"
PROMPTS = json.loads(Path(__file__).with_name("prompts.json").read_text())
REFERENCE = manifest("oval")
JUDGE = REFERENCE["judge"]
TEXT_MODEL = "Qwen/Qwen3-8B-AWQ"


def recipe(dataset, split="train"):
    if dataset == "folder" and split == "train":
        return {
            "dataset": dataset,
            "split": split,
            "crawl_filter": True,
            "dedup_stage": "inline",
            "duplicate_verdict": "skip",
        }
    for entry in REFERENCE["inputs"]:
        if (entry["dataset"], entry["split"]) == (dataset, split):
            return entry.copy()
    raise ValueError(f"No training recipe for {dataset}/{split}")
