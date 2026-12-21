"""Lazy, indexed OVAL inputs and the v1 per-file resampling policy."""

import hashlib
import json
import random
import warnings
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from oval.packed import validate
from oval.recipe import REFERENCE as OVAL

from .tasks import build_messages

DUPLICATE_VERDICTS = {(row["dataset"], row["split"]): row["duplicate_verdict"] for row in OVAL["inputs"]}
DATASETS = "nuscenes navila grandtourfrontier coco2017 nuimages sunrgbd matterport3d hm3d scannet".split()


@dataclass(frozen=True)
class Pack:
    name: str
    path: Path
    images: Path
    split: str | None = None


def inputs(args):
    if args.pack:
        val = [Pack("custom", args.val_pack, args.images)] if getattr(args, "val_pack", None) else []
        return [Pack("custom", args.pack, args.images)], val
    if getattr(args, "val_pack", None):
        raise ValueError("--val-pack goes with --pack")
    train, val = [], []
    for name in DATASETS:
        for split in ["train", "unlabeled"] if name == "coco2017" else ["train"]:
            train.append(Pack(name, args.packs / name / split / "packed.jsonl", args.images / name, split))
        path = args.packs / name / "val" / "packed.jsonl"
        if path.is_file():
            val.append(Pack(name, path, args.images / name, "val"))
    return train, val


def check_origin(pack, row):
    if pack.split is not None and (row.get("dataset_name"), row.get("split")) != (pack.name, pack.split):
        raise ValueError(f"Expected {pack.name}/{pack.split} in {pack.path}")
    expected = DUPLICATE_VERDICTS.get((pack.name, pack.split))
    if expected and row.get("duplicate_verdict") != expected:
        raise ValueError(f"Expected OVAL duplicate_verdict={expected} for {pack.name}/{pack.split}")


def index_packs(packs, config, rng, validation=False, digests=None):
    # Balance by raw logical dataset size. COCO's two files share a multiplier.
    counts = Counter()
    chunks = []
    for index, pack in enumerate(packs):
        digest = hashlib.sha256()
        entries = []
        with pack.path.open("rb") as stream:
            while True:
                offset = stream.tell()
                line = stream.readline()
                if not line:
                    break
                try:
                    digest.update(line)
                    row = json.loads(line)
                    validate(row, pack.images)
                    check_origin(pack, row)
                except (OSError, ValueError) as exc:
                    raise ValueError(f"{pack.path} line {len(entries) + 1} — {exc}") from exc
                entries.append((index, offset, bool(row["objects"])))
        if not entries and not validation:
            raise ValueError(f"Empty training file {pack.path}")
        if digests is not None:
            digests.append(digest.hexdigest())
        counts[pack.name] += len(entries)
        chunks.append(entries)
    rows = []
    for pack, chunk in zip(packs, chunks):
        if validation:
            rate = 0.2 if pack.split else 1.0
        elif config["dataset_balance"] == "uniform":
            rate = min((1 / len(counts)) * sum(counts.values()) / counts[pack.name], config["max_repeat"])
        else:
            rate = 1.0
        rows.extend(chunk * int(rate))
        rows.extend(rng.sample(chunk, int(len(chunk) * (rate - int(rate)))))
    if not validation:
        rows = [row for row in rows if row[2]]
        rng.shuffle(rows)
        if not rows:
            raise ValueError("No nonempty samples remain for training")
    return rows


class Dataset:
    def __init__(self, packs, config, rng, processor, options, validation=False):
        self.packs = packs
        self.digests = []
        self.rows = index_packs(packs, config, rng, validation, self.digests)
        self.processor = processor
        self.options = options
        self.validation = validation
        self.limit = config["model_max_length"]

    def __len__(self):
        return len(self.rows)

    def read(self, index):
        file_index, offset, _ = self.rows[index]
        pack = self.packs[file_index]
        with pack.path.open("rb") as stream:
            stream.seek(offset)
            row = json.loads(stream.readline())
        source = {"image": row["image"], "data_path": pack.images}
        # Preserve rejected proposals for EDIT. Never train on skipped entries or expose QC fields.
        for key in ("objects", "removed_objects"):
            source[key] = [{k: obj[k] for k in ("l", "u", "s") if k in obj} for obj in row.get(key, [])]
        return source

    def draw(self, index, rng):
        source = self.read(index)

        def donor():
            for _ in range(5):
                candidate = self.read(rng.randrange(len(self)))
                if candidate["image"] != source["image"] and candidate["objects"]:
                    return rng.choice(candidate["objects"])
            return None

        return build_messages([source], rng=rng, donor_sampler=donor, **self.options)

    def __getitem__(self, index):
        rng = random.Random(index) if self.validation else random
        for attempt in range(26):
            messages, _ = self.draw(index, rng)
            item = self.processor.apply_chat_template(messages, tokenize=True, return_dict=True, return_tensors="pt")
            if self.validation or item["input_ids"].shape[1] <= self.limit:
                break
            if attempt == 25:
                warnings.warn("Still over the token limit after 25 redraws, keeping the complete answer", stacklevel=2)
                break
            index = rng.randrange(len(self))
        item["labels"] = assistant_labels(item["input_ids"])
        return item


def assistant_labels(ids):
    # Qwen3-VL assistant + newline, JSON answer, im_end + newline.
    labels = ids.new_full(ids.shape, -100)
    tokens = ids[0].tolist()
    try:
        start = next(i + 3 for i in range(len(tokens) - 2) if tokens[i : i + 3] == [151644, 77091, 198])
        end = tokens.index(151645, start)
    except (StopIteration, ValueError) as exc:
        raise ValueError("Expected the Qwen3-VL assistant turn") from exc
    labels[0, start : end + 2] = ids[0, start : end + 2]
    return labels
