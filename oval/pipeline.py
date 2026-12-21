"""Restartable, per-image OVAL stages with a portable JSONL export."""

import hashlib
import io
import json
import sqlite3
import sys
from collections import Counter
from contextlib import closing, nullcontext
from pathlib import Path

from PIL import Image

from .client import Client, crawl
from .datasets import MIME, inputs
from .packed import image_path, validate
from .quality import judge, pack
from .recipe import DAM_REVISION, JUDGE, PROMPTS, PUBLIC_SHA256, recipe

STAGES = ("describe", "crawl", "judge", "pack")


def signature(settings, args):
    return {
        "version": 1,
        **settings,
        "shard": args.shard,
        "shards": args.shards,
        "yoloe_sha256": PUBLIC_SHA256,
        "dam_revision": DAM_REVISION,
        "text_model": args.text_model,
        "judge": dict(JUDGE, model=args.judge_model),
        "prompts": PROMPTS,
    }


def cached(db, stage, key, generate, stats):
    row = db.execute("SELECT payload FROM cache WHERE stage=? AND key=?", (stage, key)).fetchone()
    if row:
        stats["reused_" + stage] += 1
        return json.loads(row[0])
    if generate is None:
        raise ValueError(f"Missing {stage} result for this image. Run the {stage} stage first.")
    result = generate()
    with db:
        db.execute("INSERT INTO cache VALUES (?,?,?)", (stage, key, json.dumps(result, allow_nan=False)))
    return result


class Pipeline:
    def __init__(self, args, settings):
        self.args = args
        self.settings = settings
        self.text = Client(args.text_server, "OVAL_TEXT_KEY")
        self.judge = Client(args.judge_server, "OVAL_JUDGE_KEY")
        self.describer = None

    def describe(self, data):
        if self.describer is None:
            from .vision import Describer

            self.describer = Describer(self.args.weights, self.args.batch_size)
        with Image.open(io.BytesIO(data)) as image:
            return self.describer(image.convert("RGB"))

    def process(self, db, name, counts):
        args = self.args
        data = image_path(args.root, name).read_bytes()
        mime = MIME.get(Path(name).suffix.lower())
        if not mime:
            raise ValueError("Expected a JPEG, PNG or WebP image")
        key = hashlib.sha256(data).hexdigest()
        settings = self.settings
        stage = args.stage

        def fetch(step, generate):
            return cached(db, step, key, generate if stage in {"run", step} else None, counts)

        descriptions = fetch("describe", lambda: self.describe(data))
        counts["proposals"] += len(descriptions)
        if stage == "describe":
            return
        objects = fetch(
            "crawl", lambda: crawl(self.text, args.text_model, descriptions, settings["crawl_filter"], args.workers)
        )
        counts["filtered"] += len(descriptions) - len(objects)
        if stage == "crawl":
            return

        def evaluate():
            for attempt in range(JUDGE["target_retries"] + 1):
                try:
                    return judge(self.judge, args.judge_model, data, mime, objects, settings, args.workers)
                except OSError:
                    if attempt == JUDGE["target_retries"]:
                        raise

        decisions = fetch("judge", evaluate)
        counts["judged"] += len(decisions)
        if stage == "judge":
            return
        record = pack(name, settings, objects, decisions)
        if record is None:
            counts["empty"] += 1
            return
        validate(record, args.root)
        for bucket in ("objects", "removed_objects", "skipped_objects"):
            counts[bucket] += len(record[bucket])
            counts["duplicates"] += sum("duplicate_of" in obj for obj in record[bucket])
        return record


def run(args):
    settings = recipe(args.dataset, args.split)
    config = signature(settings, args)
    names = inputs(args.root, args.dataset, args.split, args.limit, args.shard, args.shards)
    if args.stage == "plan":
        count = 0
        for name in names:
            image_path(args.root, name)
            count += 1
        if not count:
            raise ValueError("No images found. Check the dataset layout and shard selection.")
        return {
            "dataset": args.dataset,
            "split": args.split,
            "images": count,
            "crawl_filter": settings["crawl_filter"],
            "duplicate_verdict": settings["duplicate_verdict"],
        }
    out = args.output
    if out.resolve().is_relative_to(args.root.resolve()):
        raise ValueError("Use an output directory outside the input root")
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "recipe.json"
    previous = json.loads(manifest.read_text()) if manifest.exists() else None
    if args.stage in {"describe", "run"} and args.weights.is_file():
        config["yoloe_sha256"] = hashlib.sha256(args.weights.read_bytes()).hexdigest()
    elif previous is not None:
        config["yoloe_sha256"] = previous["yoloe_sha256"]
    if previous is not None:
        if previous != config:
            raise ValueError("Output belongs to a different recipe, model or shard. Choose another --output.")
    elif any(out.iterdir()):
        raise ValueError("Choose an empty OVAL output directory")
    else:
        manifest.write_text(json.dumps(config, indent=2) + "\n")
    pipeline = Pipeline(args, settings)
    stats = Counter(images=0, failed=0, rows=0)
    exporting = args.stage in {"pack", "run"}
    temporary = out / "packed.partial.jsonl"
    sink = temporary.open("w", encoding="utf-8") if exporting else nullcontext()
    with closing(sqlite3.connect(out / "stages.sqlite3")) as db, (out / "failures.jsonl").open("w") as failures:
        db.execute("CREATE TABLE IF NOT EXISTS cache (stage TEXT, key TEXT, payload TEXT, PRIMARY KEY(stage,key))")
        db.execute("CREATE TEMP TABLE seen (name TEXT PRIMARY KEY)")
        with sink as output:
            for name in names:
                stats["images"] += 1
                if not db.execute("INSERT OR IGNORE INTO seen VALUES (?)", (name,)).rowcount:
                    raise ValueError("Duplicate image path in input list")
                delta = Counter()
                try:
                    record = pipeline.process(db, name, delta)
                except (OSError, ValueError, RuntimeError, KeyError, TypeError, IndexError) as exc:
                    stats["failed"] += 1
                    failures.write(json.dumps({"image": name, "error": str(exc)}) + "\n")
                    failures.flush()
                    print(f"{name} — {exc}", file=sys.stderr)
                    if stats["failed"] >= args.max_failures:
                        break
                    continue
                stats.update(delta)
                if record is not None:
                    output.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                    stats["rows"] += 1
                if stats["images"] == 1 or stats["images"] % 100 == 0:
                    print(dict(stats), file=sys.stderr)
    report = {
        "stage": args.stage,
        "limit": args.limit,
        **stats,
        "complete": bool(stats["images"] and not stats["failed"]),
    }
    (out / f"{args.stage}.json").write_text(json.dumps(report, indent=2) + "\n")
    if not stats["images"]:
        raise ValueError("No images found. Check the dataset layout and shard selection.")
    if stats["failed"]:
        raise RuntimeError(f"Incomplete {args.stage} stage. See {out / 'failures.jsonl'} and rerun to resume.")
    if exporting:
        temporary.replace(out / "packed.jsonl")
    return report
