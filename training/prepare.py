"""Generate local augmentation tables from the training split only."""

import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from oval.client import Client
from oval.packed import records

from .data import check_origin
from .recipe import COMMON, pool_hashes

PROMPTS = json.loads((Path(__file__).parent / "configs" / "prompts.json").read_text())
FILES = {
    "proposals": "edit_swap_pool_path",
    "synonyms": "edit_synonyms_path",
    "distractors": "edit_distractor_pool_path",
}


def collect(packs, rng):
    counts = Counter()
    seen = Counter()
    bank = defaultdict(list)
    for pack in packs:
        for row in records(pack.path, pack.images):
            check_origin(pack, row)
            for obj in row["objects"]:
                label = " ".join(obj["l"].lower().split())
                counts[label] += 1
                desc = (obj.get("s") or "").strip()
                if len(desc) < 3 or desc.lower() == "n/a" or desc == label:
                    continue
                seen[label] += 1
                bucket = bank[label]
                if len(bucket) < 5000:
                    bucket.append(desc)
                else:
                    index = rng.randrange(seen[label])
                    if index < 5000:
                        bucket[index] = desc
    if not counts:
        raise ValueError("No accepted labels in training inputs")
    return counts, bank


def proposals(client, model, key, label, candidates):
    prompt = PROMPTS[key]
    response = client(
        model=model,
        temperature=0.4,
        max_tokens=1024,
        response_format={"type": "json_object"},
        chat_template_kwargs={"enable_thinking": False},
        messages=[
            {"role": "system", "content": prompt["system"].replace("{n}", "10")},
            {"role": "user", "content": prompt["user"].format(label=label, n=10, candidates=json.dumps(candidates))},
        ],
    )
    items = json.loads(response)[key]
    if not isinstance(items, list):
        raise ValueError(f"Expected an array of {key}")
    out = []
    for item in items:
        if not isinstance(item, str):
            continue
        word = " ".join(item.lower().split())
        if not word or word == label or len(word.split()) > 2 or word in out:
            continue
        if key == "proposals" and set(label.split()).intersection(word.split()):
            continue
        if key == "distractors" and word not in candidates:
            continue
        out.append(word)
    return out[:10]


def prepare(args, packs):
    if bool(args.text_url) != bool(args.text_model):
        raise ValueError("Specify both --text-url and --text-model for semantic proposals")
    root = args.output
    if root.exists() and any(root.iterdir()):
        raise FileExistsError("Choose an empty augmentation directory")
    rng = random.Random(0)
    counts, bank = collect(packs, rng)
    root.mkdir(parents=True, exist_ok=True)
    with (root / COMMON["edit_label_pool_path"]).open("w") as stream:
        for label, count in counts.most_common():
            stream.write(f"{label}\t{count}\n")
    with (root / COMMON["edit_desc_bank_path"]).open("w") as stream:
        for label, bucket in bank.items():
            unique = sorted(set(bucket))
            if len(unique) < 10:
                continue
            if len(unique) > 2000:
                rng.shuffle(unique)
            print(json.dumps(dict(label=label, descriptions=unique[:2000])), file=stream)
    client = Client(args.text_url, "OVAL_TEXT_KEY") if args.text_url else None
    if not client:
        print("Local fallback uses observed labels and descriptions. Semantic proposal files will be empty.")
    labels = sorted(counts)
    for key, field in FILES.items():
        path = root / COMMON[field]
        partial = path.with_suffix(".partial")
        with partial.open("w") as stream:
            if client:
                for label in labels:
                    candidates = []
                    if key == "distractors":
                        choices = rng.sample(labels, min(len(labels), 31))
                        candidates = [x for x in choices if x != label][:30]
                    values = proposals(client, args.text_model, key, label, candidates)
                    print(json.dumps({"label": label, key: values}), file=stream)
        partial.replace(path)
    info = {"unique_labels": len(counts), "seed": 0, "semantic_proposals": bool(client), "sha256": pool_hashes(root)}
    (root / "provenance.json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"Prepared augmentation files for {len(counts)} labels in {root}")
