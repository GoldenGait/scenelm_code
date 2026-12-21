"""Resolve v1 model, optimization and augmentation settings without importing torch."""

import hashlib
import inspect
import math
from pathlib import Path

from scenelm.reference import inference_metadata, manifest

from .pools import DescBank, DistractorPool, LabelSwapper, SynonymPool
from .tasks import build_messages

REFERENCE = manifest("training")
COMMON = REFERENCE["common"]
BUNDLED_POOLS = Path(__file__).parent / "resources"


def recipe(size):
    """Defaults for the full training group, before CLI overrides and LR scaling."""
    profile = REFERENCE["profiles"][size]
    return {
        "size": size,
        "metadata": inference_metadata(size),
        "full_finetune": True,
        **REFERENCE["defaults"],
        **{k: v for k, v in profile.items() if k != "shuffle_object_order"},
    }


def scaled_lr(base_lr, config, world_size):
    batch = config["per_device_train_batch_size"] * config["gradient_accumulation_steps"] * world_size
    return base_lr * math.sqrt(batch / 48)


def pool_paths(root):
    paths = {key: root / name for key, name in COMMON.items() if key.endswith("_path")}
    for key, path in paths.items():
        compressed = path.with_name(path.name + ".gz")
        if not path.exists() and compressed.is_file():
            paths[key] = compressed
    # Accept an existing directory with dated filenames only when the match is unique.
    for key in ("edit_label_pool_path", "edit_swap_pool_path"):
        path = paths[key]
        if not path.exists():
            matches = list(root.glob(f"{path.stem}_*{path.suffix}"))
            if len(matches) == 1:
                paths[key] = matches[0]
    return paths


def pool_hashes(root):
    hashes = {}
    for path in pool_paths(root).values():
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        hashes[path.name] = digest.hexdigest()
    return hashes


def probabilities(prefix, names):
    weights = {name: COMMON[f"{prefix}_{name}_weight"] for name in names.split()}
    total = sum(weights.values())
    return {name: value / total for name, value in weights.items()}


def task_options(size, pools):
    meta = inference_metadata(size)
    prompts = meta["prompt_set_resolved"]
    options = {**REFERENCE["loader_defaults"], **COMMON}
    direct = {k: v for k, v in options.items() if k in inspect.signature(build_messages).parameters}
    if pools:
        paths = pool_paths(pools)
        direct.update(
            label_swapper=LabelSwapper(paths["edit_swap_pool_path"], paths["edit_label_pool_path"]),
            synonyms=SynonymPool(paths["edit_synonyms_path"]),
            distractor_pool=DistractorPool(paths["edit_distractor_pool_path"]),
            desc_bank=DescBank(paths["edit_desc_bank_path"]),
        )
    return dict(
        object_fields=meta["object_fields"].split(","),
        shuffle_object_order=meta["shuffle_object_order"],
        prompt=prompts["system"],
        add_user_prompt=prompts["add"],
        add_with_context_user_prompt=prompts["add_with_context"],
        edit_user_prompt=prompts["edit"],
        edit_task_prob=COMMON["edit_task_weight"] / (COMMON["add_task_weight"] + COMMON["edit_task_weight"]),
        add_mode_probs=probabilities("add_mode", "standard crop partial_crop dual_crop dual_crop_drop refine"),
        edit_mode_probs=probabilities("edit_mode", "no_op edit_only remove_only mixed"),
        edit_remove_src_probs=probabilities(
            "edit_remove_src", "duplicate big_shift hallucination from_removed cross_sample"
        ),
        **direct,
    )
