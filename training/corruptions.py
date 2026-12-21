"""Build EDIT and REMOVE contexts with stable IDs and spatial order."""

from __future__ import annotations

import random
from collections import defaultdict
from typing import Callable, Optional

from .transforms import _assign_ids, _sort_objects_structured, is_structured_mode, structured_band


def _signed_in_band(rng: random.Random, lo: int, hi: int) -> int:
    """Return a signed integer whose magnitude is uniform on ``[lo, hi]``.
    Used for EDIT-grade UV jitter so the magnitude can be floored away from 0,
    creating a disjoint band against the no_op context's small jitter.
    """
    sign = +1 if rng.random() < 0.5 else -1
    return sign * rng.randint(lo, hi)


def _signed_shift(pos: int, mag: int, uv_min: int, rng: random.Random) -> int:
    if pos < uv_min:
        sign = +1
    elif pos > 1000 - uv_min:
        sign = -1
    else:
        sign = +1 if rng.random() < 0.5 else -1
    return sign * mag


def _sample_perturb_fraction(
    rng: random.Random, lo: float, hi: float, *, dist: str = "uniform", alpha: float = 1.0, beta: float = 1.0
) -> float:
    if dist == "uniform":
        return rng.uniform(lo, hi)
    if dist == "beta":
        x = rng.betavariate(alpha, beta)
        return lo + (hi - lo) * x
    raise ValueError(f"unknown edit_perturb_dist: {dist!r}")


def _sample_victim_count(
    rng: random.Random,
    n: int,
    *,
    dist: str = "uniform",
    perturb_min_frac: float = 0.1,
    perturb_max_frac: float = 0.5,
    beta_alpha: float = 1.0,
    beta_beta: float = 1.0,
    bernoulli_q_min: float = 0.05,
    bernoulli_q_max: float = 0.05,
) -> int:
    if dist in ("uniform", "beta"):
        p = _sample_perturb_fraction(
            rng, perturb_min_frac, perturb_max_frac, dist=dist, alpha=beta_alpha, beta=beta_beta
        )
        return max(1, min(n, round(n * p)))
    if dist == "bernoulli":
        q = rng.uniform(bernoulli_q_min, bernoulli_q_max)
        k = sum((rng.random() < q for _ in range(n)))
        return max(1, min(n, k))
    raise ValueError(f"unknown edit_perturb_dist: {dist!r}")


def _sample_duplicate_count(
    rng: random.Random,
    max_per_object: int,
    *,
    dist: str = "uniform",
    gamma_shape: float = 1.0,
    gamma_scale: float = 1.5,
) -> int:
    hi = max(1, max_per_object)
    if dist == "uniform":
        return rng.randint(1, hi)
    if dist == "gamma":
        x = rng.gammavariate(gamma_shape, gamma_scale)
        return 1 + min(hi - 1, int(x))
    raise ValueError(f"unknown edit_duplicate_count_dist: {dist!r}")


_VALID_CHANNEL_TAGS = ("legacy", "case_C", "case_A", "case_C_to_A", "case_C_to_legacy", "case_A_to_legacy")


def _apply_uv_jitter(work_obj: dict, clean: dict, *, uv_noise: int, uv_noise_min: int, rng: random.Random) -> None:
    """In-place EDIT-grade UV jitter. Caller guarantees ``"u" in clean``."""
    u, v = clean["u"]
    du = _signed_in_band(rng, uv_noise_min, uv_noise)
    dv = _signed_in_band(rng, uv_noise_min, uv_noise)
    work_obj["u"] = [max(0, min(1000, u + du)), max(0, min(1000, v + dv))]
    if "d" in clean and isinstance(clean["d"], (list, tuple)) and (len(clean["d"]) == 3):
        work_obj["d"] = [work_obj["u"][0], work_obj["u"][1], clean["d"][2]]


def _try_case_C(
    work_obj: dict,
    clean: dict,
    *,
    label_swapper,
    desc_bank,
    rng: random.Random,
    thin_bank_threshold: int = 5,
    swap_retries: int = 3,
) -> Optional[dict]:
    l_clean = clean["l"]
    l_prime: Optional[str] = None
    for _ in range(swap_retries):
        candidate = label_swapper.swap(l_clean, rng=rng)
        if candidate == l_clean:
            continue
        if desc_bank.count(candidate) < thin_bank_threshold:
            continue
        l_prime = candidate
        break
    if l_prime is None:
        return None
    s_prime = desc_bank.sample(l_prime, rng=rng)
    if s_prime is None:
        return None
    work_obj["l"] = l_prime
    work_obj["s"] = s_prime
    return {"l": l_clean, "s": clean["s"]}


def _try_case_A(work_obj: dict, clean: dict, *, desc_bank, rng: random.Random, min_unique: int = 10) -> Optional[dict]:
    """Case A: s-only attribute perturbation. Label stays clean.
    Gated on ``desc_bank.count(l_clean) >= min_unique`` so we don't fire on
    labels whose bank is too thin for the corruption to be meaningfully
    diverse. ``sample_excluding`` handles s' == s_clean collisions.
    """
    l_clean = clean["l"]
    if desc_bank.count(l_clean) < min_unique:
        return None
    s_prime = desc_bank.sample_excluding(l_clean, exclude=clean["s"], rng=rng)
    if s_prime is None:
        return None
    work_obj["s"] = s_prime
    return {"s": clean["s"]}


def _legacy_label_corrupt(work_obj: dict, clean: dict, *, label_swapper, rng: random.Random) -> Optional[dict]:
    new_label = label_swapper.swap(clean["l"], rng=rng)
    if new_label != clean["l"]:
        work_obj["l"] = new_label
        return {"l": clean["l"]}
    return None


def _corrupt_edit_grade(
    work_obj: dict,
    clean: dict,
    *,
    uv_noise: int,
    uv_noise_min: int = 0,
    uv_noise_prob: float,
    label_swap_prob: float,
    label_swapper,
    rng: random.Random,
    desc_bank=None,
    ls_swap_prob: float = 0.0,
    desc_only_prob: float = 0.0,
    channel_out: Optional[list] = None,
) -> Optional[dict]:
    engage_new = (
        desc_bank is not None
        and getattr(desc_bank, "has_pool", False)
        and ("s" in clean)
        and isinstance(clean.get("s"), str)
        and clean["s"].strip()
        and (clean["s"].strip().lower() != "n/a")
    )
    applied: dict = {}
    if not engage_new:
        do_uv = "u" in clean and rng.random() < uv_noise_prob
        do_label = (
            label_swapper is not None and label_swapper.has_pool and ("l" in clean) and (rng.random() < label_swap_prob)
        )
        if not do_uv and (not do_label):
            uv_possible = "u" in clean
            lbl_possible = label_swapper is not None and label_swapper.has_pool and ("l" in clean)
            if uv_possible and lbl_possible:
                if rng.random() < 0.5:
                    do_uv = True
                else:
                    do_label = True
            elif uv_possible:
                do_uv = True
            elif lbl_possible:
                do_label = True
            else:
                return None
        if do_uv:
            _apply_uv_jitter(work_obj, clean, uv_noise=uv_noise, uv_noise_min=uv_noise_min, rng=rng)
            applied["u"] = list(clean["u"])
        if do_label:
            label_applied = _legacy_label_corrupt(work_obj, clean, label_swapper=label_swapper, rng=rng)
            if label_applied is not None:
                applied["l"] = label_applied["l"]
            elif not applied:
                return None
        if channel_out is not None and applied:
            channel_out.append("legacy")
        return applied or None
    do_uv = "u" in clean and rng.random() < uv_noise_prob
    if do_uv:
        _apply_uv_jitter(work_obj, clean, uv_noise=uv_noise, uv_noise_min=uv_noise_min, rng=rng)
        applied["u"] = list(clean["u"])
    max(0.0, 1.0 - ls_swap_prob - desc_only_prob)
    pick = rng.random()
    has_label_pool = label_swapper is not None and label_swapper.has_pool and ("l" in clean)
    chosen_tag: Optional[str] = None
    text_applied: Optional[dict] = None
    if pick < ls_swap_prob and has_label_pool:
        text_applied = _try_case_C(work_obj, clean, label_swapper=label_swapper, desc_bank=desc_bank, rng=rng)
        if text_applied is not None:
            chosen_tag = "case_C"
        else:
            text_applied = _try_case_A(work_obj, clean, desc_bank=desc_bank, rng=rng)
            if text_applied is not None:
                chosen_tag = "case_C_to_A"
            elif has_label_pool:
                text_applied = _legacy_label_corrupt(work_obj, clean, label_swapper=label_swapper, rng=rng)
                if text_applied is not None:
                    chosen_tag = "case_C_to_legacy"
    elif pick < ls_swap_prob + desc_only_prob:
        text_applied = _try_case_A(work_obj, clean, desc_bank=desc_bank, rng=rng)
        if text_applied is not None:
            chosen_tag = "case_A"
        elif has_label_pool:
            text_applied = _legacy_label_corrupt(work_obj, clean, label_swapper=label_swapper, rng=rng)
            if text_applied is not None:
                chosen_tag = "case_A_to_legacy"
    elif has_label_pool:
        text_applied = _legacy_label_corrupt(work_obj, clean, label_swapper=label_swapper, rng=rng)
        if text_applied is not None:
            chosen_tag = "legacy"
    if text_applied is not None:
        applied.update(text_applied)
    if not applied:
        return None
    if channel_out is not None:
        channel_out.append(chosen_tag or "legacy")
    return applied


def _far_label(
    anchor_label: str, *, distractor_pool, label_swapper, rng: random.Random, anchored: bool
) -> Optional[str]:
    if distractor_pool is not None and getattr(distractor_pool, "has_pool", False):
        if anchored:
            pick = distractor_pool.for_label(anchor_label, rng)
        else:
            pick = distractor_pool.random(rng)
        if pick and pick != anchor_label:
            return pick
    if label_swapper is not None and getattr(label_swapper, "labels", None):
        for _ in range(5):
            pick = rng.choice(label_swapper.labels)
            if pick != anchor_label:
                return pick
    return None


def _apply_big_shift_inplace(
    work_obj: dict, *, uv_min: int, uv_max: int, label_swapper, distractor_pool, rng: random.Random
) -> bool:
    changed = False
    if "u" in work_obj and isinstance(work_obj["u"], (list, tuple)) and (len(work_obj["u"]) == 2):
        u, v = work_obj["u"]
        mag_u = rng.randint(uv_min, uv_max)
        mag_v = rng.randint(uv_min, uv_max)
        du = _signed_shift(u, mag_u, uv_min, rng)
        dv = _signed_shift(v, mag_v, uv_min, rng)
        work_obj["u"] = [max(0, min(1000, u + du)), max(0, min(1000, v + dv))]
        if "d" in work_obj and isinstance(work_obj["d"], (list, tuple)) and (len(work_obj["d"]) == 3):
            work_obj["d"] = [work_obj["u"][0], work_obj["u"][1], work_obj["d"][2]]
        changed = True
    if "l" in work_obj:
        new_label = _far_label(
            work_obj["l"], distractor_pool=distractor_pool, label_swapper=label_swapper, rng=rng, anchored=True
        )
        if new_label is not None:
            work_obj["l"] = new_label
            changed = True
    return changed


def _make_duplicate(canonical: dict, *, uv_jitter: int, synonym_prob: float, synonyms, rng: random.Random) -> dict:
    """Build a near-duplicate of ``canonical``: small UV jitter + maybe synonym label."""
    dup: dict = {}
    for k, v in canonical.items():
        if isinstance(v, list):
            dup[k] = list(v)
        else:
            dup[k] = v
    if "u" in dup and isinstance(dup["u"], list) and (len(dup["u"]) == 2):
        u, v = dup["u"]
        du = rng.randint(-uv_jitter, uv_jitter)
        dv = rng.randint(-uv_jitter, uv_jitter)
        dup["u"] = [max(0, min(1000, u + du)), max(0, min(1000, v + dv))]
        if "d" in dup and isinstance(dup["d"], list) and (len(dup["d"]) == 3):
            dup["d"] = [dup["u"][0], dup["u"][1], dup["d"][2]]
    if synonyms is not None and "l" in dup and (rng.random() < synonym_prob):
        syn = synonyms.get_synonym(dup["l"], rng=rng)
        if syn is not None:
            dup["l"] = syn
    return dup


def _make_cross_sample(
    donor_sampler: Optional[Callable[[], Optional[dict]]], *, object_template: dict, rng: random.Random
) -> Optional[dict]:
    if donor_sampler is None:
        return None
    src = donor_sampler()
    if src is None:
        return None
    obj: dict = {}
    for k in object_template:
        if k in src:
            v = src[k]
            obj[k] = list(v) if isinstance(v, list) else v
    return obj or None


def _make_from_removed(removed_pool: list, *, object_template: dict, rng: random.Random) -> Optional[dict]:
    if not removed_pool:
        return None
    idx = rng.randrange(len(removed_pool))
    src = removed_pool.pop(idx)
    obj: dict = {}
    for k in object_template:
        if k in src:
            v = src[k]
            obj[k] = list(v) if isinstance(v, list) else v
    return obj or None


def _make_hallucination(*, label_swapper, distractor_pool, object_template: dict, rng: random.Random) -> dict:
    obj: dict = {}
    for key in object_template:
        if key == "l":
            pick = _far_label(
                anchor_label="", distractor_pool=distractor_pool, label_swapper=label_swapper, rng=rng, anchored=False
            )
            obj["l"] = pick if pick is not None else "object"
        elif key == "u":
            obj["u"] = [rng.randint(0, 1000), rng.randint(0, 1000)]
        elif key == "d":
            u_synth = obj.get("u") or [rng.randint(0, 1000), rng.randint(0, 1000)]
            obj["d"] = [u_synth[0], u_synth[1], rng.randint(0, 1000)]
        elif key == "s":
            obj["s"] = "object"
    return obj


def build_corrupted_context(
    clean_objects: list,
    *,
    mode: str,
    label_swapper,
    synonyms,
    distractor_pool=None,
    desc_bank=None,
    removed_objects: Optional[list] = None,
    donor_sampler: Optional[Callable[[], Optional[dict]]] = None,
    edit_uv_noise: int = 50,
    edit_uv_noise_min: int = 0,
    edit_uv_noise_prob: float = 0.5,
    edit_label_swap_prob: float = 0.5,
    edit_ls_swap_prob: float = 0.0,
    edit_desc_only_prob: float = 0.0,
    no_op_uv_noise: int = 0,
    perturb_min_frac: float = 0.1,
    perturb_max_frac: float = 0.5,
    perturb_dist: str = "uniform",
    perturb_beta_alpha: float = 1.0,
    perturb_beta_beta: float = 1.0,
    perturb_bernoulli_q_min: float = 0.05,
    perturb_bernoulli_q_max: float = 0.05,
    remove_uv_min: int = 200,
    remove_uv_max: int = 400,
    remove_src_probs: Optional[dict] = None,
    duplicate_uv_jitter: int = 30,
    duplicate_synonym_prob: float = 0.5,
    duplicate_max_per_object: int = 1,
    duplicate_count_dist: str = "uniform",
    duplicate_count_gamma_shape: float = 1.0,
    duplicate_count_gamma_scale: float = 1.5,
    mixed_edit_frac: float = 0.5,
    shuffle_object_order: str = "default",
    rng: Optional[random.Random] = None,
    remove_src_picks_out: Optional[list] = None,
    edit_channel_picks_out: Optional[list] = None,
    output_format: str = "json",
    object_fields: Optional[list] = None,
) -> Optional[tuple]:
    if rng is None:
        rng = random
    if remove_src_probs is None:
        remove_src_probs = {
            "duplicate": 0.4,
            "big_shift": 0.4,
            "hallucination": 0.2,
            "from_removed": 0.0,
            "cross_sample": 0.0,
        }
    removed_pool = list(removed_objects) if removed_objects else []
    n = len(clean_objects)
    if n < 1:
        return None
    if mode == "no_op":
        no_op_objs = [_shallow_copy(obj) for obj in clean_objects]
        if no_op_uv_noise > 0:
            for obj in no_op_objs:
                u_field = obj.get("u")
                if isinstance(u_field, list) and len(u_field) == 2:
                    du = rng.randint(-no_op_uv_noise, no_op_uv_noise)
                    dv = rng.randint(-no_op_uv_noise, no_op_uv_noise)
                    new_u = max(0, min(1000, u_field[0] + du))
                    new_v = max(0, min(1000, u_field[1] + dv))
                    obj["u"] = [new_u, new_v]
                    d_field = obj.get("d")
                    if isinstance(d_field, list) and len(d_field) == 3:
                        obj["d"] = [new_u, new_v, d_field[2]]
        context_with_ids = _assign_ids(no_op_objs)
        return (context_with_ids, [])
    if n < 2:
        return None
    k_total = _sample_victim_count(
        rng,
        n,
        dist=perturb_dist,
        perturb_min_frac=perturb_min_frac,
        perturb_max_frac=perturb_max_frac,
        beta_alpha=perturb_beta_alpha,
        beta_beta=perturb_beta_beta,
        bernoulli_q_min=perturb_bernoulli_q_min,
        bernoulli_q_max=perturb_bernoulli_q_max,
    )
    if mode == "edit_only":
        k_edit, k_remove = (k_total, 0)
    elif mode == "remove_only":
        k_edit, k_remove = (0, k_total)
    elif mode == "mixed":
        k_edit = max(1, min(k_total - 1, round(k_total * mixed_edit_frac)))
        k_remove = max(1, k_total - k_edit)
    else:
        raise ValueError(f"unknown mode: {mode!r}")
    indices = list(range(n))
    rng.shuffle(indices)
    edit_indices = list(indices[: min(k_edit, n)])
    remove_victim_pool = list(indices[len(edit_indices) :])
    rng.shuffle(remove_victim_pool)
    working = [_shallow_copy(obj) for obj in clean_objects]
    n_edit_applied = 0
    for idx in edit_indices:
        applied = _corrupt_edit_grade(
            working[idx],
            clean_objects[idx],
            uv_noise=edit_uv_noise,
            uv_noise_min=edit_uv_noise_min,
            uv_noise_prob=edit_uv_noise_prob,
            label_swap_prob=edit_label_swap_prob,
            label_swapper=label_swapper,
            rng=rng,
            desc_bank=desc_bank,
            ls_swap_prob=edit_ls_swap_prob,
            desc_only_prob=edit_desc_only_prob,
            channel_out=edit_channel_picks_out,
        )
        if applied:
            working[idx]["_edit_applied"] = applied
            n_edit_applied += 1
    duplicates_to_insert: list = []
    hallucinations_to_insert: list = []
    n_remove_applied = 0
    src_options = list(remove_src_probs.keys())
    src_weights = list(remove_src_probs.values())
    template = clean_objects[0]
    for _ in range(k_remove):
        src = rng.choices(src_options, weights=src_weights, k=1)[0]
        if src in ("duplicate", "big_shift") and (not remove_victim_pool):
            src = "hallucination"
        if src == "from_removed" and (not removed_pool):
            src = "hallucination"
        if src == "cross_sample" and donor_sampler is None:
            src = "hallucination"
        actual_src: Optional[str] = None
        if src == "duplicate":
            victim_idx = remove_victim_pool.pop()
            canonical = working[victim_idx]
            k_dup = _sample_duplicate_count(
                rng,
                duplicate_max_per_object,
                dist=duplicate_count_dist,
                gamma_shape=duplicate_count_gamma_shape,
                gamma_scale=duplicate_count_gamma_scale,
            )
            for _ in range(k_dup):
                dup = _make_duplicate(
                    canonical,
                    uv_jitter=duplicate_uv_jitter,
                    synonym_prob=duplicate_synonym_prob,
                    synonyms=synonyms,
                    rng=rng,
                )
                dup["_to_remove"] = True
                duplicates_to_insert.append((victim_idx, dup))
            actual_src = "duplicate"
            n_remove_applied += 1
        elif src == "big_shift":
            victim_idx = remove_victim_pool.pop()
            ok = _apply_big_shift_inplace(
                working[victim_idx],
                uv_min=remove_uv_min,
                uv_max=remove_uv_max,
                label_swapper=label_swapper,
                distractor_pool=distractor_pool,
                rng=rng,
            )
            if ok:
                working[victim_idx]["_to_remove"] = True
                actual_src = "big_shift"
                n_remove_applied += 1
        elif src == "from_removed":
            new_obj = _make_from_removed(removed_pool, object_template=template, rng=rng)
            if new_obj is None:
                new_obj = _make_hallucination(
                    label_swapper=label_swapper, distractor_pool=distractor_pool, object_template=template, rng=rng
                )
                actual_src = "hallucination"
            else:
                actual_src = "from_removed"
            new_obj["_to_remove"] = True
            hallucinations_to_insert.append(new_obj)
            n_remove_applied += 1
        elif src == "cross_sample":
            new_obj = _make_cross_sample(donor_sampler, object_template=template, rng=rng)
            if new_obj is None:
                new_obj = _make_hallucination(
                    label_swapper=label_swapper, distractor_pool=distractor_pool, object_template=template, rng=rng
                )
                actual_src = "hallucination"
            else:
                actual_src = "cross_sample"
            new_obj["_to_remove"] = True
            hallucinations_to_insert.append(new_obj)
            n_remove_applied += 1
        else:
            new_obj = _make_hallucination(
                label_swapper=label_swapper, distractor_pool=distractor_pool, object_template=template, rng=rng
            )
            new_obj["_to_remove"] = True
            hallucinations_to_insert.append(new_obj)
            actual_src = "hallucination"
            n_remove_applied += 1
        if remove_src_picks_out is not None and actual_src is not None:
            remove_src_picks_out.append(actual_src)
    if n_edit_applied + n_remove_applied == 0:
        return None
    final: list = []
    insert_after: dict = defaultdict(list)
    for victim_idx, dup in duplicates_to_insert:
        insert_after[victim_idx].append(dup)
    for i, obj in enumerate(working):
        final.append(obj)
        for dup in insert_after.get(i, []):
            final.append(dup)
    for h in hallucinations_to_insert:
        pos = rng.randint(0, len(final))
        final.insert(pos, h)
    if is_structured_mode(shuffle_object_order):
        final = _sort_objects_structured(final, v_band=structured_band(shuffle_object_order))
    context_with_ids = _assign_ids(final)
    target_actions: list = []
    full_replacement_for_edits = output_format == "compact"
    schema_keys = object_fields or []
    for ctx in context_with_ids:
        cid = ctx["id"]
        if ctx.pop("_to_remove", False):
            target_actions.append({"id": cid, "remove": True})
        elif "_edit_applied" in ctx:
            applied = ctx.pop("_edit_applied")
            if full_replacement_for_edits:
                merged = {**{k: ctx[k] for k in schema_keys if k in ctx}, **applied}
                target_actions.append({"id": cid, **merged})
            else:
                target_actions.append({"id": cid, **applied})
    if not target_actions:
        return None
    return (context_with_ids, target_actions)


def _shallow_copy(obj: dict) -> dict:
    """Copy a GT entry, deep-copying list fields so caller can mutate freely."""
    out: dict = {}
    for k, v in obj.items():
        if isinstance(v, list):
            out[k] = list(v)
        else:
            out[k] = v
    return out
