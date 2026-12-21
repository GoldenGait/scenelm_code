"""SceneLM v1 ADD and EDIT task selection and chat templating."""

import json
import random
import re
from pathlib import Path
from typing import Any, Dict, List

from . import corruptions as fix_corruptions
from .pools import DescBank, DistractorPool, LabelSwapper, SynonymPool
from .transforms import (
    _assign_ids,
    _jitter_context_uv,
    _load_source_image,
    _make_abs_paths,
    _maybe_rotate_source,
    _random_crop_rect,
    _remap_uv_to_crop,
    _sort_objects_structured,
    _split_objects_by_crop,
    is_structured_mode,
    structured_band,
)


def convert_to_qwen_entry(
    source,
    object_fields=None,
    shuffle_object_order: str = "default",
    prompt: str = "",
    output_format: str = "json",
    rng=None,
):
    if isinstance(shuffle_object_order, bool):
        raise TypeError(
            f"shuffle_object_order must be 'default', 'random', 'structured', or 'structured_quantized_<N>'; got bool {shuffle_object_order!r}. Use 'random' for True, 'default' for False."
        )
    objects = list(source["objects"])
    if shuffle_object_order == "random":
        (rng or random).shuffle(objects)
    elif is_structured_mode(shuffle_object_order):
        objects = _sort_objects_structured(objects, v_band=structured_band(shuffle_object_order))
    if object_fields is not None:
        objects = [{k: obj[k] for k in object_fields if k in obj} for obj in objects]
    ground_truth_json = json.dumps(objects, ensure_ascii=False)
    qwen_entry = {
        "image": source["image"],
        "conversations": [{"from": "human", "value": prompt}, {"from": "gpt", "value": ground_truth_json}],
    }
    return qwen_entry


def _try_build_partial_crop_messages(
    source,
    base_path: Path,
    object_fields,
    prompt: str,
    min_size: int = 300,
    max_size: int = 700,
    context_uv_noise: int = 0,
    shuffle_object_order: str = "default",
    user_prompt_template: str | None = None,
    output_format: str = "json",
    rng=None,
) -> list | None:
    raw_objects = source.get("objects")
    if not raw_objects:
        return None
    r = rng or random
    crop_rect = _random_crop_rect(min_size, max_size, rng=r)
    u_min, v_min, u_max, v_max = crop_rect
    if object_fields is not None:
        filtered = [{k: obj[k] for k in object_fields if k in obj} for obj in raw_objects]
    else:
        filtered = [dict(obj) for obj in raw_objects]
    inside_objs, outside_objs = _split_objects_by_crop(filtered, crop_rect)
    if inside_objs is None:
        return None
    inside_objs = [_remap_uv_to_crop(obj, crop_rect) for obj in inside_objs]
    outside_objs = [_remap_uv_to_crop(obj, crop_rect) for obj in outside_objs]
    if shuffle_object_order == "random":
        r.shuffle(inside_objs)
        r.shuffle(outside_objs)
    elif is_structured_mode(shuffle_object_order):
        inside_objs = _sort_objects_structured(inside_objs, v_band=structured_band(shuffle_object_order))
        outside_objs = _sort_objects_structured(outside_objs, v_band=structured_band(shuffle_object_order))
    outside_objs = _assign_ids(outside_objs)
    _jitter_context_uv(outside_objs, context_uv_noise, r, clamp=False)
    try:
        pil = _load_source_image(source, base_path)
    except Exception:
        return None
    W, H = pil.size
    x1 = int(u_min / 1000 * W)
    y1 = int(v_min / 1000 * H)
    x2 = int(u_max / 1000 * W)
    y2 = int(v_max / 1000 * H)
    cropped_pil = pil.crop((x1, y1, x2, y2))
    system_text = re.sub("<image>|<video>", "", prompt).strip()
    return [
        {"role": "system", "content": [{"type": "text", "text": system_text}]},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": cropped_pil},
                {
                    "type": "text",
                    "text": _context_text(
                        outside_objs, user_prompt_template, object_fields=object_fields, output_format=output_format
                    ),
                },
            ],
        },
        {"role": "assistant", "content": [{"type": "text", "text": json.dumps(inside_objs, ensure_ascii=False)}]},
    ]


def _try_build_crop_messages(
    source,
    base_path: Path,
    object_fields,
    prompt: str,
    min_size: int = 300,
    max_size: int = 700,
    shuffle_object_order: str = "default",
    add_user_prompt: str | None = None,
    output_format: str = "json",
    rng=None,
) -> list | None:
    raw_objects = source.get("objects")
    if not raw_objects:
        return None
    r = rng or random
    crop_rect = _random_crop_rect(min_size, max_size, rng=r)
    u_min, v_min, u_max, v_max = crop_rect
    if object_fields is not None:
        filtered = [{k: obj[k] for k in object_fields if k in obj} for obj in raw_objects]
    else:
        filtered = [dict(obj) for obj in raw_objects]
    inside_objs, _ = _split_objects_by_crop(filtered, crop_rect)
    if inside_objs is None:
        return None
    inside_objs = [_remap_uv_to_crop(obj, crop_rect) for obj in inside_objs]
    if shuffle_object_order == "random":
        r.shuffle(inside_objs)
    elif is_structured_mode(shuffle_object_order):
        inside_objs = _sort_objects_structured(inside_objs, v_band=structured_band(shuffle_object_order))
    try:
        pil = _load_source_image(source, base_path)
    except Exception:
        return None
    W, H = pil.size
    x1 = int(u_min / 1000 * W)
    y1 = int(v_min / 1000 * H)
    x2 = int(u_max / 1000 * W)
    y2 = int(v_max / 1000 * H)
    cropped_pil = pil.crop((x1, y1, x2, y2))
    system_text = re.sub("<image>|<video>", "", prompt).strip()
    user_content: list = [{"type": "image", "image": cropped_pil}]
    if add_user_prompt:
        user_content.append({"type": "text", "text": add_user_prompt})
    return [
        {"role": "system", "content": [{"type": "text", "text": system_text}]},
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": [{"type": "text", "text": json.dumps(inside_objs, ensure_ascii=False)}]},
    ]


def _context_text(
    context_objs: list,
    user_prompt_template: str | None,
    *,
    object_fields: list[str] | None = None,
    output_format: str = "json",
) -> str:
    objects_str = json.dumps(context_objs, ensure_ascii=False)
    if user_prompt_template:
        return user_prompt_template.replace("{objects}", objects_str)
    return objects_str


def _try_build_refine_messages(
    source,
    base_path: Path,
    object_fields,
    prompt: str,
    drop_min: float = 0.2,
    drop_max: float = 0.8,
    context_uv_noise: int = 0,
    empty_context_prob: float = 0.0,
    small_target_prob: float = 0.0,
    shuffle_object_order: str = "default",
    user_prompt_template: str | None = None,
    output_format: str = "json",
    rng=None,
) -> list | None:
    raw_objects = source.get("objects")
    if not raw_objects or len(raw_objects) < 2:
        return None
    image = source.get("image")
    if image is None or source.get("video"):
        return None
    if object_fields is not None:
        filtered = [{k: obj[k] for k in object_fields if k in obj} for obj in raw_objects]
    else:
        filtered = [dict(obj) for obj in raw_objects]
    r = rng or random
    n = len(filtered)
    p = r.uniform(drop_min, drop_max)
    if empty_context_prob > 0.0 and r.random() < empty_context_prob:
        n_target = n
    elif small_target_prob > 0.0 and r.random() < small_target_prob:
        n_target = min(n - 1, r.randint(1, 3))
    else:
        n_target = max(0, min(n - 1, round(n * p)))
    shuffled = filtered.copy()
    r.shuffle(shuffled)
    target_objs = shuffled[:n_target]
    context_objs = shuffled[n_target:]
    if shuffle_object_order == "random":
        r.shuffle(context_objs)
        r.shuffle(target_objs)
    elif is_structured_mode(shuffle_object_order):
        context_objs = _sort_objects_structured(context_objs, v_band=structured_band(shuffle_object_order))
        target_objs = _sort_objects_structured(target_objs, v_band=structured_band(shuffle_object_order))
    context_objs = _assign_ids(context_objs)
    _jitter_context_uv(context_objs, context_uv_noise, r, clamp=True)
    image_ref = image if not isinstance(image, str) else _make_abs_paths(base_path, image)
    system_text = re.sub("<image>|<video>", "", prompt).strip()
    return [
        {"role": "system", "content": [{"type": "text", "text": system_text}]},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image_ref},
                {
                    "type": "text",
                    "text": _context_text(
                        context_objs, user_prompt_template, object_fields=object_fields, output_format=output_format
                    ),
                },
            ],
        },
        {"role": "assistant", "content": [{"type": "text", "text": json.dumps(target_objs, ensure_ascii=False)}]},
    ]


def _try_build_dual_crop_messages(
    source,
    base_path: Path,
    object_fields,
    prompt: str,
    min_size: int = 300,
    max_size: int = 700,
    context_uv_noise: int = 0,
    drop_min: float = 0.0,
    drop_max: float = 0.0,
    shuffle_object_order: str = "default",
    user_prompt_template: str | None = None,
    output_format: str = "json",
    rng=None,
) -> list | None:
    raw_objects = source.get("objects")
    if not raw_objects:
        return None
    r = rng or random
    crop_a = _random_crop_rect(min_size, max_size, rng=r)
    crop_b = _random_crop_rect(min_size, max_size, rng=r)
    a_u_min, a_v_min, a_u_max, a_v_max = crop_a
    b_u_min, b_v_min, b_u_max, b_v_max = crop_b
    if object_fields is not None:
        filtered = [{k: obj[k] for k in object_fields if k in obj} for obj in raw_objects]
    else:
        filtered = [dict(obj) for obj in raw_objects]
    if drop_max <= 0.0:
        context_objs = []
        target_objs = []
        for obj in filtered:
            uv = obj.get("u") or obj.get("d")
            if not uv:
                continue
            u, v = (uv[0], uv[1])
            in_a = a_u_min <= u <= a_u_max and a_v_min <= v <= a_v_max
            in_b = b_u_min <= u <= b_u_max and b_v_min <= v <= b_v_max
            if in_a:
                context_objs.append(obj)
            elif in_b:
                target_objs.append(obj)
        n_dropped = 0
    else:
        overlap_objs = []
        a_only_objs = []
        b_only_objs = []
        for obj in filtered:
            uv = obj.get("u") or obj.get("d")
            if not uv:
                continue
            u, v = (uv[0], uv[1])
            in_a = a_u_min <= u <= a_u_max and a_v_min <= v <= a_v_max
            in_b = b_u_min <= u <= b_u_max and b_v_min <= v <= b_v_max
            if in_a and in_b:
                overlap_objs.append(obj)
            elif in_a:
                a_only_objs.append(obj)
            elif in_b:
                b_only_objs.append(obj)
        p = r.uniform(drop_min, drop_max)
        r.shuffle(overlap_objs)
        n_dropped = max(0, min(len(overlap_objs), round(len(overlap_objs) * p)))
        context_objs = a_only_objs + overlap_objs[n_dropped:]
        target_objs = b_only_objs + overlap_objs[:n_dropped]
    if not context_objs or not target_objs:
        return None
    context_objs = [_remap_uv_to_crop(obj, crop_b) for obj in context_objs]
    target_objs = [_remap_uv_to_crop(obj, crop_b) for obj in target_objs]
    if shuffle_object_order == "random":
        r.shuffle(context_objs)
        r.shuffle(target_objs)
    elif is_structured_mode(shuffle_object_order):
        context_objs = _sort_objects_structured(context_objs, v_band=structured_band(shuffle_object_order))
        target_objs = _sort_objects_structured(target_objs, v_band=structured_band(shuffle_object_order))
    context_objs = _assign_ids(context_objs)
    _jitter_context_uv(context_objs, context_uv_noise, r, clamp=False)
    try:
        pil = _load_source_image(source, base_path)
    except Exception:
        return None
    W, H = pil.size
    x1 = int(b_u_min / 1000 * W)
    y1 = int(b_v_min / 1000 * H)
    x2 = int(b_u_max / 1000 * W)
    y2 = int(b_v_max / 1000 * H)
    cropped_pil = pil.crop((x1, y1, x2, y2))
    system_text = re.sub("<image>|<video>", "", prompt).strip()
    return [
        {"role": "system", "content": [{"type": "text", "text": system_text}]},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": cropped_pil},
                {
                    "type": "text",
                    "text": _context_text(
                        context_objs, user_prompt_template, object_fields=object_fields, output_format=output_format
                    ),
                },
            ],
        },
        {"role": "assistant", "content": [{"type": "text", "text": json.dumps(target_objs, ensure_ascii=False)}]},
    ]


_EDIT_SUB_MODES = ("no_op", "edit_only", "remove_only", "mixed")


def _pick_edit_sub_mode(mode_probs: dict, rng=None) -> str:
    """Sample one of the four EDIT sub-modes from the given probabilities."""
    r = (rng or random).random()
    cum = 0.0
    for mode in _EDIT_SUB_MODES:
        cum += mode_probs.get(mode, 0.0)
        if r < cum:
            return mode
    return "edit_only"


def _try_build_edit_messages(
    source,
    base_path: Path,
    object_fields,
    prompt: str,
    label_swapper: "LabelSwapper | None",
    synonyms: "SynonymPool | None",
    distractor_pool: "DistractorPool | None",
    desc_bank: "DescBank | None",
    donor_sampler,
    user_prompt_template: str | None,
    *,
    mode_probs: dict,
    perturb_min_frac: float = 0.1,
    perturb_max_frac: float = 0.5,
    perturb_dist: str = "uniform",
    perturb_beta_alpha: float = 1.0,
    perturb_beta_beta: float = 1.0,
    perturb_bernoulli_q_min: float = 0.05,
    perturb_bernoulli_q_max: float = 0.05,
    uv_noise: int = 50,
    uv_noise_min: int = 0,
    uv_noise_prob: float = 0.5,
    label_swap_prob: float = 0.5,
    ls_swap_prob: float = 0.0,
    desc_only_prob: float = 0.0,
    no_op_uv_noise: int = 0,
    remove_uv_min: int = 200,
    remove_uv_max: int = 400,
    remove_src_probs: dict | None = None,
    duplicate_uv_jitter: int = 30,
    duplicate_synonym_prob: float = 0.5,
    duplicate_max_per_object: int = 1,
    duplicate_count_dist: str = "uniform",
    duplicate_count_gamma_shape: float = 1.0,
    duplicate_count_gamma_scale: float = 1.5,
    shuffle_object_order: str = "default",
    forced_sub_mode: str | None = None,
    output_format: str = "json",
    rng=None,
) -> tuple[list | None, str | None]:
    raw_objects = source.get("objects")
    image = source.get("image")
    if image is None or source.get("video"):
        return (None, None)
    if not raw_objects:
        return (None, None)
    if object_fields is not None:
        filtered = [{k: obj[k] for k in object_fields if k in obj} for obj in raw_objects]
    else:
        filtered = [dict(obj) for obj in raw_objects]
    r = rng or random
    if shuffle_object_order == "random":
        r.shuffle(filtered)
    elif is_structured_mode(shuffle_object_order):
        filtered = _sort_objects_structured(filtered, v_band=structured_band(shuffle_object_order))
    raw_removed = source.get("removed_objects") or []
    if object_fields is not None:
        filtered_removed = [{k: obj[k] for k in object_fields if k in obj} for obj in raw_removed]
    else:
        filtered_removed = [{k: v for k, v in obj.items() if k != "reason"} for obj in raw_removed]
    sub_mode = forced_sub_mode if forced_sub_mode else _pick_edit_sub_mode(mode_probs, rng=r)
    result = fix_corruptions.build_corrupted_context(
        filtered,
        mode=sub_mode,
        label_swapper=label_swapper,
        synonyms=synonyms,
        distractor_pool=distractor_pool,
        desc_bank=desc_bank,
        removed_objects=filtered_removed,
        donor_sampler=donor_sampler,
        edit_uv_noise=uv_noise,
        edit_uv_noise_min=uv_noise_min,
        edit_uv_noise_prob=uv_noise_prob,
        edit_label_swap_prob=label_swap_prob,
        edit_ls_swap_prob=ls_swap_prob,
        edit_desc_only_prob=desc_only_prob,
        no_op_uv_noise=no_op_uv_noise,
        perturb_min_frac=perturb_min_frac,
        perturb_max_frac=perturb_max_frac,
        perturb_dist=perturb_dist,
        perturb_beta_alpha=perturb_beta_alpha,
        perturb_beta_beta=perturb_beta_beta,
        perturb_bernoulli_q_min=perturb_bernoulli_q_min,
        perturb_bernoulli_q_max=perturb_bernoulli_q_max,
        remove_uv_min=remove_uv_min,
        remove_uv_max=remove_uv_max,
        remove_src_probs=remove_src_probs,
        duplicate_uv_jitter=duplicate_uv_jitter,
        duplicate_synonym_prob=duplicate_synonym_prob,
        duplicate_max_per_object=duplicate_max_per_object,
        duplicate_count_dist=duplicate_count_dist,
        duplicate_count_gamma_shape=duplicate_count_gamma_shape,
        duplicate_count_gamma_scale=duplicate_count_gamma_scale,
        shuffle_object_order=shuffle_object_order,
        rng=r,
        output_format=output_format,
        object_fields=object_fields,
    )
    if result is None:
        return (None, sub_mode)
    context_with_ids, target_actions = result
    image_ref = image if not isinstance(image, str) else _make_abs_paths(base_path, image)
    system_text = re.sub("<image>|<video>", "", prompt).strip()
    return (
        [
            {"role": "system", "content": [{"type": "text", "text": system_text}]},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image_ref},
                    {
                        "type": "text",
                        "text": _context_text(
                            context_with_ids,
                            user_prompt_template,
                            object_fields=object_fields,
                            output_format=output_format,
                        ),
                    },
                ],
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": json.dumps(target_actions, ensure_ascii=False)}],
            },
        ],
        sub_mode,
    )


def _build_messages(
    item: Dict[str, Any],
    base_path: Path,
    object_fields=None,
    shuffle_object_order: str = "default",
    prompt: str = "",
    add_user_prompt: str | None = None,
    output_format: str = "json",
    rng=None,
) -> List[Dict[str, Any]]:
    qwen_entry = convert_to_qwen_entry(
        item,
        object_fields=object_fields,
        shuffle_object_order=shuffle_object_order,
        prompt=prompt,
        output_format=output_format,
        rng=rng,
    )
    images = qwen_entry.get("image") or []
    if not isinstance(images, list):
        images = [images]
    videos = qwen_entry.get("video") or []
    if not isinstance(videos, list):
        videos = [videos]
    image_content = [
        {"type": "image", "image": _make_abs_paths(base_path, img) if isinstance(img, str) else img} for img in images
    ]
    video_content = [{"type": "video", "video": _make_abs_paths(base_path, vid)} for vid in videos]
    system_text = re.sub("<image>|<video>", "", prompt).strip()
    messages = [{"role": "system", "content": [{"type": "text", "text": system_text}]}]
    user_text_block = [{"type": "text", "text": add_user_prompt}] if add_user_prompt else []
    for turn in qwen_entry["conversations"]:
        role = "user" if turn["from"] == "human" else "assistant"
        if role == "user":
            messages.append({"role": role, "content": image_content + video_content + user_text_block})
        else:
            text: str = turn["value"]
            messages.append({"role": role, "content": [{"type": "text", "text": text}]})
    return messages


def build_messages(
    sources,
    object_fields=None,
    shuffle_object_order: str = "default",
    prompt: str = "",
    edit_task_prob: float = 0.0,
    add_mode_probs: dict | None = None,
    partial_crop_min_size: int = 300,
    partial_crop_max_size: int = 700,
    dual_crop_min_size: int = 300,
    dual_crop_max_size: int = 700,
    dual_crop_drop_min: float = 0.0,
    dual_crop_drop_max: float = 0.0,
    crop_min_size: int = 300,
    crop_max_size: int = 700,
    refine_drop_min: float = 0.2,
    refine_drop_max: float = 0.8,
    add_context_uv_noise: int = 0,
    refine_empty_context_prob: float = 0.0,
    refine_small_target_prob: float = 0.0,
    edit_perturb_min_frac: float = 0.1,
    edit_perturb_max_frac: float = 0.5,
    edit_perturb_dist: str = "uniform",
    edit_perturb_beta_alpha: float = 1.0,
    edit_perturb_beta_beta: float = 1.0,
    edit_perturb_bernoulli_q_min: float = 0.05,
    edit_perturb_bernoulli_q_max: float = 0.05,
    edit_uv_noise: int = 50,
    edit_uv_noise_min: int = 0,
    edit_uv_noise_prob: float = 0.5,
    edit_label_swap_prob: float = 0.5,
    edit_ls_swap_prob: float = 0.0,
    edit_desc_only_prob: float = 0.0,
    edit_no_op_uv_noise: int = 0,
    edit_mode_probs: dict | None = None,
    edit_remove_uv_min: int = 200,
    edit_remove_uv_max: int = 400,
    edit_remove_src_probs: dict | None = None,
    edit_duplicate_uv_jitter: int = 30,
    edit_duplicate_synonym_prob: float = 0.5,
    edit_duplicate_max_per_object: int = 1,
    edit_duplicate_count_dist: str = "uniform",
    edit_duplicate_count_gamma_shape: float = 1.0,
    edit_duplicate_count_gamma_scale: float = 1.5,
    add_user_prompt: str | None = None,
    add_with_context_user_prompt: str | None = None,
    edit_user_prompt: str | None = None,
    label_swapper: "LabelSwapper | None" = None,
    synonyms: "SynonymPool | None" = None,
    distractor_pool: "DistractorPool | None" = None,
    desc_bank: "DescBank | None" = None,
    donor_sampler=None,
    rotation_aug_prob: float = 0.0,
    output_format: str = "json",
    rng=None,
) -> tuple[list, str]:
    if len(sources) != 1:
        raise ValueError(f"Expected 1 source, got {len(sources)}")
    r = rng or random
    source = sources[0]
    base_path = Path(source.get("data_path", ""))
    source = _maybe_rotate_source(source, base_path, rotation_aug_prob, rng=r)
    if add_mode_probs is None:
        add_mode_probs = {
            "standard": 1.0,
            "crop": 0.0,
            "partial_crop": 0.0,
            "dual_crop": 0.0,
            "dual_crop_drop": 0.0,
            "refine": 0.0,
        }
    messages = None
    edit_sub_mode: str | None = None
    branch_family = "add"
    add_sub_mode = "standard"
    if r.random() < edit_task_prob:
        branch_family = "edit"
        messages, edit_sub_mode = _try_build_edit_messages(
            source,
            base_path,
            object_fields,
            prompt,
            label_swapper=label_swapper,
            synonyms=synonyms,
            distractor_pool=distractor_pool,
            desc_bank=desc_bank,
            donor_sampler=donor_sampler,
            user_prompt_template=edit_user_prompt,
            mode_probs=edit_mode_probs or {"edit_only": 1.0},
            perturb_min_frac=edit_perturb_min_frac,
            perturb_max_frac=edit_perturb_max_frac,
            perturb_dist=edit_perturb_dist,
            perturb_beta_alpha=edit_perturb_beta_alpha,
            perturb_beta_beta=edit_perturb_beta_beta,
            perturb_bernoulli_q_min=edit_perturb_bernoulli_q_min,
            perturb_bernoulli_q_max=edit_perturb_bernoulli_q_max,
            uv_noise=edit_uv_noise,
            uv_noise_min=edit_uv_noise_min,
            uv_noise_prob=edit_uv_noise_prob,
            label_swap_prob=edit_label_swap_prob,
            ls_swap_prob=edit_ls_swap_prob,
            desc_only_prob=edit_desc_only_prob,
            no_op_uv_noise=edit_no_op_uv_noise,
            remove_uv_min=edit_remove_uv_min,
            remove_uv_max=edit_remove_uv_max,
            remove_src_probs=edit_remove_src_probs,
            duplicate_uv_jitter=edit_duplicate_uv_jitter,
            duplicate_synonym_prob=edit_duplicate_synonym_prob,
            duplicate_max_per_object=edit_duplicate_max_per_object,
            duplicate_count_dist=edit_duplicate_count_dist,
            duplicate_count_gamma_shape=edit_duplicate_count_gamma_shape,
            duplicate_count_gamma_scale=edit_duplicate_count_gamma_scale,
            shuffle_object_order=shuffle_object_order,
            output_format=output_format,
            rng=r,
        )
    else:
        _names = list(add_mode_probs.keys())
        _weights = [add_mode_probs[k] for k in _names]
        add_sub_mode = r.choices(_names, weights=_weights, k=1)[0]
        if add_sub_mode == "standard":
            messages = None
        elif add_sub_mode == "crop":
            messages = _try_build_crop_messages(
                source,
                base_path,
                object_fields,
                prompt,
                min_size=crop_min_size,
                max_size=crop_max_size,
                shuffle_object_order=shuffle_object_order,
                add_user_prompt=add_user_prompt,
                output_format=output_format,
                rng=r,
            )
        elif add_sub_mode == "partial_crop":
            messages = _try_build_partial_crop_messages(
                source,
                base_path,
                object_fields,
                prompt,
                min_size=partial_crop_min_size,
                max_size=partial_crop_max_size,
                context_uv_noise=add_context_uv_noise,
                shuffle_object_order=shuffle_object_order,
                user_prompt_template=add_with_context_user_prompt,
                output_format=output_format,
                rng=r,
            )
        elif add_sub_mode == "dual_crop":
            messages = _try_build_dual_crop_messages(
                source,
                base_path,
                object_fields,
                prompt,
                min_size=dual_crop_min_size,
                max_size=dual_crop_max_size,
                context_uv_noise=add_context_uv_noise,
                shuffle_object_order=shuffle_object_order,
                user_prompt_template=add_with_context_user_prompt,
                output_format=output_format,
                rng=r,
            )
        elif add_sub_mode == "dual_crop_drop":
            messages = _try_build_dual_crop_messages(
                source,
                base_path,
                object_fields,
                prompt,
                min_size=dual_crop_min_size,
                max_size=dual_crop_max_size,
                context_uv_noise=add_context_uv_noise,
                drop_min=dual_crop_drop_min,
                drop_max=dual_crop_drop_max,
                shuffle_object_order=shuffle_object_order,
                user_prompt_template=add_with_context_user_prompt,
                output_format=output_format,
                rng=r,
            )
        elif add_sub_mode == "refine":
            messages = _try_build_refine_messages(
                source,
                base_path,
                object_fields,
                prompt,
                drop_min=refine_drop_min,
                drop_max=refine_drop_max,
                context_uv_noise=add_context_uv_noise,
                empty_context_prob=refine_empty_context_prob,
                small_target_prob=refine_small_target_prob,
                shuffle_object_order=shuffle_object_order,
                user_prompt_template=add_with_context_user_prompt,
                output_format=output_format,
                rng=r,
            )
    if messages is None:
        if branch_family == "edit":
            fire_label = f"edit/{edit_sub_mode}_fallthrough" if edit_sub_mode else "edit_fallthrough"
        elif add_sub_mode == "standard":
            fire_label = "add/standard"
        else:
            fire_label = f"add/{add_sub_mode}_fallthrough"
        messages = _build_messages(
            source,
            base_path,
            object_fields=object_fields,
            shuffle_object_order=shuffle_object_order,
            prompt=prompt,
            add_user_prompt=add_user_prompt,
            output_format=output_format,
            rng=r,
        )
    elif branch_family == "edit":
        fire_label = f"edit/{edit_sub_mode}"
    else:
        fire_label = f"add/{add_sub_mode}"
    return (messages, fire_label)
