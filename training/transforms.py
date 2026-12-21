"""Image crops, coordinate noise and spatial object ordering."""

import math
import random

from PIL import Image, ImageOps


def _make_abs_paths(base, files):
    return str((base / files).resolve())


def load_rgb(path):
    with Image.open(path) as opened:
        return ImageOps.exif_transpose(opened).convert("RGB")


def _random_crop_rect(min_size=300, max_size=700, rng=None):
    """Return a random (u_min, v_min, u_max, v_max) rectangle in [0, 1000] UV space."""
    r = rng or random
    w = r.randint(min_size, max_size)
    h = r.randint(min_size, max_size)
    u0 = r.randint(0, 1000 - w)
    v0 = r.randint(0, 1000 - h)
    return (u0, v0, u0 + w, v0 + h)


def _split_objects_by_crop(objects, crop_rect):
    """Split objects into (inside, outside) based on their 2D center vs crop_rect.
    Uses the 'u' field [u, v] for classification; falls back to 'd' [u, v, depth]
    when 'u' is absent. Returns (None, None) if either group is empty.
    """
    u_min, v_min, u_max, v_max = crop_rect
    inside, outside = ([], [])
    for obj in objects:
        uv = obj.get("u") or obj.get("d")
        if uv and u_min <= uv[0] <= u_max and (v_min <= uv[1] <= v_max):
            inside.append(obj)
        else:
            outside.append(obj)
    if not inside or not outside:
        return (None, None)
    return (inside, outside)


def _remap_uv_to_crop(obj, crop_rect):
    """Return a copy of obj with UV coordinates remapped to crop-relative [0, 1000] space.
    Handles both 'u' ([u, v]) and 'd' ([u, v, depth]). For 'd', only the UV pair
    is remapped; depth is left unchanged.
    """
    u_min, v_min, u_max, v_max = crop_rect
    obj = dict(obj)
    if "u" in obj:
        u, v = obj["u"]
        obj["u"] = [round((u - u_min) / (u_max - u_min) * 1000), round((v - v_min) / (v_max - v_min) * 1000)]
    if "d" in obj:
        u, v, depth = obj["d"]
        obj["d"] = [round((u - u_min) / (u_max - u_min) * 1000), round((v - v_min) / (v_max - v_min) * 1000), depth]
    return obj


def _rotate_uv(uv, angle):
    """Rotate a [u, v] point in [0, 1000] UV space clockwise by angle ∈ {90, 180, 270}."""
    u, v = uv
    if angle == 90:
        return [1000 - v, u]
    if angle == 180:
        return [1000 - u, 1000 - v]
    if angle == 270:
        return [v, 1000 - u]
    raise ValueError(f"rotation angle must be 90/180/270; got {angle}")


def _rotate_objects(objects, angle):
    """Return copies of objects with 'u' and 'd' fields rotated; 'x' untouched."""
    out = []
    for obj in objects:
        new = dict(obj)
        if isinstance(new.get("u"), (list, tuple)) and len(new["u"]) == 2:
            new["u"] = _rotate_uv(new["u"], angle)
        if isinstance(new.get("d"), (list, tuple)) and len(new["d"]) == 3:
            uu, vv, depth = new["d"]
            ru, rv = _rotate_uv([uu, vv], angle)
            new["d"] = [ru, rv, depth]
        out.append(new)
    return out


def _maybe_rotate_source(source, base_path, rotation_prob, rng=None):
    r = rng or random
    if rotation_prob <= 0 or r.random() >= rotation_prob:
        return source
    img_ref = source.get("image")
    if not isinstance(img_ref, str) or source.get("video"):
        return source
    try:
        pil = load_rgb(_make_abs_paths(base_path, img_ref))
    except Exception:
        return source

    angle = r.choice([90, 180, 270])
    transpose_for = {
        90: Image.Transpose.ROTATE_270,
        180: Image.Transpose.ROTATE_180,
        270: Image.Transpose.ROTATE_90,
    }
    rotated_pil = pil.transpose(transpose_for[angle])
    new_source = dict(source)
    new_source["image"] = rotated_pil
    new_source["objects"] = _rotate_objects(source.get("objects", []), angle)
    return new_source


def _load_source_image(source, base_path):
    """Return the source's image as a PIL.Image. Handles both path-string and
    already-loaded-PIL cases (e.g. after rotation augmentation)."""
    img = source["image"]
    if isinstance(img, str):
        return load_rgb(_make_abs_paths(base_path, img))
    return img


def _assign_ids(objects: list, start: int = 1) -> list:
    out = []
    for i, obj in enumerate(objects):
        new = {"id": start + i}
        new.update(obj)
        out.append(new)
    return out


def _jitter_context_uv(objects: list, noise: int, rng, *, clamp: bool) -> None:
    if noise <= 0:
        return
    for obj in objects:
        u_field = obj.get("u")
        d_field = obj.get("d")
        has_u = isinstance(u_field, list) and len(u_field) == 2
        has_d = isinstance(d_field, list) and len(d_field) == 3
        if has_u:
            base_u, base_v = (u_field[0], u_field[1])
        elif has_d:
            base_u, base_v = (d_field[0], d_field[1])
        else:
            continue
        nu = base_u + rng.randint(-noise, noise)
        nv = base_v + rng.randint(-noise, noise)
        if clamp:
            nu = max(0, min(1000, nu))
            nv = max(0, min(1000, nv))
        if has_u:
            obj["u"] = [nu, nv]
        if has_d:
            obj["d"] = [nu, nv, d_field[2]]


def _sort_objects_structured(objects: list, *, v_band: int = 0) -> list:
    _SENTINEL = (float("inf"), float("inf"))

    def _sort_key(obj: dict):
        for key in ("u", "object_uv", "d", "object_uvd"):
            coords = obj.get(key)
            if isinstance(coords, (list, tuple)) and len(coords) >= 2:
                u_val, v_val = (coords[0], coords[1])
                if isinstance(u_val, (int, float)) and isinstance(v_val, (int, float)):
                    if v_band <= 0:
                        return (float(v_val), float(u_val))
                    return (math.floor(float(v_val) / v_band), float(u_val))
        return _SENTINEL

    return sorted(objects, key=_sort_key)


_STRUCTURED_QUANTIZED_PREFIX = "structured_quantized_"
_BASE_SHUFFLE_MODES = {"default", "random", "structured"}


def is_structured_mode(mode: str) -> bool:
    """True for "structured" and the "structured_quantized_<N>" family."""
    return mode == "structured" or mode.startswith(_STRUCTURED_QUANTIZED_PREFIX)


def structured_band(mode: str) -> int:
    """Band size for a structured mode: 0 for plain "structured" (exact sort),
    the parsed N for "structured_quantized_<N>". Raises ValueError on a
    malformed suffix — never silently degrades to 0.
    """
    if mode == "structured":
        return 0
    if not mode.startswith(_STRUCTURED_QUANTIZED_PREFIX):
        raise ValueError(f"not a structured mode: {mode!r}")
    suffix = mode[len(_STRUCTURED_QUANTIZED_PREFIX) :]
    if not suffix.isdigit():
        raise ValueError(f"malformed structured_quantized band in {mode!r}")
    band = int(suffix)
    if band <= 0:
        raise ValueError(f"structured_quantized band must be > 0, got {band} in {mode!r}")
    return band


def is_valid_shuffle_mode(mode: str) -> bool:
    """True if ``mode`` is a recognised shuffle_object_order value:
    "default", "random", "structured", or "structured_quantized_<N>" with a
    well-formed positive integer band.
    """
    if mode in _BASE_SHUFFLE_MODES:
        return True
    if not mode.startswith(_STRUCTURED_QUANTIZED_PREFIX):
        return False
    try:
        structured_band(mode)
    except ValueError:
        return False
    return True
