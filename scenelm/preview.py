"""Dependency-light annotated images and a standalone scene explorer."""

import json
import math
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _font(size):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default(size=size)


def _markers(points, w, h):
    # Keep the true projected anchor visible even when several objects share a pixel.
    used = []
    for index, (x, y) in enumerate(points):

        def candidates():
            for radius in (0, 26, 42, 58, 78, 100):
                for step in range(16):
                    angle = math.pi * step / 8
                    yield (round(x + radius * math.cos(angle)), round(y + radius * math.sin(angle)))

        marker = next(
            (
                (a, b)
                for a, b in candidates()
                if 13 <= a < w - 13
                and 13 <= b < h - 13
                and all(math.dist((a, b), other) >= 26 for other in used)
                and all(math.dist((a, b), anchor) >= 16 for j, anchor in enumerate(points) if index != j)
            ),
            (x, y),
        )
        used.append(marker)
    return used


def overlay(image, detections):
    """Render numbered image anchors and a legend, keeping labels off the photograph."""
    photo = image.copy()
    photo.thumbnail((1500, 1100))
    w, h = photo.size
    columns = max(1, w // 205)
    panel_height = 57 + 32 * ((len(detections) + columns - 1) // columns)
    result = Image.new("RGB", (max(240, w), h + panel_height), "#10262b")
    result.paste(photo)
    pen = ImageDraw.Draw(result)
    title, body, number = _font(17), _font(15), _font(13)
    pen.text((15, h + 14), f"SceneLM    /    {len(detections)} objects", fill="#e9faf4", font=title)
    points = [tuple(round(coord * (n - 1) / 1000) for coord, n in zip(obj["object_uv"], (w, h))) for obj in detections]
    markers = _markers(points, w, h)
    for (x, y), marker in zip(points, markers):
        if (x, y) != marker:
            pen.line([(x, y), marker], fill="#10262b", width=4)
            pen.line([(x, y), marker], fill="#91f4c8", width=2)
            pen.ellipse((x - 4, y - 4, x + 4, y + 4), fill="#91f4c8", outline="#10262b", width=2)
    for i, obj in enumerate(detections):
        col = (i % columns) * result.width // columns
        line = h + 56 + 32 * (i // columns)
        for cx, cy in [markers[i], (col + 25, line)]:
            pen.ellipse((cx - 12, cy - 12, cx + 12, cy + 12), fill="#91f4c8", outline="#10262b", width=2)
            pen.text((cx, cy), str(i + 1), font=number, anchor="mm", fill="#10262b")
        label = obj["label"]
        while label and pen.textlength(label, font=body) > result.width // columns - 60:
            label = label[:-1]
        pen.text((col + 46, line), label + ("…" if label != obj["label"] else ""), font=body, anchor="lm", fill="white")
    return result


def search(objects, query):
    """Match all query tokens against labels and descriptions, with exact labels first."""
    tokens = re.findall(r"\w+", query.casefold())

    def rank(obj):
        label = obj["label"].casefold()
        text = label + " " + (obj.get("description") or "").casefold()
        return (
            (int(label == query.casefold()), sum(token in label for token in tokens))
            if all(t in text for t in tokens)
            else None
        )

    hits = [(rank(obj), obj) for obj in objects]
    return [
        obj for _, obj in sorted((hit for hit in hits if hit[0] is not None), key=lambda item: item[0], reverse=True)
    ]


class ScenePreview:
    """Keep a sparse colour point cloud from at most eight evenly spaced frames."""

    def __init__(self):
        self.stride = 1
        self.samples = []

    def observe(self, index, image, depth, K, pose):
        if index % self.stride:
            return
        if len(self.samples) == 8:
            self.stride *= 2
            self.samples = self.samples[::2]
        height, width = depth.shape
        step = max(1, math.ceil(math.sqrt(depth.size / 3200)))
        v, u = np.mgrid[0:height:step, 0:width:step]
        z = depth[v, u]
        valid = np.isfinite(z) & (z > 0)
        u, v, z = u[valid], v[valid], z[valid]
        camera = np.linalg.solve(K, np.vstack([u, v, np.ones_like(u)])) * z
        world = pose[:3, :3].T @ (camera - pose[:3, 3:4])
        colours = np.asarray(image.resize((width, height)))[v, u]
        self.samples.append(
            [xyz + ["#%02x%02x%02x" % tuple(rgb)] for xyz, rgb in zip(world.T.round(4).tolist(), colours)]
        )


def write_viewer(directory: Path, objects: list, depth_unit: str, samples=()):
    data = json.dumps(
        {
            "objects": [{k: obj[k] for k in ("id", "label", "description", "xyz_world")} for obj in objects],
            "unit": depth_unit,
            "cloud": [point for sample in samples for point in sample],
        },
        allow_nan=False,
    ).replace("<", "\\u003c")
    template = Path(__file__).with_name("viewer.html").read_text(encoding="utf-8")
    (directory / "view.html").write_text(template.replace("__MAP_JSON__", data), encoding="utf-8")
