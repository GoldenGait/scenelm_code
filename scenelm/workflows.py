"""High-level workflows shared by the CLI and Python examples."""

import json
import sys
from itertools import islice
from pathlib import Path

from .builder import SceneGraphBuilder
from .model import rgb_image
from .preview import ScenePreview, overlay, write_viewer
from .rgbd import depth_unit, read_rgbd


def run_images(model, source: Path, output: Path):
    batch = source.is_dir()
    paths = (
        sorted(
            p
            for p in source.iterdir()
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
        )
        if batch
        else [source]
    )
    if not paths:
        raise ValueError("No supported images in the input directory")
    if output.resolve() == (source if batch else source.parent).resolve():
        raise ValueError("Choose a separate --output directory for annotated images")
    output.mkdir(parents=True, exist_ok=True)
    count = 0
    for i, path in enumerate(paths):
        image = rgb_image(path)
        objects = model.detect(image)
        count += len(objects)
        prefix = f"{i:04d}-{path.stem}-" if batch else ""
        (output / f"{prefix}objects.json").write_text(
            json.dumps(objects, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        overlay(image, objects).save(output / f"{prefix}overlay.png")
        print(f"{path.name} — " + (", ".join(o["label"] for o in objects) or "no detections"), file=sys.stderr)
    result = {"images": len(paths), "objects": count, "output": str(output)}
    if not batch:
        result["detections"] = objects
    return result


def run_sequence(model, source: Path, output: Path, *, limit=0, depth_scale=None):
    unit = depth_unit(source)
    builder = SceneGraphBuilder(model, depth_unit=unit)
    output.mkdir(parents=True, exist_ok=True)
    preview = ScenePreview()
    stream = read_rgbd(source, depth_scale)
    with (output / "steps.jsonl").open("w", encoding="utf-8") as steps:
        for image, depth, k, pose in islice(stream, limit or None):
            scene = builder.process_frame(image, depth, k, pose)
            preview.observe(builder.n_frames_processed - 1, image, depth, k, pose)
            steps.write(json.dumps(builder.last_step) + "\n")
            steps.flush()
            print(f"Frame {builder.n_frames_processed} · {len(scene)} objects", file=sys.stderr, flush=True)
    if not builder.n_frames_processed:
        raise ValueError("Empty RGB-D sequence")
    builder.save(output)
    write_viewer(output, builder.scene_state, unit, preview.samples)
    return {
        "frames": builder.n_frames_processed,
        "objects": len(builder.scene_state),
        "depth_unit": unit,
        "scene": str(output / "scene_state.json"),
        "viewer": str(output / "view.html"),
    }
