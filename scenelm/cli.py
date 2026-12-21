"""Image, sensor, video and map search commands."""

import os
from pathlib import Path

from .formats import read_scene
from .model import DEFAULT_MODEL, DEFAULT_REVISION, MODEL_IDS, SceneLM, checkpoint
from .preview import search
from .workflows import run_images, run_sequence


def add_commands(commands):
    for name, help_text in [
        ("image", "Detect objects in an image or a folder of independent photos"),
        ("rgbd", "Build a map from a registered RGB-D folder or .npz"),
        ("video", "Estimate geometry and build a searchable map from video"),
        ("geometry", "Estimate depth and poses only, without SceneLM"),
    ]:
        cmd = commands.add_parser(name, help=help_text, description=help_text)
        cmd.add_argument("source", type=Path)
        cmd.add_argument("-o", "--output", type=Path, help="Results directory (default outputs/<input stem>)")
        cmd.add_argument("--device", default="auto", help="auto, cuda, cuda:0 or cpu")
        if name != "geometry":
            cmd.add_argument(
                "--model",
                default=os.getenv("SCENELM_MODEL", DEFAULT_MODEL),
                help="2B (default), 4B, 8B, Hub ID or local checkpoint directory",
            )
            cmd.add_argument("--revision", default=DEFAULT_REVISION, help="Hub revision (default v1.0)")
            cmd.add_argument("--max-tokens", type=int, default=512)
            server = cmd.add_argument_group("Optional model server")
            server.add_argument(
                "--server", help="Optional OpenAI-compatible endpoint ending in /v1. Sends images to the server."
            )
            server.add_argument("--served-name", help="Server alias for the selected v1.0 model")
        if name != "image":
            cmd.add_argument("--limit", type=int, default=0, help="Process at most this many frames (0 for all)")
        if name == "rgbd":
            cmd.add_argument(
                "--depth-scale", type=float, help="Multiplier to metres (default 0.001 for integers, 1 for floats)"
            )
        if name in {"video", "geometry"}:
            depth = cmd.add_argument_group("Video sampling and depth")
            depth.add_argument("--fps", type=float, default=1, help="Sample rate in frames per second")
            depth.add_argument(
                "--depth-model",
                choices=["small", "nested"],
                default="small",
                help="DA3 relative depth or larger metric model",
            )
            depth.add_argument("--chunk-size", type=int, default=8, help="Frames per window (default 8)")
            depth.add_argument("--overlap", type=int, default=3, help="Shared frames between windows (default 3)")
            depth.add_argument("--resolution", type=int, default=504, help="DA3 processing resolution")
    query = commands.add_parser("query", help="Search labels and descriptions in a saved map")
    query.add_argument("source", type=Path, help="Map directory or scene_state.json")
    query.add_argument("text")
    query.add_argument("--top", type=int, default=10)


def run(args):
    source = args.source.expanduser()
    if not source.exists():
        raise FileNotFoundError(source)
    if args.command == "query":
        if args.top < 1:
            raise ValueError("--top must be positive")
        scene = read_scene(source / "scene_state.json" if source.is_dir() else source)
        return search(scene, args.text)[: args.top]
    if getattr(args, "limit", 0) < 0:
        raise ValueError("--limit must be nonnegative")
    output = args.output or Path("outputs") / source.resolve().stem
    if args.command != "geometry":
        if args.server:
            model = MODEL_IDS.get(args.model, args.model)
            size = next((s for s, name in MODEL_IDS.items() if name == model), None)
            if size is None or args.revision != DEFAULT_REVISION:
                raise ValueError("For server inference choose a v1.0 --model 2B, 4B or 8B and optionally --served-name")
            engine = SceneLM.from_server(args.server, args.served_name or model, size=size, max_tokens=args.max_tokens)
        else:
            if args.served_name:
                raise ValueError("--served-name requires --server")
            path = checkpoint(args.model, args.revision)
    if args.command in {"geometry", "video"}:
        from .video import prepare_video

        source = prepare_video(
            source,
            output if args.command == "geometry" else output / "geometry",
            fps=args.fps,
            limit=args.limit,
            device=args.device,
            depth_model=args.depth_model,
            chunk_size=args.chunk_size,
            overlap=args.overlap,
            resolution=args.resolution,
        )
        if args.command == "geometry":
            return {"geometry": str(source)}
    if not args.server:
        engine = SceneLM.from_pretrained(path, device=args.device, max_tokens=args.max_tokens)
    if args.command == "image":
        return run_images(engine, source, output)
    return run_sequence(engine, source, output, limit=args.limit, depth_scale=getattr(args, "depth_scale", None))
