"""Evaluate saved SceneLM maps on the paper's FARM query sets."""

import argparse
import json
import math
import os
import subprocess
from collections import Counter
from pathlib import Path

from .adapter import RECIPE, check_services, configure, convert, predict
from .metrics import score
from .queries import REFERENCE, ground_truth, queries, split


def parser():
    cli = argparse.ArgumentParser(prog="scenelm-farm", description=__doc__)
    cmds = cli.add_subparsers(dest="command", required=True)
    for stage, help_text in (
        ("run", "Convert, rank and score"),
        ("queries", "Build the paper UID filter"),
        ("convert", "Embed saved maps and write FARM scene states"),
        ("predict", "Rank objects in converted states"),
        ("score", "Score saved FARM rankings against original ground truth"),
    ):
        command = cmds.add_parser(stage, help=help_text)
        command.add_argument("dataset", choices=("scannet", "hm3d"))
        command.add_argument("--farm", type=Path, default=os.getenv("FARM_ROOT"), help="Pinned FARM-Project checkout")
        command.add_argument("--scene", action="append", help="Restrict to this benchmark scene (repeatable)")
        command.add_argument("-o", "--output", required=True, type=Path)
        if stage != "convert":
            command.add_argument("--data", type=Path, required=True, help="Root of the local benchmark datasets")
        if stage in {"run", "convert"}:
            command.add_argument("--maps", type=Path, required=True, help="Directory with SCENE/scene_state.json files")
        if stage in {"run", "queries", "predict", "score"}:
            command.add_argument("--limit", type=int, help="First N selected queries, for testing only")
        if stage == "score":
            command.add_argument("--predictions", type=Path, help="Defaults to OUTPUT/predictions.json")
            command.add_argument(
                "--check-reference", action="store_true", help="Require exact SceneLM-2B scores on the full split"
            )
    return cli


def read_predictions(path):
    doc = json.loads(path.read_text())
    if isinstance(doc, dict):
        return list(doc.values())
    if not isinstance(doc, list):
        raise ValueError("Expected FARM prediction records")
    return doc


def evaluate(args):
    dataset = args.dataset
    available = split(dataset)
    scenes = args.scene or list(available)
    if len(set(scenes)) != len(scenes) or set(scenes) - available.keys():
        raise ValueError("Expected distinct benchmark scene IDs")
    limit = getattr(args, "limit", None)
    if limit is not None and limit < 1:
        raise ValueError("Expected a positive query limit")
    if getattr(args, "check_reference", False) and (limit or set(scenes) != available.keys()):
        raise ValueError("Reference checks require the full benchmark")
    configure(args.farm)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.command != "convert":
        expected = queries(dataset, args.data, scenes)
        if limit:
            expected = dict(list(expected.items())[:limit])
            scenes = list(dict.fromkeys(key for key, _ in expected.values()))
        if args.command != "score":
            (output / "uids.json").write_text(json.dumps(list(expected)) + "\n")
        print(f"{dataset}  {len(scenes)} scenes  {len(expected)} queries", flush=True)
    if args.command in {"run", "predict", "convert"}:
        check_services(parser=args.command != "convert")
    if args.command in {"run", "convert"}:
        from scene_graph.llm_utils import EmbedInterface, reset_config

        reset_config()
        embedder = EmbedInterface(verbose=False)
        for scene in scenes:
            convert(args.maps / scene / "scene_state.json", output / "states" / (scene + ".pt"), embedder, dataset)
    if args.command in {"run", "predict"}:
        predict(args.farm.resolve(), dataset, scenes, args.data.resolve(), output)
    if args.command in {"run", "score"}:
        predictions = getattr(args, "predictions", None) or output / "predictions.json"
        records = read_predictions(predictions)
        results = score(records, expected, lambda s: ground_truth(dataset, args.data, s))
        methods = Counter(r.get("method", "unknown") for r in records)
        results.update(
            dataset=dataset,
            scenes=len(scenes),
            methods=methods,
            full_split=len(expected) == REFERENCE["point_in_box"][dataset]["queries"],
        )
        if args.command == "run":
            results["retrieval"] = RECIPE
            results["vertical_axis"] = RECIPE["vertical_axis_metadata"][dataset]
        print(json.dumps({k: v for k, v in results.items() if k != "retrieval"}, indent=2))
        (output / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")
        if getattr(args, "check_reference", False):
            for key, value in REFERENCE["point_in_box"][dataset].items():
                if not math.isclose(results[key], value, abs_tol=1e-12, rel_tol=0):
                    raise ValueError(f"{key} differs from the selected 2B reference")


def main(argv=None):
    cli = parser()
    try:
        evaluate(cli.parse_args(argv))
    except (ValueError, KeyError, ImportError, OSError, subprocess.CalledProcessError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
