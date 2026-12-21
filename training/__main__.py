"""Command line for inspecting recipes, preparing augmentations and training."""

import argparse
import json
from pathlib import Path

from .data import inputs
from .recipe import BUNDLED_POOLS, COMMON, REFERENCE, recipe


def positive(text):
    number = int(text)
    if number < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return number


def parser():
    cli = argparse.ArgumentParser(prog="scenelm-train", description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    show = commands.add_parser("recipe", help="Show the training defaults for a model size")
    show.add_argument("--full", action="store_true", help="Include optimizer, prompt and augmentation settings")
    prepare = commands.add_parser("prepare", help="Generate local EDIT augmentation files")
    run = commands.add_parser("run", help="Fine-tune Qwen3-VL on OVAL packs")
    for command in (show, run):
        command.add_argument("size", choices=list(REFERENCE["profiles"]), type=str.upper)
    for command in (prepare, run):
        source = command.add_mutually_exclusive_group(required=True)
        source.add_argument("--pack", type=Path, help="One OVAL packed.jsonl")
        source.add_argument("--packs", type=Path, help="Root directory for all OVAL training packs")
        command.add_argument("--images", type=Path, required=True, help="Root directory for images in the pack(s)")
        command.add_argument("--output", "-o", type=Path, required=True)
    prepare.add_argument("--text-url", help="Optional trusted OpenAI-compatible endpoint for label proposals")
    prepare.add_argument("--text-model")
    run.add_argument("--val-pack", type=Path, help="Optional validation file with the same image root as --pack")
    run.add_argument("--base", help="Local Qwen3-VL checkpoint or Hub model ID")
    run.add_argument(
        "--pools", type=Path, help="Override the bundled augmentation tables with a directory from prepare"
    )
    run.add_argument("--resume", type=Path, help="Trusted checkpoint-N directory")
    run.add_argument("--smoke", action="store_true", help="Tiny random model, two steps by default")
    compute = run.add_argument_group("Compute and optimization")
    compute.add_argument("--no-deepspeed", action="store_true", help="Train without ZeRO partitioning")
    compute.add_argument("--attention", choices=["sdpa", "flash_attention_2"], default="sdpa")
    compute.add_argument("--workers", type=int, help="Data loading workers per device")
    compute.add_argument("--batch-size", type=positive, help="Per-device training batch")
    compute.add_argument("--accumulation", type=positive, help="Batches per optimizer step")
    compute.add_argument("--learning-rate", type=float, help="Final LR after all scaling")
    compute.add_argument("--save-steps", type=positive, help="Checkpoint interval in optimizer steps")
    schedule = run.add_argument_group("Schedule")
    horizon = schedule.add_mutually_exclusive_group()
    horizon.add_argument("--steps", type=positive, help="Override the schedule length in optimizer steps")
    horizon.add_argument("--epochs", type=positive, help="Use an epoch schedule on your dataset")
    schedule.add_argument(
        "--stop-after", type=positive, help="Save and stop at this global step, keeping the LR schedule"
    )
    return cli


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    try:
        if args.command == "recipe":
            config = recipe(args.size)
            if args.full:
                config.update(tasks=COMMON, loader_defaults=REFERENCE["loader_defaults"])
            else:
                profile = config
                config = {
                    "size": args.size,
                    "base_model": profile["metadata"]["base_model"],
                    "batch_per_device": profile["per_device_train_batch_size"],
                    "base_learning_rate": profile["base_learning_rate"],
                    "single_pack_epochs": profile["num_train_epochs"],
                    "deepspeed": profile["deepspeed"],
                }
                if not profile["schedule_steps"]:
                    config["group_epochs"] = profile["num_train_epochs"]
                else:
                    config["group_schedule_steps"] = profile["schedule_steps"]
                    if profile["stop_after"] != profile["schedule_steps"]:
                        config["group_stop_after"] = profile["stop_after"]
            print(json.dumps(config, indent=2))
        elif args.command == "prepare":
            from .prepare import prepare

            prepare(args, inputs(args)[0])
        else:
            if args.pools is None and not args.smoke:
                args.pools = BUNDLED_POOLS
            from .train import train

            train(args, *inputs(args))
    except (ValueError, FileNotFoundError, FileExistsError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
