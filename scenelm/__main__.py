"""SceneLM commands."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

from scenelm.cli import add_commands, run
from scenelm.reference import inference_metadata, summary, verify_checkpoint
from scenelm.smoke import check_example, make_example


def main() -> None:
    parser = argparse.ArgumentParser(prog="scenelm")
    commands = parser.add_subparsers(required=True, dest="command")
    add_commands(commands)
    smoke = commands.add_parser("smoke", help="Generate and validate a synthetic RGB-D example")
    smoke.add_argument("--output", type=Path, help="Keep the example in a new directory")
    commands.add_parser("reference", help="Check dataset splits and FARM exclusions")
    metadata = commands.add_parser("metadata", help="Show or check v1.0 inference settings")
    metadata.add_argument("size", choices=["2B", "4B", "8B"])
    metadata.add_argument("--checkpoint", type=Path)
    verify = commands.add_parser("verify", help="Verify the metadata and hashes of a local v1.0 checkpoint")
    verify.add_argument("size", choices=["2B", "4B", "8B"])
    verify.add_argument("directory", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "reference":
            result = summary()
        elif args.command == "verify":
            verify_checkpoint(args.size, args.directory)
            result = {"verified": args.size}
        elif args.command == "metadata":
            result = inference_metadata(args.size, args.checkpoint)
        elif args.command == "smoke":
            with tempfile.TemporaryDirectory() as tmp:
                directory = args.output or Path(tmp) / "example"
                make_example(directory)
                result = check_example(directory)
        else:
            result = run(args)
    except (OSError, ValueError, RuntimeError, KeyError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
