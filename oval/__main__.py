"""Generate local OVAL pseudo-labels."""

import argparse
import json
import os
import sys
from contextlib import redirect_stdout
from pathlib import Path

from .datasets import DATASETS
from .pipeline import STAGES, run
from .recipe import JUDGE, TEXT_MODEL


def main():
    parser = argparse.ArgumentParser(prog="oval", description=__doc__)
    parser.add_argument(
        "stage", choices=["plan", "run", *STAGES], help="Check inputs, run all stages, or run a single stage"
    )
    parser.add_argument("root", type=Path, help="Image folder or dataset root")
    parser.add_argument(
        "-o", "--output", type=Path, default=Path("outputs/oval"), help="Results directory (default outputs/oval)"
    )
    parser.add_argument("--dataset", choices=DATASETS, default="folder", help="Dataset layout (default folder)")
    parser.add_argument("--split", choices=["train", "unlabeled"], default="train")
    parser.add_argument("--limit", type=int, default=0, help="Limit before sharding, 0 for all")
    processing = parser.add_argument_group("Parallel processing")
    processing.add_argument("--shards", type=int, default=1)
    processing.add_argument(
        "--shard", type=int, default=0, help="Zero-based shard index. Use separate outputs per shard"
    )
    processing.add_argument("--workers", type=int, default=4, help="Concurrent requests per image")
    processing.add_argument("--batch-size", type=int, default=4, help="DAM masks per generation batch")
    models = parser.add_argument_group("Models and services")
    models.add_argument(
        "--weights", type=Path, default=Path(os.getenv("OVAL_WEIGHTS", ".cache/models/oval/yoloe-26x-seg-pf.pt"))
    )
    models.add_argument("--text-server", default="http://127.0.0.1:8000/v1", help="Text endpoint (default %(default)s)")
    models.add_argument(
        "--judge-server", default="http://127.0.0.1:8001/v1", help="Image judge endpoint (default %(default)s)"
    )
    models.add_argument("--text-model", default=TEXT_MODEL)
    models.add_argument("--judge-model", default=JUDGE["model"])
    parser.add_argument("--max-failures", type=int, default=1, help="Stop after this many failed images")
    args = parser.parse_args()
    if min(args.workers, args.batch_size, args.max_failures) < 1:
        parser.error("workers, batch size and maximum failures must be positive")
    try:
        with redirect_stdout(sys.stderr):
            result = run(args)
    except (ValueError, OSError, RuntimeError, ImportError, KeyError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
