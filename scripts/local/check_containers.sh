#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$root"
mkdir -p outputs
test_root=$(mktemp -d "$root/outputs/check.XXXXXXXX")
export DATA_DIR="$test_root/input data" OUTPUT_DIR="$test_root/test results" CACHE_DIR="$test_root/model cache"
export PROFILE=base GPUS=0 SIF="$test_root/scenelm-base.sif"
mkdir -p "$DATA_DIR"
printf 'input\n' > "$DATA_DIR/probe"
scripts/local/build.sh
scripts/local/to_sif.sh
for runtime in docker "${APPTAINER:-apptainer}"; do
    export RUNTIME=$runtime
    scripts/local/run.sh python -m scenelm smoke --output "/outputs/$runtime"
    scripts/local/run.sh python -c '
from pathlib import Path
assert Path("/data/probe").read_text().strip() == "input"
Path("/cache/test").write_text("ok")
try:
    Path("/data/probe").write_text("read-only check")
except OSError:
    pass
else:
    raise AssertionError("Input directory is writable")
'
    test -f "$CACHE_DIR/test"
done
diff -r "$OUTPUT_DIR/docker" "$OUTPUT_DIR/${APPTAINER:-apptainer}"
printf 'Passed. Inspection directory: %s\n' "$test_root"
