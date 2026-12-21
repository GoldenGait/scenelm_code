#!/usr/bin/env bash
# Example: ACCOUNT=project GPUS=1 scripts/slurm/submit.sh python -m scenelm smoke
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export RUNTIME=${RUNTIME:-apptainer}
export GPUS=${GPUS:-0}
if [[ ! "$GPUS" =~ ^(0|[1-9][0-9]*)$ ]]; then echo "GPUS must be a count" >&2; exit 2; fi
args=(--nodes=1 --ntasks=1 --cpus-per-task="${CPUS:-4}" --time="${TIME_LIMIT:-00:10:00}")
if [[ -n "${ACCOUNT:-}" ]]; then args+=(--account="$ACCOUNT"); fi
if [[ -n "${PARTITION:-}" ]]; then args+=(--partition="$PARTITION"); fi
if (( GPUS > 0 )); then args+=(--gres="gpu:$GPUS"); fi
OUTPUT_DIR="$(realpath -m "${OUTPUT_DIR:-$root/outputs}")"
export OUTPUT_DIR
mkdir -p "$OUTPUT_DIR"
# Pass the source root explicitly because Slurm spools a copy of the batch script.
exec sbatch "${args[@]}" --job-name=scenelm --output="$OUTPUT_DIR/slurm-%j.log" \
    "$root/scripts/slurm/job.sh" "$root" "$@"
