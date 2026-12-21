#!/usr/bin/env bash
# One torchrun process per local GPU. Set NPROC=2 and hide CUDA to exercise Gloo on CPU.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
exec torchrun --standalone --nproc-per-node="${NPROC:-1}" -m training run "$@"
