#!/usr/bin/env bash
set -euo pipefail
root=$1
shift
exec "$root/scripts/local/run.sh" "$@"
