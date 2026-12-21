#!/usr/bin/env bash
# Convert a local image, with no registry or implicit overwrite.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
profile=${PROFILE:-base}
image=${IMAGE:-scenelm:$profile}
sif=${SIF:-$root/outputs/scenelm-$profile.sif}
if [[ -e "$sif" ]]; then
    echo "Choose a new SIF destination. Already exists: $sif" >&2
    exit 1
fi
engine=${APPTAINER:-apptainer}
mkdir -p "$(dirname "$sif")"
exec "$engine" build --disable-cache "$sif" "docker-daemon://$image"
