#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
profile=${PROFILE:-base}
case "$profile" in
    base|inference|geometry|video|oval|training|farm) ;;
    *) echo "Unknown build profile: $profile" >&2; exit 2 ;;
esac
exec docker build --build-arg "PROFILE=$profile" -t "${IMAGE:-scenelm:$profile}" -f "$root/docker/Dockerfile" "$root"
