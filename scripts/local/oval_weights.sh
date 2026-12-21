#!/usr/bin/env bash
# Fetch only the public YOLOE asset. DAM is resolved from the pinned Hub revision at first use.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
folder="${CACHE_DIR:-$root/.cache/models}/oval"
target="$folder/yoloe-26x-seg-pf.pt"
sha=6591e328fc0012a00beba95710d159c26b0e2dd728ee04b0c8eca1fa0ff859f2
mkdir -p "$folder"
if [[ -e "$target" ]]; then
    if [[ "$(sha256sum "$target" | cut -d' ' -f1)" == 11ed868fab55266727066b4dc39feaf38d412aa0b1a75dfd4ff61a7f370868b1 ]]; then
        echo "Keeping the older verified YOLOE checkpoint. To fetch the public version use another CACHE_DIR."
        exit 0
    fi
    printf '%s  %s\n' "$sha" "$target" | sha256sum --check || {
        echo 'Existing weights differ from the public asset. Choose another CACHE_DIR.' >&2
        exit 1
    }
    exit 0
fi
temp=$(mktemp "$folder/download.XXXXXXXX")
trap 'rm -f -- "$temp"' EXIT
curl -q -fL --retry 3 -o "$temp" https://github.com/ultralytics/assets/releases/download/v8.4.0/yoloe-26x-seg-pf.pt
printf '%s  %s\n' "$sha" "$temp" | sha256sum --check
ln "$temp" "$target"
printf 'Saved %s\n' "$target"
