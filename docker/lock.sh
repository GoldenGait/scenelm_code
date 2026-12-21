#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for name in gpu inference geometry video oval training farm; do
    uv pip compile --no-header --no-annotate --python-version 3.11 --python-platform x86_64-unknown-linux-gnu \
        "$name.in" -o "$name.txt" >/dev/null
done
