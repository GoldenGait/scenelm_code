#!/usr/bin/env bash
# Exercise the packaged files without importing modules from the checkout.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
mkdir -p "$root/outputs"
work=$(mktemp -d "$root/outputs/release.XXXXXXXX")
unset PYTHONPATH VIRTUAL_ENV FARM_ROOT SCENELM_TEST_BASE SCENELM_MODEL
cd "$work"
# Setuptools records the build user's name in tar headers. Strip ownership
# before building the wheel from the exact source archive we will distribute.
uv build --python 3.11 --sdist --out-dir build "$root"
mkdir source dist
tar -xzf build/scenelm-*.tar.gz -C source
packages=(source/scenelm-*/)
package=$(basename "${packages[0]}")
archive="dist/$package.tar.gz"
tar --numeric-owner --owner=0 --group=0 -czf "$archive" -C source "$package"
uv build --python 3.11 --wheel --out-dir dist "$archive"
uv venv --python 3.11 .venv
export PATH="$work/.venv/bin:$PATH" VIRTUAL_ENV="$work/.venv"
wheels=(dist/scenelm-*.whl)
uv pip install "${wheels[0]}[test]"
uv pip check

export HF_HUB_OFFLINE=1
scenelm smoke --output example
scenelm reference
scenelm-train recipe 2B >/dev/null
scenelm-farm --help >/dev/null
cd "source/$package"
oval plan examples
pytest -q --import-mode=importlib
printf 'Passed. Built artifacts are in %s/dist\n' "$work"
