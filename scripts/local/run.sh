#!/usr/bin/env bash
# Use the same container paths and command on a workstation and a compute node.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
profile=${PROFILE:-base}
runtime=${RUNTIME:-docker}
gpus=${GPUS:-0}
if [[ ! "$gpus" =~ ^(0|[1-9][0-9]*|all)$ ]]; then
    echo 'GPUS must be a nonnegative integer or all' >&2
    exit 2
fi
out=${OUTPUT_DIR:-$root/outputs}
cache=${CACHE_DIR:-$root/.cache/models}
data=${DATA_DIR:-$root/data}
if [[ -z "${DATA_DIR:-}" ]]; then mkdir -p "$data"; fi
if [[ ! -d "$data" ]]; then echo "Missing input directory: $data" >&2; exit 2; fi
mkdir -p "$out" "$cache"
data=$(realpath "$data")
out=$(realpath "$out")
cache=$(realpath "$cache")
if [[ "$data$out$cache" == *[:,]* ]]; then
    echo "Bind paths cannot contain commas or colons" >&2
    exit 2
fi
mounts=("$data:/data:ro" "$out:/outputs:rw" "$cache:/cache:rw")
forward=(HF_TOKEN SCENELM_API_KEY OVAL_JUDGE_KEY OVAL_TEXT_KEY)
if [[ "$profile" == farm ]]; then
    forward=(VLLM_BASE_URL VLLM_EMBED_BASE_URL VLLM_API_KEY VLLM_EMBED_API_KEY)
    if [[ -n "${FARM_ROOT:-}" ]]; then
        farm=$(realpath "$FARM_ROOT")
        if [[ "$farm" == *[:,]* || ! -d "$farm/src/scene_graph" || ! -d "$farm/scripts" ]]; then
            echo 'Set FARM_ROOT to the FARM-Project checkout' >&2
            exit 2
        fi
        mounts+=("$farm/src:/farm/src:ro" "$farm/scripts:/farm/scripts:ro")
    fi
fi
if (( $# == 0 )); then set -- python -m scenelm smoke; fi
args=()
case "$runtime" in
    docker)
        if [[ "$gpus" != 0 ]]; then args+=(--gpus "$gpus"); fi
        if [[ "$profile" == training ]]; then args+=(--shm-size "${SHM_SIZE:-16g}"); fi
        for variable in "${forward[@]}"; do
            if [[ -n "${!variable:-}" ]]; then args+=(--env "$variable"); fi
        done
        if [[ "${DOCKER_HOST_NETWORK:-0}" == 1 ]]; then args+=(--network host); fi
        for bind in "${mounts[@]}"; do args+=(--volume "$bind"); done
        exec docker run --rm --user "$(id -u):$(id -g)" --env HOME=/cache --env USER=scenelm --workdir /outputs \
            "${args[@]}" "${IMAGE:-scenelm:$profile}" "$@"
        ;;
    apptainer|singularity)
        if [[ "$gpus" != 0 ]]; then
            args+=(--nv)
            if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
                args+=(--env "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES")
            elif [[ "$gpus" != all ]]; then
                args+=(--env "CUDA_VISIBLE_DEVICES=$(seq -s, 0 "$((gpus-1))")")
            fi
        fi
        for variable in "${forward[@]}"; do
            if [[ -n "${!variable:-}" ]]; then
                if [[ "$runtime" == apptainer ]]; then
                    export "APPTAINERENV_$variable=${!variable}"
                else
                    export "SINGULARITYENV_$variable=${!variable}"
                fi
            fi
        done
        for bind in "${mounts[@]}"; do args+=(--bind "$bind"); done
        exec "$runtime" exec --cleanenv --contain --pwd /outputs --env XDG_CACHE_HOME=/cache \
            "${args[@]}" "${SIF:-$root/outputs/scenelm-$profile.sif}" "$@"
        ;;
    *) echo 'RUNTIME must be docker, apptainer or singularity' >&2; exit 2 ;;
esac
