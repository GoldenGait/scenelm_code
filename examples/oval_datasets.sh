#!/usr/bin/env bash
# Use normalized dataset names as directories. Put each shard in a separate output tree.
set -euo pipefail
stage=${1:?Usage: oval_datasets.sh STAGE DATA_ROOT OUTPUT_ROOT [options]}
data=${2:?Missing data root}
out=${3:?Missing output root}
shift 3
for dataset in coco2017 grandtourfrontier hm3d matterport3d navila nuimages nuscenes scannet sunrgbd; do
    splits=(train)
    if [[ "$dataset" == coco2017 ]]; then splits+=(unlabeled); fi
    for split in "${splits[@]}"; do
        printf '%s / %s\n' "$dataset" "$split" >&2
        oval "$stage" "$data/$dataset" --dataset "$dataset" --split "$split" \
            --output "$out/$dataset/$split" "$@"
    done
done
