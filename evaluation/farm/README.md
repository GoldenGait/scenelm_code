# FARM retrieval on SceneLM maps

FARM ranks objects in a saved SceneLM map for each referring expression. A prediction is correct when its point lies inside the unexpanded ground-truth 3D box.

## Install

In a Python 3.11 environment, install the client and check out the pinned [FARM-Project](https://github.com/GoldenGait/FARM-Project) dependency.

```bash
uv pip install -e '.[farm]'
export FARM_ROOT="$PWD/.cache/FARM-Project"
git clone --filter=blob:none --sparse https://github.com/GoldenGait/FARM-Project.git "$FARM_ROOT"
git -C "$FARM_ROOT" sparse-checkout set src scripts
git -C "$FARM_ROOT" checkout --detach 2fcaf8602e741341a70ca980133f7ff05cfc83a2
```

See the FARM [license](https://github.com/GoldenGait/FARM-Project/blob/2fcaf8602e741341a70ca980133f7ff05cfc83a2/LICENSE) and [third-party notices](https://github.com/GoldenGait/FARM-Project/blob/2fcaf8602e741341a70ca980133f7ff05cfc83a2/THIRD_PARTY_NOTICES.md).

## Inputs and paper split

Prepare your own [ScanNet](http://www.scan-net.org/), [ReferIt3D](https://github.com/referit3d/referit3d) and [IRef-VLA](https://github.com/HaochenZ11/IRef-VLA) data. Only the selected dataset needs to be present. Use the following layout, replacing scene names with any of the IDs in [the reference](../../scenelm/reference/v1/farm.json).

```text
data/
  referit3d/nr3d.csv
  referit3d/sr3d+.csv
  scannet/scans/scene0208_00/
    scene0208_00.aggregation.json
    scene0208_00_vh_clean_2.0.010000.segs.json
    scene0208_00_vh_clean_2.ply
  iref_vla/HM3D/00205-NEVASPhcrxR/
    00205-NEVASPhcrxR_referential_statements.json
    00205-NEVASPhcrxR_object_result.csv
outputs/maps/
  scannet/scene0208_00/scene_state.json
  hm3d/00205-NEVASPhcrxR/scene_state.json
```

Supply one [SceneLM map](../../docs/formats.md) per scene, in metres in the **same world frame as the annotations**. Use dataset poses and depth with the [mapping conventions](../../docs/reference.md#dataset-splits-and-geometry).

The client automatically selects and verifies the SceneLM paper queries using the [ScanNet](scannet.json) and [HM3D](hm3d.json) splits. Keep the original CSV order. To check your data without maps or servers, run

```bash
scenelm-farm queries scannet --data data -o outputs/farm/scannet
scenelm-farm queries hm3d --data data -o outputs/farm/hm3d
```

## Model services

Use a separate vLLM environment with Qwen3.5 support. Run the 9B parser and 0.6B embedder in separate terminals. The examples share an 80 GB GPU. Adjust `GPU_FRACTION` as needed.

```bash
scripts/local/farm_serve.sh parser
```

```bash
scripts/local/farm_serve.sh embedder
```

Both listen on loopback. For trusted remote servers, set `VLLM_BASE_URL` and `VLLM_EMBED_BASE_URL` including `/v1`. Use `VLLM_API_KEY` and `VLLM_EMBED_API_KEY` if required. The services receive expressions and object text.

## Run

Start with two queries on a single scan.

```bash
scenelm-farm run scannet --data data --maps outputs/maps/scannet \
  --scene scene0208_00 --limit 2 -o outputs/farm/check
```

Run each full benchmark in its own directory.

```bash
for ds in scannet hm3d; do
  scenelm-farm run "$ds" --data data --maps "outputs/maps/$ds" -o "outputs/farm/$ds"
done
```

Open `metrics.json` for accuracy, recall, mean reciprocal rank and [retrieval settings](../../scenelm/reference/v1/farm.json). Each query counts equally. The first matching point among up to 20 predictions determines reciprocal rank. Misses count as zero.

## Run individual stages

Conversion writes `states/<scene>.pt` with Z-up for ScanNet and Y-up for HM3D. Only load trusted states. Prediction writes `predictions.json`. Scoring runs on CPU without servers.

```bash
out=outputs/farm/stages
scenelm-farm convert hm3d --maps outputs/maps/hm3d -o "$out"
scenelm-farm predict hm3d --data data -o "$out"
scenelm-farm score hm3d --data data -o "$out"
```

Use `--predictions FILE` with `score` for rankings stored elsewhere. The scorer checks query coverage and targets. Use `--check-reference` only to verify exact full-split 2B scores.

## SceneLM-2B reference

| Dataset | Queries | Acc@1 | R@5 | R@10 | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| ScanNet | 13,076 | 38.7% | 70.4% | 78.1% | 52.3% |
| HM3D | 30,000 | 6.8% | 18.3% | 26.5% | 12.4% |

These scores use saved SceneLM maps and query parses with regenerated query embeddings. Fresh model calls can yield different results.

## Docker, Apptainer and Slurm

Use the [portable runners](../../docs/runners.md) with `FARM_ROOT` exported as above. They mount only FARM's source and script directories read-only. The client runs on CPU. The vLLM services run separately.

```bash
export PROFILE=farm DATA_DIR="$PWD/data"
scripts/local/build.sh
DOCKER_HOST_NETWORK=1 scripts/local/run.sh scenelm-farm run scannet \
  --data /data --maps /outputs/maps/scannet --scene scene0208_00 --limit 2 -o /outputs/farm/docker
```

Host networking reaches local services on Linux. For a cluster, set the model service URLs to endpoints reachable from the compute node, then convert the image and use the same container paths.

```bash
scripts/local/to_sif.sh
CPUS=8 TIME_LIMIT=12:00:00 scripts/slurm/submit.sh scenelm-farm run hm3d \
  --data /data --maps /outputs/maps/hm3d -o /outputs/farm/slurm-hm3d
```
