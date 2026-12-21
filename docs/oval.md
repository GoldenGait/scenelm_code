# Generate OVAL pseudo-labels

OVAL finds object masks, describes them, then checks each label and point against the image. It writes a [packed.jsonl file](formats.md#oval-training-rows) for [SceneLM training](../training/README.md). Generate your own labels locally. Packed annotations are excluded.

## Start with one photo

Run from the repository root on Linux with a CUDA GPU. `oval plan` checks image discovery and dataset settings offline.

```bash
uv venv --python 3.11 .venv-oval
source .venv-oval/bin/activate
uv pip install -e '.[oval]'
oval plan examples
scripts/local/oval_weights.sh
oval describe examples -o outputs/coffee-oval
```

The script verifies the public YOLOE weights. DAM downloads and runs code from a [pinned NVIDIA snapshot](https://huggingface.co/nvidia/DAM-3B-Self-Contained/tree/503eff61db0f489c606b204d6f05cb6c5dbf5486). Only run model code you trust. Try `--batch-size 1` to reduce GPU memory use.

### Model services

Start each service in a separate terminal with vLLM installed. The 30B judge requires substantial GPU memory and FP8 support.

```bash
vllm serve Qwen/Qwen3-8B-AWQ --host 127.0.0.1 --port 8000
```

```bash
vllm serve Qwen/Qwen3-VL-30B-A3B-Instruct-FP8 --host 127.0.0.1 --port 8001
```

The text service receives descriptions. The judge receives the original image including metadata, plus each proposed label and point. For trusted remote services, set `--text-server` and `--judge-server` to URLs ending in `/v1`. Set `OVAL_TEXT_KEY` and `OVAL_JUDGE_KEY` if required.

With both services running, finish the example or process your own images.

```bash
oval run examples -o outputs/coffee-oval
oval run data/photos -o outputs/oval
```

Open `packed.jsonl` in the output directory. Each row separates accepted objects (`objects`), removal examples (`removed_objects`) and ignored proposals (`skipped_objects`). Keep outputs outside the image folder.

<details>
<summary>Run one stage at a time or try a smaller model on one GPU</summary>

After `describe`, run `crawl` with the text server, `judge` with the visual server and `pack` on CPU. Use the same inputs and output directory throughout.

```bash
oval crawl examples -o outputs/coffee-oval
oval judge examples -o outputs/coffee-oval
oval pack examples -o outputs/coffee-oval
```

For a lighter test, use the [vLLM environment](../README.md#optional-model-server) with one 4B model for both services. This changes the generated labels. Run `describe` before starting the server.

```bash
model=Qwen/Qwen3-VL-4B-Instruct
options=(examples -o outputs/oval-small --text-model "$model" --judge-model "$model" --judge-server http://127.0.0.1:8000/v1)
oval describe "${options[@]}"
```

In a second terminal, launch the service.

```bash
.cache/server-env/bin/vllm serve Qwen/Qwen3-VL-4B-Instruct --host 127.0.0.1 --port 8000 \
    --max-model-len 3072 --max-num-seqs 1 --enforce-eager --gpu-memory-utilization 0.86 \
    --limit-mm-per-prompt '{"image":1,"video":0}' --mm-processor-kwargs '{"min_pixels":784,"max_pixels":400000}'
```

Back in the first terminal, run `oval run "${options[@]}"`.

</details>

## Training datasets

Obtain each dataset from its provider. `--dataset` chooses the RGB layout, text filter and duplicate handling. Paths below are relative to the dataset root.

| Dataset argument | Source and preparation relative to the dataset root | Text filter |
| --- | --- | --- |
| `coco2017` | [COCO](https://cocodataset.org/#download) 2017 images in `train2017/*.jpg` and separately `unlabeled2017/*.jpg` | Yes |
| `grandtourfrontier` | [GrandTour](https://grand-tour.leggedrobotics.com/) frontier frame export in `RGB_rectified/*.png` | Yes |
| `navila` | [NaVILA](https://github.com/AnjieCheng/NaVILA) training video frames in `full_train/raw_frames/<video>/*` | Yes |
| `nuimages` | [nuImages](https://www.nuscenes.org/nuimages) training images in `samples/` and key-camera tables `v1.0-train/{sample,sample_data}.json` | Yes |
| `nuscenes` | [nuScenes](https://www.nuscenes.org/) trainval images in `samples/` plus `train-images.txt` listing training keyframes from six cameras | Yes |
| `sunrgbd` | [SUN RGB-D](https://rgbd.cs.princeton.edu/) with `train13.txt` listing the relative RGB path in column one | Yes |
| `matterport3d` | [Matterport3D](https://github.com/matterport/3d-dataset-tools) in `v1/scans/<scan>/undistorted_color_images/*.jpg` | Yes |
| `hm3d` | Render [HM3D](https://aihabitat.org/datasets/hm3d/) views to `<scene>/color/*.jpg` with the scene IDs in the [split table](../scenelm/reference/v1/hm3d.csv) | No |
| `scannet` | Extract [ScanNet](https://github.com/ScanNet/ScanNet) colour frames to `scans/<scan>/color/*.jpg` using the [split table](../scenelm/reference/v1/scannet.csv) | No |

To build the nuScenes list, install the [official devkit](https://github.com/nutonomy/nuscenes-devkit) in a separate environment and run `python examples/nuscenes_train.py data/nuscenes` with the trainval metadata installed.

ScanNet and HM3D follow the [training splits](reference.md#dataset-splits-and-geometry). Matterport3D uses the [included training list](../oval/matterport3d.txt). The adapters use only sequences present on disk. Run `oval plan` to check coverage before processing a dataset.

```bash
oval plan data/scannet --dataset scannet
oval run data/scannet --dataset scannet --limit 10 -o outputs/scannet-preview
oval run data/coco2017 --dataset coco2017 --split unlabeled -o outputs/oval/coco2017/unlabeled
```

Place the nine datasets under `data/<dataset argument>/`. The [batch script](../examples/oval_datasets.sh) processes ten inputs because COCO has separate training and unlabeled splits. The first command checks two images per split. The second processes every image.

```bash
examples/oval_datasets.sh plan data outputs/oval --limit 2
examples/oval_datasets.sh run data outputs/oval
```

## Quality checks

The [judge](../scenelm/reference/v1/oval.json) checks one label and interior point at a time. OVAL removes nearby duplicates with the same normalized label. `oval plan` reports the dataset policy. `bad` sends duplicates to removal supervision and `skip` excludes them from training. Custom folders use `skip`.

The public YOLOE weights differ from the training proposer, so proposals can vary.

## Resume and scale up

- Repeat a command to reuse completed stages. Check the exit status and `failures.jsonl` before training. A failed run can leave a previous `packed.jsonl` in place.
- Use a fresh output directory when changing models, services, dataset settings or shard assignments.
- Run one process per output directory. For eight shards, use `--shards 8` and a different `--shard` from 0 to 7 for each process. Keep inputs fixed and concatenate successful packs per dataset and split.

## Containers

Build the [portable OVAL image](runners.md) and run the photo example with the same mounted cache and input directory.

```bash
scripts/local/oval_weights.sh
export PROFILE=oval DATA_DIR="$PWD/examples"
scripts/local/build.sh
GPUS=1 scripts/local/run.sh oval describe /data -o /outputs/coffee-container
DOCKER_HOST_NETWORK=1 scripts/local/run.sh oval crawl /data -o /outputs/coffee-container
DOCKER_HOST_NETWORK=1 scripts/local/run.sh oval judge /data -o /outputs/coffee-container
scripts/local/run.sh oval pack /data -o /outputs/coffee-container
```

Host networking allows a trusted Linux container to reach services on host loopback. Leave it off for reachable remote endpoints. For Apptainer, convert with `PROFILE=oval scripts/local/to_sif.sh` and set `RUNTIME=apptainer`. Use the same arguments with the [Slurm launcher](runners.md#slurm) and provision model services separately.
