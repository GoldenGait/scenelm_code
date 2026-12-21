# Portable runners

Use Linux x86-64, Bash and Docker with BuildKit. For GPUs, install compatible drivers and the NVIDIA container runtime. To convert a local Docker image to SIF, install Apptainer or Singularity on the build host.

## Images

| PROFILE | Environment |
| --- | --- |
| `base` (default) | CPU reference checks with Python 3.11, NumPy and Pillow |
| `inference` | PyTorch, Qwen3-VL Transformers, processor utilities and an OpenAI-compatible client |
| `geometry` | Depth Anything 3, xFormers and FFmpeg for `scenelm geometry` |
| `video` | Geometry and local SceneLM inference together for `scenelm video`, `image` and `rgbd` |
| `oval` | DAM, YOLOE, Transformers and an OpenAI-compatible client |
| `farm` | [FARM retrieval and scoring](../evaluation/farm/README.md) with a separately mounted FARM checkout |
| `training` | [SceneLM trainer](../training/README.md), DeepSpeed, PEFT, datasets, TorchCodec and CUDA compiler tools |

GPU profiles use CUDA 12.8. Run model services separately. Weights and FlashAttention are separate downloads. Build the profile you need and rebuild after source changes.

## Paths and commands

| Variable | Default | Use |
| --- | --- | --- |
| `DATA_DIR` | `data/` | Read-only input at `/data` |
| `OUTPUT_DIR` | `outputs/` | Writable results at `/outputs`, the working directory |
| `CACHE_DIR` | `.cache/models/` | Dedicated writable cache at `/cache` |
| `IMAGE` | `scenelm:$PROFILE` | Local Docker tag |
| `SIF` | `outputs/scenelm-$PROFILE.sif` | SIF path on the host |
| `GPUS` | `0` | GPU count, or `all` locally |
| `RUNTIME` | `docker` locally, `apptainer` on Slurm | Also accepts `singularity` |

Defaults are relative to the checkout. Use absolute overrides on shared storage and avoid commas and colons in paths. Use a dedicated cache without credentials. The launchers forward exported service tokens to the container, so only pass required credentials to trusted images.

Try the CPU image first.

```bash
scripts/local/build.sh
scripts/local/run.sh python -m scenelm smoke --output /outputs/example
scripts/local/to_sif.sh
RUNTIME=apptainer scripts/local/run.sh python -m scenelm reference
```

Conversion uses the local image and refuses to overwrite a SIF. Choose a new destination for a rebuild, for example `SIF="$PWD/outputs/check.sif"`. Set `APPTAINER=singularity` for conversion with Singularity. Transfer the SIF and launchers to shared storage for cluster use.

## Custom data

For photos and calibrated sequences use `PROFILE=inference`. Use `PROFILE=video` for the complete workflow. The container writes to `/outputs` and caches downloads in `/cache/huggingface`. The examples download the public SceneLM-2B v1.0 checkpoint on first use. For a local copy, put the complete snapshot under `.cache/models/scenelm-2b/` and append `--model /cache/scenelm-2b` to each inference command.

```bash
export PROFILE=video GPUS=1
scripts/local/build.sh
DATA_DIR="$PWD/examples" scripts/local/run.sh scenelm image /data/coffee.png -o /outputs/coffee
DATA_DIR="$PWD/data" scripts/local/run.sh scenelm video /data/room.mp4 -o /outputs/room
scripts/local/to_sif.sh
RUNTIME=apptainer DATA_DIR="$PWD/data" scripts/local/run.sh scenelm rgbd /data/capture.npz -o /outputs/capture
```

## Slurm

```bash
scripts/slurm/submit.sh python -m scenelm smoke
```

Configure `ACCOUNT`, `PARTITION`, `TIME_LIMIT`, `CPUS` and `GPUS` as needed. The launcher requests one node and one task. It passes the repository root through the spooled script and preserves the scheduler's visible GPU selection for Apptainer. The default time limit is ten minutes. Jobs write logs to the output directory. The launcher assumes the compute node can access the checkout, SIF and bind paths.

## Troubleshooting

- Leave room for the Docker build cache, SIF and temporary files. Set `APPTAINER_TMPDIR` to a large writable directory if conversion runs out of space.
- `scripts/local/check_containers.sh` compares the synthetic example in Docker and Apptainer.
- To check GPU access after building the inference profile, run

```bash
PROFILE=inference GPUS=1 scripts/local/run.sh python -c 'import torch; print(torch.ones(1, device="cuda"))'
```
