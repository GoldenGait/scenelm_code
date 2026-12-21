# SceneLM and OVAL

**Accepted at ICLR 2027**

[Paper](https://arxiv.org/abs/2609.21400) · [Project page](https://goldengait.github.io/scenelm/) · [Model weights](https://huggingface.co/scenelm) · [OVAL](docs/oval.md) · [Training](training/README.md) · [FARM evaluation](evaluation/farm/README.md) · [Citation](#citation)

SceneLM detects objects in photos and builds searchable 3D maps from video or RGB-D recordings. [OVAL](docs/oval.md) generates pseudo-labels for fine-tuning SceneLM.

## Quickstart

From the repository root on Linux, use [uv](https://docs.astral.sh/uv/) and Python 3.11. A CUDA GPU is recommended. For containers, follow the [Docker and Apptainer guide](docs/runners.md#custom-data).

```bash
uv venv --python 3.11
source .venv/bin/activate
uv pip install -e '.[inference]'
scenelm image examples/coffee.png
```

Open **`outputs/coffee/overlay.png`** to see the numbered detections. `objects.json` contains labels, descriptions and points on a 0–1000 grid measured from the top left. The [example photo](examples/coffee.png) is by Rachel Michetti, [CC0 via scikit-image](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.coffee).

The first run downloads [SceneLM-2B v1.0](https://huggingface.co/scenelm/SceneLM-2B/tree/v1.0) from Hugging Face without a login. Local inference keeps your images on your machine.

| Input | Command | Open this result |
| --- | --- | --- |
| Photo | `scenelm image kitchen.jpg` | `outputs/kitchen/overlay.png` |
| Folder of independent photos | `scenelm image photos/` | `outputs/photos/` |
| Video | `scenelm video room.mp4` | `outputs/room/view.html` |
| Registered RGB-D with poses | `scenelm rgbd capture.npz` | `outputs/capture/view.html` |

Use `-o DIRECTORY` to keep runs separate. Reusing a directory replaces matching files.

### Choosing a checkpoint

Use `--model 4B`, `--model 8B` or `--model /path/to/checkpoint`. Budget about 5 GB of disk for 2B, 10 GB for [4B](https://huggingface.co/scenelm/SceneLM-4B/tree/v1.0) or 18 GB for [8B](https://huggingface.co/scenelm/SceneLM-8B/tree/v1.0). For local weights, keep the whole snapshot together. `SCENELM_MODEL` sets the CLI default.

## Video

Start with a short, continuous shot. The video extra requires Git.

```bash
uv pip install -e '.[video]'
scenelm video room.mp4 --limit 10
scenelm query outputs/room "chair"
```

Open **`outputs/room/view.html`** in a browser to explore the map and search objects. This offline viewer includes scene data. Remove `--limit` and choose a new output directory for the full video.

By default, SceneLM samples one frame per second and uses Depth Anything 3 Small for **relative** depth and camera poses. `--depth-model nested` estimates metric scale. Geometry can drift, so use calibrated RGB-D for measurements.

To save the frames, depth and poses separately and reuse them for mapping, run

```bash
scenelm geometry room.mp4 --fps 2 -o outputs/room-geometry
scenelm rgbd outputs/room-geometry -o outputs/room-full
```

## RGB-D and live streams

Supply an [RGB-D archive or folder](docs/formats.md#custom-rgb-d-inputs) with registered RGB, z-depth, intrinsics at depth resolution and one OpenCV camera pose per frame. Integer depths default to millimetres, floating-point depths to metres. Pose translations are in metres.

```bash
scenelm rgbd capture.npz
scenelm rgbd recording/ --limit 4
```

Both video and RGB-D save the map in `scene_state.json`, units in `scene_metadata.json` and per-frame changes in `steps.jsonl`. See the [live stream example](examples/online_rgbd.py).

## Python

```python
from scenelm import SceneLM, SceneGraphBuilder, read_rgbd

model = SceneLM.from_pretrained()  # SceneLM-2B v1.0
print(model.detect("examples/coffee.png"))

builder = SceneGraphBuilder(model)
for rgb, depth, K, T_w2c in read_rgbd("capture.npz"):
    objects = builder.process_frame(rgb, depth, K, T_w2c)
builder.save("outputs/my-map")
```

For a live stream, supply RGB, z-depth in metres, camera intrinsics and world-to-camera poses. Use `depth_unit="relative"` for relative geometry and `builder.reset()` between scenes.

## Optional model server

<details>
<summary>Serve SceneLM locally with vLLM</summary>

Point the client at a trusted OpenAI-compatible vLLM server serving the same v1.0 weights. Configure the server with the [reference pixel limits](docs/reference.md#models) of 784 and 100352, including for 8B. The following setup uses a separate server environment and listens only on this machine. For local weights replace `scenelm/SceneLM-2B --revision v1.0` with `/path/to/checkpoint --served-model-name scenelm/SceneLM-2B`.

```bash
uv venv --python 3.11 .cache/server-env
uv pip install --python .cache/server-env/bin/python vllm==0.11.0 transformers==4.57.6 numpy==1.26.4 huggingface-hub==0.36.0
.cache/server-env/bin/vllm serve scenelm/SceneLM-2B --revision v1.0 \
    --host 127.0.0.1 --max-model-len 4096 --max-num-seqs 1 --enforce-eager \
    --gpu-memory-utilization 0.62 --limit-mm-per-prompt '{"image":1,"video":0}' \
    --mm-processor-kwargs '{"min_pixels":784,"max_pixels":100352}'
```

In a second terminal with the SceneLM environment activated, run the client. Adjust the memory fraction and context length for your GPU and scene size.

```bash
scenelm rgbd capture.npz --server http://localhost:8000/v1
```

Use `--served-name NAME` for a server alias and `SCENELM_API_KEY` for its bearer token. The server receives JPEG images and prompts with projected object context. The client uses bundled prompts for the chosen size. Server-backed image and RGB-D commands need only the base install. Video geometry still runs locally.

</details>

## Development and reference

- `scenelm smoke` checks a synthetic example offline. See [model verification and dataset splits](docs/reference.md).
- Install `uv pip install -e '.[test]'` and run `python -m pytest -q` for CPU tests. `scripts/local/check_release.sh` builds and tests the packages.
- For [training](training/README.md), start with [OVAL](docs/oval.md). For [FARM evaluation](evaluation/farm/README.md), start with saved SceneLM maps.

## Citation

If you use SceneLM or OVAL in your research, please cite [the paper](https://arxiv.org/abs/2609.21400). Citation tools can also use [CITATION.cff](CITATION.cff).

```bibtex
@inproceedings{lilja2027scenelm,
  title     = {A Scene Language Model for Open-Vocabulary Scene Mapping},
  author    = {Lilja, Adam and H{\"u}bel, Fabio and He, Siming and Fu, Junsheng and
               Tomlin, Claire and Hammarstrand, Lars and Malik, Jitendra and
               Frey, Jonas and Pavone, Marco},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027},
  url       = {https://arxiv.org/abs/2609.21400}
}
```

## License and data

The source code uses the [Apache 2.0 license](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES.md) for the example image, optional dependencies, checkpoints and datasets. Use [OVAL](docs/oval.md) to generate training labels from your own inputs. The [training resources](training/resources/) include label and description tables. Packed OVAL annotations are excluded.
