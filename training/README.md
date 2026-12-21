# Train SceneLM

Fine-tune all parameters of Qwen3-VL Instruct on [OVAL packs](../docs/formats.md#oval-training-rows). To use pretrained SceneLM weights, see the [quickstart](../README.md#quickstart).

## Try two training steps

From the repository root in a Python 3.11 environment, run

```bash
uv pip install -e '.[inference]'
scenelm smoke --output outputs/example
scenelm-train run 2B --smoke --pack outputs/example/packed.jsonl \
    --images outputs/example -o outputs/tiny
```

This runs on CPU or GPU with a tiny random model and synthetic data. It downloads the Qwen config, processor and tokenizer. Use `--base /path/to/checkpoint` to work offline. Expect step 2 in `outputs/tiny/trainer_state.json`. The model is for checking the pipeline only.

## Training resources

Training reads the [bundled tables](resources/) directly from gzip files. They contain labels, swaps, synonyms, distractors and descriptions grouped by label. Descriptions flagged for privacy have been excluded. You still need to generate your own OVAL packs. The smoke test skips these tables unless you supply `--pools`.

## Fine-tune on your images

[Generate a pack](../docs/oval.md) from `data/photos` with at least one accepted object. Use the same image root below. Choose a fresh output directory. This example needs a BF16-capable GPU with memory for the full model, gradients, activations and optimizer.

```bash
CUDA_VISIBLE_DEVICES=0 scenelm-train run 2B --no-deepspeed \
    --pack outputs/oval/packed.jsonl --images data/photos \
    --batch-size 1 --accumulation 8 --workers 2 --epochs 2 -o outputs/my-model
scenelm image examples/coffee.png --model outputs/my-model -o outputs/check
```

Add `--val-pack FILE` for validation under the same image root. Use `--epochs` or `--steps` to override the schedule.

<details>
<summary>Build custom augmentation tables for your dataset</summary>

Run `prepare` and add `--pools outputs/pools` to your training command. Use a trusted [text server](../docs/oval.md#model-services) for semantic proposals. It receives labels and candidate names.

```bash
scenelm-train prepare --pack outputs/oval/packed.jsonl --images data/photos -o outputs/pools \
    --text-url http://127.0.0.1:8000/v1 --text-model Qwen/Qwen3-8B-AWQ
```

Omit both text options to use observed labels and descriptions with empty semantic proposal files. For the full dataset group, use `--packs outputs/oval --images data` instead of the single pack and image root.

</details>

The output contains a loadable model, processor, `scenelm_metadata.json` and the resolved `training_recipe.json`. To resume, repeat the training command with the same data and `--resume OUTPUT/checkpoint-N`. Only resume trusted checkpoints. To pause at step N without changing the learning rate schedule, set `--stop-after N` and omit it on resume.

## Train on the full dataset group

Use the [OVAL dataset runner](../docs/oval.md#training-datasets) to prepare one training pack for each of the nine datasets and a separate pack for the unlabeled COCO split. Put packs in `outputs/oval/<dataset>/<split>/packed.jsonl` and images in `data/<dataset>/`. The trainer checks the dataset, split and duplicate rules. Optional `val/packed.jsonl` files supply a 20% validation sample per source.

The example uses eight BF16 GPUs. Native DeepSpeed requires a CUDA toolkit matching PyTorch with `nvcc` on the path. The [training image](#docker-and-slurm) includes it.

```bash
uv pip install -e '.[training]'
NPROC=8 scripts/local/train.sh 2B --packs outputs/oval --images data -o outputs/train-2b
```

Choose `2B`, `4B` or `8B` and a separate output directory. `scenelm-train recipe 2B` shows the main defaults. Add `--full` for the prompts, optimizer and sampling settings.

- With `--pack`, 2B and 8B train for two epochs and 4B for six.
- With `--packs`, 2B runs for 7,418 steps. 8B stops at step 29,000 on a 29,668-step schedule. The reconstructed 4B recipe runs for six epochs. For different dataset sizes, override the schedule explicitly.
- Learning rate scales with the square root of global batch size. `--learning-rate` sets the final value directly.
- The default uses PyTorch SDPA with padding. To use packed sequences as in the paper, install FlashAttention 2 and add `--attention flash_attention_2`.

## Docker and Slurm

The [portable runners](../docs/runners.md) mount the data root read-only and share `outputs/` and a dedicated cache. Prepare the OVAL packs first. The training image includes DeepSpeed. Docker uses 16 GiB of shared memory by default for training. Adjust `SHM_SIZE` or lower `--workers` if needed.

```bash
export PROFILE=training GPUS=8 DATA_DIR="$PWD/data"
scripts/local/build.sh
command=(torchrun --standalone --nproc-per-node=8 -m training run 2B
         --packs /outputs/oval --images /data)
scripts/local/run.sh "${command[@]}" -o /outputs/docker-2b
```

For a single Slurm node, convert the image on the build host, make the checkout, SIF, data and cache available on the compute node and submit one task. Set your own account, partition and time limit. Pre-cache the base model if compute nodes lack network access.

```bash
PROFILE=training scripts/local/to_sif.sh
PROFILE=training GPUS=8 CPUS=96 TIME_LIMIT=24:00:00 scripts/slurm/submit.sh \
    "${command[@]}" -o /outputs/slurm-2b
```
