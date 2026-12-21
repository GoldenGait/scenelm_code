"""Full-model Qwen3-VL fine-tuning with the Transformers trainer."""

import json
import os
import random
from pathlib import Path

import torch
from transformers import (
    AutoProcessor,
    Qwen3VLConfig,
    Qwen3VLForConditionalGeneration,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)

from scenelm.reference import METADATA_FILENAME

from .batch import Collator
from .data import Dataset
from .recipe import pool_hashes, recipe, scaled_lr, task_options


def settings(args, world):
    config = recipe(args.size)
    if args.smoke:
        config.update(
            per_device_train_batch_size=1,
            per_device_eval_batch_size=1,
            dataloader_num_workers=0,
            save_steps=1,
            logging_steps=1,
            bf16=False,
            gradient_checkpointing=False,
        )
    if args.smoke or args.no_deepspeed:
        config["deepspeed"] = None
    if args.workers is not None:
        if args.workers < 0:
            raise ValueError("--workers cannot be negative")
        config["dataloader_num_workers"] = args.workers
    if args.batch_size:
        config["per_device_train_batch_size"] = args.batch_size
    if args.accumulation:
        config["gradient_accumulation_steps"] = args.accumulation
    if args.save_steps:
        config["save_steps"] = args.save_steps
    config["learning_rate"] = (
        scaled_lr(config["base_learning_rate"], config, world) if args.learning_rate is None else args.learning_rate
    )
    if config["learning_rate"] <= 0:
        raise ValueError("--learning-rate must be positive")
    # Keep the full cosine schedule when a group run stops early.
    use_group_schedule = bool(args.packs and not (args.smoke or args.steps or args.epochs))
    steps = args.steps or (2 if args.smoke and not args.epochs else None)
    config["schedule_steps"] = config["schedule_steps"] if use_group_schedule else steps
    config["num_train_epochs"] = args.epochs or config["num_train_epochs"]
    config["stop_after"] = args.stop_after or (config["stop_after"] if use_group_schedule else None)
    if config["schedule_steps"] and (config["stop_after"] or 0) > config["schedule_steps"]:
        raise ValueError("--stop-after exceeds the schedule")
    config.update(
        smoke=args.smoke,
        world_size=world,
        attention=args.attention,
        base_override=bool(args.base),
        input_mode="group" if args.packs else "custom",
    )
    return config


def tiny_model(base, attention):
    config = Qwen3VLConfig.from_pretrained(base)
    config.text_config.update(
        dict(
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=128,
        )
    )
    config.vision_config.update(
        dict(
            hidden_size=64,
            depth=2,
            num_heads=4,
            intermediate_size=128,
            out_hidden_size=64,
            deepstack_visual_indexes=[0],
        )
    )
    config._attn_implementation = attention
    model = Qwen3VLForConditionalGeneration(config)
    return model.float() if attention == "sdpa" else model.bfloat16()


class TokenTrainer(Trainer):
    # Use Qwen's mean loss over supervised tokens on each rank.
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        outputs = model(**inputs)
        return (outputs.loss, outputs) if return_outputs else outputs.loss


def write_metadata(path, config):
    for name, value in ((METADATA_FILENAME, config["metadata"]), ("training_recipe.json", config)):
        (path / name).write_text(json.dumps(value, indent=2) + "\n")


class ReleaseCheckpoint(TrainerCallback):
    def __init__(self, config):
        self.config = config

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step == self.config["stop_after"]:
            control.should_save = True
            control.should_training_stop = True

    def on_save(self, args, state, control, **kwargs):
        if state.is_world_process_zero:
            write_metadata(Path(args.output_dir) / f"checkpoint-{state.global_step}", self.config)


def train(args, train_packs, val_packs):
    config = settings(args, int(os.environ.get("WORLD_SIZE", "1")))
    if args.resume and not (args.resume / "trainer_state.json").is_file():
        raise ValueError("Expected --resume to point to a checkpoint with trainer_state.json")
    if not args.resume and args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("Use an empty output directory or explicitly --resume a checkpoint")
    if config["bf16"] and not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        raise ValueError("The v1 recipe requires BF16 CUDA. Use --smoke for CPU testing.")
    config["augmentation_sha256"] = pool_hashes(args.pools) if args.pools else {}
    if args.resume:
        previous = json.loads((args.resume / "training_recipe.json").read_text())
        for key in config.keys() - {"stop_after", "save_steps", "dataloader_num_workers"}:
            if previous.get(key) != config[key]:
                raise ValueError(f"Changed {key} on resume. Restore the original schedule and inputs.")
        restored = json.loads((args.resume / "trainer_state.json").read_text())["global_step"]
        limit = config["stop_after"] or config["schedule_steps"]
        if limit and restored >= limit:
            raise ValueError("Already reached the requested stopping step")
    set_seed(config["seed"])
    meta = config["metadata"]
    base = args.base or meta["base_model"]
    processor = AutoProcessor.from_pretrained(base)
    processor.image_processor.size = {"shortest_edge": meta["min_pixels"], "longest_edge": meta["max_pixels"]}
    processor.tokenizer.model_max_length = config["model_max_length"]
    options = task_options(args.size, args.pools)
    rng = random.Random(config["seed"])
    train_data = Dataset(train_packs, config, rng, processor, options)
    val_data = Dataset(val_packs, config, rng, processor, options, validation=True) if val_packs else None
    config.update(train_rows=len(train_data), val_rows=len(val_data) if val_data else 0)
    config["train_sha256"] = train_data.digests
    config["val_sha256"] = val_data.digests if val_data is not None else []
    if args.resume and any(previous.get(key) != config[key] for key in ("train_sha256", "val_sha256")):
        raise ValueError("Packed inputs changed since the checkpoint")
    ds = config["deepspeed"]
    # Initialize the DeepSpeed integration before loading the 8B parameters.
    training_args = TrainingArguments(
        output_dir=str(args.output),
        max_steps=config["schedule_steps"] or -1,
        eval_strategy="steps" if val_data else "no",
        prediction_loss_only=True,
        remove_unused_columns=False,
        report_to="none",
        ddp_find_unused_parameters=False,
        deepspeed=str(Path(__file__).parent / "configs" / ds) if ds else None,
        use_cpu=not torch.cuda.is_available(),
        **{
            key: config[key]
            for key in (
                "per_device_train_batch_size",
                "per_device_eval_batch_size",
                "gradient_accumulation_steps",
                "num_train_epochs",
                "learning_rate",
                "weight_decay",
                "adam_beta1",
                "adam_beta2",
                "adam_epsilon",
                "max_grad_norm",
                "optim",
                "lr_scheduler_type",
                "warmup_ratio",
                "seed",
                "bf16",
                "gradient_checkpointing",
                "logging_steps",
                "save_steps",
                "save_total_limit",
                "eval_steps",
                "dataloader_num_workers",
                "ddp_timeout",
            )
        },
    )
    if training_args.world_size != config["world_size"] or training_args.n_gpu > 1:
        raise ValueError("Use torchrun with one process per GPU or select a single GPU")
    if training_args.should_log:
        horizon = (
            f"{config['schedule_steps']} steps" if config["schedule_steps"] else f"{config['num_train_epochs']} epochs"
        )
        cutoff = config["stop_after"]
        stop = f", stop at step {cutoff}" if cutoff and cutoff != config["schedule_steps"] else ""
        print(
            f"SceneLM-{args.size} · {len(train_data)} training samples · {horizon}{stop} · "
            f"learning rate {config['learning_rate']:.6g} · output {args.output}",
            flush=True,
        )
    if args.smoke:
        model = tiny_model(base, args.attention)
    else:
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            base,
            dtype=torch.bfloat16,
            attn_implementation=args.attention,
            use_safetensors=True,
        )
        model.enable_input_require_grads()
    model.requires_grad_(True)
    model.config.use_cache = False
    model.config.text_config.use_cache = False
    trainer = TokenTrainer(
        model=model,
        args=training_args,
        train_dataset=train_data,
        eval_dataset=val_data,
        processing_class=processor,
        data_collator=Collator(processor.tokenizer.pad_token_id, args.attention == "flash_attention_2"),
        callbacks=[ReleaseCheckpoint(config)],
    )
    trainer.model_accepts_loss_kwargs = False
    trainer.train(resume_from_checkpoint=str(args.resume) if args.resume else None)
    model.config.use_cache = True
    model.config.text_config.use_cache = True
    trainer.save_model()
    trainer.save_state()
    if trainer.is_world_process_zero():
        write_metadata(args.output, config)
