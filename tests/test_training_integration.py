"""Optional CPU test using a local Qwen3-VL tokenizer, processor and config."""

import json
import os
import subprocess
import sys

import pytest
from PIL import Image


@pytest.mark.skipif(not os.getenv("SCENELM_TEST_BASE"), reason="Set SCENELM_TEST_BASE to a local Qwen3-VL checkpoint")
def test_optimizer_resume_and_inference(tmp_path):
    from safetensors.torch import load_file

    from scenelm import SceneLM

    image = Image.new("RGB", (128, 96), "green")
    image.save(tmp_path / "frame.png")
    pack = tmp_path / "packed.jsonl"
    row = dict(
        version=1, dataset_name="folder", image="frame.png", objects=[dict(l="card", s="green card", u=[500, 500])]
    )
    pack.write_text(json.dumps(row) + "\n")
    args = [
        sys.executable,
        "-m",
        "training",
        "run",
        "2B",
        "--smoke",
        "--base",
        os.environ["SCENELM_TEST_BASE"],
        "--pack",
        pack,
        "--images",
        tmp_path,
    ]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", OMP_NUM_THREADS="2")

    def run(output, *extra):
        subprocess.run([*args, "-o", output, *extra], env=env, check=True, timeout=180)

    resumed = tmp_path / "resumed"
    run(resumed, "--stop-after", "1")
    first = resumed / "checkpoint-1"
    assert (first / "optimizer.pt").is_file()
    assert (first / "scenelm_metadata.json").is_file()
    before = load_file(first / "model.safetensors")
    run(resumed, "--resume", first)
    state = json.loads((resumed / "trainer_state.json").read_text())
    assert state["global_step"] == state["max_steps"] == 2
    after = load_file(resumed / "model.safetensors")
    assert any(not tensor.equal(before[key]) for key, tensor in after.items())
    continuous = tmp_path / "continuous"
    run(continuous)
    control = load_file(continuous / "model.safetensors")
    assert all(tensor.equal(control[key]) for key, tensor in after.items())
    assert (resumed / "scenelm_metadata.json").is_file()
    model = SceneLM.from_pretrained(resumed, device="cpu", max_tokens=2)
    assert isinstance(model.generate(image, model.prompts["system"], model.prompts["add"], 2), str)
