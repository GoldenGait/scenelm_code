import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def invoke(tmp_path, script, *args, **settings):
    for program in ("docker", "apptainer", "sbatch"):
        path = tmp_path / program
        path.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@"\n')
        path.chmod(0o755)
    data = tmp_path / "data folder"
    data.mkdir(exist_ok=True)
    env = {
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
        "DATA_DIR": str(data),
        "OUTPUT_DIR": str(tmp_path / "output folder"),
        "CACHE_DIR": str(tmp_path / "cache folder"),
        **settings,
    }
    result = subprocess.run(
        [ROOT / "scripts" / script, *args], cwd=tmp_path, text=True, capture_output=True, check=True, env=env
    )
    return result.stdout.splitlines()


@pytest.mark.parametrize("runtime", ["docker", "apptainer"])
def test_mounts_and_argument_boundaries(tmp_path, runtime):
    args = invoke(tmp_path, "local/run.sh", "python", "a b.py", RUNTIME=runtime, GPUS="1", CUDA_VISIBLE_DEVICES="3")
    assert f"{tmp_path}/data folder:/data:ro" in args
    assert f"{tmp_path}/output folder:/outputs:rw" in args
    assert args[-2:] == ["python", "a b.py"]
    if runtime == "apptainer":
        assert "--nv" in args and "CUDA_VISIBLE_DEVICES=3" in args
    else:
        assert "--gpus" in args


def test_training_shared_memory(tmp_path):
    args = invoke(tmp_path, "local/run.sh", "torchrun", PROFILE="training", SHM_SIZE="8g")
    assert args[args.index("--shm-size") + 1] == "8g"


@pytest.mark.parametrize("runtime", ["docker", "apptainer"])
def test_optional_farm_mounts(tmp_path, runtime):
    farm = tmp_path / "FARM-Project"
    (farm / "src/scene_graph").mkdir(parents=True)
    (farm / "scripts").mkdir()
    args = invoke(
        tmp_path,
        "local/run.sh",
        "scenelm-farm",
        "--help",
        PROFILE="farm",
        RUNTIME=runtime,
        FARM_ROOT=str(farm),
        VLLM_API_KEY="sensitive",
    )
    assert f"{farm}/src:/farm/src:ro" in args and f"{farm}/scripts:/farm/scripts:ro" in args
    assert "sensitive" not in " ".join(args)
    assert args[-2:] == ["scenelm-farm", "--help"]


@pytest.mark.parametrize(
    ("role", "model", "port"), [("parser", "qwen3.5-9b", "8000"), ("embedder", "qwen3-emb-0.6b", "8002")]
)
def test_farm_models(tmp_path, role, model, port):
    program = tmp_path / "vllm"
    program.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@"\n')
    program.chmod(0o755)
    args = invoke(tmp_path, "local/farm_serve.sh", role, PORT="")
    assert args[args.index("--port") + 1] == port
    assert args[args.index("--served-model-name") + 1] == model
    assert args[args.index("--dtype") + 1] == "half"


def test_slurm_and_spooled_job(tmp_path):
    args = invoke(tmp_path, "slurm/submit.sh", "python", "two words", GPUS="2", PARTITION="gpu", ACCOUNT="project")
    assert {"--partition=gpu", "--account=project", "--gres=gpu:2"} <= set(args)
    assert args[-3:] == [str(ROOT), "python", "two words"]
    command = invoke(tmp_path, "slurm/job.sh", *args[-3:], RUNTIME="apptainer")
    assert command[-2:] == ["python", "two words"] and "--nv" not in command


def test_no_implicit_sif_overwrite(tmp_path):
    existing = tmp_path / "file.sif"
    existing.write_text("existing")
    with pytest.raises(subprocess.CalledProcessError):
        invoke(tmp_path, "local/to_sif.sh", SIF=str(existing))
    assert existing.read_text() == "existing"


def test_token_names_only_in_docker_command(tmp_path):
    assert "HF_TOKEN" not in invoke(tmp_path, "local/run.sh")
    args = invoke(tmp_path, "local/run.sh", HF_TOKEN="placeholder", SCENELM_API_KEY="placeholder")
    assert {"HF_TOKEN", "SCENELM_API_KEY"} <= set(args)
    assert "placeholder" not in " ".join(args)
