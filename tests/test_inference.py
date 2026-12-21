import io
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from scenelm import SceneGraphBuilder, SceneLM, read_rgbd
from scenelm.__main__ import main
from scenelm.formats import read_scene
from scenelm.model import DEFAULT_MODEL
from scenelm.preview import search
from scenelm.reference import inference_metadata
from scenelm.workflows import run_sequence

RGB = np.zeros((9, 9, 3), dtype=np.uint8)
K = np.array([[4, 0, 4], [0, 4, 4], [0, 0, 1]])
DEPTH = np.full((9, 9), 2.0)
CUP = {"l": "cup", "u": [500, 500], "s": "blue ceramic"}


def fake_model(*responses):
    values = iter(responses)
    return SceneLM(lambda *_: json.dumps(next(values)), inference_metadata("2B"))


def test_hub_and_cli_image(tmp_path, monkeypatch, capsys):
    calls = []
    image = tmp_path / "input.png"
    Image.fromarray(RGB).save(image)
    settings = inference_metadata("2B")
    (tmp_path / "scenelm_metadata.json").write_text(json.dumps(settings))

    def download(**kwargs):
        calls.append(kwargs)
        return tmp_path

    def load(path, metadata, device):
        assert path == tmp_path and metadata == settings
        return lambda *_: json.dumps([CUP])

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=download))
    monkeypatch.setattr("scenelm.model._transformers", load)
    monkeypatch.delenv("SCENELM_MODEL", raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["scenelm", "image", "input.png"])
    main()
    assert len(calls) == 1
    assert calls[0]["repo_id"] == DEFAULT_MODEL == "scenelm/SceneLM-2B"
    assert calls[0]["revision"] == "v1.0"
    assert {"*.safetensors", "*.json", "chat_template.jinja"} <= set(calls[0]["allow_patterns"])
    out = tmp_path / "outputs/input"
    detections = json.loads((out / "objects.json").read_text())
    assert json.loads(capsys.readouterr().out)["detections"] == detections
    assert detections == [{"label": "cup", "object_uv": [500, 500], "description": "blue ceramic"}]
    with Image.open(out / "overlay.png") as overlay:
        assert overlay.height > RGB.shape[0]
    (tmp_path / "scenelm_metadata.json").write_text(json.dumps(dict(settings, max_pixels=100)))
    with pytest.raises(ValueError, match="max_pixels"):
        SceneLM.from_pretrained(tmp_path)


@pytest.mark.parametrize("size", ["2B", "4B", "8B"])
def test_python_size_alias(tmp_path, monkeypatch, size):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "scenelm_metadata.json").write_text(json.dumps(inference_metadata(size)))

    def download(**kwargs):
        assert kwargs["repo_id"] == f"scenelm/SceneLM-{size}"
        assert kwargs["revision"] == "v1.0"
        return tmp_path

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=download))
    monkeypatch.setattr("scenelm.model._transformers", lambda *_: lambda *_: "[]")
    assert SceneLM.from_pretrained(size).order == inference_metadata(size)["shuffle_object_order"]


def test_legacy_checkpoint_and_metadata_precedence(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="scenelm_metadata.json"):
        SceneLM.from_pretrained(tmp_path)
    settings = inference_metadata("2B")
    (tmp_path / "abzu_metadata.json").write_text(json.dumps(settings))
    monkeypatch.setattr("scenelm.model._transformers", lambda *_: lambda *_: "[]")
    assert SceneLM.from_pretrained(tmp_path).prompts == settings["prompt_set_resolved"]
    assert inference_metadata("2B", tmp_path) == settings
    (tmp_path / "scenelm_metadata.json").write_text(json.dumps(dict(settings, max_pixels=100)))
    with pytest.raises(ValueError, match="max_pixels"):
        SceneLM.from_pretrained(tmp_path)


def test_served_sequence(tmp_path, monkeypatch):
    calls = []
    responses = iter([[CUP], [], [{"id": 1, "l": "mug"}]])

    def respond(request, timeout):
        assert request.full_url == "http://localhost:8000/v1/chat/completions"
        assert request.get_header("Authorization") == "Bearer server-key"
        body = json.loads(request.data)
        assert body["model"] == "served" and body["max_tokens"] == 512
        photo, text = body["messages"][1]["content"]
        assert photo["image_url"]["url"].startswith("data:image/jpeg;base64,")
        calls.append(text["text"])
        data = {"choices": [{"message": {"content": json.dumps(next(responses))}}]}
        return io.BytesIO(json.dumps(data).encode())

    monkeypatch.setenv("SCENELM_API_KEY", "server-key")
    monkeypatch.setenv("HF_TOKEN", "unrelated")
    monkeypatch.setattr("scenelm.model.urlopen", respond)
    model = SceneLM.from_server("http://localhost:8000/v1/", "served")
    builder = SceneGraphBuilder(model)
    for _ in range(2):
        builder.process_frame(RGB, DEPTH, K, np.eye(4))
    assert calls[0] == "Detect all objects."
    assert calls[1].splitlines()[1] == calls[2].splitlines()[1]
    assert json.loads(calls[1].splitlines()[1]) == [dict(CUP, id=1)]
    assert builder.scene_state[0]["label"] == "mug"


def test_truncation_and_loop():
    model = SceneLM(lambda *_: '[{"l":"cup","u":[2,5]},{"l":', inference_metadata("2B"))
    with pytest.warns(UserWarning, match="Truncated"):
        assert model.detect(RGB)[0]["label"] == "cup"
    loop = [{"l": "car" if i % 2 else "sedan", "u": [30 * i, 5]} for i in range(11)]
    assert len(fake_model(loop[:10]).detect(RGB)) == 10
    assert [o["label"] for o in fake_model([*loop, CUP, dict(CUP, u=[-1, 0])]).detect(RGB)] == ["cup"]


def test_context_edit_remove_visibility_and_reset():
    left = {"l": "dish", "u": [0, 500]}
    builder = SceneGraphBuilder(
        fake_model([CUP, left], [], [{"id": 1, "remove": True}, {"id": "2", "u": [750, 500]}], [CUP], [CUP])
    )
    builder.process_frame(RGB, DEPTH, K, np.eye(4))
    scene = builder.process_frame(RGB, DEPTH, K, np.eye(4))
    assert builder.last_step["context_ids"] == ["2", "1"]
    assert builder.last_step["removed"] == ["2"] and builder.last_step["edited"] == ["1"]
    assert len(scene) == 1 and scene[0]["xyz_world"] == [1, 0, 2]
    occluded = DEPTH.copy()
    occluded[4, 6] = 1
    occluded[4, 4] = np.nan
    assert builder.process_frame(RGB, occluded, K, np.eye(4)) == scene
    assert builder.last_step["context_ids"] == [] and builder.last_step["invalid_depth"] == 1
    builder.reset()
    assert builder.process_frame(RGB, DEPTH, K, np.eye(4))[0]["id"] == "1"


def test_npz_map_and_viewer(tmp_path):
    pose = np.eye(4)
    pose[0, 3] = 1
    path = tmp_path / "example.npz"
    np.savez(path, rgb=RGB[None], depth=(DEPTH[None] * 1000).astype("uint16"), T_c2w=pose[None, :3], K=K)
    out = tmp_path / "map"
    run_sequence(fake_model([dict(CUP, s="blue </script><script>")]), path, out)
    obj = read_scene(out / "scene_state.json")[0]
    assert obj["xyz_world"] == [1, 0, 2]
    assert json.loads((out / "scene_metadata.json").read_text())["depth_unit"] == "m"
    assert json.loads((out / "steps.jsonl").read_text())["added"] == ["1"]
    assert search([obj], "BLUE cup") == [obj] and not search([obj], "green")
    viewer = (out / "view.html").read_text()
    assert "#000000" in viewer and "blue </script>" not in viewer and "__MAP_JSON__" not in viewer
    assert next(read_rgbd(str(path), 0.01))[1][0, 0] == 20


def test_pose_check(tmp_path):
    path = tmp_path / "ambiguous.npz"
    poses = np.eye(4)[None]
    np.savez(path, rgb=RGB[None], depth=DEPTH[None], K=K, T_c2w=poses, T_w2c=poses)
    with pytest.raises(ValueError, match="exactly one"):
        next(read_rgbd(path))
    with pytest.raises(ValueError, match="rigid"):
        SceneGraphBuilder(fake_model([])).process_frame(RGB, DEPTH, K, 2 * np.eye(4))
