import json
import sys

import pytest
from PIL import Image

from oval.__main__ import main
from oval.client import crawl
from oval.datasets import DATASETS, PATTERNS, SEQUENCES, inputs
from oval.packed import records
from oval.pipeline import Pipeline
from oval.quality import decision, judge, pack
from oval.recipe import JUDGE, recipe
from scenelm.reference import split_members


def obj(index, x, y=100, label="cup"):
    return {"id": index, "l": label, "u": [x, y], "s": "red ceramic"}


def yes(**kwargs):
    return '{"reason":"grounded","ok":true}'


@pytest.mark.parametrize(
    ("dataset", "bucket"),
    [
        ("coco2017", "removed_objects"),
        ("navila", "removed_objects"),
        ("scannet", "skipped_objects"),
        ("matterport3d", "skipped_objects"),
    ],
)
def test_duplicate_routes(dataset, bucket):
    settings = recipe(dataset)
    # IDs 0 and 1 are exactly distance 20. ID 2 is close only to the suppressed twin.
    candidates = [obj(0, 120), obj(1, 100, label=" CUP "), obj(2, 80), obj(3, 120, label="plate")]
    judgments = judge(yes, JUDGE["model"], b"pixels", "image/jpeg", candidates, settings, 2)
    assert [j["id"] for j in judgments] == [2, 1, 0, 3]
    assert ("duplicate_of" in judgments[1]) == (bucket == "skipped_objects")
    row = pack("example.jpg", settings, candidates, judgments)
    assert row["duplicate_verdict"] == settings["duplicate_verdict"]
    assert [o["id"] for o in row["objects"]] == [0, 2, 3]
    (dropped,) = row[bucket]
    assert dropped["id"] == 1 and dropped["reason"] == "Duplicate" and dropped["duplicate_of"] == 0
    assert len(row["removed_objects"]) + len(row["skipped_objects"]) == 1
    assert "verdict" not in candidates[1]


def test_actual_judge_request_and_rejection_only_record():
    calls = []

    def record(**kwargs):
        calls.append(kwargs)
        return "<think>text</think>" + '\x60\x60\x60json\n[{"reason":"off","ok":false}]\n\x60\x60\x60'

    candidate = [obj(0, 467, 712)]
    cfg = recipe("hm3d")
    response = judge(record, JUDGE["model"], b"pixels", "image/jpeg", candidate, cfg, 1)
    (call,) = calls
    assert call["model"] == "Qwen/Qwen3-VL-30B-A3B-Instruct-FP8"
    assert call["temperature"] == 0.1 and call["top_p"] == 0.9 and call["max_tokens"] == 1024
    system, user = call["messages"]
    assert system["content"] == JUDGE["system_prompt"]
    image, text = user["content"]
    assert image["image_url"]["url"] == "data:image/jpeg;base64,cGl4ZWxz"
    assert (
        text["text"] == "Object to quality-check:\ncup xy=(467, 712)\n\nCheck this single object. Return a JSON object."
    )
    row = pack("a.jpg", cfg, candidate, response)
    assert row["objects"] == [] and row["removed_objects"][0]["reason"] == "off"
    assert pack("a.jpg", cfg, [], []) is None
    with pytest.raises(ValueError):
        pack("a.jpg", cfg, candidate, [])
    with pytest.raises(ValueError):
        pack("a.jpg", cfg, candidate, [dict(response[0], l="other")])


def test_recover_explicit_boolean_from_nonstandard_json():
    assert decision('{"reason":"wall","ok": False}') == ("bad", "wall")
    assert decision('{"ok": true, "reason":"red cup') == ("good", "red cup")


def test_malformed_never_accepted():
    calls = []

    def fail(**kwargs):
        calls.append(kwargs)
        return '{"reason":"incomplete"}'

    (verdict,) = judge(fail, "test", b"pixels", "image/jpeg", [obj(0, 0)], recipe("folder"), 1)
    assert len(calls) == 3 and verdict["verdict"] == "skip" and verdict["reason"] == "parse_failure"


def test_crawl_filter_is_separate_from_judge():
    proposals = [{"id": i, "u": [100, 200], "coverage": 50, "description": "A cup."} for i in range(2)]

    def respond(**kwargs):
        if kwargs["response_format"]["type"] == "json_schema":
            assert kwargs["chat_template_kwargs"] == {"enable_thinking": False}
            return '{"label":"cup","short_description":"Red cup."}'
        prompt = kwargs["messages"][0]["content"]
        assert "50.000%" in prompt
        return '{"id":0,"keep":false}' if "Object:0:" in prompt else '{"id":1,"keep":true}'

    assert len(crawl(respond, "model", proposals, False, 1)) == 2
    (item,) = crawl(respond, "model", proposals, True, 1)
    assert item["proposal_id"] == 1 and item["id"] == 0


def test_plan_shows_dataset_settings(tmp_path, monkeypatch, capsys):
    Image.new("RGB", (12, 12)).save(tmp_path / "a.jpg")
    monkeypatch.setattr(sys, "argv", ["oval", "plan", str(tmp_path)])
    main()
    assert json.loads(capsys.readouterr().out) == {
        "dataset": "folder",
        "split": "train",
        "images": 1,
        "crawl_filter": True,
        "duplicate_verdict": "skip",
    }


def test_recovery_after_server_failure(tmp_path, monkeypatch):
    root = tmp_path / "images"
    root.mkdir()
    path = root / "a.png"
    Image.new("RGB", (12, 12)).save(path)
    out = tmp_path / "work"
    calls = []

    def describe(self, data):
        calls.append(data)
        return [{"id": 0, "u": [200, 300], "coverage": 30, "description": "A cup"}]

    monkeypatch.setattr(Pipeline, "describe", describe)

    def respond(self, **kwargs):
        if "response_format" in kwargs:
            if kwargs["response_format"]["type"] == "json_schema":
                return '{"label":"cup","short_description":"a red cup"}'
            return '{"id":0,"keep":true}'
        if unavailable:
            raise OSError("judge down")
        return yes()

    monkeypatch.setattr("oval.client.Client.__call__", respond)

    def invoke(stage, *extra):
        monkeypatch.setattr(sys, "argv", ["oval", stage, str(root), "-o", str(out), *extra])
        main()

    unavailable = True
    with pytest.raises(SystemExit):
        invoke("run")
    assert not (out / "packed.jsonl").exists()
    assert "judge down" in (out / "failures.jsonl").read_text()
    unavailable = False
    invoke("run")
    invoke("pack")
    (row,) = records(out / "packed.jsonl", root)
    assert row["image"] == "a.png" and row["objects"][0]["l"] == "cup"
    assert len(calls) == 1 and str(tmp_path) not in (out / "recipe.json").read_text()
    with pytest.raises(SystemExit):
        invoke("run", "--judge-model", "unrelated")
    Image.new("RGB", (10, 10)).save(path)
    with pytest.raises(SystemExit):
        invoke("pack")
    invoke("run")
    assert len(calls) == 2


@pytest.mark.parametrize(
    ("dataset", "split", "filename"),
    [
        ("coco2017", "train", "train2017/01.jpg"),
        ("coco2017", "unlabeled", "unlabeled2017/01.jpg"),
        ("grandtourfrontier", "train", "RGB_rectified/rect_001.png"),
        ("navila", "train", "full_train/raw_frames/video/1.jpg"),
        ("matterport3d", "train", "v1/scans/17DRP5sb8fy/undistorted_color_images/1.jpg"),
        ("sunrgbd", "train", "image/train/1.jpg"),
        ("nuscenes", "train", "samples/CAM_BACK/sample.jpg"),
        ("nuimages", "train", "samples/CAM_FRONT/sample.jpg"),
        ("scannet", "train", "scans/scene0001_00/color/1.jpg"),
        ("hm3d", "train", "00000-kfPV7w3FaU5/color/1.jpg"),
    ],
)
def test_training_inputs(tmp_path, dataset, split, filename):
    path = tmp_path / filename
    path.parent.mkdir(parents=True)
    path.touch()
    if dataset == "nuimages":
        meta = tmp_path / "v1.0-train"
        meta.mkdir()
        (meta / "sample.json").write_text('[{"key_camera_token":"first"}]')
        (meta / "sample_data.json").write_text(
            json.dumps([{"token": "first", "filename": filename}, {"token": "other"}])
        )
    if dataset == "nuscenes":
        (tmp_path / "train-images.txt").write_text(filename + "\n")
    if dataset == "sunrgbd":
        (tmp_path / "train13.txt").write_text(filename + " other-data.png\n")
    if dataset in {"scannet", "hm3d"}:
        held_out = next(iter(split_members(dataset)["val"]))
        wrong = path.parent.parent.parent / held_out / "color" / "2.jpg"
        wrong.parent.mkdir(parents=True)
        wrong.touch()
    assert list(inputs(tmp_path, dataset, split, 0, 0, 1)) == [filename]


def test_dataset_choices_match_adapters():
    assert set(DATASETS) == set(PATTERNS) | set(SEQUENCES) | {"nuimages", "nuscenes", "sunrgbd"}


def test_shards_limit_and_invalid_recipe(tmp_path):
    for i in range(6):
        (tmp_path / f"{i}.jpg").touch()
    assert list(inputs(tmp_path, "folder", "train", 5, 0, 2)) == ["0.jpg", "2.jpg", "4.jpg"]
    assert list(inputs(tmp_path, "folder", "train", 5, 1, 2)) == ["1.jpg", "3.jpg"]
    with pytest.raises(ValueError):
        recipe("scannet", "unlabeled")
