import json
from pathlib import Path

import pytest

from scenelm.reference import inference_metadata, manifest, split_members, summary


def test_farm_exclusions_and_coverage():
    assert summary() == {
        "model": "2B",
        "splits": {"scannet": {"train": 1201, "val": 312}, "hm3d": {"train": 763, "val": 100}},
        "farm_frames": {"scannet": 4596, "hm3d": 24436},
    }
    farm = manifest("farm")
    assert len(set(farm["hm3d_exclude"])) == 37
    for name in ("scannet", "hm3d"):
        train, val = split_members(name).values()
        assert train.isdisjoint(val)
        assert len(farm["geometry"][name]["frames"]) == 30


def test_packed_sources_and_qc():
    oval = manifest("oval")
    inputs = oval["inputs"]
    assert len(inputs) == 10
    assert len({p["dataset"] for p in inputs}) == 9
    assert [p["dataset"] for p in inputs if p["split"] != "train"] == ["coco2017"]
    for p in inputs:
        assert p["crawl_filter"] == (p["dataset"] not in {"scannet", "hm3d"})
        inline = p["dataset"] in {"scannet", "hm3d", "matterport3d"}
        assert p["dedup_stage"] == ("inline" if inline else "postprocess")
        assert p["duplicate_verdict"] == ("skip" if inline else "bad")
    judge = oval["judge"]
    assert judge["per_object_max_tokens"] == 1024
    assert judge["dedup_distance_thresh_norm"] == 20
    assert judge["query_mode"] == "per_object" and judge["judge_criteria"] == "point_label"
    assert "xy=(50, 20)" in judge["user_template"].format(label="box", x=50, y=20)


@pytest.mark.parametrize("size", ["2B", "4B", "8B"])
def test_checkpoint_metadata_allowlist(tmp_path, size):
    assert manifest("models")["models"][size]["repo_id"] == f"scenelm/SceneLM-{size}"
    metadata = inference_metadata(size)
    assert (metadata["min_pixels"], metadata["max_pixels"]) == (784, 100352)
    assert metadata["prompt_set_resolved"]["object_fields"] == "l,u,s"
    path = tmp_path / "scenelm_metadata.json"
    path.write_text(json.dumps(dict(metadata, extra="omit this field")))
    assert inference_metadata(size, tmp_path) == metadata
    path.write_text(json.dumps(dict(metadata, max_pixels=50176)))
    with pytest.raises(ValueError, match="max_pixels"):
        inference_metadata(size, tmp_path)


@pytest.mark.parametrize(
    "size,steps,stop,stage", [("2B", 7418, 7418, 2), ("4B", None, None, 2), ("8B", 29668, 29000, 3)]
)
def test_group_training_schedule(size, steps, stop, stage):
    profile = manifest("training")["profiles"][size]
    assert (profile["schedule_steps"], profile["stop_after"]) == (steps, stop)
    config = Path("training/configs") / profile["deepspeed"]
    assert json.loads(config.read_text())["zero_optimization"]["stage"] == stage


def test_verify_rejects_changed_file(tmp_path, monkeypatch):
    import hashlib

    from scenelm import reference

    model = manifest("models")
    model["models"]["2B"]["sha256"] = {"test.bin": hashlib.sha256(b"expected").hexdigest()}
    (tmp_path / "scenelm_metadata.json").write_text(json.dumps(inference_metadata("2B")))
    monkeypatch.setattr(reference, "manifest", lambda name: model if name == "models" else manifest(name))
    file = tmp_path / "test.bin"
    file.write_bytes(b"expected")
    reference.verify_checkpoint("2B", tmp_path)
    file.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum mismatch"):
        reference.verify_checkpoint("2B", tmp_path)


@pytest.mark.parametrize("dataset", ["scannet", "hm3d"])
def test_rejects_held_out_training_membership(tmp_path, monkeypatch, dataset):
    from scenelm import reference

    farm = manifest("farm")
    if dataset == "scannet":
        # Simulate another capture of an evaluation room.
        first = next(iter(farm["geometry"]["scannet"]["frames"]))
        leaked = first.split("_")[0] + "_99"
    else:
        # Check the full exclusion list, including scenes outside the 30-scene benchmark.
        leaked = next(s for s in farm["hm3d_exclude"] if s not in farm["geometry"]["hm3d"]["frames"])
    filename = f"{dataset}.csv"
    rows = (reference.ROOT / filename).read_text()
    (tmp_path / filename).write_text(rows + f"{leaked},train\n")
    (tmp_path / "farm.json").write_text(json.dumps(farm))
    monkeypatch.setattr(reference, "ROOT", tmp_path)
    with pytest.raises(ValueError, match="held-out"):
        split_members(dataset)
