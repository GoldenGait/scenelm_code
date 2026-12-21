import json
import pickle
import sys
import types

import numpy as np
import pytest

from oval.packed import image_path, records
from scenelm.formats import read_scene, world_point
from scenelm.smoke import check_example, make_example


@pytest.fixture
def example(tmp_path):
    path = tmp_path / "synthetic example"
    make_example(path)
    return path


def test_geometry_and_scene_agree_after_move(example):
    path = example.rename(example.parent / "moved")
    assert check_example(path)["synthetic_xyz"] == [1, 0, 2]
    assert np.allclose(world_point(path, 0, 6, 5), [1.5, 0.25, 2])
    with pytest.raises(FileExistsError):
        make_example(path)


def test_invalid_geometry(example):
    with pytest.raises(ValueError, match="outside"):
        world_point(example, 0, -1, 3)
    np.save(example / "depth/000000.npy", np.zeros((8, 8)))
    with pytest.raises(ValueError, match="valid depth"):
        world_point(example, 0, 4, 4)
    camera = example / "camera.json"
    cfg = json.loads(camera.read_text())
    cfg["frames"]["000000"]["T_w2c"][0][0] = -1
    camera.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="rigid"):
        world_point(example, 0, 4, 4)


def test_duplicate_scene_id(example):
    scene = example / "scene_state.json"
    scene.write_text(json.dumps(read_scene(scene) * 2))
    with pytest.raises(ValueError, match="Duplicate"):
        read_scene(scene)


def test_training_channels_and_invalid_coordinate(example):
    path = example / "packed.jsonl"
    (row,) = records(path, example)
    assert row["skipped_objects"][0]["reason"] == "Duplicate"
    assert row["removed_objects"][0]["l"] == "chair"
    row["objects"] = []
    path.write_text(json.dumps(row) + "\n")
    assert list(records(path, example)) == [row]
    row["removed_objects"][0]["u"] = [3, 1001]
    with path.open("a") as stream:
        stream.write(json.dumps(row))
    with pytest.raises(ValueError, match="line 2"):
        list(records(path, example))


def test_image_path_rejects_escape(example):
    external = example.parent / "external"
    external.touch()
    (example / "link").symlink_to(external)
    for image in ["../external", str(external), "link", r"C:\external"]:
        with pytest.raises(ValueError):
            image_path(example, image)


def test_pickle_class_rename_requires_legacy_module(monkeypatch):
    # Only deserialize our own synthetic data. This demonstrates why the public reader uses JSON.
    name = "_old_crawler_module"
    old = types.ModuleType(name)
    old.WrappedSample = type("WrappedSample", (), {"__module__": name})
    monkeypatch.setitem(sys.modules, name, old)
    blob = pickle.dumps(old.WrappedSample())
    monkeypatch.delitem(sys.modules, name)
    with pytest.raises(ModuleNotFoundError):
        pickle.loads(blob)
