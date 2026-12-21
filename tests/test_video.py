import json
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from scenelm import read_rgbd, video
from scenelm.alignment import apply_similarity_to_w2c, estimate_world_similarity


def pose(x):
    matrix = np.eye(4)
    matrix[0, 3] = -x
    return matrix


def test_collinear_cameras_use_orientation():
    source = [pose(i) for i in range(3)]
    rotation = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    translation = np.array([20, 1, 2])
    target = [apply_similarity_to_w2c(p, 2, rotation, translation) for p in source]
    scale, R, t = estimate_world_similarity(source, target)
    assert scale == pytest.approx(2)
    np.testing.assert_allclose(R, rotation)
    np.testing.assert_allclose(t, translation)


@pytest.mark.parametrize(("name", "unit"), [("small", "relative"), ("nested", "m")])
def test_windows_and_reuse(tmp_path, monkeypatch, name, unit):
    source = tmp_path / "movie.mp4"
    source.write_bytes(b"example")
    calls = []

    def sample(path, folder, fps, limit):
        paths = [folder / f"{i:06}.jpg" for i in range(10)]
        for p in paths:
            Image.new("RGB", (16, 12)).save(p)
        return paths

    def inference(images, ref_view_strategy, process_res):
        assert ref_view_strategy == "middle" and process_res == 504
        n = len(images)
        calls.append(n)
        factor = len(calls)
        return SimpleNamespace(
            depth=np.full((n, 6, 8), 2.0 * factor),
            intrinsics=[np.eye(3)] * n,
            extrinsics=[pose(i * factor)[:3] for i in range(n)],
        )

    monkeypatch.setattr(video, "_sample", sample)
    monkeypatch.setattr(video, "_load_depth", lambda *_: SimpleNamespace(inference=inference))
    output = tmp_path / "geometry"
    options = dict(chunk_size=6, overlap=3, depth_model=name)
    for _ in range(2):
        assert video.prepare_video(source, output, **options) == output
    assert calls == [6, 6, 6]
    frames = list(read_rgbd(output))
    assert len(frames) == 10
    for i, (_, depth, _, matrix) in enumerate(frames):
        np.testing.assert_allclose(matrix, pose(i))
        np.testing.assert_allclose(depth, 2.0)
    metadata = json.loads((output / "metadata.json").read_text())
    assert metadata["depth_unit"] == unit and str(tmp_path) not in str(metadata)
    with pytest.raises(ValueError, match="settings changed"):
        video.prepare_video(source, output, **options, fps=2)
    source.write_bytes(b"different")
    with pytest.raises(ValueError, match="settings changed"):
        video.prepare_video(source, output, **options)


def test_interrupted_video(tmp_path, monkeypatch):
    source = tmp_path / "input.mp4"
    source.touch()
    output = tmp_path / "geometry"
    with pytest.raises(ValueError, match="overlap"):
        video.prepare_video(source, output, overlap=1)

    def abort(*args):
        raise RuntimeError("interrupted")

    monkeypatch.setattr(video, "_sample", abort)
    with pytest.raises(RuntimeError, match="interrupted"):
        video.prepare_video(source, output)
    assert not output.exists()
