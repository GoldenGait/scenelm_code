import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from evaluation.farm.adapter import RECIPE, objects
from evaluation.farm.metrics import score
from evaluation.farm.queries import REFERENCE, select, split


@pytest.mark.parametrize(("dataset", "n", "population"), [("scannet", 13076, 13288), ("hm3d", 30000, 528165)])
def test_split_metadata(dataset, n, population):
    rows = split(dataset)
    assert len(rows) == 30
    assert sum(r["population"] for r in rows.values()) == population
    count = 0
    for row in rows.values():
        indices = row["indices"]
        if indices == "all":
            count += row["population"]
        else:
            assert indices == sorted(set(indices))
            assert 0 <= indices[0] <= indices[-1] < row["population"]
            count += len(indices)
    assert count == n == REFERENCE["point_in_box"][dataset]["queries"]
    assert RECIPE["flags"]["spatial-method"] == "unified_soft_w50"
    assert RECIPE["flags"]["pre-filter-k"] == -1
    assert RECIPE["flags"]["max-predictions"] == 20
    assert RECIPE["vertical_axis_metadata"] == {"scannet": "z", "hm3d": "y"}
    assert round(n * REFERENCE["point_in_box"][dataset]["acc@1"]) == (5054 if dataset == "scannet" else 2038)


def test_select_locked_population():
    spec = dict(indices=[0, 2], population=3, sha256=hashlib.sha256(b"a\nc").hexdigest())
    data = [SimpleNamespace(uid=uid, target_id=i) for i, uid in enumerate("cba")]
    assert select(data, spec) == {"a": 2, "c": 0}
    data[0].uid = "d"
    with pytest.raises(ValueError, match="differs"):
        select(data, spec)
    with pytest.raises(ValueError, match="population"):
        select(data[:-1], spec)


def test_converter_filters_without_reordering():
    points, captions, classes = objects(
        [
            dict(label=" lamp ", description="red", xyz_world=[1, 2, 3]),
            dict(label="wall", xyz_world=[1, float("nan"), 3]),
            dict(label="", description="  ", xyz_world=[4, 5, 6]),
            dict(description="rack", xyz_world=[7, 8, 9]),
        ]
    )
    assert points.tolist() == [[1, 2, 3], [7, 8, 9]]
    assert captions == ["lamp. red", "rack"]
    assert classes == ["lamp", "rack"]


# The first candidate overlaps the box, but its center is just outside.
MISS = {"bbox_min": [0.9, 0, 0], "bbox_max": [1.12, 1, 1]}
EDGE = {"bbox_min": [0.75, 0, 0], "bbox_max": [1.25, 1, 1]}
BOX = SimpleNamespace(bbox_min=[0] * 3, bbox_max=[1] * 3)


def record(uid, rank):
    return dict(uid=uid, scene_id="s", target_id=7, ranked=[MISS] * (rank - 1) + [EDGE] if rank else [MISS])


def test_score_zero_inflation_inclusive_edges_and_full_rr():
    records = [record(str(i), i) for i in (1, 5, 10, 20, 0)]
    records[-1]["method"] = "fallback"
    result = score(records, {r["uid"]: ("s", 7) for r in records}, lambda _: {7: BOX})
    assert result["queries"] == 5
    assert result["acc@1"] == result["frac_top1_inside"] == 0.2
    assert result["recall@5"] == 0.4
    assert result["recall@10"] == 0.6
    assert result["mrr"] == pytest.approx((1 + 1 / 5 + 1 / 10 + 1 / 20) / 5)


@pytest.mark.parametrize(
    "bad",
    [
        [],
        [record("a", 1)] * 2,
        [record("b", 1)],
        [dict(record("a", 1), scene_id="other")],
        [dict(record("a", 1), target_id=8)],
        [dict(record("a", 1), error="service")],
        [dict(record("a", 1), ranked=[])],
        [record("a", 21)],
        [dict(record("a", 1), ranked=[dict(MISS, bbox_min=[0, 0, float("nan")])])],
    ],
)
def test_no_silent_denominator_change(bad):
    with pytest.raises(ValueError):
        score(bad, {"a": ("s", 7)}, lambda _: {7: BOX})


def test_saved_score_formats(tmp_path):
    from evaluation.farm.__main__ import read_predictions

    path = Path(tmp_path) / "rankings.json"
    path.write_text(json.dumps({"a": record("a", 1)}))
    assert read_predictions(path) == [record("a", 1)]


def test_legacy_state_is_upgraded_only_for_prediction(tmp_path):
    torch = pytest.importorskip("torch")
    from evaluation.farm.adapter import prediction_states

    directory = tmp_path / "states"
    directory.mkdir()
    path = directory / "scene.pt"
    torch.save({"state": {"means": torch.ones(1, 3)}}, path)
    before = path.read_bytes()
    with prediction_states(directory, "hm3d", ["scene"]) as staged:
        state = torch.load(staged / path.name, weights_only=True)["state"]
        assert state["vertical_axis"] == "y"
        assert state["means"].tolist() == [[1, 1, 1]]
    assert not staged.exists() and path.read_bytes() == before
    torch.save({"state": {"vertical_axis": "z"}}, path)
    with pytest.raises(ValueError, match="vertical axis"), prediction_states(directory, "hm3d", ["scene"]):
        pytest.fail("Conflicting axis metadata should fail before ranking")
