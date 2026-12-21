import gzip
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from scenelm.reference import manifest
from training.__main__ import main, parser
from training.data import Dataset, Pack, assistant_labels, index_packs, inputs
from training.recipe import BUNDLED_POOLS, COMMON, pool_hashes, pool_paths, recipe, scaled_lr, task_options
from training.tasks import build_messages


def sample(tmp_path):
    row = {
        "image": "frame.png",
        "objects": [{"l": f"item {i}", "u": [(901 - 39 * i) % 1000, 55 + 34 * i], "s": "green"} for i in range(18)],
        "removed_objects": [{"l": "bad", "u": [200, 300], "s": "red"}],
    }
    row.update(version=1, dataset_name="folder", data_path=str(tmp_path))
    Image.new("RGB", (128, 96)).save(tmp_path / "frame.png")
    return row


def test_recipe_summary_and_full_settings(capsys):
    main(["recipe", "8B"])
    short = json.loads(capsys.readouterr().out)
    assert short["group_stop_after"] == 29000 and short["group_schedule_steps"] == 29668
    assert "metadata" not in short and "tasks" not in short
    main(["recipe", "8B", "--full"])
    full = json.loads(capsys.readouterr().out)
    assert full["metadata"]["base_model"] == short["base_model"]
    assert full["tasks"] == COMMON


def test_profiles():
    for size, batch, epochs, stage in [("2B", 32, 2, 2), ("4B", 32, 6, 2), ("8B", 8, 2, 3)]:
        plan = recipe(size)
        assert plan["per_device_train_batch_size"] == batch
        assert plan["num_train_epochs"] == epochs
        assert plan["deepspeed"] == f"zero{stage}.json"
        assert scaled_lr(plan["base_learning_rate"], plan, 8) == pytest.approx(2.309401076758503e-5)
        assert plan["full_finetune"] and plan["bf16"] and plan["gradient_checkpointing"]
        assert plan["dataset_balance"] == ("natural" if size == "4B" else "uniform")
    assert recipe("4B")["stop_after"] is None
    args = SimpleNamespace(pack=None, packs=Path("."), images=Path("."))
    group, _ = inputs(args)
    assert sorted((p.name, p.split) for p in group) == sorted(
        (r["dataset"], r["split"]) for r in manifest("oval")["inputs"]
    )


@pytest.mark.parametrize(
    ("size", "expected"),
    [
        ("2B", "a8b5177035fc330579ed8a4eb9256c723954e1d57705946fb3b8101a7afc0c33"),
        ("4B", "f5bd5e9d3e91c718b9eeeef5f48cce7f40148ef4937eeaf9b4053504e78d19e8"),
    ],
)
def test_target_digest(tmp_path, size, expected):
    # Same synthetic fixture, donor and 100 seeds as the source task builder.
    row = sample(tmp_path)
    digest = hashlib.sha256()
    options = task_options(size, None)
    assert options["edit_task_prob"] == 0.3
    assert sum(options["edit_remove_src_probs"].values()) == pytest.approx(1)
    modes = set()
    for seed in range(100):
        messages, mode = build_messages(
            [row], rng=random.Random(seed), donor_sampler=lambda: {"l": "lamp", "u": [40, 21], "s": "bright"}, **options
        )
        digest.update(messages[-1]["content"][0]["text"].encode())
        modes.add(mode)
    assert {"add/standard", "add/refine", "edit/no_op", "edit/remove_only", "edit/mixed"} <= modes
    assert digest.hexdigest() == expected


def test_sampling_and_qc(tmp_path):
    row = sample(tmp_path)
    row["skipped_objects"] = [dict(l="skip", u=[1, 1])]
    row["objects"][0]["id"] = 123
    row["removed_objects"][0]["reason"] = "rejected"
    packs = []
    for name, n in [("coco2017", 9), ("coco2017", 9), ("hm3d", 1)]:
        file = tmp_path / f"{len(packs)}.jsonl"
        file.write_text((json.dumps(row) + "\n") * n)
        packs.append(Pack(name, file, tmp_path))
    rng = random.Random(42)
    ds = Dataset(packs, recipe("2B"), rng, None, {})
    assert Counter(x[0] for x in ds.rows) == {0: 4, 1: 4, 2: 5}
    source = ds.read(0)
    assert "id" not in source["objects"][0] and "skipped_objects" not in source
    assert "reason" not in source["removed_objects"][0]
    assert len(index_packs(packs, recipe("4B"), rng)) == 19
    packs[-1].path.write_text(json.dumps({**row, "objects": []}) + "\n")
    assert len(index_packs(packs, recipe("4B"), rng)) == 18
    assert len(index_packs(packs, recipe("4B"), rng, validation=True)) == 19
    packs[-1].path.write_text(json.dumps({**row, "image": "../hidden"}) + "\n")
    with pytest.raises(ValueError, match="relative"):
        index_packs(packs, recipe("4B"), rng)


def test_group_checks_duplicate_verdict(tmp_path):
    row = sample(tmp_path)
    row.update(dataset_name="scannet", split="train", duplicate_verdict="skip")
    pack = Pack("scannet", tmp_path / "packed.jsonl", tmp_path, "train")
    pack.path.write_text(json.dumps(row))
    assert len(index_packs([pack], recipe("2B"), random.Random(42))) == 1
    row["duplicate_verdict"] = "bad"
    pack.path.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="duplicate_verdict"):
        index_packs([pack], recipe("2B"), random.Random(42))


def test_default_training_resources(monkeypatch):
    calls = []
    trainer = SimpleNamespace(train=lambda args, *packs: calls.append(args.pools))
    monkeypatch.setitem(sys.modules, "training.train", trainer)
    args = "run 2B --images images -o model".split()
    main([*args, "--packs", "group"])
    main([*args, "--pack", "custom"])
    main([*args, "--pack", "custom", "--pools", "local"])
    main([*args, "--pack", "custom", "--smoke"])
    assert calls == [BUNDLED_POOLS, BUNDLED_POOLS, Path("local"), None]


def test_packaged_pools(tmp_path):
    paths = pool_paths(BUNDLED_POOLS)
    assert {path.name for path in paths.values()} == {
        "labels.txt.gz",
        "desc_bank.jsonl.gz",
        "swap_pool.jsonl.gz",
        "synonym_pool.jsonl.gz",
        "distractor_pool.jsonl.gz",
    }
    # Exercise all five readers on small samples from the installed package.
    for path in paths.values():
        with gzip.open(path, "rb") as source, gzip.open(tmp_path / path.name, "wb") as target:
            for _ in range(10):
                target.write(source.readline())
    options = task_options("2B", tmp_path)
    assert options["label_swapper"].labels and options["label_swapper"].swaps
    assert options["desc_bank"].by_label
    assert options["synonyms"].has_pool and options["distractor_pool"].has_pool
    assert set(pool_hashes(tmp_path)) == {path.name for path in paths.values()}


def test_prepare(tmp_path, monkeypatch):
    row = sample(tmp_path)
    pack = tmp_path / "packed.jsonl"
    out = tmp_path / "pools"
    with pack.open("w") as stream:
        for i in range(11):
            row["objects"][0]["s"] = f"description {i}"
            print(json.dumps(row), file=stream)

    def reply(**kwargs):
        return json.dumps(dict(proposals=["cat", "Cat", "item"], synonyms=["Thing"], distractors=["item 2", "other"]))

    monkeypatch.setattr("training.prepare.Client", lambda url, key: reply)
    main(
        [
            "prepare",
            "--pack",
            str(pack),
            "--images",
            str(tmp_path),
            "-o",
            str(out),
            "--text-url",
            "test",
            "--text-model",
            "mock",
        ]
    )
    assert pool_hashes(out) == json.loads((out / "provenance.json").read_text())["sha256"]
    options = task_options("2B", out)
    assert len(options["desc_bank"].by_label["item 0"]) == 11
    assert options["label_swapper"].swaps["item 0"] == ["cat"]
    assert options["synonyms"].synonyms["item 0"] == ["thing"]
    assert options["distractor_pool"].by_label["item 0"] == ["item 2"]
    assert "bad" not in (out / COMMON["edit_label_pool_path"]).read_text()
    for name in ("labels.txt", "swap_pool.jsonl"):
        path = out / name
        path.rename(out / f"{path.stem}_previous{path.suffix}")
    assert task_options("2B", out)["label_swapper"].swaps["item 0"] == ["cat"]


def test_release_cutoff_keeps_schedule():
    pytest.importorskip("transformers")
    from training.train import ReleaseCheckpoint, settings

    args = parser().parse_args("run 8B --packs group --images images --output model".split())
    plan = settings(args, 8)
    assert plan["schedule_steps"] == 29668 and plan["stop_after"] == 29000
    control = SimpleNamespace(should_save=False, should_training_stop=False)
    callback = ReleaseCheckpoint(plan)
    callback.on_step_end(None, SimpleNamespace(global_step=28999), control)
    assert not control.should_training_stop
    callback.on_step_end(None, SimpleNamespace(global_step=29000), control)
    assert control.should_save and control.should_training_stop
    args.epochs = 1
    assert settings(args, 8)["stop_after"] is None
    args.smoke = True
    args.epochs = None
    assert settings(args, 1)["schedule_steps"] == 2


def test_packed_attention_boundaries():
    torch = pytest.importorskip("torch")
    from training.batch import Collator

    ids = torch.tensor([[151644, 151655, 151655, 151644, 77091, 198, 42, 151645, 198]])
    item = dict(
        input_ids=ids,
        labels=assistant_labels(ids),
        attention_mask=torch.ones_like(ids),
        pixel_values=torch.zeros(8, 4),
        image_grid_thw=torch.tensor([[1, 2, 4]]),
    )
    assert item["labels"].tolist() == [[-100] * 6 + [42, 151645, 198]]
    batch = Collator(0, True)([item, item])
    assert batch["position_ids"].shape == (4, 1, 18)
    assert batch["position_ids"][0, 0].tolist() == list(range(9)) * 2
    assert batch["position_ids"][1:, 0, 1:3].tolist() == [[1, 1], [1, 1], [1, 2]]
    assert batch["labels"][0, 9] == -100
    assert Collator(0, False)([item, item])["attention_mask"].shape == (2, 9)
