"""Exercise the pinned public FARM runner without a dataset, model download or GPU."""

import hashlib
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from evaluation.farm import __main__ as cli


class FixtureServer(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{"data":[{"id":"qwen3.5-9b"},{"id":"qwen3-emb-0.6b"}]}')

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append(body)
        if self.path == "/v1/embeddings":
            inputs = body["input"] if isinstance(body["input"], list) else [body["input"]]
            result = {
                "data": [
                    dict(index=i, embedding=[float("chair" in text), float("table" in text), 0.1] + [0.0] * 1021)
                    for i, text in enumerate(inputs)
                ]
            }
        else:
            parse = dict(
                target_description="chair",
                target_class="chair",
                predicates=[dict(name="Above", args=["$target", "table"])],
            )
            result = {"choices": [{"message": {"role": "assistant", "content": json.dumps(parse)}}]}
        encoded = json.dumps(result).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)


@pytest.mark.skipif(not os.getenv("FARM_ROOT"), reason="Set FARM_ROOT to the public FARM checkout")
@pytest.mark.parametrize("dataset,scene", [("scannet", "scene0208_00"), ("hm3d", "00205-NEVASPhcrxR")])
def test_public_grounding(tmp_path, monkeypatch, dataset, scene):
    # Do not rely on a custom source checkout on the host import path.
    if os.environ.get("PYTHONPATH"):
        monkeypatch.setenv(
            "PYTHONPATH",
            os.pathsep.join(
                p
                for p in os.environ["PYTHONPATH"].split(os.pathsep)
                if p and not os.path.isdir(os.path.join(p, "scene_graph"))
            ),
        )
    maps = tmp_path / scene
    maps.mkdir()
    (maps / "scene_state.json").write_text(
        json.dumps(
            [
                dict(label="table", description="oak", xyz_world=[0, 0, 0]),
                dict(label="chair", description="white", xyz_world=[0, 0, 1]),
                dict(label="chair", description="white", xyz_world=[0, 1, 0]),
            ]
        )
    )
    text = "the chair above the table"
    if dataset == "scannet":
        data = tmp_path / "referit3d"
        data.mkdir()
        (data / "nr3d.csv").write_text(
            f"assignmentid,scan_id,target_id,instance_type,utterance\n1,{scene},7,chair,{text}\n"
        )
        (data / "sr3d+.csv").write_text("scan_id\n")
        uid = "nr3d_1"
    else:
        data = tmp_path / "iref_vla" / "HM3D" / scene
        data.mkdir(parents=True)
        payload = {"regions": {"0": {text: [dict(target_index=7, target_class="chair")]}}}
        (data / f"{scene}_referential_statements.json").write_text(json.dumps(payload))
        key = hashlib.sha1(f"0|{text}".encode()).hexdigest()[:8]
        uid = f"{scene}/0/{key}/0"
    output = tmp_path / "output"
    monkeypatch.setattr(cli, "queries", lambda *args: {uid: (scene, 7)})
    # Two visually identical chairs differ only in which axis puts them above the table.
    axis = "z" if dataset == "scannet" else "y"
    target = [0, 0, 1] if axis == "z" else [0, 1, 0]
    box = SimpleNamespace(bbox_min=[v - 0.1 for v in target], bbox_max=[v + 0.1 for v in target])
    monkeypatch.setattr(cli, "ground_truth", lambda *args: {7: box})
    with ThreadingHTTPServer(("127.0.0.1", 0), FixtureServer) as server:
        server.requests = []
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            for key in ("VLLM_API_KEY", "VLLM_EMBED_API_KEY"):
                monkeypatch.delenv(key, raising=False)
            for key in ("VLLM_BASE_URL", "VLLM_EMBED_BASE_URL"):
                monkeypatch.setenv(key, f"http://127.0.0.1:{server.server_port}/v1")
            cli.main(
                [
                    "run",
                    dataset,
                    "--scene",
                    scene,
                    "--maps",
                    str(tmp_path),
                    "--data",
                    str(tmp_path),
                    "-o",
                    str(output),
                ]
            )
        finally:
            server.shutdown()
            thread.join()
    metrics = json.loads((output / "metrics.json").read_text())
    import torch

    state = torch.load(output / "states" / f"{scene}.pt", weights_only=True)["state"]
    assert state["vertical_axis"] == metrics["vertical_axis"] == axis
    assert state["means"].tolist() == [[0, 0, 0], [0, 0, 1], [0, 1, 0]]
    assert metrics["methods"] == {"spatial": 1}
    assert metrics["acc@1"] == 1
    assert not metrics["full_split"]
    assert {req["model"] for req in server.requests} == {"qwen3.5-9b", "qwen3-emb-0.6b"}
    chat = next(req for req in server.requests if "messages" in req)
    assert chat["max_tokens"] == 512 and chat["temperature"] == 0.01 and chat["top_p"] == 0.9
    assert not chat["chat_template_kwargs"]["enable_thinking"]
