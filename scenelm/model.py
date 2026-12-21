"""Local Transformers inference and optional OpenAI-compatible serving."""

import base64
import io
import json
import math
import os
import warnings
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image, ImageOps

from .reference import inference_metadata, manifest

_MODELS = manifest("models")["models"]
MODEL_IDS = {size: entry["repo_id"] for size, entry in _MODELS.items()}
_DEFAULT = _MODELS["2B"]
DEFAULT_MODEL = _DEFAULT["repo_id"]
DEFAULT_REVISION = _DEFAULT["revision"]


def rgb_image(source) -> Image.Image:
    if isinstance(source, (str, Path)):
        with Image.open(source) as image:
            return ImageOps.exif_transpose(image).convert("RGB")
    if isinstance(source, Image.Image):
        return ImageOps.exif_transpose(source).convert("RGB")
    array = np.asarray(source)
    if array.dtype != np.uint8 or array.ndim != 3 or array.shape[2] != 3:
        raise ValueError("Expected RGB uint8 with shape (height, width, 3)")
    return Image.fromarray(array)


def checkpoint(model: str, revision: str) -> Path:
    """All processor, prompt and model files come from one snapshot."""
    path = Path(model).expanduser()
    if path.is_dir():
        return path.resolve()
    if path.is_absolute() or model.startswith("."):
        raise FileNotFoundError(f"No local checkpoint directory at {model}")
    model = MODEL_IDS.get(model, model)
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError("Install the inference extra with pip install -e '.[inference]'") from exc
    try:
        return Path(
            snapshot_download(
                repo_id=model,
                revision=revision,
                allow_patterns=[
                    "*.json",
                    "*.safetensors",
                    "merges.txt",
                    "chat_template.jinja",
                ],
            )
        )
    except (OSError, ValueError) as exc:
        raise RuntimeError(
            f"Cannot load {model} at {revision}. Check the ID, revision, network and access. "
            "For private weights use hf auth login or HF_TOKEN, or pass --model /path/to/checkpoint."
        ) from exc


def _transformers(path, settings, device):
    try:
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    except ImportError as exc:
        raise RuntimeError("Install the inference extra with pip install -e '.[inference]'") from exc

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Check GPU access or use --device cpu.")
    dtype = torch.float32
    if device.startswith("cuda"):
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    processor = AutoProcessor.from_pretrained(path, local_files_only=True)
    # The 8B saved processor has different defaults from the fine-tuning run.
    processor.image_processor.size = {"shortest_edge": settings["min_pixels"], "longest_edge": settings["max_pixels"]}
    net = Qwen3VLForConditionalGeneration.from_pretrained(
        path,
        dtype=dtype,
        local_files_only=True,
        use_safetensors=True,
        device_map={"": device},
    ).eval()

    @torch.inference_mode()
    def generate(image, system, text, limit):
        chat = [
            {"role": "system", "content": system},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]},
        ]
        prompt = processor.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
        batch = processor(text=[prompt], images=[image], return_tensors="pt").to(device)
        output = net.generate(**batch, max_new_tokens=limit, do_sample=False, temperature=1.0, top_p=1.0, top_k=50)
        return processor.decode(output[0, batch.input_ids.shape[1] :], skip_special_tokens=True)

    return generate


def _server(url, model):
    def generate(image, system, text, limit):
        buf = io.BytesIO()
        image.save(buf, format="JPEG", quality=95)
        uri = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
        body = {
            "model": model,
            "temperature": 0,
            "top_p": 0.8,
            "max_tokens": limit,
            "messages": [
                {"role": "system", "content": system},
                {
                    "role": "user",
                    "content": [{"type": "image_url", "image_url": {"url": uri}}, {"type": "text", "text": text}],
                },
            ],
        }
        headers = {"Content-Type": "application/json"}
        if os.getenv("SCENELM_API_KEY"):
            headers["Authorization"] = "Bearer " + os.environ["SCENELM_API_KEY"]
        request = Request(url.rstrip("/") + "/chat/completions", json.dumps(body).encode(), headers)
        try:
            with urlopen(request, timeout=180) as response:
                return json.load(response)["choices"][0]["message"]["content"]
        except HTTPError as exc:
            raise RuntimeError(
                f"Inference server returned HTTP {exc.code}. Check the served model and context length."
            ) from exc
        except URLError as exc:
            raise RuntimeError(f"Could not reach the inference server ({exc.reason})") from exc

    return generate


def _rows(text: str) -> list[dict]:
    """Accept arrays, wrapped objects or fenced JSON. Keep only complete rows on truncation."""
    text = text.strip()
    if text.startswith("```"):
        text = text.removeprefix("```").removeprefix("json").removesuffix("```").strip()
    try:
        rows = json.loads(text)
    except json.JSONDecodeError as exc:
        if not text.startswith("[") or "}" not in text:
            raise ValueError("SceneLM returned invalid JSON. Check prompts or increase --max-tokens.") from exc
        rows = json.loads(text[: text.rindex("}") + 1] + "]")
        warnings.warn("Truncated model response. Using only complete objects. Consider increasing --max-tokens.")
    if isinstance(rows, dict):
        rows = rows.get("objects", [rows])
    if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
        raise ValueError("Expected a JSON list of objects from SceneLM")
    return rows


def valid_point(uv):
    return isinstance(uv, list) and len(uv) == 2 and all(type(x) in (int, float) and 0 <= x <= 1000 for x in uv)


_SYNONYMS = {
    "automobile": "car",
    "vehicle": "car",
    "suv": "car",
    "sedan": "car",
    "human": "person",
    "people": "person",
    "man": "person",
    "woman": "person",
    "adult": "person",
    "motorbike": "motorcycle",
    "bike": "bicycle",
    "sofa": "couch",
    "aeroplane": "airplane",
    "aircraft": "airplane",
    "doughnut": "donut",
    "trafficcone": "traffic cone",
}


def _detections(rows):
    # The v1 loop detector discards an entire consecutive run of 11+ repeated predictions.
    result, run = [], []
    previous = None
    for row in rows:
        label = row.get("l")
        if "id" in row or not isinstance(label, str) or not label.strip() or not valid_point(row.get("u")):
            continue
        normalized = label.strip().lower()
        key = _SYNONYMS.get(normalized, normalized)
        if run and (key != previous or math.dist(row["u"], run[-1]["object_uv"]) > 30):
            if len(run) < 11:
                result.extend(run)
            run = []
        run.append(
            {
                "label": label.strip(),
                "object_uv": row["u"],
                "description": row.get("s") if isinstance(row.get("s"), str) else None,
            }
        )
        previous = key
    if len(run) < 11:
        result.extend(run)
    return result


class SceneLM:
    """One reusable model. Use detect() for independent images and SceneGraphBuilder for streams."""

    def __init__(self, generate, settings, max_tokens=512):
        if max_tokens < 1:
            raise ValueError("max_tokens must be positive")
        self.generate = generate
        self.prompts = settings["prompt_set_resolved"]
        self.order = settings["shuffle_object_order"]
        self.max_tokens = max_tokens

    @classmethod
    def from_pretrained(cls, model=DEFAULT_MODEL, *, revision=DEFAULT_REVISION, device="auto", max_tokens=512):
        path = checkpoint(str(model), revision)
        settings = inference_metadata(checkpoint=path)
        return cls(_transformers(path, settings, device), settings, max_tokens)

    @classmethod
    def from_server(cls, url, model=DEFAULT_MODEL, *, size="2B", max_tokens=512):
        """Use the corresponding bundled v1.0 prompts with a separately served model."""
        return cls(_server(url, model), inference_metadata(size), max_tokens)

    def _predict(self, image, task, context):
        prompt = self.prompts[task].replace("{objects}", json.dumps(context, ensure_ascii=False))
        return _rows(self.generate(image, self.prompts["system"], prompt, self.max_tokens))

    def detect(self, image, context=None):
        """Return labels, descriptions and [0, 1000] image points."""
        return _detections(self._predict(rgb_image(image), "add_with_context" if context else "add", context))

    def edit(self, image, context):
        return self._predict(image, "edit", context)
