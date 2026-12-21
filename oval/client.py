"""OpenAI-compatible caption, relevance filter and image judge clients."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from .recipe import PROMPTS

SCHEMA = {
    "type": "object",
    "properties": {"label": {"type": "string"}, "short_description": {"type": "string"}},
    "required": ["label", "short_description"],
    "additionalProperties": False,
}


class Client:
    def __init__(self, url, key_env):
        self.url = url.rstrip("/") + "/chat/completions"
        self.headers = {"Content-Type": "application/json"}
        if os.getenv(key_env):
            self.headers["Authorization"] = "Bearer " + os.environ[key_env]

    def __call__(self, **data):
        request = Request(self.url, json.dumps(data).encode(), self.headers)
        try:
            with urlopen(request, timeout=120) as response:
                text = json.load(response)["choices"][0]["message"]["content"]
        except HTTPError as exc:
            raise OSError(
                f"HTTP {exc.code} from {data['model']}. Check the model ID and server configuration."
            ) from exc
        if not isinstance(text, str):
            raise ValueError("Model returned no text")
        return text


def caption(client, model, proposal):
    prompt = PROMPTS["caption_query"] + "\nDescription:\n" + proposal["description"]
    for attempt in range(2):
        try:
            text = client(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
                max_tokens=232,
                chat_template_kwargs={"enable_thinking": False},
                response_format={
                    "type": "json_schema",
                    "json_schema": {"name": "caption_response", "schema": SCHEMA, "strict": True},
                },
            )
            obj = json.loads(text)
            label, short = obj["label"], obj["short_description"]
            if not all(isinstance(x, str) and x.strip() and x.strip().lower() != "n/a" for x in (label, short)):
                raise ValueError("Invalid compressed caption")
            return {"l": label, "u": proposal["u"], "s": short}
        except (ValueError, KeyError, TypeError, OSError):
            if attempt:
                raise


def relevant(client, model, proposal, obj):
    entry = f"{proposal['id']}: '{obj['l']}' | {proposal['coverage']:.3f}% | {obj['s']}"
    prompt = PROMPTS["prompt"] + "\n" + PROMPTS["single_object_prompt_suffix"] + "\nObject:" + entry
    text = client(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        response_format={"type": "json_object"},
    )
    result = json.loads(text)
    # The crawl filter discarded only explicit negatives. Never remove a different proposal.
    if not isinstance(result, dict):
        raise ValueError("Expected a JSON object from the crawl filter")
    if result.get("keep") is not False:
        return True
    return str(result.get("id")) != str(proposal["id"])


def crawl(client, model, proposals, use_filter, workers):
    def process(proposal):
        obj = caption(client, model, proposal)
        if use_filter and not relevant(client, model, proposal, obj):
            return None
        return dict(obj, proposal_id=proposal["id"])

    with ThreadPoolExecutor(max_workers=workers) as pool:
        kept = [obj for obj in pool.map(process, proposals) if obj is not None]
    return [dict(obj, id=i) for i, obj in enumerate(kept)]
