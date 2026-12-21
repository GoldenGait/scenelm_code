"""Qwen3-VL single-image mRoPE and independent sequences in a minibatch."""

import torch
from torch.nn.utils.rnn import pad_sequence


def positions(item):
    ids = item["input_ids"][0].tolist()
    start = ids.index(151655)
    t, h, w = item["image_grid_thw"][0].tolist()
    h, w = h // 2, w // 2
    if t != 1 or ids.count(151655) != h * w:
        raise ValueError("Expected a single Qwen3-VL image with spatial merge size 2")
    grid = torch.stack(
        (torch.zeros(h * w, dtype=torch.long), torch.arange(h).repeat_interleave(w), torch.arange(w).repeat(h))
    )
    rest = torch.arange(len(ids) - start - h * w) + start + max(h, w)
    rope = torch.cat((torch.arange(start).expand(3, -1), grid + start, rest.expand(3, -1)), dim=1)
    # Transformers uses the first row for sequence boundaries and the last three for mRoPE.
    return torch.vstack((torch.arange(len(ids)), rope)).unsqueeze(1)


class Collator:
    def __init__(self, pad, flatten):
        self.pad = pad
        self.flatten = flatten

    def __call__(self, items):
        batch = {key: torch.cat([x[key] for x in items]) for key in ("pixel_values", "image_grid_thw")}
        if self.flatten:
            for key in ("input_ids", "labels"):
                batch[key] = torch.cat([x[key] for x in items], dim=1)
            batch["position_ids"] = torch.cat([positions(x) for x in items], dim=2)
        else:
            for key, pad in (("input_ids", self.pad), ("labels", -100), ("attention_mask", 0)):
                batch[key] = pad_sequence([x[key][0] for x in items], batch_first=True, padding_value=pad)
        return batch
