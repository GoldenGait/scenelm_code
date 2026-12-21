"""Prompt-free YOLOE masks and batched Describe Anything captions on a local GPU."""

import sys
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from kornia.contrib.distance_transform import distance_transform
from PIL import Image
from torchvision.ops import nms
from transformers import AutoModel
from ultralytics import YOLO
from ultralytics.utils.ops import process_mask

from .recipe import DAM_REVISION, PROMPTS, PUBLIC_SHA256, YOLO_SHA256


def interior_points(masks):
    """Quarter-resolution distance transform with a one-pixel background border."""
    _, height, width = masks.shape
    small = F.interpolate(masks[:, None].float(), scale_factor=0.25, mode="nearest")
    small[:, :, [0, -1], :] = 0
    small[:, :, :, [0, -1]] = 0
    values, indices = (distance_transform(1 - small) * small).flatten(1).max(1)
    cols = small.shape[-1]
    xy = (torch.stack([indices % cols, indices // cols], dim=1).float() + 0.5) * 4
    xy[values <= 0] = 0
    return (xy / xy.new_tensor([width, height]) * 1000).long().tolist()


def clean_masks(masks):
    masks = masks[masks.sum((1, 2)) >= 20]
    kept = []
    for i, mask in enumerate(masks):
        if all((mask & masks[j]).sum() / (mask | masks[j]).sum() <= 0.8 for j in kept):
            kept.append(i)
    return masks[kept]


@torch.inference_mode()
def propose(net, image):
    width, height = image.size
    gain = 640 / max(height, width)
    h, w = round(height * gain), round(width * gain)
    if min(height, width) < 4 or min(h, w) < 4:
        raise ValueError("Image too small or too narrow")
    tensor = torch.from_numpy(np.array(image)).permute(2, 0, 1)[None].cuda().float() / 255
    tensor = F.interpolate(tensor, (h, w), mode="bilinear", align_corners=False)
    x, y = (640 - w) / 2, (640 - h) / 2
    tensor = F.pad(tensor, (int(x), 640 - w - int(x), int(y), 640 - h - int(y)), value=114 / 255)
    predictions, features = net(tensor)
    det = predictions[0][0]
    det = det[det[:, 4] > 0.35]
    if not len(det):
        return None
    det = det[nms(det[:, :4], det[:, 4], 0.5)]
    masks = process_mask(features["proto"][0], det[:, 6:], det[:, :4], (640, 640), upsample=False)
    # Remove the fractional letterbox padding on the prototype grid before resizing.
    mh, mw = masks.shape[1:]
    left, top = x * mw / 640, y * mh / 640
    crop = masks[:, int(top) : int(mh - top), int(left) : int(mw - left)]
    resized = F.interpolate(crop[:, None].float(), (height, width), mode="bilinear", align_corners=False)
    return clean_masks(resized[:, 0] > 0.5)


class Describer:
    def __init__(self, weights, batch_size):
        if not torch.cuda.is_available():
            raise RuntimeError("OVAL description requires a CUDA GPU")
        if not Path(weights).is_file():
            raise FileNotFoundError(f"Download yoloe-26x-seg-pf.pt first and pass --weights. Expected {weights}")
        if sha256(Path(weights).read_bytes()).hexdigest() not in {PUBLIC_SHA256, YOLO_SHA256}:
            raise ValueError("Unexpected YOLOE checkpoint checksum. Check the OVAL installation guide.")
        self.net = YOLO(str(weights)).model.eval().cuda()
        head = self.net.model[-1]
        head.is_fused = True
        head.conf = 0.001
        head.max_det = 200
        self.batch_size = batch_size
        self.dam = None

    def load_dam(self):
        folder = snapshot_download("nvidia/DAM-3B-Self-Contained", revision=DAM_REVISION)
        model = AutoModel.from_pretrained(folder, trust_remote_code=True, dtype=torch.bfloat16).cuda().eval()
        self.dam = model.init_dam(conv_mode="v1", prompt_mode="full+focal_crop")
        # Use the tokenizer helper distributed with the same pinned model code.
        module = sys.modules[type(model).__module__]
        prompt, _ = self.dam.get_prompt(PROMPTS["query"])
        tokenizer = self.dam.tokenizer
        tokenizer.padding_side = "left"
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        self.ids = module.tokenizer_image_token(prompt, tokenizer, module.IMAGE_TOKEN_INDEX, return_tensors="pt").cuda()

    @torch.inference_mode()
    def describe(self, image, masks):
        tensors = [
            self.dam.get_image_tensor(image, Image.fromarray(mask), crop_mode="full", crop_mode2="focal_crop")
            for mask in masks.byte().mul(255).cpu().numpy()
        ]
        ids = self.ids[None].repeat(len(tensors), 1)
        output = self.dam.model.generate(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            images=tensors,
            do_sample=True,
            use_cache=True,
            temperature=0.2,
            top_p=0.5,
            max_new_tokens=150,
            pad_token_id=self.dam.tokenizer.pad_token_id,
        )
        return self.dam.tokenizer.batch_decode(output, skip_special_tokens=True)

    def __call__(self, image):
        masks = propose(self.net, image)
        if masks is None or not len(masks):
            return []
        if self.dam is None:
            self.load_dam()
        points = interior_points(masks)
        coverage = (masks.float().mean((1, 2)) * 100).tolist()
        descriptions = [desc for batch in masks.split(self.batch_size) for desc in self.describe(image, batch)]
        return [
            {"id": i, "u": point, "coverage": area, "description": text}
            for i, (point, area, text) in enumerate(zip(points, coverage, descriptions, strict=True))
        ]
