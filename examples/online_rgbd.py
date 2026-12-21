"""Process frames from an RGB-D recording as they arrive. Replace read_rgbd with a camera stream."""

import argparse
import os
from itertools import islice
from pathlib import Path

from scenelm import SceneGraphBuilder, SceneLM, read_rgbd
from scenelm.model import DEFAULT_MODEL
from scenelm.rgbd import depth_unit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path, help="A calibrated RGB-D folder or NPZ")
    parser.add_argument("--model", default=os.getenv("SCENELM_MODEL", DEFAULT_MODEL))
    parser.add_argument("--limit", type=int, default=4)
    parser.add_argument("-o", "--output", default="outputs/online")
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")
    model = SceneLM.from_pretrained(args.model)
    builder = SceneGraphBuilder(model, depth_unit=depth_unit(args.recording))
    for rgb, depth, K, T_w2c in islice(read_rgbd(args.recording), args.limit):
        scene = builder.process_frame(rgb, depth, K, T_w2c)
        print(f"Frame {builder.n_frames_processed}", [obj["label"] for obj in scene])
    builder.save(args.output)


if __name__ == "__main__":
    main()
