"""Generate the portable nuScenes train-images.txt with the official nuScenes devkit."""

import argparse
from pathlib import Path

from nuscenes.nuscenes import NuScenes
from nuscenes.utils.splits import create_splits_scenes

CAMERAS = ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    data = NuScenes(version="v1.0-trainval", dataroot=str(args.root), verbose=False)
    train = set(create_splits_scenes()["train"])
    scenes = {s["token"]: s["name"] for s in data.scene if s["name"] in train}
    samples = sorted(
        (s for s in data.sample if s["scene_token"] in scenes), key=lambda s: (scenes[s["scene_token"]], s["timestamp"])
    )
    with (args.root / "train-images.txt").open("x", encoding="utf-8") as out:
        for sample in samples:
            for camera in CAMERAS:
                print(data.get("sample_data", sample["data"][camera])["filename"], file=out)


if __name__ == "__main__":
    main()
