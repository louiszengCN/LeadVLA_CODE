import argparse
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description="Create a synthetic inference input")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    progress = np.arange(1, 25, dtype=np.float32) * 0.15
    reference = np.zeros((24, 3), dtype=np.float32)
    reference[:, 0] = progress
    images = np.zeros((1, 384, 384, 3), dtype=np.uint8)
    np.savez_compressed(
        args.output,
        front_bgr=images,
        rear_bgr=images,
        instruction="Lead the follower at near distance in the center formation.",
        path_reference=reference,
        path_progress=progress,
        path_origin=np.zeros(3, dtype=np.float32),
        scale_executed=0.0,
    )


if __name__ == "__main__":
    main()
