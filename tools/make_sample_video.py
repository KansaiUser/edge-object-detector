"""Build a deterministic test video from still images (slow pan and zoom over each image).

Useful for development and benchmarks without a camera: the same file on every machine gives
comparable numbers. Example (Ultralytics' sample images are AGPL-3.0, like the models):

    uv run python tools/make_sample_video.py .cache/samples/bus.jpg .cache/samples/zidane.jpg \
        --output .cache/samples/sample-720p.avi
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np


def frames_for(image: np.ndarray, width: int, height: int, count: int):
    """Yield ``count`` frames that zoom from the whole image into its centre."""
    src_h, src_w = image.shape[:2]
    target_ratio = width / height
    # Largest crop with the output aspect ratio that fits inside the image.
    crop_w = min(src_w, src_h * target_ratio)
    crop_h = crop_w / target_ratio
    for i in range(count):
        t = i / max(1, count - 1)
        zoom = 1.0 - 0.3 * t  # end at 70 % of the crop
        w, h = crop_w * zoom, crop_h * zoom
        x0 = (src_w - w) / 2
        y0 = (src_h - h) / 2
        crop = image[int(y0) : int(y0 + h), int(x0) : int(x0 + w)]
        yield cv2.resize(crop, (width, height), interpolation=cv2.INTER_AREA)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="output .avi file (MJPG)")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--seconds-per-image", type=float, default=5.0)
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(args.output), cv2.VideoWriter_fourcc(*"MJPG"), args.fps, (args.width, args.height)
    )
    if not writer.isOpened():
        print(f"cannot write {args.output}", file=sys.stderr)
        return 1
    per_image = round(args.fps * args.seconds_per_image)
    total = 0
    for path in args.images:
        image = cv2.imread(str(path))
        if image is None:
            print(f"cannot read {path}", file=sys.stderr)
            return 1
        for frame in frames_for(image, args.width, args.height, per_image):
            writer.write(frame)
            total += 1
    writer.release()
    print(f"wrote {args.output}: {total} frames, {args.width}x{args.height} @ {args.fps} fps")
    return 0


if __name__ == "__main__":
    sys.exit(main())
