"""Letterbox resizing and the inverse box mapping, shared by all backends.

The arithmetic (rounding, padding split, grey value 114, linear interpolation) matches
Ultralytics' ``LetterBox`` and ``scale_boxes``, so our results match the reference
implementation for models exported by Ultralytics.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

__all__ = ["LetterboxInfo", "letterbox", "unletterbox_boxes"]

PAD_VALUE = (114, 114, 114)


@dataclass(frozen=True, slots=True)
class LetterboxInfo:
    scale: float  # resize factor applied to the original image
    pad_left: int
    pad_top: int


def letterbox(image: np.ndarray, width: int, height: int) -> tuple[np.ndarray, LetterboxInfo]:
    """Resize keeping the aspect ratio, then pad to exactly ``width`` x ``height``."""
    src_h, src_w = image.shape[:2]
    scale = min(width / src_w, height / src_h)
    new_w, new_h = round(src_w * scale), round(src_h * scale)
    pad_w, pad_h = (width - new_w) / 2, (height - new_h) / 2
    top, bottom = round(pad_h - 0.1), round(pad_h + 0.1)
    left, right = round(pad_w - 0.1), round(pad_w + 0.1)

    resized = (
        image
        if (new_w, new_h) == (src_w, src_h)
        else cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    )
    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=PAD_VALUE
    )
    return padded, LetterboxInfo(scale=scale, pad_left=left, pad_top=top)


def unletterbox_boxes(
    boxes: np.ndarray, info: LetterboxInfo, orig_width: int, orig_height: int
) -> np.ndarray:
    """Map (N, 4) xyxy boxes from letterboxed-input pixels back to original-image pixels."""
    out = boxes.astype(np.float32, copy=True)
    out[:, [0, 2]] = (out[:, [0, 2]] - info.pad_left) / info.scale
    out[:, [1, 3]] = (out[:, [1, 3]] - info.pad_top) / info.scale
    out[:, [0, 2]] = out[:, [0, 2]].clip(0, orig_width)
    out[:, [1, 3]] = out[:, [1, 3]].clip(0, orig_height)
    return out
