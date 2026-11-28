"""Draw detections and an info line onto an image (works with headless OpenCV too)."""

from __future__ import annotations

import cv2
import numpy as np

from edgedet.results import FrameResult

__all__ = ["annotate", "class_color"]

_FONT = cv2.FONT_HERSHEY_SIMPLEX


def class_color(class_id: int) -> tuple[int, int, int]:
    """A stable, well-saturated BGR colour per class id."""
    hue = (class_id * 47) % 180  # spread neighbouring ids around the hue circle
    hsv = np.uint8([[[hue, 220, 255]]])
    b, g, r = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return int(b), int(g), int(r)


def annotate(image: np.ndarray, result: FrameResult) -> np.ndarray:
    """Return a copy of ``image`` with boxes, labels, confidences and an FPS/info line."""
    out = image.copy()
    height, width = out.shape[:2]
    scale = max(0.4, min(width, height) / 1000)
    thickness = max(1, round(scale * 2))  # text strokes
    box_thickness = max(2, round(scale * 3))

    for det in result.detections:
        color = class_color(det.class_id)
        p1 = (round(det.x1), round(det.y1))
        p2 = (round(det.x2), round(det.y2))
        cv2.rectangle(out, p1, p2, color, box_thickness, cv2.LINE_AA)
        label = f"{det.class_name} {det.confidence:.2f}"
        (tw, th), baseline = cv2.getTextSize(label, _FONT, scale, thickness)
        top = p1[1] - th - baseline - 4
        if top < 0:  # no room above the box: draw the label inside it
            top = p1[1]
        cv2.rectangle(out, (p1[0], top), (p1[0] + tw + 4, top + th + baseline + 4), color, -1)
        cv2.putText(
            out, label, (p1[0] + 2, top + th + 2), _FONT, scale, (0, 0, 0), thickness, cv2.LINE_AA
        )

    fps = f"{result.fps:.1f} FPS" if result.fps is not None else "-- FPS"
    info = (
        f"{fps} | inference {result.timings_ms.get('inference', 0.0):.0f} ms | "
        f"{result.width}x{result.height} | {result.model_name} ({result.backend})"
    )
    (tw, th), baseline = cv2.getTextSize(info, _FONT, scale, thickness)
    cv2.rectangle(out, (0, 0), (tw + 12, th + baseline + 12), (0, 0, 0), -1)
    cv2.putText(out, info, (6, th + 6), _FONT, scale, (255, 255, 255), thickness, cv2.LINE_AA)
    return out
