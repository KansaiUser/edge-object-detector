"""Decoding for NMS-free (end-to-end) YOLO26 outputs.

An end-to-end export produces rows of ``[x1, y1, x2, y2, confidence, class_id]`` in
letterboxed-input pixels, already de-duplicated by the model. Any backend whose runtime
returns this layout (ONNX Runtime today, TensorRT or OpenVINO later) can reuse this decoder.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from edgedet.inference.base import Detection
from edgedet.inference.geometry import LetterboxInfo, unletterbox_boxes

__all__ = ["decode_end2end"]


def decode_end2end(
    rows: np.ndarray,
    letterbox_info: LetterboxInfo,
    orig_width: int,
    orig_height: int,
    confidence: float,
    class_filter: frozenset[int] | None,
    class_names: Sequence[str],
) -> tuple[Detection, ...]:
    """Turn (N, 6) end-to-end rows into detections, highest confidence first."""
    if rows.ndim != 2 or rows.shape[1] != 6:
        raise ValueError(f"expected (N, 6) end-to-end rows, got shape {rows.shape}")

    rows = rows[rows[:, 4] >= confidence]
    class_ids = rows[:, 5].astype(np.int64)
    if class_filter is not None:
        keep = np.isin(class_ids, list(class_filter))
        rows, class_ids = rows[keep], class_ids[keep]
    if len(rows) == 0:
        return ()

    order = np.argsort(-rows[:, 4], kind="stable")
    rows, class_ids = rows[order], class_ids[order]
    boxes = unletterbox_boxes(rows[:, :4], letterbox_info, orig_width, orig_height)

    def name(cid: int) -> str:
        return class_names[cid] if 0 <= cid < len(class_names) else f"class_{cid}"

    return tuple(
        Detection(
            class_id=int(cid),
            class_name=name(int(cid)),
            confidence=float(conf),
            x1=float(box[0]),
            y1=float(box[1]),
            x2=float(box[2]),
            y2=float(box[3]),
        )
        for box, conf, cid in zip(boxes, rows[:, 4], class_ids, strict=True)
    )
