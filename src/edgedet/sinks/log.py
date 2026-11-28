"""Log each frame's detections at DEBUG level (visible with --log-level debug)."""

from __future__ import annotations

import logging

import numpy as np

from edgedet.results import FrameResult
from edgedet.sinks.base import Sink

__all__ = ["LogSink"]

log = logging.getLogger("edgedet.detections")


class LogSink(Sink):
    def handle(self, result: FrameResult, image: np.ndarray) -> None:
        if not log.isEnabledFor(logging.DEBUG):
            return
        items = ", ".join(f"{d.class_name} {d.confidence:.2f}" for d in result.detections)
        log.debug(
            "frame %d: %d detection(s)%s | inference %.1f ms",
            result.frame_id,
            result.count,
            f" ({items})" if items else "",
            result.timings_ms.get("inference", 0.0),
        )
