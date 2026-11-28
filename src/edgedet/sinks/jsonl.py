"""Append every detection message to a JSON Lines file (one JSON object per line).

Same format as the MQTT detections topic. Useful for debugging and offline analysis without
a broker.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from edgedet.results import FrameResult
from edgedet.sinks.base import Sink
from edgedet.sinks.messages import detection_message, encode

__all__ = ["JsonlSink"]

log = logging.getLogger(__name__)


class JsonlSink(Sink):
    def __init__(self, path: Path, device_id: str) -> None:
        self.path = path
        self.device_id = device_id
        path.parent.mkdir(parents=True, exist_ok=True)
        self._file = path.open("a", encoding="utf-8")
        log.info("writing detection messages to %s", path)

    def handle(self, result: FrameResult, image: np.ndarray) -> None:
        self._file.write(encode(detection_message(result, self.device_id)) + "\n")

    def close(self) -> None:
        if not self._file.closed:
            self._file.close()
