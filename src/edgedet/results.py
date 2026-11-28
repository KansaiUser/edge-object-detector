"""The per-frame result handed from the pipeline to every sink."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field

from edgedet.inference.base import Detection

__all__ = ["FrameResult"]


@dataclass(frozen=True, slots=True)
class FrameResult:
    frame_id: int
    timestamp: float  # capture time, seconds since the Unix epoch
    width: int  # actual frame size, measured on every frame
    height: int
    source: str  # e.g. "camera:0"
    model_name: str
    backend: str
    input_width: int
    input_height: int
    detections: tuple[Detection, ...]
    #: Stage durations in ms: capture, preprocess, inference, postprocess.
    timings_ms: Mapping[str, float] = field(default_factory=dict)
    #: Pipeline throughput over the recent window, None until enough frames were seen.
    fps: float | None = None

    @property
    def count(self) -> int:
        return len(self.detections)

    @property
    def counts(self) -> dict[str, int]:
        """Detections per class name, e.g. {"person": 2}."""
        return dict(Counter(d.class_name for d in self.detections))
