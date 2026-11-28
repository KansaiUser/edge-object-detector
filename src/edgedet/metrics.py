"""Rolling performance statistics for the pipeline."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np

__all__ = ["PipelineMetrics", "summarize"]

STAGES = ("capture", "preprocess", "inference", "postprocess", "sinks", "total")


def summarize(values: Iterable[float]) -> dict[str, float]:
    """mean / p50 / p95 / max of a series, rounded to 0.01 (empty series -> zeros)."""
    data = np.fromiter(values, dtype=np.float64)
    if data.size == 0:
        return {"mean": 0.0, "p50": 0.0, "p95": 0.0, "max": 0.0}
    return {
        "mean": round(float(data.mean()), 2),
        "p50": round(float(np.percentile(data, 50)), 2),
        "p95": round(float(np.percentile(data, 95)), 2),
        "max": round(float(data.max()), 2),
    }


class PipelineMetrics:
    """Keeps the last ``window`` frames of stage timings (ms) and loop end times (s)."""

    def __init__(self, window: int = 100) -> None:
        self.window = window
        self.frames = 0
        self._stages: dict[str, deque[float]] = {s: deque(maxlen=window) for s in STAGES}
        self._ends: deque[float] = deque(maxlen=window)

    def record(self, timings_ms: Mapping[str, float], end_time: float) -> None:
        self.frames += 1
        for stage, value in timings_ms.items():
            if stage in self._stages:
                self._stages[stage].append(value)
        self._ends.append(end_time)

    @property
    def fps(self) -> float | None:
        """Frames per second over the window (needs at least two frames)."""
        if len(self._ends) < 2:
            return None
        span = self._ends[-1] - self._ends[0]
        return (len(self._ends) - 1) / span if span > 0 else None

    def stage_summary(self) -> dict[str, dict[str, float]]:
        return {stage: summarize(values) for stage, values in self._stages.items() if values}

    def snapshot(self, uptime_s: float, dropped_frames: int) -> dict[str, Any]:
        """Statistics for the stats message: throughput and p50/p95 per stage."""
        fps = self.fps
        return {
            "uptime_s": round(uptime_s, 1),
            "frames": self.frames,
            "fps": round(fps, 2) if fps is not None else None,
            "dropped_frames": dropped_frames,
            "timings_ms": {
                stage: {"p50": s["p50"], "p95": s["p95"]}
                for stage, s in self.stage_summary().items()
            },
        }

    def log_line(self, dropped_frames: int = 0) -> str:
        stages = self.stage_summary()

        def p(stage: str) -> str:
            s = stages.get(stage)
            return f"{s['p50']:.1f}/{s['p95']:.1f}" if s else "-"

        fps = f"{self.fps:.1f}" if self.fps is not None else "-"
        return (
            f"{fps} fps | ms p50/p95: inference {p('inference')}, "
            f"pre {p('preprocess')}, post {p('postprocess')}, total {p('total')} | "
            f"frames {self.frames}, dropped {dropped_frames}"
        )
