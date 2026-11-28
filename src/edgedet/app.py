"""The pipeline: source -> detector -> sinks, with timing and periodic stats logging."""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass

from edgedet.inference.base import Detector
from edgedet.metrics import PipelineMetrics
from edgedet.results import FrameResult
from edgedet.sinks.base import Sink
from edgedet.sources.base import FrameSource

__all__ = ["Pipeline", "RunSummary"]

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class RunSummary:
    frames: int
    wall_time_s: float
    dropped_frames: int
    stop_reason: str  # "source finished", "max frames", "stopped by sink", "stop requested"


class Pipeline:
    def __init__(
        self,
        source: FrameSource,
        detector: Detector,
        sinks: Sequence[Sink] = (),
        *,
        stats_interval_s: float = 10.0,
        max_frames: int | None = None,
        metrics: PipelineMetrics | None = None,
    ) -> None:
        self.source = source
        self.detector = detector
        self.sinks = list(sinks)
        self.stats_interval_s = stats_interval_s
        self.max_frames = max_frames
        self.metrics = metrics or PipelineMetrics()
        self._stop_requested = False

    def stop(self) -> None:
        """Ask the loop to finish after the current frame (safe to call from a signal handler)."""
        self._stop_requested = True

    def run(self) -> RunSummary:
        """Open the source, process frames until done, close everything. The source must not
        already be open."""
        info = self.detector.info
        start = time.monotonic()
        next_stats = start + self.stats_interval_s
        reason = "stop requested"
        try:
            with self.source:
                while not self._stop_requested:
                    t0 = time.perf_counter()
                    frame = self.source.read()
                    t1 = time.perf_counter()
                    if frame is None:
                        reason = "source finished"
                        break

                    output = self.detector.infer(frame.image)
                    timings = {
                        "capture": (t1 - t0) * 1000,
                        "preprocess": output.preprocess_ms,
                        "inference": output.inference_ms,
                        "postprocess": output.postprocess_ms,
                    }
                    result = FrameResult(
                        frame_id=frame.frame_id,
                        timestamp=frame.timestamp,
                        width=frame.width,
                        height=frame.height,
                        source=self.source.name,
                        model_name=info.model_name,
                        backend=info.backend,
                        input_width=info.input_width,
                        input_height=info.input_height,
                        detections=output.detections,
                        timings_ms=timings,
                        fps=self.metrics.fps,
                    )

                    t2 = time.perf_counter()
                    for sink in self.sinks:
                        sink.handle(result, frame.image)
                    t3 = time.perf_counter()
                    timings["sinks"] = (t3 - t2) * 1000
                    timings["total"] = (t3 - t0) * 1000
                    self.metrics.record(timings, end_time=t3)

                    if any(sink.stop_requested for sink in self.sinks):
                        reason = "stopped by sink"
                        break
                    if self.max_frames is not None and self.metrics.frames >= self.max_frames:
                        reason = "max frames"
                        break
                    now = time.monotonic()
                    if now >= next_stats:
                        dropped = self.source.dropped_frames
                        log.info("stats: %s", self.metrics.log_line(dropped))
                        snapshot = self.metrics.snapshot(now - start, dropped)
                        for sink in self.sinks:
                            sink.on_stats(snapshot)
                        next_stats = now + self.stats_interval_s
                dropped = self.source.dropped_frames
        finally:
            for sink in self.sinks:
                try:
                    sink.close()
                except Exception:
                    log.exception("error while closing sink %s", type(sink).__name__)

        summary = RunSummary(
            frames=self.metrics.frames,
            wall_time_s=time.monotonic() - start,
            dropped_frames=dropped,
            stop_reason=reason,
        )
        log.info(
            "finished (%s): %d frames in %.1f s | %s",
            summary.stop_reason,
            summary.frames,
            summary.wall_time_s,
            self.metrics.log_line(summary.dropped_frames),
        )
        return summary
