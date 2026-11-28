"""``edgedet bench``: measure the pipeline on a fixed input and write a JSON report.

Runs without preview or other sinks, so the numbers show what the detector itself costs.
Use the same input file on every machine to compare PC / Raspberry Pi, models, input
sizes and backends.
"""

from __future__ import annotations

import json
import logging
import os
import platform
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from edgedet import __version__
from edgedet.app import Pipeline
from edgedet.config import Settings
from edgedet.inference.base import Detector
from edgedet.metrics import PipelineMetrics
from edgedet.sources.base import FrameSource

__all__ = ["BENCH_SCHEMA", "run_benchmark"]

log = logging.getLogger(__name__)

BENCH_SCHEMA = "edgedet.bench/1"


def run_benchmark(
    settings: Settings,
    source: FrameSource,
    detector: Detector,
    *,
    frames: int,
    warmup: int,
    output: Path | None,
    stop_hook: Callable[[Pipeline], None] | None = None,
) -> dict[str, Any]:
    """Benchmark ``detector`` on ``source`` and return (and optionally write) the report."""
    if warmup > 0:
        # Warm-up runs (first-call allocations, CPU frequency ramp-up) on a dummy frame of the
        # same size as the real input, so they never consume frames from the source.
        dummy = np.zeros(
            (settings.source.height or 720, settings.source.width or 1280, 3), np.uint8
        )
        for _ in range(warmup):
            detector.infer(dummy)

    metrics = PipelineMetrics(window=frames)
    pipeline = Pipeline(
        source, detector, sinks=(), stats_interval_s=1e9, max_frames=frames, metrics=metrics
    )
    if stop_hook is not None:
        stop_hook(pipeline)
    summary = pipeline.run()

    info = detector.info
    report: dict[str, Any] = {
        "schema": BENCH_SCHEMA,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "system": _system_info(),
        "versions": {
            "edgedet": __version__,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "opencv": cv2.__version__,
            info.backend: info.runtime_version,
        },
        "model": {
            "name": info.model_name,
            "path": str(settings.model.path),
            "backend": info.backend,
            "input_size": [info.input_width, info.input_height],
            "threads": settings.model.threads,
            "confidence": settings.model.confidence,
        },
        "source": {"name": source.name, "live": source.is_live},
        "warmup": warmup,
        "frames": summary.frames,
        "dropped_frames": summary.dropped_frames,
        "stop_reason": summary.stop_reason,
        "wall_time_s": round(summary.wall_time_s, 3),
        "fps": round(summary.frames / summary.wall_time_s, 2) if summary.wall_time_s else 0.0,
        "timings_ms": metrics.stage_summary(),
    }
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + "\n")
        log.info("benchmark report written to %s", output)
    return report


def format_report(report: dict[str, Any]) -> str:
    """A short human-readable summary of a benchmark report."""
    model = report["model"]
    width, height = model["input_size"]
    threads = model["threads"] or "default"
    lines = [
        f"model    {model['name']} ({model['backend']}, input {width}x{height}, threads {threads})",
        f"system   {report['system']['cpu']} ({report['system']['cpu_count']} CPUs), "
        f"{report['system']['machine']}",
        f"frames   {report['frames']} in {report['wall_time_s']} s -> {report['fps']} fps "
        f"({report['stop_reason']})",
        "stage          mean     p50     p95     max   (ms)",
    ]
    for stage, s in report["timings_ms"].items():
        lines.append(
            f"  {stage:<11} {s['mean']:7.1f} {s['p50']:7.1f} {s['p95']:7.1f} {s['max']:7.1f}"
        )
    return "\n".join(lines)


def default_output_path(model_name: str) -> Path:
    stamp = time.strftime("%Y%m%d-%H%M%S")
    host = platform.node() or "host"
    return Path("bench-results") / f"{host}-{model_name}-{stamp}.json"


def _system_info() -> dict[str, Any]:
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu": _cpu_model(),
        "cpu_count": os.cpu_count(),
    }


def _cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            key, _, value = line.partition(":")
            if key.strip() in {"model name", "Model"}:  # x86 / Raspberry Pi
                return value.strip()
    except OSError:
        pass
    return platform.processor() or "unknown"
