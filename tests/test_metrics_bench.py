import json
from pathlib import Path

import pytest

from conftest import FakeDetector
from edgedet.bench import BENCH_SCHEMA, format_report, run_benchmark
from edgedet.config import load_settings
from edgedet.metrics import PipelineMetrics, summarize
from edgedet.sources.files import ImageFolderSource


def test_summarize() -> None:
    assert summarize([]) == {"mean": 0.0, "p50": 0.0, "p95": 0.0, "max": 0.0}
    s = summarize(range(1, 101))
    assert s["mean"] == 50.5 and s["p50"] == 50.5 and s["max"] == 100.0
    assert s["p95"] == pytest.approx(95.05)


def test_metrics_window_and_fps() -> None:
    m = PipelineMetrics(window=3)
    assert m.fps is None
    for i in range(5):
        m.record({"inference": float(i), "unknown_stage": 1.0}, end_time=i * 0.1)
    assert m.frames == 5
    assert m.fps == pytest.approx(10.0)  # 2 intervals over 0.2 s
    assert m.stage_summary()["inference"]["mean"] == 3.0  # only the last 3 values: 2, 3, 4
    assert "unknown_stage" not in m.stage_summary()
    assert "10.0 fps" in m.log_line(dropped_frames=2)


def test_benchmark_report(image_folder: Path, tmp_path: Path) -> None:
    hooked = []
    out = tmp_path / "reports" / "bench.json"
    detector = FakeDetector()
    report = run_benchmark(
        load_settings(),
        ImageFolderSource(image_folder, loop=True),
        detector,
        frames=7,
        warmup=2,
        output=out,
        stop_hook=hooked.append,
    )
    assert report["schema"] == BENCH_SCHEMA
    assert report["frames"] == 7 and report["stop_reason"] == "max frames"
    assert len(detector.seen_shapes) == 9  # 2 warm-up + 7 measured
    assert report["model"]["backend"] == "fake"
    assert set(report["timings_ms"]) >= {"inference", "total"}
    assert len(hooked) == 1
    assert json.loads(out.read_text()) == report
    assert "fake-model" in format_report(report)
