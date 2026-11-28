from pathlib import Path

import numpy as np
import pytest

from conftest import FakeDetector, make_detection
from edgedet.app import Pipeline
from edgedet.results import FrameResult
from edgedet.sinks.base import Sink
from edgedet.sources.files import ImageFolderSource, VideoFileSource


class RecordingSink(Sink):
    def __init__(self, stop_after: int | None = None) -> None:
        self.results: list[FrameResult] = []
        self.stop_after = stop_after
        self.closed = False

    def handle(self, result: FrameResult, image: np.ndarray) -> None:
        assert (image.shape[1], image.shape[0]) == (result.width, result.height)
        self.results.append(result)

    @property
    def stop_requested(self) -> bool:
        return self.stop_after is not None and len(self.results) >= self.stop_after

    def close(self) -> None:
        self.closed = True


def test_every_frame_reaches_every_sink(video_file: Path) -> None:
    script = [[make_detection(0), make_detection(1, 0.5)], []]  # alternate: 2 dets, empty
    sinks = [RecordingSink(), RecordingSink()]
    summary = Pipeline(VideoFileSource(video_file), FakeDetector(script), sinks).run()

    assert summary.frames == 10 and summary.stop_reason == "source finished"
    for sink in sinks:
        assert sink.closed
        assert [r.frame_id for r in sink.results] == list(range(10))
    first, second = sinks[0].results[:2]
    assert first.count == 2 and first.counts == {"person": 1, "car": 1}
    assert second.count == 0 and second.counts == {}  # empty frames are results too
    assert (first.width, first.height) == (160, 120)
    assert first.source.startswith("video:") and first.model_name == "fake-model"
    assert set(first.timings_ms) >= {"capture", "preprocess", "inference", "postprocess"}


def test_actual_frame_size_is_reported_per_frame(image_folder: Path) -> None:
    sink = RecordingSink()
    Pipeline(ImageFolderSource(image_folder), FakeDetector(), [sink]).run()
    assert [(r.width, r.height) for r in sink.results] == [(64, 48), (80, 60), (32, 32)]


def test_max_frames(image_folder: Path) -> None:
    sink = RecordingSink()
    summary = Pipeline(
        ImageFolderSource(image_folder, loop=True), FakeDetector(), [sink], max_frames=5
    ).run()
    assert summary.frames == 5 and summary.stop_reason == "max frames"


def test_sink_can_stop_the_pipeline(image_folder: Path) -> None:
    sink = RecordingSink(stop_after=2)
    summary = Pipeline(ImageFolderSource(image_folder, loop=True), FakeDetector(), [sink]).run()
    assert summary.frames == 2 and summary.stop_reason == "stopped by sink"


def test_stop_before_run(image_folder: Path) -> None:
    pipeline = Pipeline(ImageFolderSource(image_folder), FakeDetector(), [RecordingSink()])
    pipeline.stop()
    assert pipeline.run().frames == 0


def test_fps_appears_after_two_frames(image_folder: Path) -> None:
    sink = RecordingSink()
    Pipeline(ImageFolderSource(image_folder), FakeDetector(), [sink]).run()
    assert sink.results[0].fps is None
    assert sink.results[2].fps is not None and sink.results[2].fps > 0


def test_sinks_are_closed_when_inference_fails(image_folder: Path) -> None:
    class Broken(FakeDetector):
        def infer(self, image: np.ndarray):
            raise RuntimeError("boom")

    sink = RecordingSink()
    with pytest.raises(RuntimeError, match="boom"):
        Pipeline(ImageFolderSource(image_folder), Broken(), [sink]).run()
    assert sink.closed


class StatsSink(RecordingSink):
    def __init__(self) -> None:
        super().__init__()
        self.stats: list[dict] = []

    def on_stats(self, stats: dict) -> None:
        self.stats.append(stats)


def test_sinks_receive_stats_snapshots(image_folder: Path) -> None:
    sink = StatsSink()
    Pipeline(ImageFolderSource(image_folder), FakeDetector(), [sink], stats_interval_s=1e-9).run()
    assert len(sink.stats) == 3
    last = sink.stats[-1]
    assert last["frames"] == 3 and last["dropped_frames"] == 0
    assert set(last["timings_ms"]["inference"]) == {"p50", "p95"}


def test_jsonl_sink_writes_one_line_per_frame(image_folder: Path, tmp_path: Path) -> None:
    import json

    from edgedet.sinks.jsonl import JsonlSink

    out = tmp_path / "out" / "detections.jsonl"
    script = [[make_detection()], []]
    Pipeline(ImageFolderSource(image_folder), FakeDetector(script), [JsonlSink(out, "dev")]).run()
    lines = [json.loads(line) for line in out.read_text().splitlines()]
    assert [m["frame_id"] for m in lines] == [0, 1, 2]
    assert [m["count"] for m in lines] == [1, 0, 1]
    assert lines[0]["schema"] == "edgedet.detections/1" and lines[0]["device_id"] == "dev"
