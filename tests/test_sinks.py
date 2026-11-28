import logging

import cv2
import numpy as np
import pytest

from conftest import make_detection
from edgedet.results import FrameResult
from edgedet.sinks import preview
from edgedet.sinks.annotate import annotate, class_color
from edgedet.sinks.log import LogSink
from edgedet.sinks.preview import PreviewError, PreviewSink


def result(detections=(), fps: float | None = 12.5) -> FrameResult:
    return FrameResult(
        frame_id=3,
        timestamp=0.0,
        width=320,
        height=240,
        source="images:x",
        model_name="m",
        backend="fake",
        input_width=64,
        input_height=64,
        detections=tuple(detections),
        timings_ms={"inference": 12.0},
        fps=fps,
    )


def test_annotate_draws_on_a_copy() -> None:
    image = np.zeros((240, 320, 3), np.uint8)
    out = annotate(image, result([make_detection(0)]))
    assert out.shape == image.shape
    assert not image.any()  # the original frame is untouched
    assert out[100, 10].any()  # left edge of the box at x=10
    assert out[5:20, 5:100].any()  # info line


def test_annotate_without_fps_or_detections() -> None:
    out = annotate(np.zeros((240, 320, 3), np.uint8), result(fps=None))
    assert out.any()  # the info line is still drawn


def test_class_colors_are_stable_and_distinct() -> None:
    assert class_color(0) == class_color(0)
    assert class_color(0) != class_color(1)


def test_log_sink(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.DEBUG, logger="edgedet.detections"):
        LogSink().handle(result([make_detection(0, 0.87)]), np.zeros((1, 1, 3), np.uint8))
    assert "frame 3: 1 detection(s) (person 0.87)" in caplog.text


def test_preview_requires_a_display(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(preview.sys, "platform", "linux")
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    with pytest.raises(PreviewError, match="DISPLAY is not set"):
        PreviewSink("w")


def test_preview_reports_headless_opencv(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DISPLAY", ":99")

    def no_gui(*args, **kwargs):
        raise cv2.error("The function is not implemented")

    monkeypatch.setattr(preview.cv2, "namedWindow", no_gui)
    with pytest.raises(PreviewError, match="no GUI support.*'preview' extra"):
        PreviewSink("w")
