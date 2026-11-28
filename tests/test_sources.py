import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from edgedet.config import SourceConfig
from edgedet.sources.base import SourceError
from edgedet.sources.factory import create_source
from edgedet.sources.files import ImageFolderSource, VideoFileSource
from edgedet.sources.live import LiveCaptureSource

# --- image folders ---------------------------------------------------------------------------


def test_image_folder_reads_sorted_and_skips_bad_files(image_folder: Path) -> None:
    with ImageFolderSource(image_folder) as src:
        frames = [src.read() for _ in range(4)]
    assert frames[3] is None
    assert [f.frame_id for f in frames[:3]] == [0, 1, 2]
    assert [(f.width, f.height) for f in frames[:3]] == [(64, 48), (80, 60), (32, 32)]


def test_image_folder_loop(image_folder: Path) -> None:
    with ImageFolderSource(image_folder, loop=True) as src:
        frames = [src.read() for _ in range(7)]
    assert all(f is not None for f in frames)
    assert [f.frame_id for f in frames] == list(range(7))
    assert frames[3].width == 64  # back to a.png


def test_image_folder_loop_with_only_unreadable_files_ends(tmp_path: Path) -> None:
    (tmp_path / "x.jpg").write_bytes(b"broken")
    with ImageFolderSource(tmp_path, loop=True) as src:
        assert src.read() is None


def test_image_folder_errors(tmp_path: Path) -> None:
    with pytest.raises(SourceError, match="not found"):
        ImageFolderSource(tmp_path / "missing").open()
    with pytest.raises(SourceError, match="no images"):
        ImageFolderSource(tmp_path).open()


# --- video files -----------------------------------------------------------------------------


def test_video_file_reads_every_frame(video_file: Path) -> None:
    with VideoFileSource(video_file) as src:
        frames = []
        while (frame := src.read()) is not None:
            frames.append(frame)
    assert len(frames) == 10
    assert [f.frame_id for f in frames] == list(range(10))
    assert (frames[0].width, frames[0].height) == (160, 120)
    assert src.dropped_frames == 0 and not src.is_live


def test_video_file_loop(video_file: Path) -> None:
    with VideoFileSource(video_file, loop=True) as src:
        frames = [src.read() for _ in range(25)]
    assert all(f is not None for f in frames)
    assert frames[-1].frame_id == 24


def test_video_file_realtime_paces_to_file_fps(video_file: Path) -> None:
    with VideoFileSource(video_file, realtime=True) as src:  # 10 fps file
        start = time.monotonic()
        for _ in range(4):
            src.read()
        elapsed = time.monotonic() - start
    assert elapsed >= 0.25  # frames 1..3 are due at 0.1, 0.2, 0.3 s


def test_video_file_errors(tmp_path: Path) -> None:
    with pytest.raises(SourceError, match="not found"):
        VideoFileSource(tmp_path / "missing.mp4").open()
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video")
    with pytest.raises(SourceError, match="cannot open"):
        VideoFileSource(bad).open()


# --- live sources (with a fake VideoCapture) -------------------------------------------------


class FakeCapture:
    """Delivers ``frames`` (None = failed read), then fails forever."""

    def __init__(self, frames: list[np.ndarray | None], opened: bool = True) -> None:
        self.frames = list(frames)
        self.opened = opened
        self.props: dict[int, float] = {}
        self.released = False

    def isOpened(self) -> bool:  # noqa: N802 - mirrors cv2.VideoCapture
        return self.opened

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self.frames:
            frame = self.frames.pop(0)
            return frame is not None, frame
        time.sleep(0.002)
        return False, None

    def set(self, prop: int, value: float) -> bool:
        self.props[prop] = value
        return True

    def get(self, prop: int) -> float:
        return self.props.get(prop, 0.0)

    def release(self) -> None:
        self.released = True


def image(value: int) -> np.ndarray:
    return np.full((24, 32, 3), value, np.uint8)


def live(capture: FakeCapture, **kwargs) -> LiveCaptureSource:
    return LiveCaptureSource(
        0, name="camera:test", capture_factory=lambda target, api: capture, **kwargs
    )


def test_live_open_failure_has_a_helpful_message() -> None:
    capture = FakeCapture([], opened=False)
    with pytest.raises(SourceError, match="cannot open camera:test.*video' group"):
        live(capture).open()
    assert capture.released


def test_live_applies_capture_settings() -> None:
    capture = FakeCapture([image(1)])
    src = live(capture, width=640, height=480, fps=15, fourcc="MJPG", max_read_failures=1000)
    with src:
        assert capture.props[cv2.CAP_PROP_FRAME_WIDTH] == 640
        assert capture.props[cv2.CAP_PROP_FRAME_HEIGHT] == 480
        assert capture.props[cv2.CAP_PROP_FPS] == 15
        assert capture.props[cv2.CAP_PROP_FOURCC] == cv2.VideoWriter_fourcc(*"MJPG")
    assert capture.released


def test_live_keeps_only_the_newest_frame() -> None:
    capture = FakeCapture([image(i) for i in range(20)])
    with live(capture, max_read_failures=1000) as src:
        time.sleep(0.2)  # the reader thread consumes all 20 frames meanwhile
        frame = src.read()
        assert int(frame.image[0, 0, 0]) == 19
        assert frame.frame_id == 0
        assert src.dropped_frames == 19
        assert src.is_live


def test_live_retries_failed_reads() -> None:
    capture = FakeCapture([None, None, image(7)])
    with live(capture, max_read_failures=5) as src:
        frame = src.read()
    assert int(frame.image[0, 0, 0]) == 7


def test_live_gives_up_after_consecutive_failures() -> None:
    capture = FakeCapture([image(1)])  # one good frame, then failures only
    with live(capture, max_read_failures=3) as src:
        assert src.read() is not None
        with pytest.raises(SourceError, match="3 consecutive read failures"):
            src.read()


def test_live_open_fails_if_no_frame_ever_arrives() -> None:
    with pytest.raises(SourceError, match="consecutive read failures"):
        live(FakeCapture([]), max_read_failures=3).open()


def test_live_read_after_close_returns_none() -> None:
    src = live(FakeCapture([image(1), image(2)]), max_read_failures=1000)
    src.open()
    src.read()
    src.close()
    assert src.read() is None


# --- factory ---------------------------------------------------------------------------------


def test_factory_picks_the_right_source(video_file: Path, image_folder: Path) -> None:
    assert isinstance(create_source(SourceConfig(uri=str(video_file))), VideoFileSource)
    assert isinstance(create_source(SourceConfig(uri=str(image_folder))), ImageFolderSource)
    cam = create_source(SourceConfig(uri="/dev/video3"))
    assert isinstance(cam, LiveCaptureSource) and cam.name == "camera:/dev/video3"
    stream = create_source(SourceConfig(uri="tcp://127.0.0.1:8888"))
    assert isinstance(stream, LiveCaptureSource) and stream.name.startswith("stream:")
