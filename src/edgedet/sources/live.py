"""Live sources (USB cameras, network streams) read in a background thread.

The thread keeps only the newest frame. When inference is slower than the camera (the
normal case on a Raspberry Pi), older frames are dropped instead of queuing up in OpenCV's
buffer, so the detector always works on a recent image and latency doesn't grow.
"""

from __future__ import annotations

import logging
import sys
import threading
import time
from collections.abc import Callable
from typing import Any

import cv2
import numpy as np

from edgedet.sources.base import Frame, FrameSource, SourceError

__all__ = ["LiveCaptureSource"]

log = logging.getLogger(__name__)

CaptureFactory = Callable[[int | str, int], Any]  # (target, api preference) -> VideoCapture-like


class LiveCaptureSource(FrameSource):
    is_live = True

    def __init__(
        self,
        target: int | str,
        *,
        name: str,
        width: int | None = None,
        height: int | None = None,
        fps: int | None = None,
        fourcc: str | None = None,
        max_read_failures: int = 30,
        frame_timeout_s: float = 10.0,
        api_preference: int = cv2.CAP_ANY,
        capture_factory: CaptureFactory = cv2.VideoCapture,
    ) -> None:
        self.target = target
        self.name = name
        self._width, self._height, self._fps, self._fourcc = width, height, fps, fourcc
        self._max_failures = max_read_failures
        self._timeout = frame_timeout_s
        self._api = api_preference
        self._factory = capture_factory

        self._cap: Any = None
        self._thread: threading.Thread | None = None
        self._cond = threading.Condition()
        self._latest: tuple[np.ndarray, float] | None = None
        self._error: SourceError | None = None
        self._stopping = False
        self._next_id = 0
        self._dropped = 0

    @classmethod
    def camera(cls, device: str, **kwargs: Any) -> LiveCaptureSource:
        """A V4L2 camera given as an index ("0") or a device path ("/dev/video0")."""
        target: int | str = int(device) if device.isdigit() else device
        api = cv2.CAP_V4L2 if sys.platform.startswith("linux") else cv2.CAP_ANY
        return cls(target, name=f"camera:{device}", api_preference=api, **kwargs)

    @classmethod
    def stream(cls, url: str, **kwargs: Any) -> LiveCaptureSource:
        kwargs.pop("fourcc", None)  # pixel format is decided by the stream, not by us
        return cls(url, name=f"stream:{url}", **kwargs)

    @property
    def dropped_frames(self) -> int:
        return self._dropped

    def open(self) -> None:
        cap = self._factory(self.target, self._api)
        if not cap.isOpened():
            cap.release()
            hint = (
                "check that the device exists, is not used by another program, and that you "
                "may access it (Linux: member of the 'video' group)"
                if self.name.startswith("camera")
                else "check the URL and that the stream is running"
            )
            raise SourceError(f"cannot open {self.name}: {hint}")

        if self._fourcc:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self._fourcc))
        if self._width:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._width)
        if self._height:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._height)
        if self._fps:
            cap.set(cv2.CAP_PROP_FPS, self._fps)
        self._cap = cap

        # Read one frame synchronously: it proves the source works and reveals the real size.
        image = self._read_with_retries()
        height, width = image.shape[:2]
        requested = f"{self._width or '?'}x{self._height or '?'}"
        log.info(
            "opened %s: %dx%d (requested %s), %.1f fps reported",
            self.name,
            width,
            height,
            requested,
            cap.get(cv2.CAP_PROP_FPS),
        )
        self._latest = (image, time.time())
        self._stopping = False
        self._thread = threading.Thread(target=self._run, name=f"capture-{self.name}", daemon=True)
        self._thread.start()

    def _read_with_retries(self) -> np.ndarray:
        failures = 0
        while True:
            ok, image = self._cap.read()
            if ok and image is not None:
                return image
            failures += 1
            if failures >= self._max_failures:
                raise SourceError(
                    f"{self.name}: {failures} consecutive read failures (device disconnected?)"
                )
            time.sleep(min(0.01 * 2**failures, 0.5))

    def _run(self) -> None:
        while not self._stopping:
            try:
                image = self._read_with_retries()
            except SourceError as exc:
                with self._cond:
                    self._error = exc
                    self._cond.notify_all()
                return
            except Exception as exc:  # OpenCV can raise cv2.error on broken streams
                with self._cond:
                    self._error = SourceError(f"{self.name}: capture failed: {exc}")
                    self._cond.notify_all()
                return
            with self._cond:
                if self._latest is not None:
                    self._dropped += 1  # the previous frame was never picked up
                self._latest = (image, time.time())
                self._cond.notify_all()

    def read(self) -> Frame | None:
        with self._cond:
            self._cond.wait_for(
                lambda: self._latest is not None or self._error is not None or self._stopping,
                timeout=self._timeout,
            )
            if self._latest is None:
                if self._error is not None:
                    raise self._error
                if self._stopping:
                    return None
                raise SourceError(f"{self.name}: no frame received for {self._timeout:.0f} s")
            image, timestamp = self._latest
            self._latest = None
        frame = Frame(frame_id=self._next_id, timestamp=timestamp, image=image)
        self._next_id += 1
        return frame

    def close(self) -> None:
        with self._cond:
            self._stopping = True
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None
