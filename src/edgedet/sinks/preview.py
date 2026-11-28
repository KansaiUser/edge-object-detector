"""Local preview window. Native runs only: needs the GUI build of OpenCV and a display."""

from __future__ import annotations

import os
import sys

import cv2
import numpy as np

from edgedet.results import FrameResult
from edgedet.sinks.annotate import annotate
from edgedet.sinks.base import Sink

__all__ = ["PreviewError", "PreviewSink"]

_QUIT_KEYS = {27, ord("q")}  # ESC, q


class PreviewError(RuntimeError):
    """The preview cannot be shown; the message is meant for the user."""


class PreviewSink(Sink):
    def __init__(self, window_name: str) -> None:
        self.window_name = window_name
        self._stop = False
        if sys.platform.startswith("linux") and not (
            os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
        ):
            # Checked up front: without a display, OpenCV's GUI backend may abort the process.
            raise PreviewError("preview needs a display, but DISPLAY is not set; run headless")
        try:
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        except cv2.error:
            raise PreviewError(
                "this OpenCV build has no GUI support (opencv-python-headless?); install the "
                "'preview' extra (opencv-python) or run without --preview"
            ) from None

    @property
    def stop_requested(self) -> bool:
        return self._stop

    def handle(self, result: FrameResult, image: np.ndarray) -> None:
        cv2.imshow(self.window_name, annotate(image, result))
        key = cv2.waitKey(1) & 0xFF
        if key in _QUIT_KEYS:
            self._stop = True
        elif cv2.getWindowProperty(self.window_name, cv2.WND_PROP_VISIBLE) < 1:
            self._stop = True  # window closed with the mouse

    def close(self) -> None:
        try:
            cv2.destroyWindow(self.window_name)
            cv2.waitKey(1)
        except cv2.error:
            pass
