"""Finite sources: video files and image folders. Every frame is delivered, none dropped."""

from __future__ import annotations

import logging
import time
from pathlib import Path

import cv2

from edgedet.sources.base import Frame, FrameSource, SourceError

__all__ = ["IMAGE_SUFFIXES", "ImageFolderSource", "VideoFileSource"]

log = logging.getLogger(__name__)

IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"})


class VideoFileSource(FrameSource):
    def __init__(self, path: Path, realtime: bool = False, loop: bool = False) -> None:
        self.path = path
        self.realtime = realtime
        self.loop = loop
        self.name = f"video:{path}"
        self._cap: cv2.VideoCapture | None = None
        self._next_id = 0
        self._frames_this_pass = 0
        self._fps = 0.0
        self._start = 0.0

    def open(self) -> None:
        if not self.path.is_file():
            raise SourceError(f"video file not found: {self.path}")
        cap = cv2.VideoCapture(str(self.path))
        if not cap.isOpened():
            raise SourceError(f"cannot open video file {self.path} (unsupported format?)")
        self._cap = cap
        self._fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        if self.realtime and self._fps <= 0:
            log.warning("%s reports no frame rate; realtime playback disabled", self.path)
        log.info(
            "opened %s: %dx%d, %.1f fps, %d frames",
            self.name,
            int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            self._fps,
            int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        )
        self._start = time.monotonic()

    def read(self) -> Frame | None:
        if self._cap is None:
            raise SourceError(f"{self.name} is not open")
        ok, image = self._cap.read()
        if not ok and self.loop and self._frames_this_pass > 0:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self._frames_this_pass = 0
            self._start = time.monotonic()
            ok, image = self._cap.read()
        if not ok:
            return None

        if self.realtime and self._fps > 0:
            due = self._start + self._frames_this_pass / self._fps
            delay = due - time.monotonic()
            if delay > 0:
                time.sleep(delay)
        self._frames_this_pass += 1
        frame = Frame(frame_id=self._next_id, timestamp=time.time(), image=image)
        self._next_id += 1
        return frame

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None


class ImageFolderSource(FrameSource):
    def __init__(self, folder: Path, loop: bool = False) -> None:
        self.folder = folder
        self.loop = loop
        self.name = f"images:{folder}"
        self._files: list[Path] = []
        self._index = 0
        self._next_id = 0
        self._readable_this_pass = False

    def open(self) -> None:
        if not self.folder.is_dir():
            raise SourceError(f"image folder not found: {self.folder}")
        self._files = sorted(
            p for p in self.folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
        )
        if not self._files:
            raise SourceError(
                f"no images in {self.folder} (supported: {', '.join(sorted(IMAGE_SUFFIXES))})"
            )
        log.info("opened %s: %d images", self.name, len(self._files))

    def read(self) -> Frame | None:
        while True:
            if self._index >= len(self._files):
                # Restart only if this pass produced at least one image; otherwise a folder of
                # unreadable files would loop forever.
                if not (self.loop and self._readable_this_pass):
                    return None
                self._index = 0
                self._readable_this_pass = False
            path = self._files[self._index]
            self._index += 1
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                log.warning("skipping unreadable image %s", path)
                continue
            self._readable_this_pass = True
            frame = Frame(frame_id=self._next_id, timestamp=time.time(), image=image)
            self._next_id += 1
            return frame

    def close(self) -> None:
        self._files = []
