"""Common types for frame sources."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from types import TracebackType

import numpy as np

__all__ = ["Frame", "FrameSource", "SourceError"]


class SourceError(RuntimeError):
    """The source cannot deliver frames; the message is meant for the user."""


@dataclass(frozen=True, slots=True)
class Frame:
    frame_id: int  # 0, 1, 2, ... in delivery order
    timestamp: float  # wall-clock capture time, seconds since the Unix epoch
    image: np.ndarray  # BGR uint8, shape (height, width, 3)

    @property
    def height(self) -> int:
        return int(self.image.shape[0])

    @property
    def width(self) -> int:
        return int(self.image.shape[1])


class FrameSource(ABC):
    """Produces frames until it is exhausted (files) or closed (cameras, streams)."""

    #: Human-readable description used in logs and messages, e.g. "camera:0".
    name: str = "source"
    #: True for cameras/streams (frames may be dropped), False for files (every frame is read).
    is_live: bool = False

    @abstractmethod
    def open(self) -> None:
        """Open the source; raise SourceError with a clear message on failure."""

    @abstractmethod
    def read(self) -> Frame | None:
        """Return the next frame, or None when a finite source is exhausted."""

    @abstractmethod
    def close(self) -> None:
        """Release the source. Safe to call more than once."""

    @property
    def dropped_frames(self) -> int:
        """Frames captured but never delivered (live sources keep only the newest frame)."""
        return 0

    def __enter__(self) -> FrameSource:
        self.open()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
