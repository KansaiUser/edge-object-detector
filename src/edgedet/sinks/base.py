"""Sinks consume pipeline results. They know nothing about sources or inference backends."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from edgedet.results import FrameResult

__all__ = ["Sink"]


class Sink(ABC):
    @abstractmethod
    def handle(self, result: FrameResult, image: np.ndarray) -> None:
        """Consume one frame's result. ``image`` is the original frame; don't modify it."""

    def on_stats(self, stats: dict[str, Any]) -> None:  # noqa: B027 - optional hook
        """Receive the pipeline's periodic statistics snapshot (every ``stats_interval_s``)."""

    @property
    def stop_requested(self) -> bool:
        """True when the sink wants the pipeline to stop (e.g. the preview window was closed)."""
        return False

    def close(self) -> None:  # noqa: B027 - optional hook
        """Release resources."""
