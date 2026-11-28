"""Create the configured frame source."""

from __future__ import annotations

from pathlib import Path

from edgedet.config import SourceConfig, SourceKind
from edgedet.sources.base import FrameSource
from edgedet.sources.files import ImageFolderSource, VideoFileSource
from edgedet.sources.live import LiveCaptureSource

__all__ = ["create_source"]


def create_source(config: SourceConfig) -> FrameSource:
    kind = config.resolved_kind()
    if kind is SourceKind.VIDEO:
        return VideoFileSource(Path(config.uri), realtime=config.realtime, loop=config.loop)
    if kind is SourceKind.IMAGES:
        return ImageFolderSource(Path(config.uri), loop=config.loop)

    live_options = {
        "width": config.width,
        "height": config.height,
        "fps": config.fps,
        "fourcc": config.fourcc,
        "max_read_failures": config.max_read_failures,
    }
    if kind is SourceKind.CAMERA:
        return LiveCaptureSource.camera(config.uri, **live_options)
    return LiveCaptureSource.stream(config.uri, **live_options)
