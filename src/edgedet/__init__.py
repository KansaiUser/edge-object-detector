"""edge-object-detector: YOLO26 object detection for PC and Raspberry Pi, with MQTT output."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("edge-object-detector")
except PackageNotFoundError:  # running from a source tree without installation
    __version__ = "0.0.0+unknown"

__all__ = ["__version__"]
