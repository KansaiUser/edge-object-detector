"""The boundary between the application and inference backends.

Everything outside ``edgedet.inference`` depends only on this module: a backend receives a
BGR image (as delivered by OpenCV) and returns detections in that image's pixel coordinates.
How the backend preprocesses, runs and decodes the model is its own business.
"""

from __future__ import annotations

import importlib
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType

import numpy as np

__all__ = [
    "BACKENDS",
    "BackendInfo",
    "Detection",
    "Detector",
    "InferenceOutput",
    "ModelError",
    "create_detector",
    "resolve_class_filter",
]


class ModelError(RuntimeError):
    """The model or backend cannot be used; the message is meant for the user."""


@dataclass(frozen=True, slots=True)
class Detection:
    class_id: int
    class_name: str
    confidence: float
    # Box corners in pixels of the ORIGINAL image passed to Detector.infer().
    x1: float
    y1: float
    x2: float
    y2: float


@dataclass(frozen=True, slots=True)
class BackendInfo:
    backend: str  # e.g. "onnxruntime"
    runtime_version: str  # version of the inference runtime library
    model_name: str  # e.g. "yolo26n-640"
    input_width: int
    input_height: int
    class_names: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class InferenceOutput:
    detections: tuple[Detection, ...]
    preprocess_ms: float
    inference_ms: float
    postprocess_ms: float


class Detector(ABC):
    """An inference backend. Implementations live in ``edgedet.inference.<name>_backend``."""

    info: BackendInfo

    @abstractmethod
    def infer(self, image: np.ndarray) -> InferenceOutput:
        """Detect objects in a BGR uint8 image of shape (height, width, 3)."""

    def close(self) -> None:  # noqa: B027 - optional hook, most backends need nothing
        """Release runtime resources."""

    def __enter__(self) -> Detector:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


# Backend name -> "module:class" (imported lazily, so a missing runtime package only matters
# when that backend is selected) and the pip extra that installs its runtime.
BACKENDS: Mapping[str, tuple[str, str]] = {
    "onnxruntime": ("edgedet.inference.onnxruntime_backend:OnnxRuntimeDetector", "onnx"),
}


def create_detector(
    backend: str,
    model_path: Path,
    confidence: float,
    classes: Sequence[str] = (),
    threads: int | None = None,
) -> Detector:
    """Instantiate the named backend, translating import problems into :class:`ModelError`."""
    try:
        target, extra = BACKENDS[backend]
    except KeyError:
        raise ModelError(
            f"unknown backend {backend!r}; available: {', '.join(sorted(BACKENDS))}"
        ) from None
    module_name, class_name = target.split(":")
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise ModelError(
            f"backend {backend!r} is not installed ({exc.name or exc}); "
            f"install it with: pip install 'edge-object-detector[{extra}]'"
        ) from None
    detector_cls: type[Detector] = getattr(module, class_name)
    return detector_cls(  # type: ignore[call-arg]
        model_path=model_path, confidence=confidence, classes=classes, threads=threads
    )


def resolve_class_filter(
    class_names: Sequence[str], wanted: Sequence[str]
) -> frozenset[int] | None:
    """Map class names to ids; ``None`` means "no filter". Unknown names are an error."""
    if not wanted:
        return None
    index = {name: i for i, name in enumerate(class_names)}
    unknown = [name for name in wanted if name not in index]
    if unknown:
        raise ModelError(
            f"unknown class name(s) in model.classes: {', '.join(unknown)}. "
            f"The model knows: {', '.join(class_names)}"
        )
    return frozenset(index[name] for name in wanted)
