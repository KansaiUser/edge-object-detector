"""Shared fixtures. Nothing here needs a camera, a display or an exported model."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
import pytest

from edgedet.inference.base import BackendInfo, Detection, Detector, InferenceOutput

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_640 = REPO_ROOT / "models" / "yolo26n-640.onnx"
MODEL_320 = REPO_ROOT / "models" / "yolo26n-320.onnx"
SAMPLES = REPO_ROOT / ".cache" / "samples"

needs_model = pytest.mark.skipif(
    not MODEL_640.is_file() or not MODEL_320.is_file(),
    reason="exported models missing; run tools/export_model.py (see README)",
)
needs_samples = pytest.mark.skipif(
    not (SAMPLES / "bus.jpg").is_file(),
    reason="sample images missing in .cache/samples (see README)",
)


class FakeDetector(Detector):
    """Returns scripted detections (cycling through ``script``) and records what it saw."""

    def __init__(self, script: Sequence[Sequence[Detection]] = ((),)) -> None:
        self.script = [tuple(dets) for dets in script]
        self.seen_shapes: list[tuple[int, ...]] = []
        self.closed = False
        self.info = BackendInfo(
            backend="fake",
            runtime_version="0",
            model_name="fake-model",
            input_width=64,
            input_height=64,
            class_names=("person", "car"),
        )

    def infer(self, image: np.ndarray) -> InferenceOutput:
        detections = self.script[len(self.seen_shapes) % len(self.script)]
        self.seen_shapes.append(image.shape)
        return InferenceOutput(detections, preprocess_ms=1.0, inference_ms=2.0, postprocess_ms=0.5)

    def close(self) -> None:
        self.closed = True


def make_detection(class_id: int = 0, confidence: float = 0.9) -> Detection:
    names = ("person", "car")
    return Detection(class_id, names[class_id], confidence, 10.0, 20.0, 110.0, 220.0)


@pytest.fixture
def image_folder(tmp_path: Path) -> Path:
    """Three readable images (sorted a, b, c), one corrupt .jpg and one non-image file."""
    folder = tmp_path / "images"
    folder.mkdir()
    for name, (w, h), value in [
        ("a.png", (64, 48), 10),
        ("b.jpg", (80, 60), 20),
        ("c.png", (32, 32), 30),
    ]:
        cv2.imwrite(str(folder / name), np.full((h, w, 3), value, np.uint8))
    (folder / "broken.jpg").write_bytes(b"not an image")
    (folder / "notes.txt").write_text("ignored")
    return folder


@pytest.fixture
def video_file(tmp_path: Path) -> Path:
    """A 10-frame 160x120 MJPG video."""
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (160, 120))
    assert writer.isOpened()
    for i in range(10):
        writer.write(np.full((120, 160, 3), i * 20, np.uint8))
    writer.release()
    return path
