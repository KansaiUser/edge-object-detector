"""Backend tests. Those using the real exported model are skipped when it is missing."""

import ast
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import pytest

from conftest import MODEL_320, MODEL_640, SAMPLES, needs_model, needs_samples
from edgedet.inference.base import ModelError, create_detector, resolve_class_filter


def test_unknown_backend() -> None:
    with pytest.raises(ModelError, match="unknown backend 'tensorrt'"):
        create_detector("tensorrt", MODEL_640, 0.5)


def test_missing_model_file(tmp_path: Path) -> None:
    with pytest.raises(ModelError, match="model file not found.*export_model.py"):
        create_detector("onnxruntime", tmp_path / "missing.onnx", 0.5)


def test_invalid_model_file(tmp_path: Path) -> None:
    bad = tmp_path / "bad.onnx"
    bad.write_bytes(b"garbage")
    with pytest.raises(ModelError, match="cannot load model"):
        create_detector("onnxruntime", bad, 0.5)


def test_resolve_class_filter() -> None:
    names = ("person", "bicycle", "car")
    assert resolve_class_filter(names, []) is None
    assert resolve_class_filter(names, ["car", "person"]) == frozenset({0, 2})
    with pytest.raises(ModelError, match="unknown class name.*plane"):
        resolve_class_filter(names, ["plane"])


@needs_model
@pytest.mark.parametrize(("path", "size"), [(MODEL_640, 640), (MODEL_320, 320)])
def test_exported_model_contract(path: Path, size: int) -> None:
    """M1 acceptance: NMS-free output (1, 300, 6) and class names in the metadata."""
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    assert session.get_inputs()[0].shape == [1, 3, size, size]
    output = session.run(
        None, {session.get_inputs()[0].name: np.zeros((1, 3, size, size), np.float32)}
    )
    assert output[0].shape == (1, 300, 6)
    meta = session.get_modelmeta().custom_metadata_map
    assert meta["end2end"] == "True"
    names = ast.literal_eval(meta["names"])
    assert len(names) == 80 and names[0] == "person"


@needs_model
def test_detector_info() -> None:
    with create_detector("onnxruntime", MODEL_320, 0.5) as det:
        assert det.info.backend == "onnxruntime"
        assert det.info.model_name == "yolo26n-320"
        assert (det.info.input_width, det.info.input_height) == (320, 320)
        assert len(det.info.class_names) == 80


@needs_model
def test_blank_image_has_no_detections() -> None:
    det = create_detector("onnxruntime", MODEL_320, 0.5)
    out = det.infer(np.zeros((480, 640, 3), np.uint8))
    assert out.detections == ()
    assert out.inference_ms > 0


# Reference: Ultralytics 8.4.220 `YOLO("yolo26n-640.onnx").predict("bus.jpg", conf=0.25)`.
BUS_REFERENCE = [
    ("bus", 0.925, (5.6, 228.9, 807.2, 749.2)),
    ("person", 0.915, (46.6, 398.7, 237.0, 901.7)),
    ("person", 0.899, (223.1, 405.3, 345.2, 863.1)),
    ("person", 0.860, (668.6, 391.2, 810.0, 879.7)),
    ("person", 0.525, (0.0, 553.8, 64.8, 874.0)),
]


@needs_model
@needs_samples
def test_matches_ultralytics_reference() -> None:
    det = create_detector("onnxruntime", MODEL_640, 0.25)
    out = det.infer(cv2.imread(str(SAMPLES / "bus.jpg")))
    assert len(out.detections) == len(BUS_REFERENCE)
    for d, (name, conf, box) in zip(out.detections, BUS_REFERENCE, strict=True):
        assert d.class_name == name
        assert d.confidence == pytest.approx(conf, abs=0.002)
        assert (d.x1, d.y1, d.x2, d.y2) == pytest.approx(box, abs=0.5)


@needs_model
@needs_samples
def test_class_filter_and_threshold() -> None:
    image = cv2.imread(str(SAMPLES / "bus.jpg"))
    only_bus = create_detector("onnxruntime", MODEL_640, 0.25, classes=["bus"]).infer(image)
    assert [d.class_name for d in only_bus.detections] == ["bus"]
    strict = create_detector("onnxruntime", MODEL_640, 0.9).infer(image)
    assert all(d.confidence >= 0.9 for d in strict.detections)
    with pytest.raises(ModelError, match="unknown class name"):
        create_detector("onnxruntime", MODEL_640, 0.25, classes=["unicorn"])
