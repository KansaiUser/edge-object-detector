"""ONNX Runtime backend for YOLO26 models exported with the NMS-free head (``nms=False``)."""

from __future__ import annotations

import ast
import logging
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import onnxruntime as ort

from edgedet.inference.base import (
    BackendInfo,
    Detector,
    InferenceOutput,
    ModelError,
    resolve_class_filter,
)
from edgedet.inference.end2end import decode_end2end
from edgedet.inference.geometry import letterbox

__all__ = ["OnnxRuntimeDetector"]

log = logging.getLogger(__name__)

EXPORT_HINT = "export it on a PC with tools/export_model.py (see models/README.md)"


class OnnxRuntimeDetector(Detector):
    def __init__(
        self,
        model_path: Path,
        confidence: float,
        classes: Sequence[str] = (),
        threads: int | None = None,
    ) -> None:
        if not model_path.is_file():
            raise ModelError(f"model file not found: {model_path}; {EXPORT_HINT}")

        options = ort.SessionOptions()
        if threads:
            options.intra_op_num_threads = threads
        options.log_severity_level = 3  # errors only; ORT warnings are noisy and not actionable
        try:
            self._session = ort.InferenceSession(
                str(model_path), options, providers=["CPUExecutionProvider"]
            )
        except Exception as exc:  # ORT raises several unrelated exception types
            raise ModelError(f"cannot load model {model_path}: {exc}") from None

        inputs, outputs = self._session.get_inputs(), self._session.get_outputs()
        if len(inputs) != 1 or len(outputs) != 1:
            raise ModelError(
                f"{model_path.name}: expected 1 input and 1 output, "
                f"got {len(inputs)} and {len(outputs)}"
            )
        in_shape, out_shape = inputs[0].shape, outputs[0].shape
        if (
            len(in_shape) != 4
            or in_shape[1] != 3
            or not all(isinstance(d, int) for d in in_shape[2:])
        ):
            raise ModelError(
                f"{model_path.name}: unsupported input shape {in_shape}; "
                "expected a fixed [1, 3, H, W] input"
            )
        if len(out_shape) != 3 or out_shape[2] != 6:
            raise ModelError(
                f"{model_path.name}: output shape {out_shape} is not the NMS-free layout "
                f"[1, N, 6]. The model was probably exported without nms=False; {EXPORT_HINT}"
            )

        self._input_name = inputs[0].name
        self._output_name = outputs[0].name
        self._height, self._width = int(in_shape[2]), int(in_shape[3])
        self._confidence = confidence

        metadata = self._session.get_modelmeta().custom_metadata_map
        class_names = _parse_class_names(metadata.get("names"))
        if not class_names:
            log.warning("%s has no class names in its metadata; using ids", model_path.name)
        self._class_filter = resolve_class_filter(class_names, classes)

        self.info = BackendInfo(
            backend="onnxruntime",
            runtime_version=ort.__version__,
            model_name=model_path.stem,
            input_width=self._width,
            input_height=self._height,
            class_names=class_names,
        )
        log.info(
            "model %s loaded: input %dx%d, %d classes, onnxruntime %s, %s threads",
            model_path.name,
            self._width,
            self._height,
            len(class_names),
            ort.__version__,
            threads or "default",
        )

    def infer(self, image: np.ndarray) -> InferenceOutput:
        t0 = time.perf_counter()
        padded, lb_info = letterbox(image, self._width, self._height)
        # BGR HWC uint8 -> RGB NCHW float32 in [0, 1]
        blob = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1)[np.newaxis])
        blob = blob.astype(np.float32) / 255.0
        t1 = time.perf_counter()
        rows = self._session.run([self._output_name], {self._input_name: blob})[0][0]
        t2 = time.perf_counter()
        height, width = image.shape[:2]
        detections = decode_end2end(
            rows,
            lb_info,
            width,
            height,
            self._confidence,
            self._class_filter,
            self.info.class_names,
        )
        t3 = time.perf_counter()
        return InferenceOutput(
            detections=detections,
            preprocess_ms=(t1 - t0) * 1000,
            inference_ms=(t2 - t1) * 1000,
            postprocess_ms=(t3 - t2) * 1000,
        )


def _parse_class_names(raw: str | None) -> tuple[str, ...]:
    """Ultralytics stores names as the repr of a dict, e.g. "{0: 'person', 1: 'bicycle'}"."""
    if not raw:
        return ()
    try:
        names = ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        return ()
    if isinstance(names, dict):
        return tuple(str(names[i]) for i in sorted(names))
    if isinstance(names, list | tuple):
        return tuple(str(n) for n in names)
    return ()
