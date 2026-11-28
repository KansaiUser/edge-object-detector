"""Export YOLO26 models to ONNX with the NMS-free (end-to-end) head, then verify the result.

Runs on a PC inside the export environment (see tools/requirements-export.txt), never on
the detector itself. Example:

    .venv-export/bin/python tools/export_model.py --model yolo26n --imgsz 640 320

produces models/yolo26n-640.onnx and models/yolo26n-320.onnx. Each file is checked with
ONNX Runtime: the output must be (1, 300, 6) = [x1, y1, x2, y2, confidence, class_id] and
the metadata must contain the class names.

The pretrained weights are downloaded by Ultralytics on first use into --weights-dir.
YOLO26 code and weights are AGPL-3.0 (https://ultralytics.com/license).
"""

from __future__ import annotations

import argparse
import ast
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
EXPECTED_OUTPUT = (1, 300, 6)


def export_one(model_name: str, imgsz: int, weights_dir: Path, out_dir: Path) -> Path:
    from ultralytics import YOLO

    weights_dir.mkdir(parents=True, exist_ok=True)
    weights = weights_dir / f"{model_name}.pt"
    # Ultralytics downloads "<name>.pt" into the current directory if the path doesn't exist.
    model = YOLO(str(weights) if weights.exists() else f"{model_name}.pt")
    downloaded = Path(f"{model_name}.pt")
    if not weights.exists() and downloaded.exists():
        shutil.move(str(downloaded), weights)
        model = YOLO(str(weights))

    exported = Path(
        model.export(format="onnx", imgsz=imgsz, nms=False, dynamic=False, simplify=True)
    )
    target = out_dir / f"{model_name}-{imgsz}.onnx"
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.move(str(exported), target)
    return target


def verify(path: Path, imgsz: int) -> str:
    """Check output shape, end2end flag and class names; return a one-line summary."""
    import numpy as np
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    meta = session.get_modelmeta().custom_metadata_map
    errors = []

    inp = session.get_inputs()[0]
    if list(inp.shape) != [1, 3, imgsz, imgsz]:
        errors.append(f"input shape {inp.shape}, expected [1, 3, {imgsz}, {imgsz}]")

    dummy = np.zeros((1, 3, imgsz, imgsz), dtype=np.float32)
    output = session.run(None, {inp.name: dummy})[0]
    if output.shape != EXPECTED_OUTPUT:
        errors.append(f"output shape {output.shape}, expected {EXPECTED_OUTPUT}")

    if meta.get("end2end") != "True":
        errors.append(f"metadata end2end={meta.get('end2end')!r}, expected 'True'")

    try:
        names = ast.literal_eval(meta["names"])
    except (KeyError, ValueError, SyntaxError):
        names = None
        errors.append("metadata 'names' missing or unreadable")

    if errors:
        raise RuntimeError(f"{path.name}: " + "; ".join(errors))
    return (
        f"{path.name}: input {inp.shape}, output {output.shape}, {len(names)} classes, "
        f"ultralytics {meta.get('version')}, {path.stat().st_size / 1e6:.1f} MB"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="yolo26n", help="model name, e.g. yolo26n, yolo26s")
    parser.add_argument("--imgsz", type=int, nargs="+", default=[640, 320], help="input sizes")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "models")
    parser.add_argument("--weights-dir", type=Path, default=REPO_ROOT / ".cache" / "weights")
    args = parser.parse_args()

    for size in args.imgsz:
        if size % 32:
            parser.error(f"--imgsz {size} is not a multiple of 32")

    for size in args.imgsz:
        path = export_one(args.model, size, args.weights_dir, args.out_dir)
        print(f"OK  {verify(path, size)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
