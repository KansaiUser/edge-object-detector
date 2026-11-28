# edge-object-detector

Real-time object detection with **YOLO26** on a PC or a **Raspberry Pi 4**. Detections are
published as structured JSON over **MQTT**, so any consumer (for example the optional Node-RED
dashboard) can use them, on the same machine or another one.

Inspired by [tiny_yolov2_onnx_cam](https://github.com/tsutof/tiny_yolov2_onnx_cam), rewritten
from scratch.

> **Status: M0 (repository skeleton).** The detector itself is not implemented yet.
> See [plan.md](plan.md) for the architecture, decisions and milestones.

## Development setup

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync                    # create .venv and install the package with dev tools
uv run pytest              # run the tests
uv run ruff check .        # lint
uv run ruff format --check .
uv run edgedet --version
```

## Layout

```
src/edgedet/
  sources/     frame sources: camera, video file, image folder, stream
  inference/   inference backends behind a common Detector interface
  sinks/       MQTT publisher, local preview, logging
tests/         tests that need no camera or edge device
models/        exported model files (not committed)
```

## License

AGPL-3.0, see [LICENSE](LICENSE). The YOLO26 models and the Ultralytics export tooling are
also AGPL-3.0; using them in a closed-source product requires an Ultralytics Enterprise
license.
