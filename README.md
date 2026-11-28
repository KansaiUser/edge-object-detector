# edge-object-detector

Real-time object detection with **YOLO26** on a PC or a **Raspberry Pi 4**. Detections will be
published as structured JSON over **MQTT** (milestone M2), so any consumer, for example the
optional Node-RED dashboard, can use them on the same machine or another one.

Inspired by [tiny_yolov2_onnx_cam](https://github.com/tsutof/tiny_yolov2_onnx_cam), rewritten
from scratch. See [plan.md](plan.md) for the architecture, decisions and milestones.

> **Status: M1 done.** Detection from a webcam, video file, image folder or stream, with an
> optional preview window and a benchmark command. No MQTT and no Docker yet.

## 1. Install (PC, for development)

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --extra onnx --extra preview     # ONNX Runtime + OpenCV with GUI (for --preview)
```

OpenCV comes in two packages that must not be installed together. Use the `preview` extra
on a desktop and the `headless` extra on servers, containers and the Raspberry Pi.

## 2. Get a model

Models are exported once, on a PC, in a separate environment (PyTorch + Ultralytics are only
needed for exporting, never for running the detector):

```bash
uv venv .venv-export --python 3.12
uv pip install --python .venv-export torch torchvision --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv-export -r tools/requirements-export.txt
.venv-export/bin/python tools/export_model.py --model yolo26n --imgsz 640 320
```

This writes `models/yolo26n-640.onnx` and `models/yolo26n-320.onnx` and checks that each has
the NMS-free output `(1, 300, 6)` and the class names. Copy these files to every machine
that runs the detector.

**Sample media** (optional, for testing without a camera):

```bash
mkdir -p .cache/samples
cp .venv-export/lib/python3.*/site-packages/ultralytics/assets/*.jpg .cache/samples/
uv run python tools/make_sample_video.py .cache/samples/bus.jpg .cache/samples/zidane.jpg \
    --output .cache/samples/sample-720p.avi
```

## 3. Run

```bash
uv run edgedet run --preview                                  # webcam 0 with a preview window
uv run edgedet run --source /dev/video2 --preview             # another camera
uv run edgedet run --source .cache/samples/sample-720p.avi --preview
uv run edgedet run --source .cache/samples                    # a folder of images, headless
uv run edgedet run --config config.yaml --log-level debug     # DEBUG logs every detection
```

Press **ESC** or **q**, or close the window, to quit the preview; **Ctrl+C** stops a headless
run. All settings are described in [config.example.yaml](config.example.yaml); copy it to
`config.yaml` (git-ignored) to make your own.

Every 10 s (`stats_interval_s`) the detector logs a line like:

```
stats: 11.8 fps | ms p50/p95: inference 68.8/89.8, pre 7.2/10.2, post 0.3/0.5, total 82.3/105.0 | frames 300, dropped 0
```

## 4. Measure performance

```bash
uv run edgedet bench --source .cache/samples/sample-720p.avi --model models/yolo26n-320.onnx
```

Runs 200 frames (`--frames`) after 10 warm-up inferences (`--warmup`), with no preview,
prints a table and writes a JSON report to `bench-results/`. Video files and image folders
are looped, so any clip works. Results so far: [docs/performance.md](docs/performance.md).

## 5. Develop

```bash
uv run pytest             # tests; those needing the exported model or samples skip without them
uv run ruff check .       # lint
uv run ruff format .      # format
```

## Layout

```
src/edgedet/
  cli.py          edgedet run / bench
  config.py       settings: YAML < environment < command line
  app.py          the pipeline: source -> detector -> sinks
  bench.py        benchmark report
  metrics.py      rolling timing statistics
  results.py      FrameResult, the per-frame result given to sinks
  sources/        camera / stream (threaded, newest frame only), video file, image folder
  inference/      Detector interface, ONNX Runtime backend, shared letterbox and decoding
  sinks/          preview window, drawing, log output
tools/            export_model.py, make_sample_video.py (PC only)
tests/            no camera, display or edge device needed
models/           exported model files (not committed)
```

## License

AGPL-3.0, see [LICENSE](LICENSE). The YOLO26 models and the Ultralytics export tooling are
also AGPL-3.0; using them in a closed-source product requires an Ultralytics Enterprise
license.
