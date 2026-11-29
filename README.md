# edge-object-detector

Real-time object detection with **YOLO26** on a PC or a **Raspberry Pi 4**. Detections are
published as structured JSON over **MQTT**, so any consumer, for example the optional
Node-RED dashboard, can use them on the same machine or another one.

Inspired by [tiny_yolov2_onnx_cam](https://github.com/tsutof/tiny_yolov2_onnx_cam), rewritten
from scratch. See [docs/architecture.md](docs/architecture.md) for diagrams of the system and
[plan.md](plan.md) for the decisions and milestones.

> **Status: M0–M3 and M6 done.** Detection from a webcam, video file, image folder or stream,
> with an optional preview window, a benchmark command, MQTT publishing, a Docker deployment,
> and a Node-RED dashboard. Raspberry Pi 4 validation (M4) is next.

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

## 4. Publish over MQTT

MQTT is off by default. Turn it on in `config.yaml` (`mqtt:` section) or with environment
variables. The broker can be anywhere: this machine, a container, a Raspberry Pi or a server.

```bash
# 1. A broker for testing (Docker, anonymous access, port 1883):
docker run -d --rm --name mosquitto -p 1883:1883 eclipse-mosquitto:2 mosquitto -c /mosquitto-no-auth.conf

# 2. Watch everything the detector publishes:
docker exec mosquitto mosquitto_sub -t 'edgedet/#' -v

# 3. In another terminal, run the detector with MQTT on:
EDGEDET_MQTT__ENABLED=true EDGEDET_MQTT__HOST=localhost EDGEDET_MQTT__DEVICE_ID=my-pc \
    uv run edgedet run --source .cache/samples/sample-720p.avi
```

You get one `edgedet/my-pc/detections` message per frame (also for frames with nothing
detected), a retained `edgedet/my-pc/status` (`online` / `offline`), and `edgedet/my-pc/stats`
every 10 s. Topics and every field are documented in [docs/mqtt-schema.md](docs/mqtt-schema.md).
For a graphical view, [MQTT Explorer](https://mqtt-explorer.com/) shows the topics as a live
tree.

If the broker goes away, the detector keeps running, drops (and counts) messages, and
reconnects by itself. Set `jsonl_path` to also write every detection message to a file.

## 5. Measure performance

```bash
uv run edgedet bench --source .cache/samples/sample-720p.avi --model models/yolo26n-320.onnx
```

Runs 200 frames (`--frames`) after 10 warm-up inferences (`--warmup`), with no preview,
prints a table and writes a JSON report to `bench-results/`. Video files and image folders
are looped, so any clip works. Results so far: [docs/performance.md](docs/performance.md).

## 6. Run in Docker

```bash
cd deploy/detector
cp .env.example .env        # set the broker address, device id, camera, model
docker compose build
docker compose up -d
docker compose logs -f
docker compose down
```

The container runs the detector headless with MQTT on, as a non-root user, with the camera
passed in and the models mounted read-only. It assumes nothing about where the broker runs.
Details, video-file mode and benchmarking in a container: [docs/deployment.md](docs/deployment.md).
Problems: [docs/troubleshooting.md](docs/troubleshooting.md).

## 7. Dashboard (Node-RED)

```bash
cd deploy/broker  && docker compose up -d            # MQTT broker (Mosquitto), port 1883
cd ../nodered     && docker compose up -d --build    # Node-RED with the dashboard
```

Then run a detector with MQTT on (section 4 or 6) and open
**http://localhost:1880/dashboard**: status (online, no frames, offline), people and objects
in view, frame rate and inference time, a 10-minute chart, the latest detections, and every
detector that publishes to the broker. Broker and Node-RED can each run on any machine; set
`MQTT_HOST` in `deploy/nodered/.env` to the broker's address. Details, other machines,
passwords and editing the flow: [docs/dashboard.md](docs/dashboard.md).

## 8. Develop

```bash
uv run pytest             # tests; those needing the model, samples or Node.js skip without them
EDGEDET_TEST_BROKER=localhost:1883 uv run pytest tests/test_mqtt_broker.py   # against a real broker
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
  sinks/          MQTT publisher, message formats, JSON Lines file, preview window, log output
tools/            export_model.py, make_sample_video.py (PC only)
docker/           Dockerfile (amd64 + arm64, no PyTorch, non-root)
deploy/detector/  Compose files for the detector container (+ camera overlay, .env.example)
deploy/broker/    Compose file + mosquitto.conf for an MQTT broker
deploy/nodered/   Compose file, Dockerfile and settings for Node-RED with Dashboard 2.0
flows/            the Node-RED flow (detections-dashboard.json)
docs/             architecture, dashboard, deployment, MQTT schema, performance, troubleshooting
tests/            no camera, display or edge device needed
models/           exported model files (not committed)
```

## Developer notes

### Model export: what `tools/export_model.py` is, and when to use it

**The problem.** YOLO26 is published as a PyTorch checkpoint (`yolo26n.pt`). Running a `.pt`
file needs PyTorch and the Ultralytics library: several hundred MB of dependencies, slow to
import, and awkward on a Raspberry Pi. They are also tied to one vendor's code and license.

**The solution: export once, run many times.** `tools/export_model.py` converts the
checkpoint into a self-contained **ONNX** file (`models/yolo26n-640.onnx`). ONNX is an open
model format. The detector runs it with **ONNX Runtime**, a small inference engine with
wheels for x86 and ARM, so the runtime image needs neither PyTorch nor Ultralytics.

```
 PC (once, heavy tools)                               every detector machine (light)
 ───────────────────────────────────────              ──────────────────────────────
 yolo26n.pt ──▶ export_model.py ──▶ yolo26n-640.onnx ──copy──▶ models/ ──▶ edgedet run
               (PyTorch + Ultralytics,                          (ONNX Runtime + OpenCV)
                pinned version, .venv-export)
```

**What the script does:**
1. Downloads the pretrained weights (first time only, into `.cache/weights/`).
2. Exports to ONNX with a **fixed input size** (`--imgsz`, e.g. 640 and 320) and
   **`nms=False`**, which selects YOLO26's NMS-free head. The model then outputs final boxes
   directly, `(1, 300, 6)` = `[x1, y1, x2, y2, confidence, class_id]`, and our code needs no
   duplicate-removal step (NMS).
3. **Verifies** each file with ONNX Runtime: input shape, output shape, the `end2end` flag and
   the 80 class names stored in the file's metadata. A bad export fails here, not on the device.

**When to run it** (on a PC, never on the detector machine):
- on a fresh setup, to create the model files;
- to try another model size (`--model yolo26s`) or input size (`--imgsz 416`);
- after deliberately upgrading Ultralytics (update the pin in
  `tools/requirements-export.txt`, re-export, re-run the tests);
- later, to export a **custom-trained** model (same script, your own `.pt` file).

**Why a separate environment (`.venv-export`).** Export dependencies (PyTorch, Ultralytics)
never enter the runtime environment or the Docker image, which keeps the detector small and
fast to install. Ultralytics is **pinned** because export arguments and output layouts change
between releases; `nms=False` was checked against 8.4.220.

**Things to keep in mind when reusing this pattern (e.g. at work):**
- **The output is runtime-specific.** ONNX with `nms=False` suits ONNX Runtime, OpenVINO and
  TensorRT. NCNN can't use the NMS-free head, so its export needs host-side NMS. A Jetson would
  build a TensorRT engine from the ONNX file *on the Jetson itself*, because engines are tied to
  the GPU and TensorRT version.
- **Treat exported models as build artifacts.** Keep them out of git, and record which
  checkpoint and tool version produced them (the ONNX metadata already stores the Ultralytics
  version and export date).
- **Licensing.** YOLO26 weights and Ultralytics are AGPL-3.0. Exported files are still covered.
  A closed-source product needs an Ultralytics Enterprise license (or a model with a permissive
  license).
- **Test against the reference.** `tests/test_onnxruntime_backend.py` compares our results with
  Ultralytics' own predictions on a sample image. That test is what proves the export and our
  pre/post-processing are correct.

## License

AGPL-3.0, see [LICENSE](LICENSE). The YOLO26 models and the Ultralytics export tooling are
also AGPL-3.0; using them in a closed-source product requires an Ultralytics Enterprise
license.
