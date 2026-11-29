# edge-object-detector: Implementation Plan

**Status:** M0 to M3 and M6 done (M6 moved ahead of M4, see §9.1). Decisions are recorded in §11; differences between this plan and the code are in §12. The next step is milestone M4 (Raspberry Pi 4).

This project is a real-time object detector built on YOLO26. It runs on a PC and on a Raspberry Pi 4, and publishes its detections over MQTT. An optional Node-RED dashboard can run on any machine.

It is inspired by [`tiny_yolov2_onnx_cam`](https://github.com/KansaiUser/tiny_yolov2_onnx_cam), but it is a separate repository with no copied code. The requirements are in `task.md` of the reference repository.

Statements marked **(estimate)** are not yet verified and must be measured.

---

## 1. What we keep from `tiny_yolov2_onnx_cam`, and what we fix

**Kept:**
- **The progression from simple to complete:** a standalone app, then a container, then an MQTT sensor, then a multi-service demo.
- **The detector is a sensor.** It publishes lightweight metadata, and images stay on the device.
- **Single-purpose services.** Mosquitto and Node-RED are stock images, configured rather than programmed.
- **The model is converted once and cached**, never rebuilt at every start.
- **The video window can be turned off** for headless operation.

**Fixed:**

| Problem in the reference repo | Fix in this project |
|---|---|
| One CSV message per detection; no message for empty frames | One JSON message per frame, including frames with zero detections |
| Crashes if the broker is down at startup; never reconnects | Asynchronous connection, automatic reconnect, status topic with Last Will |
| `network_mode: host` everywhere; broker hard-coded to `localhost` | Default bridge networking; broker host comes from configuration |
| TensorRT engine rebuilt on every container start | Exported model files on a mounted volume |
| Frame size assumed from CLI arguments | Actual frame size measured on every frame |
| Camera read failure makes the loop spin silently | Retries with backoff, then exits with a clear error |
| MQTT script is a copy of the main script; the model-specific code is mixed with everything else | Separate modules for sources, inference backends and sinks |
| Person counter is cumulative and never resets | Dashboard shows objects in view *now* |

## 2. YOLO26: verified facts

| Topic | Finding | Status |
|---|---|---|
| Availability | `yolo26n/s/m/l/x.pt`, pretrained on COCO (80 classes), in the `ultralytics` package | Verified |
| End-to-end output | `export(..., nms=False)` gives output `(N, 300, 6)` = `[x1, y1, x2, y2, conf, class_id]`. The default export gives `(N, 84, 8400)`, which needs NMS on the host | Verified |
| End-to-end format support | ONNX, OpenVINO, TensorRT, CoreML and others. **NCNN is not supported**: it falls back to the one-to-many head, so NMS is still needed | Verified |
| Export argument name | English docs use `nms=False`; some translated pages say `end2end`. **Check against the pinned Ultralytics version** | Docs inconsistent |
| Pi 5 benchmarks, YOLO26n at 640 px (FP32, inference only, pre/post-processing excluded) | NCNN 67 ms · MNN 92 ms · OpenVINO 105 ms · LiteRT 123 ms · **ONNX 126 ms** · PyTorch 299 ms | Verified (Ultralytics 8.4.x) |
| Same, YOLO26s | NCNN 173 ms · ONNX 356 ms | Verified |
| Raspberry Pi 4 | Ultralytics says it was tested on Pi 4 and Pi 5 (Bookworm), but **all benchmarks are Pi 5 only** | Verified |
| Pi 4 speed | Cortex-A72 at 1.8 GHz, about 2–3× slower than Pi 5. YOLO26n at 640 px: about 150–250 ms with NCNN, 250–400 ms with ONNX Runtime. About 3–4× faster at 320 px | **Estimate. Must be measured.** |
| Thermal throttling | A Pi 5 study saw throttling within minutes without active cooling. The Pi 4 will need cooling too | Verified (Pi 5) |
| License | The Ultralytics code **and the YOLO26 weights are AGPL-3.0**. Closed-source use requires an Enterprise license | Verified |

## 3. Runtime and model

| Option | Pi 4 speed | Post-processing in our code | Runtime dependencies on the Pi | Role |
|---|---|---|---|---|
| **ONNX Runtime + `nms=False`** | Medium | Trivial: filter by score, rescale | `onnxruntime`, `numpy`, `opencv` | **First backend** |
| NCNN | Fastest (about 2× ONNX) | Decode + NMS of 8400 candidates | `ncnn` pip wheel (aarch64 availability **to verify**) | **Second backend (M7), only if needed** |
| Ultralytics `YOLO()` at run time | Depends on format | None | PyTorch + Ultralytics (large, slow import, ties the app to one library) | **Export only**, never at run time |
| OpenVINO, MNN | Between NCNN and ONNX | Varies | Less common on the Pi | Possible later |

- **Model:** YOLO26n, exported at **640 px and 320 px**. The default size is chosen after measuring on the Pi 4. YOLO26s is likely too slow on a Pi 4 **(estimate)**.
- **Export runs on the PC, not the Pi.** `tools/export_model.py` uses a pinned Ultralytics version with its own requirements file. It produces files like `yolo26n-640.onnx`, which are copied into the `models/` volume.
- The runtime image never contains PyTorch or Ultralytics, and nothing is downloaded at container start.
- **Class names** are read from the model's embedded metadata (Ultralytics ONNX export includes `names`; **to verify** in M1).

## 4. Architecture

```
FrameSource ──Frame──▶ Detector (backend) ──DetectionResult──▶ Pipeline ──▶ Sinks
 camera / video /       onnxruntime | ncnn | (future: tensorrt)   timing,     ├─ MqttSink
 image folder / URL                                               metrics     ├─ PreviewSink (optional, native runs)
                                                                              └─ LogSink / JsonlSink
```

### 4.1 Separation between inference and MQTT

- **Backends** return plain data (`DetectionResult`). They never import `paho` or call `cv2.imshow`.
- **Sinks** only see results and know nothing about backends.
- **MQTT is one sink among several.** Turning it off means simply not registering it.
- **At run time,** paho's network loop runs in its own thread, and QoS 0 publishing never blocks. A slow or missing broker never slows inference down.

### 4.2 The backend interface

```python
@dataclass(frozen=True)
class Detection:
    class_id: int
    class_name: str
    confidence: float
    x1: float; y1: float; x2: float; y2: float   # pixels in the ORIGINAL frame

class Detector(Protocol):
    info: BackendInfo           # backend name, model name, input size, class names
    def infer(self, frame: np.ndarray) -> list[Detection]: ...
    def close(self) -> None: ...
```

- **Specific to each backend:** model loading, preprocessing layout (letterbox, normalization, NCHW vs. NCNN Mat), the inference call, and decoding of the raw output.
- **Common to all backends:**
  - letterbox maths and rescaling coordinates back to the frame (`inference/geometry.py`)
  - NMS in NumPy, for backends that need it (`inference/nms.py`)
  - label handling and the `Detection` type
- **Registry:** `backend: onnxruntime` in the config selects the backend. Each backend imports its runtime only when chosen, so a missing `ncnn` package never breaks the ONNX path.
- **A future TensorRT/Jetson backend** means one new module plus a Jetson-specific Dockerfile. Camera, sinks, MQTT, configuration and Compose files stay unchanged.
- **Tests without hardware:** a `FakeDetector` returns scripted results, and a contract test suite runs against every installed backend.

### 4.3 Frame sources

One `FrameSource` interface. Each frame carries `frame_id`, a timestamp, the image, and its **actual** width and height.

| Source | Details |
|---|---|
| `camera` | V4L2 index or device path. Format (default MJPG), resolution and FPS are configurable |
| `video` | File. Either at the file's real speed, or as fast as possible processing every frame, for repeatable benchmarks |
| `images` | Folder of images |
| `stream` | Any URL OpenCV can open. Also the planned route to a CSI camera |

- **Live cameras are read in a background thread that keeps only the newest frame.** At about 3 fps of inference, OpenCV's buffer would otherwise fill with old frames and latency would keep growing.
- **Read failures** are counted and retried with backoff. After N consecutive failures the program exits with a clear error.
- **CSI camera (deferred to M8):** Picamera2/libcamera inside Docker needs host libraries, `/dev/media*` devices and udev access, which is fragile. Planned route: run `rpicam-vid --listen -o tcp://0.0.0.0:8888` on the host and use `source: stream` in the container. To be tested.

### 4.4 Configuration

Settings come from three places, in this order of priority:
1. **YAML file** (`config.yaml`)
2. **Environment variables** (`EDGEDET_MQTT__HOST=…`), for Docker
3. **A few command-line flags:** `--config`, `--source`, `--preview/--no-preview`, `--log-level`

Validation uses **pydantic-settings**, so configuration errors are reported as clear messages.

Main settings: source, model path, backend, confidence threshold, class filter (e.g. `[person, car]`), preview, MQTT block (enabled, host, port, username, password, topic prefix, device ID), stats interval.

### 4.5 Preview

The preview window (boxes, labels, confidence, FPS) is for **native runs only**. The container image uses `opencv-python-headless` and doesn't support X11. The `preview` extra in `pyproject.toml` installs `opencv-python` for local development.

### 4.6 Performance measurement

- **Per-stage timing:** capture wait, preprocessing, inference, postprocessing, publishing, and the whole loop.
- **Every N seconds:** p50 and p95 latency and FPS are logged and published on the stats topic. On a Raspberry Pi, CPU temperature and throttle state are included (sysfs / `vcgencmd get_throttled`).
- **`bench` command:** runs a fixed video file through the pipeline for N frames and writes a JSON summary. This gives comparable numbers across PC/Pi, models, input sizes and backends.

### 4.7 Error handling and logging

| Situation | Behaviour |
|---|---|
| Camera unavailable / failed to open | Clear error naming the device; exit code ≠ 0 |
| Camera read failures | Retry with backoff; exit after N consecutive failures |
| Model file missing | Error with the expected path and a pointer to `tools/export_model.py` |
| Unsupported model or backend | Error listing the available backends and why one is unavailable (e.g. missing package) |
| MQTT broker unavailable or lost | Keep running, reconnect with backoff, rate-limited warnings (see §5) |
| Configuration errors | pydantic validation message naming the field; exit before opening the camera |
| Shutdown (SIGINT/SIGTERM) | Stop the loop, publish `offline` status, disconnect, release the camera |

## 5. MQTT design

### 5.1 Topics

`<prefix>` defaults to `edgedet`. `<device_id>` is configurable and defaults to the hostname.

| Topic | When | QoS / retained | Content |
|---|---|---|---|
| `edgedet/<device_id>/detections` | Every processed frame, **including frames with zero detections** | 0 / no | Detection message (§5.2) |
| `edgedet/<device_id>/status` | On connect and on clean shutdown, plus a **Last Will** registered at connect | 1 / **retained** | `{"state": "online" \| "offline", "since": …, "model": …, "backend": …}` |
| `edgedet/<device_id>/stats` | Every 10 s (configurable) | 0 / no | FPS, latency p50/p95, dropped frames, dropped messages, temperature |

The Last Will means the broker itself announces `offline` if the detector dies without a clean shutdown.

### 5.2 Detection message, schema v1

```json
{
  "schema": "edgedet.detections/1",
  "device_id": "rpi4-desk",
  "frame_id": 1234,
  "timestamp": "2026-11-28T10:15:30.123Z",
  "frame": {"width": 1280, "height": 720},
  "model": {"name": "yolo26n", "backend": "onnxruntime", "input_size": 640},
  "inference_ms": 310.2,
  "count": 2,
  "counts": {"person": 2},
  "detections": [
    {"class_id": 0, "class_name": "person", "confidence": 0.87,
     "bbox": {"x1": 82, "y1": 103, "x2": 547, "y2": 480}}
  ]
}
```

- Boxes are in pixels of the original frame. Subscribers can normalize them using `frame`.
- `counts` makes simple dashboards trivial.
- The schema is documented in `docs/mqtt-schema.md`. Incompatible changes bump the version in `schema`.
- No images or video are ever sent over MQTT.

### 5.3 Connection failures

- The client uses `connect_async` and paho's automatic reconnect with exponential backoff (1 → 30 s). If the broker is down at startup, the detector keeps running and says so in the logs.
- While disconnected, detection messages are **dropped, not queued**: old detections have no value later. A dropped-message counter is reported on the stats topic, and the warning is logged at most once every 30 s.
- Unrecoverable errors (unknown host, rejected credentials) are logged as errors. An optional `mqtt.required: true` makes them fatal.

## 6. Deployment and networking

- **Default bridge networking, not host networking.** The detector only makes outgoing connections to `MQTT_HOST:1883`. On one machine, Compose service names work (`mosquitto`); across machines, an IP address or hostname is used.
- **Camera access:** `devices: [/dev/video0]` and `group_add: [video]`. The container runs as a non-root user.
- **Preview:** not available in the container (decision 5).

### 6.1 Compose layout

One small Compose file per component, plus one that combines them:

```
deploy/detector/compose.yaml    # detector only; MQTT_HOST etc. via .env
deploy/broker/compose.yaml      # Mosquitto + mosquitto.conf (listener 1883, optional password file)
deploy/nodered/compose.yaml     # Node-RED + dashboard; broker address via env
deploy/all-in-one/compose.yaml  # `include:` of the three above, sharing one network
```

### 6.2 Deployment scenarios

| Scenario | Raspberry Pi runs | PC runs |
|---|---|---|
| Everything on one machine | — | `all-in-one` |
| Pi detects, PC shows the dashboard | detector + broker | nodered (`MQTT_HOST=<pi-ip>`) |
| Pi only detects | detector (`MQTT_HOST=<pc-ip>`) | broker + nodered |

- **Mosquitto 2** only accepts local connections unless configured otherwise. The provided `mosquitto.conf` declares a listener on `0.0.0.0:1883`, allows anonymous access in demo mode, and supports an optional password file.
- **Persistence:** `models/` and `config.yaml` are mounted from the host. All services use `restart: unless-stopped`.
- **Image:** one Dockerfile based on `python:3.11-slim-bookworm`, built for `linux/amd64` and `linux/arm64` (built directly on the Pi, or with buildx).
- **Target OS:** Raspberry Pi OS **Bookworm, 64-bit** (assumed; decision 4).
- **Operation:** `make build / up / down / logs / bench`, or the equivalent plain `docker compose` commands documented in the README, plus `docs/troubleshooting.md` (camera permissions, broker unreachable, throttling).

## 7. Node-RED (optional consumer)

- Importable `flows/detections-dashboard.json`. The broker host and port come from **environment variables**, so the same flow works on any machine.
- **Dashboard contents:**
  - detector online/offline (from the retained status topic)
  - objects in view now (from `counts` in the latest frame)
  - current person count
  - FPS and latency (from the stats topic)
  - table of the latest detections
  - "stale" warning if no frame has arrived for 5 s
- **Dashboard package:** FlowFuse Dashboard 2.0 (`@flowfuse/node-red-dashboard`). The old `node-red-dashboard` used by the reference repo is deprecated (**to verify** before M6).
- The detector never depends on Node-RED being installed or running.

## 8. Repository structure

```
edge-object-detector/
├── LICENSE                     # AGPL-3.0
├── README.md
├── plan.md                     # this file
├── pyproject.toml              # dependency groups: core, onnx, ncnn, preview, dev
├── config.example.yaml
├── src/edgedet/
│   ├── __main__.py  cli.py  config.py  app.py (pipeline)  metrics.py  logging.py
│   ├── sources/     base.py  opencv_source.py  image_folder.py  threaded.py
│   ├── inference/   base.py (Detector, Detection, registry)  geometry.py  nms.py
│   │                onnxruntime_backend.py  ncnn_backend.py (M7)
│   └── sinks/       base.py  mqtt.py  preview.py  log.py  messages.py (schema)
├── tools/
│   ├── export_model.py
│   └── requirements-export.txt # pinned ultralytics; PC only
├── models/                     # git-ignored; exported model files
├── docker/Dockerfile
├── deploy/{detector,broker,nodered,all-in-one}/
├── flows/detections-dashboard.json
├── docs/{architecture,mqtt-schema,deployment,raspberry-pi,performance,troubleshooting}.md
└── tests/
```

**Tests that run without a camera or edge device:**
- configuration loading and validation
- message formatting against the schema
- geometry (letterbox and rescaling) and NMS
- MQTT sink with a fake client (reconnect, dropped messages, Last Will)
- the pipeline with `FakeDetector` and video/image fixtures
- backend contract tests for each installed backend

## 9. Milestones

MQTT comes **before** Docker: it is pure Python and easy to test on the PC, so the first container is already the complete detector. The NCNN backend is a separate, conditional milestone.

| # | Milestone | Acceptance criteria / validation |
|---|---|---|
| **M0** | Repository skeleton | AGPL-3.0 `LICENSE`, `README.md`, `pyproject.toml`, `.gitignore`, package layout, lint (ruff) and test (pytest) setup passing on an empty test suite. Local only; no GitHub repository yet. |
| **M1** | Model export + PC prototype | `export_model.py` produces ONNX files at 640 and 320 px with `nms=False`; a test confirms output shape `(1, 300, 6)` and class-name metadata. The app runs from webcam, video file and image folder, with a native preview showing boxes, labels, confidence and FPS. `bench` writes a JSON report. Tests for config, geometry and pipeline (with `FakeDetector`) pass. |
| **M2** | MQTT sink + schema | One message per frame, including empty frames. Status topic with Last Will; stats topic. Checked with `mosquitto_sub`. Stopping/starting the broker during a run gives reconnect logs and no crash. `docs/mqtt-schema.md` and message tests. |
| **M3** | Docker on PC | Image builds. Detector container with webcam → external broker works; video-file mode works. Model loaded from the volume, nothing downloaded at start. Runs as non-root. Clear error if the camera is missing. |
| **M4** | Raspberry Pi 4 | arm64 image runs on Raspberry Pi OS Bookworm 64-bit. `bench` results for 640 and 320 px recorded in `docs/performance.md`, with temperature and throttle state. Headless USB webcam → broker runs for 1 h without growing latency. |
| **M5** | Broker deployment + split hosts | `deploy/broker` provided. All three scenarios of §6.2 tested. Optional password file documented. |
| **M6** | Node-RED | Flow imports cleanly. A dashboard on the PC shows live data from the Pi's broker; the offline state appears when the detector stops. |
| **M7** | NCNN backend *(only if M4 numbers justify it)* | Same contract tests as ONNX pass; detections roughly match ONNX on fixture images. Pi 4 bench comparison recorded. Selected by changing one config line. |
| **M8** | Documentation, cleanup, end-to-end check | README quick start for each scenario, troubleshooting guide, walkthrough on a fresh machine. Optional: CSI camera via `rpicam-vid` stream, documented. |

### 9.1 Change of plan (2026-11-29): M6 before M4

The table above is the original plan and is kept unchanged. This change was made later:

- **New order:** M0–M3, **M6**, M4, M5, M7, M8. Setting up the Raspberry Pi took longer than expected, and the Node-RED dashboard doesn't depend on it: Node-RED only reads the MQTT messages, which are the same whether the detector runs on the PC or on the Pi.
- **M6 brings part of M5 forward:** the dashboard needs a broker, so `deploy/broker` (Mosquitto, anonymous access, persistent retained messages) was added in M6. Still in M5: the optional password file, the `all-in-one` Compose file, and testing the three scenarios of §6.2 across two machines.
- **M6 acceptance criteria, adapted:** "a dashboard on the PC shows live data from the Pi's broker" becomes "a dashboard shows live data from a broker", tested on the PC with the detector running natively. The PC-to-Pi part is checked in M4/M5, without changes to the flow (only `MQTT_HOST`).
- **Not yet checked:** how the dashboard looks at the Pi's lower frame rate. It refreshes once a second whatever the frame rate, so no problem is expected.

## 10. Risks and unknowns

1. **Pi 4 speed is unknown** (about 2–6 fps at 320 px, **estimate**). Mitigation: 320 px input, NCNN in M7, measure before promising anything.
2. **Thermal throttling** lowers numbers during long runs. M4 requires active cooling and logs the throttle state.
3. **Ultralytics changes** (`nms` vs `end2end`, output layout). The export tool pins the version, and an M1 test checks the output shape.
4. **NCNN can't do end-to-end output**, so it needs host-side NMS. That code is already planned as shared.
5. **aarch64 wheel availability** for `onnxruntime` and `ncnn` with Python 3.11. Checked at the start of M1 and M4.
6. **USB webcams on the Pi:** YUYV at 720p is USB-bandwidth-limited, so the default capture format is MJPG.
7. **CSI camera in Docker** is fragile, hence the deferred stream approach.
8. **AGPL-3.0 obligations** apply if the project is ever used in a closed product.
9. **Pi 4 RAM size** is not yet known. The 1 GB model may be too small for the detector plus broker plus Docker.

## 11. Decisions

| # | Decision | Outcome |
|---|---|---|
| 1 | Repository name and location | `edge-object-detector`, created **locally** at `~/MyStudy/2026/edge-object-detector`, separate from the reference project. **No GitHub repository yet**; it will be published later. |
| 2 | License | AGPL-3.0 |
| 3 | Runtime | ONNX Runtime first; NCNN as conditional M7 |
| 4 | Pi OS and Python | OS not yet known; **assume Raspberry Pi OS Bookworm 64-bit**. Python 3.11 (`python:3.11-slim-bookworm`) |
| 5 | Preview | Native runs only; the container image is headless |
| 6 | Configuration | YAML + environment variables + minimal CLI, validated with pydantic-settings |
| 7 | Milestone order | MQTT before Docker; NCNN as conditional M7 |
| 8 | Who creates the repository | Created locally as in decision 1; publishing to GitHub happens later |

## 12. Implementation notes and deviations

### M1 (2026-11-28)

**Verified during M1** (these were open questions in §2 and §10):
- Ultralytics 8.4.220 uses **`nms=False`** for the NMS-free head; the exported ONNX file has output `(1, 300, 6)` and metadata with `names`, `imgsz` and `end2end: True`.
- In 8.4.220, NCNN export **switches the end-to-end head off** (confirmed in the exporter source), so an NCNN backend needs host-side NMS (§10 risk 4).
- onnxruntime 1.32 publishes **aarch64 wheels for Python 3.11** (manylinux_2_28; Bookworm's glibc 2.36 satisfies this). §10 risk 5 is resolved for ONNX Runtime; `ncnn` still to check.
- Our ONNX Runtime backend reproduces Ultralytics' own predictions exactly (same classes and confidences, boxes within 0.1 px), so the letterbox and decoding match the reference. This is a regression test.

**Differences from the plan:**
- **`Detector.infer()` returns `InferenceOutput`**, not a bare `list[Detection]`: the detections plus preprocess / inference / postprocess times, so stage timings come from the backend that knows them.
- **The command line has two commands**, `edgedet run` and `edgedet bench`, and also accepts `--model` (handy for comparing models in benchmarks). Other settings stay in YAML or environment variables.
- **OpenCV is two mutually exclusive extras** (`preview` = opencv-python, `headless` = opencv-python-headless) instead of a core dependency, because both packages provide `cv2` and must not be installed together.
- **Module names:** `sources/files.py` (video file + image folder) and `sources/live.py` (camera + stream, threaded) instead of `opencv_source.py`, `image_folder.py` and `threaded.py`; `logsetup.py` instead of `logging.py` (avoids shadowing the standard library); `results.py` holds `FrameResult`.
- **Shared decoding:** `inference/end2end.py` decodes the NMS-free output and is reusable by any future backend that returns the same layout (TensorRT, OpenVINO). `inference/nms.py` is postponed to M7, when NCNN first needs it.
- **No JSONL sink yet.** It shares the message format, so it comes with M2.
- **Raspberry Pi temperature / throttle reporting** moves to M4, where it can be tested.
- **`tools/make_sample_video.py`** (not in the plan) builds a deterministic 720p test clip from still images, so PC and Pi benchmarks use the same input.

**Not tested in M1:** a real USB webcam (none on the development PC). The camera code path is covered by unit tests with a fake capture device; a real webcam check is still needed.

### M2 (2026-11-28)

**Tested against a real broker** (Mosquitto 2.1.4 in Docker):
- One `detections` message per frame including empty ones, `stats` at the configured interval, retained `status` `online` → `offline` (`shutdown`) on SIGTERM.
- Broker stopped for 15 s during a run: the detector kept its frame rate (~9.5 fps, inference unaffected), logged the loss once, dropped and counted 145 messages, reconnected by itself about 6 s after the broker returned (backoff) and republished `online`.
- `kill -9` of the detector: the broker published the Last Will, `offline` with reason `connection lost`.
- Unknown broker host: a warning and retries; with `mqtt.required: true`, exit code 1.

**Differences from the plan:**
- **Messages carry more than §5.2 listed:** `source`, `fps`, and `model.input_size` (instead of `input_size` alone); status messages include the edgedet version, model and source. The Last Will has `timestamp: null` because the broker, not the detector, sends it.
- **Stats reach sinks through a new optional `Sink.on_stats()` hook**, so the pipeline stays unaware of MQTT.
- **The JSONL sink** (`jsonl_path`), postponed from M1, writes the same detection messages to a file.
- **No CLI flags for MQTT:** it is configured in YAML or `EDGEDET_MQTT__*` variables, keeping the CLI small as decided.
- **MQTT 3.1.1, no TLS** (production security is a non-goal for this version).
- **`tests/test_mqtt_broker.py`** is an opt-in integration test against a real broker (`EDGEDET_TEST_BROKER=host:port`).

### M3 (2026-11-28)

**Tested on the PC (Docker 29.9, Compose 5.6):**
- The image builds from `uv.lock` (exact versions, headless OpenCV with V4L2 and FFmpeg, no GUI, no PyTorch); 677 MB, mostly OpenCV and ONNX Runtime. Runs as uid 10001.
- **Video-file mode:** the container reached a broker on the host via `host.docker.internal`, published every frame, and `docker compose down` stopped it in under 1 s with the `offline` (`shutdown`) status.
- **Camera mode with a real webcam** (Logitech C920, which became available during M3): 1280x720 MJPG, about 8 fps, camera access as non-root through `group_add` (video group).
- **M1's open point, a real webcam, is therefore also covered** (in Docker; the native preview with a webcam is still for the user to try).
- **Errors:** a missing host device makes `docker compose up` fail with Docker's own clear message; a device that isn't a camera gives our `cannot open camera:0` error, and `restart: unless-stopped` keeps retrying.
- **Performance:** no measurable container overhead; a warm laptop CPU (84 °C) cost about 25 % (see docs/performance.md).

**Differences from the plan:**
- **Configuration in Docker is one `.env` file** (Compose settings + `EDGEDET_*` variables passed with `env_file`) rather than a mounted `config.yaml`. A YAML file can still be mounted and passed with `command: ["run", "--config", ...]`.
- **Camera vs. video-file mode** is chosen with `COMPOSE_FILE` in `.env` (`compose.yaml` + `compose.camera.yaml` overlay), because a `devices:` entry fails on machines without that device.
- **Container defaults:** MQTT on, broker `host.docker.internal` (via `extra_hosts: host-gateway`), device id `detector`, which is also the container hostname.
- **No Makefile:** plain `docker compose` commands, documented in docs/deployment.md, are enough.
- **Benchmark reports from a container** are saved with a bind mount and `--user $(id -u):$(id -g)`.
- **New docs:** docs/deployment.md and docs/troubleshooting.md (the latter was planned for M8).

### M6 (2026-11-29, done before M4, see §9.1)

**Delivered:** `deploy/broker` (Mosquitto 2.1.4), `deploy/nodered` (Node-RED 5.0.10 image with FlowFuse Dashboard 2.0 v1.37.0, `settings.js`, Compose file), `flows/detections-dashboard.json`, `tests/test_nodered_flow.py`, `docs/dashboard.md` with a screenshot.

**Verified first:** the old `node-red-dashboard` is marked on npm as "No longer maintained"; FlowFuse Dashboard 2.0 is the successor (the "to verify" in §7).

**Tested on the PC** (broker container on port 1884 because 1883 was taken by an existing broker; the detector running natively on the sample video; the page checked in Firefox):
- The flow loads with no errors. Broker address, port and topic come from environment variables (`${MQTT_HOST}` etc. in the nodes), so the same file works on any machine.
- Live data: status, people/objects, frame rate, inference time with p95, model, chart, detections table, all-detectors table.
- Two detectors at once: the dropdown lists both.
- `kill -9` of a detector: the Last Will shows `offline (connection lost)`. Clean stop: `offline (shutdown)`. Broker stopped: "Broker: connecting", and Node-RED reconnected within seconds once it was back.
- An empty retained status removes a device from the list.
- Deploy from the editor (through the admin API) rewrites the flow file in the same format as the committed one, so edits made in the editor give clean diffs.
- Editor password via `NODERED_ADMIN_PASSWORD_HASH`: editor API 401 without login, correct and wrong passwords behave as expected, dashboard stays open.

**Differences from the plan (§7):**
- **All dashboard logic is in one function node** that keeps each detector's latest messages and refreshes the widgets **once a second**, so a fast detector can't flood the browser. It is tested in Node.js by `tests/test_nodered_flow.py` (skipped without `node`).
- **"Stale" uses the dashboard's own clock** (message arrival), so the detector's and the dashboard's clocks don't have to agree.
- **Several detectors:** the dashboard has a device dropdown and an "All detectors" table, which §7 didn't mention.
- **Broker connection state** is shown too (from Node-RED's MQTT node status).
- **The flow is mounted from the repository**, not copied into the image, so changes made in the editor land in git. Node-RED runs as uid 1000 and needs write access to `flows/`.
- **Safe defaults:** Node-RED's port is bound to `127.0.0.1` unless `NODERED_BIND=0.0.0.0`; the editor gets a password when `NODERED_ADMIN_PASSWORD_HASH` is set. The broker accepts anonymous clients on all interfaces (trusted networks; passwords in M5).
- **Docs:** `docs/dashboard.md` rather than a section in a general guide.

## 13. Sources

- [Ultralytics: YOLO26 on Raspberry Pi](https://docs.ultralytics.com/guides/raspberry-pi)
- [Ultralytics: End-to-end detection in YOLO26](https://docs.ultralytics.com/guides/end2end-detection)
- [Ultralytics: Model export](https://docs.ultralytics.com/modes/export/)
- [Ultralytics: ONNX integration](https://docs.ultralytics.com/integrations/onnx)
- [Ultralytics license](https://www.ultralytics.com/license)
- [FlowFuse Dashboard 2.0 (`@flowfuse/node-red-dashboard`)](https://dashboard.flowfuse.com/)
- [Node-RED: running under Docker](https://nodered.org/docs/getting-started/docker)
- [Roboflow: YOLO26 licensing](https://roboflow.com/model-licenses/yolo26)
- [YOLO26 edge benchmark study (aquaculture, Pi 5)](https://arxiv.org/pdf/2607.09835)
- [Thermal HAR on Raspberry Pi 5 (MDPI)](https://www.mdpi.com/2079-9292/15/20/4851)
