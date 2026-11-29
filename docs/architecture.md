# Architecture

State after milestones M3 and M6 (the Node-RED dashboard was built before the Raspberry Pi
milestone M4; see plan.md). Two views: the whole system (which folders and scripts are
used, where and when), and the code inside `src/edgedet/`. The reasoning behind the design
is in [plan.md](../plan.md).

## 1. The system: folders and scripts

```mermaid
flowchart LR
  subgraph EXPORT["PC only, once: make the model files"]
    req["tools/requirements-export.txt"] --> venvx[".venv-export/<br/>PyTorch + Ultralytics"]
    pt[".cache/weights/yolo26n.pt<br/>(downloaded)"] --> exp["tools/export_model.py"]
    venvx --> exp
    mk["tools/make_sample_video.py"] --> samples[".cache/samples/<br/>bus.jpg, zidane.jpg,<br/>sample-720p.avi"]
  end

  exp --> models["models/<br/>yolo26n-640.onnx<br/>yolo26n-320.onnx"]

  subgraph RUN["Run the detector: edgedet"]
    native["Native<br/>uv run edgedet run / bench<br/>.venv/ from pyproject.toml + uv.lock"]
    docker["Docker<br/>deploy/detector/compose.yaml<br/>+ compose.camera.yaml + .env<br/>image built from docker/Dockerfile"]
  end

  cfg["config.yaml (from config.example.yaml)<br/>or EDGEDET_* variables"] --> native
  models --> native
  models -- "mounted read-only" --> docker
  cam["USB camera<br/>/dev/video0"] --> native
  cam --> docker
  samples --> native
  media["deploy/detector/media/<br/>(video files)"] --> docker

  native --> preview["Preview window<br/>(native only)"]
  native --> bench["bench-results/*.json"]
  native -- "JSON over MQTT" --> broker["MQTT broker: Mosquitto, any machine<br/>deploy/broker/compose.yaml<br/>+ mosquitto.conf (or your own broker)"]
  docker -- "JSON over MQTT" --> broker

  subgraph NR["Node-RED container, any machine"]
    nodered["deploy/nodered/<br/>Dockerfile, compose.yaml, settings.js"]
    flow["flows/detections-dashboard.json<br/>(mounted; Deploy saves back here)"]
    flow --> nodered
  end
  broker -- "subscribe edgedet/+/+" --> nodered
  nodered -- "HTTP :1880/dashboard" --> browser["Browser<br/>(PC, phone)"]
  broker --> subs["Other subscribers<br/>mosquitto_sub, MQTT Explorer"]
```

## 2. Inside the code: `src/edgedet/`

```mermaid
flowchart TB
  cli["cli.py<br/>edgedet run / bench"] --> config["config.py<br/>defaults &lt; YAML &lt; env &lt; CLI"]
  cli --> factory["sources/factory.py"]
  cli --> registry["inference/base.py<br/>Detector interface, create_detector()"]
  cli --> app["app.py<br/>Pipeline loop"]
  cli --> bench["bench.py<br/>benchmark report"]
  bench --> app

  factory --> live["sources/live.py<br/>camera, stream<br/>(thread keeps newest frame)"]
  factory --> files["sources/files.py<br/>video file, image folder"]
  registry --> ort["inference/onnxruntime_backend.py"]
  ort --> geo["inference/geometry.py<br/>letterbox"]
  ort --> e2e["inference/end2end.py<br/>decode boxes"]

  live -- "Frame" --> app
  files -- "Frame" --> app
  app -- "image" --> ort
  ort -- "detections + timings" --> app
  app --> metrics["metrics.py<br/>FPS, p50/p95"]
  app -- "FrameResult (results.py)" --> sinks

  subgraph sinks["sinks/: where results go"]
    log["log.py<br/>log lines"]
    prev["preview.py + annotate.py<br/>window with boxes"]
    jsonl["jsonl.py<br/>JSON Lines file"]
    mqtt["mqtt.py<br/>MQTT publisher"]
  end
  msgs["sinks/messages.py<br/>JSON message formats"] --> jsonl
  msgs --> mqtt
```

**Boundaries.** Sources know nothing about inference; backends return plain data and never
import MQTT or GUI code; sinks only see `FrameResult`. A future backend (for example TensorRT
on a Jetson) is one new module in `inference/` registered in `inference/base.py`; nothing
else changes.

## What each folder is for

| Folder or file | What it is | When you touch it |
|---|---|---|
| `src/edgedet/` | the detector's code | when developing |
| `tests/` | tests that need no camera, display or edge device | `uv run pytest` |
| `tools/` | export and sample-video scripts | PC only, rarely |
| `models/` | exported `.onnx` files (not in git) | after exporting; copy to each machine |
| `docker/Dockerfile` | how the image is built | rarely |
| `deploy/detector/` | Compose files and your `.env` | to run the detector in Docker |
| `deploy/broker/` | Mosquitto Compose file and `mosquitto.conf` | to run a broker |
| `deploy/nodered/` | Node-RED image (with Dashboard 2.0), Compose file, settings | to run the dashboard |
| `flows/` | the Node-RED flow | by deploying from the Node-RED editor, then commit |
| `docs/` | architecture, dashboard, deployment, MQTT format, performance, troubleshooting | reading |
| `config.example.yaml` | every setting, explained | copy to `config.yaml` for native runs |
| `.venv/`, `.venv-export/`, `.cache/`, `bench-results/` | generated locally (not in git) | never by hand |
