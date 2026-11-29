# Running the detector in Docker

The detector runs in its own container. The MQTT broker and Node-RED are separate: the
detector only needs the address of *a* broker, wherever it runs. Containers for a broker and
the Node-RED dashboard are described in [dashboard.md](dashboard.md).

```
 this machine                                        anywhere
 ┌────────────────────────────────┐                  ┌──────────────────┐
 │ container "detector"           │   MQTT, 1883     │ MQTT broker      │
 │  camera /dev/video0 ──▶ YOLO26 ─┼────────────────▶ │ (Mosquitto, …)   │
 │  models/ (read-only volume)    │                  └──────────────────┘
 └────────────────────────────────┘
```

Requirements: Docker with the Compose plugin (`docker compose version`), and exported model
files in `models/` (see the README, section 2). The image works on `linux/amd64` (PC) and
`linux/arm64` (Raspberry Pi with a **64-bit** OS).

## Quick start

```bash
cd deploy/detector
cp .env.example .env        # edit: broker address, device id, camera, model
docker compose build        # first time, and after code changes
docker compose up -d        # start in the background
docker compose logs -f      # follow the logs (Ctrl+C stops following, not the detector)
docker compose down         # stop and remove the container
```

Other useful commands:

```bash
docker compose ps                      # is it running? restarting?
docker compose up -d                   # after editing .env: recreates the container
                                       # (`docker compose restart` would keep the old settings)
docker compose run --rm detector --version
```

## Configuration (`deploy/detector/.env`)

`.env` holds two kinds of settings (see `.env.example` for all of them):

- **Compose settings:** `COMPOSE_FILE` (camera or video-file mode), `CAMERA_DEVICE`,
  `VIDEO_GID`, `MODELS_DIR`, `MEDIA_DIR`.
- **Detector settings:** any `EDGEDET_*` variable from
  [config.example.yaml](../config.example.yaml), e.g. `EDGEDET_MQTT__HOST`,
  `EDGEDET_MODEL__PATH`, `EDGEDET_MODEL__CLASSES=["person"]`.

Inside the container the detector defaults to MQTT **on**, broker `host.docker.internal`
(this machine) and device id `detector`. Set `EDGEDET_MQTT__DEVICE_ID` to a meaningful,
unique name per device (it is also the container's hostname).

## Where is the broker?

| Broker runs… | `EDGEDET_MQTT__HOST` | Notes |
|---|---|---|
| on this machine (natively or in a container with `-p 1883:1883`) | `host.docker.internal` | The broker must listen on all interfaces, not only `127.0.0.1`. |
| on another computer (PC, server, Raspberry Pi) | its IP address or hostname, e.g. `192.168.1.20` | Port 1883 must be reachable (firewall). |
| in the same Compose project (all-in-one setup, milestone M5) | the service name, e.g. `mosquitto` | |

No `network_mode: host` is needed: the detector only opens an *outgoing* connection to the
broker, which Docker's default bridge network allows.

## Camera mode vs. video-file mode

**Camera** (default, `COMPOSE_FILE=compose.yaml:compose.camera.yaml`): the overlay
`compose.camera.yaml` passes `CAMERA_DEVICE` into the container as `/dev/video0` and adds the
container user to the host's video group (`VIDEO_GID`). The container runs as a non-root
user (uid 10001); the group membership is what grants camera access.

**Video file / image folder** (`COMPOSE_FILE=compose.yaml`): put files into `MEDIA_DIR`
(default `deploy/detector/media/`) and point the detector at them:

```bash
EDGEDET_SOURCE__URI=/app/media/sample-720p.avi
EDGEDET_SOURCE__REALTIME=true     # play at the file's frame rate, like a camera
EDGEDET_SOURCE__LOOP=true         # otherwise the container exits at the end and is restarted
```

## Benchmark inside the container

```bash
mkdir -p bench-results
docker compose run --rm --user "$(id -u):$(id -g)" -v "$PWD/bench-results:/app/bench-results" \
    -e EDGEDET_MQTT__ENABLED=false detector \
    bench --source /app/media/sample-720p.avi --model models/yolo26n-320.onnx
```

`--user` makes the report file belong to you instead of the container user. In camera mode,
use `--source 0` to benchmark with the camera.

## Model files

Models are mounted read-only from `MODELS_DIR` (default: the repository's `models/`). The
image contains no models and nothing is downloaded at start. To change the model, copy the
`.onnx` file into `models/`, set `EDGEDET_MODEL__PATH=models/<file>.onnx` and run
`docker compose up -d`.

## Troubleshooting

See [troubleshooting.md](troubleshooting.md).
