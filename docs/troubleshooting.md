# Troubleshooting

Start with the logs: `docker compose logs --tail 50` (Docker) or the terminal output
(native). Every error the detector reports says what failed and what to check.

## The container keeps restarting

`docker compose ps` shows `Restarting`. The detector exits with an error and
`restart: unless-stopped` starts it again (with increasing delays). Check the logs for the
`ERROR` line, fix the cause, then `docker compose up -d`. Typical causes are below.

## Camera

| Symptom | Cause and fix |
|---|---|
| `docker compose up`: `error gathering device information … no such file or directory` | `CAMERA_DEVICE` doesn't exist on the host. List cameras with `ls /dev/video*`; for a USB camera unplugged and plugged again the number can change. |
| `cannot open camera:0: check that the device exists, is not used by another program, …` | Another program uses the camera (close it; only one program can capture at a time), the device isn't a capture device (a webcam often exposes two nodes, e.g. `/dev/video0` for video and `/dev/video1` for metadata: use the first), or no permission. |
| Permission denied / `cannot open camera` natively | Your user must be in the `video` group: `sudo usermod -aG video $USER`, then log out and in. |
| Permission denied in Docker | `VIDEO_GID` must be the host's video group id: `getent group video`. |
| `camera:0: N consecutive read failures (device disconnected?)` | The camera stopped delivering frames (unplugged, USB power or bandwidth). On a Raspberry Pi, use a powered USB hub or a lower resolution. |
| `opened camera:0: 640x480 (requested 1280x720)` | The camera doesn't support the requested mode; the detector uses what it gets, and boxes are correct for the actual size. List modes with `v4l2-ctl --list-formats-ext` (package `v4l-utils`). |
| Low frame rate at 720p on a Raspberry Pi | Keep `EDGEDET_SOURCE__FOURCC=MJPG`; uncompressed YUYV at 720p exceeds what USB 2.0 cameras can deliver at full rate. |

## Model

| Symptom | Cause and fix |
|---|---|
| `model file not found: models/…` | Export it on a PC (`tools/export_model.py`) and copy it into `models/` (Docker: `MODELS_DIR`). Paths are relative to the working directory (`/app` in the container). |
| `output shape [1, 84, 8400] is not the NMS-free layout` | The model was exported without `nms=False`. Re-export with `tools/export_model.py`. |
| `unknown class name(s) in model.classes` | Use COCO class names exactly as listed in the error (e.g. `person`, `car`, `cell phone`). |

## MQTT

| Symptom | Cause and fix |
|---|---|
| `MQTT: cannot connect to <host>:1883; retrying` | The broker isn't running or isn't reachable. Test from the same machine: `mosquitto_sub -h <host> -t 'edgedet/#' -v`. The detector keeps running and reconnects by itself. |
| Works natively, but not in Docker with `localhost` | Inside a container `localhost` is the container itself. Use `host.docker.internal` (broker on this machine) or the broker's IP. |
| Connection refused from Docker to a broker on the same machine | The broker listens only on `127.0.0.1`. Mosquitto 2 without a config file does exactly that: add `listener 1883 0.0.0.0` to its config (and `allow_anonymous true` or a password file). |
| `cannot resolve broker host '…'` | Typo in `EDGEDET_MQTT__HOST`, or DNS not available. Use an IP address. |
| `rejected the credentials` | Wrong `EDGEDET_MQTT__USERNAME` / `EDGEDET_MQTT__PASSWORD`. |
| A subscriber shows an old `status` for a device that no longer exists | The status is retained. Clear it: `mosquitto_pub -h <host> -t edgedet/<device_id>/status -r -n`. |
| Two detectors overwrite each other's status | They use the same `EDGEDET_MQTT__DEVICE_ID`. Give each device a unique id. |

Problems with the broker container or the Node-RED dashboard: see the troubleshooting table
in [dashboard.md](dashboard.md#troubleshooting).

## Preview (native runs only)

| Symptom | Cause and fix |
|---|---|
| `preview needs a display, but DISPLAY is not set` | Running over SSH or headless. Run without `--preview`, or use the desktop session. |
| `this OpenCV build has no GUI support` | The `headless` extra is installed. For the preview: `uv sync --extra onnx --extra preview`. |

## Performance lower than expected

- **Heat:** laptops and Raspberry Pis slow down when hot. On the development laptop, the same
  benchmark was about 25 % slower at a CPU temperature of 84 °C. Check
  `cat /sys/class/thermal/thermal_zone0/temp` (millidegrees); on a Pi use a heatsink and fan.
- Use the 320 px model (`models/yolo26n-320.onnx`): about 4–5x faster than 640 px.
- Measure with `edgedet bench` on the same file to compare setups (see the README).
