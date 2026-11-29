# Broker and Node-RED dashboard

Two optional containers that go with the detector:

- **`deploy/broker`**: Mosquitto, the MQTT broker the detectors publish to.
- **`deploy/nodered`**: Node-RED with a ready-made dashboard
  (`flows/detections-dashboard.json`) that subscribes to the broker.

Each one is a separate Compose project, so each can run on any machine. The only link
between the parts is the broker's address.

![The dashboard with one detector](images/nodered-dashboard.png)

```
 detector (PC or Pi) ──MQTT──▶ broker (any machine) ──MQTT──▶ Node-RED ──HTTP──▶ browser
                                                               :1880/dashboard
```

## Quick start: everything on this PC

```bash
cd deploy/broker  && docker compose up -d            # broker on port 1883
cd ../nodered     && docker compose up -d --build    # Node-RED (first build ~1 min)
cd ../..
EDGEDET_MQTT__ENABLED=true EDGEDET_MQTT__HOST=localhost EDGEDET_MQTT__DEVICE_ID=my-pc \
EDGEDET_SOURCE__LOOP=true EDGEDET_SOURCE__REALTIME=true \
    uv run edgedet run --source .cache/samples/sample-720p.avi    # or without --source: webcam
```

Open **http://localhost:1880/dashboard**. The Node-RED editor, which shows the flow, is at
http://localhost:1880.

The detector can also run in its container (`deploy/detector`, see
[deployment.md](deployment.md)): its default broker address, `host.docker.internal`, is
this machine, so it finds the broker without extra settings.

**Is port 1883 already in use** (another Mosquitto, for example)? Either use that broker and
skip `deploy/broker`, or start ours on another port and tell the others:

```bash
cd deploy/broker  && BROKER_PORT=1884 docker compose up -d
cd ../nodered     && MQTT_PORT=1884 docker compose up -d --build
EDGEDET_MQTT__PORT=1884 ...   # for the detector
```

To keep such settings, copy `.env.example` to `.env` in the same folder and edit it.

Stop with `docker compose down` in each folder (`down -v` also deletes the broker's
retained messages and Node-RED's data volume).

## What the dashboard shows

| Widget | Source | Meaning |
|---|---|---|
| **Device** | all messages | Choose which detector to show (any number can publish to one broker). |
| **Broker** | Node-RED's MQTT connection | `connected`, `connecting` or `disconnected`. |
| **Status** | `status` topic + arrival of frames | `🟢 online`; `🟠 no frames for N s` if no frame arrived for `STALE_AFTER_S` (5 s); `🔴 offline (shutdown)` after a clean stop; `🔴 offline (connection lost)` when the broker publishes the detector's Last Will. |
| **Frame rate**, **Inference** | latest frame (+ p95 from `stats`) | Live speed of the detector. |
| **Model** | latest frame or status | Model, backend and video source. |
| **People**, **Objects** | latest frame | What is in view now. `—` if the detector isn't live, so old detections are never shown as current. |
| **Over time** | latest frame, once a second | People and all objects over the last 10 minutes. |
| **Latest detections** | latest frame | Class, confidence and box (pixels of the original frame). |
| **All detectors** | all messages | One line per detector with its state, FPS and the time since its last frame. |

**Why "no frames" before "offline".** When a detector crashes or loses power, the broker
only notices after the MQTT keepalive runs out (up to 45 s with the default 30 s), then
publishes the Last Will. The dashboard warns after 5 s of silence, before that.

**Load.** The widgets are refreshed once a second, however fast the detectors send, so a
50 fps detector doesn't flood the browser. Ages use the dashboard machine's clock, so the
detector's clock doesn't need to be in sync.

**Removing a detector** that no longer exists (it stays listed as offline, because its
status is retained): `mosquitto_pub -h <broker> -t edgedet/<device_id>/status -r -n`. With
the broker container: `docker compose exec mosquitto mosquitto_pub -t edgedet/<device_id>/status -r -n`
in `deploy/broker`.

## Running the parts on different machines

The broker must be reachable from every detector and from Node-RED; nothing else connects
to anything.

| Scenario | Raspberry Pi | PC |
|---|---|---|
| Pi detects, PC shows the dashboard | detector + broker | Node-RED with `MQTT_HOST=<pi-ip>` |
| Pi only detects | detector with `EDGEDET_MQTT__HOST=<pc-ip>` | broker + Node-RED |

Set `MQTT_HOST` in `deploy/nodered/.env`, or `EDGEDET_MQTT__HOST` in `deploy/detector/.env`.
The broker container listens on all interfaces (`BROKER_BIND=0.0.0.0`), so port 1883 only
has to be allowed through the firewall, if there is one. These scenarios are tested in
milestone M5.

## Configuration

**Broker** (`deploy/broker/.env`, all optional): `BROKER_PORT` (1883), `BROKER_BIND`
(`0.0.0.0`), `MOSQUITTO_TAG`. Settings are in `deploy/broker/mosquitto.conf`. The broker
accepts anonymous clients (trusted networks only; passwords are planned for M5) and keeps
retained messages across restarts.

**Node-RED** (`deploy/nodered/.env`, all optional):

| Variable | Default | Meaning |
|---|---|---|
| `MQTT_HOST` | `host.docker.internal` (this machine) | Broker address. |
| `MQTT_PORT` | `1883` | Broker port. |
| `MQTT_TOPIC` | `edgedet/+/+` | Subscription. Change it if the detectors use another `topic_prefix`: `<prefix>/+/+`. |
| `STALE_AFTER_S` | `5` | Seconds without frames before the warning. |
| `NODERED_PORT` | `1880` | Port on this machine. |
| `NODERED_BIND` | `127.0.0.1` | `0.0.0.0` makes the dashboard reachable from phones and other computers. |
| `NODERED_ADMIN_USER`, `NODERED_ADMIN_PASSWORD_HASH` | not set | Login for the editor. |

**Protect the editor before opening the port to the network.** Anyone who can open the
Node-RED editor can run any code in the container. With `NODERED_BIND=0.0.0.0`, set a
password:

```bash
cd deploy/nodered
docker compose run --rm --entrypoint node-red-admin nodered hash-pw   # type a password
# put the printed line that starts with $2 into .env, in single quotes:
#   NODERED_ADMIN_PASSWORD_HASH='$2y$08$...'
docker compose up -d
```

The editor then asks for user `admin` (or `NODERED_ADMIN_USER`) and the password. The
dashboard stays open without a login; it only shows data.

## Changing the flow

`compose.yaml` mounts the repository's `flows/` folder into the container, so **Deploy** in
the editor saves straight into `flows/detections-dashboard.json`. Review the change with
`git diff`, run `uv run pytest tests/test_nodered_flow.py`, and commit it. Node-RED also
writes `flows/detections-dashboard_cred.json` and a `.backup` file there; both are
git-ignored.

- **All the logic is in one function node, "dashboard state".** It keeps the latest
  messages of each detector and, once a second, computes what every widget shows. Its
  comment explains its inputs and outputs. The other nodes are the MQTT input, a
  one-second timer, the device dropdown and the widgets.
- **Tests:** `tests/test_nodered_flow.py` checks the flow's structure and runs the function
  in Node.js with sample messages (stale, offline, empty frame, several
  detectors, …). The Node.js part is skipped if `node` isn't installed.
- **Your own Node-RED** (not the container): import the file with *Menu → Import*, install
  `@flowfuse/node-red-dashboard` from the palette, and set the environment variables above
  before starting Node-RED, or type the broker address into the broker node.
- **Versions** are pinned in `deploy/nodered/Dockerfile` (Node-RED 5.0.10, Dashboard 1.37.0).
  The old `node-red-dashboard` package is no longer maintained; Dashboard 2.0 is its successor.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| **Broker: connecting** that never changes | Node-RED can't reach the broker. Check `MQTT_HOST`/`MQTT_PORT`, then `docker compose logs nodered`. A broker on the host must listen on all interfaces, not only 127.0.0.1. |
| **Status: ⚪ waiting for data** | Connected, but no detector has published. Is MQTT on in the detector (`EDGEDET_MQTT__ENABLED=true`), and with the same broker, port and topic prefix? `mosquitto_sub -t 'edgedet/#' -v` shows what arrives. |
| **🟠 no frames** while the detector runs | The detector lost the broker (see its log for MQTT warnings), or it is stuck reading the camera. |
| Dashboard unreachable from another device | `NODERED_BIND` is `127.0.0.1` by default; set `0.0.0.0` (and a password). |
| **Deploy** fails with a permission error | Node-RED runs as uid 1000 and can't write to `flows/`. If your user id isn't 1000 (`id -u`), allow it: `chmod o+w flows flows/detections-dashboard.json`, or copy the flow elsewhere. |
| Port 1883 or 1880 already in use | Change `BROKER_PORT` / `NODERED_PORT` (see above). |
