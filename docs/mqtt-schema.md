# MQTT topics and message schema

The detector publishes three kinds of JSON messages. Subscribe to `edgedet/#` (or
`edgedet/<device_id>/#`) to see everything.

| Topic | Published | QoS | Retained | Schema |
|---|---|---|---|---|
| `<prefix>/<device_id>/detections` | once per processed frame, **including frames with no detections** | `mqtt.qos` (default 0) | no | `edgedet.detections/1` |
| `<prefix>/<device_id>/status` | on (re)connect and on clean shutdown; also registered as the **Last Will** | 1 | **yes** | `edgedet.status/1` |
| `<prefix>/<device_id>/stats` | every `stats_interval_s` (default 10 s) | 0 | no | `edgedet.stats/1` |

- `<prefix>` is `mqtt.topic_prefix` (default `edgedet`; may contain `/`, e.g. `site-a/cams`).
- `<device_id>` is `mqtt.device_id` (default: the hostname). **Set it explicitly in
  containers**, whose hostname is a random ID.
- No images or video are ever sent.

**Versioning.** Every message has a `schema` field, `edgedet.<kind>/<version>`. New fields
may be added at any time without a version change, so consumers must ignore unknown fields.
Removing, renaming or changing the meaning of a field increases the version.

**Times** are UTC, ISO 8601 with milliseconds, e.g. `2026-11-28T08:15:58.600Z`.

## Detections: `edgedet.detections/1`

```json
{
  "schema": "edgedet.detections/1",
  "device_id": "rpi4-desk",
  "frame_id": 1234,
  "timestamp": "2026-11-28T08:15:58.600Z",
  "source": "camera:0",
  "frame": {"width": 1280, "height": 720},
  "model": {"name": "yolo26n-640", "backend": "onnxruntime", "input_size": [640, 640]},
  "inference_ms": 83.8,
  "fps": 9.12,
  "count": 2,
  "counts": {"person": 1, "bus": 1},
  "detections": [
    {"class_id": 0, "class_name": "person", "confidence": 0.9211,
     "bbox": {"x1": 91, "y1": 135, "x2": 320, "y2": 713}},
    {"class_id": 5, "class_name": "bus", "confidence": 0.8337,
     "bbox": {"x1": 60, "y1": 0, "x2": 1264, "y2": 672}}
  ]
}
```

| Field | Type | Meaning |
|---|---|---|
| `frame_id` | int | 0, 1, 2, … per detector run. Restarts at 0 when the detector restarts. On live cameras, frames the detector skipped (to stay current) have no id, so ids have no gaps. |
| `timestamp` | string | When the frame was captured. |
| `source` | string | `camera:<dev>`, `stream:<url>`, `video:<path>` or `images:<folder>`. |
| `frame` | object | **Actual** size of the frame in pixels; bounding boxes refer to it. |
| `model` | object | Model file name (without extension), backend, network input size. |
| `inference_ms` | float | Time spent in the model for this frame. |
| `fps` | float or null | Recent pipeline throughput; `null` for the first frames. |
| `count` | int | Number of detections (`0` for an empty frame). |
| `counts` | object | Detections per class name; `{}` for an empty frame. |
| `detections[]` | array | Highest confidence first. |
| `…class_id`, `…class_name` | int, string | COCO class (80 classes: `person`, `car`, …). |
| `…confidence` | float | 0–1, at least `model.confidence`. |
| `…bbox` | object | Corners in **pixels of the original frame**, integers: `x1,y1` top-left, `x2,y2` bottom-right. Normalize with `frame.width` / `frame.height` if needed. |

**Empty frame vs. stopped detector.** A frame without detections still produces a message
(`count: 0`). If messages stop arriving, the detector has stopped or lost its connection;
check the `status` topic.

## Status: `edgedet.status/1` (retained)

```json
{"schema": "edgedet.status/1", "device_id": "rpi4-desk", "state": "online",
 "timestamp": "2026-11-28T08:15:58.591Z", "version": "0.1.0", "source": "camera:0",
 "model": {"name": "yolo26n-640", "backend": "onnxruntime", "input_size": [640, 640]}}
```

| `state` | `reason` | `timestamp` | When |
|---|---|---|---|
| `online` | — | connect time | after every (re)connect |
| `offline` | `shutdown` | shutdown time | clean stop (Ctrl+C, SIGTERM, end of a file) |
| `offline` | `connection lost` | `null` | **Last Will**: published *by the broker* when the detector disappears without a clean shutdown (crash, `kill -9`, power or network loss). The broker can't fill in the time. |

Because it is retained, a subscriber that connects later immediately receives the current
state. To remove a stale status (e.g. a decommissioned device), publish an empty retained
message to the topic: `mosquitto_pub -t edgedet/<device_id>/status -r -n`.

## Stats: `edgedet.stats/1`

```json
{"schema": "edgedet.stats/1", "device_id": "rpi4-desk", "timestamp": "2026-11-28T08:16:01.780Z",
 "uptime_s": 3.2, "frames": 28, "fps": 8.91, "dropped_frames": 0,
 "timings_ms": {"capture": {"p50": 6.58, "p95": 9.92}, "preprocess": {"p50": 10.57, "p95": 17.58},
                "inference": {"p50": 83.81, "p95": 136.24}, "postprocess": {"p50": 0.43, "p95": 0.73},
                "sinks": {"p50": 0.39, "p95": 0.82}, "total": {"p50": 102.19, "p95": 157.58}},
 "mqtt": {"connected": true, "dropped_messages": 0, "reconnects": 0}}
```

- `frames`: frames processed since start. `fps` and `timings_ms` cover the most recent 100 frames.
- `dropped_frames`: camera frames skipped because inference was slower than the camera.
  This is normal on slow hardware; the detector always works on the newest frame.
- `mqtt.dropped_messages`: messages not sent because the broker was unreachable (since start).
- `mqtt.reconnects`: successful reconnections since start.

## Connection behaviour

- The detector **never waits for the broker**. It connects in the background and reconnects
  with exponential backoff (1 s up to 30 s).
- While disconnected, messages are **dropped, not queued**: old detections are of no use
  later. The detector logs a warning at most every 30 s and counts them in `stats`.
- An unknown host or rejected credentials are logged as errors and retried. With
  `mqtt.required: true` they stop the detector (exit code 1) instead.
- Protocol: MQTT 3.1.1. Optional username/password (`mqtt.username`, `mqtt.password`); no TLS yet.
