import json

from conftest import make_detection
from edgedet.inference.base import Detection
from edgedet.results import FrameResult
from edgedet.sinks.messages import (
    DETECTIONS_SCHEMA,
    STATS_SCHEMA,
    STATUS_SCHEMA,
    detection_message,
    encode,
    iso_utc,
    stats_message,
    status_message,
)


def frame_result(detections=(), fps=9.876) -> FrameResult:
    return FrameResult(
        frame_id=42,
        timestamp=1_795_853_744.1234,
        width=1280,
        height=720,
        source="camera:0",
        model_name="yolo26n-640",
        backend="onnxruntime",
        input_width=640,
        input_height=640,
        detections=tuple(detections),
        timings_ms={"inference": 81.2345},
        fps=fps,
    )


def test_iso_utc() -> None:
    assert iso_utc(0) == "1970-01-01T00:00:00.000Z"
    assert iso_utc(1.5) == "1970-01-01T00:00:01.500Z"


def test_detection_message_fields() -> None:
    det = Detection(0, "person", 0.876543, 82.4, 103.6, 547.5, 480.49)
    msg = detection_message(frame_result([det, make_detection(1, 0.5)]), "rpi4-desk")
    assert msg["schema"] == DETECTIONS_SCHEMA
    assert msg["device_id"] == "rpi4-desk"
    assert msg["frame_id"] == 42
    assert msg["timestamp"].endswith("Z")
    assert msg["source"] == "camera:0"
    assert msg["frame"] == {"width": 1280, "height": 720}
    assert msg["model"] == {
        "name": "yolo26n-640",
        "backend": "onnxruntime",
        "input_size": [640, 640],
    }
    assert msg["inference_ms"] == 81.2
    assert msg["fps"] == 9.88
    assert msg["count"] == 2
    assert msg["counts"] == {"person": 1, "car": 1}
    assert msg["detections"][0] == {
        "class_id": 0,
        "class_name": "person",
        "confidence": 0.8765,
        "bbox": {"x1": 82, "y1": 104, "x2": 548, "y2": 480},
    }


def test_empty_frame_is_still_a_message() -> None:
    msg = detection_message(frame_result([], fps=None), "dev")
    assert msg["count"] == 0
    assert msg["counts"] == {}
    assert msg["detections"] == []
    assert msg["fps"] is None


def test_encode_is_compact_valid_json() -> None:
    text = encode(detection_message(frame_result([make_detection()]), "dev"))
    assert " " not in text
    assert json.loads(text)["frame_id"] == 42


def test_status_messages() -> None:
    details = {"version": "0.1.0", "source": "camera:0"}
    online = status_message("online", "dev", details, timestamp=0.0)
    assert online["schema"] == STATUS_SCHEMA
    assert online["state"] == "online"
    assert online["timestamp"] == "1970-01-01T00:00:00.000Z"
    assert "reason" not in online
    assert online["source"] == "camera:0"

    will = status_message("offline", "dev", details, timestamp=None, reason="connection lost")
    assert will["timestamp"] is None
    assert will["reason"] == "connection lost"


def test_stats_message() -> None:
    pipeline = {"uptime_s": 10.0, "frames": 100, "fps": 9.5, "dropped_frames": 3, "timings_ms": {}}
    msg = stats_message("dev", 0.0, pipeline, {"connected": True, "dropped_messages": 0})
    assert msg["schema"] == STATS_SCHEMA
    assert msg["frames"] == 100 and msg["fps"] == 9.5
    assert msg["mqtt"]["connected"] is True
