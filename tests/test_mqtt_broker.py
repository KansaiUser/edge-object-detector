"""Integration test against a real MQTT broker. Skipped unless EDGEDET_TEST_BROKER is set.

    docker run --rm -p 1883:1883 eclipse-mosquitto:2 \
        mosquitto -c /mosquitto-no-auth.conf
    EDGEDET_TEST_BROKER=localhost:1883 uv run pytest tests/test_mqtt_broker.py
"""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from pathlib import Path

import paho.mqtt.client as mqtt
import pytest
from paho.mqtt.enums import CallbackAPIVersion

from conftest import FakeDetector, make_detection
from edgedet.app import Pipeline
from edgedet.config import MqttConfig
from edgedet.sinks.mqtt import MqttSink
from edgedet.sources.files import ImageFolderSource

BROKER = os.environ.get("EDGEDET_TEST_BROKER")
pytestmark = pytest.mark.skipif(not BROKER, reason="set EDGEDET_TEST_BROKER=host:port")


def wait_until(condition, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.05)
    return False


def test_end_to_end_with_real_broker(image_folder: Path) -> None:
    host, _, port = BROKER.partition(":")
    device = f"pytest-{uuid.uuid4().hex[:8]}"  # unique topics, no interference between runs
    received: list[tuple[str, dict, bool]] = []
    lock = threading.Lock()

    def on_message(client, userdata, msg) -> None:
        with lock:
            received.append((msg.topic, json.loads(msg.payload), msg.retain))

    subscriber = mqtt.Client(callback_api_version=CallbackAPIVersion.VERSION2)
    subscriber.on_message = on_message
    subscriber.connect(host, int(port or 1883))
    subscriber.subscribe(f"edgedet/{device}/#", qos=1)
    subscriber.loop_start()
    try:
        cfg = MqttConfig(enabled=True, host=host, port=int(port or 1883), device_id=device)
        sink = MqttSink(cfg, {"version": "test"})
        assert wait_until(lambda: sink.connected), "detector did not connect"

        script = [[make_detection()], []]  # one frame with a detection, one empty
        Pipeline(
            ImageFolderSource(image_folder), FakeDetector(script), [sink], stats_interval_s=1e-9
        ).run()  # closes the sink -> "offline"

        def topics() -> list[str]:
            with lock:
                return [t for t, _, _ in received]

        assert wait_until(lambda: f"edgedet/{device}/status" in topics()[-1:])
        with lock:
            detections = [p for t, p, _ in received if t.endswith("/detections")]
            statuses = [p["state"] for t, p, _ in received if t.endswith("/status")]
            stats = [p for t, p, _ in received if t.endswith("/stats")]
        assert [d["frame_id"] for d in detections] == [0, 1, 2]
        assert [d["count"] for d in detections] == [1, 0, 1]  # empty frames are published too
        assert statuses == ["online", "offline"]
        assert stats and stats[-1]["mqtt"]["connected"] is True
    finally:
        subscriber.loop_stop()
        subscriber.disconnect()
        cleanup = mqtt.Client(callback_api_version=CallbackAPIVersion.VERSION2)
        cleanup.connect(host, int(port or 1883))
        cleanup.loop_start()
        # An empty retained message deletes the retained status left by this test.
        cleanup.publish(f"edgedet/{device}/status", b"", qos=1, retain=True).wait_for_publish(2)
        cleanup.disconnect()
        cleanup.loop_stop()
