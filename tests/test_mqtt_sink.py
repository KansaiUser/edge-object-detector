"""MqttSink behaviour with a fake paho client (no broker needed)."""

from __future__ import annotations

import json
import logging
from typing import Any

import numpy as np
import paho.mqtt.client as mqtt
import pytest
from paho.mqtt.packettypes import PacketTypes
from paho.mqtt.reasoncodes import ReasonCode

from edgedet.config import MqttConfig
from edgedet.results import FrameResult
from edgedet.sinks.mqtt import MqttError, MqttSink

IMAGE = np.zeros((1, 1, 3), np.uint8)
SUCCESS = ReasonCode(PacketTypes.CONNACK, identifier=0)
BAD_CREDENTIALS = ReasonCode(PacketTypes.CONNACK, identifier=134)
SERVER_UNAVAILABLE = ReasonCode(PacketTypes.CONNACK, identifier=136)


class FakeInfo:
    def __init__(self, rc: int) -> None:
        self.rc = rc
        self.waited = False

    def wait_for_publish(self, timeout: float | None = None) -> None:
        self.waited = True


class FakeClient:
    def __init__(self, client_id: str) -> None:
        self.client_id = client_id
        self.published: list[dict[str, Any]] = []
        self.publish_rc = mqtt.MQTT_ERR_SUCCESS
        self.will: dict[str, Any] | None = None
        self.credentials: tuple[str, str | None] | None = None
        self.connect_args: tuple[str, int, int] | None = None
        self.loop_running = False
        self.disconnected = False

    def username_pw_set(self, username: str, password: str | None) -> None:
        self.credentials = (username, password)

    def will_set(self, topic: str, payload: str, qos: int, retain: bool) -> None:
        self.will = {"topic": topic, "payload": json.loads(payload), "qos": qos, "retain": retain}

    def reconnect_delay_set(self, min_delay: int, max_delay: int) -> None:
        pass

    def max_queued_messages_set(self, n: int) -> None:
        pass

    def connect_async(self, host: str, port: int, keepalive: int) -> None:
        self.connect_args = (host, port, keepalive)

    def loop_start(self) -> None:
        self.loop_running = True

    def loop_stop(self) -> None:
        self.loop_running = False

    def disconnect(self) -> None:
        self.disconnected = True

    def publish(self, topic: str, payload: str, qos: int = 0, retain: bool = False) -> FakeInfo:
        self.published.append(
            {"topic": topic, "payload": json.loads(payload), "qos": qos, "retain": retain}
        )
        return FakeInfo(self.publish_rc)

    def topics(self) -> list[str]:
        return [m["topic"] for m in self.published]


def make_sink(**config: Any) -> tuple[MqttSink, FakeClient]:
    clients: list[FakeClient] = []

    def factory(client_id: str) -> FakeClient:
        clients.append(FakeClient(client_id))
        return clients[0]

    cfg = MqttConfig(enabled=True, host="localhost", device_id="dev", **config)
    sink = MqttSink(cfg, {"version": "test"}, client_factory=factory, clock=lambda: 0.0)
    return sink, clients[0]


def connect(sink: MqttSink, client: FakeClient, reason: ReasonCode = SUCCESS) -> None:
    sink._on_connect(client, None, None, reason, None)


def disconnect(sink: MqttSink, client: FakeClient) -> None:
    sink._on_disconnect(client, None, None, ReasonCode(PacketTypes.DISCONNECT, identifier=0), None)


def result(frame_id: int = 0) -> FrameResult:
    return FrameResult(frame_id, 0.0, 640, 480, "camera:0", "m", "fake", 64, 64, ())


def test_client_setup() -> None:
    sink, client = make_sink(username="user", password="secret", port=1884, keepalive_s=20)
    assert client.client_id == "edgedet-dev"
    assert client.credentials == ("user", "secret")
    assert client.connect_args == ("localhost", 1884, 20)
    assert client.loop_running
    assert client.will["topic"] == "edgedet/dev/status"
    assert client.will["qos"] == 1 and client.will["retain"] is True
    assert client.will["payload"]["state"] == "offline"
    assert client.will["payload"]["reason"] == "connection lost"


def test_custom_client_id_and_prefix() -> None:
    sink, client = make_sink(client_id="cam-7", topic_prefix="site/a")
    connect(sink, client)
    assert client.client_id == "cam-7"
    assert client.published[0]["topic"] == "site/a/dev/status"


def test_messages_are_dropped_until_connected() -> None:
    sink, client = make_sink()
    sink.handle(result(), IMAGE)
    assert sink.dropped_messages == 1
    assert client.published == []


def test_connect_publishes_online_then_detections() -> None:
    sink, client = make_sink(qos=1)
    connect(sink, client)
    assert sink.connected
    online = client.published[0]
    assert online["topic"] == "edgedet/dev/status"
    assert online["payload"]["state"] == "online" and online["retain"] and online["qos"] == 1
    assert online["payload"]["version"] == "test"

    sink.handle(result(7), IMAGE)
    message = client.published[1]
    assert message["topic"] == "edgedet/dev/detections"
    assert message["qos"] == 1 and message["retain"] is False
    assert message["payload"]["frame_id"] == 7
    assert sink.dropped_messages == 0


def test_reconnect_republishes_online_and_counts() -> None:
    sink, client = make_sink()
    connect(sink, client)
    disconnect(sink, client)
    assert not sink.connected
    sink.handle(result(), IMAGE)
    assert sink.dropped_messages == 1
    connect(sink, client)
    assert sink.reconnects == 1
    assert client.topics().count("edgedet/dev/status") == 2


def test_failed_publish_counts_as_dropped() -> None:
    sink, client = make_sink()
    connect(sink, client)
    client.publish_rc = mqtt.MQTT_ERR_QUEUE_SIZE
    sink.handle(result(), IMAGE)
    assert sink.dropped_messages == 1


def test_stats_message_includes_mqtt_counters() -> None:
    sink, client = make_sink()
    connect(sink, client)
    sink.on_stats({"uptime_s": 1.0, "frames": 5, "fps": 5.0, "dropped_frames": 0, "timings_ms": {}})
    stats = client.published[-1]
    assert stats["topic"] == "edgedet/dev/stats"
    assert stats["payload"]["frames"] == 5
    assert stats["payload"]["mqtt"] == {"connected": True, "dropped_messages": 0, "reconnects": 0}


def test_close_publishes_offline_and_disconnects() -> None:
    sink, client = make_sink()
    connect(sink, client)
    sink.close()
    offline = client.published[-1]
    assert offline["topic"] == "edgedet/dev/status"
    assert offline["payload"]["state"] == "offline"
    assert offline["payload"]["reason"] == "shutdown"
    assert offline["retain"] is True
    assert client.disconnected and not client.loop_running


def test_close_without_connection() -> None:
    sink, client = make_sink()
    sink.close()
    assert client.published == []
    assert client.disconnected


def test_rejected_credentials_are_fatal_only_when_required() -> None:
    sink, client = make_sink(required=True)
    connect(sink, client, BAD_CREDENTIALS)
    assert not sink.connected
    with pytest.raises(MqttError, match="rejected the credentials"):
        sink.handle(result(), IMAGE)

    lenient, client2 = make_sink(required=False)
    connect(lenient, client2, BAD_CREDENTIALS)
    lenient.handle(result(), IMAGE)  # no exception, message dropped
    assert lenient.dropped_messages == 1


def test_other_refusals_are_never_fatal() -> None:
    sink, client = make_sink(required=True)
    connect(sink, client, SERVER_UNAVAILABLE)
    sink.handle(result(), IMAGE)
    assert sink.dropped_messages == 1


def test_unresolvable_host_with_required() -> None:
    cfg = MqttConfig(enabled=True, host="no-such-broker.invalid", device_id="dev", required=True)
    with pytest.raises(MqttError, match="cannot resolve broker host"):
        MqttSink(cfg, {}, client_factory=FakeClient)


def test_drop_warnings_are_rate_limited(caplog: pytest.LogCaptureFixture) -> None:
    sink, _ = make_sink()
    with caplog.at_level(logging.WARNING, logger="edgedet.sinks.mqtt"):
        for i in range(50):
            sink.handle(result(i), IMAGE)
    assert sink.dropped_messages == 50
    assert sum("dropping messages" in r.message for r in caplog.records) == 1
