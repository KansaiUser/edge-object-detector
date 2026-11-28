"""Publish detection results over MQTT.

Topics (see docs/mqtt-schema.md):
    <prefix>/<device_id>/detections   every frame, QoS from config, not retained
    <prefix>/<device_id>/status       "online"/"offline", QoS 1, retained, also the Last Will
    <prefix>/<device_id>/stats        every stats_interval_s, QoS 0, not retained

Connection handling: paho's network thread connects in the background and reconnects with
exponential backoff (1 -> 30 s). The detector never waits for the broker. While disconnected,
messages are dropped (old detections have no value later), counted, and reported with a
warning at most every 30 s. The retained status topic tells subscribers the truth: the broker
publishes the Last Will ("offline", reason "connection lost") if the detector disappears.
"""

from __future__ import annotations

import logging
import socket
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import paho.mqtt.client as mqtt
from paho.mqtt.enums import CallbackAPIVersion

from edgedet.config import MqttConfig
from edgedet.results import FrameResult
from edgedet.sinks.base import Sink
from edgedet.sinks.messages import (
    detection_message,
    encode,
    stats_message,
    status_message,
)

__all__ = ["MqttError", "MqttSink"]

log = logging.getLogger(__name__)

WARN_INTERVAL_S = 30.0
MAX_QUEUED_MESSAGES = 1000  # safety net for QoS 1/2 when the broker is slow
# MQTT v5 reason codes (paho maps MQTT 3.1.1 CONNACK codes 4 and 5 onto these).
_AUTH_FAILURES = {134, 135}  # bad user name or password, not authorized

ClientFactory = Callable[[str], Any]  # client_id -> paho Client-like object


class MqttError(RuntimeError):
    """An unrecoverable MQTT problem with ``mqtt.required: true``; meant for the user."""


def _paho_client(client_id: str) -> mqtt.Client:
    return mqtt.Client(
        callback_api_version=CallbackAPIVersion.VERSION2,
        client_id=client_id,
        protocol=mqtt.MQTTv311,
    )


class MqttSink(Sink):
    def __init__(
        self,
        config: MqttConfig,
        details: dict[str, Any],
        *,
        client_factory: ClientFactory = _paho_client,
        clock: Callable[[], float] = time.time,
    ) -> None:
        """``details`` (model, source, version) is included in the status messages."""
        self.config = config
        self._details = details
        self._clock = clock
        self._topics = {kind: config.topic(kind) for kind in ("detections", "status", "stats")}
        self._broker = f"{config.host}:{config.port}"

        self._connected = False
        self._closing = False
        self._fatal: str | None = None
        self._ever_connected = False
        self._disconnected_at: float | None = None
        self.dropped_messages = 0
        self._dropped_at_disconnect = 0
        self.reconnects = 0
        self._last_warning: dict[str, float] = {}

        self._check_host_resolves()

        client_id = config.client_id or f"edgedet-{config.device_id}"
        self._client = client_factory(client_id)
        if config.username:
            password = config.password.get_secret_value() if config.password else None
            self._client.username_pw_set(config.username, password)
        self._client.will_set(
            self._topics["status"],
            encode(self._status("offline", timestamp=None, reason="connection lost")),
            qos=1,
            retain=True,
        )
        self._client.reconnect_delay_set(min_delay=1, max_delay=30)
        self._client.max_queued_messages_set(MAX_QUEUED_MESSAGES)
        self._client.on_connect = self._on_connect
        self._client.on_disconnect = self._on_disconnect
        self._client.on_connect_fail = self._on_connect_fail

        log.info(
            "MQTT: connecting to %s as %r; topics %s/{detections,status,stats}",
            self._broker,
            client_id,
            f"{config.topic_prefix}/{config.device_id}",
        )
        self._client.connect_async(config.host, config.port, keepalive=config.keepalive_s)
        self._client.loop_start()

    # --- Sink interface -------------------------------------------------------------------

    def handle(self, result: FrameResult, image: np.ndarray) -> None:
        if self._fatal is not None and self.config.required:
            raise MqttError(self._fatal)
        payload = encode(detection_message(result, self.config.device_id))
        self._publish(self._topics["detections"], payload, qos=self.config.qos)

    def on_stats(self, stats: dict[str, Any]) -> None:
        mqtt_stats = {
            "connected": self._connected,
            "dropped_messages": self.dropped_messages,
            "reconnects": self.reconnects,
        }
        message = stats_message(self.config.device_id, self._clock(), stats, mqtt_stats)
        self._publish(self._topics["stats"], encode(message), qos=0)

    @property
    def connected(self) -> bool:
        return self._connected

    def close(self) -> None:
        """Publish 'offline' (a clean disconnect does not trigger the Last Will), disconnect."""
        self._closing = True
        if self._connected:
            info = self._client.publish(
                self._topics["status"],
                encode(self._status("offline", timestamp=self._clock(), reason="shutdown")),
                qos=1,
                retain=True,
            )
            try:
                info.wait_for_publish(timeout=2.0)
            except (RuntimeError, ValueError):
                log.warning("MQTT: could not confirm the 'offline' status before shutdown")
        self._client.disconnect()
        self._client.loop_stop()
        state = "disconnected" if self._ever_connected else "stopped (never connected)"
        log.info("MQTT: %s, %d messages dropped in total", state, self.dropped_messages)

    # --- internals -------------------------------------------------------------------------

    def _publish(self, topic: str, payload: str, qos: int) -> None:
        if not self._connected:
            self._drop()
            return
        info = self._client.publish(topic, payload, qos=qos)
        if info.rc != mqtt.MQTT_ERR_SUCCESS:
            self._drop()

    def _drop(self) -> None:
        self.dropped_messages += 1
        self._warn(
            "dropping",
            "MQTT: broker %s not connected, dropping messages (%d so far)",
            self._broker,
            self.dropped_messages,
        )

    def _status(self, state: str, *, timestamp: float | None, reason: str | None = None) -> dict:
        return status_message(
            state, self.config.device_id, self._details, timestamp=timestamp, reason=reason
        )

    def _warn(self, key: str, msg: str, *args: Any) -> None:
        """Log a warning at most once every WARN_INTERVAL_S per ``key``."""
        now = time.monotonic()
        if now - self._last_warning.get(key, -WARN_INTERVAL_S) >= WARN_INTERVAL_S:
            self._last_warning[key] = now
            log.warning(msg, *args)

    def _fail(self, message: str) -> None:
        self._fatal = message
        if self.config.required:
            log.error("MQTT: %s (mqtt.required is set: stopping)", message)
        else:
            self._warn("fatal", "MQTT: %s; retrying", message)

    def _check_host_resolves(self) -> None:
        try:
            socket.getaddrinfo(self.config.host, self.config.port)
        except OSError as exc:
            message = f"cannot resolve broker host {self.config.host!r}: {exc}"
            if self.config.required:
                raise MqttError(message) from None
            log.warning("MQTT: %s; will keep retrying", message)

    # Callbacks run in paho's network thread.

    def _on_connect(self, client: Any, userdata: Any, flags: Any, reason: Any, props: Any) -> None:
        if reason.is_failure:
            if reason.value in _AUTH_FAILURES:
                self._fail(f"broker {self._broker} rejected the credentials ({reason})")
            else:
                self._warn(
                    "refused", "MQTT: broker %s refused the connection (%s)", self._broker, reason
                )
            return
        self._connected = True
        self._fatal = None
        self._last_warning.pop("dropping", None)
        client.publish(
            self._topics["status"],
            encode(self._status("online", timestamp=self._clock())),
            qos=1,
            retain=True,
        )
        if not self._ever_connected:
            self._ever_connected = True
            log.info("MQTT: connected to %s", self._broker)
        else:
            self.reconnects += 1
            down = time.monotonic() - (self._disconnected_at or time.monotonic())
            log.info(
                "MQTT: reconnected to %s after %.0f s (%d messages dropped meanwhile)",
                self._broker,
                down,
                self.dropped_messages - self._dropped_at_disconnect,
            )

    def _on_disconnect(
        self, client: Any, userdata: Any, flags: Any, reason: Any, props: Any
    ) -> None:
        was_connected = self._connected
        self._connected = False
        if self._closing or not was_connected:
            return
        self._disconnected_at = time.monotonic()
        self._dropped_at_disconnect = self.dropped_messages
        log.warning("MQTT: lost connection to %s (%s); reconnecting", self._broker, reason)

    def _on_connect_fail(self, client: Any, userdata: Any) -> None:
        self._warn("connect_fail", "MQTT: cannot connect to %s; retrying", self._broker)
