"""JSON message formats published by the detector (documented in docs/mqtt-schema.md).

Every message carries a ``schema`` field ("edgedet.<kind>/<version>"). Adding fields is a
compatible change; removing or changing a field bumps the version.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

from edgedet.results import FrameResult

__all__ = [
    "DETECTIONS_SCHEMA",
    "STATS_SCHEMA",
    "STATUS_SCHEMA",
    "detection_message",
    "encode",
    "iso_utc",
    "stats_message",
    "status_message",
]

DETECTIONS_SCHEMA = "edgedet.detections/1"
STATUS_SCHEMA = "edgedet.status/1"
STATS_SCHEMA = "edgedet.stats/1"


def iso_utc(timestamp: float) -> str:
    """Unix seconds -> '2026-11-28T10:15:30.123Z'."""
    moment = datetime.fromtimestamp(timestamp, UTC)
    return moment.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def encode(message: dict[str, Any]) -> str:
    """Compact JSON, UTF-8 safe."""
    return json.dumps(message, separators=(",", ":"), ensure_ascii=False)


def detection_message(result: FrameResult, device_id: str) -> dict[str, Any]:
    """One message per processed frame, including frames without detections."""
    return {
        "schema": DETECTIONS_SCHEMA,
        "device_id": device_id,
        "frame_id": result.frame_id,
        "timestamp": iso_utc(result.timestamp),
        "source": result.source,
        "frame": {"width": result.width, "height": result.height},
        "model": {
            "name": result.model_name,
            "backend": result.backend,
            "input_size": [result.input_width, result.input_height],
        },
        "inference_ms": round(result.timings_ms.get("inference", 0.0), 1),
        "fps": round(result.fps, 2) if result.fps is not None else None,
        "count": result.count,
        "counts": result.counts,
        "detections": [
            {
                "class_id": d.class_id,
                "class_name": d.class_name,
                "confidence": round(d.confidence, 4),
                "bbox": {
                    "x1": round(d.x1),
                    "y1": round(d.y1),
                    "x2": round(d.x2),
                    "y2": round(d.y2),
                },
            }
            for d in result.detections
        ],
    }


def status_message(
    state: str,
    device_id: str,
    details: dict[str, Any],
    *,
    timestamp: float | None,
    reason: str | None = None,
) -> dict[str, Any]:
    """Retained detector state. ``timestamp`` is None for the Last Will (the broker sends it,
    so the detector can't know when)."""
    message: dict[str, Any] = {
        "schema": STATUS_SCHEMA,
        "device_id": device_id,
        "state": state,  # "online" | "offline"
        "timestamp": iso_utc(timestamp) if timestamp is not None else None,
    }
    if reason is not None:
        message["reason"] = reason  # offline only: "shutdown" | "connection lost"
    message.update(details)
    return message


def stats_message(
    device_id: str, timestamp: float, pipeline: dict[str, Any], mqtt: dict[str, Any]
) -> dict[str, Any]:
    return {
        "schema": STATS_SCHEMA,
        "device_id": device_id,
        "timestamp": iso_utc(timestamp),
        **pipeline,
        "mqtt": mqtt,
    }
