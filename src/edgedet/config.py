"""Configuration: defaults < YAML file < environment variables < command-line overrides.

Environment variables use the prefix ``EDGEDET_`` and ``__`` for nesting, e.g.
``EDGEDET_MODEL__CONFIDENCE=0.5`` or ``EDGEDET_MODEL__CLASSES='["person", "car"]'``.
"""

from __future__ import annotations

import socket
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError, field_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

__all__ = [
    "ConfigError",
    "ModelConfig",
    "MqttConfig",
    "PreviewConfig",
    "Settings",
    "SourceConfig",
    "SourceKind",
    "load_settings",
]


class ConfigError(Exception):
    """The configuration is invalid; the message is meant for the user."""


class SourceKind(StrEnum):
    AUTO = "auto"
    CAMERA = "camera"
    VIDEO = "video"
    IMAGES = "images"
    STREAM = "stream"


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SourceConfig(_Section):
    uri: str = Field(
        default="0",
        description="Camera index (0) or device (/dev/video0), video file, image folder or URL.",
    )
    kind: SourceKind = Field(default=SourceKind.AUTO, description="'auto' guesses from 'uri'.")
    # Camera settings (ignored for files)
    width: int | None = Field(default=1280, gt=0)
    height: int | None = Field(default=720, gt=0)
    fps: int | None = Field(default=None, gt=0)
    fourcc: str | None = Field(default="MJPG", description="Camera pixel format, e.g. MJPG/YUYV.")
    max_read_failures: int = Field(
        default=30, gt=0, description="Consecutive camera/stream read failures before giving up."
    )
    # File settings (ignored for cameras)
    realtime: bool = Field(default=False, description="Play video files at their own frame rate.")
    loop: bool = Field(default=False, description="Restart video files / image folders at the end.")

    @field_validator("fourcc")
    @classmethod
    def _check_fourcc(cls, value: str | None) -> str | None:
        if value is not None and len(value) != 4:
            raise ValueError("must be exactly 4 characters, e.g. 'MJPG'")
        return value

    def resolved_kind(self) -> SourceKind:
        """The source kind, guessing from ``uri`` when ``kind`` is 'auto'."""
        if self.kind is not SourceKind.AUTO:
            return self.kind
        uri = self.uri.strip()
        if uri.isdigit() or uri.startswith("/dev/video"):
            return SourceKind.CAMERA
        if "://" in uri:
            return SourceKind.STREAM
        if Path(uri).is_dir():
            return SourceKind.IMAGES
        return SourceKind.VIDEO


class ModelConfig(_Section):
    path: Path = Path("models/yolo26n-640.onnx")
    backend: str = "onnxruntime"
    confidence: float = Field(default=0.4, gt=0.0, le=1.0)
    classes: list[str] = Field(
        default_factory=list, description="Only report these class names; empty = all classes."
    )
    threads: int | None = Field(
        default=None, gt=0, description="CPU threads; None = runtime default."
    )


class PreviewConfig(_Section):
    enabled: bool = False
    window_name: str = "edge-object-detector"


_TOPIC_FORBIDDEN = ("+", "#", "\0")


def _default_device_id() -> str:
    """The hostname, made safe for use as one MQTT topic level."""
    name = socket.gethostname() or "edgedet"
    return "".join("-" if c in "/+#\0 " else c for c in name)


class MqttConfig(_Section):
    enabled: bool = False
    host: str = "localhost"
    port: int = Field(default=1883, ge=1, le=65535)
    username: str | None = None
    password: SecretStr | None = None
    client_id: str | None = Field(default=None, description="None = 'edgedet-<device_id>'.")
    topic_prefix: str = "edgedet"
    device_id: str = Field(
        default_factory=_default_device_id,
        description="Second topic level; defaults to the hostname (set it in containers!).",
    )
    qos: Literal[0, 1, 2] = Field(default=0, description="QoS of detection messages.")
    keepalive_s: int = Field(default=30, ge=5, le=3600)
    required: bool = Field(
        default=False,
        description="Exit on unrecoverable broker errors (unknown host, rejected credentials) "
        "instead of logging them and retrying.",
    )

    @field_validator("topic_prefix", "device_id")
    @classmethod
    def _check_topic_level(cls, value: str) -> str:
        if not value or value.startswith("/") or value.endswith("/"):
            raise ValueError("must be non-empty and must not start or end with '/'")
        if any(c in value for c in _TOPIC_FORBIDDEN):
            raise ValueError("must not contain the MQTT wildcards '+' or '#'")
        return value

    @field_validator("device_id")
    @classmethod
    def _single_level(cls, value: str) -> str:
        if "/" in value:
            raise ValueError("must be a single topic level (no '/')")
        return value

    def topic(self, kind: str) -> str:
        """E.g. topic("detections") -> "edgedet/rpi4-desk/detections"."""
        return f"{self.topic_prefix}/{self.device_id}/{kind}"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="EDGEDET_",
        env_nested_delimiter="__",
        extra="forbid",
    )

    source: SourceConfig = Field(default_factory=SourceConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    preview: PreviewConfig = Field(default_factory=PreviewConfig)
    mqtt: MqttConfig = Field(default_factory=MqttConfig)
    jsonl_path: Path | None = Field(
        default=None, description="Also append every detection message to this JSON Lines file."
    )
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    stats_interval_s: float = Field(
        default=10.0, gt=0, description="Seconds between stats logs and MQTT stats messages."
    )

    @field_validator("log_level", mode="before")
    @classmethod
    def _upper_log_level(cls, value: Any) -> Any:
        return value.upper() if isinstance(value, str) else value


def load_settings(
    config_file: Path | None = None, overrides: dict[str, Any] | None = None
) -> Settings:
    """Build the settings from all sources, raising :class:`ConfigError` on any problem."""
    if config_file is not None and not config_file.is_file():
        raise ConfigError(f"config file not found: {config_file}")

    class _Settings(Settings):
        @classmethod
        def settings_customise_sources(
            cls,
            settings_cls: type[BaseSettings],
            init_settings: PydanticBaseSettingsSource,
            env_settings: PydanticBaseSettingsSource,
            dotenv_settings: PydanticBaseSettingsSource,
            file_secret_settings: PydanticBaseSettingsSource,
        ) -> tuple[PydanticBaseSettingsSource, ...]:
            sources: list[PydanticBaseSettingsSource] = [init_settings, env_settings]
            if config_file is not None:
                sources.append(YamlConfigSettingsSource(settings_cls, yaml_file=config_file))
            return tuple(sources)

    try:
        return _Settings(**(overrides or {}))
    except ValidationError as exc:
        raise ConfigError(_format_validation_error(exc, config_file)) from None
    except Exception as exc:  # e.g. YAML syntax errors, a YAML file that isn't a mapping
        raise ConfigError(f"cannot read configuration: {exc}") from None


def _format_validation_error(exc: ValidationError, config_file: Path | None) -> str:
    where = f" (config file: {config_file})" if config_file else ""
    lines = [f"invalid configuration{where}:"]
    for err in exc.errors():
        field = ".".join(str(part) for part in err["loc"]) or "<root>"
        lines.append(f"  {field}: {err['msg']}")
    return "\n".join(lines)
