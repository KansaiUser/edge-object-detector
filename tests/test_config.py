from pathlib import Path

import pytest

from edgedet.config import ConfigError, SourceConfig, SourceKind, load_settings


def write_yaml(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(text)
    return path


def test_defaults() -> None:
    s = load_settings()
    assert s.source.uri == "0"
    assert s.source.resolved_kind() is SourceKind.CAMERA
    assert s.model.path == Path("models/yolo26n-640.onnx")
    assert s.model.backend == "onnxruntime"
    assert s.preview.enabled is False
    assert s.log_level == "INFO"


def test_yaml_file_is_loaded(tmp_path: Path) -> None:
    cfg = write_yaml(tmp_path, "model:\n  confidence: 0.3\n  classes: [person, car]\n")
    s = load_settings(cfg)
    assert s.model.confidence == 0.3
    assert s.model.classes == ["person", "car"]


def test_precedence_cli_over_env_over_yaml(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = write_yaml(
        tmp_path, "model:\n  confidence: 0.3\n  classes: [person]\nsource:\n  uri: a.mp4\n"
    )
    monkeypatch.setenv("EDGEDET_MODEL__CONFIDENCE", "0.6")
    monkeypatch.setenv("EDGEDET_SOURCE__URI", "b.mp4")
    s = load_settings(cfg, {"source": {"uri": "c.mp4"}})
    assert s.source.uri == "c.mp4"  # CLI beats env and YAML
    assert s.model.confidence == 0.6  # env beats YAML
    assert s.model.classes == ["person"]  # untouched YAML value survives the merge


def test_env_list_and_case_insensitive_log_level(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EDGEDET_MODEL__CLASSES", '["car"]')
    monkeypatch.setenv("EDGEDET_LOG_LEVEL", "debug")
    s = load_settings()
    assert s.model.classes == ["car"]
    assert s.log_level == "DEBUG"


@pytest.mark.parametrize(
    ("overrides", "field"),
    [
        ({"model": {"confidence": 1.5}}, "model.confidence"),
        ({"model": {"confidence": 0}}, "model.confidence"),
        ({"source": {"fourcc": "MJPEG"}}, "source.fourcc"),
        ({"source": {"width": -1}}, "source.width"),
        ({"unknown_key": 1}, "unknown_key"),
        ({"log_level": "LOUD"}, "log_level"),
    ],
)
def test_invalid_values_name_the_field(overrides: dict, field: str) -> None:
    with pytest.raises(ConfigError, match=field):
        load_settings(None, overrides)


def test_missing_config_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="config file not found"):
        load_settings(tmp_path / "nope.yaml")


def test_broken_yaml(tmp_path: Path) -> None:
    with pytest.raises(ConfigError):
        load_settings(write_yaml(tmp_path, "model: [unclosed\n"))


@pytest.mark.parametrize(
    ("uri", "kind"),
    [
        ("0", SourceKind.CAMERA),
        ("2", SourceKind.CAMERA),
        ("/dev/video1", SourceKind.CAMERA),
        ("rtsp://cam/stream", SourceKind.STREAM),
        ("tcp://127.0.0.1:8888", SourceKind.STREAM),
        ("clip.mp4", SourceKind.VIDEO),
    ],
)
def test_source_kind_auto_detection(uri: str, kind: SourceKind) -> None:
    assert SourceConfig(uri=uri).resolved_kind() is kind


def test_source_kind_folder_and_explicit(tmp_path: Path) -> None:
    assert SourceConfig(uri=str(tmp_path)).resolved_kind() is SourceKind.IMAGES
    assert SourceConfig(uri="0", kind=SourceKind.VIDEO).resolved_kind() is SourceKind.VIDEO


def test_mqtt_defaults_and_topics() -> None:
    from edgedet.config import MqttConfig

    m = load_settings().mqtt
    assert m.enabled is False and m.host == "localhost" and m.port == 1883 and m.qos == 0
    assert m.device_id  # hostname
    cfg = MqttConfig(device_id="rpi4-desk", topic_prefix="home/cams")
    assert cfg.topic("detections") == "home/cams/rpi4-desk/detections"


@pytest.mark.parametrize(
    ("overrides", "field"),
    [
        ({"mqtt": {"device_id": "a/b"}}, "mqtt.device_id"),
        ({"mqtt": {"device_id": "cam+1"}}, "mqtt.device_id"),
        ({"mqtt": {"topic_prefix": "edgedet/#"}}, "mqtt.topic_prefix"),
        ({"mqtt": {"topic_prefix": "/edgedet"}}, "mqtt.topic_prefix"),
        ({"mqtt": {"port": 70000}}, "mqtt.port"),
        ({"mqtt": {"qos": 3}}, "mqtt.qos"),
    ],
)
def test_invalid_mqtt_settings(overrides: dict, field: str) -> None:
    with pytest.raises(ConfigError, match=field):
        load_settings(None, overrides)


def test_mqtt_password_is_not_shown(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EDGEDET_MQTT__PASSWORD", "hunter2")
    s = load_settings()
    assert s.mqtt.password.get_secret_value() == "hunter2"
    assert "hunter2" not in repr(s)
