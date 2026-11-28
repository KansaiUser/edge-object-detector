import json
from pathlib import Path

import pytest

from conftest import MODEL_320, needs_model
from edgedet.cli import main


def test_no_command_prints_help(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([]) == 0
    assert "usage: edgedet" in capsys.readouterr().out


def test_config_error_exit_code(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg = tmp_path / "c.yaml"
    cfg.write_text("model:\n  confidence: 3\n")
    assert main(["run", "--config", str(cfg)]) == 2
    assert "model.confidence" in capsys.readouterr().err


def test_missing_config_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["run", "--config", str(tmp_path / "nope.yaml")]) == 2
    assert "config file not found" in capsys.readouterr().err


def test_missing_model_is_a_runtime_error(image_folder: Path, tmp_path: Path) -> None:
    assert main(["run", "--source", str(image_folder), "--model", str(tmp_path / "x.onnx")]) == 1


def test_unknown_backend(image_folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EDGEDET_MODEL__BACKEND", "tensorrt")
    assert main(["run", "--source", str(image_folder)]) == 1


@needs_model
def test_run_on_image_folder(image_folder: Path) -> None:
    assert main(["run", "--source", str(image_folder), "--model", str(MODEL_320)]) == 0


@needs_model
def test_missing_source_is_a_runtime_error(tmp_path: Path) -> None:
    assert main(["run", "--source", str(tmp_path / "no.mp4"), "--model", str(MODEL_320)]) == 1


@needs_model
def test_bench_writes_report(video_file: Path, tmp_path: Path) -> None:
    out = tmp_path / "bench.json"
    args = ["bench", "--source", str(video_file), "--model", str(MODEL_320)]
    assert main([*args, "--frames", "15", "--warmup", "1", "--output", str(out)]) == 0
    report = json.loads(out.read_text())
    assert report["frames"] == 15  # the 10-frame clip is looped
    assert report["model"]["input_size"] == [320, 320]
