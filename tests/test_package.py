"""Smoke tests for the M0 skeleton: the package imports and the CLI entry point works."""

import importlib

import pytest

from edgedet import __version__
from edgedet.__main__ import main


def test_version_is_set() -> None:
    assert __version__ and __version__ != "0.0.0+unknown"


@pytest.mark.parametrize("module", ["edgedet.sources", "edgedet.inference", "edgedet.sinks"])
def test_subpackages_import(module: str) -> None:
    importlib.import_module(module)


def test_cli_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_cli_without_arguments_prints_help(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([]) == 0
    assert "usage: edgedet" in capsys.readouterr().out
