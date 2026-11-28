"""Smoke tests: the package and its subpackages import, and the version is set."""

import importlib

import pytest

from edgedet import __version__


def test_version_is_set() -> None:
    assert __version__ and __version__ != "0.0.0+unknown"


@pytest.mark.parametrize("module", ["edgedet.sources", "edgedet.inference", "edgedet.sinks"])
def test_subpackages_import(module: str) -> None:
    importlib.import_module(module)
