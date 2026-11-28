"""Command-line entry point: ``python -m edgedet`` or ``edgedet``.

M0 only provides ``--version``. The real CLI (``--config``, ``--source``, ``--preview``,
``--log-level`` and the ``bench`` command) arrives in M1.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from edgedet import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="edgedet",
        description="YOLO26 object detector for PC and Raspberry Pi, with MQTT output.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    parser.parse_args(argv)
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
