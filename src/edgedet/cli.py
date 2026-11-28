"""Command-line interface.

    edgedet run   [--config FILE] [--source URI] [--model PATH] [--preview/--no-preview]
    edgedet bench [--config FILE] [--source URI] [--model PATH] [--frames N] [--warmup N]
                  [--output FILE]

Everything else is configured in the YAML file or with EDGEDET_* environment variables.
Exit codes: 0 ok, 1 runtime error (camera, model, preview), 2 configuration error,
130 interrupted.
"""

from __future__ import annotations

import argparse
import logging
import signal
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from edgedet import __version__
from edgedet.config import ConfigError, Settings, load_settings
from edgedet.logsetup import configure_logging

__all__ = ["build_parser", "main"]

log = logging.getLogger("edgedet")

EXIT_OK, EXIT_ERROR, EXIT_CONFIG, EXIT_INTERRUPTED = 0, 1, 2, 130


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", type=Path, metavar="FILE", help="YAML configuration file")
    common.add_argument(
        "--source",
        metavar="URI",
        help="camera index or /dev/videoN, video file, image folder, or stream URL",
    )
    common.add_argument("--model", type=Path, metavar="PATH", help="exported model file")
    common.add_argument(
        "--log-level", type=str.upper, choices=["DEBUG", "INFO", "WARNING", "ERROR"]
    )

    parser = argparse.ArgumentParser(
        prog="edgedet",
        description="YOLO26 object detector for PC and Raspberry Pi, with MQTT output.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", metavar="COMMAND")

    run = commands.add_parser("run", parents=[common], help="run the detector")
    run.add_argument(
        "--preview",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="show the annotated video in a window (native runs only)",
    )

    bench = commands.add_parser(
        "bench", parents=[common], help="measure performance and write a JSON report"
    )
    bench.add_argument("--frames", type=_positive_int, default=200, help="frames to measure")
    bench.add_argument("--warmup", type=_non_negative_int, default=10, help="warm-up inferences")
    bench.add_argument(
        "--output",
        type=Path,
        metavar="FILE",
        help="report path (default: bench-results/<host>-<model>-<time>.json)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return EXIT_OK

    try:
        settings = load_settings(args.config, _overrides(args))
    except ConfigError as exc:
        print(f"edgedet: {exc}", file=sys.stderr)
        return EXIT_CONFIG
    configure_logging(settings.log_level)

    try:
        import cv2  # noqa: F401 - checked here to give a clear message
    except ImportError:
        log.error(
            "OpenCV is not installed. Install exactly one of the extras: "
            "'edge-object-detector[preview]' (with GUI) or '[headless]'"
        )
        return EXIT_ERROR

    # Imported late: these modules need OpenCV and the inference runtime.
    from edgedet.inference.base import ModelError
    from edgedet.sinks.mqtt import MqttError
    from edgedet.sinks.preview import PreviewError
    from edgedet.sources.base import SourceError

    try:
        if args.command == "run":
            return _cmd_run(settings)
        return _cmd_bench(settings, args.frames, args.warmup, args.output)
    except (ConfigError, ModelError, MqttError, PreviewError, SourceError) as exc:
        log.error("%s", exc)
        return EXIT_ERROR
    except KeyboardInterrupt:
        log.warning("interrupted")
        return EXIT_INTERRUPTED


def _overrides(args: argparse.Namespace) -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    if args.source is not None:
        overrides.setdefault("source", {})["uri"] = args.source
    if args.model is not None:
        overrides.setdefault("model", {})["path"] = args.model
    if getattr(args, "preview", None) is not None:
        overrides.setdefault("preview", {})["enabled"] = args.preview
    if args.log_level is not None:
        overrides["log_level"] = args.log_level
    return overrides


def _create_detector(settings: Settings) -> Any:
    from edgedet.inference.base import create_detector

    m = settings.model
    return create_detector(m.backend, m.path, m.confidence, m.classes, m.threads)


def _install_stop_handlers(pipeline: Any) -> None:
    """First Ctrl+C / SIGTERM stops gracefully; a second Ctrl+C interrupts immediately."""

    def handler(signum: int, _frame: object) -> None:
        log.info("received %s, stopping after the current frame", signal.Signals(signum).name)
        pipeline.stop()
        signal.signal(signal.SIGINT, signal.default_int_handler)

    signal.signal(signal.SIGINT, handler)
    signal.signal(signal.SIGTERM, handler)


def _cmd_run(settings: Settings) -> int:
    from edgedet.app import Pipeline
    from edgedet.sources.factory import create_source

    detector = _create_detector(settings)
    source = create_source(settings.source)
    sinks = _create_sinks(settings, detector, source.name)
    pipeline = Pipeline(source, detector, sinks, stats_interval_s=settings.stats_interval_s)
    _install_stop_handlers(pipeline)
    m = settings.mqtt
    log.info(
        "starting: source %s, model %s, preview %s, mqtt %s",
        source.name,
        settings.model.path,
        "on" if settings.preview.enabled else "off",
        f"{m.host}:{m.port} ({m.topic_prefix}/{m.device_id})" if m.enabled else "off",
    )
    with detector:
        pipeline.run()  # closes the sinks, also on errors
    return EXIT_OK


def _create_sinks(settings: Settings, detector: Any, source_name: str) -> list[Any]:
    """Build the configured sinks; if one fails, close the ones already created."""
    from edgedet.sinks.log import LogSink

    sinks: list[Any] = [LogSink()]
    try:
        if settings.preview.enabled:
            from edgedet.sinks.preview import PreviewSink

            sinks.append(PreviewSink(settings.preview.window_name))
        if settings.jsonl_path is not None:
            from edgedet.sinks.jsonl import JsonlSink

            sinks.append(JsonlSink(settings.jsonl_path, settings.mqtt.device_id))
        if settings.mqtt.enabled:
            from edgedet.sinks.mqtt import MqttSink

            info = detector.info
            details = {
                "version": __version__,
                "source": source_name,
                "model": {
                    "name": info.model_name,
                    "backend": info.backend,
                    "input_size": [info.input_width, info.input_height],
                },
            }
            sinks.append(MqttSink(settings.mqtt, details))
    except BaseException:
        for sink in sinks:
            sink.close()
        raise
    return sinks


def _cmd_bench(settings: Settings, frames: int, warmup: int, output: Path | None) -> int:
    from edgedet.bench import default_output_path, format_report, run_benchmark
    from edgedet.sources.factory import create_source

    # Files are looped and read as fast as possible, so any clip yields `frames` frames.
    source_cfg = settings.source.model_copy(update={"loop": True, "realtime": False})
    detector = _create_detector(settings)
    source = create_source(source_cfg)
    with detector:
        report = run_benchmark(
            settings,
            source,
            detector,
            frames=frames,
            warmup=warmup,
            output=output or default_output_path(detector.info.model_name),
            stop_hook=_install_stop_handlers,
        )
    print(format_report(report))
    return EXIT_OK


def _positive_int(text: str) -> int:
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be > 0")
    return value


def _non_negative_int(text: str) -> int:
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError("must be >= 0")
    return value
