"""Command-line entry point for Smart Video Counter."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, NoReturn

import typer
from pydantic import ValidationError
from rich.console import Console
from rich.table import Table
from rich.text import Text

from svc import __version__
from svc.config import (
    DEFAULT_CONFIG_PATH,
    DEFAULT_MANIFEST_PATH,
    load_config,
    load_manifest,
)
from svc.schemas import AnchorMode, CountingMode, LineConfig

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help=(
        "Smart Video Counter: count objects crossing a line once, then annotate, validate, measure."
    ),
)
console = Console()


def _fail(message: str, code: int = 1) -> NoReturn:
    typer.echo(f"Error: {message}", err=True)
    raise typer.Exit(code=code)


def _parse_classes(value: str | None) -> list[str] | None:
    if value is None:
        return None
    classes = [item.strip() for item in value.split(",") if item.strip()]
    if not classes:
        raise ValueError("--classes must contain at least one class name")
    return list(dict.fromkeys(classes))


def _parse_line(spec: str, line_id: str, in_side: str) -> LineConfig:
    parts = [part.strip() for part in spec.split(",")]
    if len(parts) != 4:
        raise ValueError(f"invalid --line {spec!r}: expected 'x1,y1,x2,y2'")
    try:
        x1, y1, x2, y2 = (float(part) for part in parts)
    except ValueError as exc:
        raise ValueError(f"invalid --line {spec!r}: coordinates must be numbers") from exc
    try:
        return LineConfig(
            id=line_id,
            a=(x1, y1),
            b=(x2, y2),
            in_side=in_side,  # type: ignore[arg-type]
        )
    except ValidationError as exc:
        reason = exc.errors()[0]["msg"] if exc.errors() else str(exc)
        raise ValueError(f"invalid --line {spec!r}: {reason}") from exc


@app.command()
def version() -> None:
    """Print the installed version."""
    typer.echo(__version__)


@app.command()
def count(
    target: Annotated[
        str, typer.Argument(help="Video id from the manifest, or a path to a video file.")
    ],
    config_path: Annotated[
        Path, typer.Option("--config", "-c", help="Application config YAML.")
    ] = DEFAULT_CONFIG_PATH,
    manifest_path: Annotated[
        Path, typer.Option("--manifest", "-m", help="Video manifest YAML.")
    ] = DEFAULT_MANIFEST_PATH,
    line: Annotated[
        list[str] | None,
        typer.Option(
            "--line",
            help="Counting line 'x1,y1,x2,y2' in normalized [0,1] coordinates (repeatable). "
            "Only for raw video paths, not manifest ids.",
        ),
    ] = None,
    classes: Annotated[
        str | None,
        typer.Option(
            "--classes", help="Comma-separated target classes; overrides manifest/config."
        ),
    ] = None,
    mode: Annotated[
        str | None,
        typer.Option("--mode", help="Counting mode override: unique or events."),
    ] = None,
    anchor: Annotated[
        str | None,
        typer.Option("--anchor", help="Anchor override: bottom_center or center."),
    ] = None,
    in_side: Annotated[
        str,
        typer.Option(
            "--in-side",
            help="For --line: side of A->B that means IN ('positive' = left side, or 'negative').",
        ),
    ] = "positive",
    output_dir: Annotated[
        Path | None,
        typer.Option("--output-dir", help="Root output directory (default: <data_dir>/outputs)."),
    ] = None,
    no_overlay: Annotated[
        bool, typer.Option("--no-overlay", help="Skip rendering the annotated overlay video.")
    ] = False,
    device: Annotated[
        str | None,
        typer.Option("--device", help="Inference device override: auto, cpu, cuda, 0, ..."),
    ] = None,
    warmup: Annotated[
        int | None,
        typer.Option(
            "--warmup", help="Frames excluded from speed statistics (default from config)."
        ),
    ] = None,
    verbose: Annotated[
        bool, typer.Option("--verbose", "-v", help="Print progress and timing details.")
    ] = False,
) -> None:
    """Count objects crossing a counting line in one video.

    TARGET can be a video id from the manifest (which provides the video path, line,
    classes, and optional SHA-256), or a direct path to a video file. For a raw file,
    provide at least one --line; target classes default to config.detector.classes.
    """
    from svc.counting.pipeline import count_video

    if warmup is not None and warmup < 0:
        _fail("--warmup must be >= 0")

    try:
        config = load_config(config_path)
    except (FileNotFoundError, ValueError, ValidationError) as exc:
        _fail(f"could not load config {config_path}: {exc}")

    manifest = None
    if manifest_path.is_file():
        try:
            manifest = load_manifest(manifest_path)
        except (ValueError, ValidationError) as exc:
            _fail(f"could not load manifest {manifest_path}: {exc}")
    elif manifest_path != DEFAULT_MANIFEST_PATH and manifest_path.exists():
        _fail(f"manifest path is not a file: {manifest_path}")

    try:
        class_override = _parse_classes(classes)
    except ValueError as exc:
        _fail(str(exc))

    entry = None
    if manifest is not None:
        try:
            entry = manifest.get(target)
        except KeyError:
            entry = None

    if entry is not None:
        if line:
            _fail(
                "--line cannot be combined with a manifest video id; "
                "edit the manifest or pass a direct video path instead"
            )
        video_path = Path(entry.path)
        lines = list(entry.lines)
        target_classes = class_override or list(entry.classes)
        video_id = entry.id
        expected_sha256 = entry.sha256
    else:
        video_path = Path(target)
        if not video_path.is_file():
            hint = (
                f"{target!r} is not a video id in {manifest_path}"
                if manifest is not None
                else (
                    f"{target!r} is not an existing video file and manifest "
                    f"{manifest_path} was not found"
                )
            )
            _fail(hint)
        if not line:
            _fail(
                "a direct video path needs at least one --line 'x1,y1,x2,y2' "
                "(normalized coordinates), unless the file is listed in the manifest"
            )
        parsed_lines: list[LineConfig] = []
        for index, spec in enumerate(line):
            line_id = "main" if index == 0 else f"line_{index + 1}"
            try:
                parsed_lines.append(_parse_line(spec, line_id, in_side))
            except ValueError as exc:
                _fail(str(exc))
        lines = parsed_lines
        target_classes = class_override or list(config.detector.classes)
        video_id = video_path.stem
        expected_sha256 = None

    try:
        counting_updates: dict[str, object] = {}
        if mode is not None:
            counting_updates["mode"] = CountingMode(mode)
        if anchor is not None:
            counting_updates["anchor"] = AnchorMode(anchor)
        config_updates: dict[str, object] = {}
        if counting_updates:
            config_updates["counting"] = config.counting.model_copy(update=counting_updates)
        if device is not None:
            config_updates["detector"] = config.detector.model_copy(update={"device": device})
        if config_updates:
            config = config.model_copy(update=config_updates)
    except ValueError as exc:
        _fail(f"invalid option: {exc}")

    output_root = (
        output_dir if output_dir is not None else Path(config.project.data_dir) / "outputs"
    )
    try:
        outcome = count_video(
            video_path,
            lines=lines,
            classes=target_classes,
            config=config,
            output_root=output_root,
            video_id=video_id,
            save_overlay=False if no_overlay else None,
            expected_sha256=expected_sha256,
            warmup_frames=warmup,
            verbose=verbose,
        )
    except ImportError as exc:
        _fail(f"{exc}\nInstall counting dependencies with: uv sync --extra count")
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        _fail(str(exc))

    _print_summary(outcome)


def _print_summary(outcome: object) -> None:
    # Imported lazily only for type-free printing; count_video returns CountVideoResult.
    video_id = outcome.video_id
    result = outcome.result
    speed = outcome.speed
    frames = outcome.frames_processed

    table = Table(title=f"Counts - {video_id}", title_justify="left")
    table.add_column("Line", style="cyan")
    table.add_column("Class", style="magenta")
    table.add_column("IN", justify="right")
    table.add_column("OUT", justify="right")
    table.add_column("Total", justify="right", style="bold")
    for line_id, per_class in result.counts.items():
        if not per_class:
            table.add_row(line_id, "(none)", "0", "0", "0")
        for label, class_count in per_class.items():
            table.add_row(
                line_id,
                label,
                str(class_count.in_count),
                str(class_count.out_count),
                str(class_count.total),
            )

    console.print()
    console.print(table)

    stages = speed.get("stages", {}) if isinstance(speed, dict) else {}
    pipeline_stats = stages.get("pipeline_ms")
    total_stats = stages.get("total_ms")
    if pipeline_stats and pipeline_stats.get("frames", 0) > 0:
        console.print(
            Text(
                f"Frames: {frames} | YOLOv8 + ByteTrack + count: "
                f"{pipeline_stats['mean_ms']:.2f} ms/frame, {pipeline_stats['fps']:.1f} FPS "
                f"(p50 {pipeline_stats['p50_ms']:.2f}, p95 {pipeline_stats['p95_ms']:.2f}; "
                f"{speed.get('warmup_frames_excluded', 0)} warm-up frames excluded, "
                f"{pipeline_stats['frames']} measured)"
            )
        )
    if total_stats and total_stats.get("frames", 0) > 0:
        console.print(
            f"End-to-end incl. decode + overlay: {total_stats['mean_ms']:.1f} ms/frame "
            f"({total_stats['fps']:.1f} FPS)"
        )

    overlay_path = outcome.overlay_path
    output_dir = outcome.output_dir
    console.print(f"Outputs: {output_dir}")
    console.print(f"  events.jsonl  {outcome.events_path}")
    console.print(f"  counts.json   {outcome.counts_path}")
    console.print(f"  timings.csv   {outcome.timings_path}")
    console.print(f"  overlay.mp4   {overlay_path if overlay_path is not None else '(disabled)'}")


if __name__ == "__main__":
    app()
