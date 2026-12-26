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


def _load_manifest_for_command(manifest_path: Path, require: bool) -> object | None:
    if not manifest_path.is_file():
        if require:
            _fail(f"manifest file not found: {manifest_path}")
        return None
    try:
        return load_manifest(manifest_path)
    except (ValueError, ValidationError) as exc:
        _fail(f"could not load manifest {manifest_path}: {exc}")


@app.command()
def sample(
    video_ids: Annotated[
        list[str] | None,
        typer.Argument(help="Manifest video ids to sample; omit for every clip."),
    ] = None,
    config_path: Annotated[
        Path, typer.Option("--config", "-c", help="Application config YAML.")
    ] = DEFAULT_CONFIG_PATH,
    manifest_path: Annotated[
        Path, typer.Option("--manifest", "-m", help="Video manifest YAML.")
    ] = DEFAULT_MANIFEST_PATH,
    overwrite: Annotated[
        bool, typer.Option("--overwrite", help="Rewrite existing sampled JPEGs.")
    ] = False,
) -> None:
    """Deterministically sample frames for VLM pre-labeling (``samples.json`` + JPEGs)."""
    from svc.annotate.sampler import sample_manifest

    try:
        config = load_config(config_path)
    except (FileNotFoundError, ValueError, ValidationError) as exc:
        _fail(f"could not load config {config_path}: {exc}")
    manifest = _load_manifest_for_command(manifest_path, require=True)
    assert manifest is not None
    try:
        results = sample_manifest(manifest, config, video_ids=video_ids, overwrite=overwrite)
    except ImportError as exc:
        _fail(f"{exc}\nInstall sampling dependencies with: uv sync --extra count")
    except (FileNotFoundError, ValueError, KeyError, RuntimeError) as exc:
        _fail(str(exc))

    table = Table(title="Frame samples", title_justify="left")
    table.add_column("Video", style="cyan")
    table.add_column("Frames", justify="right")
    table.add_column("Written", justify="right")
    table.add_column("Every (s)", justify="right")
    table.add_column("Samples file")
    for result in results:
        table.add_row(
            result.video_id,
            str(len(result.index.frames)),
            str(result.images_written),
            f"{config.annotate.sample_every_s:g}",
            str(result.samples_path),
        )
    console.print(table)


@app.command()
def prelabel(
    video_ids: Annotated[
        list[str] | None,
        typer.Option("--video", "-V", help="Manifest video id (repeatable); omit for all clips."),
    ] = None,
    config_path: Annotated[
        Path, typer.Option("--config", "-c", help="Application config YAML.")
    ] = DEFAULT_CONFIG_PATH,
    manifest_path: Annotated[
        Path, typer.Option("--manifest", "-m", help="Video manifest YAML.")
    ] = DEFAULT_MANIFEST_PATH,
    limit: Annotated[
        int | None,
        typer.Option("--limit", help="Process at most N sampled frames per clip."),
    ] = None,
    overwrite: Annotated[
        bool, typer.Option("--overwrite", help="Re-run frames that already have a pre-label.")
    ] = False,
    device: Annotated[
        str | None, typer.Option("--device", help="VLM device override: auto, cpu, cuda, 0, ...")
    ] = None,
    quantization: Annotated[
        str | None,
        typer.Option("--quantization", help="VLM quantization override: auto, none, 4bit."),
    ] = None,
    verbose: Annotated[
        bool, typer.Option("--verbose", "-v", help="Print one line per labeled frame.")
    ] = False,
) -> None:
    """Pre-label sampled frames with Qwen2.5-VL and write immutable prelabel JSON files."""
    from svc.annotate.vlm_labeler import QwenVLLabeler, prelabel_video

    try:
        config = load_config(config_path)
    except (FileNotFoundError, ValueError, ValidationError) as exc:
        _fail(f"could not load config {config_path}: {exc}")
    manifest = _load_manifest_for_command(manifest_path, require=True)
    assert manifest is not None

    annotate = config.annotate
    try:
        updates: dict[str, object] = {}
        if device is not None:
            updates["device"] = device
        if quantization is not None:
            updates["quantization"] = quantization
        if updates:
            annotate = annotate.model_copy(update=updates)
    except ValueError as exc:
        _fail(f"invalid option: {exc}")
    if limit is not None and limit < 0:
        _fail("--limit must be >= 0")

    try:
        entries = (
            [manifest.get(video_id) for video_id in video_ids]
            if video_ids
            else list(manifest.videos)
        )
    except KeyError as exc:
        _fail(str(exc))

    if limit is not None and limit == 0:
        _fail("--limit must be >= 1 (nothing to pre-label)")

    try:
        labeler = QwenVLLabeler(annotate)
    except ImportError as exc:
        _fail(f"{exc}\nInstall pre-labeling dependencies with: uv sync --extra annotate")
    outcomes = []
    try:
        for entry in entries:
            try:
                outcome = prelabel_video(
                    entry,
                    data_dir=config.project.data_dir,
                    annotate_config=annotate,
                    overwrite=overwrite,
                    limit=limit,
                    labeler=labeler,
                    verbose=verbose,
                )
            except FileNotFoundError as exc:
                _fail(f"{exc}\nSample frames first with: svc sample {entry.id}")
            except (ImportError, RuntimeError, ValueError) as exc:
                _fail(str(exc))
            outcomes.append(outcome)
    finally:
        labeler.close()

    table = Table(title="Pre-labels", title_justify="left")
    table.add_column("Video", style="cyan")
    table.add_column("Frames", justify="right")
    table.add_column("Written", justify="right")
    table.add_column("Skipped", justify="right")
    table.add_column("Parse failures", justify="right")
    table.add_column("Mean s/frame", justify="right")
    table.add_column("Run info")
    for outcome in outcomes:
        table.add_row(
            outcome.video_id,
            str(outcome.frames_total),
            str(outcome.frames_written),
            str(outcome.frames_skipped),
            str(outcome.parse_failures),
            f"{outcome.mean_latency_s:.2f}",
            str(outcome.run_path),
        )
    console.print(table)


@app.command()
def preview(
    video_ids: Annotated[
        list[str] | None,
        typer.Argument(help="Manifest video ids to render; omit for every clip."),
    ] = None,
    config_path: Annotated[
        Path, typer.Option("--config", "-c", help="Application config YAML.")
    ] = DEFAULT_CONFIG_PATH,
    manifest_path: Annotated[
        Path, typer.Option("--manifest", "-m", help="Video manifest YAML.")
    ] = DEFAULT_MANIFEST_PATH,
    overwrite: Annotated[
        bool, typer.Option("--overwrite", help="Re-render existing previews.")
    ] = False,
) -> None:
    """Render prediction-free clips with only the counting line and IN/OUT labels."""
    from svc.validation.service import ensure_gt_preview

    try:
        config = load_config(config_path)
    except (FileNotFoundError, ValueError, ValidationError) as exc:
        _fail(f"could not load config {config_path}: {exc}")
    manifest = _load_manifest_for_command(manifest_path, require=True)
    assert manifest is not None
    try:
        entries = (
            [manifest.get(video_id) for video_id in video_ids]
            if video_ids
            else list(manifest.videos)
        )
    except KeyError as exc:
        _fail(str(exc))

    for entry in entries:
        try:
            path = ensure_gt_preview(
                entry,
                data_dir=config.project.data_dir,
                overwrite=overwrite,
            )
        except ImportError as exc:
            _fail(f"{exc}\nInstall preview dependencies with: uv sync --extra count")
        except (FileNotFoundError, ValueError, RuntimeError) as exc:
            _fail(str(exc))
        console.print(f"{entry.id}: {path}")


def _print_evaluation_summary(result: object) -> None:
    metrics = result.metrics
    counting = metrics["counting"]["overall"]
    annotation_overall = metrics["annotation"]["overall"]
    speed = metrics["speed"]["aggregate"]
    console.print()
    console.print(
        Text(
            f"Counting: WAPE {counting['wape'] if counting['wape'] is not None else 'n/a'} | "
            f"MAE {counting['mae'] if counting['mae'] is not None else 'n/a'} | "
            f"{counting['pairs']} pairs"
        )
    )
    console.print(
        Text(
            f"Annotation: F1@0.5 {annotation_overall['f1']:.3f} | "
            f"{metrics['annotation']['frames']['evaluated']} evaluated frames | "
            f"acceptance {metrics['annotation']['human_effort']['acceptance_rate']:.3f}"
        )
    )
    if speed and "pipeline_ms" in speed["stages"]:
        pipeline = speed["stages"]["pipeline_ms"]
        console.print(
            Text(
                f"Speed: {pipeline['mean_ms']:.2f} ms/frame ({pipeline['fps']:.1f} FPS), "
                f"{pipeline['frames']} measured frames"
            )
        )
    console.print(f"Metrics: {result.metrics_path}")
    console.print(f"Report:  {result.report_path}")
    timings_path = result.timings_path
    if timings_path is not None:
        console.print(f"Timings: {timings_path}")
    figure_paths = result.figure_paths
    if figure_paths:
        console.print("Figures: " + ", ".join(str(path) for path in figure_paths.values()))


@app.command()
def evaluate(
    config_path: Annotated[
        Path, typer.Option("--config", "-c", help="Application config YAML.")
    ] = DEFAULT_CONFIG_PATH,
    manifest_path: Annotated[
        Path, typer.Option("--manifest", "-m", help="Video manifest YAML.")
    ] = DEFAULT_MANIFEST_PATH,
) -> None:
    """Compute counting error, annotation quality, and speed; write reports/ bundle."""
    from svc.evaluation.report import evaluate_and_report

    try:
        config = load_config(config_path)
    except (FileNotFoundError, ValueError, ValidationError) as exc:
        _fail(f"could not load config {config_path}: {exc}")
    manifest = None
    if manifest_path.is_file():
        manifest = _load_manifest_for_command(manifest_path, require=True)
    elif manifest_path != DEFAULT_MANIFEST_PATH:
        _fail(f"manifest file not found: {manifest_path}")
    try:
        result = evaluate_and_report(config, manifest=manifest)
    except ImportError as exc:
        _fail(f"{exc}\nInstall evaluation dependencies with: uv sync --extra eval")
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        _fail(str(exc))
    _print_evaluation_summary(result)


@app.command()
def report(
    config_path: Annotated[
        Path, typer.Option("--config", "-c", help="Application config YAML.")
    ] = DEFAULT_CONFIG_PATH,
    manifest_path: Annotated[
        Path, typer.Option("--manifest", "-m", help="Video manifest YAML.")
    ] = DEFAULT_MANIFEST_PATH,
) -> None:
    """Regenerate metrics.json, report.md, and figures from current artifacts."""
    evaluate(config_path=config_path, manifest_path=manifest_path)


@app.command()
def ui(
    port: Annotated[int, typer.Option("--port", "-p", help="Streamlit server port.")] = 8501,
    config_path: Annotated[
        Path, typer.Option("--config", "-c", help="Application config YAML.")
    ] = DEFAULT_CONFIG_PATH,
    manifest_path: Annotated[
        Path, typer.Option("--manifest", "-m", help="Video manifest YAML.")
    ] = DEFAULT_MANIFEST_PATH,
) -> None:
    """Launch the Streamlit validation UI (frame labels + count ground truth)."""
    import importlib.util
    import os
    import subprocess
    import sys

    if not 1 <= port <= 65535:
        _fail("--port must be within 1..65535")
    if importlib.util.find_spec("streamlit") is None:
        _fail("Streamlit is not installed. Run: uv sync --extra validate")
    app_file = Path(__file__).resolve().parents[2] / "apps" / "streamlit_app.py"
    if not app_file.is_file():
        _fail(
            f"Streamlit app not found at {app_file}. "
            "Run `python -m streamlit run apps/streamlit_app.py` from the repository root."
        )
    env = os.environ.copy()
    env["SVC_CONFIG"] = str(config_path)
    env["SVC_MANIFEST"] = str(manifest_path)
    console.print(f"Launching Streamlit UI on http://localhost:{port} (Ctrl+C to stop)")
    command = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app_file),
        "--server.port",
        str(port),
        "--server.headless",
        "true",
    ]
    raise typer.Exit(code=subprocess.call(command, env=env, cwd=str(Path.cwd())))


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
