from __future__ import annotations

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from svc.cli import _parse_classes, _parse_line, app
from svc.schemas import LineConfig

runner = CliRunner()


def test_version_and_help() -> None:
    version_result = runner.invoke(app, ["version"])
    assert version_result.exit_code == 0
    assert version_result.stdout.strip() == "0.1.0"

    help_result = runner.invoke(app, ["--help"])
    assert help_result.exit_code == 0
    for command in (
        "count",
        "sample",
        "prelabel",
        "preview",
        "evaluate",
        "report",
        "ui",
        "version",
    ):
        assert command in help_result.stdout


def test_parse_line_valid_and_invalid() -> None:
    line = _parse_line("0.5, 0.1, 0.5, 0.9", "main", "negative")
    assert line == LineConfig(id="main", a=(0.5, 0.1), b=(0.5, 0.9), in_side="negative")

    with pytest.raises(ValueError, match="expected 'x1,y1,x2,y2'"):
        _parse_line("0.5,0.1,0.5", "main", "positive")
    with pytest.raises(ValueError, match="coordinates must be numbers"):
        _parse_line("a,b,c,d", "main", "positive")
    with pytest.raises(ValueError, match="identical endpoints"):
        _parse_line("0.5,0.5,0.5,0.5", "main", "positive")
    with pytest.raises(ValueError, match="normalized coordinates"):
        _parse_line("0.5,0.1,1.5,0.9", "main", "positive")


def test_parse_classes() -> None:
    assert _parse_classes(None) is None
    assert _parse_classes("person, car, person") == ["person", "car"]
    with pytest.raises(ValueError, match="at least one"):
        _parse_classes(" , ")


def test_count_missing_target_fails_cleanly() -> None:
    # Default config/manifest paths exist relative to the repo root; pytest runs there.
    result = runner.invoke(app, ["count", "does-not-exist.mp4"])
    assert result.exit_code == 1
    assert "Error:" in result.output

    result = runner.invoke(app, ["count", "does-not-exist.mp4", "--line", "0.5,0.1,0.5,0.9"])
    assert result.exit_code == 1
    assert "Error:" in result.output


def test_count_invalid_mode_fails_cleanly(tmp_path) -> None:
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"not really a video")
    result = runner.invoke(
        app,
        [
            "count",
            str(video),
            "--line",
            "0.5,0.1,0.5,0.9",
            "--mode",
            "sideways",
        ],
    )
    assert result.exit_code == 1
    assert "invalid option" in result.output


def test_validation_error_is_value_error() -> None:
    with pytest.raises(ValidationError):
        LineConfig(id="main", a=(0.5, 0.1), b=(0.5, 0.9), in_side="left")  # type: ignore[arg-type]


def test_sample_prelabel_and_preview_require_existing_manifest(tmp_path) -> None:
    missing = str(tmp_path / "missing.yaml")
    for command in ("sample", "prelabel", "preview"):
        result = runner.invoke(app, [command, "--manifest", missing])
        assert result.exit_code == 1
        assert "manifest file not found" in result.output

    result = runner.invoke(
        app,
        [
            "prelabel",
            "--manifest",
            "data/manifests/videos.example.yaml",
            "--limit",
            "0",
        ],
    )
    assert result.exit_code == 1
    assert "--limit" in result.output


def test_evaluate_writes_report_in_isolated_project(tmp_path) -> None:
    from pathlib import Path

    import yaml

    from svc.config import load_config

    root = Path(__file__).resolve().parents[2]
    config = load_config(root / "configs" / "default.yaml")
    data = config.model_copy(
        update={
            "project": config.project.model_copy(
                update={
                    "data_dir": str(tmp_path / "data"),
                    "reports_dir": str(tmp_path / "reports"),
                }
            )
        }
    )
    config_file = tmp_path / "config.yaml"
    config_file.write_text(yaml.safe_dump(data.model_dump(mode="json")), encoding="utf-8")

    result = runner.invoke(
        app,
        [
            "evaluate",
            "--config",
            str(config_file),
            "--manifest",
            str(root / "data" / "manifests" / "videos.example.yaml"),
        ],
    )
    assert result.exit_code == 0, result.output
    assert (tmp_path / "reports" / "metrics.json").is_file()
    assert (tmp_path / "reports" / "report.md").is_file()
    assert "Counting:" in result.output


def test_evaluate_missing_manifest_option_fails_when_explicit(tmp_path) -> None:
    missing = tmp_path / "nope.yaml"
    result = runner.invoke(app, ["evaluate", "--manifest", str(missing)])
    assert result.exit_code == 1
    assert "Error:" in result.output
