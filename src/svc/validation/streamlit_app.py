"""Streamlit validation app: review VLM pre-labels and confirm count ground truth.

Run from the repository root::

    .venv\\Scripts\\python.exe -m streamlit run apps/streamlit_app.py

The UI only reads/writes JSON artifacts. It never runs a model: counting overlays
and the prediction-free ``gt_preview`` video are produced by CLI commands
(``svc count``, ``svc preview``) or rendered on demand from cached artifacts.
"""

from __future__ import annotations

import base64
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import streamlit as st
import streamlit.components.v1 as components
from pydantic import ValidationError

from svc.annotate.sampler import load_sample_index, resolve_sample_image_paths
from svc.config import (
    DEFAULT_CONFIG_PATH,
    DEFAULT_MANIFEST_PATH,
    AppConfig,
    load_config,
    load_manifest,
)
from svc.detection.frame import detect_frame
from svc.schemas import (
    AnnotationObject,
    PrelabelFrame,
    ReviewedFrame,
    ReviewStatus,
    VideoManifestEntry,
)
from svc.validation import service, store
from svc.video import probe_video

_COMPONENT_DIR = Path(__file__).resolve().parent / "box_editor"
_box_editor = components.declare_component("svc_box_editor", path=str(_COMPONENT_DIR))

_STATUS_BADGE = {
    ReviewStatus.ACCEPTED: "accepted",
    ReviewStatus.CORRECTED: "corrected",
    ReviewStatus.SKIPPED: "skipped",
}


@dataclass
class BoxEditResult:
    objects: list[AnnotationObject]
    from_editor: bool
    error: str | None = None


# ---------------------------------------------------------------------------
# Pure helpers (unit-testable without a Streamlit runtime)
# ---------------------------------------------------------------------------


def frame_seed_objects(
    prelabel: PrelabelFrame,
    reviewed: ReviewedFrame | None,
    *,
    reset_to_prelabel: bool = False,
) -> list[AnnotationObject]:
    """Boxes shown when a sample is first opened in the editor."""
    if reset_to_prelabel or reviewed is None or reviewed.status is ReviewStatus.SKIPPED:
        return list(prelabel.objects)
    return list(reviewed.objects)


def parse_editor_value(
    state: Any, *, nonce: str, fallback: list[AnnotationObject]
) -> BoxEditResult:
    """Validate the component payload, ignoring stale values from another frame."""
    if not isinstance(state, dict):
        return BoxEditResult(fallback, from_editor=False)
    if str(state.get("nonce", "")) != nonce:
        # A late message from the previous sample (or before the first render).
        return BoxEditResult(fallback, from_editor=False)
    raw_boxes = state.get("boxes")
    if not isinstance(raw_boxes, list):
        return BoxEditResult(fallback, from_editor=False)
    objects: list[AnnotationObject] = []
    for raw in raw_boxes:
        if not isinstance(raw, dict):
            return BoxEditResult(fallback, from_editor=False, error="malformed box payload")
        try:
            objects.append(
                AnnotationObject.model_validate(
                    {"label": raw.get("label"), "bbox": raw.get("bbox")}
                )
            )
        except ValidationError as exc:
            return BoxEditResult(
                fallback, from_editor=False, error=f"invalid box: {exc.errors()[0]['msg']}"
            )
    return BoxEditResult(objects, from_editor=True)


def next_pending_frame(current: int, pending: list[int]) -> int | None:
    """Next unreviewed frame after ``current`` (wrapping around), if any."""
    if not pending:
        return None
    later = [frame for frame in pending if frame > current]
    if later:
        return later[0]
    return pending[0]


def image_data_uri(path: Path) -> str | None:
    if not path.is_file():
        return None
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def _image_paths(data_dir: Path, video_id: str) -> dict[int, Path]:
    try:
        index = load_sample_index(data_dir / "frames" / video_id / "samples.json")
    except (FileNotFoundError, ValueError):
        return {}
    return {
        sample.frame_index: path for sample, path in resolve_sample_image_paths(index, data_dir)
    }


def _frame_format(frame_index: int, fps: float, reviewed: dict[int, ReviewedFrame]) -> str:
    review = reviewed.get(frame_index)
    status = _STATUS_BADGE[review.status] if review is not None else "pending"
    marker = "✓" if review is not None else "•"
    return f"{marker} frame {frame_index} · {frame_index / fps:.1f}s · {status}"


def _go_to(key: str, frame_index: int) -> None:
    st.session_state[key] = int(frame_index)


# ---------------------------------------------------------------------------
# Sidebar / bootstrap
# ---------------------------------------------------------------------------


def _load_context() -> tuple[AppConfig, Any] | None:
    with st.sidebar:
        st.header("Project")
        config_path = st.text_input(
            "Config", value=os.environ.get("SVC_CONFIG", str(DEFAULT_CONFIG_PATH))
        )
        manifest_path = st.text_input(
            "Manifest", value=os.environ.get("SVC_MANIFEST", str(DEFAULT_MANIFEST_PATH))
        )
        try:
            config = load_config(config_path)
            manifest = load_manifest(manifest_path)
        except (FileNotFoundError, ValueError, ValidationError) as exc:
            st.error(f"Could not load project files: {exc}")
            return None
        reviewer = st.text_input(
            "Reviewer name",
            value=str(st.session_state.get("svc_reviewer", "reviewer")),
            help="Stored in every reviewed frame and count GT file.",
        )
        st.session_state["svc_reviewer"] = reviewer.strip()
        if not reviewer.strip():
            st.warning("Enter a reviewer name before saving.")
        st.divider()
        st.caption(
            f"Data dir: `{config.project.data_dir}`  \n"
            f"Clips in manifest: {len(manifest.videos)}  \n"
            f"Reviewed clips with count GT: {len(store.list_count_ground_truth_ids(config.project.data_dir))}"
        )
        st.caption(
            "Pre-labels are immutable; review writes only to `reviewed/` and `ground_truth/`."
        )
    return config, manifest


# ---------------------------------------------------------------------------
# Tab 1 — frame labels
# ---------------------------------------------------------------------------


def _save_and_advance(
    data_dir: Path,
    video_id: str,
    prelabel: PrelabelFrame,
    *,
    objects: list[AnnotationObject],
    reviewer: str,
    review_seconds: float,
    status: ReviewStatus,
) -> None:
    """Persist one review decision and jump to the next pending frame."""
    if status is ReviewStatus.SKIPPED:
        service.save_skip(data_dir, prelabel, reviewer=reviewer, review_seconds=review_seconds)
        verb = "Skipped"
    else:
        saved = service.save_review_decision(
            data_dir,
            prelabel,
            objects=objects,
            reviewer=reviewer,
            review_seconds=review_seconds,
            force_corrected=status is ReviewStatus.CORRECTED,
        )
        verb = "Accepted" if saved.status is ReviewStatus.ACCEPTED else "Corrected"
    st.session_state.pop(f"svc_t0::{video_id}::{prelabel.frame_index}", None)
    st.session_state.pop(f"svc_reset_flag::{prelabel.sample_id}", None)
    progress = service.review_progress(data_dir, video_id)
    target = next_pending_frame(prelabel.frame_index, progress.pending_frames)
    if target is None:
        st.session_state["svc_flash"] = (
            f"{verb} frame {prelabel.frame_index}. All sampled frames for `{video_id}` are reviewed."
        )
    else:
        st.session_state["svc_flash"] = (
            f"{verb} frame {prelabel.frame_index} ({review_seconds:.1f}s). "
            f"Next unreviewed: frame {target}."
        )
        st.session_state[f"svc_current::{video_id}"] = target


def _render_frame_tab(config: AppConfig, manifest: Any) -> None:
    data_dir = Path(config.project.data_dir)
    reviewer = st.session_state.get("svc_reviewer", "")

    prelabel_ids = store.discovered_prelabel_video_ids(data_dir)
    if not prelabel_ids:
        st.info(
            "No pre-labels found yet. Run these commands from the repository root:\n\n"
            "```\nsvc sample\nsvc prelabel --device cpu\n```\n\n"
            "Then reload this page."
        )
        return

    entries = {entry.id: entry for entry in manifest.videos}
    clip_options = [video_id for video_id in entries if video_id in prelabel_ids]
    clip_options += [video_id for video_id in prelabel_ids if video_id not in entries]
    if not clip_options:
        st.info("Pre-labels exist, but none match the manifest clips.")
        return

    flash = st.session_state.pop("svc_flash", None)
    if flash:
        st.success(flash)

    video_id = st.selectbox(
        "Clip", clip_options, key="svc_annotation_clip", format_func=lambda v: f"{v}"
    )
    entry: VideoManifestEntry | None = entries.get(video_id)
    if entry is None:
        st.error(f"Clip `{video_id}` is not in the manifest; cannot determine labels.")
        return

    prelabels = store.list_prelabels(data_dir, video_id)
    if not prelabels:
        st.info(
            f"No pre-label JSON files for `{video_id}` yet. Run `svc prelabel --video {video_id}`."
        )
        return
    by_frame = {frame.frame_index: frame for frame in prelabels}
    reviewed = {frame.frame_index: frame for frame in store.list_reviewed(data_dir, video_id)}
    progress = service.review_progress(data_dir, video_id, prelabels)
    fps = float(entry.fps or 30.0)

    cols = st.columns(5)
    cols[0].metric("Samples", progress.total)
    cols[1].metric("Pending", progress.pending)
    cols[2].metric("Accepted", progress.accepted)
    cols[3].metric("Corrected", progress.corrected)
    cols[4].metric("Skipped", progress.skipped)
    st.progress(min(1.0, max(0.0, progress.completion_rate)))

    all_frames = [frame.frame_index for frame in prelabels]
    current_key = f"svc_current::{video_id}"
    current = st.session_state.get(current_key)
    if not isinstance(current, int) or current not in by_frame:
        current = progress.pending_frames[0] if progress.pending_frames else all_frames[0]
        st.session_state[current_key] = current

    nav = st.columns([1, 1, 2.2, 1, 1])
    if nav[0].button("◀ Previous", use_container_width=True):
        index = all_frames.index(current)
        _go_to(current_key, all_frames[(index - 1) % len(all_frames)])
        st.rerun()
    if nav[1].button("Next ▶", use_container_width=True):
        index = all_frames.index(current)
        _go_to(current_key, all_frames[(index + 1) % len(all_frames)])
        st.rerun()
    selected = nav[2].selectbox(
        "Sampled frame",
        all_frames,
        index=all_frames.index(current),
        format_func=lambda frame_index: _frame_format(frame_index, fps, reviewed),
        key=f"svc_select::{video_id}::{current}",
        label_visibility="collapsed",
    )
    if selected != current:
        _go_to(current_key, int(selected))
        st.rerun()
    next_unreviewed = next_pending_frame(current, progress.pending_frames)
    if nav[3].button(
        "Next unreviewed",
        use_container_width=True,
        disabled=not progress.pending_frames,
    ):
        if next_unreviewed is not None:
            _go_to(current_key, next_unreviewed)
        st.rerun()
    if nav[4].button(
        "Reload", use_container_width=True, help="Detect all people and cars again on this frame."
    ):
        st.session_state["svc_detect"] = by_frame[current].sample_id

    prelabel = by_frame[current]
    review = reviewed.get(current)
    image_paths = _image_paths(data_dir, video_id)
    image_path = image_paths.get(current)
    if image_path is None:
        candidate = Path(prelabel.image)
        image_path = candidate if candidate.is_file() else None
    data_uri = image_data_uri(image_path) if image_path is not None else None

    detected_key = f"svc_detected::{prelabel.sample_id}"
    if st.session_state.pop("svc_detect", None) == prelabel.sample_id and image_path is not None:
        try:
            with st.spinner("Detecting people and cars..."):
                st.session_state[detected_key] = detect_frame(image_path, entry.classes, config)
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            st.error(f"Detection failed: {exc}")
        else:
            counter_key = f"svc_reset_counter::{prelabel.sample_id}"
            st.session_state[counter_key] = int(st.session_state.get(counter_key, 0)) + 1

    left, right = st.columns([3, 1.15], gap="large")
    with right:
        st.subheader("Provenance")
        source = prelabel.source
        latency_label = f"{source.latency_s:.2f}s" if source.latency_s is not None else "n/a"
        st.markdown(
            f"- **Sample:** `{prelabel.sample_id}` · frame {prelabel.frame_index} · "
            f"{prelabel.timestamp_s:.2f}s\n"
            f"- **Model:** `{source.model}`\n"
            f"- **Revision:** `{source.revision or 'n/a'}`\n"
            f"- **Prompt:** `{source.prompt_version}` · seed `{source.seed}`\n"
            f"- **Quantization / device:** `{source.quantization or 'n/a'}` / `{source.device or 'n/a'}`\n"
            f"- **Coordinate mode:** `{source.coordinate_mode or 'n/a'}` · "
            f"retries `{source.retries}`\n"
            f"- **VLM latency:** {latency_label}"
        )
        if not prelabel.parse_ok:
            st.warning(
                "The VLM response had parse problems (invalid or dropped boxes). "
                "Verify this frame carefully and add any missing boxes."
            )
        with st.expander("Raw VLM response"):
            st.code(prelabel.raw_response or "(empty)", language="json")

        st.subheader("Rules")
        st.caption(
            f"Whole-frame check: box every visible {', '.join(entry.classes)} at least ~20 px tall "
            "in the 720p frame with a tight box, no duplicates, labels from the fixed list. "
            "Ignore tiny distant blobs under 20 px. Empty frames are valid."
        )
        st.caption(service.line_label_legend(entry))

        if review is not None:
            st.info(
                f"Already saved as **{review.status.value}** by `{review.reviewer}`. "
                "Saving again overwrites this reviewed JSON."
            )

        if data_uri is None:
            st.error(
                "Frame image not found. Re-run `svc sample --overwrite` to restore sampled JPEGs."
                + (f" Expected: `{image_path}`" if image_path is not None else "")
            )

    with left:
        box_for_seed = frame_seed_objects(
            prelabel,
            review,
            reset_to_prelabel=bool(st.session_state.get(f"svc_reset_flag::{prelabel.sample_id}")),
        )
        detected = st.session_state.get(detected_key)
        if detected is not None:
            box_for_seed = detected
            summary = " · ".join(
                f"{sum(obj.label == label for obj in detected)} {label}" for label in entry.classes
            )
            st.success(f"Predicted on this frame: {summary}")
        reset_counter_key = f"svc_reset_counter::{prelabel.sample_id}"
        reset_counter = int(st.session_state.get(reset_counter_key, 0))
        sample_key = f"{prelabel.sample_id}::{reset_counter}"
        editor_key = f"svc_editor::{sample_key}"
        seed_payload = [
            {"label": obj.label, "bbox": [round(value, 6) for value in obj.bbox]}
            for obj in box_for_seed
        ]
        state = _box_editor(
            image=data_uri,
            image_width=int(prelabel.frame_size[0]),
            image_height=int(prelabel.frame_size[1]),
            labels=list(entry.classes),
            boxes=seed_payload,
            nonce=sample_key,
            key=editor_key,
            default=None,
        )
        result = parse_editor_value(state, nonce=sample_key, fallback=box_for_seed)
        if result.error:
            st.error(
                f"Editor payload rejected ({result.error}); showing the saved/pre-label boxes."
            )
        objects = result.objects
        modified = not service.objects_equal(prelabel.objects, objects)
        st.caption(
            f"Editor: **{len(objects)} boxes** · "
            + (
                "differs from the pre-label → **Save corrections**"
                if modified
                else "identical to the pre-label → **Accept unchanged**"
            )
            + (
                " (waiting for editor sync…)"
                if data_uri is not None and not result.from_editor and state is not None
                else ""
            )
        )

        timer_key = f"svc_t0::{video_id}::{prelabel.frame_index}"
        if timer_key not in st.session_state:
            st.session_state[timer_key] = time.time()

        actions = st.columns(3)
        can_write = bool(reviewer) and data_uri is not None
        if actions[0].button(
            "✓ Accept unchanged (A)",
            type="primary" if not modified else "secondary",
            use_container_width=True,
            disabled=not can_write or modified,
            help="Save status=accepted (boxes must be identical to the pre-label).",
        ):
            elapsed = max(0.0, time.time() - float(st.session_state.pop(timer_key, time.time())))
            _save_and_advance(
                data_dir,
                video_id,
                prelabel,
                objects=list(prelabel.objects),
                reviewer=reviewer,
                review_seconds=elapsed,
                status=ReviewStatus.ACCEPTED,
            )
            st.rerun()
        if actions[1].button(
            "💾 Save corrections (S)",
            use_container_width=True,
            disabled=not can_write or not modified,
            help="Save status=corrected with the edited boxes (empty list allowed).",
        ):
            elapsed = max(0.0, time.time() - float(st.session_state.pop(timer_key, time.time())))
            _save_and_advance(
                data_dir,
                video_id,
                prelabel,
                objects=objects,
                reviewer=reviewer,
                review_seconds=elapsed,
                status=ReviewStatus.CORRECTED,
            )
            st.rerun()
        if actions[2].button(
            "⏭ Skip frame",
            use_container_width=True,
            disabled=not can_write,
            help="Save status=skipped; excluded from annotation quality metrics.",
        ):
            elapsed = max(0.0, time.time() - float(st.session_state.pop(timer_key, time.time())))
            _save_and_advance(
                data_dir,
                video_id,
                prelabel,
                objects=[],
                reviewer=reviewer,
                review_seconds=elapsed,
                status=ReviewStatus.SKIPPED,
            )
            st.rerun()

        def _reset_editor() -> None:
            st.session_state[reset_counter_key] = reset_counter + 1
            st.session_state.pop(detected_key, None)
            st.session_state[f"svc_reset_flag::{prelabel.sample_id}"] = True

        st.button(
            "↺ Reset boxes to the pre-label",
            on_click=_reset_editor,
            help="Discard unsaved edits and reload this sample's pre-label boxes.",
        )


# ---------------------------------------------------------------------------
# Tab 2 — count ground truth
# ---------------------------------------------------------------------------


def _render_count_tab(config: AppConfig, manifest: Any) -> None:
    data_dir = Path(config.project.data_dir)
    reviewer = st.session_state.get("svc_reviewer", "")
    gt_ids = set(store.list_count_ground_truth_ids(data_dir))
    clip_ids = [entry.id for entry in manifest.videos]
    video_id = st.selectbox(
        "Clip",
        clip_ids,
        key="svc_count_clip",
        format_func=lambda v: f"{v} {'✓' if v in gt_ids else '•'}",
    )
    entry: VideoManifestEntry = manifest.get(video_id)
    line = entry.primary_line_config
    existing = store.load_count_ground_truth(data_dir, video_id)
    prediction = store.load_counts(data_dir, video_id)
    reveal_key = f"svc_reveal::{video_id}"

    st.caption(service.line_label_legend(entry))
    st.markdown(
        "**Protocol — count first, reveal later.** Watch the clip with the counting line only "
        "(no boxes, no counters), count each crossing per class and direction, enter the numbers, "
        "and only then reveal the model prediction. You may still correct your numbers before saving."
    )

    left, right = st.columns([1.25, 1.0], gap="large")
    with left:
        st.subheader("1 · Watch the clip")
        preview_path = service.gt_preview_path(data_dir, video_id)
        if preview_path.is_file():
            st.video(str(preview_path))
            st.caption(
                "Raw clip + counting line only (no detections, no counters). Cached preview."
            )
        else:
            raw_path = Path(entry.path)
            if raw_path.is_file():
                st.video(str(raw_path))
                st.caption(
                    "Raw clip without the line overlay. Render the line-only preview to avoid "
                    "mentally drawing the line yourself."
                )
            else:
                st.error(f"Raw clip not found: `{raw_path}`")
            if st.button(
                "Render line-only preview (no predictions)", disabled=not raw_path.is_file()
            ):
                try:
                    with st.spinner("Encoding the line-only preview…"):
                        service.ensure_gt_preview(entry, data_dir=data_dir, overwrite=True)
                    st.rerun()
                except ImportError as exc:
                    st.error(f"{exc}\nInstall with `uv sync --extra count`.")
                except (ValueError, RuntimeError, FileNotFoundError) as exc:
                    st.error(str(exc))
        st.caption(
            f"IN side: `{line.in_side}` · line `{line.id}` "
            f"A=({line.a[0]:.2f}, {line.a[1]:.2f}) → B=({line.b[0]:.2f}, {line.b[1]:.2f}). "
            "GT is the primary line only."
        )

    with right:
        st.subheader("2 · Enter verified counts")
        entered: dict[str, dict[str, int]] = {}
        for label in entry.classes:
            existing_class = (
                existing.counts.get(line.id, {}).get(label) if existing is not None else None
            )
            in_key = f"svc_gt::{video_id}::{line.id}::{label}::in"
            out_key = f"svc_gt::{video_id}::{line.id}::{label}::out"
            if in_key not in st.session_state:
                st.session_state[in_key] = int(existing_class.in_count) if existing_class else 0
            if out_key not in st.session_state:
                st.session_state[out_key] = int(existing_class.out_count) if existing_class else 0
            cols = st.columns([1.2, 1, 1, 0.8])
            cols[0].markdown(f"**{label}**")
            in_value = cols[1].number_input(
                "IN", min_value=0, step=1, key=in_key, label_visibility="collapsed"
            )
            out_value = cols[2].number_input(
                "OUT", min_value=0, step=1, key=out_key, label_visibility="collapsed"
            )
            cols[3].markdown(f"= **{int(in_value) + int(out_value)}**")
            entered[label] = {"in": int(in_value), "out": int(out_value)}
        st.caption("Columns: class · IN count · OUT count · total")

        notes_key = f"svc_gt_notes::{video_id}"
        if notes_key not in st.session_state:
            st.session_state[notes_key] = existing.notes if existing and existing.notes else ""
        notes = st.text_area(
            "Verification notes (optional)",
            key=notes_key,
            height=70,
            placeholder="e.g. occluded at 0:11, one continuous person; skipped edge object.",
        )

        reveal_clicked = st.button(
            "👁 Reveal prediction" if not st.session_state.get(reveal_key) else "Hide prediction",
            use_container_width=True,
        )
        if reveal_clicked:
            st.session_state[reveal_key] = not st.session_state.get(reveal_key, False)
            st.rerun()

        if st.session_state.get(reveal_key, False):
            if prediction is None:
                st.info(
                    f"No prediction yet for `{video_id}`. Run `svc count --video {video_id}` first "
                    "to compare. Your counts can still be saved."
                )
            else:
                st.markdown("**Prediction vs your current counts**")
                rows = []
                for label in entry.classes:
                    pred = prediction.counts.get(line.id, {}).get(label)
                    pred_in = pred.in_count if pred else 0
                    pred_out = pred.out_count if pred else 0
                    mine_in = entered[label]["in"]
                    mine_out = entered[label]["out"]
                    rows.append(
                        {
                            "class": label,
                            "pred IN": pred_in,
                            "pred OUT": pred_out,
                            "pred total": pred_in + pred_out,
                            "my IN": mine_in,
                            "my OUT": mine_out,
                            "my total": mine_in + mine_out,
                            "error (mine - pred)": (mine_in + mine_out) - (pred_in + pred_out),
                        }
                    )
                st.dataframe(rows, hide_index=True, use_container_width=True)
                st.caption(
                    "The model's numbers are shown only for comparison. Saving always writes "
                    "the counts entered above."
                )

        if existing is not None:
            st.info(
                f"Saved GT by `{existing.verified_by}` at "
                f"{existing.verified_at.isoformat() if existing.verified_at else 'n/a'} "
                f"(mode `{existing.mode.value}`). Saving overwrites it."
            )

        if st.button(
            "💾 Save verified count GT",
            type="primary",
            use_container_width=True,
            disabled=not reviewer,
            help="Persist data/ground_truth/counts/<video_id>.json",
        ):
            try:
                saved = service.save_count_ground_truth(
                    data_dir,
                    video_id=video_id,
                    counts={line.id: entered},
                    reviewer=reviewer,
                    notes=notes,
                    mode=config.counting.mode.value,
                    entry=entry,
                )
            except (ValueError, ValidationError) as exc:
                st.error(f"Could not save count GT: {exc}")
            else:
                st.success(
                    f"Saved count GT for `{video_id}` → `{store.count_gt_path(data_dir, video_id)}` "
                    f"(verified by `{saved.verified_by}`)."
                )
        if not reviewer:
            st.caption("Enter a reviewer name in the sidebar to enable saving.")


# ---------------------------------------------------------------------------
# Tab 3 — detected video
# ---------------------------------------------------------------------------


def _render_video_tab(config: AppConfig, manifest: Any) -> None:
    data_dir = Path(config.project.data_dir)
    video_id = st.selectbox("Clip", [entry.id for entry in manifest.videos], key="svc_video_clip")
    entry: VideoManifestEntry = manifest.get(video_id)
    output_dir = data_dir / "outputs" / video_id
    overlay = output_dir / "overlay.mp4"
    raw = Path(entry.path)

    if st.button("Detect and count this video", type="primary", disabled=not raw.is_file()):
        from svc.counting.pipeline import count_video

        try:
            probe_video(raw)
            with st.spinner("Analysing every frame (several minutes on CPU)..."):
                count_video(
                    raw,
                    lines=entry.lines,
                    classes=entry.classes,
                    config=config,
                    video_id=video_id,
                    save_overlay=True,
                )
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            st.error(str(exc))
    if not raw.is_file():
        st.error(f"Raw clip not found: `{raw}`")

    totals_path = output_dir / "detected.json"
    if overlay.is_file() and totals_path.is_file():
        totals = json.loads(totals_path.read_text(encoding="utf-8"))
        for column, (label, total) in zip(st.columns(len(totals)), totals.items(), strict=True):
            column.metric(f"Predicted {label} (whole video)", total)
        st.video(str(overlay))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    st.set_page_config(
        page_title="Smart Video Counter — Validation",
        page_icon="🎯",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.title("Smart Video Counter — Validation")
    st.caption(
        "Count · Annotate · Validate · Measure — human review of VLM pre-labels and "
        "count ground truth. Files are saved atomically; raw pre-labels are never modified."
    )
    context = _load_context()
    if context is None:
        st.stop()
    config, manifest = context
    labels_tab, count_tab, video_tab = st.tabs(
        [
            "🖼 Frame labels (annotation quality)",
            "🔢 Count ground truth (counting error)",
            "🎬 Detected video",
        ]
    )
    with labels_tab:
        _render_frame_tab(config, manifest)
    with count_tab:
        _render_count_tab(config, manifest)
    with video_tab:
        _render_video_tab(config, manifest)


if __name__ == "__main__":
    main()
