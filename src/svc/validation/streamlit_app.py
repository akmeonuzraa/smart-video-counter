"""Streamlit validation app: automatic detection preview and ground-truth review.

Run from the repository root::

    .venv\\Scripts\\python.exe -m streamlit run apps/streamlit_app.py

On every sampled frame the UI automatically runs the configured YOLO detector to
propose ``person``/``car`` boxes (cached per frame), so no manual box drawing is
needed to preview detections. Raw immutable Qwen-VL pre-labels and saved reviewed
labels are shown separately; saving GT always requires an explicit decision.
Counting overlays and the prediction-free ``gt_preview`` video are produced by
CLI commands (``svc count``, ``svc preview``) or on demand from cached artifacts.
"""

from __future__ import annotations

import base64
import json
import os
import time
from collections.abc import Sequence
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
    SampledFrame,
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
    prelabel: PrelabelFrame | None,
    reviewed: ReviewedFrame | None,
    *,
    reset_to_prelabel: bool = False,
) -> list[AnnotationObject]:
    """Reference boxes (VLM pre-label or saved review) before automatic detection."""
    if prelabel is None:
        return (
            []
            if reviewed is None or reviewed.status is ReviewStatus.SKIPPED
            else list(reviewed.objects)
        )
    if reset_to_prelabel or reviewed is None or reviewed.status is ReviewStatus.SKIPPED:
        return list(prelabel.objects)
    return list(reviewed.objects)


def sampled_frame_entries(
    data_dir: Path, video_id: str, prelabels: Sequence[PrelabelFrame]
) -> list[tuple[SampledFrame, PrelabelFrame | None]]:
    """Pair every deterministic sample with its optional immutable VLM pre-label."""
    by_index = {pre.frame_index: pre for pre in prelabels}
    index = store.load_sample_index(data_dir, video_id)
    if index is not None and index.frames:
        return [(sample, by_index.get(sample.frame_index)) for sample in index.frames]
    return [
        (
            SampledFrame(
                sample_id=pre.sample_id,
                video_id=pre.video_id,
                frame_index=pre.frame_index,
                timestamp_s=pre.timestamp_s,
                image=pre.image,
                frame_size=pre.frame_size,
            ),
            pre,
        )
        for pre in prelabels
    ]


def auto_seed_objects(
    detected: Sequence[AnnotationObject] | None,
    reference: Sequence[AnnotationObject],
    *,
    use_prelabel: bool = False,
) -> list[AnnotationObject]:
    """Automatic detector boxes win unless the reviewer reverted to reference boxes."""
    if not use_prelabel and detected is not None:
        return list(detected)
    return list(reference)


def detection_summary(objects: Sequence[AnnotationObject], classes: Sequence[str]) -> str:
    """One-line per-class count of automatically detected boxes."""
    return " · ".join(f"{sum(obj.label == label for obj in objects)} {label}" for label in classes)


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
    sample: SampledFrame | PrelabelFrame,
    *,
    objects: list[AnnotationObject],
    reviewer: str,
    review_seconds: float,
    status: ReviewStatus,
    samples: Sequence[SampledFrame] | None = None,
    force_corrected: bool = False,
) -> None:
    """Persist one review decision and jump to the next pending frame."""
    if status is ReviewStatus.SKIPPED:
        service.save_skip(data_dir, sample, reviewer=reviewer, review_seconds=review_seconds)
        verb = "Skipped"
    else:
        saved = service.save_review_decision(
            data_dir,
            sample,
            objects=objects,
            reviewer=reviewer,
            review_seconds=review_seconds,
            force_corrected=status is ReviewStatus.CORRECTED or force_corrected,
        )
        verb = "Accepted" if saved.status is ReviewStatus.ACCEPTED else "Corrected"
    st.session_state.pop(f"svc_t0::{video_id}::{sample.frame_index}", None)
    st.session_state.pop(f"svc_reset_flag::{sample.sample_id}", None)
    st.session_state.pop(f"svc_use_prelabel::{sample.sample_id}", None)
    progress = service.review_progress(data_dir, video_id, frames=samples)
    target = next_pending_frame(sample.frame_index, progress.pending_frames)
    if target is None:
        st.session_state["svc_flash"] = (
            f"{verb} frame {sample.frame_index}. All sampled frames for `{video_id}` are reviewed."
        )
    else:
        st.session_state["svc_flash"] = (
            f"{verb} frame {sample.frame_index} ({review_seconds:.1f}s). "
            f"Next unreviewed: frame {target}."
        )
        st.session_state[f"svc_current::{video_id}"] = target


def _render_frame_tab(config: AppConfig, manifest: Any) -> None:
    data_dir = Path(config.project.data_dir)
    reviewer = st.session_state.get("svc_reviewer", "")

    sample_ids = sorted(
        set(store.discovered_sample_video_ids(data_dir))
        | set(store.discovered_prelabel_video_ids(data_dir))
    )
    if not sample_ids:
        st.info(
            "No sampled frames found yet. Run `svc sample` from the repository root, "
            "then reload this page."
        )
        return

    entries = {entry.id: entry for entry in manifest.videos}
    clip_options = [video_id for video_id in entries if video_id in sample_ids]
    clip_options += [video_id for video_id in sample_ids if video_id not in entries]
    if not clip_options:
        st.info("Sampled frames exist, but none match the manifest clips.")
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

    st.info(
        f"**Automatic analysis (no manual box selection):** opening any sampled frame runs "
        f"`{config.detector.model}` (imgsz {config.detector.imgsz}, conf {config.detector.conf}) "
        f"on the image and pre-fills the editor with every detected "
        f"`{'`, `'.join(entry.classes)}` box; results are cached per frame and can be re-run "
        "with **Reload**. Raw Qwen-VL pre-labels (when present) are immutable and shown "
        "separately. Saving reviewed ground truth still requires clicking Accept / Save / Skip."
    )

    pairs = sampled_frame_entries(data_dir, video_id, store.list_prelabels(data_dir, video_id))
    if not pairs:
        st.info(f"No sampled frames for `{video_id}`. Run `svc sample --video {video_id}`.")
        return
    by_frame = {sample.frame_index: (sample, prelabel) for sample, prelabel in pairs}
    all_frames = [sample.frame_index for sample, _ in pairs]
    reviewed = {frame.frame_index: frame for frame in store.list_reviewed(data_dir, video_id)}
    progress = service.review_progress(data_dir, video_id, frames=[sample for sample, _ in pairs])
    fps = float(entry.fps or 30.0)

    cols = st.columns(5)
    cols[0].metric("Samples", progress.total)
    cols[1].metric("Pending", progress.pending)
    cols[2].metric("Accepted", progress.accepted)
    cols[3].metric("Corrected", progress.corrected)
    cols[4].metric("Skipped", progress.skipped)
    st.progress(min(1.0, max(0.0, progress.completion_rate)))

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
    sample, prelabel = by_frame[current]
    if nav[4].button(
        "Reload", use_container_width=True, help="Re-run automatic detection on this frame."
    ):
        st.session_state["svc_detect"] = sample.sample_id
        st.session_state.pop(f"svc_use_prelabel::{sample.sample_id}", None)

    review = reviewed.get(current)
    image_paths = _image_paths(data_dir, video_id)
    image_path = image_paths.get(current)
    if image_path is None:
        candidate = Path(sample.image)
        image_path = candidate if candidate.is_file() else None
    data_uri = image_data_uri(image_path) if image_path is not None else None

    detected_key = f"svc_detected::{sample.sample_id}"
    force_detect = st.session_state.pop("svc_detect", None) == sample.sample_id
    if (force_detect or detected_key not in st.session_state) and image_path is not None:
        try:
            with st.spinner(
                f"Automatically detecting {', '.join(entry.classes)} on frame {current}..."
            ):
                st.session_state[detected_key] = detect_frame(image_path, entry.classes, config)
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            st.error(f"Automatic detection failed: {exc}")
        else:
            counter_key = f"svc_reset_counter::{sample.sample_id}"
            st.session_state[counter_key] = int(st.session_state.get(counter_key, 0)) + 1

    detected = st.session_state.get(detected_key)
    left, right = st.columns([3, 1.15], gap="large")
    with right:
        st.subheader("Provenance")
        st.markdown(
            f"- **Sample:** `{sample.sample_id}` · frame {sample.frame_index} · "
            f"{sample.timestamp_s:.2f}s\n"
            f"- **Automatic detector:** `{config.detector.model}` · imgsz "
            f"{config.detector.imgsz} · conf {config.detector.conf} · iou {config.detector.iou}\n"
            f"- **Selected classes:** `{', '.join(entry.classes)}`"
        )
        if detected is not None:
            st.markdown("- **Detected boxes:** " + detection_summary(detected, entry.classes))
        if prelabel is not None:
            source = prelabel.source
            latency_label = f"{source.latency_s:.2f}s" if source.latency_s is not None else "n/a"
            st.markdown(
                f"- **Immutable VLM pre-label:** `{source.model}` "
                f"({source.revision or 'n/a'}) · prompt `{source.prompt_version}` · "
                f"device `{source.device or 'n/a'}` · latency {latency_label}"
            )
            if not prelabel.parse_ok:
                st.warning(
                    "The VLM response had parse problems (invalid or dropped boxes). "
                    "Automatic detector boxes are used as the starting point."
                )
            with st.expander("Raw VLM response"):
                st.code(prelabel.raw_response or "(empty)", language="json")
        else:
            st.caption("No VLM pre-label was generated for this sample (detector only).")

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
        reference = frame_seed_objects(
            prelabel,
            review,
            reset_to_prelabel=bool(st.session_state.get(f"svc_reset_flag::{sample.sample_id}")),
        )
        use_prelabel = bool(st.session_state.get(f"svc_use_prelabel::{sample.sample_id}"))
        box_for_seed = auto_seed_objects(detected, reference, use_prelabel=use_prelabel)
        if detected is not None:
            st.success(
                "Automatically detected on this frame: "
                + detection_summary(detected, entry.classes)
                + (" (showing reference boxes instead)" if use_prelabel else " (editor pre-filled)")
            )
        reset_counter_key = f"svc_reset_counter::{sample.sample_id}"
        reset_counter = int(st.session_state.get(reset_counter_key, 0))
        sample_key = f"{sample.sample_id}::{reset_counter}"
        editor_key = f"svc_editor::{sample_key}"
        seed_payload = [
            {"label": obj.label, "bbox": [round(value, 6) for value in obj.bbox]}
            for obj in box_for_seed
        ]
        state = _box_editor(
            image=data_uri,
            image_width=int(sample.frame_size[0]),
            image_height=int(sample.frame_size[1]),
            labels=list(entry.classes),
            boxes=seed_payload,
            nonce=sample_key,
            key=editor_key,
            default=None,
        )
        result = parse_editor_value(state, nonce=sample_key, fallback=box_for_seed)
        if result.error:
            st.error(
                f"Editor payload rejected ({result.error}); showing automatic/reference boxes."
            )
        objects = result.objects
        has_prelabel = prelabel is not None
        modified = has_prelabel and not service.objects_equal(prelabel.objects, objects)
        if has_prelabel:
            status_hint = (
                "differs from the pre-label → **Save corrections**"
                if modified
                else "identical to the pre-label → **Accept unchanged**"
            )
        else:
            status_hint = "no VLM pre-label → **Save corrections** to record these boxes"
        st.caption(
            f"Editor: **{len(objects)} boxes** · {status_hint}"
            + (
                " (waiting for editor sync…)"
                if data_uri is not None and not result.from_editor and state is not None
                else ""
            )
        )

        timer_key = f"svc_t0::{video_id}::{sample.frame_index}"
        if timer_key not in st.session_state:
            st.session_state[timer_key] = time.time()

        actions = st.columns(3)
        can_write = bool(reviewer) and data_uri is not None
        if actions[0].button(
            "✓ Accept unchanged (A)",
            type="primary" if has_prelabel and not modified else "secondary",
            use_container_width=True,
            disabled=not can_write or not has_prelabel or modified,
            help="Save status=accepted (only when a VLM pre-label exists and boxes are identical).",
        ):
            assert prelabel is not None
            elapsed = max(0.0, time.time() - float(st.session_state.pop(timer_key, time.time())))
            _save_and_advance(
                data_dir,
                video_id,
                sample,
                objects=objects,
                reviewer=reviewer,
                review_seconds=elapsed,
                status=ReviewStatus.ACCEPTED,
                samples=[item for item, _ in pairs],
            )
            st.rerun()
        if actions[1].button(
            "💾 Save corrections (S)",
            type="primary" if not has_prelabel or modified else "secondary",
            use_container_width=True,
            disabled=not can_write or (has_prelabel and not modified),
            help="Save status=corrected with the automatic/edited boxes (empty list allowed).",
        ):
            elapsed = max(0.0, time.time() - float(st.session_state.pop(timer_key, time.time())))
            _save_and_advance(
                data_dir,
                video_id,
                sample,
                objects=objects,
                reviewer=reviewer,
                review_seconds=elapsed,
                status=ReviewStatus.CORRECTED,
                samples=[item for item, _ in pairs],
                force_corrected=not has_prelabel,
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
                sample,
                objects=[],
                reviewer=reviewer,
                review_seconds=elapsed,
                status=ReviewStatus.SKIPPED,
                samples=[item for item, _ in pairs],
            )
            st.rerun()

        def _reset_editor() -> None:
            st.session_state[reset_counter_key] = reset_counter + 1
            st.session_state[f"svc_use_prelabel::{sample.sample_id}"] = True
            st.session_state.pop(f"svc_reset_flag::{sample.sample_id}", None)

        st.button(
            "↺ Show reference boxes (VLM / saved)",
            on_click=_reset_editor,
            help="Discard unsaved edits and show the immutable pre-label or saved review boxes.",
            disabled=not has_prelabel and review is None,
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
        "Count · Annotate · Validate · Measure — automatic YOLO detection of people and cars on "
        "every sampled frame, immutable VLM pre-label provenance, and review of count ground "
        "truth. Files are saved atomically; raw pre-labels are never modified."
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
