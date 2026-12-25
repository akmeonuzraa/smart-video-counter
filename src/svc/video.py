"""Video probing, reading, hashing, and browser-friendly H.264 writing."""

from __future__ import annotations

import contextlib
import hashlib
import math
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SHA256_CHUNK = 1024 * 1024


@dataclass(frozen=True)
class VideoMeta:
    path: Path
    width: int
    height: int
    fps: float
    frame_count: int  # reported by the container; may be approximate for some codecs
    sha256: str


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(SHA256_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def probe_video(path: str | Path) -> VideoMeta:
    """Read basic metadata from a video file and hash its contents."""
    import cv2

    video_path = Path(path)
    if not video_path.is_file():
        raise FileNotFoundError(f"video not found: {video_path}")

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError(f"could not open video: {video_path}")
    try:
        width = round(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = round(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
    finally:
        capture.release()

    if width <= 0 or height <= 0:
        raise ValueError(f"invalid video dimensions {width}x{height} for {video_path}")
    if not math.isfinite(fps) or fps <= 0.0:
        raise ValueError(f"invalid fps {fps!r} for {video_path}")

    return VideoMeta(
        path=video_path,
        width=width,
        height=height,
        fps=fps,
        frame_count=max(frame_count, 0),
        sha256=sha256_file(video_path),
    )


class VideoReader:
    """Thin context-managed wrapper around ``cv2.VideoCapture`` for frame iteration."""

    def __init__(self, path: str | Path) -> None:
        import cv2

        self._capture = cv2.VideoCapture(str(path))
        if not self._capture.isOpened():
            raise ValueError(f"could not open video: {path}")

    def read(self) -> tuple[bool, Any]:
        return self._capture.read()

    def close(self) -> None:
        self._capture.release()

    def __enter__(self) -> VideoReader:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


class H264Writer:
    """Encode BGR frames to a browser-playable H.264 MP4 via imageio-ffmpeg.

    OpenCV's bundled ``mp4v`` codec often does not play in browsers, which matters for the
    Streamlit app and the README demo. Frames are piped as raw BGR24 into ffmpeg.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        width: int,
        height: int,
        fps: float,
        crf: int = 23,
        preset: str = "veryfast",
    ) -> None:
        if width <= 0 or height <= 0:
            raise ValueError("width and height must be positive")
        if fps <= 0.0:
            raise ValueError("fps must be positive")

        import imageio_ffmpeg
        import numpy as np

        self._np = np
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._width = int(width)
        self._height = int(height)
        self._closed = False

        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        command = [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{self._width}x{self._height}",
            "-r",
            f"{fps:.6f}",
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            preset,
            "-crf",
            str(int(crf)),
            "-pix_fmt",
            "yuv420p",
            "-vf",
            "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-movflags",
            "+faststart",
            str(self.path),
        ]
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
        self._process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            creationflags=creationflags,
        )

    def write(self, frame: Any) -> None:
        if self._closed:
            raise RuntimeError("cannot write to a closed H264Writer")
        if frame.shape != (self._height, self._width, 3):
            raise ValueError(
                f"frame shape {frame.shape} does not match expected "
                f"{(self._height, self._width, 3)}"
            )
        if frame.dtype != self._np.uint8:
            raise ValueError(f"frame dtype must be uint8, got {frame.dtype}")
        assert self._process.stdin is not None
        try:
            self._process.stdin.write(self._np.ascontiguousarray(frame).tobytes())
        except (BrokenPipeError, OSError) as exc:
            raise RuntimeError(f"ffmpeg encoder stopped while writing {self.path}") from exc

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        process = self._process
        if process.stdin is not None:
            with contextlib.suppress(OSError):
                process.stdin.close()
        stderr = b""
        if process.stderr is not None:
            stderr = process.stderr.read()
            process.stderr.close()
        returncode = process.wait()
        if returncode != 0:
            message = stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"ffmpeg failed ({returncode}) writing {self.path}: {message}")

    def abort(self) -> None:
        """Stop encoding without raising (used when another error is already propagating)."""
        if self._closed:
            return
        self._closed = True
        process = self._process
        try:
            if process.stdin is not None:
                process.stdin.close()
        except OSError:
            pass
        process.kill()
        process.wait()
        if process.stderr is not None:
            process.stderr.close()

    def __enter__(self) -> H264Writer:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if exc_type is None:
            self.close()
        else:
            self.abort()
