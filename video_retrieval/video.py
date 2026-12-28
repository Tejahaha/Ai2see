from dataclasses import dataclass
from math import isfinite
from pathlib import Path

import cv2


VIDEO_EXTENSIONS = {
    ".avi", ".m4v", ".mkv", ".mov", ".mp4", ".mpeg", ".mpg", ".webm", ".wmv"
}


@dataclass(frozen=True)
class VideoInfo:
    path: str
    width: int
    height: int
    fps: float | None
    reported_frame_count: int | None
    estimated_duration_seconds: float | None


def inspect_video(path: Path) -> VideoInfo:
    """Verify the first frame decodes and report available container metadata."""
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError("could not open video")
        success, frame = capture.read()
        if not success:
            raise ValueError("could not decode the first frame")
        height, width = frame.shape[:2]
        fps = capture.get(cv2.CAP_PROP_FPS)
        frame_count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
    finally:
        capture.release()

    fps = fps if isfinite(fps) and fps > 0 else None
    reported_count = int(frame_count) if isfinite(frame_count) and frame_count >= 1 else None
    duration = reported_count / fps if reported_count is not None and fps is not None else None
    return VideoInfo(str(path), width, height, fps, reported_count, duration)
