from collections.abc import Iterator
from fractions import Fraction
from pathlib import Path

import av
from PIL import Image


def video_paths(directory: Path) -> list[Path]:
    paths = sorted(
        (path for path in directory.iterdir() if path.is_file() and path.suffix.lower() == ".mp4"),
        key=lambda path: path.stem,
    )
    if not paths:
        raise ValueError(f"no MP4 videos found in {directory}")
    if len({path.stem for path in paths}) != len(paths):
        raise ValueError(f"duplicate video IDs in {directory}")
    return paths


def timed_frames(path: Path) -> Iterator[tuple[Fraction, av.VideoFrame]]:
    """Yield decoded frames on the clip playback timeline."""
    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError(f"no video stream in {path}")
        stream = container.streams.video[0]
        origin = None
        if container.start_time is not None:
            origin = Fraction(container.start_time, av.time_base)
        elif stream.start_time is not None and stream.time_base is not None:
            origin = stream.start_time * stream.time_base

        for frame in container.decode(stream):
            if frame.pts is None or frame.time_base is None:
                raise ValueError(f"frame has no presentation timestamp in {path}")
            timestamp = frame.pts * frame.time_base
            if origin is None:
                origin = timestamp
            if timestamp >= origin:
                yield timestamp - origin, frame


def sampled_frames(path: Path, rate: int) -> Iterator[tuple[float, Image.Image]]:
    """Take the first frame at or after each boundary, once per frame."""
    next_sample = 0
    for timestamp, frame in timed_frames(path):
        position = timestamp * rate
        if position >= next_sample:
            yield float(timestamp), frame.to_image()
            next_sample = position.numerator // position.denominator + 1
