from collections.abc import Iterator
from fractions import Fraction
from io import BytesIO
from math import ceil
from pathlib import Path

import av
from PIL import Image


TILE_SCALE = 2 / 3
MIN_OVERLAP = 0.15
STORED_SIDE = 1920
STORED_JPEG_QUALITY = 85
VIDEO_FORMATS = frozenset({".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v", ".mpeg", ".mpg", ".wmv"})


def view_boxes(width: int, height: int) -> list[tuple[int, int, int, int]]:
    """Return square crops: the center square, then overlapping tiles that cover the whole frame."""
    short = min(width, height)
    left, top = (width - short) // 2, (height - short) // 2
    side = max(1, round(short * TILE_SCALE))

    def starts(length: int) -> list[int]:
        steps = ceil((length - side) / (side * (1 - MIN_OVERLAP)))
        if not steps:
            return [0]
        return [round(step * (length - side) / steps) for step in range(steps + 1)]

    tiles = [(x, y, x + side, y + side) for y in starts(height) for x in starts(width)]
    return [(left, top, left + short, top + short), *tiles]


def end_squares(width: int, height: int) -> list[tuple[int, int, int, int]]:
    """Return the two largest squares, one at each end of the frame."""
    # ponytail: frames wider than 2:1 leave a gap in the middle, which only the smaller tiles cover.
    short = min(width, height)
    return [(0, 0, short, short), (width - short, height - short, width, height)]


def stored_jpeg(image: Image.Image) -> bytes:
    """Return a frame for the index, shrunk if it is very large, so that search can look at it without the video."""
    small = image.copy()
    small.thumbnail((STORED_SIDE, STORED_SIDE))
    buffer = BytesIO()
    small.save(buffer, "JPEG", quality=STORED_JPEG_QUALITY)
    return buffer.getvalue()


def video_paths(directory: Path, formats: frozenset[str] = frozenset({".mp4"})) -> list[Path]:
    paths = sorted(
        (path for path in directory.iterdir() if path.is_file() and path.suffix.lower() in formats),
        key=lambda path: path.stem,
    )
    if not paths:
        kind = "MP4 videos" if formats == {".mp4"} else "supported videos"
        raise ValueError(f"no {kind} found in {directory}")
    if len({path.stem for path in paths}) != len(paths):
        raise ValueError(f"duplicate video IDs in {directory}")
    return paths


def timed_frames(path: Path, *, strict: bool = False) -> Iterator[tuple[Fraction, av.VideoFrame]]:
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

        def decoded() -> Iterator[av.VideoFrame]:
            if not strict:
                yield from container.decode(stream)
                return
            stream.codec_context.options = {**stream.codec_context.options, "err_detect": "explode"}
            for packet in container.demux(stream):
                if packet.is_corrupt:
                    raise ValueError(f"corrupt video packet in {path}")
                yield from packet.decode()

        last = None
        for frame in decoded():
            if strict and frame.is_corrupt:
                raise ValueError(f"corrupt decoded frame in {path}")
            if frame.pts is None or frame.time_base is None:
                raise ValueError(f"frame has no presentation timestamp in {path}")
            timestamp = frame.pts * frame.time_base
            if origin is None:
                origin = timestamp
            if timestamp >= origin:
                last = timestamp
                yield timestamp - origin, frame
        if strict and last is not None and stream.duration is not None and stream.start_time is not None and stream.time_base:
            end = (stream.start_time + stream.duration) * stream.time_base
            tolerance = max(Fraction(1), 3 / stream.average_rate) if stream.average_rate else Fraction(1)
            if end - last > tolerance:
                raise ValueError(f"video ended {float(end - last):.2f} s before the declared stream end")


def upright(frame: av.VideoFrame) -> Image.Image:
    """Turn the picture the way a player shows it. Phones store portrait video sideways with a rotation mark."""
    turn = {90: Image.Transpose.ROTATE_90, 180: Image.Transpose.ROTATE_180, 270: Image.Transpose.ROTATE_270}
    image, angle = frame.to_image(), round(frame.rotation) % 360
    return image.transpose(turn[angle]) if angle in turn else image


def sampled_frames(path: Path, rate: int, *, strict: bool = False) -> Iterator[tuple[float, Image.Image]]:
    """Take the first frame at or after each boundary, once per frame."""
    next_sample = 0
    for timestamp, frame in timed_frames(path, strict=strict):
        position = timestamp * rate
        if position >= next_sample:
            yield float(timestamp), upright(frame)
            next_sample = position.numerator // position.denominator + 1
