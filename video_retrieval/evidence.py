from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from .frames import view_boxes
from .ranking import Moment, Timeline
from .retrieval import FrameIndex


@dataclass(frozen=True)
class Evidence:
    images: tuple[Image.Image, ...]
    frame_key: tuple[int, int] | None = None


@dataclass(frozen=True)
class Track:
    boxes: tuple[tuple[int, int, int, int], ...]
    region: tuple[float, float, float, float]

    @property
    def positions(self) -> tuple[tuple[float, float], ...]:
        return tuple((x + w / 2, y + h / 2) for x, y, w, h in self.boxes)


class EvidenceReader:
    def __init__(self, index: FrameIndex):
        self.index = index
        self.backgrounds: dict[str, np.ndarray] = {}

    def clear(self) -> None:
        self.backgrounds.clear()

    def pair(self, frame: int, view: int, side: int) -> Evidence:
        whole = self.index.frame_image(frame)
        width, height = map(int, self.index.sizes[frame])
        x0, y0, x1, y1 = view_boxes(width, height)[view]
        close = whole.crop((
            round(x0 * whole.width / width), round(y0 * whole.height / height),
            round(x1 * whole.width / width), round(y1 * whole.height / height),
        ))
        whole.thumbnail((side, side))
        return Evidence((whole, close), (frame, side))

    def sequence(
        self, frames: tuple[int, ...], side: int, region: tuple[float, float, float, float] | None = None,
    ) -> Evidence:
        images = []
        for frame in frames:
            image = self.index.frame_image(frame)
            if region is not None:
                left, top, right, bottom = region
                image = image.crop((round(left * image.width), round(top * image.height),
                                    round(right * image.width), round(bottom * image.height)))
            image.thumbnail((side, side))
            images.append(image)
        return Evidence(tuple(images))

    def _small(self, frame: int) -> np.ndarray:
        image = self.index.frame_image(frame)
        return np.asarray(image.resize((384, 216)).convert("L"))

    def tracks(self, timeline: Timeline, moment: Moment, frames: tuple[int, ...], direction: str) -> list[Track]:
        """Estimate positions of moving regions against a static background, then link neighbors in time."""
        video_frames = timeline.by_video[moment.video_id]
        background = self.backgrounds.get(moment.video_id)
        if background is None:
            samples = np.linspace(0, len(video_frames) - 1, min(16, len(video_frames)), dtype=int)
            background = np.median([self._small(int(video_frames[i])) for i in samples], axis=0).astype(np.uint8)
            self.backgrounds[moment.video_id] = background

        observations = []
        for frame in frames:
            diff = cv2.absdiff(self._small(frame), background)
            mask = (diff > 27).astype(np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), dtype=np.uint8))
            _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
            boxes = [tuple(map(int, row[:4])) for row in stats[1:] if 12 <= row[4] <= 14000 and row[2] >= 3 and row[3] >= 4]
            observations.append(sorted(boxes, key=lambda box: -box[2] * box[3])[:16])

        axis = 0 if direction in ("left", "right") else 1
        sign = -1 if direction in ("left", "up") else 1

        def center(box: tuple[int, int, int, int]) -> np.ndarray:
            x, y, w, h = box
            return np.array((x + w / 2, y + h / 2))

        tracks = []
        for first in observations[0]:
            boxes = [first]
            for candidates in observations[1:]:
                previous = boxes[-1]
                steps = [
                    (float(np.linalg.norm(center(box) - center(previous))), box) for box in candidates
                    if sign * (center(box)[axis] - center(previous)[axis]) >= 1
                    and 0.3 < box[2] * box[3] / (previous[2] * previous[3]) < 3.2
                ]
                if not steps or min(steps)[0] > 55:
                    break
                boxes.append(min(steps)[1])
            if len(boxes) != len(frames) or sign * (center(boxes[-1])[axis] - center(first)[axis]) < 7:
                continue
            # A fixed region across the sequence preserves the direction of displacement and shows context.
            region = (
                max(0, min(x for x, _, _, _ in boxes) - 86) / 384,
                max(0, min(y for _, y, _, _ in boxes) - 48) / 216,
                min(384, max(x + w for x, _, w, _ in boxes) + 86) / 384,
                min(216, max(y + h for _, y, _, h in boxes) + 48) / 216,
            )
            tracks.append(Track(tuple(boxes), region))
        return sorted(tracks, key=lambda track: -sum(w * h for _, _, w, h in track.boxes))
