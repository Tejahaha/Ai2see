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

    def _moving(self, timeline: Timeline, video: str, frame: int) -> list[tuple[int, int, int, int]]:
        """Return x, y, width and height of regions that differ from the static background, at 384x216."""
        background = self.backgrounds.get(video)
        if background is None:
            frames = timeline.by_video[video]
            samples = np.linspace(0, len(frames) - 1, min(16, len(frames)), dtype=int)
            background = np.median([self._small(int(frames[i])) for i in samples], axis=0).astype(np.uint8)
            self.backgrounds[video] = background
        diff = cv2.absdiff(self._small(frame), background)
        mask = cv2.morphologyEx((diff > 27).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), dtype=np.uint8))
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        return [tuple(map(int, row[:4])) for row in stats[1:] if 12 <= row[4] <= 14000 and row[2] >= 3 and row[3] >= 4]

    def same_place_path(
        self, timeline: Timeline, video: str, start: int, end: int,
        first: tuple[int, int, int, int], last: tuple[int, int, int, int],
    ) -> bool:
        """Follow a region from one frame to another. True if it ends on the second box without being lost.

        The boxes hold left, top, right and bottom in thousandths of the image.
        """
        def scaled(box: tuple[int, int, int, int]) -> tuple[float, ...]:
            return tuple(edge * side / 1000 for edge, side in zip(box, (384, 216, 384, 216)))

        def area(box: tuple[float, ...]) -> float:
            return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])

        def shared(a: tuple[float, ...], b: tuple[float, ...]) -> float:
            return area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))

        here, goal = scaled(first), scaled(last)
        for frame in range(start, end + (1 if end >= start else -1), 1 if end >= start else -1):
            regions = [(x, y, x + w, y + h) for x, y, w, h in self._moving(timeline, video, frame)]
            near = [box for box in regions if shared(box, here) >= 0.3 * min(area(box), area(here))
                    and 0.3 < area(box) / area(here) < 3.2]
            if not near:
                return False
            here = max(near, key=lambda box: shared(box, here) / (area(box) + area(here) - shared(box, here)))
        return shared(here, goal) >= 0.5 * min(area(here), area(goal))

    def tracks(self, timeline: Timeline, moment: Moment, frames: tuple[int, ...], direction: str) -> list[Track]:
        """Estimate positions of moving regions against a static background, then link neighbors in time."""
        observations = [
            sorted(self._moving(timeline, moment.video_id, frame), key=lambda box: -box[2] * box[3])[:16]
            for frame in frames
        ]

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
