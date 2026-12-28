import re
from collections.abc import Callable
from dataclasses import dataclass, replace

from .ranking import Moment, Timeline
from .requests import LEAD, SUBJECT_VERB


IN_FRONT = re.compile(r"\bin front of\s+((?:the|an?|his|her|their|some|two|three)\s+.+?)(?=\s*(?:[,.;!?]|\b(?:while|when|as|and|before|after)\b|$))", re.I)
Box = tuple[int, int, int, int]


@dataclass(frozen=True)
class InFront:
    subject: str
    reference: str


def in_front_of(text: str) -> InFront | None:
    """Read "X ... in front of Y" from a request."""
    match = IN_FRONT.search(text)
    if match is None:
        return None
    subject = SUBJECT_VERB.split(LEAD.sub("", text[:match.start()].strip()), maxsplit=1)[0].strip(" ,")
    subject = re.sub(r"^(\S+ \S.*) \w+ing$", r"\1", subject)
    return InFront(subject, match[1]) if subject else None


def covers(subject: Box, reference: Box, share: float) -> bool:
    """The nearer object overlaps the other one in the image and reaches lower in it."""
    width = min(subject[2], reference[2]) - max(subject[0], reference[0])
    height = min(subject[3], reference[3]) - max(subject[1], reference[1])
    narrower = min(subject[2] - subject[0], reference[2] - reference[0])
    return height > 0 and narrower > 0 and width >= share * narrower and subject[3] >= reference[3]


class RelationFinder:
    """A yes/no question cannot judge "in front of", because the right frame hides the object behind.

    So both objects are located, and their boxes are compared here.
    """

    def __init__(
        self, timeline: Timeline, locate: Callable[[str, int], Box | None],
        visible: Callable[[str, Moment], float], *, share: float, reach_s: float, threshold: float,
        frames: int,
    ):
        self.timeline, self.locate, self.visible = timeline, locate, visible
        self.share, self.reach_s, self.threshold = share, reach_s, threshold
        self.frames_left = frames  # Locating objects is slow, so one request may only open so many frames.
        self.holds: dict[int, bool] = {}

    def settle(self, relation: InFront, moment: Moment, log: list[dict], nearby: bool = True) -> Moment | None:
        """Return the moment, or the nearest one around it if `nearby`, where the relation holds."""
        frames = self.timeline.by_video[moment.video_id]
        times = self.timeline.times[frames]
        targets = [moment.time_s + sign * step for step in range(int(self.reach_s) * nearby + 1) for sign in ((1,) if not step else (-1, 1))]
        tried = set()
        for target in targets:
            place = int(abs(times - target).argmin())
            if place in tried or abs(times[place] - target) > 0.5:
                continue
            tried.add(place)
            frame = int(frames[place])
            if frame not in self.holds:
                if not self.frames_left:
                    return None
                self.frames_left -= 1
                subject = self.locate(relation.subject, frame)
                reference = self.locate(relation.reference, frame) if subject else None
                self.holds[frame] = bool(subject and reference and covers(subject, reference, self.share))
                log.append({"time_s": float(times[place]), "subject_box": subject, "reference_box": reference,
                            "in_front": self.holds[frame]})
            if not self.holds[frame]:
                continue
            if frame == moment.frame:
                return moment
            found = replace(moment, frame=frame, time_s=float(times[place]))
            chance = self.visible(relation.subject, found)
            log.append({"time_s": found.time_s, "subject_visible": chance})
            if chance >= self.threshold:
                return found
        return None
