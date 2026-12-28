from dataclasses import dataclass

import numpy as np

from .retrieval import CLOSE_UPS, MOMENT_GAP_S, FrameIndex


@dataclass(frozen=True)
class Moment:
    frame: int
    views: tuple[int, ...]
    video_id: str
    time_s: float
    score: float

    def evidence(self) -> dict:
        return {"video_id": self.video_id, "time_s": self.time_s, "score": self.score}


@dataclass(frozen=True)
class Interval:
    video_id: str
    start: float
    end: float


@dataclass(frozen=True)
class Proposal:
    peak: Moment
    span: Interval


class Timeline:
    def __init__(self, index: FrameIndex):
        self.index = index
        self.starts = index.frame_rows()
        self.ends = np.append(self.starts[1:], index.times.size)
        self.videos = index.video_ids[self.starts]
        self.times = index.times[self.starts]
        self.by_video = {str(video): np.flatnonzero(self.videos == video) for video in np.unique(self.videos)}
        if any(np.any(np.diff(self.times[frames]) <= 0) for frames in self.by_video.values()):
            raise ValueError("frame timestamps must be increasing within each video; rebuild the index")

    def rank(self, vector: np.ndarray) -> "Ranking":
        view_scores = self.index.embeddings @ vector
        return Ranking(self, view_scores, np.maximum.reduceat(view_scores, self.starts))

    def second_opinion(self, frame_vector: np.ndarray, ranking: "Ranking", limit: int) -> list[Moment]:
        """Return the best moments of the frame model, with the close-ups and scores of the first ranking."""
        squares = Ranking(self, ranking.view_scores, (self.index.squares @ frame_vector).max(axis=1))
        return [ranking.moment(moment.frame) for moment in squares.peaks(limit)]

    def nearby(self, moment: Moment, stride_s: float = 0.65) -> tuple[int, ...]:
        frames = self.by_video[moment.video_id]
        stamps = self.times[frames]
        anchor = int(np.searchsorted(frames, moment.frame))
        max_gap = 2 * max(stride_s, 1 / self.index.sample_hz)
        first = int(np.searchsorted(stamps, moment.time_s - max_gap, side="left"))
        last = int(np.searchsorted(stamps, moment.time_s + max_gap, side="right"))
        if first < anchor < last - 1:
            before = first + int(np.argmin(abs(stamps[first:anchor] - (moment.time_s - stride_s))))
            after = anchor + 1 + int(np.argmin(abs(stamps[anchor + 1:last] - (moment.time_s + stride_s))))
            window = (before, anchor, after)
        elif last - first >= 3:
            # Keep the requested frame in the sequence even at the edge of a clip or after a gap.
            window = tuple(sorted(np.argsort(abs(stamps[first:last] - moment.time_s), kind="stable")[:3] + first))
        else:
            return ()
        return tuple(int(frames[position]) for position in window)


@dataclass(frozen=True)
class Ranking:
    timeline: Timeline
    view_scores: np.ndarray
    scores: np.ndarray

    def moment(self, frame: int) -> Moment:
        start, end = self.timeline.starts[frame], self.timeline.ends[frame]
        views = np.argsort(-self.view_scores[start:end], kind="stable")[:CLOSE_UPS]
        return Moment(
            int(frame), tuple(int(view) for view in views),
            str(self.timeline.videos[frame]), float(self.timeline.times[frame]), float(self.scores[frame]),
        )

    def peaks(self, limit: int, video: str | None = None, gap: float = MOMENT_GAP_S) -> list[Moment]:
        frames = self.timeline.by_video[video] if video is not None else np.arange(len(self.scores))
        order = frames[np.argsort(-self.scores[frames], kind="stable")]
        moments: list[Moment] = []
        for frame in order:
            moment = self.moment(frame)
            if any(old.video_id == moment.video_id and abs(old.time_s - moment.time_s) < gap - 1e-6 for old in moments):
                continue
            moments.append(moment)
            if len(moments) == limit:
                break
        return moments

    def propose(self, video: str, limit: int) -> list[Proposal]:
        """Search the full video and bound each peak with contiguous, nearby embedding support."""
        frames = self.timeline.by_video[video]
        times = self.timeline.times[frames]
        proposals = []
        for peak in self.peaks(limit, video, gap=3):
            i = int(np.searchsorted(frames, peak.frame))
            border = peak.score - 0.012
            left = right = i
            while left > 0 and times[i] - times[left - 1] <= 1.5 and self.scores[frames[left - 1]] >= border:
                left -= 1
            while right + 1 < len(frames) and times[right + 1] - times[i] <= 1.5 and self.scores[frames[right + 1]] >= border:
                right += 1
            proposals.append(Proposal(peak, Interval(video, float(times[left]), float(times[right]))))
        return proposals
