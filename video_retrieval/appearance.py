"""Clothing may be clear in one frame and the action in another. This joins the two for one person."""

from collections.abc import Callable
from functools import cache
import re

from .evidence import EvidenceReader
from .profiles import SearchProfile
from .ranking import Moment, Ranking, Timeline
from .relations import Box
from .requests import LEAD, SUBJECT_VERB
from .verification import Check


LOOKS = re.compile(r"^(.+?),?\s+(?:in|with|wearing)\s+(?!front\b)(?=\S)", re.I)


def split_looks(text: str) -> tuple[str, str] | None:
    """Split "a man in a red cap lifting a box" into "a man in a red cap" and "a man lifting a box"."""
    text = LEAD.sub("", text.strip()).strip(" .!?")
    verb = SUBJECT_VERB.search(text)
    if verb is None:
        return None
    described = text[:verb.start()]
    plain = LOOKS.match(described)
    return (described, plain[1] + text[verb.start():]) if plain else None


def find_across_frames(
    text: str, candidates: list[tuple[float, Moment]], timeline: Timeline, reader: EvidenceReader, profile: SearchProfile,
    rank: Callable[[str], Ranking], score: Callable[[list[Check]], list[float]],
    locate: Callable[[str, int], Box | None], log: list[dict],
) -> Moment | None:
    """Return the moment that shows the action best, if the described person is confirmed elsewhere in the video.

    `candidates` holds moments with their scores for the whole request. Only likely ones are examined.
    """
    parts = split_looks(text)
    likely = [moment for chance, moment in candidates if chance >= 0.5]
    if parts is None or not likely:
        return None
    described, action = parts
    locate = cache(locate)

    def see(what: str, moment: Moment) -> float:
        return score([Check.frame(f"Find {what}", reader.pair(moment.frame, moment.views[0], profile.full_side))])[0]

    acting = sorted(((see(action, moment), place) for place, moment in enumerate(likely)), key=lambda item: (-item[0], item[1]))
    log.append({"action": action, "scores": [(likely[place].video_id, likely[place].time_s, chance) for chance, place in acting]})
    for chance, place in acting[:2]:  # Each one costs up to four checks and four object searches.
        moment = likely[place]
        if chance < profile.first_threshold:
            break
        # The same person is most likely still in view shortly before or after.
        peaks = [peak for peak in rank(f"Find {described}").peaks(len(timeline.times), moment.video_id, gap=3)
                 if abs(peak.time_s - moment.time_s) <= profile.appearance_reach_s][:profile.condition_probes]
        looks = [(see(described, peak), peak) for peak in peaks]
        log.append({"looks": described, "scores": [(peak.video_id, peak.time_s, look) for look, peak in looks]})
        for look, peak in sorted(looks, key=lambda item: -item[0])[:2]:
            if look < profile.condition_threshold:
                break
            here, there = locate(action, moment.frame), locate(described, peak.frame)
            same = bool(here and there and reader.same_place_path(
                timeline, moment.video_id, moment.frame, peak.frame, here, there))
            log.append({"action_box": here, "looks_box": there, "times_s": [moment.time_s, peak.time_s], "same_person": same})
            if same:
                return moment
    return None
