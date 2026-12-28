from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from typing import Literal

from .evidence import Evidence, EvidenceReader
from .profiles import SearchProfile
from .ranking import Interval, Moment, Ranking, Timeline
from .requests import AGAIN, Condition, Order, Request, motion_features
from .telemetry import Telemetry
from .verification import Check


OrderResult = Literal["order correct", "order wrong", "condition not found"]


def compare_intervals(main: Interval, condition: Interval, order: Order) -> OrderResult:
    if main.video_id != condition.video_id:
        return "condition not found"
    if main.end < condition.start:
        return "order correct" if order == "before" else "order wrong"
    if condition.end < main.start:
        return "order correct" if order == "after" else "order wrong"
    return "condition not found"


@dataclass
class TemporalState:
    checked_main: bool = False
    result: OrderResult = "condition not found"
    candidates: list[dict] = field(default_factory=list)
    conditions: list[dict] = field(default_factory=list)
    independently_passing: Moment | None = None


@dataclass(frozen=True)
class Confirmed:
    moment: Moment
    span: Interval
    proposal_rank: int | None = None


class TemporalVerifier:
    def __init__(
        self, timeline: Timeline, reader: EvidenceReader, profile: SearchProfile,
        rank: Callable[[str], Ranking], score: Callable[[list[Check]], list[float]],
        telemetry: Telemetry, settle: Callable[[Moment], Moment | None] | None = None,
    ):
        self.timeline, self.reader, self.profile = timeline, reader, profile
        self.rank, self.score, self.telemetry, self.settle = rank, score, telemetry, settle

    def _frame_probability(self, text: str, moment: Moment) -> float:
        with self.telemetry.step("read_and_prepare_frames"):
            evidence = self.reader.pair(moment.frame, moment.views[0], self.profile.full_side)
        return self.score([Check.frame(text, evidence)])[0]

    def _main(self, request: Request, moment: Moment) -> tuple[Confirmed | None, dict]:
        visual = AGAIN.sub("", request.main)  # A frame can show the event, not that it is a repeat.
        diagnostic = {**moment.evidence(), "checker_scores": []}
        if not request.motion:
            chance = self._frame_probability(visual, moment)
            diagnostic["checker_scores"].append(chance)
            if chance < self.profile.condition_threshold:
                return None, diagnostic
            return Confirmed(moment, Interval(moment.video_id, moment.time_s, moment.time_s)), diagnostic
        frames = self.timeline.nearby(moment)
        if len(frames) < 3:
            diagnostic["motion"] = "fewer than three nearby ordered frames"
            return None, diagnostic
        start, end = (float(self.timeline.times[frames[i]]) for i in (0, -1))
        anchor = ("first", "middle", "last")[frames.index(moment.frame)]
        diagnostic["ordered_frames_s"] = [float(self.timeline.times[frame]) for frame in frames]
        with self.telemetry.step("track_motion"):
            tracks = self.reader.tracks(self.timeline, moment, frames, request.direction) if request.direction else []
        if request.direction and not tracks:
            diagnostic["motion"] = "no compatible tracked displacement"
            return None, diagnostic
        for track in tracks[:2] if tracks else [None]:
            with self.telemetry.step("read_and_prepare_frames"):
                evidence = self.reader.sequence(frames, self.profile.motion_side, track.region if track else None)
            prompt = (
                "These are three sampled video frames shown in chronological order. "
                "Look for the same subject across the frames. Verify the movement or posture from changes "
                f"in position or pose. The {anchor} frame must show the requested subject and action. "
                f"Request: {visual}\nIs the request visible in this sequence? Answer yes or no."
            )
            chance = self.score([Check(prompt, evidence)])[0]
            diagnostic["checker_scores"].append(chance)
            if track:
                diagnostic.setdefault("tracks", []).append({
                    "positions_384x216": track.positions, "region": track.region, "score": chance,
                })
            if chance >= self.profile.motion_threshold:
                return Confirmed(moment, Interval(moment.video_id, start, end)), diagnostic
        return None, diagnostic

    def _find_condition(
        self, condition: Condition, video: str, state: TemporalState,
    ) -> list[Confirmed]:
        with self.telemetry.step("condition_ranking"):
            ranking = self.rank(condition.text)
            proposals = ranking.propose(video, self.profile.condition_probes)
        hits = []
        motion, direction = motion_features(condition.text)
        for priority, proposal in enumerate(proposals, start=1):
            diagnostic = {
                "condition": condition.text, "relation": condition.order, "gone": condition.gone,
                "proposed_interval": asdict(proposal.span), "peak": proposal.peak.evidence(),
                "proposal_rank": priority,
            }
            if motion:
                hit, checks = self._main(Request(condition.text, motion=True, direction=direction), proposal.peak)
                diagnostic.update({"sequence_check": checks, "confirmed": hit is not None})
            else:
                chance = self._frame_probability(condition.text, proposal.peak)
                diagnostic["chance"] = chance
                # Unchecked edges of the proposal are not evidence of order.
                at = proposal.peak.time_s
                hit = Confirmed(proposal.peak, Interval(video, at, at)) if chance >= self.profile.condition_threshold else None
            if hit is not None:
                hits.append(replace(hit, proposal_rank=priority))
            state.conditions.append(diagnostic)
        return sorted(hits, key=lambda hit: hit.span.start)

    def _same_subject(
        self, request: Request, main: Confirmed, condition: Condition, hit: Confirmed, state: TemporalState,
    ) -> bool:
        ordered = sorted(((hit.moment, condition.text), (main.moment, request.main)), key=lambda item: item[0].time_s)
        with self.telemetry.step("read_and_prepare_frames"):
            images = tuple(self.reader.pair(moment.frame, moment.views[0], self.profile.motion_side).images[1]
                           for moment, _ in ordered)
        first, second = (text for _, text in ordered)
        prompt = (
            "The two images show different times in the same video. "
            f"First image: {first}. Second image: {second}. "
            "Does the same subject satisfy both descriptions? Answer yes or no."
        )
        chance = self.score([Check(prompt, Evidence(images))])[0]
        state.conditions.append({"condition": condition.text, "same_subject_score": chance,
                                 "ordered_frames_s": [moment.time_s for moment, _ in ordered]})
        return chance >= self.profile.motion_threshold

    def _presence(
        self, condition: Condition, text: str, moment: Moment, state: TemporalState,
    ) -> float:
        chance = self._frame_probability(text, moment)
        state.conditions.append({"condition": condition.text, "checked_absence_at": moment.time_s,
                                 "video_id": moment.video_id, "chance_present": chance})
        return chance

    def _compare_disappearance(
        self, request: Request, main: Confirmed, condition: Condition, hits: list[Confirmed], state: TemporalState,
    ) -> OrderResult:
        if not hits:
            return "condition not found"
        location = " in the foreground" if "foreground" in request.main.lower() else ""
        visible = f"{condition.text}{location} is visibly present"
        absence = self.profile.absence_threshold
        prior = [hit for hit in hits if hit.span.end < main.span.start]
        later = [hit for hit in hits if main.span.end < hit.span.start]
        if condition.same_subject:
            prior = [hit for hit in prior if self._same_subject(request, main, condition, hit, state)]
            later = [hit for hit in later if self._same_subject(request, main, condition, hit, state)]
        anchor = None
        if prior or not later:
            anchor = self._presence(condition, visible, main.moment, state)
            if prior and anchor < absence:
                return "order correct" if condition.order == "after" else "order wrong"
        # A later disappearance needs confirmed presence and a subsequent absence.
        if later:
            present = later[-1].moment
        elif anchor is not None and anchor >= self.profile.condition_threshold:
            present = main.moment
        else:
            return "condition not found"
        frame = int(self.timeline.by_video[main.moment.video_id][-1])
        end = float(self.timeline.times[frame])
        if end <= max(present.time_s, main.span.end):
            return "condition not found"
        endpoint = replace(present, frame=frame, views=(0,), time_s=end)
        if self._presence(condition, visible, endpoint, state) < absence:
            return "order correct" if condition.order == "before" else "order wrong"
        return "condition not found"

    def _compare(
        self, request: Request, main: Confirmed, condition: Condition, hits: list[Confirmed], state: TemporalState,
    ) -> OrderResult:
        if condition.gone:
            return self._compare_disappearance(request, main, condition, hits, state)
        if condition.onset and hits:
            hits = hits[:1]
        elif condition.definite_departure and hits:
            departure = min(hits, key=lambda hit: (hit.proposal_rank or float("inf"), -hit.moment.score))
            state.conditions.append({
                "condition": condition.text, "relation": condition.order, "main_time_s": main.moment.time_s,
                "departure_anchor": {**departure.moment.evidence(), "proposal_rank": departure.proposal_rank},
            })
            hits = [departure]
        outcomes = [compare_intervals(main.span, hit.span, condition.order) for hit in hits]
        for hit, outcome in zip(hits, outcomes):
            if outcome != "order correct":
                continue
            if condition.onset and condition.order == "before":
                chance = self._presence(condition, condition.text, main.moment, state)
                if chance >= self.profile.absence_threshold:
                    return "condition not found"
            if condition.same_subject and not self._same_subject(request, main, condition, hit, state):
                continue
            return "order correct"
        if outcomes and all(outcome == "order wrong" for outcome in outcomes):
            if not condition.same_subject or any(self._same_subject(request, main, condition, hit, state) for hit in hits):
                return "order wrong"
        return "condition not found"

    def _compare_with_condition(
        self, request: Request, candidates: list[tuple[float, Moment]],
        hits: dict[tuple[Condition, str], list[Confirmed]], state: TemporalState,
    ) -> Moment | None:
        """Show a candidate next to the confirmed condition, for a change that one frame alone does not show.

        A person who has got up is easier to judge beside the frame where the same person kneels.
        """
        if len(request.conditions) != 1 or not request.conditions[0].same_subject or request.conditions[0].gone:
            return None
        condition = request.conditions[0]
        likely = sorted((item for item in candidates if item[0] >= 0.5), key=lambda item: -item[0])
        best, best_chance = None, self.profile.motion_threshold
        for _, moment in likely[:self.profile.pair_checks]:
            key = (condition, moment.video_id)
            if key not in hits:
                hits[key] = self._find_condition(condition, moment.video_id, state)
            main = Confirmed(moment, Interval(moment.video_id, moment.time_s, moment.time_s))
            ordered = [hit for hit in hits[key] if compare_intervals(main.span, hit.span, condition.order) == "order correct"]
            if not ordered or self._compare(request, main, condition, ordered, state) != "order correct":
                continue
            witness = min(ordered, key=lambda hit: hit.proposal_rank or 0).moment
            after = condition.order == "after"
            with self.telemetry.step("read_and_prepare_frames"):
                images = tuple(self.reader.pair(shown.frame, shown.views[0], self.profile.motion_side).images[1]
                               for shown in ((witness, moment) if after else (moment, witness)))
            prompt = (
                "The two images show the same place in one video, the first one earlier than the second one.\n"
                f"Request: {request.text}\n"
                f"The {'first' if after else 'second'} image shows what came {'before' if after else 'after'}. "
                f"Does the {'second' if after else 'first'} image clearly show every object, color, action and place "
                "that the request asks for? Answer yes or no."
            )
            chance = self.score([Check(prompt, Evidence(images))])[0]
            state.conditions.append({"condition": condition.text, "pair_score": chance,
                                     "ordered_frames_s": sorted((witness.time_s, moment.time_s))})
            if chance >= best_chance:
                best, best_chance = moment, chance
        return best

    def verify(
        self, request: Request, moments: list[Moment], state: TemporalState, first: int | None = None,
    ) -> Moment | None:
        """The moments after the `first` ones count only when the main event is in none of those."""
        hits: dict[tuple[Condition, str], list[Confirmed]] = {}
        checked_orders = []
        unconvincing: list[tuple[float, Moment]] = []
        confirmed_early = False
        for position, moment in enumerate(moments):
            if position == first and confirmed_early:
                break
            with self.telemetry.step("main_event"):
                main, diagnostic = self._main(request, moment)
            state.checked_main = True
            state.candidates.append(diagnostic)
            if main is not None and self.settle is not None:
                settled = self.settle(main.moment)
                diagnostic["settled_at"] = settled.time_s if settled else None
                shift = settled.time_s - main.moment.time_s if settled else 0.0
                main = replace(main, moment=settled, span=replace(
                    main.span, start=main.span.start + shift, end=main.span.end + shift)) if settled else None
            if main is None:
                if diagnostic["checker_scores"]:
                    unconvincing.append((max(diagnostic["checker_scores"]), moment))
                continue
            confirmed_early = confirmed_early or first is None or position < first
            moment = main.moment
            if state.independently_passing is None:
                state.independently_passing = moment
            outcomes = []
            for condition in request.conditions:
                key = (condition, moment.video_id)
                if key not in hits:
                    hits[key] = self._find_condition(condition, moment.video_id, state)
                outcomes.append(self._compare(request, main, condition, hits[key], state))
            diagnostic["order"] = outcomes
            if all(outcome == "order correct" for outcome in outcomes):
                state.result = "order correct"
                return moment
            checked_orders.append(outcomes)
        if not confirmed_early and not request.motion:
            found = self._compare_with_condition(request, unconvincing, hits, state)
            if found is not None:
                state.result = "order correct"
                return found
        if any("order wrong" in outcomes for outcomes in checked_orders):
            state.result = "order wrong"
        return None
