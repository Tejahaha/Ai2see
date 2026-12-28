from collections.abc import Callable
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .appearance import find_across_frames
from .clip import ClipEncoder, FrameEncoder
from .evidence import EvidenceReader
from .profiles import STAGE4, SearchProfile
from .ranking import Moment, Ranking, Timeline
from .relations import Box, RelationFinder, in_front_of
from .requests import Answer, Query, Request, parse_request
from .retrieval import CHECKED_MOMENTS, FrameIndex, show_progress
from .telemetry import Telemetry, is_cuda_oom
from .temporal import TemporalState, TemporalVerifier
from .verification import Check, Verification, Verifier, verify_moments


def make_answer(query: Query, moment: Moment | None) -> Answer:
    if moment is None:
        return {"id": query["id"], "status": "NOT_FOUND"}
    return {"id": query["id"], "status": "FOUND", **moment.evidence()}


class SearchEngine:
    """One loaded index and model pair. Intermediates are cleared for each request."""

    def __init__(self, directory: Path, device: str, profile: SearchProfile = STAGE4):
        self.profile = profile
        self.cuda = device != "cpu" and torch.cuda.is_available()
        self.setup = Telemetry(self.cuda)
        self.checker: Verifier | None = None
        if self.cuda:
            torch.cuda.reset_peak_memory_stats()
        with self.setup.step("load_index"):
            self.index = FrameIndex.load(directory)
            self.timeline = Timeline(self.index)
        self.reader = EvidenceReader(self.index)
        try:
            with self.setup.step("load_encoder"):
                self.encoder = ClipEncoder(device)
        except RuntimeError as exc:
            if not self.cuda or not is_cuda_oom(exc):
                raise
            self.encoder = None
        if self.encoder is None:
            show_progress("WARNING: the text encoder ran out of GPU memory. Retrying on CPU.")
            torch.cuda.empty_cache()
            with self.setup.step("load_encoder_cpu_retry"):
                self.encoder = ClipEncoder("cpu")
        # Search only encodes text. Release the vision tower before loading the verifier.
        self.encoder.model.visual = None
        self.frame_encoder: FrameEncoder | None = None
        if self.index.squares is not None and self.profile.extra_moments:
            with self.setup.step("load_frame_encoder"):
                # Text takes under 0.1 s on the CPU, and the checker needs the GPU memory.
                self.frame_encoder = FrameEncoder("cpu")
                self.frame_encoder.model.visual = None
        if self.cuda:
            torch.cuda.empty_cache()
        try:
            self._load_checker(device)
        except Exception as exc:
            show_progress(f"WARNING: the checker could not be loaded. Returning top-ranked frames, unchecked. "
                          f"{type(exc).__name__}: {exc}")
            if self.cuda:
                torch.cuda.empty_cache()

    def _load_checker(self, device: str) -> None:
        try:
            with self.setup.step("load_checker"):
                self.checker = Verifier(device)
        except RuntimeError as exc:
            if not self.cuda or not is_cuda_oom(exc):
                raise
        else:
            return
        show_progress("WARNING: the checker ran out of GPU memory during setup. Retrying on CPU.")
        torch.cuda.empty_cache()
        with self.setup.step("load_checker_cpu_retry"):
            self.checker = Verifier("cpu")

    def _rank(self, text: str, telemetry: Telemetry) -> Ranking:
        try:
            with telemetry.step("text_encoding"):
                vector = self.encoder.encode_text(text)
        except RuntimeError as exc:
            if self.encoder.device != "cuda" or not is_cuda_oom(exc):
                raise
        else:
            with telemetry.step("ranking"):
                return self.timeline.rank(vector)
        show_progress("WARNING: text encoding ran out of GPU memory. Retrying this request on CPU.")
        self.encoder.model.to("cpu")
        self.encoder.device = "cpu"
        torch.cuda.empty_cache()
        with telemetry.step("text_encoding_cpu_retry"):
            vector = self.encoder.encode_text(text)
        with telemetry.step("ranking"):
            return self.timeline.rank(vector)

    def _score(self, checks: list[Check], telemetry: Telemetry, diagnostic: dict) -> list[float]:
        reuse = self.profile.improvement == "reuse"
        return self._on_checker(lambda checker: checker.score(checks, telemetry, reuse=reuse), telemetry, diagnostic)

    def _locate(
        self, what: str, frame: int, telemetry: Telemetry, diagnostic: dict, side: int | None = None,
    ) -> Box | None:
        side = side or self.profile.motion_side
        with telemetry.step("locate_objects"):
            image = self.index.frame_image(frame)
            image.thumbnail((side, side))
            return self._on_checker(lambda checker: checker.locate(what, image), telemetry, diagnostic)

    def _on_checker[T](self, work: Callable[[Verifier], T], telemetry: Telemetry, diagnostic: dict) -> T:
        checker = self.checker
        if checker is None:
            raise RuntimeError("checker is unavailable")
        try:
            return work(checker)
        except RuntimeError as exc:
            if checker.device != "cuda" or not is_cuda_oom(exc):
                raise
        diagnostic["checker_cpu_retries"] = diagnostic.get("checker_cpu_retries", 0) + 1
        show_progress("WARNING: checking ran out of GPU memory. Retrying this step on CPU.")
        checker.clear()
        checker.model.to("cpu")
        checker.device = "cpu"
        torch.cuda.empty_cache()
        with telemetry.step("checker_cpu_retry"):
            return work(checker)

    def answer(self, query: Query) -> tuple[Answer, dict]:
        telemetry = Telemetry(self.cuda)
        if self.cuda:
            telemetry.sync()
            torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        diagnostic: dict = {"id": query["id"], "unchecked": False}
        self.reader.clear()
        if self.checker is not None:
            self.checker.clear()
        with telemetry.step("parse"):
            request = parse_request(query["text"]) if self.profile.temporal else Request(query["text"])
        try:
            ranking = self._rank(request.main, telemetry)
            ranked = ranking.peaks(CHECKED_MOMENTS)
            if self.frame_encoder is not None and self.checker is not None:
                with telemetry.step("second_ranking"):
                    extra = self.timeline.second_opinion(
                        self.frame_encoder.encode_text(request.main), ranking, self.profile.extra_moments)
                known = {moment.frame for moment in ranked}
                ranked += [moment for moment in extra if moment.frame not in known]
        except (OSError, RuntimeError) as exc:
            show_progress(f"WARNING: ranking failed on query {query['id']}: {exc}")
            telemetry.sync()
            diagnostic.update(telemetry.report())
            diagnostic.update({"rank_error": str(exc), "matches": [], "query_ms": (perf_counter() - start) * 1000,
                               "ranking_device": self.encoder.device, "checker_device": None})
            return make_answer(query, None), diagnostic
        ordinary = Verification([[] for _ in ranked])
        temporal = TemporalState()
        selected = None
        score = lambda checks: self._score(checks, telemetry, diagnostic)
        settle, relation = None, in_front_of(request.main) if self.profile.temporal else None
        if relation is not None:
            positions = diagnostic["positions"] = []
            finder = RelationFinder(
                self.timeline, lambda what, frame: self._locate(what, frame, telemetry, diagnostic),
                lambda what, moment: score([Check.frame(
                    what, self.reader.pair(moment.frame, moment.views[0], self.profile.full_side))])[0],
                share=self.profile.front_share, reach_s=self.profile.front_reach_s,
                threshold=self.profile.condition_threshold, frames=self.profile.front_frames,
            )
            settle = lambda moment, nearby=True: finder.settle(relation, moment, positions, nearby)
        try:
            if self.checker is None:
                selected = ranked[0]
                diagnostic["unchecked"] = True
            elif request.conditions:
                verifier = TemporalVerifier(
                    self.timeline, self.reader, self.profile, lambda text: self._rank(text, telemetry), score, telemetry,
                    settle,
                )
                with telemetry.step("temporal_verification"):
                    selected = verifier.verify(request, ranked, temporal, CHECKED_MOMENTS)
            else:
                selected = verify_moments(
                    request.main, ranked, self.reader, score, telemetry, ordinary,
                    first_threshold=self.profile.first_threshold, second_threshold=self.profile.second_threshold,
                    side=self.profile.full_side, settle=settle, first=CHECKED_MOMENTS,
                )
                if selected is None and self.profile.temporal and relation is None:
                    with telemetry.step("appearance_across_frames"):
                        selected = find_across_frames(
                            request.main, [(max(chances), moment) for chances, moment in zip(ordinary.chances, ranked)],
                            self.timeline, self.reader, self.profile, lambda text: self._rank(text, telemetry), score,
                            lambda what, frame: self._locate(what, frame, telemetry, diagnostic, self.profile.full_side),
                            diagnostic.setdefault("across_frames", []),
                        )
        except Exception as exc:
            diagnostic["checker_error"] = f"{type(exc).__name__}: {exc}"
            if ordinary.best_passing is not None:
                selected = ordinary.best_passing
            elif not (ordinary.first_complete or temporal.checked_main):
                selected = ranked[0]
                diagnostic["unchecked"] = True
            show_progress(f"WARNING: the checker failed on query {query['id']}. "
                          f"{diagnostic['checker_error']}; unchecked={diagnostic['unchecked']}.")
        finally:
            if self.checker is not None:
                self.checker.clear()
        with telemetry.step("assemble_answer"):
            answer = make_answer(query, selected)
            diagnostic["matches"] = [
                {**moment.evidence(), **({"chances_of_yes": chances} if chances else {})}
                for moment, chances in zip(ranked, ordinary.chances)
            ]
            if request.conditions:
                diagnostic.update({
                    "main_request": request.main, "order": temporal.result,
                    "main_event_checks": temporal.candidates, "condition_checks": temporal.conditions,
                    "main_event_only": temporal.independently_passing.evidence() if temporal.independently_passing else None,
                })
        telemetry.sync()
        diagnostic.update(telemetry.report())
        diagnostic["query_ms"] = (perf_counter() - start) * 1000
        diagnostic["ranking_device"] = self.encoder.device
        diagnostic["checker_device"] = self.checker.device if self.checker else None
        return answer, diagnostic


def search_index(
    directory: Path, queries: list[Query], device: str, include_top_matches: bool,
    on_result: Callable[[Answer, dict], None] | None = None, profile: SearchProfile = STAGE4,
) -> tuple[list[Answer], dict, list[dict]]:
    if not queries:
        return [], {"queries": 0, "query_ms_median": None, "query_ms_p95": None}, []
    engine = SearchEngine(directory, device, profile)
    answers, timings, rows = [], [], []
    for position, query in enumerate(queries, 1):
        answer, row = engine.answer(query)
        answers.append(answer)
        rows.append(row)
        timings.append(row["query_ms"])
        if on_result:
            on_result(answer, row)
        suffix = ", unchecked" if row["unchecked"] else ""
        show_progress(f"[{position}/{len(queries)}] {query['id']}: {answer['status']}{suffix} ({timings[-1] / 1000:.1f} s)")
    metrics = {
        "profile": profile.name, "improvement": profile.improvement,
        "device": engine.encoder.device, "device_name": engine.encoder.device_name,
        "checker_device": engine.checker.device if engine.checker else None,
        "queries": len(queries), "unchecked_queries": sum(row["unchecked"] for row in rows),
        "query_ms_median": float(np.median(timings)), "query_ms_p95": float(np.percentile(timings, 95)),
        "query_ms_max": max(timings), "query_ms": timings, "setup": engine.setup.report(),
        "per_query": [{key: value for key, value in row.items() if key in (
            "id", "query_ms", "step_ms", "step_memory", "images", "image_tokens", "reused_images",
        )} for row in rows],
    }
    return answers, metrics, rows if include_top_matches else []
