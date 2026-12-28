from contextlib import redirect_stderr
from dataclasses import replace
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import torch
from PIL import Image, ImageDraw

from video_retrieval import indexing, search
from video_retrieval.appearance import find_across_frames, split_looks
from video_retrieval.clip import FRAME_EMBEDDING_SIZE
from video_retrieval.evidence import Evidence, EvidenceReader
from video_retrieval.frames import end_squares, upright
from video_retrieval.profiles import STAGE4
from video_retrieval.ranking import Interval, Moment, Proposal, Timeline
from video_retrieval.relations import InFront, RelationFinder, covers, in_front_of
from video_retrieval.requests import Condition, Request, parse_request
from video_retrieval.retrieval import EMBEDDING_SIZE, FrameIndex
from video_retrieval.telemetry import Telemetry
from video_retrieval.temporal import Confirmed, TemporalState, TemporalVerifier, compare_intervals


class RequestTest(TestCase):
    def test_a_simple_spatial_relation_uses_ordinary_search(self):
        request = parse_request("Show the walker to the left of the parked truck.")
        self.assertFalse(request.conditions)
        self.assertIsNone(request.direction)

    def test_temporal_parse_supplies_an_omitted_subject_and_location(self):
        request = parse_request("After crouching by a box, show the worker upright at the loading bay.")
        self.assertFalse(request.motion)
        self.assertEqual(request.conditions[0].text, "the worker crouching by a box at the loading bay")
        self.assertEqual(request.conditions[0].order, "after")
        self.assertTrue(request.conditions[0].same_subject)

    def test_reference_and_multiple_conditions(self):
        request = parse_request("Show a person walking right toward the bench after someone has arrived there.")
        self.assertEqual(request.conditions[0].text, "someone is at the bench")
        self.assertTrue(request.conditions[0].onset)
        self.assertEqual(request.direction, "right")
        request = parse_request("Show a person walking across the yard after the van and the stroller are gone, before the gate closes.")
        self.assertEqual([(c.text, c.order, c.gone) for c in request.conditions], [
            ("the van", "after", True), ("the stroller", "after", True), ("the gate closes", "before", False),
        ])

    def test_fronted_order_preserves_a_list_and_a_spatial_passage(self):
        request = parse_request("Right after a fork, a mug, and a cup are gone, show the worker walking down the hallway.")
        self.assertEqual([condition.text for condition in request.conditions], ["a fork", "a mug", "a cup"])
        self.assertTrue(request.motion)
        self.assertIsNone(request.direction)
        request = parse_request("Show the courier jogging right just before the door opens.")
        self.assertEqual(request.direction, "right")
        self.assertEqual(request.conditions[0].order, "before")

    def test_object_conjunction_and_location_reference_are_preserved(self):
        request = parse_request("Show the courier at the desk after the guest picks up a hat and a coat.")
        self.assertEqual([condition.text for condition in request.conditions], ["the guest picks up a hat and a coat"])
        request = parse_request("Show the courier at the desk after someone walks from there.")
        self.assertEqual(request.conditions[0].text, "someone walks from the desk")
        request = parse_request("Show the courier at the desk after there is a flash.")
        self.assertEqual(request.conditions[0].text, "there is a flash")

    def test_place_references_and_arrivals_after_any_preposition(self):
        for text, condition in (
            ("Show the clerk sitting behind the counter before a guard arrives there.", "a guard is at the counter"),
            ("Show the clerk walking away from the counter after a guard has arrived there.", "a guard is at the counter"),
            ("Show the clerk at the counter after a guard appears at the door.", "a guard at the door"),
            ("Show the clerk at the counter after a guard has arrived.", "a guard"),
        ):
            parsed = parse_request(text).conditions[0]
            self.assertEqual((parsed.text, parsed.onset), (condition, True))

    def test_departures_mean_that_the_subject_is_no_longer_visible(self):
        for ending in ("is gone", "has left", "leaves", "has disappeared", "is out of sight", "has driven away"):
            parsed = parse_request(f"Show the clerk at the counter after the van {ending}.").conditions[0]
            self.assertEqual((parsed.text, parsed.gone), ("the van", True), ending)
        self.assertFalse(parse_request("Show the clerk after the guard leaves the desk.").conditions[0].gone)

    def test_an_opening_action_belongs_to_the_main_subject(self):
        parsed = parse_request("After climbing a ladder, show the painter on the roof again.").conditions[0]
        self.assertEqual((parsed.text, parsed.same_subject), ("the painter climbing a ladder", True))
        parsed = parse_request("Show the painter after something falls from the roof.").conditions[0]
        self.assertEqual((parsed.text, parsed.same_subject), ("something falls from the roof", False))

    def test_left_and_right_as_direction_place_or_emphasis(self):
        for text, direction in (
            ("Show a man walking from left to right before a van arrives.", "right"),
            ("Show a man walking to the left before a van arrives.", "left"),
            ("Show a man walking to the left of the truck before a van arrives.", None),
            ("Show a man walking to the right side of the truck before a van arrives.", None),
            ("Show a man at the door right after a van arrives.", None),
        ):
            request = parse_request(text)
            self.assertEqual(request.direction, direction, text)
            self.assertEqual(request.conditions[0].text, "a van", text)

    def test_positions_and_chases_are_not_an_order_of_events(self):
        for text in ("Find a man standing before the table.", "Show a boy running after a dog.",
                     "Show one car after another."):
            self.assertEqual(parse_request(text).conditions, (), text)
        self.assertEqual(parse_request("Show the lot once the van has left.").conditions[0].order, "after")
        self.assertEqual(parse_request("Show the lot prior to the van arriving.").conditions[0].order, "before")

    def test_not_visible_yet_needs_a_no_from_the_checker(self):
        main = Confirmed(Moment(2, (0,), "A", 2.0, 0.4), Interval("A", 1.5, 2.5))
        hit = Confirmed(Moment(8, (0,), "A", 8.0, 0.3), Interval("A", 8.0, 8.0))
        request = parse_request("Show a cyclist riding right before a man on foot appears.")
        for chance, result in ((0.3, "order correct"), (0.6, "condition not found")):
            verifier = TemporalVerifier(Mock(), Mock(), STAGE4, Mock(), Mock(return_value=[chance]), Telemetry(False))
            self.assertEqual(verifier._compare(request, main, request.conditions[0], [hit], TemporalState()), result)

    def test_motion_windows_include_edge_frames_and_avoid_crossing_gaps(self):
        times = np.array([0, 0.5, 1, 10, 10.5, 11, 20])
        index = SimpleNamespace(
            times=times, video_ids=np.repeat("A", len(times)), sample_hz=2, frame_rows=lambda: np.arange(len(times)),
        )
        timeline = Timeline(index)
        self.assertEqual(timeline.nearby(Moment(0, (0,), "A", 0, 0.4)), (0, 1, 2))
        self.assertEqual(timeline.nearby(Moment(3, (0,), "A", 10, 0.4)), (3, 4, 5))
        self.assertEqual(timeline.nearby(Moment(6, (0,), "A", 20, 0.4)), ())

    def test_intervals_must_be_ordered_and_in_the_same_video(self):
        early, late = Interval("A", 1, 2), Interval("A", 3, 4)
        self.assertEqual(compare_intervals(late, early, "after"), "order correct")
        self.assertEqual(compare_intervals(early, late, "after"), "order wrong")
        self.assertEqual(compare_intervals(early, Interval("A", 2, 3), "before"), "condition not found")
        self.assertEqual(compare_intervals(early, Interval("B", 3, 4), "before"), "condition not found")

    def test_temporal_match_returns_main_time_and_rejects_reverse_order(self):
        main = Moment(5, (0,), "A", 5.0, 0.4)
        witness = Moment(2, (0,), "A", 2.0, 0.3)
        reader = Mock()
        ranking = Mock(**{"propose.return_value": [Proposal(witness, Interval("A", 1.5, 2.5))]})
        verifier = TemporalVerifier(Mock(), reader, STAGE4, lambda text: ranking, lambda checks: [0.99], Telemetry(False))
        forward, reverse = TemporalState(), TemporalState()
        self.assertEqual(verifier.verify(parse_request("Show the van after a cyclist appears."), [main], forward), main)
        self.assertEqual(forward.result, "order correct")
        ranking.propose.assert_called_once_with("A", STAGE4.condition_probes)
        future = replace(witness, frame=8, time_s=8.0)
        ranking.propose.return_value = [Proposal(future, Interval("A", 7.5, 8.5))]
        self.assertIsNone(verifier.verify(parse_request("Show the van after a cyclist appears."), [main], reverse))
        self.assertEqual(reverse.result, "order wrong")

    def test_a_named_place_is_not_joined_by_the_place_of_the_main_event(self):
        request = parse_request("After lying on the red mat, show the climber standing at the ladder.")
        self.assertEqual(request.conditions[0].text, "the climber lying on the red mat")
        request = parse_request("After kneeling, show the climber lying at the ladder.")
        self.assertEqual(request.conditions[0].text, "the climber kneeling at the ladder")

    def test_an_unclear_frame_is_compared_with_the_confirmed_condition(self):
        before, after, unlikely = (Moment(t, (0,), "A", float(t), 0.4) for t in (2, 9, 11))
        witness = Proposal(Moment(5, (0,), "A", 5.0, 0.3), Interval("A", 4.5, 5.5))
        text = "After kneeling by a box, show the worker upright at the door."
        for last, expected in ((0.95, after), (0.7, None)):
            prompts = []

            def score(checks):
                prompts.append(checks[0].question)
                if "earlier than the second" in prompts[-1]:
                    return [last]
                single = {1: 0.8, 2: 0.7, 3: 0.2}  # The three candidates, then the condition and its subject.
                return [single.get(len(prompts), 0.95)]

            verifier = TemporalVerifier(
                Mock(), Mock(**{"pair.return_value": Evidence((None, "close"))}), STAGE4,
                lambda _: Mock(**{"propose.return_value": [witness]}), score, Telemetry(False))
            state = TemporalState()
            self.assertEqual(verifier.verify(parse_request(text), [before, after, unlikely], state, 5), expected)
            compared = [prompt for prompt in prompts if "earlier than the second" in prompt]
            self.assertEqual(len(compared), 1)  # Not the frame before the condition, and not the unlikely one.
            self.assertIn(text, compared[0])

    def test_a_confirmed_main_event_rules_out_the_extra_moments(self):
        main, extra = Moment(5, (0,), "A", 5.0, 0.4), Moment(9, (0,), "A", 9.0, 0.3)
        witness = Proposal(Moment(7, (0,), "A", 7.0, 0.3), Interval("A", 6.5, 7.5))
        request = parse_request("Show the van after a cyclist appears.")
        for passes, expected in (([0.99], None), ([0.1, 0.99, 0.99], extra)):
            ranking = Mock(**{"propose.return_value": [witness]})
            scores = iter(passes)
            verifier = TemporalVerifier(
                Mock(), Mock(), STAGE4, lambda text: ranking, lambda checks: [next(scores, 0.99)], Telemetry(False))
            self.assertEqual(verifier.verify(request, [main, extra], TemporalState(), 1), expected)

    def test_reversed_same_subject_needs_identity_and_uses_image_order(self):
        main = Confirmed(Moment(2, (0,), "A", 2.0, 0.4), Interval("A", 2.0, 2.0))
        hit = Confirmed(Moment(8, (0,), "A", 8.0, 0.3), Interval("A", 8.0, 8.0))
        condition = Condition("the cyclist kneeling", "after", same_subject=True)
        request = Request("show the cyclist upright", (condition,))
        reader = Mock()
        reader.pair.return_value = Evidence((Image.new("RGB", (8, 8)),) * 2)
        scorer = Mock(side_effect=[[0.03], [0.99]])
        verifier = TemporalVerifier(Mock(), reader, STAGE4, Mock(), scorer, Telemetry(False))
        self.assertEqual(verifier._compare(request, main, condition, [hit], TemporalState()), "condition not found")
        self.assertEqual(verifier._compare(request, main, condition, [hit], TemporalState()), "order wrong")
        prompt = scorer.call_args.args[0][0].question
        self.assertIn("First image: show the cyclist upright. Second image: the cyclist kneeling.", prompt)

    def test_disappearance_is_not_equivalent_to_a_later_sighting(self):
        main = Confirmed(Moment(2, (0,), "A", 2.0, 0.4), Interval("A", 2.0, 2.0))
        hit = Confirmed(Moment(3, (0,), "A", 3.0, 0.3), Interval("A", 3.0, 3.0))
        condition = Condition("a truck", "before", gone=True)
        request = Request("show a courier walking", (condition,))
        timeline = SimpleNamespace(by_video={"A": np.arange(5)}, times=np.arange(5.0))
        verifier = TemporalVerifier(timeline, Mock(), STAGE4, Mock(), Mock(side_effect=[[0.99], [0.03]]), Telemetry(False))
        self.assertEqual(verifier._compare(request, main, condition, [hit], TemporalState()), "condition not found")
        state = TemporalState()
        self.assertEqual(verifier._compare(request, main, condition, [hit], state), "order correct")
        self.assertEqual(state.conditions[0]["checked_absence_at"], 4.0)

    def test_definite_departure_chooses_anchor_before_comparing_order(self):
        main = Confirmed(Moment(10, (0,), "A", 10.0, 0.9), Interval("A", 10.0, 10.0))
        earlier = Confirmed(Moment(5, (0,), "A", 5.0, 0.4), Interval("A", 4.5, 5.5), proposal_rank=2)
        later = Confirmed(Moment(15, (0,), "A", 15.0, 0.6), Interval("A", 14.5, 15.5), proposal_rank=1)
        verifier = TemporalVerifier(Mock(), Mock(), STAGE4, Mock(), Mock(), Telemetry(False))
        state = TemporalState()
        request = parse_request("Show the cashier holding the door after the guard walks away.")
        self.assertEqual(verifier._compare(request, main, request.conditions[0], [earlier, later], state), "order wrong")
        self.assertEqual(state.conditions[-1]["departure_anchor"]["time_s"], 15.0)
        self.assertEqual(state.conditions[-1]["departure_anchor"]["proposal_rank"], 1)
        request = parse_request("Show the cashier holding the door before the guard walks away.")
        self.assertEqual(verifier._compare(request, main, request.conditions[0], [earlier, later], state), "order correct")
        request = parse_request("Show the cashier holding the door after a guard walks away.")
        self.assertEqual(verifier._compare(request, main, request.conditions[0], [earlier, later], state), "order correct")

    def test_direction_uses_positions_over_three_frames(self):
        def picture(frame):
            image = Image.new("RGB", (384, 216), "gray")
            if frame in (4, 5, 6):
                x = 100 - (frame - 4) * 10
                ImageDraw.Draw(image).rectangle((x, 100, x + 12, 128), fill="black")
            return image

        reader = EvidenceReader(SimpleNamespace(frame_image=picture))
        timeline = SimpleNamespace(by_video={"A": np.arange(16)})
        moment = Moment(5, (0,), "A", 2.5, 0.2)
        left = reader.tracks(timeline, moment, (4, 5, 6), "left")
        self.assertTrue(left)
        positions = [x for x, _ in left[0].positions]
        self.assertEqual(positions, sorted(positions, reverse=True))
        self.assertEqual(reader.tracks(timeline, moment, (4, 5, 6), "right"), [])


class PositionTest(TestCase):
    def test_in_front_of_names_both_objects(self):
        self.assertEqual(in_front_of("Show the van stopping in front of the blue gate"), InFront("the van", "the blue gate"))
        self.assertEqual(in_front_of("Find a guard in front of a desk while the lights are off."), InFront("a guard", "a desk"))
        self.assertIsNone(in_front_of("Show the van beside the blue gate"))

    def test_the_nearer_object_must_overlap_the_other_one(self):
        gate = (400, 300, 600, 500)
        self.assertTrue(covers((450, 250, 900, 700), gate, 0.5))
        self.assertFalse(covers((610, 250, 900, 700), gate, 0.5))  # Already past the gate.
        self.assertFalse(covers((450, 250, 900, 450), gate, 0.5))  # Behind the gate.
        self.assertFalse(covers((590, 250, 900, 700), gate, 0.5))  # Only touches it.

    def test_the_nearest_frame_where_the_relation_holds_is_returned(self):
        times = np.arange(7) / 2
        timeline = SimpleNamespace(by_video={"clip": np.arange(7)}, times=times)
        van = lambda frame: (900 - 200 * abs(frame - 1), 200, 1000, 800)
        finder = RelationFinder(
            timeline, lambda what, frame: van(frame) if what == "the van" else (300, 300, 760, 500), lambda *_: 0.95,
            share=0.5, reach_s=3, threshold=0.88, frames=8,
        )
        found = finder.settle(InFront("the van", "the gate"), Moment(1, (0,), "clip", 0.5, 0.2), [])
        self.assertEqual((found.frame, found.time_s), (3, 1.5))
        self.assertEqual(finder.frames_left, 5)
        finder.visible = lambda *_: 0.1
        self.assertIsNone(finder.settle(InFront("the van", "the gate"), Moment(1, (0,), "clip", 0.5, 0.2), []))


class RotationTest(TestCase):
    def test_a_sideways_phone_video_is_turned_upright(self):
        stored = Image.new("RGB", (4, 2), "white")
        stored.putpixel((3, 0), (255, 0, 0))  # The top right corner.
        for angle, size, corner in ((0, (4, 2), (3, 0)), (90, (2, 4), (0, 0)), (-90, (2, 4), (1, 3)), (-180, (4, 2), (0, 1))):
            image = upright(SimpleNamespace(rotation=angle, to_image=lambda: stored))
            self.assertEqual(image.size, size)
            self.assertEqual(image.getpixel(corner), (255, 0, 0))


class AppearanceTest(TestCase):
    def test_clothing_is_split_from_the_action(self):
        self.assertEqual(split_looks("Find a man in a red cap lifting a box."), None)  # No known action.
        self.assertEqual(split_looks("Find a man in a red cap walking to a gate."),
                         ("a man in a red cap", "a man walking to a gate"))
        self.assertIsNone(split_looks("Find a man walking to a gate in the rain."))
        self.assertIsNone(split_looks("Find a red cap on a shelf."))

    def test_a_region_is_followed_only_while_it_stays_connected(self):
        def scene(left):
            image = Image.new("RGB", (384, 216), "white")
            if left is not None:
                ImageDraw.Draw(image).rectangle((left, 80, left + 20, 130), fill="black")
            return image

        lefts = [None] * 12 + [40, 48, 56, 64, None, 200]
        index = SimpleNamespace(frame_image=lambda frame: scene(lefts[frame]))
        timeline = SimpleNamespace(by_video={"clip": np.arange(len(lefts))})
        box = lambda left: (round(left / 0.384), 370, round((left + 20) / 0.384), 602)
        follow = lambda start, end, a, b: EvidenceReader(index).same_place_path(timeline, "clip", start, end, box(a), box(b))
        self.assertTrue(follow(12, 15, 40, 64))
        self.assertTrue(follow(15, 12, 64, 40))
        self.assertFalse(follow(12, 15, 40, 200))  # Ends on someone else.
        self.assertFalse(follow(12, 17, 40, 200))  # Out of view in between.

    def test_the_action_frame_is_returned_only_for_the_same_person(self):
        moments = [Moment(frame, (0,), "clip", float(frame), 0.3) for frame in (4, 6, 9)]
        near, far = Moment(8, (0,), "clip", 8.0, 0.3), Moment(40, (0,), "clip", 40.0, 0.4)
        chances = {("walking", 4): 0.91, ("walking", 6): 0.98, ("red cap", 8): 0.95}
        seen = []

        def score(checks):
            what = "walking" if "walking" in checks[0].question else "red cap"
            seen.append((what, checks[0].evidence.frame_key[0]))
            return [chances.get(seen[-1], 0.1)]

        for same, expected in ((True, moments[1]), (False, None)):
            seen.clear()
            reader = Mock(**{"same_place_path.return_value": same})
            reader.pair = lambda frame, view, side: Evidence((None, None), (frame, side))
            found = find_across_frames(
                "Find a man in a red cap walking to a gate.", [(0.7, moments[0]), (0.6, moments[1]), (0.2, moments[2])],
                SimpleNamespace(times=range(50)), reader, STAGE4, lambda _: Mock(**{"peaks.return_value": [far, near]}),
                score, lambda what, frame: (0, 0, 10, 10), [])
            self.assertEqual(found, expected)
            self.assertNotIn(("walking", 9), seen)  # Unlikely for the whole request.
            self.assertNotIn(("red cap", 40), seen)  # Too far from the action.


class IndexTest(TestCase):
    def test_truncated_video_does_not_contribute_earlier_frames(self):
        class Encoder:
            device = device_name = "cpu"

            def __init__(self, device):
                pass

            def encode_images(self, images):
                return np.zeros((len(images), EMBEDDING_SIZE), dtype=np.float32)

        class SquareEncoder(Encoder):
            def encode_images(self, images):
                return np.stack([np.full(FRAME_EMBEDDING_SIZE, image.width, np.float32) for image in images])

        def decode(path, rate, *, strict):
            yield 0.0, Image.new("RGB", (24, 18))
            if path.suffix == ".avi":
                raise ValueError("truncated after first frame")
            yield 0.5, Image.new("RGB", (24, 18))

        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "bad.avi").touch()
            (root / "good clip #1.MKV").touch()
            with (
                patch.object(indexing, "ClipEncoder", Encoder),
                patch.object(indexing, "FrameEncoder", SquareEncoder),
                patch.object(indexing, "sampled_frames", decode),
                redirect_stderr(StringIO()),
            ):
                first = indexing.build_index(root, root / "idx", 2, 4, "cpu", root / "intermediate")
                second = indexing.build_index(root, root / "idx", 2, 4, "cpu", root / "intermediate")
                (root / "good clip #1.MKV").write_bytes(b"updated")
                third = indexing.build_index(root, root / "idx", 2, 4, "cpu", root / "intermediate")
            self.assertEqual(first["frames_indexed"], 2)
            self.assertEqual(first["videos_skipped"][0]["video_id"], "bad")
            self.assertEqual(second["cache_hits"], 1)
            self.assertEqual(third["cache_hits"], 0)
            timeline = Timeline(FrameIndex.load(root / "idx"))
            self.assertEqual(list(timeline.by_video), ["good clip #1"])
            self.assertEqual(timeline.index.squares.shape, (2, 2, FRAME_EMBEDDING_SIZE))
            self.assertTrue((timeline.index.squares == 18).all())

    def test_the_second_ranking_adds_moments_but_not_close_ups_or_scores(self):
        rows = np.eye(2, dtype=np.float32)
        index = SimpleNamespace(
            embeddings=np.array([[0.1, 0], [0.4, 0], [0.3, 0], [0.2, 0]], np.float32), times=np.array([0.0, 0.0, 2.0, 2.0]),
            video_ids=np.array(["clip"] * 4), frame_rows=lambda: np.array([0, 2]),
            squares=np.array([[[0.1, 0], [0.2, 0]], [[0, 0], [0.8, 0]]], np.float32),
        )
        timeline = Timeline(index)
        self.assertEqual([moment.frame for moment in timeline.rank(rows[0]).peaks(2)], [0, 1])
        extra = timeline.second_opinion(rows[0], timeline.rank(rows[0]), 1)
        self.assertEqual([(moment.frame, moment.views) for moment in extra], [(1, (0, 1))])
        self.assertAlmostEqual(extra[0].score, 0.3, places=6)

    def test_end_squares_cover_landscape_and_portrait_frames(self):
        self.assertEqual(end_squares(160, 90), [(0, 0, 90, 90), (70, 0, 160, 90)])
        self.assertEqual(end_squares(90, 160), [(0, 0, 90, 90), (0, 70, 90, 160)])

    def test_downscaling_the_full_frame_keeps_the_close_up(self):
        index = SimpleNamespace(sizes=[(192, 108)], frame_image=lambda frame: Image.new("RGB", (192, 108), "red"))
        reader = EvidenceReader(index)
        first, second = reader.pair(0, 0, 128), reader.pair(0, 0, 90)
        self.assertEqual(first.images[1].tobytes(), second.images[1].tobytes())
        self.assertEqual(first.images[0].width, 128)
        self.assertEqual(second.images[0].width, 90)


class SearchTest(TestCase):
    def setUp(self):
        self.engine = search.SearchEngine.__new__(search.SearchEngine)
        self.engine.cuda = False
        self.engine.profile = replace(STAGE4, improvement="off")
        self.engine.encoder = SimpleNamespace(device="cpu")
        self.engine.checker = Mock(device="cpu")
        self.engine.frame_encoder = None
        self.engine.reader = Mock()
        self.engine.reader.pair.return_value = Evidence((Image.new("RGB", (8, 8)),))
        self.first = Moment(0, (0, 1, 2), "A", 1, 0.4)
        self.second = Moment(1, (0, 1, 2), "A", 3, 0.3)
        self.engine._rank = Mock(return_value=Mock(**{"peaks.return_value": [self.first, self.second]}))

    def run_query(self):
        with redirect_stderr(StringIO()):
            return self.engine.answer({"id": 10, "text": "Find the blue truck."})

    def test_empty_input_needs_no_index_or_models(self):
        self.assertEqual(search.search_index(Path("missing"), [], "cuda", False)[0], [])

    def test_unavailable_checker_returns_the_ranked_frame(self):
        self.engine.checker = None
        answer, row = self.run_query()
        self.assertEqual(answer["time_s"], self.first.time_s)
        self.assertTrue(row["unchecked"])

    def test_a_checker_that_cannot_load_warns_and_returns_the_best_frame(self):
        ranking = Mock(**{"peaks.return_value": [self.first, self.second]})
        stderr = StringIO()
        with (
            patch.object(search.FrameIndex, "load", return_value=Mock(squares=None)),
            patch.object(search, "Timeline", return_value=Mock(**{"rank.return_value": ranking})),
            patch.object(search, "ClipEncoder", return_value=Mock(device="cpu", device_name="cpu")),
            patch.object(search, "Verifier", side_effect=OSError("no weights")), redirect_stderr(stderr),
        ):
            [answer], metrics, _ = search.search_index(Path("index"), [{"id": 10, "text": "Find the blue truck."}], "cpu", False)
        self.assertEqual((answer["status"], answer["video_id"], answer["time_s"]), ("FOUND", self.first.video_id, self.first.time_s))
        self.assertEqual((metrics["checker_device"], metrics["unchecked_queries"]), (None, 1))
        for text in ("WARNING: the checker could not be loaded.", "OSError: no weights", "10: FOUND, unchecked"):
            self.assertIn(text, stderr.getvalue())

    def test_moments_of_the_second_ranking_are_checked_only_after_the_first_five_fail(self):
        third = Moment(9, (0, 1), "clip", 30.0, 0.1)
        self.engine.frame_encoder = Mock()
        self.engine.timeline = Mock(**{"second_opinion.return_value": [self.first, third]})
        with patch.object(search, "CHECKED_MOMENTS", 2):
            self.engine.checker.score.side_effect = [[0.1], [0.95]]
            answer, row = self.run_query()
            self.assertEqual((answer["time_s"], self.engine.checker.score.call_count), (self.second.time_s, 2))
            self.assertEqual(len(row["matches"]), 3)
            self.engine.checker.score.side_effect = [[0.1], [0.2], [0.95]]
            answer, _ = self.run_query()
            self.assertEqual(answer["time_s"], 30.0)

    def test_first_look_failure_keeps_the_best_pass_already_observed(self):
        self.engine.checker.score.side_effect = [[0.97], OSError("failed"), [0.95], [0.99]]
        answer, row = self.run_query()
        self.assertEqual(answer["time_s"], self.first.time_s)
        self.assertFalse(row["unchecked"])
        answer, _ = self.run_query()
        self.assertEqual(answer["time_s"], self.second.time_s)

    def test_failure_before_a_finished_first_look_returns_unchecked(self):
        self.engine.checker.score.side_effect = OSError("failed")
        answer, row = self.run_query()
        self.assertEqual(answer["time_s"], self.first.time_s)
        self.assertTrue(row["unchecked"])

    def test_failure_after_a_finished_first_look_leaves_not_found(self):
        self.engine.checker.score.side_effect = [[0.0], [0.0], OSError("failed")]
        answer, row = self.run_query()
        self.assertEqual(answer, {"id": 10, "status": "NOT_FOUND"})
        self.assertFalse(row["unchecked"])

    def test_cuda_memory_failure_retries_once_on_cpu(self):
        self.engine.checker.device = "cuda"
        self.engine.checker.score.side_effect = [torch.cuda.OutOfMemoryError("out of memory"), [0.95], [0.7]]
        answer, row = self.run_query()
        self.assertEqual(answer["time_s"], self.first.time_s)
        self.assertEqual(row["checker_cpu_retries"], 1)
        self.assertEqual(self.engine.checker.device, "cpu")
        self.engine.checker.model.to.assert_called_once_with("cpu")
