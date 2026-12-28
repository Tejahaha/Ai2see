"""Checks for the stored frames and the NOT_FOUND rule. Needs no video, model weights or GPU."""

from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import json
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageColor
import torch

from video_retrieval import retrieval
from video_retrieval.checker import Checker
from video_retrieval.contact_sheet import render_contact_sheet
from video_retrieval.frames import stored_jpeg, view_boxes


# Color, video, time and ranking score of each frame.
FRAMES = [
    ("red", "A", 0.0, 0.8), ("lime", "B", 2.52, 1.0), ("blue", "B", 3.0, 0.9), ("black", "B", 4.52, 0.7),
    ("white", "C", 0.0, 0.6), ("yellow", "C", 2.0, 0.5), ("cyan", "C", 4.0, 0.4),
]
# Every frame has four views, which rank in the order 0, 2, 3, 1. The white frame has a patch in the center of three of them.
VIEW_LOSS = (0, 0.3, 0.1, 0.2)
PATCHES = {1: "orange", 2: "magenta", 3: "brown"}
COLORS = {name: np.array(ImageColor.getrgb(name)) for name in (*(name for name, *_ in FRAMES), *PATCHES.values())}


def picture(color):
    image = Image.new("RGB", (1920, 1080), color)
    for view, patch_color in PATCHES.items() if color == "white" else ():
        left, top, right, bottom = view_boxes(*image.size)[view]
        image.paste(patch_color, ((left + right) // 2 - 50, (top + bottom) // 2 - 50, (left + right) // 2 + 50, (top + bottom) // 2 + 50))
    return image


class StandInEncoder:
    """Ranks the frames by their score: lime, blue, red, black, white, yellow, cyan."""

    device = device_name = "cpu"

    def __init__(self, device):
        pass

    def encode_text(self, text):
        return np.eye(1, retrieval.EMBEDDING_SIZE, dtype=np.float32)[0]


class StandInChecker:
    """Accepts a frame if the request names its color. The later the name, the surer it is."""

    device = "cpu"
    peak_gpu_gb = None

    def __init__(self, device):
        pass

    def chance_of_yes(self, request, frame, view):
        pixel = np.array(view.getpixel((view.width // 2, view.height // 2)))
        color = min(COLORS, key=lambda name: np.abs(pixel - COLORS[name]).sum())
        words = request.split()
        return retrieval.MIN_YES + 0.01 * words.index(color) if color in words else retrieval.MIN_YES - 0.001


class NotFoundTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        colors, videos, times, scores = zip(*FRAMES)
        embeddings = np.zeros((len(FRAMES) * len(VIEW_LOSS), retrieval.EMBEDDING_SIZE), np.float32)
        embeddings[:, 0] = np.subtract.outer(scores, VIEW_LOSS).ravel()
        jpegs = [stored_jpeg(picture(color)) for color in colors]
        retrieval.FrameIndex(
            np.repeat(videos, len(VIEW_LOSS)), np.repeat(times, len(VIEW_LOSS)), embeddings,
            np.frombuffer(b"".join(jpegs), np.uint8), np.cumsum([len(jpeg) for jpeg in jpegs]),
            np.array([(1920, 1080)] * len(FRAMES)), 2,
        ).save(self.folder)

    def search(self, *texts):
        queries = [{"id": f"X{place}", "text": text} for place, text in enumerate(texts)]
        with (
            patch.object(retrieval, "ClipEncoder", StandInEncoder), patch.object(retrieval, "Checker", StandInChecker),
            redirect_stderr(StringIO()),
        ):
            return retrieval.search_index(self.folder, queries, "cpu", True)

    def test_the_moment_with_the_highest_chance_is_returned(self):
        answers, _, _ = self.search("yellow lime", "lime yellow", "black")
        # Black is exactly 2 s after lime, although 4.52 - 2.52 is slightly less than 2 for the computer.
        for answer, expected in zip(answers, (("B", 2.52), ("C", 2.0), ("B", 4.52))):
            self.assertEqual(list(answer), ["id", "status", "video_id", "time_s", "score"])
            self.assertEqual((answer["status"], answer["video_id"], answer["time_s"]), ("FOUND", *expected))

    def test_nothing_is_returned_when_no_checked_moment_passes(self):
        # Blue is only 0.48 s after lime, which ranks higher, and cyan is the sixth moment.
        answers, metrics, top_matches = self.search("purple", "blue", "cyan")
        self.assertEqual(answers, [{"id": f"X{place}", "status": "NOT_FOUND"} for place in range(3)])
        self.assertEqual(metrics["close_ups_checked"], 3 * 5 * 3)
        for query in top_matches:
            self.assertEqual(
                [(match["video_id"], match["time_s"]) for match in query["matches"]],
                [("B", 2.52), ("A", 0.0), ("B", 4.52), ("C", 0.0), ("C", 2.0)],
            )
            self.assertTrue(all(len(match["chances_of_yes"]) == 3 for match in query["matches"]))
            self.assertLess(max(max(match["chances_of_yes"]) for match in query["matches"]), retrieval.MIN_YES)

    def test_more_close_ups_are_checked_only_when_no_moment_passes(self):
        # The later a color is named, the higher its chance: 0.894 for the first word and 0.944 for the sixth.
        answers, metrics, _ = self.search(
            "a a a a a magenta", "a a a a a brown", "magenta", "a a a a a orange", "lime a a a a magenta",
        )
        self.assertEqual([answer.get("video_id") for answer in answers], ["C", "C", None, None, "B"])
        self.assertEqual(metrics["close_ups_checked"], 4 * 15 + 5)  # Lime passes in the first step.

    def test_without_the_checker_the_top_frame_is_returned_with_a_warning(self):
        queries, stderr = [{"id": "X0", "text": "purple"}], StringIO()
        with (
            patch.object(retrieval, "ClipEncoder", StandInEncoder),
            patch.object(retrieval, "Checker", side_effect=OSError("no network")), redirect_stderr(stderr),
        ):
            [answer], metrics, _ = retrieval.search_index(self.folder, queries, "cpu", False)
        self.assertEqual((answer["status"], answer["video_id"], answer["time_s"]), ("FOUND", "B", 2.52))
        self.assertEqual((metrics["checker_device"], metrics["close_ups_checked"], metrics["unchecked_queries"]), (None, 0, 1))
        for text in ("WARNING: the checker could not be loaded.", "OSError: no network", "X0: FOUND, unchecked"):
            self.assertIn(text, stderr.getvalue())

    def test_a_failure_during_a_query_leaves_only_that_query_unchecked(self):
        class FailingChecker(StandInChecker):
            """Fails on the third moment. The second one, red, has a passing score by then."""

            def chance_of_yes(self, request, frame, view):
                self.calls = getattr(self, "calls", 0) + 1
                if "fails" in request and self.calls % 5 == 3:
                    raise RuntimeError("out of memory")
                return super().chance_of_yes(request, frame, view)

        queries = [{"id": 1, "text": "yellow"}, {"id": 2, "text": "red fails"}, {"id": 3, "text": "black"}]
        stderr = StringIO()
        with (
            patch.object(retrieval, "ClipEncoder", StandInEncoder), patch.object(retrieval, "Checker", FailingChecker),
            redirect_stderr(stderr),
        ):
            answers, metrics, _ = retrieval.search_index(self.folder, queries, "cpu", True)
        self.assertEqual(
            [(answer["id"], answer["status"], answer["video_id"], answer["time_s"]) for answer in answers],
            [(1, "FOUND", "C", 2.0), (2, "FOUND", "B", 2.52), (3, "FOUND", "B", 4.52)],
        )
        self.assertEqual(list(answers[1]), list(answers[0]))
        self.assertEqual(metrics["unchecked_queries"], 1)
        for text in ("WARNING: the checker failed on query 2.", "RuntimeError: out of memory", "2: FOUND, unchecked"):
            self.assertIn(text, stderr.getvalue())
        self.assertEqual(stderr.getvalue().count("unchecked ("), 1)

    def test_an_unusable_score_counts_as_no(self):
        class Inputs(dict):
            def to(self, device):
                return self

        checker = Checker.__new__(Checker)  # Without loading the model.
        checker.device, checker.yes, checker.no = "cpu", [0], [1]
        checker.processor = SimpleNamespace(apply_chat_template=lambda *_, **__: Inputs())
        never, broken = float("-inf"), float("nan")
        for logits, expected in (([3.0, 3.0, 0.0], 0.5), ([never, never, 0.0], 0), ([broken, broken, broken], 0)):
            checker.model = lambda logits=logits, **_: SimpleNamespace(logits=torch.tensor([[logits]]))
            self.assertAlmostEqual(checker.chance_of_yes("anything"), expected)

    def test_the_index_returns_the_right_frame_and_a_sharp_view(self):
        frame, view = retrieval.FrameIndex.load(self.folder).frame_and_view(1, 0)
        self.assertEqual((frame.size, view.size), ((1280, 720), (1080, 1080)))
        red, green, blue = frame.getpixel((640, 360))
        self.assertTrue(green > 200 and red < 20 and blue < 20)

    def test_the_contact_sheet_accepts_not_found(self):
        (self.folder / "A.mp4").touch()
        answers = self.folder / "answers.json"
        answers.write_text(json.dumps(self.search("purple")[0]), encoding="utf-8")
        render_contact_sheet(self.folder, answers, self.folder / "sheet.png")
        self.assertTrue((self.folder / "sheet.png").is_file())


if __name__ == "__main__":
    unittest.main()
