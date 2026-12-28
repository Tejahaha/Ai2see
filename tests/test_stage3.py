"""Checks for the stored frames and the NOT_FOUND rule. Needs no video, model weights or GPU."""

from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageColor

from video_retrieval import retrieval
from video_retrieval.contact_sheet import render_contact_sheet
from video_retrieval.frames import stored_jpeg


# Color, video, time and ranking score of each frame.
FRAMES = [
    ("red", "A", 0.0, 0.8), ("lime", "B", 1.5, 1.0), ("blue", "B", 2.0, 0.9), ("black", "B", 3.5, 0.7),
    ("white", "C", 0.0, 0.6), ("yellow", "C", 2.0, 0.5), ("cyan", "C", 4.0, 0.4),
]
COLORS = {name: np.array(ImageColor.getrgb(name)) for name, *_ in FRAMES}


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
        embeddings = np.zeros((len(FRAMES), retrieval.EMBEDDING_SIZE), np.float32)
        embeddings[:, 0] = scores
        jpegs = [stored_jpeg(Image.new("RGB", (1920, 1080), color)) for color in colors]
        retrieval.FrameIndex(
            np.array(videos), np.array(times), embeddings,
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
        answers, _, _ = self.search("yellow lime", "lime yellow", "black")  # Black is exactly 2 s after lime.
        for answer, expected in zip(answers, (("B", 1.5), ("C", 2.0), ("B", 3.5))):
            self.assertEqual(list(answer), ["id", "status", "video_id", "time_s", "score"])
            self.assertEqual((answer["status"], answer["video_id"], answer["time_s"]), ("FOUND", *expected))

    def test_nothing_is_returned_when_no_checked_moment_passes(self):
        # Blue is only 0.5 s after lime, which ranks higher, and cyan is the sixth moment.
        answers, metrics, top_matches = self.search("purple", "blue", "cyan")
        self.assertEqual(answers, [{"id": f"X{place}", "status": "NOT_FOUND"} for place in range(3)])
        self.assertEqual(metrics["frames_checked"], 15)
        for query in top_matches:
            self.assertEqual(
                [(match["video_id"], match["time_s"]) for match in query["matches"]],
                [("B", 1.5), ("A", 0.0), ("B", 3.5), ("C", 0.0), ("C", 2.0)],
            )
            self.assertTrue(all(match["chance_of_yes"] < retrieval.MIN_YES for match in query["matches"]))

    def test_without_the_checker_the_top_frame_is_returned_with_a_warning(self):
        queries, stderr = [{"id": "X0", "text": "purple"}], StringIO()
        with (
            patch.object(retrieval, "ClipEncoder", StandInEncoder),
            patch.object(retrieval, "Checker", side_effect=OSError("no network")), redirect_stderr(stderr),
        ):
            [answer], metrics, _ = retrieval.search_index(self.folder, queries, "cpu", False)
        self.assertEqual((answer["status"], answer["video_id"], answer["time_s"]), ("FOUND", "B", 1.5))
        self.assertEqual((metrics["checker_device"], metrics["frames_checked"]), (None, 0))
        for text in ("WARNING: the checker could not be loaded.", "OSError: no network", "X0: FOUND, unchecked"):
            self.assertIn(text, stderr.getvalue())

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
