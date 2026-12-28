"""Checks for the NOT_FOUND rule. Needs no video, model weights or GPU."""

from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from video_retrieval import retrieval
from video_retrieval.contact_sheet import render_contact_sheet
from video_retrieval.frames import stored_jpeg


class StandInEncoder:
    """Gives the best frame a score equal to the number in the query text."""

    device = device_name = "cpu"

    def __init__(self, device):
        pass

    def encode_text(self, text):
        return float(text) * np.eye(1, retrieval.EMBEDDING_SIZE, dtype=np.float32)[0]


class NotFoundTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        embeddings = np.zeros((3, retrieval.EMBEDDING_SIZE), np.float32)
        embeddings[1, 0] = 1
        jpegs = [stored_jpeg(Image.new("RGB", (1920, 1080), color)) for color in ("red", "green", "blue")]
        retrieval.FrameIndex(
            np.array(["A", "B", "B"]), np.array([0.0, 1.5, 2.0]), embeddings,
            np.frombuffer(b"".join(jpegs), np.uint8), np.cumsum([len(jpeg) for jpeg in jpegs]),
            np.array([(1920, 1080)] * 3), 2,
        ).save(self.folder)

    def search(self, *scores):
        queries = [{"id": f"X{place}", "text": str(score)} for place, score in enumerate(scores)]
        with patch.object(retrieval, "ClipEncoder", StandInEncoder):
            return retrieval.search_index(self.folder, queries, "cpu", True)

    def test_only_scores_below_the_cutoff_are_rejected(self):
        cutoff = retrieval.MIN_SCORE
        answers, _, top_matches = self.search(cutoff - 0.001, cutoff, cutoff + 0.001)
        self.assertEqual(answers[0], {"id": "X0", "status": "NOT_FOUND"})
        for answer in answers[1:]:
            self.assertEqual(list(answer), ["id", "status", "video_id", "time_s", "score"])
            self.assertEqual((answer["status"], answer["video_id"], answer["time_s"]), ("FOUND", "B", 1.5))
        self.assertEqual(top_matches[0]["matches"][0]["video_id"], "B")

    def test_the_index_returns_a_small_copy_of_the_right_frame_and_view(self):
        frame, view = retrieval.FrameIndex.load(self.folder).frame_and_view(1, 0)
        self.assertEqual((frame.size, view.size), ((1280, 720), (720, 720)))
        red, green, blue = frame.getpixel((640, 360))
        self.assertTrue(green > 100 and red < 20 and blue < 20)

    def test_the_contact_sheet_accepts_not_found(self):
        (self.folder / "A.mp4").touch()
        answers = self.folder / "answers.json"
        answers.write_text(json.dumps(self.search(0.0)[0]), encoding="utf-8")
        render_contact_sheet(self.folder, answers, self.folder / "sheet.png")
        self.assertTrue((self.folder / "sheet.png").is_file())


if __name__ == "__main__":
    unittest.main()
