"""Checks for the miss investigated in Stage 2, Q12: a man reaching toward the drinks table in V3.

The times and positions below were confirmed by eye. They are used here and never by the search.
"""

from pathlib import Path
from shutil import copy
from tempfile import TemporaryDirectory
import unittest

from video_retrieval.frames import view_boxes


CLIP = Path(__file__).resolve().parents[1] / "videos" / "V3.mp4"
QUERY = "Find someone in light blue reaching toward the drinks on the table next to the gym bleachers."
REACH = 43.0, 46.5

# Measured on V3 at 43.5 s: the visible part of the man plus the whole table.
FRAME_SIZE = 1920, 1080
EVIDENCE = 370, 464, 541, 693


def contains(view, box):
    return view[0] <= box[0] and view[1] <= box[1] and view[2] >= box[2] and view[3] >= box[3]


class Q12CauseTest(unittest.TestCase):
    """Needs no video, model or GPU."""

    def test_a_tile_holds_the_evidence_that_the_center_crop_cuts(self):
        center, *tiles = view_boxes(*FRAME_SIZE)
        self.assertFalse(contains(center, EVIDENCE), "the Stage 1 crop should cut the table")

        whole = [tile for tile in tiles if contains(tile, EVIDENCE)]
        self.assertTrue(whole, "no tile holds the man and the whole table")
        enlargement = (center[2] - center[0]) / (whole[0][2] - whole[0][0])
        self.assertAlmostEqual(enlargement, 1.5, places=2)


@unittest.skipUnless(CLIP.is_file(), "videos/V3.mp4 is missing")
class Q12FootageTest(unittest.TestCase):
    # Search here so that a broken pipeline is an error and not an expected failure.
    def setUp(self):
        from video_retrieval.retrieval import build_index, search_index

        with TemporaryDirectory() as directory:
            folder = Path(directory)
            copy(CLIP, folder)
            build_index(folder, folder / "index", rate=2, batch_size=32, device="auto")
            [self.answer], _, _ = search_index(
                folder / "index", [{"id": "Q12", "text": QUERY}], "auto", False,
            )

    # Known failure: the search finds the man at the table, but not during the confirmed reach.
    @unittest.expectedFailure
    def test_search_returns_the_reach(self):
        self.assertTrue(REACH[0] <= self.answer["time_s"] <= REACH[1], f"returned {self.answer['time_s']} s")


if __name__ == "__main__":
    unittest.main()
