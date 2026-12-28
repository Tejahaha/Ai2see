"""Second tuning round: which images should the checker see, and which threshold fits them?

Fixed before scoring:

- a: the current input, the stored 1280-pixel frame and the winning view cut from it.
- b: the same whole frame, and the winning view cut from the full-resolution frame.
- c: the same whole frame, and the left and right halves of the full-resolution frame.
- A match is genuine if a right frame is among the three checked. It is kept if the returned frame is right.
- For each input, the threshold has the best average of genuine matches kept and false requests rejected.
  Neighboring thresholds with the same outcome form one interval, and the threshold is its middle.
  If two intervals are equal, the lower one wins.
- b replaces a only with a better average. c replaces the better of the two only if it gets at least two
  more calibration requests right.
- If the winner's average does not beat the current version, a at 0.8982, nothing changes.

Run it at commit 238cb06, before b was built in. The question is the same for all inputs. For c, its first line says that there are two closer crops.
"""

from argparse import ArgumentParser
from io import BytesIO
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from stage2_compare import read, verdict


CURRENT = 0.8982
TWO_CROPS = "The second and third images are closer crops of the same frame."


def outcome(rows: dict, reviews: dict, threshold: float) -> dict:
    kept, rejected, genuine, false = [], [], [], []
    for query, matches in rows.items():
        returned = next((match for match in matches if match["chance_of_yes"] >= threshold), None)
        if reviews[query].get("evidence") == "absent":
            false.append(query)
            if returned is None:
                rejected.append(query)
        elif "frames" in reviews[query]:
            right = [match for match in matches if verdict(reviews[query], match["video_id"], match["time_s"]) == "correct"]
            if right:
                genuine.append(query)
                if returned in right:
                    kept.append(query)
    return {
        "threshold": float(threshold), "average": (len(kept) / len(genuine) + len(rejected) / len(false)) / 2,
        "right": len(kept) + len(rejected), "genuine": len(genuine), "false": len(false),
        "lost": sorted(set(genuine) - set(kept)), "accepted": sorted(set(false) - set(rejected)),
    }


def choose(rows: dict, reviews: dict) -> dict:
    edges = np.unique([0, 1, *(match["chance_of_yes"] for matches in rows.values() for match in matches)])
    intervals = []
    for low, high in zip(edges[:-1], edges[1:]):
        result = outcome(rows, reviews, (low + high) / 2)
        if intervals and all(result[key] == intervals[-1][2][key] for key in ("lost", "accepted")):
            intervals[-1][1] = high
        else:
            intervals.append([low, high, result])
    low, high, _ = max(intervals, key=lambda interval: interval[2]["average"])  # The first, lowest one wins a tie.
    return {**outcome(rows, reviews, (low + high) / 2), "interval": [float(low), float(high)]}


def decide(chosen: dict, current: dict) -> str:
    best = "b" if chosen["b"]["average"] > chosen["a"]["average"] else "a"
    if chosen["c"]["right"] >= chosen[best]["right"] + 2:
        best = "c"
    return best if chosen[best]["average"] > current["average"] else "current version"


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    for name in ("index", "videos", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("queries", "review"):
        parser.add_argument(f"--{name}", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(Path.cwd()))
    from PIL import Image
    import torch
    from video_retrieval import checker as checker_module, frames
    from video_retrieval.clip import ClipEncoder
    from video_retrieval.retrieval import CHECKED_FRAMES, FrameIndex

    queries = [query for path in args.queries for query in read(path)]
    reviews = {query: review for path in args.review for query, review in read(path).items()}
    index, encoder = FrameIndex.load(args.index), ClipEncoder("auto")
    ranked = {query["id"]: index.best_frames(encoder.encode_text(query["text"]))[:CHECKED_FRAMES] for query in queries}
    del encoder

    # The full-resolution frames as an index would store them.
    wanted = {(match["video_id"], match["time_s"]) for best in ranked.values() for _, _, match in best}
    small_side, frames.STORED_SIDE = frames.STORED_SIDE, 1920
    full = {
        (video, time): frames.stored_jpeg(image) for video in sorted({video for video, _ in wanted})
        for time, image in frames.sampled_frames(args.videos / f"{video}.mp4", index.sample_hz) if (video, time) in wanted
    }

    def images(name: str, frame: int, view: int, match: dict) -> list:
        if name == "a":
            return list(index.frame_and_view(frame, view))
        whole = Image.open(BytesIO(full[match["video_id"], match["time_s"]])).convert("RGB")
        small = whole.copy()
        small.thumbnail((small_side, small_side))
        if name == "b":
            return [small, whole.crop(frames.view_boxes(*whole.size)[view])]
        middle = whole.width // 2
        return [small, whole.crop((0, 0, middle, whole.height)), whole.crop((middle, 0, *whole.size))]

    checker, question, inputs = checker_module.Checker("auto"), checker_module.QUESTION, {}
    for name in "abc":
        checker_module.QUESTION = question if name != "c" else question.replace(
            "The second image is a closer crop of the same frame.", TWO_CROPS)
        torch.cuda.reset_peak_memory_stats()
        rows = {}
        for query in queries:
            rows[query["id"]] = []
            for frame, view, match in ranked[query["id"]]:
                start = perf_counter()
                chance = checker.chance_of_yes(query["text"], *images(name, frame, view, match))
                rows[query["id"]].append({**match, "chance_of_yes": chance, "ms": (perf_counter() - start) * 1000})
        inputs[name] = {
            "chosen": choose(rows, reviews), "peak_gpu_gb": checker.peak_gpu_gb,
            "ms_per_frame_median": float(np.median([match["ms"] for matches in rows.values() for match in matches])),
            "queries": rows,
        }
        print(name, json.dumps({key: value for key, value in inputs[name].items() if key != "queries"}), flush=True)
    current = outcome(inputs["a"]["queries"], reviews, CURRENT)
    decision = decide({name: result["chosen"] for name, result in inputs.items()}, current)
    print("current", json.dumps(current), "\ndecision:", decision)
    args.out.write_text(
        json.dumps({"decision": decision, "current": current, "inputs": inputs}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
