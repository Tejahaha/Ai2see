"""Last trial: should the checker look at more moments, and at more views of each?

Fixed before scoring:

- D: check the top five moments, at least 2 s apart within a video, and return the one with the highest P(yes).
- E: the same, but try the three best-matching views of each moment as the close-up and keep the highest P(yes).
- The threshold of each follows the rule in stage3_input_trial.py. A match is genuine if a right frame is among
  the five checked.
- E wins if its average is at least that of the current version and it gets at least two more calibration
  requests right than D. Otherwise D wins if its average is at least that of the current version.

`score` runs the checker on all requests and needs the index. `decide` applies the rule to the saved scores.
"""

from argparse import ArgumentParser
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from stage2_compare import read
from stage3_input_trial import choose


VIEWS = 3


def score(index_folder: Path, queries: list[dict]) -> dict:
    sys.path.insert(0, str(Path.cwd()))
    from video_retrieval.checker import Checker
    from video_retrieval.clip import ClipEncoder
    from video_retrieval.retrieval import FrameIndex

    index, encoder, ranked = FrameIndex.load(index_folder), ClipEncoder("auto"), {}
    starts = np.append(index.frame_rows(), len(index.times))
    for query in queries:
        vector = encoder.encode_text(query["text"])
        ranked[query["id"]] = [
            (frame, np.argsort(-(index.embeddings[starts[frame]:starts[frame + 1]] @ vector), kind="stable")[:VIEWS], match)
            for frame, _, match in index.best_moments(vector)
        ]
    del encoder
    checker, rows = Checker("auto"), {}
    for query in queries:
        rows[query["id"]] = []
        for frame, views, match in ranked[query["id"]]:
            chances, timings = [], []
            for view in views:
                start = perf_counter()
                chances.append(checker.chance_of_yes(query["text"], *index.frame_and_view(frame, int(view))))
                timings.append((perf_counter() - start) * 1000)
            rows[query["id"]].append({**match, "views": views.tolist(), "chances_of_yes": chances, "ms": timings})
    return rows


def highest_first(moments: list[dict], views: int) -> list[dict]:
    """The rule takes the first match that passes, which is then the highest one."""
    matches = [
        {"video_id": moment["video_id"], "time_s": moment["time_s"], "chance_of_yes": max(moment["chances_of_yes"][:views])}
        for moment in moments
    ]
    return sorted(matches, key=lambda match: -match["chance_of_yes"])


def decide(rows: dict, reviews: dict, current: dict) -> dict:
    chosen = {
        name: choose({query: highest_first(rows[query], views) for query in reviews}, reviews)
        for name, views in (("D", 1), ("E", VIEWS))
    }
    if chosen["E"]["average"] >= current["average"] and chosen["E"]["right"] >= chosen["D"]["right"] + 2:
        decision = "E"
    else:
        decision = "D" if chosen["D"]["average"] >= current["average"] else "current version"
    return {"decision": decision, "current": current, **chosen}


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    scoring, deciding = commands.add_parser("score"), commands.add_parser("decide")
    scoring.add_argument("--index", type=Path, required=True)
    scoring.add_argument("--queries", type=Path, nargs="+", required=True)
    deciding.add_argument("--scores", type=Path, required=True)
    deciding.add_argument("--review", type=Path, nargs="+", required=True)
    deciding.add_argument("--input-scores", type=Path, required=True, help="Scores of the round before, for its average.")
    for command in (scoring, deciding):
        command.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "score":
        result = score(args.index, [query for path in args.queries for query in read(path)])
    else:
        reviews = {query: review for path in args.review for query, review in read(path).items()}
        result = decide(read(args.scores), reviews, read(args.input_scores)["inputs"]["b"]["chosen"])
        print(json.dumps(result, indent=1))
    args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
