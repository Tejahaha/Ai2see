"""Last trial: should the checker look at more moments, and at more views of each?

Fixed before scoring:

- D: check the top five moments, at least 2 s apart within a video, and return the one with the highest P(yes).
- E: the same, but try the three best-matching views of each moment as the close-up and keep the highest P(yes).
- The threshold of each follows the rule in stage3_input_trial.py. A match is genuine if a right frame is among
  the five checked.
- E wins if its average is at least that of the current version and it gets at least two more calibration
  requests right than D. Otherwise D wins if its average is at least that of the current version.

`score` runs the checker on all requests and needs the index. `decide` applies the rule to the saved scores.

`combine` came later, after the results of D and E on every group were known. Version F returns the answer of D, or
the answer of E if D returns NOT_FOUND. Both thresholds stay as they are. F replaces D if at least 15 of Q01-Q20 are
right, all false requests among them are rejected, and calibration is no worse than with D.
"""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
import sys
from time import perf_counter

from stage2_compare import read
from stage3_checker_evaluate import judge, returned
from stage3_input_trial import choose


VIEWS = 3
MIN_YES, MIN_YES_THREE_VIEWS = 0.8940, 0.9402


def score(index_folder: Path, queries: list[dict]) -> dict:
    sys.path.insert(0, str(Path.cwd()))
    from video_retrieval.checker import Checker
    from video_retrieval.clip import ClipEncoder
    from video_retrieval.retrieval import FrameIndex

    index, encoder, ranked = FrameIndex.load(index_folder), ClipEncoder("auto"), {}
    for query in queries:
        ranked[query["id"]] = index.best_moments(encoder.encode_text(query["text"]))
    del encoder
    checker, rows = Checker("auto"), {}
    for query in queries:
        rows[query["id"]] = []
        for frame, views, match in ranked[query["id"]]:
            chances, timings = [], []
            for view in views:
                start = perf_counter()
                chances.append(checker.chance_of_yes(query["text"], *index.frame_and_view(frame, view)))
                timings.append((perf_counter() - start) * 1000)
            rows[query["id"]].append({**match, "views": views, "chances_of_yes": chances, "ms": timings})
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


def combine(rows: dict, reviews: dict) -> dict:
    queries = {}
    for query, review in reviews.items():
        first = returned(highest_first(rows[query], 1), MIN_YES)
        both = first or returned(highest_first(rows[query], VIEWS), MIN_YES_THREE_VIEWS)
        queries[query] = {
            name: {**(match or {}), "outcome": judge(review, match)} for name, match in (("D", first), ("F", both))
        }
    totals = {}
    for name in ("D", "F"):
        outcomes = Counter(row[name]["outcome"] for row in queries.values())
        totals[name] = {"right": outcomes["correct"] + outcomes["absent, not found"], **dict(sorted(outcomes.items()))}
    return {"totals": totals, "queries": queries}


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    scoring, deciding, combining = (commands.add_parser(name) for name in ("score", "decide", "combine"))
    scoring.add_argument("--index", type=Path, required=True)
    scoring.add_argument("--queries", type=Path, nargs="+", required=True)
    for command in (deciding, combining):
        command.add_argument("--scores", type=Path, required=True)
        command.add_argument("--review", type=Path, nargs="+", required=True)
    deciding.add_argument("--input-scores", type=Path, required=True, help="Scores of the round before, for its average.")
    for command in (scoring, deciding, combining):
        command.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "score":
        result = score(args.index, [query for path in args.queries for query in read(path)])
    elif args.command == "combine":
        result = {path.as_posix(): combine(read(args.scores), read(path)) for path in args.review}
    else:
        reviews = {query: review for path in args.review for query, review in read(path).items()}
        result = decide(read(args.scores), reviews, read(args.input_scores)["inputs"]["b"]["chosen"])
        print(json.dumps(result, indent=1))
    args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
