"""Choose the checker's first threshold on the calibration queries, then compare five systems.

`calibrate` belongs to the first round. Run it at commit 7f08c30. It scores the frames that the search would check, with the search's own code and stored images.
The rule is the one from the trial, fixed before scoring: the threshold may lose at most one genuine match
and then rejects as many false requests as possible. Fewer lost matches break a tie, and it lies midway
between two neighboring scores. Go only if at least 9 of 14 false requests are rejected and at most 1
genuine match is lost.

`compare` judges always answering FOUND, the old score cutoff, the two earlier checker versions and the final one.
With --labels it also counts the pairs in which both answers are right.
The human reviews are used here and never by the search.
"""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from stage2_compare import read, verdict


OLD_CUTOFF = 0.1085
SYSTEMS = ("always_found", "cutoff", "first_checker", "second_checker", "checker")


def returned(matches: list[dict], threshold: float) -> dict | None:
    return next((match for match in matches if match["chance_of_yes"] >= threshold), None)


def choose(rows: dict, reviews: dict) -> dict:
    """Use the requests whose evidence is absent or whose first frame is a genuine match."""
    absent = [query for query in rows if reviews[query].get("evidence") == "absent"]
    genuine = [query for query in rows if judge(reviews[query], rows[query][0]) == "correct"]
    ordered = np.unique([max(match["chance_of_yes"] for match in rows[query]) for query in absent + genuine])

    def result(threshold: float) -> dict:
        lost = [query for query in genuine if judge(reviews[query], returned(rows[query], threshold)) != "correct"]
        rejected = [query for query in absent if returned(rows[query], threshold) is None]
        return {"threshold": float(threshold), "false_requests": len(absent), "rejected": len(rejected),
                "accepted": sorted(set(absent) - set(rejected)), "genuine_matches": len(genuine), "lost": lost}

    allowed = [one for one in map(result, (ordered[:-1] + ordered[1:]) / 2) if len(one["lost"]) <= 1]
    best = max(allowed, key=lambda one: (one["rejected"], -len(one["lost"])))
    return {**best, "go": best["rejected"] >= 9}


def calibrate(index_folder: Path, queries: list[dict], reviews: dict, device: str) -> dict:
    sys.path.insert(0, str(Path.cwd()))
    from video_retrieval.checker import Checker
    from video_retrieval.clip import ClipEncoder
    from video_retrieval.retrieval import CHECKED_FRAMES, FrameIndex

    index, encoder = FrameIndex.load(index_folder), ClipEncoder(device)
    ranked = {query["id"]: index.best_frames(encoder.encode_text(query["text"])) for query in queries}
    del encoder
    checker, rows = Checker(device), {}
    for query in queries:
        rows[query["id"]] = []
        for frame, view, match in ranked[query["id"]][:CHECKED_FRAMES]:
            start = perf_counter()
            chance = checker.chance_of_yes(query["text"], *index.frame_and_view(frame, view))
            rows[query["id"]].append({**match, "chance_of_yes": chance, "ms": (perf_counter() - start) * 1000})
    return {"device": checker.device, "chosen": choose(rows, reviews), "queries": rows}


def judge(review: dict, answer: dict | None) -> str:
    """Return absent or unclear, not found, or the human verdict on the returned frame."""
    evidence = review.get("evidence", "present")
    if answer is None or answer.get("status") == "NOT_FOUND":
        return "not found" if evidence == "present" else f"{evidence}, not found"
    if evidence != "present" and "frames" not in review:
        return f"{evidence}, found"
    return verdict(review, answer["video_id"], answer["time_s"])


def compare(
    answers: list[dict], first: list[dict], second: list[dict], top_matches: list[dict], reviews: dict, labels: dict,
) -> dict:
    final, one, two = ({answer["id"]: answer for answer in run} for run in (answers, first, second))
    rows = {}
    for query in (query for query in top_matches if query["id"] in reviews):
        name, best = query["id"], query["matches"][0]
        systems = {
            "always_found": best, "cutoff": best if best["score"] >= OLD_CUTOFF else None,
            "first_checker": one[name], "second_checker": two[name], "checker": final[name],
        }
        rows[name] = {
            system: {**({key: match[key] for key in ("video_id", "time_s")} if match and "time_s" in match else {}),
                     "outcome": judge(reviews[name], match)}
            for system, match in systems.items()
        }
    totals = {
        system: dict(sorted(Counter(row[system]["outcome"] for row in rows.values()).items()))
        for system in SYSTEMS
    }
    for system in SYSTEMS[1:]:
        lost = {name: row["always_found"]["outcome"] for name, row in rows.items() if row[system]["outcome"] == "not found"}
        totals[f"evidence_exists_but_{system}_says_not_found"] = lost
    if labels:
        pairs = {}
        for name, row in rows.items():
            for system in SYSTEMS:
                right = row[system]["outcome"] in ("correct", "absent, not found")
                pairs.setdefault(labels[name]["pair"], {}).setdefault(system, []).append(right)
        totals["pairs_right"] = {system: [pair for pair in pairs if all(pairs[pair][system])] for system in SYSTEMS}
    return {"totals": totals, "queries": rows}


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    calibration, comparison = commands.add_parser("calibrate"), commands.add_parser("compare")
    for command, names in ((calibration, ("index", "queries", "review")), (comparison, ("answers", "first", "second", "top-matches"))):
        for name in (*names, "out"):
            command.add_argument(f"--{name}", type=Path, required=True)
    calibration.add_argument("--device", default="auto")
    comparison.add_argument("--review", type=Path, nargs="+", required=True, help="One file per group.")
    comparison.add_argument("--labels", type=Path, help="Labels with a pair number for each request.")
    args = parser.parse_args()

    if args.command == "calibrate":
        result = calibrate(args.index, read(args.queries), read(args.review), args.device)
        print(json.dumps(result["chosen"]))
    else:
        result = {
            path.as_posix(): compare(
                read(args.answers), read(args.first), read(args.second), read(args.top_matches), read(path),
                read(args.labels) if args.labels else {},
            ) for path in args.review
        }
        for name, group in result.items():
            print(name, json.dumps(group["totals"], indent=1))
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
