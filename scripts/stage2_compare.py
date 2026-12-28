"""Compare two versions of the search on the same frames.

`rank` scores every frame with the code in the current directory, so run it from a checkout of each
version. `compare` joins two rankings with the human verdicts, which are used here and never by the search.
"""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def rank(index: Path, queries: Path) -> dict:
    sys.path.insert(0, str(Path.cwd()))
    from video_retrieval.clip import ClipEncoder

    # Read the file directly because each version accepts only its own index format.
    with np.load(index / "frames.npz", allow_pickle=False) as saved:
        frames = list(zip(saved["video_ids"].tolist(), saved["times"].tolist()))
        embeddings = saved["embeddings"]
    starts = [row for row, frame in enumerate(frames) if row == 0 or frame != frames[row - 1]]
    encoder = ClipEncoder("auto")
    rankings = {}
    for query in read(queries):
        scores = np.maximum.reduceat(embeddings @ encoder.encode_text(query["text"]), starts)
        order = np.argsort(-scores, kind="stable")
        rankings[query["id"]] = [[*frames[starts[frame]], float(scores[frame])] for frame in order]
    return rankings


def in_range(review: dict, video: str, time: float) -> bool:
    return any(video == name and start <= time <= end for name, start, end in review.get("ranges", []))


def verdict(review: dict, video: str, time: float) -> str:
    """Use the accepted ranges, then the frames judged one by one, then the rule for all other frames."""
    if in_range(review, video, time):
        return "correct"
    judged = {(name, at): result for name, at, result in review.get("frames", [])}
    return judged.get((video, time), review.get("elsewhere", "needs my check"))


def compare(before: dict, after: dict, reviews: dict) -> list[dict]:
    rows = []
    for query, old in before.items():
        new = after[query]
        old_rank = {(video, time): place for place, (video, time, _) in enumerate(old, start=1)}
        new_rank = {(video, time): place for place, (video, time, _) in enumerate(new, start=1)}
        if old_rank.keys() != new_rank.keys():
            raise ValueError(f"{query}: the two versions ranked different frames")

        def describe(video: str, time: float) -> dict:
            frame = video, time
            return {"video_id": video, "time_s": time, "rank_before": old_rank[frame], "rank_after": new_rank[frame]}

        row = {
            "id": query,
            "before": {**describe(*old[0][:2]), "verdict": verdict(reviews[query], *old[0][:2])},
            "after": {**describe(*new[0][:2]), "verdict": verdict(reviews[query], *new[0][:2])},
            "top_five_before": [describe(video, time) for video, time, _ in old[:5]],
            "top_five_after": [describe(video, time) for video, time, _ in new[:5]],
        }
        accepted = [frame for frame in old_rank if in_range(reviews[query], *frame)]
        if accepted:
            row["best_correct_frame_before"] = describe(*min(accepted, key=old_rank.get))
            row["best_correct_frame_after"] = describe(*min(accepted, key=new_rank.get))
        rows.append(row)
    return rows


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    ranking = commands.add_parser("rank")
    ranking.add_argument("--index", type=Path, required=True)
    ranking.add_argument("--queries", type=Path, required=True)
    comparison = commands.add_parser("compare")
    for name in ("before", "after", "review"):
        comparison.add_argument(f"--{name}", type=Path, required=True)
    for command in (ranking, comparison):
        command.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    if args.command == "rank":
        result = rank(args.index, args.queries)
    else:
        result = compare(read(args.before), read(args.after), read(args.review))
        for row in result:
            old, new = row["before"], row["after"]
            print(
                f"{row['id']}  {old['video_id']} {old['time_s']:g} s ({old['verdict']}) -> "
                f"{new['video_id']} {new['time_s']:g} s ({new['verdict']})  "
                f"old winner now {old['rank_after']}, new winner was {new['rank_before']}"
            )
        for side in ("before", "after"):
            print(side, dict(Counter(row[side]["verdict"] for row in result)))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
