"""Prepare and score only the confirmed requests from a private review sheet."""

from argparse import ArgumentParser
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from main import write_json


def read(path: Path) -> dict | list:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def score(answers: list[dict], labels: dict[str, dict]) -> dict:
    by_id = {answer["id"]: answer for answer in answers}
    if len(by_id) != len(answers) or set(by_id) != set(labels):
        raise ValueError("answers must contain the agreed locked request IDs exactly once")
    found, absent = 0, 0
    for query_id, label in labels.items():
        answer = by_id[query_id]
        if label["choice"] == "B":
            absent += answer["status"] == "NOT_FOUND"
        else:
            found += answer["status"] == "FOUND" and any(
                answer["video_id"] == video and start <= answer["time_s"] <= end
                for video, start, end in label["ranges"]
            )
    return {"correct": found + absent, "found_correct": found, "absent_correct": absent}


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--choices", type=Path, required=True)
    parser.add_argument("--queries", type=Path)
    parser.add_argument("--stage3", type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    manifest = {item["id"]: item for item in read(args.manifest)}
    choices = read(args.choices)
    if set(choices) - set(manifest) or set(choices.values()) - {"A", "B", "C"}:
        raise ValueError("expected a mapping of reviewed request IDs to A, B or C")
    labels = {key: {**manifest[key], "choice": choices[key]} for key in manifest if choices.get(key) in ("A", "B")}
    if args.queries:
        write_json(args.queries, [{"id": key, "text": label["text"]} for key, label in labels.items()])
    if args.out:
        if not (args.stage3 and args.candidate):
            parser.error("--out requires --stage3 and --candidate answer files")
        old, new = (score(read(path), labels) for path in (args.stage3, args.candidate))
        write_json(args.out, {
            "review_items": len(manifest), "answered": len(choices), "unanswered": len(manifest) - len(choices),
            "ambiguous": sum(choice == "C" for choice in choices.values()), "scored": len(labels),
            "present": sum(row["choice"] == "A" for row in labels.values()),
            "absent": sum(row["choice"] == "B" for row in labels.values()),
            "stage3": old, "candidate": new,
            "selected": "candidate" if new["correct"] > old["correct"] else "fallback",
        })


if __name__ == "__main__":
    main()
