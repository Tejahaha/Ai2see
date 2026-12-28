"""Score the labeled event-order requests by type. Labels are used here only, never by search."""

from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from main import write_json


REQUESTS = ROOT / "submission/stage4/event-order/requests.json"


def is_correct(request: dict, answer: dict) -> bool:
    if request["kind"] != "true":
        return answer["status"] == "NOT_FOUND"
    return answer["status"] == "FOUND" and any(
        answer["video_id"] == video and start <= answer["time_s"] <= end for video, start, end in request["ranges"]
    )


def evaluate(requests: list[dict], rows: list[dict]) -> dict:
    """Compare rejection of unconfirmed conditions with returning the main event anyway."""
    by_id = {row["answer"]["id"]: row for row in rows}
    results, totals = [], defaultdict(lambda: {"requests": 0, "reject": 0, "main_event_fallback": 0})
    for request in requests:
        answer, diagnostic = by_id[request["id"]]["answer"], by_id[request["id"]]["diagnostic"]
        main_event = diagnostic.get("main_event_only") if diagnostic.get("order") == "condition not found" else None
        fallback = {**answer, "status": "FOUND", **main_event} if main_event and answer["status"] != "FOUND" else answer
        result = {**request, "order": diagnostic.get("order"), "answer": answer,
                  "reject": is_correct(request, answer), "main_event_fallback": is_correct(request, fallback)}
        results.append(result)
        counts = totals[request["kind"]]
        counts["requests"] += 1
        for rule in ("reject", "main_event_fallback"):
            counts[rule] += result[rule]

    def balanced(rule: str) -> float:
        negatives = [counts for kind, counts in totals.items() if kind != "true"]
        accepted = totals["true"][rule] / totals["true"]["requests"]
        rejected = sum(counts[rule] for counts in negatives) / sum(counts["requests"] for counts in negatives)
        return (accepted + rejected) / 2

    return {
        "correct": sum(row["reject"] for row in results), "requests": len(results), "by_kind": totals,
        "balanced_accuracy": {rule: balanced(rule) for rule in ("reject", "main_event_fallback")}, "results": results,
    }


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=Path, default=REQUESTS)
    parser.add_argument("--progress", type=Path, required=True, help="The --progress-jsonl file of a search run.")
    parser.add_argument("--result", type=Path, required=True)
    args = parser.parse_args()
    requests = json.loads(args.requests.read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in args.progress.read_text(encoding="utf-8").splitlines()]
    result = evaluate(requests, rows)
    write_json(args.result, result)
    print(f"{result['correct']} of {result['requests']} correct, balanced accuracy {result['balanced_accuracy']}")
    for kind, counts in result["by_kind"].items():
        print(f"  {kind}: {counts['reject']} of {counts['requests']}")
    for row in result["results"]:
        if not row["reject"]:
            print(f"  wrong {row['id']} ({row['kind']}): {row['order']}, {row['answer']}")


if __name__ == "__main__":
    main()
