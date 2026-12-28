"""Choose the Stage 3 rejection rule on the calibration queries.

`calibrate` compares three signals. All use the current model, and a higher value means a likelier match:

  raw_score      the best frame's score
  above_typical  the best frame's score minus the query's median frame score
  drop_a_word    minus the largest rise in the best frame's score when one word is removed

Fixed before scoring: a cutoff may lose at most 1 in 10 genuine matches and should then reject as many
absent requests as possible. Another signal replaces raw_score only if its AUC is at least 0.10 higher
and it rejects at least two more absent requests. Signals are never combined.
"""

from argparse import ArgumentParser
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np


# General English function words and request verbs. Every other word counts as descriptive.
SKIPPED_WORDS = set(
    "a an the this that these those some any and or but nor of in on at by to from with without into onto "
    "over under above below near beside behind between across along through during before after while as "
    "is are was were be been being am do does did has have had it its he she they them his her their who "
    "which what where when there here not no find show search locate get give look see display".split()
)


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def without_each_word(text: str) -> list[str]:
    """Return the text once per descriptive word, with that word removed."""
    body = text.rstrip(".?! ")
    words = body.split()
    return [
        " ".join(words[:place] + words[place + 1:]) + text[len(body):]
        for place, word in enumerate(words)
        if word.strip(",;:'\"()").lower() not in SKIPPED_WORDS
    ]


def measure(index_folder: Path, queries: list[dict], device: str) -> dict:
    sys.path.insert(0, str(Path.cwd()))
    import torch
    from torch.nn.functional import normalize
    from video_retrieval.clip import ClipEncoder
    from video_retrieval.retrieval import FrameIndex

    index, encoder = FrameIndex.load(index_folder), ClipEncoder(device)
    starts = index.frame_rows()
    ends = np.append(starts[1:], len(index.times))

    @torch.inference_mode()
    def encode(texts: list[str]) -> np.ndarray:
        features = encoder.model.encode_text(encoder.tokenize(texts).to(encoder.device))
        return normalize(features.float(), dim=-1).cpu().numpy()

    rows = {}
    for query in [queries[0], *queries]:  # The first pass only warms up the model.
        clock = [perf_counter()]
        scores = np.maximum.reduceat(index.embeddings @ encoder.encode_text(query["text"]), starts)
        best = int(np.argmax(scores))
        clock.append(perf_counter())
        above = scores[best] - np.median(scores)
        clock.append(perf_counter())
        shorter = without_each_word(query["text"])
        rises = (index.embeddings[starts[best]:ends[best]] @ encode(shorter).T).max(axis=0) - scores[best]
        clock.append(perf_counter())
        rows[query["id"]] = {
            "video_id": str(index.video_ids[starts[best]]),
            "time_s": float(index.times[starts[best]]),
            "signals": {
                "raw_score": float(scores[best]),
                "above_typical": float(above),
                "drop_a_word": float(-rises.max()),
            },
            "largest_rise_without": shorter[int(rises.argmax())],
            "ms": dict(zip(("raw_score", "above_typical", "drop_a_word"), (np.diff(clock) * 1000).tolist())),
        }
    return rows


def summarize(rows: dict, labels: dict, signal: str) -> dict:
    """Leave out queries whose evidence exists but whose returned frame is wrong."""
    value = {query: row["signals"][signal] for query, row in rows.items()}
    absent = np.array([value[query] for query in rows if labels[query]["evidence"] == "absent"])
    genuine = np.array([value[query] for query in rows if labels[query].get("frame") == "correct"])
    ordered = np.unique(np.concatenate((absent, genuine)))
    cutoffs = np.concatenate((ordered[:1], (ordered[:-1] + ordered[1:]) / 2))
    allowed = [cutoff for cutoff in cutoffs if (genuine < cutoff).sum() <= len(genuine) // 10]
    cutoff = max(allowed, key=lambda cutoff: ((absent < cutoff).sum(), -(genuine < cutoff).sum()))
    wins = (genuine[:, None] > absent).mean() + (genuine[:, None] == absent).mean() / 2
    return {
        "auc": round(float(wins), 3),
        "cutoff": float(cutoff),
        "absent_rejected": f"{(absent < cutoff).sum()} of {len(absent)}",
        "genuine_lost": f"{(genuine < cutoff).sum()} of {len(genuine)}",
        "added_ms_median": 0.0 if signal == "raw_score" else round(
            float(np.median([row["ms"][signal] for row in rows.values()])), 2),
    }


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    calibrate = commands.add_parser("calibrate")
    for name in ("index", "queries", "labels", "out"):
        calibrate.add_argument(f"--{name}", type=Path, required=True)
    calibrate.add_argument("--device", default="auto")
    args = parser.parse_args()

    rows, labels = measure(args.index, read(args.queries), args.device), read(args.labels)
    summary = {signal: summarize(rows, labels, signal) for signal in ("raw_score", "above_typical", "drop_a_word")}
    for signal, result in summary.items():
        print(signal, json.dumps(result))
    args.out.write_text(json.dumps({"summary": summary, "queries": rows}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
