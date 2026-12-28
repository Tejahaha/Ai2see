"""Compare the Stage 3 reproduction and audit the first failure on each public miss."""

from argparse import ArgumentParser
import json
from pathlib import Path

from stage3_checker_evaluate import judge


MISSES = {
    "Q05": ("V2", 49.5, "request and ordering",
            "The pedestrian moves left from 49.5 s to 52.5 s. The foreground bus passes at 19.0 s and the cyclist at 34.5 s."),
    "Q11": ("V4", 30.0, "ranking",
            "The person bends over the black bag beside the table. All five ranked frames are in the waiting room."),
    "Q12": ("V3", 44.0, "ranking",
            "The light-blue person leans over the drinks table. At the top-ranked 53.0 s they are standing by it."),
    "Q19": ("V4", 51.0, "first and second checker passes",
            "At the snack table, the dark-clothed customer reaches across the table. The matching frame is fourth in the ranked list."),
}


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def frame_text(frame: dict) -> str:
    if frame.get("status") == "NOT_FOUND":
        return "NOT_FOUND"
    return f"{frame['video_id']} {frame['time_s']:g} s"


def compare_matches(prior: list[dict], replay: list[dict]) -> tuple[list[float], list[float]]:
    rank_errors, checker_errors = [], []
    for old_row, new_row in zip(prior, replay, strict=True):
        if old_row["id"] != new_row["id"]:
            raise ValueError("replay query order differs from Stage 3")
        for old, new in zip(old_row["matches"], new_row["matches"], strict=True):
            if (old["video_id"], old["time_s"]) != (new["video_id"], new["time_s"]):
                raise ValueError(f"replay changed candidate order for {old_row['id']}")
            rank_errors.append(abs(old["score"] - new["score"]))
            checker_errors.extend(abs(a - b) for a, b in zip(old["chances_of_yes"], new["chances_of_yes"], strict=True))
    return rank_errors, checker_errors


def score_query(answer: dict, matches: list[dict], review: dict) -> dict:
    query = answer["id"]
    failure = MISSES[query][2] if query in MISSES else None
    first = [match["chances_of_yes"][0] for match in matches]
    second = [score for match in matches for score in match["chances_of_yes"][1:]]
    chosen_rank = next((rank for rank, match in enumerate(matches, 1) if
                        (match["video_id"], match["time_s"]) == (answer.get("video_id"), answer.get("time_s"))), None)
    candidates = [{**match, "footage_verdict": judge(review, match)} for match in matches]
    first_correct_rank = next((rank for rank, match in enumerate(candidates, 1)
                               if match["footage_verdict"] == "correct"), None)
    outcome = judge(review, answer)
    return {
        "id": query, "answer": answer, "first_failure": failure, "candidates": candidates,
        "footage_review": review.get("evidence", "present"), "outcome": outcome,
        "selected_rank": chosen_rank, "first_reviewed_correct_rank": first_correct_rank,
        "first_pass": {"candidates": len(first), "peak_probability": max(first)},
        "second_pass": {"close_ups": len(second), "peak_new_probability": max(second, default=None)},
    }


def add_profile(result: dict, profile: dict) -> None:
    if profile["status"] != "complete":
        raise ValueError("Stage 3 profiling is incomplete")
    profiled = profile["rows"]
    ranks, chances = compare_matches(
        [{"id": row["id"], "matches": row["candidates"]} for row in result["queries"]],
        [{"id": row["id"], "matches": [
            {**match, "chances_of_yes": match["chances"]} for match in row["moments"]
        ]} for row in profiled],
    )
    steps = dict.fromkeys(step for row in profiled for step in row["step_ms"])
    result["profile_totals"] = {
        "device": profile["device"],
        "ranking_scores_compared": len(ranks), "max_ranking_score_error": max(ranks),
        "checker_scores_compared": len(chances), "max_checker_score_error": max(chances),
        "images": sum(row["images"] for row in profiled),
        "image_tokens": sum(row["image_tokens"] for row in profiled),
        "setup_ms": profile["setup"]["step_ms"],
        "query_step_ms": {step: sum(row["step_ms"].get(step, 0) for row in profiled) for step in steps},
    }
    for row, measured in zip(result["queries"], profiled, strict=True):
        row["profile"] = {key: measured[key] for key in ("query_ms", "step_ms", "step_memory", "images", "image_tokens")}


def add_oracles(result: dict, probes: dict) -> None:
    baseline = result["baseline_correct_of_20"]
    replays = result["perfect_output_replay"]
    if {row["id"] for row in probes["rank_oracle"]} != {"Q11", "Q12"}:
        raise ValueError("ranking oracle probes are incomplete")
    recovered = [row["id"] for row in probes["rank_oracle"] if row["passes_stage3"]]
    replays["ranking"] = {
        "correct_of_20": baseline + len(recovered), "recovered": recovered, "measured_probes": probes["rank_oracle"],
        "reason": "Supply an independently identified correct moment among the five candidates. Keep the original crop policy and checker thresholds.",
    }
    if {row["id"] for row in probes["crop_oracle"]} != {"Q05", "Q19"}:
        raise ValueError("crop oracle probes are incomplete")
    recovered = [row["id"] for row in probes["crop_oracle"] if row["passes_stage3"] and row["id"] == "Q19"]
    replays["image preparation"] = {
        "correct_of_20": baseline + len(recovered), "recovered": recovered, "measured_probes": probes["crop_oracle"],
        "reason": "Pair the original full frame with a manually placed close-up. Q05 still needs earlier evidence, regardless of how well the pedestrian is framed.",
    }


def markdown(result: dict) -> str:
    lines = [
        "# Stage 3 reproduction and module scorecards", "",
        f"The replay reproduced {result['exact_answer_matches']}/{result['public_queries']} answer objects. "
        f"The maximum absolute difference was {result['max_ranking_score_error']:.6g} across "
        f"{result['ranking_scores_compared']} ranking scores and {result['max_checker_score_error']:.6g} "
        f"across {result['checker_scores_compared']} checker scores.", "",
    ]
    if "replay_runtime" in result:
        timing = result["replay_runtime"]
        text = (f"The separate Stage 3 replay covered {timing['queries']} queries. Its median query time was "
                f"{timing['query_ms_median']/1000:.2f} s and its p95 was {timing['query_ms_p95']/1000:.2f} s.")
        if timing.get("checker_peak_gpu_gb") is not None:
            text += f" The checker reserved up to {timing['checker_peak_gpu_gb']:.2f} GB on GPU."
        lines.extend([text, ""])
    lines.extend([
        "## First failure in the four misses", "",
        "| Request | Evidence time | First failure | Peak checker score | Footage |",
        "| --- | --- | --- | ---: | --- |",
    ])
    for key, row in result["misses"].items():
        lines.append(f"| {key} | {row['video_id']} {row['evidence_time_s']} s | {row['first_failure']} | "
                     f"{row['peak_checker_score']:.4f} | {row['footage']} |")
    lines.extend([
        "", "## Supplying corrected output one module at a time", "",
        "Counts for ranking and image preparation cover the specific substitutions below. The checker-verdict row uses reviewed footage labels.", "",
        "| Module | Correct of 20 | What the comparison establishes |", "| --- | ---: | --- |",
    ])
    for module, row in result["perfect_output_replay"].items():
        count = row["correct_of_20"] if row["correct_of_20"] is not None else "Unmeasured"
        lines.append(f"| {module} | {count} | {row['reason']} |")
    for module in ("ranking", "image preparation"):
        probes = result["perfect_output_replay"][module].get("measured_probes", [])
        if not probes:
            continue
        scores = []
        for row in probes:
            chances = row["chances"] if "chances" in row else [row["checker_score"]]
            probabilities = ", ".join(f"{score:.4f}" for score in chances)
            scores.append(f"{row['id']} at {frame_text(row)} ({probabilities})")
        lines.extend(["", f"The {module} probes produced these yes probabilities in crop order. {', '.join(scores)}."])
    lines.extend([
        "", "## Per-query scorecards", "",
        "Stage 3 judged the submitted footage and used thresholds of 0.8940 for the first look and 0.9402 for the second. "
        "The highest-ranked frame comes from the embedding scores. The first correct rank uses the available footage judgments. "
        "The selected rank identifies the frame accepted by the checker. "
        "The second-look probability is the maximum over additional close-ups. A dash indicates a pass that did not run "
        "or a query that returned no frame. [Stage 3 judgments](../stage3/notes.md)",
        "", "| Query | Reviewed outcome | Top ranked | First correct rank | Selected rank | First look | Second look | Replayed answer |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ])
    for row in result["queries"]:
        second = row["second_pass"]["peak_new_probability"]
        lines.append(
            f"| {row['id']} | {row['outcome']} | {frame_text(row['candidates'][0])} | "
            f"{row['first_reviewed_correct_rank'] or '—'} | {row['selected_rank'] or '—'} | "
            f"{row['first_pass']['peak_probability']:.4f} | {f'{second:.4f}' if second is not None else '—'} | "
            f"{frame_text(row['answer'])} |"
        )
    if "profile_totals" in result:
        totals = result["profile_totals"]
        lines.extend([
            "", "## Instrumented Stage 3 timing", "",
            f"The instrumented run processed {totals['images']:,} image inputs and {totals['image_tokens']:,} image tokens. "
            f"Its maximum checker probability difference from the exact replay was {totals['max_checker_score_error']:.6g}. "
            "Times below cover all 20 queries. The checker pass totals include frame preparation and model work, so these rows overlap.",
            "", "| Step | Total s |", "| --- | ---: |",
        ])
        timings = totals["setup_ms"] | totals["query_step_ms"]
        for step, label in (
            ("load_index", "Index load"), ("load_encoder", "Embedding model load"), ("load_checker", "Checker model load"),
            ("text_encoding", "Text encoding"), ("ranking", "Ranking"),
            ("read_and_prepare_frames", "Frame reading and preparation"), ("feature_input_prep", "Checker image input preparation"),
            ("vision_features", "Vision features"), ("checker_pass_1", "First checker pass"),
            ("checker_pass_2", "Second checker pass"),
        ):
            lines.append(f"| {label} | {timings[step]/1000:.3f} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--recorded", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--profile", type=Path, help="Completed Stage 3 module profile")
    parser.add_argument("--oracles", type=Path, help="Completed Stage 3 ranking and crop probes")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    old, new = read(args.recorded / "answers.json"), read(args.replay / "stage3-answers.json")
    prior = read(args.recorded / "top-matches.json")
    replay = read(args.replay / "stage3-matches.json")
    ranks, chances = compare_matches(prior, replay)
    rows = {row["id"]: row["matches"] for row in replay}
    stage3 = Path(__file__).resolve().parents[1] / "submission" / "stage3"
    reviews = read(stage3 / "review-q01-q13.json") | read(stage3 / "review.json")
    queries = [score_query(answer, rows[answer["id"]], reviews[answer["id"]]) for answer in new]
    baseline = sum(row["outcome"] in ("correct", "absent, not found") for row in queries)
    oracle_recovered = [row["id"] for row in queries if row["outcome"] == "not found" and row["first_reviewed_correct_rank"]]
    counterfactuals = {
        "ingestion": {"correct_of_20": baseline, "reason": "Every audited evidence time decodes."},
        "index": {"correct_of_20": baseline, "reason": "All four annotated evidence frames are sampled."},
        "request and ordering": {
            "correct_of_20": None, "potential_gain": ["Q05"],
            "reason": "A parsed request cannot supply event history to the legacy single-frame checker.",
        },
        "ranking": {
            "correct_of_20": None, "potential_gain": ["Q11", "Q12"],
            "reason": "Changing only the ranker could expose the two missing frames. Their downstream checker scores need an oracle probe.",
        },
        "image preparation": {
            "correct_of_20": None, "potential_gain": ["Q19"],
            "reason": "The Q19 frame is available. A targeted crop needs a separate checker probe.",
        },
        "verification": {
            "correct_of_20": baseline + len(oracle_recovered), "recovered": oracle_recovered,
            "reason": "Replace checker decisions with footage verdicts on the ranked candidates. The Q05 verdict uses reviewed event history.",
        },
        "temporal comparison": {
            "correct_of_20": None, "reason": "The legacy interface provides no intervals to compare.",
        },
        "answer assembly": {
            "correct_of_20": baseline, "reason": "The assembler follows the recorded passing thresholds and ties.",
        },
    }
    findings = {}
    for query, (video, seconds, stage, notes) in MISSES.items():
        findings[query] = {
            "video_id": video, "evidence_time_s": seconds, "first_failure": stage, "footage": notes,
            "ranked_candidates": rows[query],
            "peak_checker_score": max(score for match in rows[query] for score in match["chances_of_yes"]),
        }
    result = {
        "public_queries": len(new), "exact_answer_matches": sum(a == b for a, b in zip(old, new, strict=True)),
        "ranking_scores_compared": len(ranks), "max_ranking_score_error": max(ranks),
        "checker_scores_compared": len(chances), "max_checker_score_error": max(chances),
        "baseline_correct_of_20": baseline, "misses": findings, "perfect_output_replay": counterfactuals, "queries": queries,
    }
    metrics = args.replay / "stage3-metrics.json"
    if metrics.exists():
        result["replay_runtime"] = read(metrics)
    if args.profile:
        add_profile(result, read(args.profile))
    if args.oracles:
        add_oracles(result, read(args.oracles))
    (args.out / "module-scorecards.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (args.out / "module-scorecards.md").write_text(markdown(result), encoding="utf-8")


if __name__ == "__main__":
    main()
