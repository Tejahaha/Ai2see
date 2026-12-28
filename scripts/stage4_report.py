"""Build the five comparison tables from Stage 4 JSON measurements."""

from argparse import ArgumentParser
from collections.abc import Iterable
import json
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parents[1]
DASH = "—"


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def table(title: str, headers: tuple[str, ...], rows: Iterable[tuple]) -> list[str]:
    return [
        f"## {title}", "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
        *("| " + " | ".join(str(value).replace("|", "\\|").replace("\n", " ") for value in row) + " |" for row in rows), "",
    ]


def answer_key(answer: dict) -> tuple:
    return tuple(answer.get(field) for field in ("status", "video_id", "time_s"))


def answer_text(answer: dict | None, *, show_score: bool = False) -> str:
    if answer is None:
        return DASH
    if answer.get("status") == "NOT_FOUND":
        return "NOT_FOUND"
    frame = f"{answer['video_id']} {answer['time_s']:.3f} s"
    return f"{frame} ({answer['score']:.6f})" if show_score else frame


def screening_run(path: Path) -> dict | None:
    result = read(path) if path.exists() else None
    return result if result is not None and result["status"] == "complete" else None


def screening(directory: Path) -> list[tuple]:
    rows = []
    for device in ("cuda", "cpu"):
        original = screening_run(directory / f"{device}-off.json")
        baseline = original["rows"] if original else None
        for variant in ("off", "batch", "early", "reuse", "smaller"):
            trial = screening_run(directory / f"{device}-{variant}.json")
            if trial is None:
                failed = directory / f"{device}-{variant}-failure.json"
                reason = read(failed)["reason"] if failed.exists() else "run incomplete"
                rows.append((device, variant, "Unmeasured", DASH, DASH, DASH, DASH, DASH, reason))
                continue
            measured = trial["rows"]
            checks = sum(len(moment["chances"]) for row in measured for moment in row["moments"])
            changed, score_deltas = [], []
            if baseline:
                for old, new in zip(baseline, measured, strict=True):
                    if old["id"] != new["id"]:
                        raise ValueError(f"screening query order differs for {device}-{variant}")
                    if old["answer"] != new["answer"]:
                        before = answer_text(old["answer"]) if old["answer"] else "NOT_FOUND"
                        after = answer_text(new["answer"]) if new["answer"] else "NOT_FOUND"
                        changed.append(f"{old['id']} ({before} → {after})")
                    for a, b in zip(old["moments"], new["moments"], strict=True):
                        if (a["video_id"], a["time_s"]) != (b["video_id"], b["time_s"]):
                            raise ValueError(f"screening candidates differ for {device}-{variant} {old['id']}")
                        score_deltas.extend(abs(x - y) for x, y in zip(a["chances"], b["chances"]))
            host = max((frame.get("process_peak_rss_bytes") or 0 for row in measured
                        for frame in row["step_memory"].values()), default=0)
            gpu = max((row["peak_gpu_gb"] or 0 for row in measured), default=0)
            rows.append((
                device, variant, f"{sum(row['query_ms'] for row in measured)/1000:.2f}",
                f"{host/1e9:.2f}", f"{gpu:.2f}" if gpu else DASH, f"{len(score_deltas)}/{checks}",
                f"{max(score_deltas):.5f}" if score_deltas else DASH,
                (", ".join(changed) or "None") if baseline else DASH, "Complete",
            ))
    return rows


def checked_runs(result: dict, device: str, setting: str, expected: list[str]) -> list[dict]:
    label = f"{device}-{setting}"
    if result["device"] != device or result["setting"] != setting or result["query_order"] != expected:
        raise ValueError(f"unexpected device, switch, or query order in {label}")
    runs = result["runs"]
    warmup, timed = result["warm_up_passes"], result["timed_passes"]
    if len(runs) != warmup + timed or (device == "cuda" and (warmup != 1 or timed < 3)):
        raise ValueError(f"missing benchmark passes in {label}")
    for count, run in enumerate(runs, 1):
        if run["pass"] != count or run["warm_up"] != (count <= warmup):
            raise ValueError(f"unexpected pass numbering in {label}")
        if [row["answer"]["id"] for row in run["queries"]] != expected:
            raise ValueError(f"missing or reordered benchmark query in {label} pass {count}")
    return runs[warmup:]


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--screen", type=Path, required=True)
    parser.add_argument("--stage3", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    raw = args.raw
    query_order = [row["id"] for row in read(ROOT / "submission/stage4/queries.json")]
    public = {setting: read(raw / f"gpu-{setting}-answers.json") for setting in ("off", "on")}
    if any([row["id"] for row in answers] != query_order for answers in public.values()):
        raise ValueError("public answer files must follow submission/stage4/queries.json")
    stage3 = read(args.stage3)
    if [row["id"] for row in stage3] != query_order[:20]:
        raise ValueError("the Stage 3 replay must contain Q01–Q20 in order")
    previous = {row["id"]: row for row in stage3}
    index = read(raw / "index.json")
    index_data = [(index["device"], index["frames_indexed"], f"{index['index_seconds']:.2f}",
                   f"{index['model_setup_seconds']:.2f}", f"{index['index_bytes']:,}")]
    warm, cpu, drift = [], {}, {}
    cpu_order = ["Q01", "Q06", "Q09", "Q18", "Q22"]
    for setting in ("off", "on"):
        gpu = read(raw / f"gpu-{setting}-warm.json")
        timed_runs = checked_runs(gpu, "cuda", setting, query_order)
        drift[setting] = sorted({
            expected["id"] for run in timed_runs
            for expected, observed in zip(public[setting], run["queries"], strict=True)
            if expected != observed["answer"]
        })
        summary = gpu["summary"]
        cold = read(raw / f"gpu-{setting}-cold.json")["first_answer_s"]
        warm.append((
            setting, f"{cold:.2f}", f"{summary['median_ms']/1000:.2f}", f"{summary['p95_ms']/1000:.2f}",
            f"{summary['peak_cuda_bytes']/1e9:.2f}", f"{summary['peak_process_rss_bytes']/1e9:.2f}",
            f"{summary['successful_checks']}/{len(query_order)*len(timed_runs)}",
        ))
        cpu_run = read(raw / f"cpu-{setting}-warm.json")
        implementation = gpu["implementation"]
        if (implementation == "off") != (setting == "off") or cpu_run["implementation"] != implementation:
            raise ValueError(f"unexpected improvement implementation in the {setting} runs")
        cpu[setting] = checked_runs(cpu_run, "cpu", setting, cpu_order)[0]["queries"]
    cpu_rows = [
        (before["answer"]["id"], f"{before['query_ms']/1000:.2f}", f"{after['query_ms']/1000:.2f}",
         answer_text(before["answer"]), answer_text(after["answer"]))
        for before, after in zip(cpu["off"], cpu["on"], strict=True)
    ]
    cpu_rows.append(("Median", *(f"{median(row['query_ms'] for row in cpu[setting])/1000:.2f}"
                                 for setting in ("off", "on")), DASH, DASH))
    changes = []
    for base, improved in zip(public["off"], public["on"], strict=True):
        query = base["id"]
        old = previous.get(query)
        changes.append((
            query, answer_text(old, show_score=True), answer_text(base, show_score=True), answer_text(improved, show_score=True),
            diff(old, base) if old else "New query", diff(base, improved),
        ))
    lines = [
        "# Stage 4 measurement tables", "",
        f"The official comparison uses the same Stage 4 code and the same index. The enabled switch uses {implementation}. "
        "Stage 3 is a separate replay.",
        "",
        *table("Index", ("Device", "Frames", "Build, s", "Model setup, s", "Size, bytes"), index_data),
        *table("GPU public benchmark", ("Switch", "Cold first answer, s", "Warm median, s", "Warm p95, s",
                                         "Peak CUDA reserved, GB", "Peak host RSS, GB", "Checked timed queries"), warm),
        *table("CPU sample", ("Query", "Switch off, s", "Switch on, s", "Off answer", "On answer"), cpu_rows),
        *table("Development checker screening", ("Device", "Variant", "Three-query total, s", "Peak host RSS, GB",
                                                  "Peak CUDA reserved, GB", "Checks compared / run", "Max checker score change",
                                                  "Changed answers", "Run"), screening(args.screen)),
        *table("All 24 public answers", ("ID", "Stage 3 replay", "Switch off", "Switch on",
                                        "Stage 3 → off", "Off → on"), changes),
        "Parenthesized numbers are the public embedding scores. A frame change includes a change of video, timestamp or answer status.",
    ]
    for setting, changed in drift.items():
        if changed:
            lines.append(f"Switch {setting} had a different answer object during at least one timed pass for {', '.join(changed)}.")
    args.out.write_text("\n".join(lines), encoding="utf-8")


def diff(before: dict, after: dict) -> str:
    if answer_key(before) != answer_key(after):
        return "Frame or status"
    if before.get("score") != after.get("score"):
        return f"Score ({after['score'] - before['score']:+.3g})"
    return DASH


if __name__ == "__main__":
    main()
