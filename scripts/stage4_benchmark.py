"""Measure cold start and warm query times with feature reuse off, then on. Nothing else may run meanwhile."""

from argparse import ArgumentParser
from dataclasses import replace
from datetime import datetime
import json
import os
from pathlib import Path
from statistics import median, quantiles
import subprocess
import sys
from time import perf_counter, sleep

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from main import write_json


PUBLIC = ROOT / "submission/stage4/queries.json"
CPU_IDS = ("Q01", "Q06", "Q09", "Q18", "Q22")


def queries_for(device: str) -> list[dict]:
    queries = json.loads(PUBLIC.read_text(encoding="utf-8"))
    return queries if device == "cuda" else [query for query in queries if query["id"] in CPU_IDS]


def snapshot() -> dict:
    """Name the exact code that was measured."""
    git = lambda *command: subprocess.run(["git", *command], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    return {"commit": git("rev-parse", "HEAD"), "changed_files": git("status", "--porcelain", "--", "main.py", "video_retrieval"),
            "started": datetime.now().astimezone().isoformat(timespec="seconds")}


def gpu_state(destination: Path) -> None:
    try:
        with destination.open("w", encoding="utf-8") as target:
            subprocess.run(
                ["nvidia-smi", "--query-gpu=timestamp,name,memory.total,memory.used,utilization.gpu", "--format=csv"],
                stdout=target, stderr=subprocess.STDOUT, timeout=15, check=False,
            )
    except (OSError, subprocess.TimeoutExpired):
        pass


def warm_worker(index: Path, output: Path, device: str, setting: str, warmup: int, passes: int) -> None:
    from video_retrieval.profiles import STAGE4, STAGE4_IMPROVEMENT
    from video_retrieval.search import SearchEngine

    queries = queries_for(device)
    profile = replace(STAGE4, improvement=STAGE4_IMPROVEMENT if setting == "on" else "off")
    engine = SearchEngine(index, device, profile)
    result = {
        "device": device, "setting": setting, "implementation": profile.improvement, "warm_up_passes": warmup,
        "timed_passes": passes, **snapshot(), "query_order": [query["id"] for query in queries], "setup": engine.setup.report(),
        "runs": [],
    }
    for iteration in range(warmup + passes):
        run = {"pass": iteration + 1, "warm_up": iteration < warmup, "queries": []}
        result["runs"].append(run)
        for query in queries:
            answer, row = engine.answer(query)
            run["queries"].append({"answer": answer, **{key: row[key] for key in (
                "query_ms", "step_ms", "step_memory", "images", "image_tokens", "reused_images",
                "ranking_device", "checker_device", "unchecked",
            )}, **{key: row.get(key) for key in ("order", "checker_error", "rank_error", "checker_cpu_retries")}})
            write_json(output, result)
            print(f"{device} {setting} pass {iteration + 1}: {query['id']} {answer['status']} "
                  f"{row['query_ms'] / 1000:.2f} seconds", flush=True)
    measurements = [row for run in result["runs"] if not run["warm_up"] for row in run["queries"]]
    samples = [row["query_ms"] for row in measurements]
    result["summary"] = {
        "median_ms": median(samples), "p95_ms": quantiles(samples, n=100, method="inclusive")[94],
        "peak_cuda_bytes": max((value.get("cuda_high_water_bytes") or 0 for row in measurements
                                for value in row["step_memory"].values()), default=0),
        "peak_process_rss_bytes": max((value.get("process_peak_rss_bytes") or 0 for row in measurements
                                       for value in row["step_memory"].values()), default=0),
        "successful_checks": sum(row["ranking_device"] == row["checker_device"] == device and not row["unchecked"]
                                 and not row["checker_error"] and not row["rank_error"] for row in measurements),
    }
    result["finished"] = datetime.now().astimezone().isoformat(timespec="seconds")
    write_json(output, result)


def cold_run(index: Path, output: Path, part: str, setting: str, timeout: int) -> None:
    device = "cuda" if part == "gpu" else "cpu"
    queries = output / f"{part}-queries.json"
    write_json(queries, queries_for(device))
    journal = output / f"{part}-{setting}-cold.progress.jsonl"
    journal.unlink(missing_ok=True)
    command = [
        sys.executable, str(ROOT / "main.py"), "search", "--device", device, "--index", str(index),
        "--queries", str(queries), "--out", str(output / f"{part}-{setting}-answers.json"),
        "--metrics", str(output / f"{part}-{setting}-cold-metrics.json"),
        "--top-matches", str(output / f"{part}-{setting}-matches.json"),
        "--progress-jsonl", str(journal),
    ]
    command.append("--no-improvement" if setting == "off" else "--improvement")
    gpu_state(output / f"{part}-{setting}-cold-state.csv")
    started = perf_counter()
    first_answer = None
    with subprocess.Popen(command, env={**os.environ, "HF_HUB_OFFLINE": "1"}, stdout=subprocess.DEVNULL) as job:
        try:
            while job.poll() is None:
                now = perf_counter()
                if first_answer is None and journal.exists() and journal.stat().st_size:
                    first_answer = now - started
                    write_json(output / f"{part}-{setting}-cold.json", {
                        "first_answer_s": first_answer, "method": "process launch to flushed first answer", **snapshot(),
                    })
                if now - started > timeout:
                    raise TimeoutError(f"cold run exceeded {timeout} seconds")
                sleep(0.02)
        finally:
            if job.poll() is None:
                job.kill()
        if job.returncode:
            raise subprocess.CalledProcessError(job.returncode, command)
    if first_answer is None:
        raise RuntimeError("cold run did not produce the first answer journal")


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--part", choices=("gpu", "cpu", "worker"), required=True)
    parser.add_argument("--setting", choices=("off", "on", "both"), default="both")
    parser.add_argument("--timeout", type=int, default=3600)
    parser.add_argument("--worker-device", choices=("cuda", "cpu"))
    parser.add_argument("--worker-passes", type=int)
    parser.add_argument("--worker-warmup", type=int)
    args = parser.parse_args()
    index, output = args.index.resolve(), args.out.resolve()
    if args.part == "worker":
        if args.setting == "both" or args.worker_device is None or args.worker_passes is None or args.worker_warmup is None:
            parser.error("the warm worker requires a single setting, device, pass count and warm-up count")
        warm_worker(index, output, args.worker_device, args.setting, args.worker_warmup, args.worker_passes)
        return
    output.mkdir(parents=True, exist_ok=True)
    settings = ("off", "on") if args.setting == "both" else (args.setting,)
    device = "cuda" if args.part == "gpu" else "cpu"
    for setting in settings:
        cold_run(index, output, args.part, setting, args.timeout)
        gpu_state(output / f"{args.part}-{setting}-warm-state.csv")
        subprocess.run([
            sys.executable, str(Path(__file__).resolve()), "--part", "worker", "--index", str(index),
            "--out", str(output / f"{args.part}-{setting}-warm.json"), "--setting", setting,
            "--worker-device", device, "--worker-passes", "3", "--worker-warmup", "1",
        ], check=True, timeout=args.timeout, env={**os.environ, "HF_HUB_OFFLINE": "1"})


if __name__ == "__main__":
    main()
