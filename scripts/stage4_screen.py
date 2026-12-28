"""Measure each checker change on a fixed, disjoint development sample."""

from argparse import ArgumentParser
import json
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from main import write_json
from video_retrieval.clip import ClipEncoder
from video_retrieval.evidence import EvidenceReader
from video_retrieval.profiles import STAGE3
from video_retrieval.ranking import Timeline
from video_retrieval.retrieval import CHECKED_MOMENTS, FrameIndex, read_queries
from video_retrieval.telemetry import Telemetry
from video_retrieval.verification import Verification, Verifier, verify_moments


TRIALS = {
    "off": {},
    "batch": {"batch": 2},
    "early": {"stop_above": 0.99},
    "reuse": {},
    "smaller": {"side": 896},
}
SAMPLE = ("C12", "C07", "C24")


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), required=True)
    parser.add_argument("--variant", choices=TRIALS, required=True)
    parser.add_argument("--profile-stage3-public", action="store_true",
                        help="Profile the 20 replayed Stage 3 requests with the checker switch off.")
    args = parser.parse_args()
    if args.profile_stage3_public and args.variant != "off":
        parser.error("Stage 3 profiling requires --variant off")
    repo = Path(__file__).resolve().parents[1]
    source = "queries.json" if args.profile_stage3_public else "calibration/queries.json"
    queries = {query["id"]: query["text"] for query in read_queries(repo / "submission/stage3" / source)}
    sample = tuple(queries) if args.profile_stage3_public else SAMPLE
    setup = Telemetry(args.device == "cuda")
    with setup.step("load_index"):
        index = FrameIndex.load(args.index)
        timeline = Timeline(index)
    with setup.step("load_encoder"):
        encoder = ClipEncoder(args.device)
    ranked = []
    for query_id in sample:
        with setup.step("text_encoding"):
            vector = encoder.encode_text(queries[query_id])
        with setup.step("ranking"):
            ranked.append(timeline.rank(vector).peaks(CHECKED_MOMENTS))
    del encoder
    with setup.step("load_checker"):
        checker = Verifier(args.device)
    reader = EvidenceReader(index)
    rows = []
    for query_id, moments in zip(sample, ranked):
        checker.clear()
        telemetry = Telemetry(args.device == "cuda")
        state = Verification([[] for _ in moments])
        telemetry.sync()
        started = perf_counter()
        selected = verify_moments(
            queries[query_id], moments, reader,
            lambda checks: checker.score(checks, telemetry, reuse=args.variant == "reuse"), telemetry, state,
            first_threshold=STAGE3.first_threshold, second_threshold=STAGE3.second_threshold,
            **TRIALS[args.variant],
        )
        telemetry.sync()
        row = {
            "id": query_id, "query_ms": (perf_counter() - started) * 1000,
            "answer": selected.evidence() if selected else None,
            "moments": [{**moment.evidence(), "chances": chances} for moment, chances in zip(moments, state.chances)],
            "peak_gpu_gb": checker.peak_gpu_gb, **telemetry.report(),
        }
        rows.append(row)
        write_json(args.out, {"status": "running", "device": args.device, "variant": args.variant, "setup": setup.report(), "rows": rows})
        print(f"{args.device} {args.variant} {query_id} {row['query_ms'] / 1000:.2f} s", flush=True)
    write_json(args.out, {"status": "complete", "device": args.device, "variant": args.variant, "setup": setup.report(), "rows": rows})


if __name__ == "__main__":
    main()
