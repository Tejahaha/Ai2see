import argparse
from contextlib import nullcontext
from dataclasses import replace
import json
from pathlib import Path
from tempfile import NamedTemporaryFile


def write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".json.tmp", delete=False) as handle:
        pending = Path(handle.name)
    try:
        pending.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def main() -> None:
    parser = argparse.ArgumentParser(description="Search a collection of videos with a text query.")
    commands = parser.add_subparsers(dest="command", required=True)

    index = commands.add_parser("index", help="Sample videos and save a searchable index.")
    index.add_argument("--videos", type=Path, required=True)
    index.add_argument("--out", type=Path, required=True)
    index.add_argument("--sample-hz", type=positive_int, default=2)
    index.add_argument("--batch-size", type=positive_int, default=32)
    index.add_argument("--cache-dir", type=Path, help="Optional directory for reusable per-video index intermediates.")

    search = commands.add_parser("search", help="Return one frame or NOT_FOUND per query from a saved index.")
    search.add_argument("--index", type=Path, required=True)
    search.add_argument("--queries", type=Path, required=True)
    search.add_argument("--out", type=Path, required=True)
    search.add_argument("--top-matches", type=Path, help="Optional JSON with the top five moments per query and the checker's scores.")
    search.add_argument("--progress-jsonl", type=Path, help="Write each answer and its diagnostics when the query finishes.")
    search.add_argument("--improvement", action=argparse.BooleanOptionalAction, default=None,
                        help="Explicitly enable or disable the measured Stage 4 performance improvement.")

    for command in (index, search):
        command.add_argument("--profile", choices=("stage4", "stage3"), default="stage4")
        command.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
        command.add_argument("--metrics", type=Path, help="Optional JSON timing report.")

    sheet = commands.add_parser("contact-sheet", help="Render the exact answer frames from local videos.")
    sheet.add_argument("--videos", type=Path, required=True)
    sheet.add_argument("--answers", type=Path, required=True)
    sheet.add_argument("--out", type=Path, required=True)

    args = parser.parse_args()
    try:
        if args.command == "contact-sheet":
            from video_retrieval.contact_sheet import render_contact_sheet

            render_contact_sheet(args.videos, args.answers, args.out)
            return

        from video_retrieval import retrieval
        from video_retrieval.profiles import PROFILES, STAGE4_IMPROVEMENT

        profile = PROFILES[args.profile]
        if args.command == "index":
            if profile.name == "stage3":
                if args.cache_dir:
                    parser.error("--cache-dir requires --profile stage4")
                metrics = retrieval.build_index(args.videos, args.out, args.sample_hz, args.batch_size, args.device)
            else:
                from video_retrieval.indexing import build_index

                metrics = build_index(args.videos, args.out, args.sample_hz, args.batch_size, args.device, args.cache_dir)
        else:
            queries = retrieval.read_queries(args.queries)
            if args.progress_jsonl:
                args.progress_jsonl.parent.mkdir(parents=True, exist_ok=True)
            with (args.progress_jsonl.open("w", encoding="utf-8") if args.progress_jsonl else nullcontext()) as journal:
                def save_result(answer: dict, diagnostic: dict) -> None:
                    journal.write(json.dumps({"answer": answer, "diagnostic": diagnostic}, ensure_ascii=False, allow_nan=False) + "\n")
                    journal.flush()

                callback = save_result if journal else None
                if profile.name == "stage3":
                    if args.improvement is not None:
                        parser.error("--improvement requires --profile stage4")
                    answers, metrics, top_matches = retrieval.search_index(
                        args.index, queries, args.device, args.top_matches is not None, callback,
                    )
                else:
                    from video_retrieval.search import search_index

                    if args.improvement is not None:
                        profile = replace(profile, improvement=STAGE4_IMPROVEMENT if args.improvement else "off")
                    answers, metrics, top_matches = search_index(
                        args.index, queries, args.device, args.top_matches is not None, callback, profile,
                    )
            write_json(args.out, answers)
            if args.top_matches:
                write_json(args.top_matches, top_matches)
        if args.metrics:
            write_json(args.metrics, metrics)
        print(json.dumps(metrics))
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
