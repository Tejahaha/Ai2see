import argparse
import json
from pathlib import Path


def write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def main() -> None:
    parser = argparse.ArgumentParser(description="Search a collection of MP4 videos with a text query.")
    commands = parser.add_subparsers(dest="command", required=True)

    index = commands.add_parser("index", help="Sample videos and save a searchable index.")
    index.add_argument("--videos", type=Path, required=True)
    index.add_argument("--out", type=Path, required=True)
    index.add_argument("--sample-hz", type=positive_int, default=2)
    index.add_argument("--batch-size", type=positive_int, default=32)

    search = commands.add_parser("search", help="Return one frame or NOT_FOUND per query from a saved index.")
    search.add_argument("--index", type=Path, required=True)
    search.add_argument("--queries", type=Path, required=True)
    search.add_argument("--out", type=Path, required=True)
    search.add_argument("--top-matches", type=Path, help="Optional JSON with the top five moments per query and the checker's scores.")

    for command in (index, search):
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

        from video_retrieval.retrieval import build_index, read_queries, search_index

        if args.command == "index":
            metrics = build_index(args.videos, args.out, args.sample_hz, args.batch_size, args.device)
        else:
            queries = read_queries(args.queries)
            answers, metrics, top_matches = search_index(args.index, queries, args.device, args.top_matches is not None)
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
