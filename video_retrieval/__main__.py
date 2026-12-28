from argparse import ArgumentParser
from dataclasses import asdict
import json
from pathlib import Path
import sys


def main() -> int:
    parser = ArgumentParser(description="Starter tools for semantic video retrieval.")
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect", help="Check decoding and report video metadata.")
    inspect.add_argument("source", type=Path, help="A local video file or directory of videos.")
    args = parser.parse_args()

    from .video import VIDEO_EXTENSIONS, inspect_video

    if args.source.is_file():
        paths = [args.source]
    elif args.source.is_dir():
        paths = sorted(
            path
            for path in args.source.rglob("*")
            if path.suffix.lower() in VIDEO_EXTENSIONS and path.is_file()
        )
    else:
        parser.error(f"input path does not exist: {args.source}")
    if not paths:
        parser.error(f"no supported video files found in {args.source}")

    videos = []
    errors = 0
    for path in paths:
        try:
            videos.append(asdict(inspect_video(path)))
        except ValueError as exc:
            print(f"{path}: {exc}", file=sys.stderr)
            errors += 1

    print(json.dumps(videos, indent=2))
    return int(errors > 0)


if __name__ == "__main__":
    raise SystemExit(main())
