from collections import defaultdict
from contextlib import closing
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

from .frames import VIDEO_FORMATS, timed_frames, video_paths


TILE_WIDTH = 480
TILE_HEIGHT = 270
LABEL_HEIGHT = 34


def render_contact_sheet(videos: Path, answer_file: Path, output: Path) -> None:
    answers = json.loads(answer_file.read_text(encoding="utf-8-sig"))
    if not answers:
        raise ValueError("the contact sheet requires at least one answer")

    paths = {path.stem: path for path in video_paths(videos, VIDEO_FORMATS)}
    requests = defaultdict(lambda: defaultdict(list))
    for position, answer in enumerate(answers):
        if answer["status"] == "FOUND":
            requests[answer["video_id"]][answer["time_s"]].append(position)

    columns = min(2, len(answers))
    rows = (len(answers) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * TILE_WIDTH, rows * (TILE_HEIGHT + LABEL_HEIGHT)), "#191919")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=16)

    def label(position: int, text: str) -> None:
        x = position % columns * TILE_WIDTH + 12
        y = position // columns * (TILE_HEIGHT + LABEL_HEIGHT) + TILE_HEIGHT + 8
        draw.text((x, y), f"{answers[position]['id']}  |  {text}", fill="white", font=font)

    for position, answer in enumerate(answers):
        if answer["status"] == "NOT_FOUND":
            label(position, "NOT_FOUND")
    for video_id, wanted in requests.items():
        if video_id not in paths:
            raise ValueError(f"missing video for answer: {video_id}")
        with closing(timed_frames(paths[video_id])) as frames:
            for timestamp, frame in frames:
                positions = wanted.pop(float(timestamp), [])
                if positions:
                    tile = ImageOps.contain(frame.to_image(), (TILE_WIDTH, TILE_HEIGHT))
                    for position in positions:
                        x = position % columns * TILE_WIDTH
                        y = position // columns * (TILE_HEIGHT + LABEL_HEIGHT)
                        sheet.paste(tile, (x + (TILE_WIDTH - tile.width) // 2, y))
                        label(position, f"{video_id}  |  {float(timestamp):.3f} s")
                if not wanted:
                    break
        if wanted:
            raise ValueError(f"answer timestamps do not match decoded frames in {video_id}: {list(wanted)}")

    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output)
