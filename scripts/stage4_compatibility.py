"""Exercise the normal CLI with generated container, corruption and duration fixtures."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
from subprocess import run
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from main import write_json
from video_retrieval.retrieval import FrameIndex


FORMATS = (
    ("waiting area #1.mp4", "V1", "libx264", "mp4"),
    ("bus & parking.MOV", "V2", "libx264", "mov"),
    ("bleachers (gym).avi", "V3", "mpeg4", "avi"),
    ("locker hall's tables.mkv", "V4", "libx264", "matroska"),
    ("sala de espera á.webm", "V1", "libvpx-vp9", "webm"),
    ("small gym.m4v", "V3", "libx264", "mp4"),
    ("parking at noon.mpeg", "V2", "mpeg2video", "mpeg"),
    ("waiting area benches.mpg", "V1", "mpeg2video", "mpeg"),
    ("hall and lockers.wmv", "V4", "wmv2", "asf"),
)

# Each request can be answered by one of these clips only.
PHONE = (
    ("portrait phone.mp4", "V1", ["-vf", "crop=ih*9/16:ih,scale=720:1280,fps=30"], "Find black benches in a waiting room."),
    ("turned phone.MP4", "V2", ["-vf", "transpose=clock,scale=720:1280,fps=30"], "Find cars parked outdoors beside grass."),
    ("four k.mp4", "V3", ["-vf", "scale=3840:2160,fps=30"], "Find rows of chairs on a wooden gym floor."),
    ("uneven frame rate.mp4", "V4", ["-vf", "select='not(mod(n,7))+lt(mod(n,90),30)'", "-fps_mode", "vfr"],
     "Find metal lockers along a hallway wall."),
)
ABSENT = (
    "Find a dog on a leash.", "Find a person riding a horse.", "Find a red double-decker bus.",
    "Find a sailing boat on a lake.", "Find a person playing a piano.",
)


def frame_times_by_video(index: Path) -> dict[str, np.ndarray]:
    with np.load(index / "frames.npz", allow_pickle=False) as data:
        video_ids = data["video_ids"]
        times = data["times"]
        return {str(video_id): np.unique(times[video_ids == video_id]) for video_id in np.unique(video_ids)}


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--videos", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    videos, out = args.videos.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    mixed, long, phone = out / "mixed", out / "long", out / "phone"
    for directory in (mixed, long, phone):
        directory.mkdir()

    def transcode(source: str, path: Path, encoder: str, container: str, *, start: int, duration: int) -> None:
        looping = ["-stream_loop", "-1"] if duration >= 600 else []
        mux = ["-movflags", "+faststart"] if container in ("mp4", "mov") else []
        fps = 25 if container == "mpeg" else 8
        run([
            "ffmpeg", "-nostdin", "-v", "error", "-y", *looping, "-ss", str(start),
            "-i", str(videos / f"{source}.mp4"), "-t", str(duration), "-an", "-vf", f"scale=480:270,fps={fps}",
            "-c:v", encoder, *mux, "-f", container, str(path),
        ], check=True, timeout=180)

    for name, source, encoder, container in FORMATS:
        transcode(source, mixed / name, encoder, container, start=12, duration=6)
    intact = mixed / FORMATS[0][0]
    payload = intact.read_bytes()
    (mixed / "truncated midway.mp4").write_bytes(payload[:len(payload) * 3 // 5])
    (mixed / "broken bytes.webm").write_bytes(b"not a video container")
    long_clip = long / "ten minute loop [á] #1.MP4"
    transcode("V1", long_clip, "libx264", "mp4", start=0, duration=600)

    for name, source, filters, _ in PHONE:
        upright = phone / name if name != "turned phone.MP4" else out / "sideways.mp4"
        run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-ss", "12", "-i", str(videos / f"{source}.mp4"), "-t", "6", "-an",
             *filters, "-c:v", "libx264", str(upright)], check=True, timeout=180)
    # Stored sideways with a rotation mark, as phones do.
    run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-display_rotation", "90", "-i", str(out / "sideways.mp4"),
         "-c", "copy", str(phone / "turned phone.MP4")], check=True, timeout=60)

    env = {
        name: value for name, value in os.environ.items()
        if name.upper() not in ("PYTHONPATH", "PYTHONHOME", "PYTHONUSERBASE")
    }
    env.update({"HF_HUB_OFFLINE": "1", "PYTHONNOUSERSITE": "1"})
    job_seconds = {}

    def gpu_state(name: str) -> None:
        if args.device == "cuda":
            with (out / f"{name}.csv").open("w", encoding="utf-8") as output:
                run(["nvidia-smi", "--query-gpu=timestamp,name,memory.total,memory.used,utilization.gpu", "--format=csv"],
                    stdout=output, check=True, timeout=15)

    def cli(name: str, *arguments: str, timeout: int = 900) -> None:
        gpu_state(f"{name}.before")
        started = perf_counter()
        run([sys.executable, str(ROOT / "main.py"), *arguments], cwd=ROOT, check=True, env=env, timeout=timeout)
        job_seconds[name] = perf_counter() - started
        gpu_state(f"{name}.after")

    for group, source in (("phone", phone), ("mixed", mixed), ("long", long)):
        cli(f"{group}-index", "index", "--videos", str(source), "--out", str(out / f"{group}-index"),
            "--metrics", str(out / f"{group}-index.json"), "--device", args.device)
    read = lambda name: json.loads((out / name).read_text(encoding="utf-8"))
    mixed_index, long_index = read("mixed-index.json"), read("long-index.json")
    phone_index = FrameIndex.load(out / "phone-index")
    videos_of_frames = [str(video) for video in phone_index.video_ids[phone_index.frame_rows()]]
    phone_sizes = {video: tuple(map(int, size)) for video, size in zip(videos_of_frames, phone_index.sizes, strict=True)}
    phone_frames = {video: videos_of_frames.count(video) for video in phone_sizes}
    assert phone_sizes == {
        "portrait phone": (720, 1280), "turned phone": (1280, 720), "four k": (3840, 2160), "uneven frame rate": (1920, 1072),
    } and set(phone_frames.values()) == {12}, (phone_sizes, phone_frames)
    write_json(out / "phone-queries.json", [
        {"id": f"Y{number:02}", "text": text} for number, text in enumerate([row[3] for row in PHONE] + list(ABSENT), 1)
    ])
    cli("phone-search", "search", "--index", str(out / "phone-index"), "--queries", str(out / "phone-queries.json"),
        "--out", str(out / "phone-answers.json"), "--device", args.device)
    phone_answers = read("phone-answers.json")
    assert mixed_index["videos"] == len(FORMATS) and mixed_index["frames_indexed"] == len(FORMATS) * 12, mixed_index
    assert {row["video_id"] for row in mixed_index["videos_skipped"]} == {"broken bytes", "truncated midway"}, mixed_index
    assert long_index["frames_indexed"] == 1200, long_index
    mixed_times = frame_times_by_video(out / "mixed-index")
    expected_stems = {Path(name).stem for name, *_ in FORMATS}
    assert set(mixed_times) == expected_stems, list(mixed_times)
    assert all(len(times) == 12 and 0 <= times[0] < times[-1] < 6 for times in mixed_times.values()), mixed_times
    long_times = frame_times_by_video(out / "long-index")
    assert set(long_times) == {long_clip.stem}, list(long_times)
    assert np.array_equal(long_times[long_clip.stem], np.arange(1200) / 2), long_times
    write_json(out / "queries.json", [
        {"id": "X01", "text": "Find a waiting hall with black seating and daylight coming through windows."},
        {"id": "X02", "text": "Find a person on a skateboard in the waiting hall."},
    ])
    cli("long-search", "search", "--index", str(out / "long-index"), "--queries", str(out / "queries.json"),
        "--out", str(out / "answers.json"), "--metrics", str(out / "search.json"),
        "--progress-jsonl", str(out / "search.progress.jsonl"), "--device", args.device)
    search_metrics = read("search.json")
    assert search_metrics["checker_device"] == args.device and search_metrics["unchecked_queries"] == 0, search_metrics
    answers = read("answers.json")
    journal = [json.loads(line) for line in (out / "search.progress.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [entry["answer"] for entry in journal] == answers, journal
    for entry in journal:
        check = entry["diagnostic"]
        assert not check.get("checker_error") and not check.get("rank_error") and check["ranking_device"] == args.device, check
    found, absent = answers
    assert found["status"] == "FOUND" and found["video_id"] == long_clip.stem and 0 <= found["time_s"] < 600, found
    assert absent["status"] == "NOT_FOUND", absent
    write_json(out / "summary.json", {
        "phone_sizes": phone_sizes, "phone_answers": phone_answers,
        "phone_right": [answer.get("video_id") == Path(row[0]).stem for answer, row in zip(phone_answers, PHONE)],
        "absent_rejected": [answer["status"] == "NOT_FOUND" for answer in phone_answers[len(PHONE):]],
        "formats": [Path(row[0]).suffix.lower() for row in FORMATS], "mixed_frames": mixed_index["frames_indexed"],
        "frames_by_video": {stem: len(times) for stem, times in mixed_times.items()},
        "intentionally_damaged_inputs_discarded": len(mixed_index["videos_skipped"]),
        "long_duration_s": 600, "long_frames": long_index["frames_indexed"],
        "long_last_timestamp_s": float(long_times[long_clip.stem][-1]), "extension_answers": [found, absent],
        "job_seconds": job_seconds,
    })


if __name__ == "__main__":
    main()
