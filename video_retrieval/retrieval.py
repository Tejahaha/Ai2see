import json
import sys
from dataclasses import dataclass
from collections.abc import Callable
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from zipfile import BadZipFile

import numpy as np
from PIL import Image

from .checker import MIN_YES, MIN_YES_THREE_CLOSE_UPS, Checker
from .clip import (
    EMBEDDING_SIZE, FRAME_EMBEDDING_SIZE, FRAME_MODEL, FRAME_WEIGHT_REVISION, MODEL, WEIGHT_REVISION, WEIGHTS, ClipEncoder,
)
from .frames import sampled_frames, stored_jpeg, video_paths, view_boxes


INDEX_FILE = "frames.npz"
INDEX_VERSION = 4
CHECKED_MOMENTS = 5
CLOSE_UPS = 3
MOMENT_GAP_S = 2
WHOLE_FRAME_SIDE = 1280


@dataclass
class FrameIndex:
    """One row per view. The views of a frame are adjacent and share its video ID and time.

    `jpegs` holds one image per frame, back to back, and `jpeg_ends` says where each one ends.
    `sizes` holds the original width and height of each frame.
    `squares` holds two embeddings per frame from the frame model. An index without them is ranked by its views only.
    """

    video_ids: np.ndarray
    times: np.ndarray
    embeddings: np.ndarray
    # ponytail: search reads all images into memory; use separate files if an archive grows to hours.
    jpegs: np.ndarray
    jpeg_ends: np.ndarray
    sizes: np.ndarray
    sample_hz: int
    squares: np.ndarray | None = None

    def save(self, directory: Path) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / INDEX_FILE
        with NamedTemporaryFile(dir=directory, suffix=".npz", delete=False) as pending:
            temporary_path = Path(pending.name)
        frame_model = {} if self.squares is None else {
            "squares": self.squares, "frame_model": FRAME_MODEL, "frame_weight_revision": FRAME_WEIGHT_REVISION,
        }
        try:
            np.savez(
                temporary_path, version=INDEX_VERSION, model=MODEL, weights=WEIGHTS,
                weight_revision=WEIGHT_REVISION,
                video_ids=self.video_ids, times=self.times, embeddings=self.embeddings,
                jpegs=self.jpegs, jpeg_ends=self.jpeg_ends, sizes=self.sizes, sample_hz=self.sample_hz,
                **frame_model,
            )
            temporary_path.replace(target)
        finally:
            temporary_path.unlink(missing_ok=True)
        return target

    @classmethod
    def load(cls, directory: Path) -> "FrameIndex":
        path = directory / INDEX_FILE
        try:
            with np.load(path, allow_pickle=False) as saved:
                identifiers = (
                    saved["version"].item(), saved["model"].item(),
                    saved["weights"].item(), saved["weight_revision"].item(),
                )
                if identifiers != (INDEX_VERSION, MODEL, WEIGHTS, WEIGHT_REVISION):
                    raise ValueError("unsupported index format or model; rebuild the index")
                has_squares = "squares" in saved
                if has_squares and (saved["frame_model"].item(), saved["frame_weight_revision"].item()) != (
                    FRAME_MODEL, FRAME_WEIGHT_REVISION,
                ):
                    raise ValueError("unsupported frame model; rebuild the index")
                index = cls(
                    saved["video_ids"], saved["times"], saved["embeddings"],
                    saved["jpegs"], saved["jpeg_ends"], saved["sizes"], int(saved["sample_hz"].item()),
                    saved["squares"] if has_squares else None,
                )
        except (BadZipFile, KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"invalid index {path}: {exc}") from exc

        count = index.video_ids.size
        if (
            count == 0 or index.video_ids.shape != (count,) or index.video_ids.dtype.kind != "U"
            or index.times.shape != (count,) or index.times.dtype.kind != "f"
            or index.embeddings.shape != (count, EMBEDDING_SIZE) or index.embeddings.dtype != np.float32
            or not np.isfinite(index.times).all() or np.any(index.times < 0)
            or not np.isfinite(index.embeddings).all() or index.sample_hz < 1
        ):
            raise ValueError(f"invalid frame data in {path}")
        frames = index.frame_rows().size
        if (
            index.jpegs.dtype != np.uint8 or index.jpegs.ndim != 1
            or index.jpeg_ends.shape != (frames,) or index.jpeg_ends.dtype.kind != "i"
            or index.sizes.shape != (frames, 2) or index.sizes.dtype.kind != "i" or np.any(index.sizes < 1)
            or np.any(np.diff(index.jpeg_ends, prepend=0) <= 0) or index.jpeg_ends[-1] != index.jpegs.size
        ):
            raise ValueError(f"invalid stored images in {path}")
        if index.squares is not None and (
            index.squares.shape != (frames, 2, FRAME_EMBEDDING_SIZE) or index.squares.dtype != np.float32
            or not np.isfinite(index.squares).all()
        ):
            raise ValueError(f"invalid frame embeddings in {path}")
        return index

    def frame_rows(self) -> np.ndarray:
        """Return the first row of each frame."""
        changed = (self.video_ids[1:] != self.video_ids[:-1]) | (self.times[1:] != self.times[:-1])
        return np.flatnonzero(np.concatenate(([True], changed)))

    def frame_and_view(self, frame: int, view: int) -> tuple[Image.Image, Image.Image]:
        """Return a shrunken frame and, in full detail, the part of it that one of its views covers."""
        image = self.frame_image(frame)
        width, height = map(int, self.sizes[frame])
        box = view_boxes(width, height)[view]
        close_up = image.crop(tuple(round(edge * image.width / width) for edge in box))
        image.thumbnail((WHOLE_FRAME_SIDE, WHOLE_FRAME_SIDE))
        return image, close_up

    def frame_image(self, frame: int) -> Image.Image:
        """Read a frame at its stored resolution."""
        start = self.jpeg_ends[frame - 1] if frame else 0
        with Image.open(BytesIO(self.jpegs[start:self.jpeg_ends[frame]].tobytes())) as image:
            return image.convert("RGB")

    def best_moments(self, query: np.ndarray) -> list[tuple[int, list[int], dict]]:
        """Return the best-ranked moments, best first: the frame, its best views and the match to report.

        Moments of the same video are at least MOMENT_GAP_S apart.
        """
        starts = self.frame_rows()
        view_scores = self.embeddings @ query
        # A frame scores as well as its best view.
        scores = np.maximum.reduceat(view_scores, starts)
        ends = np.append(starts[1:], view_scores.size)
        # Frames are in video ID and timestamp order, so a stable sort breaks ties consistently.
        moments = []
        for frame in np.argsort(-scores, kind="stable"):
            video, time = str(self.video_ids[starts[frame]]), float(self.times[starts[frame]])
            # The small margin keeps rounding from rejecting frames that are exactly MOMENT_GAP_S apart.
            if any(match["video_id"] == video and abs(match["time_s"] - time) < MOMENT_GAP_S - 1e-6 for *_, match in moments):
                continue
            views = np.argsort(-view_scores[starts[frame]:ends[frame]], kind="stable")[:CLOSE_UPS].tolist()
            moments.append((int(frame), views, {"video_id": video, "time_s": time, "score": float(scores[frame])}))
            if len(moments) == CHECKED_MOMENTS:
                break
        return moments


def show_progress(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


def build_index(videos: Path, output: Path, rate: int, batch_size: int, device: str) -> dict:
    paths = video_paths(videos)
    setup_start = perf_counter()
    encoder = ClipEncoder(device)
    setup_seconds = perf_counter() - setup_start
    start = perf_counter()
    video_ids, times, images, vectors = [], [], [], []
    jpegs, sizes = [], []
    for place, path in enumerate(paths, start=1):
        show_progress(f"[{place}/{len(paths)}] indexing {path.name} on {encoder.device_name}")
        first_row = len(times)
        for timestamp, image in sampled_frames(path, rate):
            jpegs.append(stored_jpeg(image))
            sizes.append(image.size)
            for box in view_boxes(image.width, image.height):
                video_ids.append(path.stem)
                times.append(timestamp)
                images.append(image.crop(box))
                if len(images) == batch_size:
                    vectors.append(encoder.encode_images(images))
                    images.clear()
        if len(times) == first_row:
            raise ValueError(f"no timestamped frames decoded from {path}")
    if images:
        vectors.append(encoder.encode_images(images))

    index = FrameIndex(
        np.asarray(video_ids), np.asarray(times), np.concatenate(vectors),
        np.frombuffer(b"".join(jpegs), np.uint8), np.cumsum([len(jpeg) for jpeg in jpegs]), np.asarray(sizes), rate,
    )
    target = index.save(output)
    return {
        "model": MODEL,
        "weights": WEIGHTS,
        "weight_revision": WEIGHT_REVISION,
        "device": encoder.device,
        "device_name": encoder.device_name,
        "sample_hz": rate,
        "batch_size": batch_size,
        "videos": len(paths),
        "frames_indexed": len(jpegs),
        "embeddings": len(times),
        "index_bytes": target.stat().st_size,
        "index_seconds": perf_counter() - start,
        "model_setup_seconds": setup_seconds,
    }


def read_queries(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig") as source:
        queries = json.load(source)
    if not isinstance(queries, list):
        raise ValueError("queries must be a JSON array")
    for position, query in enumerate(queries, start=1):
        if (
            not isinstance(query, dict) or "id" not in query
            or not isinstance(query.get("text"), str) or not query["text"].strip()
        ):
            raise ValueError(f"query {position} needs an id and nonempty text")
    return queries


def search_index(
    directory: Path, queries: list[dict], device: str, include_top_matches: bool,
    on_result: Callable[[dict, dict], None] | None = None,
) -> tuple[list[dict], dict, list[dict]]:
    index = FrameIndex.load(directory)
    if not queries:
        return [], {"queries": 0, "query_ms_median": None, "query_ms_p95": None}, []

    encoder = ClipEncoder(device)
    ranking_device, device_name = encoder.device, encoder.device_name
    encoder.encode_text(queries[0]["text"])
    ranked, ranking_ms = [], []
    for query in queries:
        start = perf_counter()
        ranked.append(index.best_moments(encoder.encode_text(query["text"])))
        ranking_ms.append((perf_counter() - start) * 1000)
    del encoder  # Leave the memory to the checker.

    show_progress(f"Ranked the frames for {len(queries)} queries. Loading the checker.")
    start = perf_counter()
    try:
        checker = Checker(device)
    except Exception as exc:  # Download, file and memory errors have no common base class.
        checker = None
        warning = (
            "WARNING: the checker could not be loaded. Every answer is the top-ranked frame, unchecked, "
            f"and nothing is NOT_FOUND.\nReason: {type(exc).__name__}: {str(exc)[:200]}"
        )
        show_progress(warning)
    setup_seconds = perf_counter() - start
    if checker:
        show_progress(
            f"Checking up to {CHECKED_MOMENTS} moments per query on the {'GPU' if checker.device == 'cuda' else 'CPU'}. "
            f"If none passes, {CLOSE_UPS - 1} more close-ups of each follow."
        )
    answers, timings, top_matches, checked, unchecked_queries = [], [], [], 0, 0
    for place, (query, best) in enumerate(zip(queries, ranked), start=1):
        start = perf_counter()
        answer = {"id": query["id"], "status": "NOT_FOUND"}
        chances = [[] for _ in best]  # Per moment, one chance for each close-up that was checked.
        unchecked = checker is None
        try:
            # First only the best close-up of each moment. If none passes, the others too, with a higher threshold.
            for threshold, first, last in ((MIN_YES, 0, 1), (MIN_YES_THREE_CLOSE_UPS, 1, CLOSE_UPS)) if checker else ():
                for moment, (frame, views, _) in zip(chances, best):
                    for view in views[first:last]:
                        moment.append(checker.chance_of_yes(query["text"], *index.frame_and_view(frame, view)))
                surest = [max(moment) for moment in chances]
                if max(surest) >= threshold:
                    answer = {"id": query["id"], "status": "FOUND", **best[surest.index(max(surest))][2]}
                    break
        except Exception as exc:  # Such as running out of memory. The other queries can still be checked.
            unchecked = True
            show_progress(
                f"WARNING: the checker failed on query {query['id']}. Its answer is the top-ranked frame, unchecked.\n"
                f"Reason: {type(exc).__name__}: {str(exc)[:200]}"
            )
        if unchecked:
            answer = {"id": query["id"], "status": "FOUND", **best[0][2]}
            unchecked_queries += 1
        answers.append(answer)
        checked += sum(map(len, chances))
        timings.append(ranking_ms[place - 1] + (perf_counter() - start) * 1000)
        note = ", unchecked" if unchecked else ""
        show_progress(f"[{place}/{len(queries)}] {query['id']}: {answer['status']}{note} ({timings[-1] / 1000:.1f} s)")
        if include_top_matches or on_result:
            matches = [dict(match) for _, _, match in best]
            for match, moment in zip(matches, chances):
                if moment:
                    match["chances_of_yes"] = moment
            result = {"id": query["id"], "matches": matches}
            if include_top_matches:
                top_matches.append(result)
            if on_result:
                on_result(answer, {**result, "query_ms": timings[-1]})

    if checker is None:
        show_progress(warning)  # Again, because the lines above may have hidden it.
    metrics = {
        "device": ranking_device,
        "device_name": device_name,
        "checker_device": checker.device if checker else None,
        "checker_peak_gpu_gb": checker.peak_gpu_gb if checker else None,
        "queries": len(queries),
        "close_ups_checked": checked,
        "unchecked_queries": unchecked_queries,
        "checker_setup_seconds": setup_seconds,
        "ranking_ms_median": float(np.median(ranking_ms)),
        "query_ms_median": float(np.median(timings)),
        "query_ms_p95": float(np.percentile(timings, 95)),
        "query_ms_max": float(np.max(timings)),
        "query_ms": timings,
    }
    return answers, metrics, top_matches
