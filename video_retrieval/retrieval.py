import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from zipfile import BadZipFile

import numpy as np

from .clip import EMBEDDING_SIZE, MODEL, WEIGHT_REVISION, WEIGHTS, ClipEncoder
from .frames import sampled_frames, video_paths, view_boxes


INDEX_FILE = "frames.npz"
INDEX_VERSION = 2
# A best frame below this score means NOT_FOUND. Chosen on the Stage 3 calibration queries for this model only.
MIN_SCORE = 0.1085


@dataclass
class FrameIndex:
    """One row per view. The views of a frame are adjacent and share its video ID and time."""

    video_ids: np.ndarray
    times: np.ndarray
    embeddings: np.ndarray
    sample_hz: int

    def save(self, directory: Path) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / INDEX_FILE
        with NamedTemporaryFile(dir=directory, suffix=".npz", delete=False) as pending:
            temporary_path = Path(pending.name)
        try:
            np.savez(
                temporary_path, version=INDEX_VERSION, model=MODEL, weights=WEIGHTS,
                weight_revision=WEIGHT_REVISION,
                video_ids=self.video_ids, times=self.times, embeddings=self.embeddings,
                sample_hz=self.sample_hz,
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
                index = cls(
                    saved["video_ids"], saved["times"], saved["embeddings"],
                    int(saved["sample_hz"].item()),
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
        return index

    def frame_rows(self) -> np.ndarray:
        """Return the first row of each frame."""
        changed = (self.video_ids[1:] != self.video_ids[:-1]) | (self.times[1:] != self.times[:-1])
        return np.flatnonzero(np.concatenate(([True], changed)))

    def match(self, row: int, score: float) -> dict:
        return {
            "video_id": str(self.video_ids[row]),
            "time_s": float(self.times[row]),
            "score": float(score),
        }


def build_index(videos: Path, output: Path, rate: int, batch_size: int, device: str) -> dict:
    paths = video_paths(videos)
    setup_start = perf_counter()
    encoder = ClipEncoder(device)
    setup_seconds = perf_counter() - setup_start
    start = perf_counter()
    video_ids, times, images, vectors = [], [], [], []
    frames = 0
    for path in paths:
        first_row = len(times)
        for timestamp, image in sampled_frames(path, rate):
            frames += 1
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

    index = FrameIndex(np.asarray(video_ids), np.asarray(times), np.concatenate(vectors), rate)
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
        "frames_indexed": frames,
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
) -> tuple[list[dict], dict, list[dict]]:
    index = FrameIndex.load(directory)
    if not queries:
        return [], {"queries": 0, "warm_query_ms_median": None, "warm_query_ms_p95": None}, []

    encoder = ClipEncoder(device)
    frame_rows = index.frame_rows()
    index.embeddings @ encoder.encode_text(queries[0]["text"])
    answers, timings, top_matches = [], [], []
    for query in queries:
        start = perf_counter()
        view_scores = index.embeddings @ encoder.encode_text(query["text"])
        # A frame scores as well as its best view.
        scores = np.maximum.reduceat(view_scores, frame_rows)
        # Frames are in video ID and timestamp order, so argmax breaks ties consistently.
        winner = int(np.argmax(scores))
        if scores[winner] < MIN_SCORE:
            answers.append({"id": query["id"], "status": "NOT_FOUND"})
        else:
            answers.append({
                "id": query["id"], "status": "FOUND", **index.match(frame_rows[winner], scores[winner]),
            })
        timings.append((perf_counter() - start) * 1000)
        if include_top_matches:
            best = np.argsort(-scores, kind="stable")[:5]
            top_matches.append({
                "id": query["id"],
                "matches": [index.match(frame_rows[frame], scores[frame]) for frame in best],
            })

    metrics = {
        "device": encoder.device,
        "device_name": encoder.device_name,
        "queries": len(queries),
        "warm_query_ms_median": float(np.median(timings)),
        "warm_query_ms_p95": float(np.percentile(timings, 95)),
    }
    return answers, metrics, top_matches
