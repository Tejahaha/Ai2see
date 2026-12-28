from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import av
import numpy as np
import torch

from .clip import MODEL, WEIGHTS, WEIGHT_REVISION, ClipEncoder
from .frames import (
    MIN_OVERLAP, STORED_JPEG_QUALITY, STORED_SIDE, TILE_SCALE, VIDEO_FORMATS,
    sampled_frames, stored_jpeg, video_paths, view_boxes,
)
from .retrieval import INDEX_VERSION, FrameIndex, show_progress
from .telemetry import Telemetry, is_cuda_oom


def cache_identity(path: Path, rate: int, batch_size: int, device: str) -> str:
    stat = path.stat()
    key = (
        INDEX_VERSION, MODEL, WEIGHTS, WEIGHT_REVISION, rate, batch_size, device,
        TILE_SCALE, MIN_OVERLAP, STORED_SIDE, STORED_JPEG_QUALITY, av.__version__, torch.__version__,
        str(path.resolve()), stat.st_size, stat.st_mtime_ns,
    )
    return sha256(json.dumps(key).encode()).hexdigest()


def prepare_video(path: Path, rate: int, batch_size: int, encoder: ClipEncoder, telemetry: Telemetry) -> FrameIndex:
    times, pixels, features, jpegs, sizes = [], [], [], [], []

    def flush() -> None:
        try:
            with telemetry.step("encode_images"):
                vectors = encoder.encode_images(pixels)
        except RuntimeError as exc:
            if encoder.device != "cuda" or not is_cuda_oom(exc):
                raise
            show_progress("WARNING: image encoding ran out of GPU memory. Retrying the batch on CPU.")
        else:
            features.append(vectors)
            pixels.clear()
            return
        encoder.model.to("cpu")
        encoder.device = "cpu"
        torch.cuda.empty_cache()
        with telemetry.step("encode_images_cpu_retry"):
            features.append(encoder.encode_images(pixels))
        pixels.clear()

    frames = iter(sampled_frames(path, rate, strict=True))
    while True:
        with telemetry.step("decode"):
            sampled = next(frames, None)
        if sampled is None:
            break
        timestamp, image = sampled
        with telemetry.step("prepare_index_images"):
            jpegs.append(stored_jpeg(image))
            sizes.append(image.size)
            for box in view_boxes(*image.size):
                times.append(timestamp)
                pixels.append(image.crop(box))
                if len(pixels) == batch_size:
                    flush()
    if not times:
        raise ValueError("no timestamped frames decoded")
    if pixels:
        flush()
    return FrameIndex(
        np.full(len(times), path.stem), np.asarray(times), np.concatenate(features),
        np.frombuffer(b"".join(jpegs), np.uint8), np.cumsum([len(jpeg) for jpeg in jpegs]),
        np.asarray(sizes), rate,
    )


def build_index(
    directory: Path, output: Path, rate: int, batch_size: int, device: str, cache: Path | None = None,
) -> dict:
    paths = video_paths(directory, VIDEO_FORMATS)
    cuda = device != "cpu" and torch.cuda.is_available()
    telemetry = Telemetry(cuda)
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    try:
        with telemetry.step("load_encoder"):
            encoder = ClipEncoder(device)
    except RuntimeError as exc:
        if not cuda or not is_cuda_oom(exc):
            raise
        encoder = None
    if encoder is None:
        show_progress("WARNING: the index encoder ran out of GPU memory. Retrying on CPU.")
        torch.cuda.empty_cache()
        with telemetry.step("load_encoder_cpu_retry"):
            encoder = ClipEncoder("cpu")
    setup_seconds = sum(telemetry.milliseconds.values()) / 1000
    started = perf_counter()
    accepted, skipped, hits = [], [], 0
    for place, path in enumerate(paths, 1):
        show_progress(f"[{place}/{len(paths)}] indexing {path.name} on {encoder.device_name}")
        try:
            attempted_device = encoder.device
            initial_key = cache_identity(path, rate, batch_size, attempted_device)
            partition = cache / initial_key if cache is not None else None
            if partition is not None:
                try:
                    cached = FrameIndex.load(partition)
                except (OSError, ValueError):
                    pass
                else:
                    if initial_key != cache_identity(path, rate, batch_size, attempted_device):
                        raise ValueError("source changed while reading its cached index")
                    accepted.append(cached)
                    hits += 1
                    continue
            indexed = prepare_video(path, rate, batch_size, encoder, telemetry)
            if initial_key != cache_identity(path, rate, batch_size, attempted_device):
                raise ValueError("source changed while it was being indexed")
        except (av.FFmpegError, OSError, ValueError) as exc:
            skipped.append({"video_id": path.stem, "reason": str(exc)})
            show_progress(f"WARNING: discarded {path.name}: {exc}")
            continue
        if partition is not None and attempted_device == encoder.device:
            indexed.save(partition)
        accepted.append(indexed)
    if not accepted:
        raise ValueError("no readable videos with timestamped frames")
    with telemetry.step("write_index"):
        ends, offset = [], 0
        for segment in accepted:
            ends.append(segment.jpeg_ends + offset)
            offset += segment.jpegs.size
        combined = FrameIndex(
            *(np.concatenate([getattr(segment, field) for segment in accepted])
              for field in ("video_ids", "times", "embeddings", "jpegs")),
            np.concatenate(ends), np.concatenate([segment.sizes for segment in accepted]), rate,
        )
        target = combined.save(output)
    return {
        "profile": "stage4", "model": MODEL, "weights": WEIGHTS, "weight_revision": WEIGHT_REVISION,
        "device": encoder.device, "device_name": encoder.device_name, "sample_hz": rate,
        "batch_size": batch_size, "videos": len(accepted), "videos_skipped": skipped, "cache_hits": hits,
        "frames_indexed": combined.jpeg_ends.size, "embeddings": combined.times.size,
        "index_bytes": target.stat().st_size, "index_seconds": perf_counter() - started,
        "model_setup_seconds": setup_seconds, **telemetry.report(),
    }
