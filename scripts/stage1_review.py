"""Run the Stage 1 ablations and benchmarks without changing the submitted answers."""

from argparse import ArgumentParser
from itertools import batched
from pathlib import Path
from time import perf_counter

import numpy as np
from open_clip import get_model_preprocess_cfg
from open_clip.transform import PreprocessCfg, image_transform_v2

from main import write_json
from video_retrieval.clip import ClipEncoder
from video_retrieval.frames import sampled_frames, timed_frames, video_paths
from video_retrieval.retrieval import FrameIndex, build_index, read_queries, search_index


def pad_index(videos: Path, encoder: ClipEncoder) -> FrameIndex:
    config = get_model_preprocess_cfg(encoder.model)
    config.update(resize_mode="longest", fill_color=0)
    encoder.preprocess = image_transform_v2(PreprocessCfg(**config), is_train=False)
    video_ids, times, vectors = [], [], []
    for path in video_paths(videos):
        for batch in batched(sampled_frames(path, 2), 32):
            timestamps, images = zip(*batch)
            video_ids.extend([path.stem] * len(batch))
            times.extend(timestamps)
            vectors.append(encoder.encode_images(list(images)))
    return FrameIndex(np.asarray(video_ids), np.asarray(times), np.concatenate(vectors), 2)


def rank(index: FrameIndex, encoder: ClipEncoder, query: dict, reference: int | None = None) -> dict:
    scores = index.embeddings @ encoder.encode_text(query["text"])
    order = np.argsort(-scores, kind="stable")
    winner = order[0]
    result = {"id": query["id"], "status": "FOUND", **index.match(winner, scores[winner])}
    if reference is not None:
        result["reference"] = {
            **index.match(reference, scores[reference]),
            "rank": int(np.flatnonzero(order == reference)[0]) + 1,
            "candidate_count": len(order),
        }
    return result


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    for name in ("videos", "queries", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--diagnostic-id", required=True)
    parser.add_argument("--reference-video", required=True)
    parser.add_argument("--reference-time", type=float, required=True)
    parser.add_argument("--probe", action="append", required=True, help="Additional prompt for the diagnostic.")
    args = parser.parse_args()

    queries = read_queries(args.queries)
    diagnostic = next(query for query in queries if query["id"] == args.diagnostic_id)
    timed_queries = queries * ((119 // len(queries)) + 1)
    builds, decodes, crop_answers = [], [], {}
    for repeat, rates in enumerate(((2, 4), (4, 2), (2, 4)), start=1):
        for rate in rates:
            directory = args.out / f"crop-{rate}"
            build = build_index(args.videos, directory, rate, 32, "auto")
            answers, search, _ = search_index(directory, timed_queries, "auto", False)
            builds.append({"repeat": repeat, "index": build, "search": search})
            print(
                f"Run {repeat}, {rate} Hz: {build['index_seconds']:.2f} s index, "
                f"{search['warm_query_ms_p95']:.2f} ms p95 ({search['queries']} searches)",
                flush=True,
            )
            crop_answers[rate] = answers[:len(queries)]

        paths = video_paths(args.videos)
        start = perf_counter()
        count = sum(1 for path in paths for _ in timed_frames(path))
        decodes.append({"repeat": repeat, "decoded_frames": count, "seconds": perf_counter() - start})

    crop = FrameIndex.load(args.out / "crop-2")
    references = np.flatnonzero((crop.video_ids == args.reference_video) & (crop.times == args.reference_time))
    if len(references) != 1:
        parser.error("reference video and timestamp must identify one frame in the 2 Hz index")
    reference = int(references[0])
    encoder = ClipEncoder("auto")
    probes = [
        {"text": text, **rank(crop, encoder, {"id": diagnostic["id"], "text": text}, reference)}
        for text in [diagnostic["text"], *args.probe]
    ]
    padded = pad_index(args.videos, encoder)
    if not np.array_equal(crop.times, padded.times) or not np.array_equal(crop.video_ids, padded.video_ids):
        raise RuntimeError("crop and pad indexes must contain the same frame timestamps")
    pad_answers = [rank(padded, encoder, query) for query in queries]
    write_json(args.out / "pad-answers.json", pad_answers)
    results = {"builds": builds, "decode_only": decodes, "crop": crop_answers, "pad": pad_answers, "probes": probes}
    write_json(args.out / "review.json", results)


if __name__ == "__main__":
    main()
