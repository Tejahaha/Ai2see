"""Trial only: ask a small vision model whether each of the top five frames shows the request.

It is not part of the search. Fixed before any request was scored:

- The frames are the current system's top five. The model sees the whole frame and the winning crop.
- The score is P(yes) / (P(yes) + P(no)) for the first word of the reply.
- The answer is the best-ranked frame whose score reaches the threshold, or NOT_FOUND.
- Two wordings are tried. For each, the threshold may lose at most one genuine match and should then
  reject as many false requests as possible, with fewer lost matches breaking a tie. It is placed midway
  between two neighboring scores. The wording that rejects more wins, and the first one wins a tie.
- Continue only if at least 9 of 14 false requests are rejected and at most 1 genuine match is lost.
"""

from argparse import ArgumentParser
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from stage2_compare import read


CHECKER = Path("artifacts/models/Qwen3-VL-2B-Instruct")  # Revision 89644892e4d85e24eaac8bacfd4f463576704203
WORDINGS = {
    "short": (
        "The first image is a video frame. The second image is a closer crop of the same frame.\n"
        "Request: {request}\n"
        "Is every object, color, action and place in this request clearly visible? Answer yes or no."
    ),
    "strict": (
        "The first image is a video frame. The second image is a closer crop of the same frame.\n"
        "Request: {request}\n"
        "Check each detail of the request separately: every object, its color, the action and the place. "
        "If any detail is missing or different, the answer is no.\n"
        "Is every object, color, action and place in this request clearly visible? Answer yes or no."
    ),
}


def top_five(index_folder: Path, queries: list[dict]) -> dict:
    """Return the current system's five best frames and the winning view of each."""
    from video_retrieval.clip import ClipEncoder
    from video_retrieval.retrieval import FrameIndex

    index, encoder = FrameIndex.load(index_folder), ClipEncoder("auto")
    starts = index.frame_rows()
    ends = np.append(starts[1:], len(index.times))
    found = {}
    for query in queries:
        views = index.embeddings @ encoder.encode_text(query["text"])
        scores = np.maximum.reduceat(views, starts)
        found[query["id"]] = [
            {
                "video_id": str(index.video_ids[starts[frame]]), "time_s": float(index.times[starts[frame]]),
                "score": float(scores[frame]), "view": int(np.argmax(views[starts[frame]:ends[frame]])),
            }
            for frame in np.argsort(-scores, kind="stable")[:5]
        ]
    return found


def load_images(videos: Path, found: dict) -> dict:
    from video_retrieval.frames import sampled_frames

    wanted = {(match["video_id"], match["time_s"]) for matches in found.values() for match in matches}
    return {
        (video, time): image
        for video in sorted({video for video, _ in wanted})
        for time, image in sampled_frames(videos / f"{video}.mp4", 2) if (video, time) in wanted
    }


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    for name in ("index", "videos", "queries", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--only", nargs="+", help="Query IDs, for a short timing run.")
    parser.add_argument("--frames", type=int, default=5, help="Frames per request, for a short timing run.")
    parser.add_argument("--wording", nargs="+", choices=WORDINGS, default=list(WORDINGS))
    args = parser.parse_args()
    sys.path.insert(0, str(Path.cwd()))
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    from video_retrieval.frames import view_boxes

    queries = [query for query in read(args.queries) if not args.only or query["id"] in args.only]
    found = top_five(args.index, queries)
    images = load_images(args.videos, found)
    torch.cuda.empty_cache()  # The ranking model is no longer needed.
    torch.cuda.reset_peak_memory_stats()

    start = perf_counter()
    processor = AutoProcessor.from_pretrained(CHECKER)
    model = Qwen3VLForConditionalGeneration.from_pretrained(CHECKER, dtype=torch.bfloat16).to(args.device).eval()
    load_seconds = perf_counter() - start
    words = {
        answer: [processor.tokenizer.encode(form, add_special_tokens=False)[0] for form in forms]
        for answer, forms in {"yes": ("Yes", "yes", " Yes", " yes"), "no": ("No", "no", " No", " no")}.items()
    }

    @torch.inference_mode()
    def check(match: dict, prompt: str) -> tuple[float, float]:
        frame = images[match["video_id"], match["time_s"]]
        crop = frame.crop(view_boxes(frame.width, frame.height)[match["view"]])
        start = perf_counter()
        content = [{"type": "image", "image": frame}, {"type": "image", "image": crop}, {"type": "text", "text": prompt}]
        inputs = processor.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt",
        ).to(args.device)
        chances = model(**inputs, logits_to_keep=1).logits[0, -1].float().softmax(-1)
        yes, no = (float(chances[words[answer]].sum()) for answer in ("yes", "no"))
        return yes / (yes + no), (perf_counter() - start) * 1000

    if args.device == "cuda":
        check(found[queries[0]["id"]][0], "Answer yes or no.")  # Warm up.
    results = {}
    for query in queries:
        results[query["id"]] = matches = found[query["id"]][:args.frames]
        for match in matches:
            for name in args.wording:
                match[name], match[f"{name}_ms"] = check(match, WORDINGS[name].format(request=query["text"]))
        print(query["id"], [[round(match[name], 3) for match in matches] for name in args.wording], flush=True)
    report = {
        "device": args.device, "load_seconds": load_seconds,
        "peak_gpu_gb": torch.cuda.max_memory_reserved() / 1e9 if args.device == "cuda" else None,
        "queries": results,
    }
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
