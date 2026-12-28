# Video search assessment

Stage 4 searches videos for ordinary requests and requests that depend on event order. It ranks the main event with SigLIP2 and checks the relevant frames with Qwen3-VL. For an ordered request it looks for each condition in the same video and returns the timestamp of the main event when the evidence supports the requested order.

The [Stage 4 notes](submission/stage4/notes.md) summarize the public results and benchmark. The [architecture](submission/stage4/architecture.md) describes the eight boundaries. The [Stage 3 profile](submission/stage3/notes.md) remains available through `--profile stage3`.

Search a collection of MP4 clips for the frame that best matches a natural-language query. The current version scores several overlapping views of each frame with [SigLIP2 ViT-B/32-256](https://huggingface.co/timm/ViT-B-32-SigLIP2-256/tree/cd1efb47643f2794413dd79ef24397c175032780), loaded through OpenCLIP. The Stage 1 baseline, OpenAI CLIP ViT-B/32 on one center crop, is frozen at the tag `stage-1`.

On the 13 Stage 2 queries, this ranking alone is about level with that baseline: 8 correct for each, plus one borderline answer for the new ranking. It fixes Q05 and Q08 and breaks Q10. Details are in the [Stage 2 notes](submission/stage2/notes.md).

A small vision model, [Qwen3-VL-2B](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/tree/89644892e4d85e24eaac8bacfd4f463576704203), then checks the top five moments, at least 2 s apart within a video. Search returns the one the checker is most sure about. If none passes, the checker looks at two more close-ups of each moment, and search returns `NOT_FOUND` if none passes then. On the 20 supplied queries, 16 answers are right, against 11 without the checker, and all four false requests are rejected. One correct answer, Q05, became `NOT_FOUND`. This final version was designed after seeing these 20 results and was not tested on new questions. On 16 extra requests, 14 answers are right, against 7. An earlier version that checked three frames got 13 when these were still unseen. These counts take Q03 as correct, while the submitted Stage 2 results call it borderline. Details are in the [Stage 3 notes](submission/stage3/notes.md).

[Stage 1 reviewer notebook](stage1-review.ipynb) contains the complete Stage 1 code, recorded answers, contact sheet, and reproducible experiments in one file.

## Setup

Use Python 3.12 or newer. The review script needs 3.12 for `itertools.batched`. The `index` and `search` commands alone need 3.11, because of the pinned NumPy. Only Python 3.13 on Windows has been tested (3.13.0 and 3.13.11).

On a fresh checkout, create an environment inside the checkout with `python -m venv .venv`. Install the pinned dependencies with one of the commands below. The commands select CUDA when available and accept `--device cpu` for CPU runs. The first `index` run downloads about 1.5 GB of pretrained weights, and the first `search` run another 4.3 GB.

Search takes seconds per query, not milliseconds, because of the checker. On the test laptop's GPU, a match usually takes about 5 s, and up to 17 s if it needs the extra close-ups. `NOT_FOUND` takes 14 to 18 s. It works without a GPU, but slowly: 45 to 47 s when the first look finds a match and 136 to 179 s otherwise, measured on seven queries. The checker needs about 5.5 GB of GPU memory. With `--device auto`, the default, it runs on the CPU if less than 6 GB is free. GPU and CPU can give different answers near a threshold.

If the checker cannot load, search warns on stderr and returns each top-ranked frame unchecked. If a check fails during a query, Stage 4 keeps the best passing frame it already has. It returns `NOT_FOUND` after a completed first look, or warns and returns the top-ranked unchecked frame if the first look was interrupted. Later queries continue. An empty request list returns `[]`.

```powershell
# CPU
.venv/Scripts/python.exe -m pip install -r requirements.txt
# CUDA 12.8
.venv/Scripts/python.exe -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

## Index, search, and review

Run these commands from the repository root with the environment activated. Supply a local video directory and a JSON array of objects with `id` and `text` fields. The public Stage 4 request file includes all 24 queries.

```powershell
python main.py index --videos videos --out index
python main.py search --index index --queries submission/stage4/queries.json --out answers.json
python main.py contact-sheet --videos videos --answers answers.json --out contact-sheet.jpg
```

The index samples at two frames per second by default and records the presentation timestamp of each selected frame relative to the start of the clip. Each frame is indexed as a center square plus overlapping square tiles, two thirds of the shorter side, that together cover the whole frame. A 1920 × 1080 frame gives seven views. Each view is resized to 256 × 256 pixels, and a frame scores as well as its best view. The index also keeps a JPEG of each sampled frame, at most 1920 pixels on the longer side, which makes it 184 MB for the four clips. Search needs only the index and the model weights, not the source MP4s. It returns one answer per input query in the same order.

The score is the cosine similarity between the unit-normalized embeddings of the query and the frame's best view. Use it to rank candidate frames within one query. It is not a confidence percentage or a measure of how well different queries were answered. It does not decide between `FOUND` and `NOT_FOUND`. The checker does, with its own score and two thresholds: 0.8940 with one close-up, and 0.9402 with three. They must be chosen again if the checker, its question or the image size changes. A `NOT_FOUND` answer holds only the query ID and the status. A `FOUND` answer can still be wrong. Scores from Stage 1 and Stage 2 are on different scales and cannot be compared.

Both commands show progress on stderr, print metrics on stdout and accept `--metrics PATH` to save them. Use `index --sample-hz 4` for a denser index. Stage 4 supports MP4, MOV, AVI, MKV, WebM, M4V, MPEG, MPG and WMV, and warns when it discards an unreadable or damaged video. Use `index --cache-dir PATH` to reuse compatible per-video index intermediates. `search --top-matches PATH` saves the candidate scores and temporal diagnostics. Use `--progress-jsonl PATH` to write each answer when it finishes. The contact-sheet command reads the local clips to render the exact selected timestamps.

Use `search --improvement` to reuse full-frame visual features across checks in one request. Use `--no-improvement` for the paired Stage 4 baseline. Stage 4 keeps the model, crop resolution and checking thresholds fixed across these two runs.

Both profiles use index format 4 with the pinned SigLIP2 revision. Search asks for a rebuild when the index metadata or data is incompatible.

## Test

```powershell
python -m unittest discover -s tests -v
```

The Stage 3 and Stage 4 unit tests need no video or model weights. They cover stored frames, checker thresholds and failures, temporal parsing and interval comparisons, damaged-video discard, cache invalidation and the CUDA-to-CPU retry.

Stage 2 has two checks. One needs no video. It confirms that the Stage 1 crop cuts the evidence for the investigated miss, Q12, and that a tile now holds all of it. The other searches `videos/V3.mp4` and is skipped if the file is missing. It is marked as an expected failure because Q12 is not fixed.

## Reproduce earlier stages

```powershell
git worktree add ../stage-1 stage-1
git worktree add ../stage-2 stage-2
```

Run the commands in the [Stage 1 notes](submission/stage1/notes.md) or [Stage 2 details](submission/stage2/details.md) from the matching folder, with full paths to your videos and queries. `scripts/stage1_review.py` only works in the Stage 1 folder, because it expects one embedding per frame.

## Assessment checkpoints

| Stage | Work | Evidence to retain |
| --- | --- | --- |
| 0 | Review the CLIP paper and supporting material. | [CLIP paper](docs/clip.pdf) |
| 1 | Sample timestamped frames, index image embeddings, and rank against text embeddings. | [Baseline results and review](submission/stage1/notes.md) |
| 2 | Inspect failures involving small objects and interactions, then evaluate a targeted change. | [Notes](submission/stage2/notes.md), [full results and review](submission/stage2/details.md) |
| 3 | Evaluate when to return no match. | [Notes](submission/stage3/notes.md), [checker, calibration and full results](submission/stage3/details.md) |
| 4 | Score ordered events and measure optimization trade-offs. | Order-sensitive examples, quality, indexing throughput, and query latency. |

Keep original videos and secrets outside version control. Keep generated indexes and local review material in `artifacts/`. For Stage 4, retain the final commit locally and share its full SHA from `git rev-parse HEAD`.
