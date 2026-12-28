# Video search assessment

Search a folder of silent video clips with plain-language requests. For each request, the program returns the video and time of one matching frame, or `NOT_FOUND`. Requests can depend on event order, such as "after the bus has gone".

How it works:

1. [SigLIP2 ViT-B/32-256](https://huggingface.co/timm/ViT-B-32-SigLIP2-256/tree/cd1efb47643f2794413dd79ef24397c175032780) ranks the frames and picks five moments.
2. [Qwen3-VL-2B](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/tree/89644892e4d85e24eaac8bacfd4f463576704203) checks whether each moment really shows the request.
3. If none passes, [PE-Core-L-14-336](https://huggingface.co/timm/PE-Core-L-14-336/tree/8eff41b3f687e50a323662c2dda5eb3588c6dd35) adds three more moments.
4. For event order, each event is confirmed in its own frame and the times are compared in code.

Results, speed and known failures are in the [Stage 4 notes](submission/stage4/notes.md). The [architecture](submission/stage4/architecture.md) describes each module. Earlier results: [Stage 1](submission/stage1/notes.md), [Stage 2](submission/stage2/notes.md) and [Stage 3](submission/stage3/notes.md). `--profile stage3` runs the previous version.

[Stage 1 reviewer notebook](stage1-review.ipynb) contains the complete Stage 1 code, recorded answers, contact sheet, and reproducible experiments in one file.

## Setup

Use Python 3.12 or newer. Only Python 3.13 on Windows has been tested (3.13.0 and 3.13.11).

On a fresh checkout, create an environment inside the checkout with `python -m venv .venv`. Install the pinned dependencies with one of the commands below. The commands select CUDA when available and accept `--device cpu` for CPU runs. The first `index` run downloads about 4.2 GB of pretrained weights, and the first `search` run another 4.3 GB.

Search takes seconds per query, not milliseconds, because of the checker. On the test laptop's GPU, a match found by the first look takes 5 to 9 s, one that needs more looks 19 to 30 s, a request with event order 5 to 16 s, and one that finds nothing 18 to 25 s. Without a GPU it needs roughly 8.5 GB of free memory and takes minutes for some requests. CPU search was not measured. Building the index for four one-minute clips takes 76 s on the GPU and 7.3 minutes on the CPU. See the [measurements](submission/stage4/measurements.md). The checker needs about 5.5 GB of GPU memory. With `--device auto`, the default, it runs on the CPU if less than 6 GB is free. GPU and CPU can give different answers near a threshold.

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

The index samples at two frames per second by default and records the presentation timestamp of each selected frame relative to the start of the clip. Each frame is indexed as a center square plus overlapping square tiles, two thirds of the shorter side, that together cover the whole frame. A 1920 × 1080 frame gives seven views. Each view is resized to 256 × 256 pixels, and a frame scores as well as its best view. PE-Core-L sees two larger squares, one at each end of the frame. Rotated phone videos are turned upright. The index also keeps a JPEG of each sampled frame, at most 1920 pixels on the longer side, which makes it 188 MB for the four clips. Search needs only the index and the model weights, not the source MP4s. It returns one answer per input query in the same order.

The score is the cosine similarity between the unit-normalized embeddings of the query and the frame's best view. Use it to rank candidate frames within one query. It is not a confidence percentage or a measure of how well different queries were answered. It does not decide between `FOUND` and `NOT_FOUND`. The checker does, with its own score and two thresholds: 0.8940 with one close-up, and 0.9402 with three. They must be chosen again if the checker, its question or the image size changes. A `NOT_FOUND` answer holds only the query ID and the status. A `FOUND` answer can still be wrong. Scores from Stage 1 and Stage 2 are on different scales and cannot be compared.

Both commands show progress on stderr, print metrics on stdout and accept `--metrics PATH` to save them. Use `index --sample-hz 4` for a denser index. Stage 4 supports MP4, MOV, AVI, MKV, WebM, M4V, MPEG, MPG and WMV, and warns when it discards an unreadable or damaged video. Use `index --cache-dir PATH` to reuse compatible per-video index intermediates. `search --top-matches PATH` saves the candidate scores and temporal diagnostics. Use `--progress-jsonl PATH` to write each answer when it finishes. The contact-sheet command reads the local clips to render the exact selected timestamps.

Search reuses full-frame image features between checks of one request. `--no-improvement` turns this off and is the baseline of the Stage 4 benchmark. Models, image sizes and pass marks are the same in both.

The index records both ranking models and their revisions. Search asks for a rebuild when the index metadata or data is incompatible.

## Test

```powershell
python -m unittest discover -s tests -v
```

The Stage 3 and Stage 4 unit tests need no video or model weights. They cover stored frames, checker thresholds, a checker that cannot load or fails, reading and comparing event order, "in front of", clothing across frames, rotated video, damaged videos, the index cache and the retry on the CPU.

Stage 2 has two checks. One needs no video. It confirms that the Stage 1 crop cuts the evidence for the investigated miss, Q12, and that a tile now holds all of it. The other searches `videos/V3.mp4` and is skipped if the file is missing. It is marked as an expected failure because the ranking alone still misses Q12. Stage 4 finds it with an extra step after the ranking.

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
| 4 | Answer requests that depend on event order, and make repeated search faster. | [Notes](submission/stage4/notes.md), [method and trials](submission/stage4/details.md), [measurements](submission/stage4/measurements.md) |

Keep original videos and secrets outside version control. Keep generated indexes and local review material in `artifacts/`. For Stage 4, retain the final commit locally and share its full SHA from `git rev-parse HEAD`.
