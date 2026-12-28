# CLIP video retrieval assessment

Search a collection of MP4 clips for the frame that best matches a natural-language query. The current version scores several overlapping views of each frame with [SigLIP2 ViT-B/32-256](https://huggingface.co/timm/ViT-B-32-SigLIP2-256/tree/cd1efb47643f2794413dd79ef24397c175032780), loaded through OpenCLIP. The Stage 1 baseline, OpenAI CLIP ViT-B/32 on one center crop, is frozen at the tag `stage-1`.

On the 13 Stage 2 queries, accuracy is about level with that baseline: 8 correct for each, plus one borderline answer for the current version. It fixes Q05 and Q08 and breaks Q10. Details are in the [Stage 2 notes](submission/stage2/notes.md).

Search returns `NOT_FOUND` when the best frame scores below a fixed cutoff. This rejects requests that have nothing to do with the videos, but not near-matches: it rejected none of the four absent requests in Stage 3. Details are in the [Stage 3 notes](submission/stage3/notes.md).

[Stage 1 reviewer notebook](stage1-review.ipynb) contains the complete Stage 1 code, recorded answers, contact sheet, and reproducible experiments in one file.

## Setup

Use Python 3.12 or newer. The review script needs 3.12 for `itertools.batched`. The `index` and `search` commands alone need 3.11, because of the pinned NumPy. Only Python 3.13 on Windows has been tested (3.13.0 and 3.13.11).

On a fresh checkout, create a virtual environment with `python -m venv .venv`, activate it, and install the dependencies. On Windows, `requirements.txt` installs the CPU build of PyTorch, which indexed the four assessment clips in 89 s on the test laptop. Its GPU took 43 s. For GPU use, install matching PyTorch and torchvision builds from the PyTorch wheel index. The commands select CUDA when available and accept `--device cpu` for CPU runs. The first model load downloads about 1.5 GB of pretrained weights.

```powershell
python -m pip install -r requirements.txt
```

## Index, search, and review

Run these commands from the repository root. Replace `videos` and `queries.json` with paths to your local MP4 directory and query file.

```powershell
python main.py index --videos videos --out index
python main.py search --index index --queries queries.json --out answers.json
python main.py contact-sheet --videos videos --answers answers.json --out contact-sheet.jpg
```

The index samples at two frames per second by default and records the presentation timestamp of each selected frame relative to the start of the clip. Each frame is indexed as a center square plus overlapping square tiles, two thirds of the shorter side, that together cover the whole frame. A 1920 × 1080 frame gives seven views. Each view is resized to 256 × 256 pixels, and a frame scores as well as its best view. Search reads the saved embeddings once the model weights are cached, even if the source MP4s are unavailable. It returns one answer per input query in the same order.

The score is the cosine similarity between the unit-normalized embeddings of the query and the frame's best view. Use it to rank candidate frames within one query. It is not a confidence percentage or a measure of how well different queries were answered. If the best frame scores below 0.1085, the answer is only the query ID and the status `NOT_FOUND`. Otherwise it is the highest-scoring frame with the status `FOUND`, which can still be wrong. The cutoff was chosen for this model and must be chosen again if the model changes. Scores from Stage 1 and Stage 2 are on different scales and cannot be compared.

Both required commands print metrics and accept `--metrics PATH` to save them. Use `index --sample-hz 4` for a denser index or `search --top-matches PATH` to capture diagnostics for the top five matches per query, including rejected ones. The contact-sheet command reads the local clips to render the exact selected timestamps.

An index only works with the version that built it. Search rejects an older index and asks for a rebuild.

## Test

```powershell
python -m unittest discover -s tests -v
```

The Stage 3 tests need no video or model. They check the `NOT_FOUND` rule and its output format.

Stage 2 has two checks. One needs no video. It confirms that the Stage 1 crop cuts the evidence for the investigated miss, Q12, and that a tile now holds all of it. The other searches `videos/V3.mp4` and is skipped if the file is missing. It is marked as an expected failure because Q12 is not fixed.

## Reproduce earlier stages

```powershell
git worktree add ../stage-1 stage-1
git worktree add ../stage-2 stage-2
```

Run the commands in the [Stage 1](submission/stage1/notes.md) or [Stage 2 notes](submission/stage2/notes.md) from the matching folder, with full paths to your videos and queries. `scripts/stage1_review.py` only works in the Stage 1 folder, because it expects one embedding per frame.

## Assessment checkpoints

| Stage | Work | Evidence to retain |
| --- | --- | --- |
| 0 | Review the CLIP paper and supporting material. | [CLIP paper](docs/clip.pdf) |
| 1 | Sample timestamped frames, index image embeddings, and rank against text embeddings. | [Baseline results and review](submission/stage1/notes.md) |
| 2 | Inspect failures involving small objects and interactions, then evaluate a targeted change. | [Before-and-after results and review](submission/stage2/notes.md) |
| 3 | Evaluate when to return no match. | [Rejection rule, calibration and results](submission/stage3/notes.md) |
| 4 | Score ordered events and measure optimization trade-offs. | Order-sensitive examples, quality, indexing throughput, and query latency. |

Follow the exact requirements released for each stage. Keep original videos and secrets outside the repository. Keep generated indexes, logs, and other local artifacts in `artifacts/`, and commit reproducible code and permitted results to the public assessment repository. At each engineering checkpoint, push the commit and submit the repository URL with its full SHA from `git rev-parse HEAD`.
