# CLIP video retrieval assessment

Search a collection of MP4 clips for the frame that best matches a natural-language query. The Stage 1 baseline uses OpenCLIP ViT-B/32 with OpenAI weights.

[Stage 1 reviewer notebook](stage1-review.ipynb) contains the complete code, recorded answers, contact sheet, and reproducible experiments in one file.

## Setup

Use Python 3.13. On a fresh checkout, create a virtual environment with `python -m venv .venv`, activate it, and install the dependencies. Use matching PyTorch and torchvision builds from the PyTorch wheel index if you need a specific CUDA runtime. The commands select CUDA when available and accept `--device cpu` for CPU runs. The first model load downloads pretrained weights.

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

The index samples at two frames per second by default and records the presentation timestamp of each selected frame relative to the start of the clip. OpenCLIP resizes the shorter side to 224 pixels with bicubic interpolation, then takes a centered 224 × 224 crop. Search reads the saved embeddings once the model weights are cached, even if the source MP4s are unavailable. It returns one answer per input query in the same order.

The score is the cosine similarity between the unit-normalized frame and query embeddings. Use it to rank candidate frames within one query. It is not a confidence percentage or a measure of how well different queries were answered. Stage 1 always returns the highest-scoring frame.

Both required commands print metrics and accept `--metrics PATH` to save them. Use `index --sample-hz 4` for a denser index or `search --top-matches PATH` to capture diagnostics for the top five matches per query. The contact-sheet command reads the local clips to render the exact selected timestamps.

## Assessment checkpoints

| Stage | Work | Evidence to retain |
| --- | --- | --- |
| 0 | Review the CLIP paper and supporting material. | [CLIP paper](docs/clip.pdf) |
| 1 | Sample timestamped frames, index image embeddings, and rank against text embeddings. | [Baseline results and review](submission/stage1/notes.md) |
| 2 | Inspect failures involving small objects and interactions, then evaluate a targeted change. | Before-and-after results on the same queries and representative failures. |
| 3 | Evaluate when to return no match. | The rejection rule and false accept and false reject counts on held-out queries. |
| 4 | Score ordered events and measure optimization trade-offs. | Order-sensitive examples, quality, indexing throughput, and query latency. |

Follow the exact requirements released for each stage. Keep original videos and secrets outside the repository. Keep generated indexes, logs, and other local artifacts in `artifacts/`, and commit reproducible code and permitted results to the public assessment repository. At each engineering checkpoint, push the commit and submit the repository URL with its full SHA from `git rev-parse HEAD`.
