# CLIP video retrieval assessment

Python starter for searching videos with natural-language queries. The scaffold includes Stage 0 reading notes, a checkpoint plan, and a command to verify local video decoding. Stage 1 begins with frame sampling, CLIP embeddings, and a measured retrieval baseline.

## Run the starter

Use Python 3.13. The commands below use the existing Windows virtual environment. On a fresh checkout, first create it with `python -m venv .venv`.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m video_retrieval --help
.\.venv\Scripts\python.exe -m video_retrieval inspect 'C:\path\outside\this\repo\videos'
```

`inspect` accepts one file or a directory. It verifies that the first frame decodes and prints JSON with dimensions, FPS, reported frame count, and estimated duration. It writes video errors to stderr and exits with a nonzero status if any file fails. Duration is derived from container metadata and can be approximate for variable frame rate video.

## Assessment checkpoints

| Stage | Work | Evidence to retain |
| --- | --- | --- |
| 0 | Review the CLIP paper and supporting material. | [Research notes](docs/clip-notes.md) |
| 1 | Sample timestamped frames, index image embeddings, and rank against text embeddings. | Baseline settings, measured retrieval quality, and examples. |
| 2 | Inspect failures involving small objects and interactions, then evaluate a targeted change. | Before-and-after results on the same queries and representative failures. |
| 3 | Evaluate when to return no match. | The rejection rule and false accept and false reject counts on held-out queries. |
| 4 | Score ordered events and measure optimization trade-offs. | Order-sensitive examples, quality, indexing throughput, and query latency. |

Follow the exact requirements released for each stage. Keep original videos and secrets outside the repository. Keep generated indexes, logs, and other local artifacts in `artifacts/`, and commit reproducible code and permitted results to the public assessment repository. At each engineering checkpoint, push the commit and submit the repository URL with its full SHA from `git rev-parse HEAD`.
