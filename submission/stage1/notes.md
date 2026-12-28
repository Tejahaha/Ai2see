# Stage 1 · Find the moment

The index samples two frames per second. A half-second interval gives short actions several chances to appear while keeping the two one-minute clips to 240 embeddings. The sampler selects the first decoded frame at or after each sampling boundary and saves its actual presentation timestamp from the beginning of the clip. Search ranks every indexed frame by cosine similarity to the query embedding.

## Reproduce the run

```powershell
python main.py index --videos AI2SEE_Stage_1/videos --out artifacts/stage1/index --metrics artifacts/stage1/index-metrics.json
python main.py search --index artifacts/stage1/index --queries AI2SEE_Stage_1/queries.json --out submission/stage1/answers.json --metrics artifacts/stage1/search-metrics.json --top-matches artifacts/stage1/top-matches.json
python main.py contact-sheet --videos AI2SEE_Stage_1/videos --answers submission/stage1/answers.json --out submission/stage1/contact-sheet.jpg
```

The run used OpenCLIP 3.2.0, `ViT-B-32-quickgelu` with the `openai` weights, float32 inference, and an image batch size of 32. The device was an NVIDIA GeForce RTX 5050 Laptop GPU with PyTorch 2.10.0+cu128. [Pinned weight revision](https://huggingface.co/timm/vit_base_patch32_clip_224.openai/tree/a6f597a30f7b82c51704746581f9a4e41421e878) · [OpenCLIP](https://github.com/mlfoundations/open_clip)

| Sample rate | Frames indexed | Index bytes | Indexing | Warm query median | Warm query p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2 Hz | 240 | 497,644 | 14.79 s | 4.54 ms | 5.53 ms |
| 4 Hz | 480 | 993,004 | 18.66 s | 4.34 ms | 4.82 ms |

Indexing time includes decoding, embedding, and writing the index. Loading the cached model took 1.86 seconds for the baseline and is reported separately. Warm latency covers text encoding and ranking after a warmup query, measured across five queries. The small sample limits latency comparisons between runs.

## Visual review

| Query | Top result | Evidence in the frame |
| --- | --- | --- |
| Q01 | V1 at 47.0 s | Several rows of benches in the waiting room. |
| Q02 | V2 at 18.5 s | Large white bus crossing the foreground. |
| Q03 | V2 at 35.5 s | Cyclist between parked vehicles. |
| Q04 | V1 at 8.5 s | Person seated at the end of the pink bench near the windows. |
| Q05 | V2 at 19.0 s | The bus is still crossing. The requested pedestrian appears later. |

For Q05, the timeline shows a pedestrian moving left across the foreground at about 52 s, after the bus and cyclist have left the scene. A testable explanation is that the frame scorer rewards the visible bus named in the query. By itself each frame lacks evidence about what happened earlier. At 2 Hz, the five highest-scoring frames for Q05 were all during the bus crossing. Doubling the sampling rate changed the top result from 19.0 s to 20.767 s, still during the crossing. The later pedestrian was already represented at 2 Hz, so denser sampling did not address this failure.

## Agent log

Asked the coding agent to build a persistent index using clip-relative timestamps. Checked the decoded timestamps on both supplied clips and on a variable-frame-rate test clip with a delayed stream start. Kept presentation-time sampling and retained the 2 Hz baseline after inspecting the denser run. The [answers](answers.json) and [contact sheet](contact-sheet.jpg) show those baseline results.

Verified CPU fallback on two renamed excerpts and two new queries, using separate processes for indexing and searching. Search ran from a directory without footage and returned both expected renamed clip IDs in query order.

Dataset attribution is in [CREDIT.txt](CREDIT.txt).
