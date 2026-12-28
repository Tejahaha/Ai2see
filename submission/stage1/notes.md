# Stage 1 · Find the moment

At two frames per second, a two-second action gets about four samples and a half-second action gets about one. A shorter action can fall entirely between samples. The two one-minute clips yield 240 embeddings. The sampler selects the first decoded frame at or after each sampling boundary and saves its presentation timestamp relative to the start of the clip.

The score is cosine similarity between the unit-normalized frame and query embeddings. It ranks frames within a single query. It is not a confidence percentage.

## Reproduce the run

```powershell
python main.py index --videos AI2SEE_Stage_1/videos --out artifacts/stage1/index --metrics artifacts/stage1/index-metrics.json
python main.py search --index artifacts/stage1/index --queries AI2SEE_Stage_1/queries.json --out submission/stage1/answers.json --metrics artifacts/stage1/search-metrics.json --top-matches artifacts/stage1/top-matches.json
python main.py contact-sheet --videos AI2SEE_Stage_1/videos --answers submission/stage1/answers.json --out submission/stage1/contact-sheet.jpg
```

The run used OpenCLIP 3.2.0, `ViT-B-32-quickgelu` with the `openai` weights, float32 inference, and an image batch size of 32. The device was an NVIDIA GeForce RTX 5050 Laptop GPU with PyTorch 2.10.0+cu128. The loader passes the pinned revision to `hf_hub_download` on a cache miss. This run reused a local weight file whose SHA-256 matched the published file at that revision. [Pinned weight revision](https://huggingface.co/timm/vit_base_patch32_clip_224.openai/tree/a6f597a30f7b82c51704746581f9a4e41421e878) · [OpenCLIP](https://github.com/mlfoundations/open_clip)

## Repeated center-crop timings

| Sample rate | Frames indexed | Index bytes | Index time, median (range) | Warm median | Warm p95, median (range) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2 Hz | 240 | 497,644 | 13.97 s (13.92–13.99) | 4.39 ms | 6.39 ms (5.84–8.38) |
| 4 Hz | 480 | 993,004 | 18.54 s (18.53–18.61) | 4.39 ms | 6.19 ms (5.90–6.22) |

Each rate had three independent index builds and 120 individually encoded searches per run, cycling through the five questions. The rate order alternated. Index time includes decoding, preprocessing, embedding, and writing. Warm query time includes text encoding and ranking after model and index loading and one untimed query. The warm columns summarize the three within-run statistics. The p95 ranges overlap.

Doubling the sample rate added 4.57 seconds to the median index time, about 33%. Both rates decode all 3,600 native frames. Decoding and reading timestamps alone took a median 9.05 seconds across three passes (8.92–9.20 s), about 65% of the 2 Hz build. Those passes excluded RGB conversion, preprocessing, embeddings, and index writes. Batch size stayed at 32 for all runs.

## Frame preprocessing and visual comparison

The submitted OpenCLIP transform resizes the shorter side to 224 pixels with bicubic interpolation, then takes the center 224 × 224 crop. On these 1920 × 1080 clips, that keeps about 56% of the image width. Events at the left and right edges can be cropped out and missed. The padding experiment scales the longer side to 224 pixels with bicubic interpolation and adds black bars above and below the resulting 224 × 126 image. Crop and pad use the same normalization, weights, and queries. At each sampling rate, both modes score the same frame timestamps.

| Query | Crop at 2 Hz | Crop at 4 Hz | Pad at 2 Hz | Pad at 4 Hz | Visual comparison |
| --- | --- | --- | --- | --- | --- |
| Q01 | V1 · 47.000 s | V1 · 46.267 s | V1 · 46.500 s | V1 · 46.267 s | All show rows of waiting-room benches. |
| Q02 | V2 · 18.500 s | V2 · 18.267 s | V2 · 19.000 s | V2 · 18.767 s | All show the bus crossing the foreground. |
| Q03 | V2 · 35.500 s | V2 · 33.767 s | V2 · 30.500 s | V2 · 30.267 s | Both crops show the rider between parked vehicles. Both padded runs find the rider at the far left, where the relation to the parked cars is less clear. |
| Q04 | V1 · 8.500 s | V1 · 8.500 s | V1 · 10.500 s | V1 · 10.500 s | All show someone seated on the pink bench near the windows. |
| Q05 | V2 · 19.000 s | V2 · 20.767 s | V2 · 17.500 s | V2 · 17.500 s | All return the foreground bus pass, before the pedestrian crossing. |

The initial comparison varied one factor at a time: 2 Hz crop versus 2 Hz pad tested resizing, and 2 Hz crop versus 4 Hz crop tested sampling. The 4 Hz padded run completes the comparison and leads to the same visual judgments as 2 Hz padding. I kept the center crop because padding produced no improvement on the five supplied queries, and the crop made it clearer that the cyclist in Q03 was between parked vehicles. With the 4 Hz crop, Q01–Q03 changed timestamps and still showed the requested evidence. Q04 was identical and Q05 still failed. The submitted answers use the smaller 2 Hz crop index.

I judged four of the five submitted answers correct by eye. This review used the supplied queries only, with no separate test set.

### Q01 · Waiting-room scene

V1 at 47.0 s shows the requested benches. The camera is fixed and the benches stay in place, so the 4 Hz answer at 46.267 s and the padded answer at 46.5 s are equally valid. Q01 mainly tests whether search picks the right video. Nearly any frame from V1 shows the evidence.

### Q02 · Bus crossing

V2 at 18.5 s shows the bus near the middle of the frame. It crosses the foreground from roughly 13 to 23 s and is near the center around 17 to 19 s. Both alternate results fall within the crossing. The bus is in view for about 20 of the 240 frames sampled across the two clips, so Q02 tests whether search locates the event within the right video.

### Q03 · Cyclist and crop coverage

V2 at 35.5 s shows the cyclist riding between parked cars. At both padded results, 30.5 s and 30.267 s, the cyclist is in the open lane with a parked car close on one side, so the requested relation is borderline. Around 30 s, the cyclist is at the far left, outside the center crop. The cyclist moves into the crop later and the baseline finds that later moment. A short action that stays outside the crop can be missed altogether.

### Q04 · Seated person

V1 at 8.5 s shows the person in the corner seat of the pink bench. The person stays seated across the clip, and both the 4 Hz result at 8.5 s and the padded result at 10.5 s show the requested evidence. Like Q01, this question primarily tests video selection because the evidence persists.

## Q05 prompt experiment

The submitted answer, V2 at 19.0 s, shows the bus crossing. The requested pedestrian enters around 39 s, after the bus and cyclist have cleared the foreground, and crosses left toward the end of the clip. A red SUV briefly blocks the view around 44 s. The event spans about 20 seconds, roughly 40 of the 240 sampling positions across both clips before accounting for occlusion or cropping. Multiple sampled frames show the intended crossing.

The exact V2 frame at 52.0 seconds scored 0.2004 and ranked **27th of 240** for the original question. The top five frames were all from the foreground bus pass. I rescored the same frames with three prompt variants.

| Prompt | Top result | Rank of V2 at 52.0 s |
| --- | --- | ---: |
| Original question | V2 · 19.0 s, foreground bus | 27 |
| “Show a pedestrian walking left across the foreground after the bicycle is gone.” | V2 · 35.5 s, cyclist | 8 |
| “Show a pedestrian walking left across the foreground.” | V2 · 56.5 s, pedestrian | 2 |
| “a pedestrian walking left across the foreground” | V2 · 52.0 s, pedestrian | 1 |

I visually checked V2 from 52.0 s through 56.5 s. The same pedestrian continues left across the foreground, so both pedestrian-only prompts retrieved the same crossing. With the bus reference removed and the bicycle reference retained, the top result moved from the bus to the cyclist. This supports the explanation that the named objects attract the frame scorer even when the question says they have gone. A distant bus is still visible in the background of the pedestrian frames. Q05 remains a known failure. The scorer evaluates each frame independently, so resolving the query requires checking the order of events within the clip. The 4 Hz run still picked the bus.

Run the [review script](../../scripts/stage1_review.py) to reproduce the comparison and collect all per-run timings.

```powershell
python -m scripts.stage1_review --videos AI2SEE_Stage_1/videos --queries AI2SEE_Stage_1/queries.json --out artifacts/stage1-review --diagnostic-id Q05 --reference-video V2 --reference-time 52 --probe 'Show a pedestrian walking left across the foreground.' --probe 'Show a pedestrian walking left across the foreground after the bicycle is gone.' --probe 'a pedestrian walking left across the foreground'
```

## Agent log

Asked the coding agent to build a persistent index using clip-relative timestamps. Checked the decoded timestamps on both supplied clips and on a variable-frame-rate test clip with a delayed stream start. Kept presentation-time sampling and retained the 2 Hz baseline after inspecting the denser run. The [answers](answers.json) and [contact sheet](contact-sheet.jpg) show those baseline results.

Verified CPU fallback on two renamed excerpts and two new queries, using separate processes for indexing and searching. Search ran from a directory without footage and returned both expected renamed clip IDs in query order.

Ran `python main.py index --videos videos --out index` and `python main.py search --index index --queries queries.json --out answers.json` verbatim from the checkout root. Both passed, and the resulting answers were byte-identical to the submitted file. [CHANGELOG.md](../../CHANGELOG.md) is tracked.

Dataset attribution is in [CREDIT.txt](CREDIT.txt).
