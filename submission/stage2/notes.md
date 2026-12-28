# Stage 2 · Search for details

I made two changes, one at a time: overlapping tiles, then the SigLIP2 model on the same tiles. **Every SigLIP2 result below includes the tiles.** SigLIP2 on the center crop alone was not tested.

| Version | Correct | Borderline | Wrong |
| --- | ---: | ---: | ---: |
| Baseline: CLIP, center crop only | 8 of 13 | 0 | 5 |
| CLIP + tiles | 8 of 13 | 0 | 5 |
| SigLIP2 + tiles (current) | 8 of 13 | 1 | 4 |

**Accuracy is about level with the baseline, and Q12, the miss I investigated, is still wrong.** The current version fixes Q05 and Q08, breaks Q10 and leaves Q03 borderline. Compared with the baseline, it takes 18.5 s longer to index the four minutes of video (43.2 s against 24.7 s), its index is about ten times larger (10.38 MB against 0.99 MB), and its weight file is 0.9 GB larger.

The next two sections were written after the frozen baseline run and before any code change.

## Investigated miss: Q12

Q12 asks for someone in light blue reaching toward the drinks on the table next
to the gym bleachers. The baseline returned V3 at 8.0 s. The man in light blue is
in that frame, but he is bending near the chairs, not reaching toward the table.
The right moment is V3 from 43.0 s to 46.5 s.

**Why I think it missed.** At about 7 s he is near the middle of the frame, where
the center crop sees him clearly. At the table he is only about 22 to 26% across,
just inside the crop's left edge, and part of the table is cut off. Only about
22 pixels of him are visible after resizing during the reach. The baseline found
the right person where he was easiest to see, not where the action happens.

*Corrected after measuring and before any code change: the first version said
25 to 28% across and about 30 pixels tall.*

**The change.** Keep the same model and the center crop, and add six overlapping
720-pixel tiles per frame. One tile holds both him and the whole table, and makes
them 1.5 times larger.

**Prediction.** Frames of him at the table will rank higher for Q12, and one of
them may become the top result. It may still pick a moment when he is standing
there, because one frame shows little about movement.

**Risks.** Tiles may hurt questions that need the whole scene, such as Q10 with
the full block of chairs. The index will hold 3,360 embeddings instead of 480,
and indexing should take about 42 s instead of 26 s.

## Baseline rank and evidence measurements

Measured by the coding agent on the baseline index and the original footage, then confirmed by me.

**Rank.** The best baseline frame between 43.0 s and 46.5 s is V3 at 43.5 s. It ranks **91st of 480** for Q12 with a score of 0.272. The baseline winner, V3 at 8.0 s, scored 0.282.

**Size and position.** Read by eye from a pixel grid on V3 at 43.5 s (1920 × 1080), accurate to a few pixels.

| Evidence | x range (px) | y range (px) | Size (px) | Center-crop input (px) | 720-pixel tile input (px) |
| --- | --- | --- | --- | --- | --- |
| Visible part of the man, including the reaching arm | 430–505 | 464–568 | 75 × 104 | 16 × 22 | 23 × 32 |
| Table with its legs | 370–541 | 534–693 | 171 × 159 | 35 × 33 before cropping | 53 × 49 |
| Both together | 370–541 | 464–693 | 171 × 229 | 35 × 47 before cropping | 53 × 71 |

The center crop covers x from 420 to 1500, so it cuts off the left 50 of the table's 171 pixels. The table and drink dispensers hide his lower legs. The planned tile covering x 0–720 and y 0–720 contains the whole evidence box.

## Results

I judged the frames by eye. For Q05, Q11, Q12 and Q13, any frame outside the moments I confirmed counts as wrong.

| Query | Baseline | CLIP + tiles | SigLIP2 + tiles (current) |
| --- | --- | --- | --- |
| Q01 | V1 47.0, correct | V1 47.0, correct | V1 51.0, correct |
| Q02 | V2 18.5, correct | V2 16.0, correct | V2 16.5, correct |
| Q03 | V2 35.5, correct | V2 34.0, correct | V2 32.5, **borderline** |
| Q04 | V1 8.5, correct | V1 7.0, correct | V1 28.5, correct |
| Q05 | V2 19.0, wrong | V2 35.0, wrong | V2 49.5, **correct** |
| Q06 | V1 39.5, correct | V1 1.5, correct | V1 2.0, correct |
| Q07 | V2 55.0, correct by luck | V2 58.0, correct by luck | V2 47.0, correct by luck |
| Q08 | V4 11.5, wrong | V3 25.0, **correct** | V3 34.0, **correct** |
| Q09 | V4 21.0, correct | V4 5.5, correct | V4 12.0, correct |
| Q10 | V3 0.0, correct | V3 44.5, **wrong** | V3 36.0, **wrong** |
| Q11 | V1 4.0, wrong | V1 6.5, wrong | V1 0.5, wrong |
| Q12 | V3 8.0, wrong | V3 35.0, wrong | V3 53.0, wrong |
| Q13 | V4 58.0, wrong | V4 51.5, wrong | V4 39.0, wrong |

Each comparison file lists the same frames in two versions, with their ranks and my verdicts:

| File | Before | After |
| --- | --- | --- |
| [clip-with-tiles/compared-with-baseline.json](clip-with-tiles/compared-with-baseline.json) | Baseline | CLIP + tiles |
| [siglip2-with-tiles/compared-with-baseline.json](siglip2-with-tiles/compared-with-baseline.json) | Baseline | SigLIP2 + tiles |
| [siglip2-with-tiles/compared-with-clip-with-tiles.json](siglip2-with-tiles/compared-with-clip-with-tiles.json) | CLIP + tiles | SigLIP2 + tiles |

Contact sheets: [baseline](baseline/contact-sheet.jpg), [CLIP + tiles](clip-with-tiles/contact-sheet.jpg) and [SigLIP2 + tiles](siglip2-with-tiles/contact-sheet.jpg).

**CLIP + tiles made no net difference.** They fixed Q08 and broke Q10.

**SigLIP2 + tiles stays.** Compared with CLIP + tiles, it fixes Q05, and Q03 drops from correct to borderline. Compared with the baseline, it fixes Q05 and Q08, breaks Q10, and Q03 drops to borderline. I kept it because it covers the whole frame, which the baseline does not, and because it ranks the right Q12 moment higher: 21st, against 91st for the baseline and 110th for CLIP + tiles. A benefit on unseen videos is not proven.

**Q10 is wrong at both 36.0 s and 44.5 s.** The person in red stands behind the chairs, with chairs still to their left. "Left" is read from the camera's view for every query.

## Prediction against outcome

| Prediction | Outcome |
| --- | --- |
| Frames of him at the table rank higher | **Wrong for CLIP + tiles.** The best confirmed frame fell from rank 91 to 110. With SigLIP2 + tiles it rose to 21. |
| One of them may become the top result | No. SigLIP2 + tiles returns him at the table at 53.0 s, outside the confirmed 43.0 to 46.5 s. |
| It may pick a moment when he is standing there | Close. SigLIP2 + tiles picks a moment when he is at the table but reaching toward the dustbin. |
| Tiles may hurt Q10 | Yes, in both versions. |
| About 42 s to index and 3,360 embeddings | 39.5 s and 3,360 embeddings |

**My explanation was incomplete.** The crop does cut the table, and one tile now holds all of it. But the winning tile at 35.0 s shows the drinks table with **nobody in it** (score 0.319), and the same tile scores lower during the reach (0.294 at 43.5 s). The original model rewarded the table and bleachers and ignored the action.

## Cost

Median of three alternating rounds on an RTX 5050 Laptop GPU, with 130 searches per round. All values are in [timings.json](timings.json).

| | Baseline | CLIP + tiles | SigLIP2 + tiles |
| --- | ---: | ---: | ---: |
| Embeddings | 480 | 3,360 | 3,360 |
| Index time | 24.7 s | 39.5 s | 43.2 s |
| Index size | 0.99 MB | 6.94 MB | 10.38 MB |
| Query time | 4.1 ms | 5.7 ms | 4.6 ms |
| Model loading | 1.6 s | 1.5 s | 4.8 s |
| Weight file | 0.6 GB | 0.6 GB | 1.5 GB |

Query times varied by about 1 ms between rounds, so those differences mean little.

## Known failures and limits

- **Q12** is wrong in every version. At 53.0 s he reaches toward the dustbin, not the drinks. The footage test is marked as an expected failure.
- **Q10** is wrong in both new versions. The baseline had it right at V3 0.0 s, where the person in red is left of all the chairs.
- **Q11** is wrong in every version. The right moment is V4 from about 26.5 to 35 s, but all three versions return V1.
- **Q13** is wrong in every version. The right moment is V4 from about 9 to 10.5 s, when the person gets up. The answers show them already standing.
- **Q03** is borderline. There are cars on both sides of the cyclist, but not close.
- **Q05** is right, but not because the search understands order. It still scores each frame alone.
- **Q07** is still luck. The hydrant is near x = 139, and the winning view is a center crop that starts at x = 420.
- Every query returns `FOUND`, even if the evidence is not in any video.
- I compared versions on the same 13 queries I report, with no separate test set.
- Not tested: SigLIP2 without tiles, so I cannot say how much of its result depends on them.
- Not tested: Python versions other than 3.13, systems other than Windows, and a fresh install with the GPU build of PyTorch.

## Reproduce

```powershell
python main.py index --videos videos --out index
python main.py search --index index --queries submission/stage2/queries.json --out answers.json
python -m unittest discover -s tests -v
```

The baseline is the tag `stage-1`, CLIP + tiles is commit `f9f5ffb`, and SigLIP2 + tiles is commit `309bfd7`. To compare versions, run `scripts/stage2_compare.py rank` from a checkout of each, then `compare`. My verdicts are in [review.json](review.json), which only that script reads.

## Agent log

**Instruction:** run the frozen baseline first, then make one change at a time and compare all 13 queries after each. **Check:** the agent opened the winning tile for Q12 and found an empty table. **Decision:** record the tiles result as a failed prediction instead of a fix, and test the model separately.

**My checks:** the verdicts in the results table, given frame by frame or through the time ranges I confirmed, the Q12 miss and its 43.0 to 46.5 s range, and the evidence measurements.

**Verdicts I corrected:** I first marked the Q13 baseline answer, V4 at 58.0 s, correct. The agent's check of the footage showed that the person is already standing there and gets up much earlier. I looked again and changed it to wrong. The agent also found the Q11 moment in V4, which I then confirmed.

I first marked Q10 at V3 36.0 s correct. The agent disagreed, and I changed it to wrong after looking at the enlarged frame.

**The agent's checks:**
- It compared all 13 current answers with the footage on its own. It agreed with my verdicts at the time on 12 and disagreed on Q10.
- The two required commands ran exactly as written in a clean clone. Search ran with the videos removed, and the answers matched the committed file.
- A fresh install worked: a new clone and virtual environment, only `requirements.txt`, and weights downloaded by the code. That gives the CPU build of PyTorch. Indexing took 89 s, a query took 34 ms, and all 13 answers were the same frames as the committed ones.
- Renamed clips and new query IDs worked, and search on the CPU picked the same frames.
- The video-free test failed when the tiles were removed. Without videos it still ran, and the footage test was skipped.
- A Stage 1 index was rejected with a clear message.

Its Python environment crashed at first because Windows mixed two Python versions. That was worked around for each run without changing the code or the machine.

Dataset attribution is in [CREDIT.txt](CREDIT.txt).
