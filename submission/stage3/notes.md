# Stage 3 · When should search return nothing?

Search now returns `NOT_FOUND` when the best frame scores below **0.1085**. **On the 20 supplied queries this changes nothing: none of the four absent requests is rejected, and no genuine match is lost.** The rule only works on requests that have nothing to do with the videos.

| Group | False matches rejected | Genuine matches lost |
| --- | ---: | ---: |
| Calibration, used to choose the cutoff | 4 of 14 | 0 of 10 |
| Q01–Q13, not used for tuning | None to reject | 0 of 8 |
| Q14–Q20, not scored until the cutoff was fixed | **0 of 4** | 0 of 2 |

Q03, a borderline match, is also kept. Q10–Q13 and Q19 have evidence in the videos, but the search returns the wrong frame. The cutoff does not reject those either.

## The rule and how it was chosen

The rule compares one number, the best frame's score, with one fixed cutoff. I chose the cutoff on 28 separate calibration requests, not on the supplied queries: 14 with evidence in the videos and 14 without.

The selection method was fixed first: lose at most 1 in 10 genuine matches, then reject as many absent requests as possible, and place the cutoff midway between the two neighboring scores. A match is genuine only if the returned frame is right. Three requests with evidence but a wrong frame, and one unclear request, were left out.

I compared three signals from the same model. Another signal would replace the raw score only if its AUC was at least 0.10 higher and it rejected at least two more absent requests.

| Signal | AUC | Absent rejected | Genuine lost | Added time per query, GPU / CPU |
| --- | ---: | ---: | ---: | ---: |
| **Raw score of the best frame** | 0.664 | 4 of 14 | 0 of 10 | None |
| Best score minus the query's median frame score | 0.693 | 6 of 14 | 1 of 10 | 0.1 / 0.1 ms |
| Largest rise when one word is removed | 0.693 | 5 of 14 | 1 of 10 | 12.3 / 91 ms |

**Neither of the other two signals was clearly better, so I kept the raw score.** An AUC of 0.5 is chance, so all three are weak.

**A separate checker model was considered and not used.** Qwen3-VL-2B could answer yes or no for the top frames. I left it out because of its size and speed: a 4.3 GB download, 90 to 170 MB of stored frames in the index, and slow searches without a GPU. I did not measure its accuracy or speed.

## Results on all 20 queries

The answers are identical before and after the rule, so one column covers both.

| Query | Answer, before and after | Score | Judgment |
| --- | --- | ---: | --- |
| Q01 | V1 51.0 | 0.158 | Genuine match kept |
| Q02 | V2 16.5 | 0.169 | Genuine match kept |
| Q03 | V2 32.5 | 0.163 | Borderline match kept |
| Q04 | V1 28.5 | 0.162 | Genuine match kept |
| Q05 | V2 49.5 | 0.145 | Genuine match kept |
| Q06 | V1 2.0 | 0.126 | Genuine match kept |
| Q07 | V2 47.0 | 0.123 | Genuine match kept |
| Q08 | V3 34.0 | 0.151 | Genuine match kept |
| Q09 | V4 12.0 | 0.173 | Genuine match kept |
| Q10 | V3 36.0 | 0.199 | Wrong frame |
| Q11 | V1 0.5 | 0.137 | Wrong frame |
| Q12 | V3 53.0 | 0.162 | Wrong frame |
| Q13 | V4 39.0 | 0.190 | Wrong frame |
| Q14 | V3 35.5 | 0.159 | **False match accepted.** No cyclist in the gym |
| Q15 | V1 40.0 | 0.135 | Genuine match kept |
| Q16 | V2 19.5 | 0.149 | **False match accepted.** The bus is white, not yellow |
| Q17 | V1 6.0 | 0.136 | Genuine match kept |
| Q18 | V4 8.5 | 0.147 | **False match accepted.** No motorcycle helmet |
| Q19 | V4 28.0 | 0.148 | Wrong frame. The exchange is at 51.0 to 51.5 s |
| Q20 | V1 3.0 | 0.144 | **False match accepted.** No bicycle by the pink bench |

**Why it fails on these.** The four absent requests describe the right place with one wrong detail, and the score mostly rewards the place. All four score higher than both genuine matches in the same group, Q15 and Q17. I checked this after the evaluation and did not change the cutoff: rejecting even one of the four would lose 4 of the 10 genuine matches, and rejecting all four would lose 7.

## Limits

- **The cutoff is fragile.** It sits in a gap of only 0.0011, between "police car" at 0.1079 (absent) and "trash can" at 0.1091 (genuine). One more calibration request could move it.
- **It rejects unrelated requests better than near-matches.** In calibration it rejected the elephant, the swing, the police car and the motorcycle. It accepted near-matches such as pizza boxes by the lockers, a blue hydrant and a person in an orange top.
- It also rejected one calibration request that does have evidence, camouflage pants in the hallway. The search had returned the wrong frame for it.
- The groups are small, and the calibration requests come from the same four videos. The cutoff fits only this model.
- C14, a person talking on a phone in the gym, is unclear and was left out. No phone is visible, and he may be drinking.
- 22 of the 28 calibration requests were scored while planning, before I confirmed their labels. The scores of Q01–Q13 had also been seen, but were not used to choose the cutoff.
- Absence was judged from one frame per second in V2, V3 and V4, and one every 6 seconds in V1. A very short event could have been missed.

## Reproduce

```powershell
python main.py index --videos videos --out index
python main.py search --index index --queries submission/stage3/queries.json --out answers.json
python scripts/stage3_evaluate.py calibrate --index index --queries submission/stage3/calibration/queries.json --labels submission/stage3/calibration/labels.json --out signals.json
python -m unittest discover -s tests -v
```

The rule adds no measurable search time and does not change the index. The unchanged Stage 2 system is the tag `stage-2`.

| File | Content |
| --- | --- |
| [calibration/queries.json](calibration/queries.json), [labels.json](calibration/labels.json) | The 28 calibration requests and my labels |
| [calibration/signals.json](calibration/signals.json) | The three signals for each request, and the cutoffs |
| [calibration/compared-with-baseline.json](calibration/compared-with-baseline.json) | The rule applied to the calibration requests |
| [baseline/answers.json](baseline/answers.json) | Answers from the unchanged Stage 2 system |
| [with-cutoff/answers.json](with-cutoff/answers.json) | Answers with the rule |
| [with-cutoff/compared-with-baseline.json](with-cutoff/compared-with-baseline.json) | Judgment for each of the 20 queries |
| [review.json](review.json) | My labels for Q14–Q20. Q01–Q13 use the [Stage 2 labels](../stage2/review.json) |

Contact sheets: [baseline](baseline/contact-sheet.jpg) and [with the cutoff](with-cutoff/contact-sheet.jpg).

## Agent log

**Instruction:** test three signals on the calibration set only, and keep the raw score unless another is clearly better. **Check:** the agent committed the signals and the selection rule before scoring them, then compared AUC and rejections at the same loss limit. **Decision:** keep the raw score, fix the cutoff at 0.1085, and leave it there after the evaluation showed that it rejects none of the four.

**My checks:** I confirmed every label by eye. The agent had marked C14 correct, and I changed it to unclear.

**The agent's checks:**
- Git history shows the order: signals and rule in `d007042`, labels and cutoff in `75539b6`, and the first scores for Q14–Q20 in `f4c4849`.
- The baseline answers for Q01–Q13 are the same as in Stage 2.
- Both required commands ran as written in a clean clone, and search ran with the videos moved away. GPU and CPU gave the same 20 answers.
- A renamed clip and new query IDs worked, including one `NOT_FOUND`.
- The new test fails when the rule is switched off. The Q12 footage test from Stage 2 is still an expected failure.

Dataset attribution is in [CREDIT.txt](CREDIT.txt).
