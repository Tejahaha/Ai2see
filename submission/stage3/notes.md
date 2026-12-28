# Stage 3 · When should search return nothing?

Search ranks frames as in Stage 2. A small vision model, the checker, then looks at the top three and answers yes or no. Search returns the best-ranked frame that passes, or `NOT_FOUND` if none does. I added the checker because my first rule, a score cutoff, rejected 0 of the 4 near-matches in Q14–Q20.

**It rejects most false requests, but it also rejects some real matches.** On 16 unseen requests, S01–S16, scored once after the settings were fixed, it found 6 of 8 real requests, rejected 7 of 8 false ones and got 5 of 8 pairs right. On the 20 supplied queries, accepted false requests fall from 4 to 0, and right frames fall from 10 to 7.

## Results

| Group | System | Right frame | Wrong frame | Evidence exists, but `NOT_FOUND` | False request accepted |
| --- | --- | ---: | ---: | ---: | ---: |
| **S01–S16, unseen** | Always `FOUND` | 7 | 1 | 0 | 8 of 8 |
| 8 present, 8 false | Score cutoff | 7 | 1 | 0 | 8 of 8 |
| | **Checker** | 6 | 0 | 2 | **1 of 8** |
| **T01–T10**, already seen | Always `FOUND` | 3 | 2 | 0 | 5 of 5 |
| 5 present, 5 false | Score cutoff | 2 | 2 | 1 | 5 of 5 |
| | **Checker** | 2 | 2 | 1 | **1 of 5** |
| **Q14–Q20**, already seen | Always `FOUND` | 2 | 1 | 0 | 4 of 4 |
| 3 present, 4 false | Score cutoff | 2 | 1 | 0 | 4 of 4 |
| | **Checker** | 2 | 0 | 1 | **0 of 4** |
| **Q01–Q13**, already seen | Always `FOUND` | 8, and 1 borderline | 4 | 0 | None to reject |
| All present | Score cutoff | 8, and 1 borderline | 4 | 0 | None to reject |
| | **Checker** | **5**, and 1 borderline | 2 | **5** | None to reject |
| **Calibration**, used for tuning | Always `FOUND` | 15 | 4 | 0 | 20 of 20 |
| 19 present, 20 false, 1 unclear | Score cutoff | 13 | 2 | 4 | 15 of 20 |
| | **Checker** | 12 | 0 | 7 | **0 of 20** |

Only S01–S16 were unseen when the last settings were fixed. I had seen the results of Q01–Q20 and T01–T10 before the last tuning round. They were not used to choose the settings, but failures in them are the reason for that round. S05, S07, S09 and S15 are close to earlier requests, so they are less independent than the others.

### S01–S16 by pair

The first request of each pair is present, and the second has one wrong detail. A pair counts only if both answers are right. **The checker gets 5 of 8 pairs right. Always answering `FOUND` gets none.**

| Pair | Wrong detail | Present request | False request | Pair |
| --- | --- | --- | --- | --- |
| S01, S02 | Green, not blue SUV | **Lost**, best score 0.877 | Rejected | Wrong |
| S03, S04 | Yellow, not blue shirt | V4 40.0 | Rejected | **Right** |
| S05, S06 | Blue, not pink bench | V1 27.5 | **Accepted**, 0.918 | Wrong |
| S07, S08 | Red, not gray lockers | V4 54.5 | Rejected | **Right** |
| S09, S10 | Piano, not table | V3 10.5 | Rejected | **Right** |
| S11, S12 | Lying, not standing | **Not found** | Rejected | Wrong |
| S13, S14 | Parking lot, not gym | V3 35.5 | Rejected | **Right** |
| S15, S16 | Two buses, not one | V2 15.5 | Rejected | **Right** |

For S11, the three frames that the search ranked first show the man pointing or with his arms down. The right moment was never checked.

## Evidence exists, but the answer is NOT_FOUND

| Requests | Frame ranked first | What was lost |
| --- | --- | --- |
| Q05, Q06, Q07, T06, S01, C07, C30, C31, C33, C34 | Right | **A correct answer** |
| Q11, Q12, Q19, S11, C05, C08 | Wrong | Nothing. The search had the wrong frame |

Why the first four were lost:
- **Q06 and Q07:** the frame was right, but the close-up showed the wrong part of it. The ranking picks the view that matches best overall, and that view cut off the backpack and the hydrant.
- **Q05:** the request describes something that happened earlier. One frame cannot show that the bus is gone.
- **T06:** both cars were in the close-up. The checker was wrong.

Small and distant objects are the weak spot. Of the six new calibration requests for them, the checker lost four.

## The rule and how it was chosen

- **Model:** [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/tree/89644892e4d85e24eaac8bacfd4f463576704203) at a pinned revision, in half precision.
- **Input:** the whole frame at 1280 pixels, and the view that matched best, cut from the frame in full detail.
- **Question:** "Is every object, color, action and place in this request clearly visible? Answer yes or no."
- **Score:** P(yes) / (P(yes) + P(no)) for the first word of the reply. A frame passes at **0.8797** or more.

I tuned on 40 separate calibration requests. A match is genuine if a right frame is among the three checked. The threshold has the best average of genuine matches kept and false requests rejected, and the lower one wins a tie. The rule was committed before scoring.

| Input | Threshold | Genuine kept | False rejected | Average | GPU time per frame |
| --- | ---: | ---: | ---: | ---: | ---: |
| First version: shrunken close-up, first threshold | 0.8982 | 11 of 17 | 20 of 20 | 82.4% | 0.7 s |
| (a) The same images | 0.8586 | 12 of 17 | 19 of 20 | 82.8% | 0.7 s |
| **(b) Close-up in full detail** | **0.8797** | 12 of 17 | 20 of 20 | **85.3%** | 1.0 s |
| (c) Left and right halves in full detail | 0.7623 | 12 of 17 | 17 of 20 | 77.8% | 3.1 s |

I had decided to use (c) only if it got at least two more requests right than the others, because it is slower. It got fewer.

**The last round gave no real gain.** The final settings get one more calibration request right than the first version, and the same S pairs. T03 is worse: it now returns a frame in which the magazine is closed. Each checked frame takes 1.0 s instead of 0.7 s, and the index grows from 100 to 184 MB. I kept the final settings because the rule for choosing them was fixed beforehand, and I tuned no further.

**Earlier rules.** My first rule returned `NOT_FOUND` below a ranking score of 0.1085. It rejected none of the four false requests in Q14–Q20, so I replaced it. Two other signals from the ranking model were no better, as [signals.json](calibration/signals.json) shows. The checker's first threshold, 0.8982, was chosen on 28 of the 40 requests with a stricter rule: lose at most one genuine match.

## Cost

**Search now takes seconds per query, not milliseconds, and the models are a 5.8 GB download.** Measured on the test laptop, an RTX 5050 with 8 GB.

| | Stage 2 | Now, GPU | Now, CPU |
| --- | ---: | ---: | ---: |
| Search, first frame passes | 5 ms | 0.9 to 1.6 s | 8 to 17 s |
| Search, `NOT_FOUND` after three frames | 5 ms | 2.6 to 4.9 s | 25 to 43 s |
| Loading the checker, once per run | None | 6 to 10 s | 1 to 5 s |
| Peak GPU memory of the checker | None | 5.5 GB | None |
| Peak RAM during search | Not measured | 5.9 GB | 5.7 GB |
| Indexing the four clips | 43 s | 44 s | 91 s |
| Index size | 10.4 MB | 184 MB | 184 MB |
| Download, once | 1.5 GB | 5.8 GB | 5.8 GB |

- The first query of a run is slower: up to 2.7 s on the GPU when its first frame passes. Times depend on the size of the close-up.
- The index holds one JPEG per sampled frame, at most 1920 pixels on the longer side. Search does not need the videos.
- The checker runs on the CPU if less than 6 GB of GPU memory is free.
- **If the checker cannot be loaded,** search prints a warning and returns the top-ranked frame of every query, unchecked. Nothing is `NOT_FOUND` then, which is the same as the Stage 2 system.

## Limits

- **The checker costs correct answers,** mostly for small objects and for requests about order in time.
- **The threshold is tight.** It lies in a gap of 0.025. Q12, a wrong frame, misses it by 0.0001, and S01, a real match, by 0.003.
- **CPU and GPU can disagree near the threshold.** Their scores differ by up to 0.034. Of the 20 supplied queries, only Q12 changed: `NOT_FOUND` on the GPU, and a wrong frame, V3 54.5, on the CPU. The tables show GPU results. The other groups were not run on the CPU.
- It accepts some wrong frames: Q10, Q13, T03, T04, T08 and S06.
- It can only pick from three frames. If the search ranks the right frame lower, the best result is `NOT_FOUND`.
- The groups are small, and all requests come from the same four videos. The threshold fits only this model, question and image size.
- C14, a person talking on a phone in the gym, is unclear and was left out.
- I confirmed the first-ranked calibration frames by eye. The agent judged most of the lower-ranked ones, before any checker score. For S01–S16 I supplied the labels and the agent found the time ranges. I then confirmed the returned S frames by eye.
- Absence was judged from sampled frames, one to six seconds apart. A very short event could have been missed.

## Reproduce

```powershell
python main.py index --videos videos --out index
python main.py search --index index --queries submission/stage3/queries.json --out answers.json
python -m unittest discover -s tests -v
```

The three inputs were compared with [stage3_input_trial.py](../../scripts/stage3_input_trial.py) at commit `238cb06`. The unchanged Stage 2 system is the tag `stage-2`, the score cutoff is commit `4be1a21`, and the first checker version is `7f08c30`.

| Folder or file | Content |
| --- | --- |
| [final-test/](final-test/) | S01–S16: requests, labels, answers and comparison |
| [test/](test/) | T01–T10: the same files |
| [with-checker/](with-checker/) | Q01–Q20: answers, the checker's scores, timings and comparison |
| [calibration/](calibration/) | The 40 requests with labels, and [the scores of the three inputs](calibration/input-scores.json) |
| [first-checker/](first-checker/) | Q01–Q20 with the first version. The other groups have a folder with the same name |
| [baseline/](baseline/), [with-cutoff/](with-cutoff/) | Answers of the Stage 2 system and of the score cutoff |
| [trial/](trial/) | Raw scores of the first checker trial |
| [review.json](review.json) | My labels for Q14–Q20. Q01–Q13 use the [Stage 2 labels](../stage2/review.json) |

`four-systems.json` in each folder holds the judgment for every request. Contact sheets: [baseline](baseline/contact-sheet.jpg), [Q01–Q20](with-checker/contact-sheet.jpg), [T01–T10](test/contact-sheet.jpg) and [S01–S16](final-test/contact-sheet.jpg).

## Agent log

**Instruction 1:** test three signals from the ranking model on the calibration set only. **Decision:** keep the raw score with a cutoff of 0.1085. It then rejected none of the four near-matches.

**Instruction 2:** try a small local vision model as a checker, and stop if it misses the limits. **Decision:** it passed, so I had it built in, with frames stored in the index and a memory limit of 8 GB.

**Instruction 3:** one last round to balance finding and rejecting, with three inputs and a new threshold rule, then score S01–S16 once. **Decision:** use the sharper close-up at 0.8797, and stop tuning.

**My checks:** I confirmed the calibration and test labels and the S frames by eye. I corrected T03 from a newspaper to a magazine, marked C14 and Q10 at 31.0 s unclear, and marked T08 at 7.5 s wrong. The agent had left T08 open.

**The agent's checks:**
- Git history shows the order: S01–S16 with labels in `c38e2ab`, the rule in `238cb06`, the chosen settings in `d4ff9e9`, and the only scores for S01–S16 in `16c7105`. The search code has not changed since `c81bc13`, the commit before those scores.
- `main.py search` gave the same 40 calibration answers and scores as the comparison script.
- A clean copy with a fresh install, on the CPU build of PyTorch, ran both required commands. Search ran with the videos moved away. The large weights were copied in to save a second 5.8 GB download.
- With the network blocked and no checker weights, search warned, returned the 20 baseline frames and ended normally.
- The new tests fail when the threshold is ignored, when more than three frames are checked, or when the fallback is removed. The Q12 footage test from Stage 2 is still an expected failure.

Dataset attribution is in [CREDIT.txt](CREDIT.txt).
