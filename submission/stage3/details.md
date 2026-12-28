# Stage 3 · Details

The short version is in [notes.md](notes.md).

Search ranks frames as in Stage 2. A small vision model, the checker, then looks at the top five moments, at least 2 s apart within a video. Search returns the one the checker is most sure about. If none reaches the threshold, the checker looks at two more close-ups of each moment, with a higher threshold. If none reaches that, search returns `NOT_FOUND`. I added the checker because my first rule, a score cutoff, rejected 0 of the 4 near-matches in Q14–Q20.

**It rejects most false requests, but it also rejects some real matches.** On the 20 supplied queries, accepted false requests fall from 4 to 0, and right frames rise from 11 to 12. Together, 16 of 20 answers are right, against 11. On S01–S16 it finds 7 of 8 real requests, rejects 7 of 8 false ones and gets 6 of 8 pairs right.

**I designed the final version, F, after seeing these 20 results, and it was not tested on new questions.** S01–S16 were unseen only for the two earlier checker versions, which checked three frames. Scored once, both found 6 of 8 real requests, rejected 7 of 8 false ones and got 5 of 8 pairs right.

## Results

| Group | System | Right frame | Wrong frame | Evidence exists, but `NOT_FOUND` | False request accepted |
| --- | --- | ---: | ---: | ---: | ---: |
| **S01–S16** | Always `FOUND` | 7 | 1 | 0 | 8 of 8 |
| 8 present, 8 false | Score cutoff | 7 | 1 | 0 | 8 of 8 |
| | Checker, three frames, **unseen** | 6 | 0 | 2 | 1 of 8 |
| | **Checker, final** | 7 | 0 | 1 | **1 of 8** |
| **T01–T10**, already seen | Always `FOUND` | 3 | 2 | 0 | 5 of 5 |
| 5 present, 5 false | Score cutoff | 2 | 2 | 1 | 5 of 5 |
| | Checker, three frames | 2 | 2 | 1 | 1 of 5 |
| | **Checker, final** | 3 | 1 | 1 | **1 of 5** |
| **Q14–Q20**, already seen | Always `FOUND` | 2 | 1 | 0 | 4 of 4 |
| 3 present, 4 false | Score cutoff | 2 | 1 | 0 | 4 of 4 |
| | Checker, three frames | 2 | 0 | 1 | 0 of 4 |
| | **Checker, final** | 2 | 0 | 1 | **0 of 4** |
| **Q01–Q13**, already seen | Always `FOUND` | 9 | 4 | 0 | None to reject |
| All present | Score cutoff | 9 | 4 | 0 | None to reject |
| | Checker, three frames | 6 | 2 | 5 | None to reject |
| | **Checker, final** | **10** | 0 | **3** | None to reject |
| **Calibration**, used for tuning | Always `FOUND` | 15 | 4 | 0 | 20 of 20 |
| 19 present, 20 false, 1 unclear | Score cutoff | 13 | 2 | 4 | 15 of 20 |
| | Checker, three frames | 12 | 0 | 7 | 0 of 20 |
| | **Checker, final** | 12 | 0 | 7 | **0 of 20** |

In T01–T10, the final version finds T01, T03 and T10, returns a wrong frame for T08 and misses T06. It rejects T04, T05, T07 and T09, and accepts T02.

Q03 counts as correct in Stage 3 for every version, because all of them return V2 32.5. The submitted [Stage 2 results](../stage2/details.md) call the same frame borderline.

I had seen the results of every group before I chose the final version. No group except calibration was used to choose a threshold, but failures in Q01–Q20 and T01–T10 are the reason for the later rounds. S05, S07, S09 and S15 are close to earlier requests, so they are less independent than the others.

### S01–S16 by pair

The first request of each pair is present, and the second has one wrong detail. A pair counts only if both answers are right. **The final version gets 6 of 8 pairs right, the unseen run got 5, and always answering `FOUND` gets none.**

| Pair | Wrong detail | Present: three frames, unseen | Present: final | False, both versions | Pair: unseen | Pair: final |
| --- | --- | --- | --- | --- | --- | --- |
| S01, S02 | Green, not blue SUV | **Lost** | **Lost**, best scores 0.877 and 0.911 | Rejected | Wrong | Wrong |
| S03, S04 | Yellow, not blue shirt | V4 40.0 | V4 44.0 | Rejected | Right | **Right** |
| S05, S06 | Blue, not pink bench | V1 27.5 | V1 36.0 | **Accepted**, 0.918 | Wrong | Wrong |
| S07, S08 | Red, not gray lockers | V4 54.5 | V4 54.5 | Rejected | Right | **Right** |
| S09, S10 | Piano, not table | V3 10.5 | V3 8.0 | Rejected | Right | **Right** |
| S11, S12 | Lying, not standing | **Not found** | V4 26.5 | Rejected | Wrong | **Right** |
| S13, S14 | Parking lot, not gym | V3 35.5 | V3 25.5 | Rejected | Right | **Right** |
| S15, S16 | Two buses, not one | V2 15.5 | V2 18.0 | Rejected | Right | **Right** |

For S11, the three frames that the search ranked first show the man pointing or with his arms down. The right moment is among the five moments that the final version checks.

## Evidence exists, but the answer is NOT_FOUND

| Requests | Frame ranked first | What was lost |
| --- | --- | --- |
| Q05, T06, S01, C07, C30, C31, C33, C34 | Right | **A correct answer** |
| Q19 | Wrong | The right moment. It was checked, but scored too low |
| Q11, Q12, C05, C08 | Wrong | Nothing. No right frame was among the five |

Why the first two were lost:
- **Q05:** the request describes something that happened earlier. One frame cannot show that the bus is gone.
- **T06:** both cars were in the close-up. The checker was wrong.

Why the wrong ones stay wrong:
- **Q11 and Q12:** the right moment is not among the five that are checked. Among moments at least 2 s apart, it ranks 7th for Q12 and below 20th for Q11. For Q12, the checker also gave a wrong frame, V3 53.0, a higher score than the right moment.
- **Q19:** the right moment, V4 51.0, gets the highest score, but 0.852 is below both thresholds.

Small and distant objects are the weak spot. Of the six new calibration requests for them, the checker lost four.

## The rule and how it was chosen

- **Model:** [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/tree/89644892e4d85e24eaac8bacfd4f463576704203) at a pinned revision, in half precision.
- **Moments:** the best-ranked frame, then the next best one that is at least 2 s from every chosen frame of the same video, until there are five.
- **Input:** the whole frame at 1280 pixels, and one view, cut from the frame in full detail. Step 1 uses the view that matched best, and step 2 the next two.
- **Question:** "Is every object, color, action and place in this request clearly visible? Answer yes or no."
- **Score:** P(yes) / (P(yes) + P(no)) for the first word of the reply. Search returns the moment with the highest score if that is **0.8940** or more in step 1, or **0.9402** or more in step 2.

I tuned on 40 separate calibration requests. A match is genuine if a right frame is among those checked. Each threshold has the best average of genuine matches kept and false requests rejected, and the lower one wins a tie. For the first two rounds, the commits show that the rule was fixed before scoring. I also set the rule for the last trial beforehand, but its script was committed together with the results.

### Second round: which images?

This round still checked three frames and returned the best-ranked one that passed.

| Input | Threshold | Genuine kept | False rejected | Average | GPU time per frame |
| --- | ---: | ---: | ---: | ---: | ---: |
| First version: shrunken close-up, first threshold | 0.8982 | 11 of 17 | 20 of 20 | 82.4% | 0.7 s |
| (a) The same images | 0.8586 | 12 of 17 | 19 of 20 | 82.8% | 0.7 s |
| **(b) Close-up in full detail** | **0.8797** | 12 of 17 | 20 of 20 | **85.3%** | 1.0 s |
| (c) Left and right halves in full detail | 0.7623 | 12 of 17 | 17 of 20 | 77.8% | 3.1 s |

I had decided to use (c) only if it got at least two more requests right than the others, because it is slower. It got fewer.

**This round gave no real gain.** Input (b) gets one more calibration request right than the first version, and the same S pairs. T03 got worse: it returned a frame in which the magazine is closed. Each checked frame takes 1.0 s instead of 0.7 s, and the index grows from 100 to 184 MB. I kept (b) because the rule for choosing it was fixed beforehand.

### Last trial: more moments, more close-ups?

Both versions return the moment with the highest score. I had decided to use E only if it got at least two more calibration requests right than D, and D only if it was at least as good as the version before.

| Version | Threshold | Genuine kept | False rejected | Average | GPU time per search |
| --- | ---: | ---: | ---: | ---: | ---: |
| Before: three frames, first that passes | 0.8797 | 12 of 17 | 20 of 20 | 85.3% | Up to 5.0 s |
| **(D) Five moments** | **0.8940** | 12 of 17 | 20 of 20 | 85.3% | 4.7 to 9.2 s |
| (E) Five moments, three close-ups each | 0.9402 | 12 of 17 | 20 of 20 | 85.3% | 14.5 to 20.3 s |

**All three tie on calibration, so D is not a measured gain there.** On the groups I had already seen, D gains Q10, Q13, T03 and S11 and loses no right answer. It rejects T04 but accepts T02, a bus with blue stripes instead of red.

E also finds Q06 and Q07 and rejects S06, but it loses Q17. By my rule, D won, because E was no better on calibration. E also took about three times as long.

### Version F: more close-ups only when needed

F returns the answer of D. If D finds nothing, F returns the answer of E. Both thresholds stay the same. I set the conditions before F was scored: at least 15 of the 20 supplied queries right, all four false requests rejected, and calibration no worse than D.

| | D | **F, final** |
| --- | ---: | ---: |
| Supplied queries right | 14 of 20 | **16 of 20** |
| False requests rejected, Q14–Q20 | 4 of 4 | 4 of 4 |
| Calibration requests right | 32 of 37 | 32 of 37 |
| GPU time, `NOT_FOUND` | About 5 s | 13.7 to 17.7 s |

**F adds Q06 and Q07, and no other answer of the 86 changes.** For both, the best-matching view cut off the object. Another view shows the backpack on the bench, and another the hydrant. F keeps Q17, which E loses. **But I chose F because I had seen that D and E fail on different supplied queries, so 16 of 20 is not an independent result.** The comparison is in [combined.json](last-trial/combined.json).

**More moments added nothing.** With 10, 15 or 20 moments and one close-up each, no other supplied query becomes right. See [twenty-moments.json](last-trial/twenty-moments.json). The scores come from a one-off script that is not in this repository.

**Earlier rules.** My first rule returned `NOT_FOUND` below a ranking score of 0.1085. It rejected none of the four false requests in Q14–Q20, so I replaced it. Two other signals from the ranking model were only slightly better, by less than the margin I had set beforehand, as [signals.json](calibration/signals.json) shows. The first checker threshold, 0.8982, was chosen on 28 of the 40 requests with a stricter rule: lose at most one genuine match.

## Cost

**Search now takes seconds per query, not milliseconds, and the models are a 5.8 GB download.** Measured on the test laptop, an RTX 5050 with 8 GB.

| | Stage 2 | Now, GPU | Now, CPU |
| --- | ---: | ---: | ---: |
| Search, found in step 1 | 5 ms | 4.3 to 9.1 s, median 4.7 s | 45.0 and 47.2 s |
| Search, found in step 2 | None | 13.5 and 17.4 s | 146 and 179 s |
| Search, `NOT_FOUND` | None | 13.7 to 17.7 s, median 15.7 s | 136 to 163 s |
| Loading the checker, once per run | None | 6 to 7 s | About 1 s |
| Peak GPU memory of the checker | None | 5.5 GB | None |
| Peak RAM during search | Not measured | 6.3 GB | 5.6 GB |
| Indexing the four clips | 43 s | 44 to 50 s | 91 to 101 s |
| Index size | 10.4 MB | 184 MB | 184 MB |
| Download, once | 1.5 GB | 5.8 GB | 5.8 GB |

- Step 1 checks 5 close-ups, and step 2 another 10. The first query of a run is the slowest, and times depend on the size of the close-ups.
- GPU times are for the 20 supplied queries. On the CPU I ran seven of them: Q06, Q07, Q08, Q12, Q14, Q17 and Q19. Most are close to a threshold, so they are not a typical sample. On both devices, 5 of these 7 are right, and Q12 and Q19 are missed. The GPU total for all queries is 16 of 20. There is no CPU total for all 20.
- The index holds one JPEG per sampled frame, at most 1920 pixels on the longer side. Search does not need the videos.
- The checker runs on the CPU if less than 6 GB of GPU memory is free.
- **If the checker cannot be loaded,** search prints a warning and returns the top-ranked frame of every query, unchecked. Nothing is `NOT_FOUND` then, which is the same as the Stage 2 system.
- **If the checker fails during a query,** for example because memory runs out, only that query gets its top-ranked frame, unchecked, with a warning that names it. The other queries are checked as usual.

## Limits

- **The checker costs correct answers,** mostly for small objects. Q05, which is about order in time, is lost too.
- **The thresholds are tight.** 0.8940 lies in a gap of 0.013 between C35, a false request at 0.887, and C32, a real match at 0.901. 0.9402 lies in a gap of 0.020. A wrong frame for Q12 scores 0.9399 and misses it by only 0.0003.
- **CPU and GPU can disagree near the threshold.** In the seven queries that ran on both, their scores differ by up to 0.08, but all seven answers are the same, and Q12 scores 0.9399 on both. The tables show GPU results. The other requests were not run on the CPU.
- It accepts some wrong frames: T02, T08 and S06.
- It can only pick from five moments. If the search ranks the right one lower, the best result is `NOT_FOUND`.
- The groups are small, and all requests come from the same four videos. The thresholds fit only this model, question and image size.
- C14, a person talking on a phone in the gym, is unclear and was left out.
- I confirmed the first-ranked calibration frames by eye. The agent judged most of the lower-ranked ones, before any checker score. For S01–S16 I supplied the labels and the agent found the time ranges. I then confirmed the frames returned by the three-frame version by eye.
- For the last trial, the agent judged 40 new calibration frames before it saw any score, and later the new answers for Q08, Q09 and T08. I have since judged all 20 supplied answers by eye, but I have not confirmed T08 and the calibration frames one by one.
- Absence was judged from sampled frames, one to six seconds apart. A very short event could have been missed.

## Reproduce

```powershell
python main.py index --videos videos --out index
python main.py search --index index --queries submission/stage3/queries.json --out answers.json
python -m unittest discover -s tests -v
```

The three inputs were compared with [stage3_input_trial.py](../../scripts/stage3_input_trial.py) at commit `238cb06`, and the last trial with [stage3_moment_trial.py](../../scripts/stage3_moment_trial.py). The unchanged Stage 2 system is the tag `stage-2`, the score cutoff is commit `4be1a21`, the first checker version is `7f08c30`, and the version that checked three frames is `c81bc13`.

| Folder or file | Content |
| --- | --- |
| [final-test/](final-test/) | S01–S16: requests, labels, answers and comparison |
| [test/](test/) | T01–T10: the same files |
| [with-checker/](with-checker/) | Q01–Q20: answers, the checker's scores, timings and comparison. The files ending in `-cpu` hold the seven CPU queries |
| [calibration/](calibration/) | The 40 requests with labels, and [the scores of the three inputs](calibration/input-scores.json) |
| [last-trial/](last-trial/) | Raw scores of versions D and E for all 86 requests, [the decision](last-trial/decision.json), [version F](last-trial/combined.json), and the test with 20 moments |
| [first-checker/](first-checker/), [second-checker/](second-checker/) | Q01–Q20 with the two earlier versions. The other groups have folders with the same names. The unseen S01–S16 run is in [final-test/second-checker/](final-test/second-checker/) |
| [baseline/](baseline/), [with-cutoff/](with-cutoff/) | Answers of the Stage 2 system and of the score cutoff |
| [trial/](trial/) | Raw scores of the first checker trial |
| [review-q01-q13.json](review-q01-q13.json), [review.json](review.json) | My labels for Q01–Q13 and Q14–Q20. The first file starts from the [Stage 2 labels](../stage2/review.json), with Q03 changed and frames added |

`five-systems.json` in each folder holds the judgment for every request. Contact sheets: [baseline](baseline/contact-sheet.jpg), [Q01–Q20](with-checker/contact-sheet.jpg), [T01–T10](test/contact-sheet.jpg) and [S01–S16](final-test/contact-sheet.jpg).

## Agent log

**Instruction 1:** test three signals from the ranking model on the calibration set only. **Decision:** keep the raw score with a cutoff of 0.1085. It then rejected none of the four near-matches.

**Instruction 2:** try a small local vision model as a checker, and stop if it misses the limits. **Decision:** it passed, so I had it built in, with frames stored in the index and a memory limit of 8 GB.

**Instruction 3:** one last round to balance finding and rejecting, with three inputs and a new threshold rule, then score S01–S16 once. **Decision:** use the sharper close-up at 0.8797.

**Instruction 4:** one last trial with five moments, and with three close-ups each. Change the search code only after the result. **Decision:** build in the five moments at 0.8940, because they tie on calibration.

**Instruction 5:** combine D and E without changing a threshold, judge the result on the saved scores first, and build it in only if it meets three conditions. **Decision:** it met them, so F is the final version.

**My checks:** I confirmed the calibration and test labels by eye, and the S frames that the three-frame version returned. I corrected T03 from a newspaper to a magazine, marked C14 and Q10 at 31.0 s unclear, and marked T08 at 7.5 s wrong. The agent had left T08 open. I changed Q03 at V2 32.5 from borderline to correct: the cyclist has a parked car on each side, and the question does not say that they must be close.

**The agent's checks:**
- Git history shows the order: S01–S16 with labels in `c38e2ab`, the rule in `238cb06`, the chosen settings in `d4ff9e9`, and the unseen scores for S01–S16 in `16c7105`. The five moments came later, in `d63714a`, and version F in `0639b40`.
- `main.py search` gave the same 86 answers and scores as F on the saved scores.
- With a simulated failure on one query, search warned, answered that query unchecked and checked the others.
- A review of the search code found that two moments exactly 2 s apart could be treated as closer, because of rounding. That is fixed, and no pair of frames in these clips was affected.
- A clean copy ran both required commands with all 20 queries on the GPU. A fresh install with the CPU build of PyTorch ran them with the seven queries above, with the videos moved away before the search. Both used commit `0639b40`, before the fallback for a single query was added. With the final code, the GPU gave the same 20 answers. The large weights were copied in to save a second 5.8 GB download.
- With the network blocked and no checker weights, search warned, returned the 20 baseline frames and ended normally.
- The new tests fail when a threshold, the second step, the 2 s gap, the number of moments, the choice of the highest score, a fallback or the handling of an unusable score is broken. The Q12 footage test from Stage 2 is still an expected failure.

Dataset attribution is in [CREDIT.txt](CREDIT.txt).
