# Stage 3 · When should search return nothing?

Search still ranks frames as in Stage 2. A small vision model, the checker, now looks at the top three and answers yes or no. Search returns the best-ranked frame that passes, or `NOT_FOUND` if none does.

**It rejects most false requests, but it also rejects some real matches.** It rejects all four absent requests in Q14–Q20 and four of the five new near-matches. In Q01–Q13 it turns three correct answers into `NOT_FOUND`.

## Results

Each group is separate, because the groups are not equally independent.

| Group | System | Right frame | Wrong frame | Evidence exists, but `NOT_FOUND` | False request accepted |
| --- | --- | ---: | ---: | ---: | ---: |
| **T01–T10**, new and scored once | Always `FOUND` | 2, and 3 to check | 0 | 0 | 5 of 5 |
| 5 present, 5 near-matches | Score cutoff | 1, and 3 to check | 0 | 1 | 5 of 5 |
| | **Checker** | 3, and 1 to check | 0 | 1 | **1 of 5** |
| **Q14–Q20**, already seen | Always `FOUND` | 2 | 1 | 0 | 4 of 4 |
| 3 present, 4 absent | Score cutoff | 2 | 1 | 0 | 4 of 4 |
| | **Checker** | 2 | 0 | 1 | **0 of 4** |
| **Q01–Q13**, already seen | Always `FOUND` | 8, and 1 borderline | 4 | 0 | None to reject |
| All present | Score cutoff | 8, and 1 borderline | 4 | 0 | None to reject |
| | **Checker** | **5**, and 1 borderline | 2, and 1 to check | **4** | None to reject |
| **Calibration**, used to choose the threshold | Always `FOUND` | 10 | 3 | 0 | 14 of 14 |
| 13 present, 14 absent, 1 unclear | Score cutoff | 10 | 2 | 1 | 10 of 14 |
| | **Checker** | 9 | 0 | 4 | **0 of 14** |

**Q14–Q20 are not an independent test of the checker.** I had already seen the cutoff fail on them, and that failure is why I tried a checker. T01–T10 are the only requests that were unseen when the wording and threshold were fixed. Q01–Q13 were not used for tuning, but their Stage 2 results were known.

"To check" means that I have not judged that frame yet. They are Q10 at V3 31.0, T08 at V3 7.5, and the frames ranked first for T03 (V1 44.0) and T06 (V2 15.5).

## Evidence exists, but the answer is NOT_FOUND

| Request | Frame ranked first | What was lost |
| --- | --- | --- |
| Q05, pedestrian after the bus and bicycle are gone | Right | **A correct answer** |
| Q06, camouflage backpack on a black bench | Right | **A correct answer** |
| Q07, small red fire hydrant | Right | **A correct answer** |
| C07, wire magazine rack | Right | **A correct answer** |
| T06, silver sedan beside a dark gray coupe | To check. The agent reads it as right | Probably a correct answer |
| Q11, Q19, C05, C08, C11 | Wrong | Nothing. The search had the wrong frame |

Two likely reasons, which I did not test:
- Q05 asks about something that happened earlier. One frame cannot show that the bus is gone.
- Q06, Q07 and C07 are about small or dark objects, and the checker gave them middling scores.

The checker also accepts wrong frames: Q12 and Q13 are still wrong, and T04 is a false match. T04 asks for a man in a gray sweatshirt sitting behind the table. He is standing, and a woman is sitting.

## The rule and how it was chosen

- **Model:** [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/tree/89644892e4d85e24eaac8bacfd4f463576704203) at a pinned revision, in half precision.
- **Input:** the whole frame and the view that matched best, both from the index.
- **Question:** "Is every object, color, action and place in this request clearly visible? Answer yes or no."
- **Score:** P(yes) / (P(yes) + P(no)) for the first word of the reply. A frame passes at **0.8982** or more.

I chose the threshold on 28 separate calibration requests. The method was fixed before scoring: lose at most one genuine match, then reject as many false requests as possible, and place the threshold midway between the two neighboring scores. I would continue only if it rejected at least 9 of 14 false requests and lost at most 1 of 10 genuine matches.

| Calibration run | Frames checked | False requests rejected | Genuine matches lost | Threshold |
| --- | ---: | ---: | ---: | ---: |
| Trial, frames read from the videos | 5 | 14 of 14 | 1 of 10 | 0.9411 |
| Trial, a stricter question | 5 | 13 of 14 | 1 of 10 | 0.9742 |
| **Final code, frames read from the index** | 3 | 14 of 14 | 1 of 10 | **0.8982** |

**The old score cutoff is gone.** My first rule returned `NOT_FOUND` below a score of 0.1085. It rejected 4 of 14 false calibration requests and none of the four in Q14–Q20. The checker rejects everything that the cutoff rejected in calibration, so I removed it before scoring T01–T10. It would also have lost T01, a real match with a score of 0.087. Two other signals from the ranking model were no better, and [signals.json](calibration/signals.json) has the numbers.

## Cost

Measured on the test laptop, an RTX 5050 with 8 GB.

| | Stage 2 | Now, GPU | Now, CPU |
| --- | ---: | ---: | ---: |
| Search, first frame passes | 5 ms | 0.7 s | about 7 s |
| Search, `NOT_FOUND` after three frames | 5 ms | 2.0 to 2.6 s | 20 to 24 s |
| Loading the checker, once per run | None | 6 s | 5 s |
| Peak GPU memory of the checker | None | 5.0 GB | None |
| Peak RAM during search | Not measured | 6.2 GB | 5.6 GB |
| Indexing the four clips | 43 s | 56 s | 96 s |
| Index size | 10.4 MB | 99.5 MB | 99.5 MB |
| Download, once | 1.5 GB | 5.8 GB | 5.8 GB |

- The 20 queries took 30 s on the GPU and 5.0 minutes on the CPU, without loading.
- The index grew because it now holds one JPEG per sampled frame, at most 1280 pixels on the longer side. Search does not need the videos.
- The first version of the checker took 2.4 s per frame and reserved 13.5 GB over a full run. Smaller images and freeing the memory after each frame fixed both.
- Q05 to Q07 took 23 to 28 s on the CPU because tests were running at the same time.
- The checker runs on the CPU if less than 6 GB of GPU memory is free.

## Limits

- **The checker costs correct answers.** On Q01–Q20 the right frames fall from 10 to 7, while the accepted false requests fall from 4 to 0.
- The groups are small, and all requests come from the same four videos. The threshold fits only this model, question and image size.
- It can only pick from three frames. If the search ranks the right frame lower, the best result is `NOT_FOUND`.
- GPU and CPU gave the same 20 answers, but the checker's score differed by up to 0.08. A request close to the threshold could get a different answer on another machine.
- C14, a person talking on a phone in the gym, is unclear and was left out. No phone is visible, and he may be drinking.
- I confirmed the first-ranked calibration frames by eye, and the two lower-ranked frames that the checker returned, C04 and C06. The agent judged the other lower-ranked frames, before any checker score.
- Absence was judged from one frame per second in V2, V3 and V4, and one every 6 seconds in V1. A very short event could have been missed.

## Reproduce

```powershell
python main.py index --videos videos --out index
python main.py search --index index --queries submission/stage3/queries.json --out answers.json
python scripts/stage3_checker_evaluate.py calibrate --index index --queries submission/stage3/calibration/queries.json --review submission/stage3/calibration/review.json --out checker-scores.json
python -m unittest discover -s tests -v
```

The unchanged Stage 2 system is the tag `stage-2`. The version with the score cutoff is commit `4be1a21`.

| File | Content |
| --- | --- |
| [with-checker/answers.json](with-checker/answers.json), [top-matches.json](with-checker/top-matches.json) | Answers for the 20 queries, and the checker's score for each frame |
| [with-checker/three-systems.json](with-checker/three-systems.json) | The three systems on Q01–Q13 and Q14–Q20 |
| [test/](test/) | T01–T10: requests, labels, accepted time ranges, answers and comparison |
| [calibration/checker-scores.json](calibration/checker-scores.json) | The final calibration run and the chosen threshold |
| [calibration/review.json](calibration/review.json), [labels.json](calibration/labels.json) | Judgments of the checked frames, and my labels |
| [trial/](trial/) | Raw scores of the trial |
| [baseline/](baseline/), [with-cutoff/](with-cutoff/) | Answers of the Stage 2 system and of the first rule |
| [review.json](review.json) | My labels for Q14–Q20. Q01–Q13 use the [Stage 2 labels](../stage2/review.json) |

Contact sheets: [baseline](baseline/contact-sheet.jpg), [checker](with-checker/contact-sheet.jpg) and [T01–T10](test/contact-sheet.jpg).

## Agent log

**Instruction 1:** test three signals from the ranking model on the calibration set only. **Decision:** keep the raw score with a cutoff of 0.1085. It then rejected none of the four near-matches.

**Instruction 2:** try a small local vision model as a checker, with at most two questions, and stop if it misses the limits. **Decision:** it passed, so I had it built in.

**Instruction 3:** store the frames, make the checker fit in 8 GB, calibrate again with the same rule, then score T01–T10 once. **Decision:** the threshold became 0.8982, and nothing changed after T01–T10.

**My checks:** I confirmed every calibration and test label by eye. The agent had marked C14 correct, and I changed it to unclear. The agent had proposed T03 as a newspaper, and I corrected it to a magazine.

**The agent's checks:**
- Git history shows the order: rule in `7de90b9`, threshold in `47f8ad3`, accepted time ranges for T01–T10 in `5b97b4c`, and their only scores in `a446000`. The search code did not change between `7f08c30` and that run.
- The ranking is unchanged. The first-ranked frame and score of all 20 queries and 28 calibration requests match the earlier version.
- `main.py search` gave the same 28 calibration answers as the calibration script.
- A clean copy with a fresh install, on the CPU build of PyTorch, ran both required commands. Search ran with the videos moved away. The large weights were copied in to save a second 5.8 GB download, and the checker's small files were downloaded.
- Search also ran with the network blocked, once the weights were there.
- The new tests fail when the threshold is ignored or when more than three frames are checked. The Q12 footage test from Stage 2 is still an expected failure.

Dataset attribution is in [CREDIT.txt](CREDIT.txt).
