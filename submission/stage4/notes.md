# Stage 4 · Event order and repeated search

**All 24 supplied queries now have the right answer. Stage 3 had 16 of the first 20. On 14 questions I never tuned for, both versions got 12.** I checked every new or changed supplied answer myself, with help from a second AI assistant.

The program takes a folder of silent videos and a plain-language request. It returns the video and time of one matching frame, or `NOT_FOUND`. New in Stage 4: requests about event order, about what stands in front of what, and about evidence that is spread over several frames.

## Results

| Requests | Stage 3 | Final |
| --- | ---: | ---: |
| Supplied queries | 16 of 20 | 24 of 24 |
| Development requests from Stage 3 | 53 of 65 | 55 of 65 |
| Event order | 17 of 27 | 24 of 27 |
| Clothing on the right person | 8 of 10 | **6 of 10** |
| **14 questions I never tuned for**, scored once at the end | **12 of 14** | **12 of 14** |

I labeled the development requests and the 14 questions. The coding agent wrote and labeled the event-order and clothing requests from the footage.

**The 14 questions show no gain from Stage 4.** Both versions reject all 6 false ones and miss the same 2 true ones. Those 2 are the only true ones about event order. So event order works better on requests I used while building, but this is not shown on new ones.

## What I tried first and what I built

| Problem | Tried first | Built |
| --- | --- | --- |
| **Event order** | One frame and the whole request. It cannot show "before" or "after". | Each event is confirmed in its own frames, and code compares the times. |
| **Position**, "in front of" | A yes or no question. Reversed requests got 0.91 to 0.99. | The checker finds both objects, and code compares their boxes (Q22). |
| **Ranking** | A second model, PE-Core-L, averaged with the first. It lost Q06 and Q19. | It adds three moments, only when the first five fail (Q11, Q19). |
| **Small details** | One question per detail. It accepted a wrong frame for Q12. | Two frames are compared. For Q23 the checker sees both. For Q12 code follows the person between them. |

I never lowered a pass mark.

## The one measured improvement

A second look at a moment showed the checker the same full frame again, and its image features were computed again. Now they are kept for the length of one request.

| RTX 5050 Laptop GPU | Baseline | Final |
| --- | ---: | ---: |
| Indexed frames | 480 | 480 |
| Index time, plus 13.9 s to load the models | 75.9 s | 75.9 s |
| Index size | 187.9 MB | 187.9 MB |
| Cold start to first answer | 39.6 s | 42.2 s |
| Warm median | 8.55 s | 8.29 s |
| Warm p95 | 30.7 s | **25.8 s** |

**No answer changed, and all 233 checker scores are identical.** Both runs used the same code, index, 24 queries and image sizes. Warm means three passes after one warm-up, 72 searches timed one by one, with the GPU synchronized. The models and the index stay loaded. No answer or feature is kept from one request to the next.

Only requests that need a second look gain, 14 to 20%. The median hardly moves. The cold start is one reading each, so the difference may be noise.

**CPU search was not measured.** The laptop did not have enough free memory.

## Costs

- **False requests are slower than in Stage 3:** 18 to 25 s, against 14 to 18 s, because eight moments are checked instead of five. Q12 takes 30 s. A match in the first look still takes 5 to 9 s.
- **Indexing** takes 76 s on the GPU, against 44 s, and 7.3 minutes on the CPU. A first run downloads 8.5 GB of models, against 5.8 GB.
- **Clothing is a known weakness.** It dropped from 8 to 6 of 10. I did not finish testing the cause.

## Limits

- **The supplied queries guided the fixes,** so 24 of 24 does not show how search will do on new videos. The 14 questions are new, but use the same four videos.
- **Q05 is right only for the foreground.** From about 47 s a similar bus is visible in the far background of V2. The bus is gone from the foreground, not from the whole picture.
- Two frames per second can miss short actions.

## Two failures

**1. V2, 19.5 s and 33.0 s: the bicycle was not confirmed.**

- **Request:** the bus while it overlaps the right side of the driveway, before a bicycle enters from the left. This is one of the 14 questions.
- **Returned:** `NOT_FOUND`. The right answer is the bus at 17 to 23 s.
- **Failed part:** checking the condition. The bus passed at 19.5 s with 0.930.
- **Evidence:** the bicycle got 0.377 at 33.0 s and needed 0.86. The rider is already in view at 30.5 s, so the checked frames, 32.5 to 33.5 s, show them crossing and not entering.
- **Possible fix:** for "enters", go back to the first frame that shows the object.

**2. V4, 32.5 s: the wrong person's clothes.**

- **Request:** a man in a gray sweatshirt bending over a bag on the floor. Nobody does this.
- **Returned:** `FOUND`, V4 at 32.5 s.
- **Failed part:** the checker. It gave 0.995.
- **Evidence:** the person bending over the bag wears black. The man in the gray sweatshirt stands next to them. Both parts of the request are in the picture, but not on one person.
- **Possible fix:** find one box for the person, then check clothes and action inside it.

## AI log

Claude Code did Stages 1 to 3. Codex started Stage 4 and Claude Code finished it. A second AI assistant helped me plan and review frames.

- **Instruction:** "Fix the cause, not the query: no query IDs, times, video names, or words copied from a query in the search code."
- **Check:** I compared the answers with the videos. For Q22 the bus at 22.0 s had already passed the lift, so I marked it wrong. Search now returns 21.0 s.
- **Suggestion I changed:** the plan returned `NOT_FOUND` whenever evidence could not be verified. If the checker cannot load, that would reject every request. Now search warns and returns its best frame. The test is `test_a_checker_that_cannot_load_warns_and_returns_the_best_frame` in [test_stage4.py](../../tests/test_stage4.py).

[Answers](answers.json) · [Measurements](measurements.md) · [Method and trials](details.md) · [Architecture](architecture.md)
