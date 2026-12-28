# Stage 3 · When should search return nothing?
 
**Search can now say "not found". On 16 requests it had never seen, it got 13 right,
against 7 before. The price is speed, and a few real matches that it now rejects.**
 
## The problem
 
Search always returned its best guess. Asked for a yellow school bus, it returned the
white one and said `FOUND`.
 
## What I tried first
 
A score cutoff: say `NOT_FOUND` when the best score is low. It rejected **0 of the 4**
false requests in Q14 to Q20. They describe the right place with one wrong detail, so
they scored higher than the real matches. No cutoff could separate them.
 
## What I built instead
 
Search still ranks the frames. A small local vision model (Qwen3-VL-2B) then looks at
the top three and answers one question: is everything in this request clearly visible?
Search returns the best-ranked frame that passes. If none passes, it returns
`NOT_FOUND`.
 
A frame passes at a score of 0.8797. I chose that on 40 separate calibration requests,
as the best balance between keeping real matches and rejecting false ones. I fixed it
before running the unseen test.
 
## How it performed
 
| | Before | Now |
| --- | ---: | ---: |
| **Unseen requests, S01 to S16: correct** | 7 of 16 | **13 of 16** |
| False requests rejected | 0 of 8 | 7 of 8 |
| Real requests found | 7 of 8 | 6 of 8 |
| **Supplied queries, Q01 to Q20: correct** | 10 of 20 | **11 of 20** |
| False requests rejected | 0 of 4 | 4 of 4 |
| Real requests found | 10 of 16 | 7 of 16 |
| **Time per search** | 5 ms | 1 to 5 s on GPU, 8 to 43 s on CPU |
| Index size | 10 MB | 184 MB |
 
Q03 is borderline and is not counted as correct. I judged the results by eye.
 
## What it still gets wrong
 
- **It lost three correct answers.** Q06 and Q07 are small objects that the close-up
  missed. Q05 depends on what happened earlier, which one frame cannot show.
- **It only checks three frames.** If the right moment ranks lower, it cannot be found.
- **Close calls can flip** between GPU and CPU. This happened once in 20 queries (Q12).
 
## Conclusion
 
A similarity score tells you what looks alike, not whether every detail is true. The
checker fixes that for most wrong objects, colors and places. I would use it when a
false answer is worse than a slower one. The next step is a better close-up for small
objects.
 
## Agent log
 
- **Instruction:** choose the rule on calibration requests, commit it, then score the
  unseen test once.
- **Check:** the cutoff rejected none of the four near-matches.
- **Decision:** replace it with a checker, and stop tuning after one final round, which
  brought no real gain.
 
Full tables, calibration, costs and limits: [details.md](details.md) ·
[Q01 to Q20 results](with-checker/) · [baseline](baseline/) ·
[calibration](calibration/) · [unseen test](final-test/) · [credits](CREDIT.txt)
 
