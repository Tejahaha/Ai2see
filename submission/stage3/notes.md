# Stage 3 · When should search return nothing?

**Search can now say "not found". It gets 16 of the 20 supplied queries right, against 11 before, and rejects all 4 false requests. It no longer returns a wrong moment for any of them. The price is speed.**

## At a glance

| Supplied queries, Q01 to Q20 | Before | Now |
| --- | ---: | ---: |
| **Correct answers** | 11 of 20 | **16 of 20** |
| Real requests found | 11 of 16 | 12 of 16 |
| False requests rejected | 0 of 4 | 4 of 4 |
| Wrong moments returned | 9 | 0 |
| Time per search, GPU | 5 ms | About 5 s if the first look finds it, 14 to 18 s if not |

I judged every result by eye. These are GPU results.

## The problem

Search always returned its best guess. Asked for a yellow school bus, it returned the white one and said `FOUND`.

## What I tried first

A score cutoff: say `NOT_FOUND` when the best score is low. It rejected **0 of the 4** false requests. They describe the right place with one wrong detail, so they scored higher than some real matches. No cutoff could separate them.

## What I built instead

1. **Search ranks the frames** and picks the best five moments, at least 2 s apart.
2. **A small local vision model checks them.** Qwen3-VL-2B sees the full frame and one close-up, and answers: is everything in this request clearly visible?
3. **If nothing passes, it looks again** with three close-ups, to catch small objects.
4. **If nothing passes again,** search returns `NOT_FOUND`.

The pass marks are 0.8940 for the first look and 0.9402 for the second. I chose them on separate calibration requests, not on the supplied queries.

## How each change helped

| Version | Correct | What changed |
| --- | ---: | --- |
| Always answer | 11 | Cannot say no |
| Check the top 3 frames | 12 | Rejects all 4 false requests, but loses Q05, Q06 and Q07 |
| Check the top 5 moments | 14 | Finds Q10 and Q13 |
| **Final: add a second look** | **16** | Finds Q06 and Q07 again |

## What it still gets wrong

All four are missed as `NOT_FOUND`, although the evidence is in the videos.

| Query | Why it fails |
| --- | --- |
| Q05, pedestrian after the bus and bicycle | Needs what happened earlier. One frame cannot show that. The old version found it. |
| Q11, person bending over a bag | The right moment is not among the five that are checked |
| Q12, person reaching for the drinks | The right moment is not among the five that are checked |
| Q19, exchange across the snack table | Right frame, but the checker is not sure enough |

## What it costs

| | Before | Now |
| --- | ---: | ---: |
| Time per search, CPU: first look finds it | 34 ms | 45 to 47 s (2 queries) |
| Time per search, CPU: second look needed | 34 ms | 136 to 179 s (5 queries) |
| Index size | 10 MB | 184 MB |
| One-time checker download | None | 4.3 GB more (5.8 GB in total on a first run) |
| Peak GPU memory of the checker | None | About 5.5 GB |

**The CPU figures cover only 7 of the 20 queries: Q06, Q07, Q08, Q12, Q14, Q17 and Q19.** I picked them because most are close to a pass mark, so they are not a typical sample. All seven answers are the same as on the GPU, and 5 of the 7 are right.

With less than 6 GB of free GPU memory, the checker runs on the CPU. If it cannot load, search prints a warning and returns its best guess unchecked.

## Take these with a pinch of salt

- **16 of 20 is not proof that it works on new videos.** I designed the second look after seeing these 20 results.
- **My only unseen test was on the top 3 version.** It got 13 of 16 right, against 7 before. I did not run a new unseen test on the final version.
- **Q12 is a close call.** A wrong frame scores 0.9399 against a pass mark of 0.9402. Result on a CPU: the same score, so also `NOT_FOUND`.
- **Q03 is a judgment call.** The cyclist has a parked car on each side, but not close. I first marked it borderline and now count it as correct, both before and after.

## Conclusion

A similarity score tells you what looks alike, not whether every detail is true. The checker catches most wrong objects, colors and places. It is still weak at short actions and event order. I would use it when a false answer is worse than a slow one.

**Next:** use timestamps for "before" and "after" questions, show the checker several frames for actions, and make it faster.

## Agent log

- **Instruction:** combine two tested versions without changing either pass mark.
- **Check:** I confirmed the two new answers, Q06 and Q07, by eye.
- **Decision:** use the slower second look only when the first look finds nothing.

## All 20 supplied queries

| ID | Request | Answer | Result |
| --- | --- | --- | --- |
| Q01 | Find the indoor waiting area with several rows of benches. | V1, 48.5 s | Correct |
| Q02 | Show a large white bus passing through the foreground of a parking lot. | V2, 19.0 s | Correct |
| Q03 | Find someone riding a bicycle between parked cars. | V2, 32.5 s | Correct |
| Q04 | Find a person seated on a pink or red bench near a window. | V1, 38.5 s | Correct |
| Q05 | Show a pedestrian walking left across the foreground after the bus and bicycle are gone. | Not found | **Missed** |
| Q06 | Find a camouflage-pattern backpack resting on a black bench. | V1, 46.5 s | Correct |
| Q07 | Show a small red fire hydrant on grass at the edge of a parking lot. | V2, 47.0 s | Correct |
| Q08 | Find the silver drink dispensers on a table near the gym bleachers. | V3, 8.5 s | Correct |
| Q09 | Find the orange snack packets on a folding table near lockers. | V4, 52.5 s | Correct |
| Q10 | Show a person in a red top standing on the wooden gym floor to the left of the entire block of chairs. | V3, 7.5 s | Correct |
| Q11 | Find a person in a black jacket, green shoes and a high bun bending over a bag on the floor. | Not found | **Missed** |
| Q12 | Find someone in light blue reaching toward the drinks on the table next to the gym bleachers. | Not found | **Missed** |
| Q13 | Find a person in a blue shirt getting up from the chair behind the snack table. | V4, 10.0 s | Correct |
| Q14 | Show a cyclist riding across the wooden floor of the gym. | Not found | Correct, false request |
| Q15 | Show the small freestanding sign on a slim black pole beside the pale wall in the waiting room. | V1, 43.0 s | Correct |
| Q16 | Find a bright yellow school bus driving past the parked cars. | Not found | Correct, false request |
| Q17 | Show a light-colored handbag on a black bench beside a seated person wearing a light top. | V1, 0.0 s | Correct |
| Q18 | Find a person in the locker-lined hallway wearing a bright yellow motorcycle helmet. | Not found | Correct, false request |
| Q19 | Show an exchange across the snack table as the customer in dark sunglasses reaches toward the seller. | Not found | **Missed** |
| Q20 | Find a red bicycle parked beside the pink bench in the waiting room. | Not found | Correct, false request |

Calibration, the unseen test, rejected versions and full timings: [details.md](details.md)
