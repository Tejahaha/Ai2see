# Stage 4 · Repeated search and event order

**Search now answers requests that depend on event order. All 24 supplied queries have the answer I expect, against 16 of the first 20 in Stage 3. I have checked 18 of them myself. Six new or changed answers were read by the coding agent and still wait for my check: Q06, Q11, Q12, Q19, Q22 and Q23.**

The supplied queries guided these fixes, so 24 of 24 says little about new videos. My own labeled requests below are the better guide.

## Results

| Requests | Stage 3 | Now |
| --- | ---: | ---: |
| Supplied queries Q01 to Q20 | 16 of 20 | 20 of 20 |
| New supplied queries Q21 to Q24 | Not run | 4 of 4 |
| Event order | 17 of 27 | 24 of 27 |
| Of these, false requests rejected | 15 of 17 | 17 of 17 |
| Earlier development requests | 53 of 65 | 55 of 65 |
| "In front of" | 3 of 8 | 7 of 8 |
| Posture | 7 of 10 | 7 of 10 |
| Clothing on the right person | 8 of 10 | **6 of 10** |

I labeled the 65 development requests. The agent wrote and labeled the event-order requests and the last three rows from the footage. All were used while building, so they are not an unseen test. I prepared 16 more as a locked test, but did not label them in time. **The locked test was not scored.**

## What changed

1. **Event order.** The request is split into the main event and its conditions. Each is confirmed in its own frames of the same video, and code compares the times. The answer is the time of the main event.
2. **"In front of".** The checker finds both objects, and code compares their boxes. The nearer one must overlap the other and reach lower. This moved Q22 from 22.0 s to 21.0 s.
3. **Three more candidates.** A second ranking model, PE-Core-L, adds three moments when none of the first five passes. This found Q11 and Q19.
4. **Two frames instead of one.** For "upright again", the checker sees the earlier frame and the later one together (Q23). If clothing is clear in one frame and the action in another, code follows the person between them (Q12).

I never lowered a pass mark. **Clothing got worse:** the three extra candidates give the checker more chances to accept the wrong person. I found this after my deadline for accuracy work, so I report it instead of fixing it.

## The measured improvement: reuse image features

Turning images into features took about 40% of the checking time. A second look at a moment showed the checker the same full frame and computed its features again. Now those features are kept for the length of one request.

Same code, index, device, 24 queries and image sizes. Only the switch differs.

| GPU, RTX 5050 Laptop | Off | On |
| --- | ---: | ---: |
| Cold start to first answer | 39.6 s | 42.2 s |
| Warm median | 8.55 s | 8.29 s |
| Warm p95 | 30.8 s | **25.8 s** |
| Peak GPU memory | 6.64 GB | 6.77 GB |

**No answer changed, and all 233 checker scores are identical.** Requests that need a second look became 14 to 20% faster (Q06, Q07, Q12, Q14, Q16, Q18 and Q20). The other 17 never check the same frame twice, or only once, so they and the median barely change. The cold start is one reading per setting, so 2.6 s more is likely noise.

Warm means three full passes after one warm-up, each query timed on its own, with the GPU synchronized before every reading. That is 72 timed searches per setting on the GPU.

**CPU search was not benchmarked.** The run was stopped before its first answer because the laptop ran low on memory. The only CPU evidence is an earlier trial of the switch, before PE-Core-L was added: one false request went from 154 to 119 s, and one easy match stayed at 48 s.

**Index:** 480 frames, 188 MB. It takes 75.9 s on the GPU and 7.3 minutes on the CPU, plus 14 s to load the models. A first run downloads 8.5 GB of models.

**The trade-off:** reuse costs nothing in evidence quality. The accuracy changes do cost time. A false request now takes 18 to 25 s, against 14 to 18 s in Stage 3, because eight moments are checked instead of five.

## Two failures

- **V4, 39.0 s: standing accepted as sitting.** I asked for the woman in blue sitting behind the snack table before the man in gray walks away. She sits from 0 to 9.5 s. Search returned 39.0 s, where she stands behind the table. The chair is next to her, and the checker gave the frame 0.95. Order was right, posture was wrong. The checker judges the scene more than the pose.
- **V4, 26.5 s: the wrong person's clothes.** I asked for a woman in a blue shirt bending over a bag on the floor. The person bending wears black. The woman in blue stands on the other side of the table. The checker gave this 0.99, because both parts of the request are in the picture. Stage 3 made this mistake too. Two similar requests, W01 and W06, fail only now, on moments that PE-Core-L added. The next step would be to find one box for the person and check clothes and action inside it.

## Tried and rejected

- **A larger checker, Qwen3-VL-4B.** It is 8.9 GB alone, over my 9 GB limit for all models together. I never scored it.
- **PE-Core-L as the only ranker.** The best ranking in the trial, but 17 to 31 minutes of indexing on a CPU. The version I kept needs 7.3 minutes.
- **Averaging both rankers.** It lost Q06 and Q19.
- **Asking about each detail separately.** It accepted a wrong frame for Q12.

## Limits

- Without a GPU, search takes minutes for some requests and needs roughly 8.5 GB of free memory, estimated from the model sizes.
- Two frames per second can miss short actions.
- Requests with more than one condition or unusual wording are less tested.
- All evaluation videos are the same four clips. I also tested portrait, rotated, 4K and uneven frame rates, nine file formats, damaged files and a 10-minute clip. This found one bug: rotated phone videos were indexed sideways. It is fixed.

## Agent log

Claude Code did the earlier work, Codex started Stage 4 and Claude Code finished it.

- **Suggestion:** average the scores of both ranking models. In the trial it put the right moment in the top five for 19 of 21 development and 13 of 13 supplied requests.
- **Evidence:** the full run lost Q06 and moved Q19 to a wrong moment.
- **Decision:** changed. The second model now only adds candidates when the first five fail. This kept every correct answer and all 17 false event-order requests stayed rejected.

All answers: [answers.json](answers.json) · Tables: [measurements.md](measurements.md) · Method: [details.md](details.md), [architecture.md](architecture.md)
