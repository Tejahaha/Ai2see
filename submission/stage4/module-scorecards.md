# Stage 3 reproduction and module scorecards

The replay reproduced 20/20 answer objects. The maximum absolute difference was 0 across 100 ranking scores and 0 across 200 checker scores.

The separate Stage 3 replay covered 20 queries. Its median query time was 11.33 s and its p95 was 18.09 s. The checker reserved up to 5.49 GB on GPU.

## First failure in the four misses

| Request | Evidence time | First failure | Peak checker score | Footage |
| --- | --- | --- | ---: | --- |
| Q05 | V2 49.5 s | request and ordering | 0.2266 | The pedestrian moves left from 49.5 s to 52.5 s. The foreground bus passes at 19.0 s and the cyclist at 34.5 s. |
| Q11 | V4 30.0 s | ranking | 0.1578 | The person bends over the black bag beside the table. All five ranked frames are in the waiting room. |
| Q12 | V3 44.0 s | ranking | 0.9399 | The light-blue person leans over the drinks table. At the top-ranked 53.0 s they are standing by it. |
| Q19 | V4 51.0 s | first and second checker passes | 0.8520 | At the snack table, the dark-clothed customer reaches across the table. The matching frame is fourth in the ranked list. |

## Supplying corrected output one module at a time

Counts for ranking and image preparation cover the specific substitutions below. The checker-verdict row uses reviewed footage labels.

| Module | Correct of 20 | What the comparison establishes |
| --- | ---: | --- |
| ingestion | 16 | Every audited evidence time decodes. |
| index | 16 | All four annotated evidence frames are sampled. |
| request and ordering | Unmeasured | A parsed request cannot supply event history to the legacy single-frame checker. |
| ranking | 16 | Supply an independently identified correct moment among the five candidates. Keep the original crop policy and checker thresholds. |
| image preparation | 16 | Pair the original full frame with a manually placed close-up. Q05 still needs earlier evidence, regardless of how well the pedestrian is framed. |
| verification | 18 | Replace checker decisions with footage verdicts on the ranked candidates. The Q05 verdict uses reviewed event history. |
| temporal comparison | Unmeasured | The legacy interface provides no intervals to compare. |
| answer assembly | 16 | The assembler follows the recorded passing thresholds and ties. |

The ranking probes produced these yes probabilities in crop order. Q11 at V4 27 s (0.6995, 0.7505, 0.7947), Q12 at V3 45.5 s (0.5583, 0.5277, 0.3984).

The image preparation probes produced these yes probabilities in crop order. Q05 at V2 49.5 s (0.2063), Q19 at V4 51 s (0.8905).

## Per-query scorecards

Stage 3 judged the submitted footage and used thresholds of 0.8940 for the first look and 0.9402 for the second. The highest-ranked frame comes from the embedding scores. The first correct rank uses the available footage judgments. The selected rank identifies the frame accepted by the checker. The second-look probability is the maximum over additional close-ups. A dash indicates a pass that did not run or a query that returned no frame. [Stage 3 judgments](../stage3/notes.md)

| Query | Reviewed outcome | Top ranked | First correct rank | Selected rank | First look | Second look | Replayed answer |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| Q01 | correct | V1 51 s | 1 | 2 | 0.9797 | — | V1 48.5 s |
| Q02 | correct | V2 16.5 s | 1 | 3 | 0.9815 | — | V2 19 s |
| Q03 | correct | V2 32.5 s | 1 | 1 | 0.9955 | — | V2 32.5 s |
| Q04 | correct | V1 28.5 s | 1 | 3 | 0.9726 | — | V1 38.5 s |
| Q05 | not found | V2 49.5 s | 1 | — | 0.1224 | 0.2266 | NOT_FOUND |
| Q06 | correct | V1 2 s | 1 | 5 | 0.7921 | 0.9874 | V1 46.5 s |
| Q07 | correct | V2 47 s | 1 | 1 | 0.4940 | 0.9762 | V2 47 s |
| Q08 | correct | V3 34 s | 1 | 2 | 0.9729 | — | V3 8.5 s |
| Q09 | correct | V4 12 s | 1 | 2 | 0.9755 | — | V4 52.5 s |
| Q10 | correct | V3 36 s | 3 | 3 | 0.9921 | — | V3 7.5 s |
| Q11 | not found | V1 0.5 s | — | — | 0.1123 | 0.1578 | NOT_FOUND |
| Q12 | not found | V3 53 s | — | — | 0.8796 | 0.9399 | NOT_FOUND |
| Q13 | correct | V4 39 s | 4 | 4 | 0.9762 | — | V4 10 s |
| Q14 | absent, not found | V3 35.5 s | — | — | 0.0002 | 0.0003 | NOT_FOUND |
| Q15 | correct | V1 40 s | 1 | 2 | 0.9563 | — | V1 43 s |
| Q16 | absent, not found | V2 19.5 s | — | — | 0.0067 | 0.0054 | NOT_FOUND |
| Q17 | correct | V1 6 s | 1 | 2 | 0.9229 | — | V1 0 s |
| Q18 | absent, not found | V4 8.5 s | — | — | 0.0117 | 0.0141 | NOT_FOUND |
| Q19 | not found | V4 28 s | 4 | — | 0.8520 | 0.8176 | NOT_FOUND |
| Q20 | absent, not found | V1 3 s | — | — | 0.0053 | 0.0039 | NOT_FOUND |

## Instrumented Stage 3 timing

The instrumented run processed 400 image inputs and 299,680 image tokens. Its maximum checker probability difference from the exact replay was 0. Times below cover all 20 queries. The checker pass totals include frame preparation and model work, so these rows overlap.

| Step | Total s |
| --- | ---: |
| Index load | 0.206 |
| Embedding model load | 6.005 |
| Checker model load | 5.639 |
| Text encoding | 0.213 |
| Ranking | 0.008 |
| Frame reading and preparation | 4.858 |
| Checker image input preparation | 7.214 |
| Vision features | 89.497 |
| First checker pass | 116.574 |
| Second checker pass | 109.381 |
