# Stage 2 · Search for details

The explanation and prediction below were written after the frozen baseline run and before any Stage 2 code change. The baseline results are in [before/](before/).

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
