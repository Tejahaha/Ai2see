# Stage 2 · Search for details
 
**Search can now see small objects and the edges of the frame. Overall accuracy stayed
level at 8 of 13: it fixed two queries, broke one and left one borderline. Indexing
takes 1.75 times as long.**
 
## The problem
 
Stage 1 looked at one center crop, shrunk to 224 pixels. It never saw the sides of the
frame, and small objects almost disappeared.
 
## The miss I investigated
 
Q12 asks for a man in light blue reaching for drinks. Stage 1 found the right man at
the wrong time, 8.0 s. The best frame of the right moment, 43.0 to 46.5 s,
ranked 91st of 480.
 
**My prediction, before any code change:** the crop cuts off part of the table and
shrinks him to about 22 pixels, so zoomed-in tiles will move the right moment up.
 
## What I changed, one step at a time
 
1. **Tiles.** Each frame is now seven pictures: the center crop and six overlapping
   zoomed tiles. The model stayed the same.
2. **A newer model.** The same tiles, with SigLIP2 instead of CLIP.
 
## How it performed
 
| | Stage 1 | Tiles only | Tiles + SigLIP2 (final) |
| --- | ---: | ---: | ---: |
| **Correct, of 13** | 8 | 8 | **8, plus 1 borderline** |
| Rank of the right Q12 moment | 91st | 110th | **21st** |
| Indexing, four clips | 24.7 s | 39.5 s | 43.2 s |
| Index size | 1 MB | 7 MB | 10 MB |
| Search | 4 ms | 6 ms | 5 ms |
 
**My prediction was wrong for tiles alone.** A clear picture of the empty drinks table
scored higher than the man reaching. The new model moved the right moment up, but Q12
still fails.
 
## What got better and what got worse
 
- **Fixed:** Q08, by the tiles. Q05, by the new model.
- **Broken:** Q10. It finds the man in red, but no longer left of all the chairs.
- **Weaker:** Q03 is now borderline.
- **Still wrong:** Q11, Q12 and Q13.
- **Right by luck:** Q07. The hydrant is in the frame, but not in the view that won.
 
## Conclusion
 
Zooming in helps the system see things, not understand them. The remaining misses are
mostly about actions and positions, not size. I kept the final version because it
covers the whole frame and ranks the right Q12 moment higher. A gain on unseen videos
is not proven. The next step is a check that looks at what is happening in the frame.
 
## Test
 
One check confirms, without any video, that a single tile holds both the man and the
table. A second runs Q12 on the real V3 clip. It is marked as an expected failure,
because Q12 still misses.
 
## Agent log
 
- **Instruction:** run Stage 1 unchanged first, then make one change at a time.
- **Check:** the agent opened the winning Q12 tile and found an empty table.
- **Decision:** record the tiles result as a failed prediction, and test the model
  separately.
 
I judged the answers by eye on the 13 supplied queries, with no separate test set.
 
Full tables, my original prediction, measurements and limits: [details.md](details.md) ·
[final results](siglip2-with-tiles/) · [Stage 1 results](baseline/) ·
[tiles only](clip-with-tiles/) · [credits](CREDIT.txt)
 
