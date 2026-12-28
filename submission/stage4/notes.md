# Stage 4 · Ordered video search

Stage 4 parses an ordered request into the main event and its conditions. It checks the events in the same video, compares their times and returns the frame of the main event. Movement checks use three ordered frames and compare position when the request specifies a direction. Ordinary requests use the Stage 3 verification thresholds.

The Stage 3 replay reproduced all 20 public answers, 100 ranking scores and 200 checker probabilities exactly. The original footage review found 16 correct answers, including all four absent requests. [Stage 3 scorecards](module-scorecards.md)

Stage 4's measured switch reuses the full-frame image features when the checker examines another close-up of that moment. In the three-request screen it kept the same answers and all 35 checker probabilities on both devices. The GPU screen took 33.24 s with reuse enabled and 36.77 s with it disabled.

## Two timestamped failures

- **Q05, V2 at 49.5–52.5 s.** The pedestrian walks left after the bus passes at 19.0 s and the cyclist passes at 34.5 s. Stage 3 ranked a frame at 49.5 s but returned `NOT_FOUND`. Its peak checker probability was 0.2266. The three events need separate evidence times.
- **Q12, V3 at 44.0 s.** The light-blue person leans over the drinks table. Stage 3's top candidate at 53.0 s shows the person standing beside it. The reaching frame never reached the checker, and a wrong frame peaked at 0.9399 against the second-look threshold of 0.9402. Lowering the threshold would risk accepting the wrong moment.

## Remaining weaknesses

- Short or partially occluded actions can fall between sampled frames or outside the five ranked moments.
- Movement and identity checks can fail when another person crosses the same part of the image.
- A condition may be present without enough evidence to confirm its timing. Ordered requests can require several checker calls and take longer than ordinary ones.

## AI log

Claude Code contributed to the earlier work. Codex implemented and checked Stage 4.

- **Instruction.** Compare checker changes with the same ranked frames, wording and pass thresholds.
- **Check.** Compare the replay with the saved answers and probabilities, then trace the four misses against the source footage.
- **Decision.** Select image-feature reuse because it preserved all screened scores and answers and reduced measured time on both devices. The 896-pixel full-frame trial changed the selected C12 frame on GPU.
