# Changelog

## Stage 4

- Added a default Stage 4 profile with event-order search and a `--profile stage3` compatibility path.
- Split search into typed request, ranking, evidence and verification boundaries with per-query diagnostics, timing and memory.
- Added complete-video decoding checks, additional container formats and optional reuse of compatible index intermediates.
- Added serial CUDA-to-CPU retry for memory failures and preserved verified answers when the checker fails partway through a request.
- Added public benchmark and development screening runners, a report generator and a private review workflow.
- Search reuses full-frame image features between checks of one request. Answers and scores stay the same. `--no-improvement` turns it off.
- "In front of" is now decided from the boxes of both objects. Q22 moves from V2 22.0 s to 21.0 s.
- A second ranking model, PE-Core-L-14-336, adds three moments when none of the first five passes. Finds Q11 and Q19. The first run downloads 2.7 GB more, 8.5 GB in total. Rebuild the index to use it. Older version 4 indexes still work without it.
- If the main event is unclear, search shows the checker the confirmed condition and a likely frame together. Finds Q23.
- If clothing is clear in one frame and the action in another, search follows the person between them. Finds Q12.
- Rotated phone videos are turned upright when indexed.
- Search now needs Python 3.12 or newer.
- Results: 24 of 24 supplied queries, against 16 of the first 20 in Stage 3. On 14 questions that were never used for tuning, both versions get 12.
- Known weakness: requests about clothing on the right person dropped from 8 to 6 of 10.
- Added a test that a checker that cannot load gives a warning and the best frame.

## Stage 3

- Search asks a small vision model, Qwen3-VL-2B, whether each of the top five moments shows the request. Moments of one video are at least 2 s apart. It returns the moment with the highest score if that is 0.8940 or more. If none is, it checks two more close-ups of each moment and needs 0.9402. Otherwise it returns `NOT_FOUND`.
- Chose the checker's images and thresholds on 40 separate calibration requests: 20 of 20 false requests rejected, 12 of 17 genuine matches kept.
- Results on the 20 supplied queries: 16 right, against 11 before. All four absent requests in Q14–Q20 are rejected. One correct answer, Q05, becomes `NOT_FOUND`. This final version was designed after seeing these 20 results and was not tested on new questions.
- Changed the verdict on Q03 from borderline to correct for every Stage 3 version. The submitted Stage 2 results stay as they are.
- Results on 16 extra requests, S01–S16: 14 right, against 7 before. An earlier version that checked three frames got 13 when they were still unseen.
- Checking five moments and returning the highest score instead of the first of three frames that passes ties on calibration and fixes Q10, Q13, T03 and S11. The extra close-ups also tie and fix Q06 and Q07. They run only when nothing passes, because they make a search about three times as long.
- If the checker cannot be loaded, search warns and returns the top-ranked frames unchecked. If it fails during a query, only that query is answered this way.
- It replaces a first rule, a score cutoff of 0.1085, which rejected none of the four absent requests in Q14–Q20.
- The index keeps a JPEG of each frame, at most 1920 pixels on the longer side, and grows from 10 to 184 MB for the four clips. Raised the index version. Rebuild any Stage 2 index.
- Search takes seconds per query instead of milliseconds: on the GPU, usually about 5 s for a match and 14 to 18 s for `NOT_FOUND`. GPU and CPU can give different answers near a threshold.
- Moments exactly 2 s apart are kept despite rounding, and an unusable checker result counts as no.
- The first search downloads another 4.3 GB, 5.8 GB in total. Both commands show progress on stderr.
- Renamed the search metrics from `warm_query_ms_*` to `query_ms_*`, because they now include the checker, and added the time of each query.
- Short notes for Stages 2 and 3 are in `notes.md`. The full notes moved to `details.md`.
- The contact sheet labels rejected queries, and new tests cover the rule without a video or model.

## Stage 2

- Ran the frozen Stage 1 code on all four videos and 13 queries before any change.
- Indexed each frame as a center square plus overlapping tiles, and ranked it by its best view.
- Replaced OpenAI CLIP ViT-B/32 with SigLIP2 ViT-B/32-256 and added `transformers` for its tokenizer.
- Raised the index version. Rebuild any Stage 1 index.
- Accuracy is about level with Stage 1: 8 of 13 correct for each, plus one borderline answer now. Q05 and Q08 are fixed, and Q10 is broken.
- Added a comparison script and a two-part test for the investigated miss, Q12, which is still a known failure.

## Stage 1

- Added timestamp-based MP4 sampling and a reusable CLIP frame index.
- Added collection-wide text search, a contact-sheet command, and timing reports.
- Added a reproducible crop-versus-pad comparison, a prompt ablation for the known Q05 failure, and repeated timing measurements.
