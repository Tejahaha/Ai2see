# Changelog

## Stage 3

- Search asks a small vision model, Qwen3-VL-2B, whether each of the top three frames shows the request. It returns the best-ranked frame that passes, or `NOT_FOUND`.
- Chose the checker's images and threshold on 40 separate calibration requests: 20 of 20 false requests rejected, 12 of 17 genuine matches kept.
- On 16 unseen requests, the checker rejects 7 of 8 false ones and finds 6 of 8 real ones. It rejects all four absent requests in Q14–Q20. In Q01–Q13, three correct answers become `NOT_FOUND`.
- If the checker cannot be loaded, search warns and returns the top-ranked frames unchecked.
- It replaces a first rule, a score cutoff of 0.1085, which rejected none of the four absent requests in Q14–Q20.
- The index keeps a JPEG of each frame, at most 1920 pixels on the longer side, and grows from 10 to 184 MB for the four clips. Raised the index version. Rebuild any Stage 2 index.
- The first search downloads another 4.3 GB. Both commands show progress on stderr.
- Renamed the search metrics from `warm_query_ms_*` to `query_ms_*`, because they now include the checker.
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
