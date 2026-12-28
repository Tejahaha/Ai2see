# Changelog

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
