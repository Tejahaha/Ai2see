# Stage 4 architecture

The CLI accepts an array of requests and returns one answer per request in input order. `FOUND` contains the request ID, source video ID, playback timestamp and ranking score. `NOT_FOUND` contains the ID and status. Progress, probabilities and event-order decisions go to optional diagnostic files.

| Boundary | Input | Output |
| --- | --- | --- |
| Ingestion | Video path and sample rate | Timestamped RGB frames on the playback timeline |
| Index | One completely decoded video at a time, image crops and a pinned encoder | Validated frame metadata, JPEGs and normalized view vectors |
| Request parser | Natural-language request | Main event, ordered conditions, subject and location references, optional movement direction |
| Ranker | Text vector and frame-view vectors | Candidate moments, per-view rank and proposed intervals restricted to a video |
| Evidence reader | Moment, view and target size, or a sequence of frame IDs | Full frame and close-up, or ordered RGB frames and optional estimated positions |
| Checker | A typed question and its evidence images | First-token yes/no probability and image-token counts |
| Temporal verifier | Checked main event and corroborated conditions | Order outcome, confirmed evidence and a timestamp within the main event |
| Answer assembly | Request ID and selected moment | One public answer plus separate diagnostics |

The index samples presentation timestamps, embeds the center crop and overlapping tiles, and keeps the source JPEG. Loading the index validates JPEG bounds, model identifiers and vector shapes. Both profiles read version 4 of the index at the pinned SigLIP2 revision. The optional `index --cache-dir` reuses per-video intermediates keyed by absolute source path, file size, modification time, encoder revision and build settings. If decoding fails midway, Stage 4 discards that video's rows, tiles and JPEGs.

Ordinary requests use the highest-ranked five moments and the Stage 3 thresholds of 0.8940 for the first look and 0.9402 for the second. An ordered request ranks the main event first. For each condition, the ranker scans the entire candidate video for embedding peaks and associated intervals. The checker verifies the supporting evidence. Movement checks use three ordered frames. When a direction is explicit, positions from a moving region must progress along the requested axis in fixed frame coordinates.

The temporal verifier compares confirmed intervals within the same video in code. A disappearance condition checks for both presence and subsequent absence. A shared-subject clause checks that the same subject satisfies both descriptions. The returned timestamp is the confirmed main-event frame. Diagnostics report `order correct`, `order wrong` or `condition not found` for an ordered request.

The Stage 4 runner records elapsed time, CUDA high-water marks and process working-set peaks at each boundary. It retries a CUDA out-of-memory step once on CPU. If the checker cannot load, search emits a warning and returns top-ranked frames unchecked. On a per-query failure it keeps an already-passing answer if available, rejects after a completed first look or returns the top-ranked frame unchecked if the first look was interrupted. `stage3` exposes the pinned earlier fallback through the same CLI.

The image-feature reuse switch can retain the full-frame visual features between close-ups of the same moment within a query. Each close-up still has its own features and the checker receives both images at the configured sizes. The cache is scoped to a loaded index and checker revision, validates the frame size and image grid, and is cleared between queries.
