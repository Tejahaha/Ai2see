# Stage 4 architecture

The commands take a folder of videos and a list of requests, and return one answer per request in input order. `FOUND` has the request ID, video ID, playback time and ranking score. `NOT_FOUND` has the ID and status. Probabilities and event-order decisions go to optional diagnostic files.

## Modules

| Module | Input | Output |
| --- | --- | --- |
| `frames.py` | A video and a sample rate | Upright frames with playback times |
| `indexing.py`, `clip.py` | Frames and two pinned image encoders | View vectors, frame vectors and a JPEG per frame |
| `retrieval.py` | An index folder | A validated index |
| `requests.py` | The text of a request | Main event, conditions, subject, place, direction |
| `ranking.py` | Text vector and frame vectors | Candidate moments and intervals |
| `evidence.py` | A moment | Full frame and close-up, ordered frames, moving regions |
| `checker.py`, `verification.py` | A question and images | A yes probability, or the box of an object |
| `temporal.py` | A parsed request and candidates | Confirmed events in the right order |
| `relations.py` | Two object boxes | Whether one is in front of the other |
| `appearance.py` | Candidates that failed | A moment whose clothing is confirmed in another frame |
| `search.py` | An index and requests | Answers and diagnostics |

## Index

Two frames per second are sampled by playback time. SigLIP2 encodes a center square and overlapping tiles, seven views for a 1920 × 1080 frame. PE-Core-L encodes only two large squares, one at each end of the frame, which keeps CPU indexing under 10 minutes for the four clips. Each frame is also kept as a JPEG, at most 1920 pixels on the longer side.

The index records both models and their revisions. Loading refuses a mismatch. An index without the PE-Core-L vectors still works, with SigLIP2 only. A video that fails partway is left out completely.

## Ordinary request

1. SigLIP2 picks the best five moments, at least 2 s apart within a video.
2. First look: the checker sees the full frame and one close-up. The best moment at 0.8940 or more is returned.
3. If none passes, PE-Core-L adds up to three moments, which get the same first look.
4. If still none passes, every moment gets two more close-ups with a pass mark of 0.9402.
5. If still none passes, and the request names clothing and an action, both are looked for in separate frames. Code follows the moving person from one frame to the other. Losing them means no match.
6. Otherwise the answer is `NOT_FOUND`.

## Request with "in front of"

A yes/no question is unreliable here: reversed requests scored 0.91 to 0.99. The checker instead returns a box for each object. Code requires that the boxes overlap by at least half the width of the narrower one, and that the nearer object reaches lower. It tries at most eight frames, first the passing ones and then those up to 3 s around them.

## Request with event order

1. The main event is ranked and confirmed first. A still event needs 0.88. A movement is checked on three ordered frames and needs 0.86. If the request names a direction, a moving region must shift that way.
2. For each condition, the whole of the same video is searched for up to four places.
3. "Gone" and "not yet visible" need the checker to say no, below 0.5.
4. If a condition is about the same person, a separate question compares both frames.
5. Code compares the times. The answer is the time of the main event.
6. If no main event was confirmed but the condition was, the checker sees the condition and a likely later frame together, with a pass mark of 0.86.

Diagnostics say `order correct`, `order wrong` or `condition not found`.

## Reused image features

Within one request, the features of a full frame are kept and used again when another close-up of that frame is checked. Each close-up is still computed. The store is tied to the index and checker revision, checks the image size, and is emptied after every request. `--no-improvement` turns it off.

## When something fails

- If GPU memory runs out, that step runs again on the CPU.
- If the checker cannot load, search warns and returns the top-ranked frame unchecked.
- If one request fails, the others continue. An answer that already passed is kept.
- `--profile stage3` runs the previous version.
