# Stage 4 details

The short report is in [notes.md](notes.md). This file has the method, the trials and the commands.

## Measurement protocol

- Both switch states use the same commit, index, device, 24 requests in file order, image sizes and pass marks. Only feature reuse differs.
- **Cold start** is the time from starting the process to the first answer written to disk. It includes loading the models, but not downloading them.
- **Warm** is one process that answers all requests once as a warm-up and then three more times. Median and p95 are taken over all timed requests. For the GPU that is 72.
- Each time covers parsing, text encoding, ranking, reading images, feature extraction and checking. The GPU is synchronized at every reading.
- **What is cached:** the loaded index, the models and the file system cache stay warm. With reuse on, full-frame features are kept within one request and then dropped. No answer, score or feature is carried from one request or pass to the next.
- **CPU search was not measured.** It was planned for Q01, Q06, Q09, Q18 and Q22. At 02:56 on 29 December it was stopped before the first answer, because the laptop ran low on memory. The three models need roughly 8.5 GB and 6.4 GB was free. I did not repeat it, because swapping to disk would distort the times. The CPU index build had already finished: 436.9 s, plus 13.9 s to load the models.
- GPU memory is what PyTorch reserved. Host memory is the peak of the process.

Machine: AMD Ryzen 9 8940HX, about 15 GB of RAM, NVIDIA GeForce RTX 5050 Laptop with 8 GB, Windows 11, Python 3.13, PyTorch 2.10.0 with CUDA 12.8, Transformers 4.57.3.

All tables: [measurements.md](measurements.md). Raw files: [timings/](timings/).

## Why feature reuse

Before changing anything, the Stage 3 search was replayed with the new code. All 20 answers, 100 ranking scores and 200 checker scores were identical. Image features took 89.5 s of the 226 s spent checking. [Stage 3 scorecards](module-scorecards.md)

Four options were screened on three development requests:

| Option | GPU, s | CPU, s | Effect on the evidence |
| --- | ---: | ---: | --- |
| Nothing | 36.77 | 366.66 | |
| **Reuse full-frame features** | **33.24** | **271.69** | All 35 scores and all answers the same |
| Two checks per batch | 34.31 | 355.39 | Scores moved by up to 0.031 |
| Stop early at 0.99 | 38.27 | 351.04 | Saved no checks |
| Smaller full frame | 24.83 | 226.63 | One answer moved to another moment |

An unrelated GPU test overlapped one request, C07, in the CPU run without reuse. The other two are clean: C24, a false request, went from 154.0 to 118.9 s, and C12, an easy match, from 48.5 to 48.0 s. This was before PE-Core-L was added, so it shows the effect of the switch and not the speed of the final version.

## Accuracy changes, in order

Every change had to keep all correct supplied answers, reject Q14, Q16, Q18 and Q20 and all 17 false event-order requests, and not lower the development score. The supplied queries guided which problems I worked on.

| Commit | Change | Supplied, of 24 | Event order, of 27 | Development, of 65 |
| --- | --- | ---: | ---: | ---: |
| `fd0da30` | More ways to word event order | 19 | 23 | 53 |
| `69f4f3e` | "In front of" from object boxes | 20 | 23 | 53 |
| `da6e288` | Three candidates from PE-Core-L | 22 | 24 | 55 |
| `1c7df73` | Compare a likely frame with the condition | 23 | 24 | Not run |
| `01466d8` | Join clothing and action across frames | 24 | 24 | 55 |

- The message of `69f4f3e` says that request T08 is right. A late limit of eight frames had broken it. `da6e288` corrects this.
- After the last full run I limited the clothing rule to two action frames. I then reran the supplied and clothing requests and the four development requests it can affect, not the whole set. Results were the same.

### Choice of the second ranker

Counts are requests whose right moment is among the first five, on 21 located development and 13 supplied requests.

| Ranker | Development | Supplied | CPU indexing |
| --- | ---: | ---: | --- |
| SigLIP2, seven views | 15 | 11 | Base |
| PE-Core-B | 19 | 10 | Not measured |
| PE-Core-L, seven views | 19 | 13 | 17 to 31 minutes |
| PE-Core-L, two end squares | 18 | 11 | 7.3 minutes, with SigLIP2 |
| Two end squares averaged with SigLIP2 | 19 | 13 | 7.3 minutes |

The average looked best but lost Q06 and Q19 in the full run, so the two end squares only add candidates. I compared about 35 layouts and blends on few requests, so this choice may look better here than it is.

### Rejected ideas

| Idea | Result |
| --- | --- |
| Aim the close-up at the subject | Scores fell from 0.79–0.94 to 0.44–0.62 |
| Ask about each detail separately | Accepted a wrong frame for Q12, V3 at 53.0 s, and still missed Q23 |
| Show three frames in order for Q12 | Wrong frames got 0.91 to 0.99, the right ones under 0.5 |
| Ask whether two frames show the same person, for Q12 | Another person got 0.87, the right one 0.80 |
| Qwen3-VL-4B as checker | 8.89 GB alone and about 13.1 GB in total, over my 9 GB limit. Not scored |

## My labeled requests

| Set | Stage 3 | Now | What fails now |
| --- | ---: | ---: | --- |
| [Event order](event-order/requests.json), E01 to E27 | 17 | 24 of 27 | E16 wrong moment, E21 and E26 missed |
| [First six](event-order/first-six.json), D01 to D06 | 4 | 6 of 6 | |
| ["In front of"](positions/requests.json), P01 to P08 | 3 | 7 of 8 | P03 missed |
| [Posture](posture/requests.json), R01 to R10 | 7 | 7 of 10 | R02 false match, R05 and R09 missed |
| [Clothing](clothing/requests.json), W01 to W10 | 8 | 6 of 10 | W01, W02 and W06 false matches, W10 missed |
| Stage 3 development, C, S and T | 53 | 55 of 65 | T02 and S06 false matches, 8 missed |

I labeled the Stage 3 development requests. The agent wrote and labeled the others from the same four videos. All were used while building. Both versions ran on the same index.

Compared with Stage 3, 17 requests became right and 4 became wrong: E16, R02, W01 and W06. W01 and W06 are accepted on moments that PE-Core-L added. I did not finish testing the cause. I stopped a run that switches each change on and off before it had tried search without PE-Core-L. E16 and R02 return V4 at 39.0 s, where a standing person is accepted as sitting.

## 14 questions I never tuned for

[Questions and labels](extra-questions/requests.json) · [Answers of both versions](extra-questions/result.json)

An agent wrote 16 questions and the right time ranges before the last accuracy changes. I labeled them after the search code was final. L06 and L14 were unclear and are left out. L12 was reworded before scoring, because it pointed back to another question. Each version answered the 14 questions once, on the GPU, with the same index.

| | Stage 3 | Final |
| --- | ---: | ---: |
| True questions found, of 8 | 6 | 6 |
| False questions rejected, of 6 | 6 | 6 |
| **Total, of 14** | **12** | **12** |

- **L05** was missed by both. The final version confirms the bus but not the bicycle. See the first failure in [notes.md](notes.md).
- **L11** was missed by both. It asks for a light-blue person near the table before a dark figure crosses. The right frame, V3 at 42.5 s, got 0.436 in the final version and needed 0.88. The person is small and far away.
- **L12** is right, but does not test event order. The final version never confirmed the crossing itself, so it did not compare any times.

I changed nothing in the search code after this.

## Other videos

`scripts/stage4_compatibility.py` builds these from the public clips and runs the normal commands on them.

| Test | Result |
| --- | --- |
| Nine formats: MP4, MOV, AVI, MKV, WebM, M4V, MPEG, MPG, WMV | All indexed, 12 frames each |
| Names with spaces, accents, quotes and `#`, and uppercase `.MP4` | Indexed |
| One video cut off in the middle, one that is not a video | Skipped with a warning, the rest indexed |
| Ten-minute clip | 1200 frames, last one at 599.5 s |
| Portrait, 4K, uneven frame rate | Right size, 12 frames each, the matching request found the right clip |
| Portrait stored sideways with a rotation mark | Was indexed sideways. Fixed, and now identical to what ffmpeg shows |
| Five requests for things that are in no clip, such as a dog or a piano | All rejected |

The rotated clip ranked first for its request, but the checker gave it 0.90 in the second look against a pass mark of 0.94, so search returned `NOT_FOUND`. A simpler request for the same clip was found. The upright original scores about the same at that point (0.89 at V2 14.5 s), so this is the strict pass mark and not the rotation. I did not change it.

## Fresh clone

Commit `daee071` was cloned into a new folder and run with a new Python 3.13.0 environment, installed only from `requirements.txt` with the CUDA index. Only the videos and the model weights came from outside. It built its own index and returned all 24 answers with identical scores.

## Not tested

- Speed on a very long collection. The longest clip was 10 minutes.
- Any video that does not come from the four public clips.
- Linux, macOS and other GPUs.
- The speed of the final search on a CPU, and all 24 answers on a CPU.

## Reproduce

```powershell
python main.py index --videos videos --out artifacts/stage4/index --device cuda --metrics artifacts/stage4/benchmark/index.json
python scripts/stage4_benchmark.py --part gpu --index artifacts/stage4/index --out artifacts/stage4/benchmark
python scripts/stage4_benchmark.py --part cpu --timeout 7200 --index artifacts/stage4/index --out artifacts/stage4/benchmark  # Not completed
python scripts/stage4_report.py --raw submission/stage4/timings --screen submission/stage4/timings/screen --stage3 submission/stage4/timings/stage3-answers.json --out submission/stage4/measurements.md
python scripts/stage4_compatibility.py --videos videos --out artifacts/stage4/other-videos
```

Video credits: [Stage 3 credits](../stage3/CREDIT.txt)
