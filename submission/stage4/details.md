# Stage 4 detailed report

## Reproduction and protocol

The Stage 3 GPU replay at the existing checkpoint reproduced all 20 public answer objects, 100 ranking scores and 200 checker probabilities exactly on the RTX 5050. Stage 3's footage review counted 16 correct answers, including all four absent requests. The separate 20-query replay had an 11.33 s median and an 18.09 s p95, with 5.49 GB peak GPU memory reserved by the checker. The audited first-failure locations, timing by stage, and tests of corrected inputs to individual modules are in [the module scorecards](module-scorecards.md).

The initial replay established the scorecards before development screening. An instrumented repeat later matched those checker scores and processed 400 image inputs and 299,680 image tokens. The first and second checker passes took 116.574 s and 109.381 s in total. Vision feature extraction accounted for 89.497 s within those passes. Text encoding and ranking took 0.213 s and 0.008 s across the 20 requests.

The checker screen uses C12, C07 and C24 from the previous calibration pool. The three cover an ordinary positive, a difficult present detail and an absent object. Each option starts from the same ranked moments, close-ups, question wording and thresholds. Batching groups two checker inputs. Early exit stops a pass after a score reaches 0.99. Feature reuse keeps the visual embeddings of the full frame for another close-up of that frame. The smaller-frame trial uses an 896-pixel long edge for the full frame and the original close-up. Score deviations are computed for checker inputs present in both the development baseline and trial. The screen counts submitted inputs before comparing speed, since early stopping can skip later checks.

A separate legacy GPU test overlapped part of C07 in the CPU-off screen. That total is a screening observation. The official CPU pair runs as a separate matched sample.

The selected switch reuses full-frame image features between close-ups of the same moment. It preserved all three answers and all 35 checker probabilities on each device. The three-query total fell from 36.77 s to 33.24 s on GPU and from 366.66 s to 271.69 s on CPU in the screen. Batching stayed under the 7 GB ceiling at 5.63 GB on GPU and changed a checker probability by as much as 0.03060 on GPU and 0.01642 on CPU. Early stopping performed all 35 checks on each device. The smaller full frame ran fastest on both devices and moved the selected C12 frame on GPU from V4 at 32.5 s to V4 at 47.5 s. Its maximum CPU checker score difference was 0.27485. [Development screening table](measurements.md#development-checker-screening)

The GPU comparison uses a common index and the requests in `submission/stage4/queries.json` in file order. Each switch state has a fresh process for the cold measurement and another loaded process for the warm measurements. The cold interval starts immediately before process launch and ends when the first answer is flushed to its JSONL journal. That measurement excludes weight downloads. Warm measurements include one complete 24-query warm-up followed by three complete timed passes. CUDA is synchronized at timing boundaries. The warm p95 is taken across the 72 timed query latencies for each switch state.

Warm query times include request parsing, text encoding, ranking, reading and resizing index images, checker input preparation, visual features, language-model verification and temporal work where needed. Filesystem cache, the loaded index, the tokenizer and model state can remain warm. The index partition cache is disabled for the timed build. The search clears request-local frame tracking and image-feature state between queries. GPU memory is PyTorch reserved memory and host memory is the process working-set high-water mark.

The CPU benchmark uses the same five requests in both switch states. Q01 and Q09 are ordinary matches, Q06 exercises extra close-ups, Q18 tests rejection and Q22 tests cross-frame order. Their times come from independent processes on the same index. The clean-clone check builds fresh indexes on GPU and CPU from the video files and runs the corresponding 24-query and five-query sets.

The benchmark machine has an AMD Ryzen 9 8940HX with 32 logical CPUs and an NVIDIA GeForce RTX 5050 Laptop GPU with 8,151 MiB of memory. It runs Windows 11 build 26300, NVIDIA driver 596.13, PyTorch 2.10.0+cu128 and Transformers 4.57.3. PyTorch used 16 intra-op threads.

## Rule selection

Development requests pair two confirmed orderings with versions that reverse the order or replace one condition with an absent event. For a request with an unconfirmed condition, the alternative rule returns a main-event frame only when it passed its own check. The comparison averages the ordered-request success rate and the negative-request rejection rate. The alternative is eligible only if it improves this balanced accuracy without adding false accepts for reversed or absent conditions. The labeled comparison is separate from the inputs consumed by search.

In the first six-request run, rejecting unconfirmed conditions scored 87.5% balanced accuracy. Returning independently verified main events scored 62.5% and accepted both absent-condition requests. The initial verifier also accepted the reversed D05. It matched the customer's main event at V4 26.5 s to an early sequence at 7.5 s that scored 0.9667 as a departure. The reviewed departure at 49.5 s had stronger embedding and checker evidence and scored 0.9841 with the checker.

## Reproduce the measurements

```powershell
python main.py index --videos videos --out artifacts/stage4/index --device cuda --metrics artifacts/stage4/benchmark/index.json
python scripts/stage4_benchmark.py --part gpu --index artifacts/stage4/index --out artifacts/stage4/benchmark
python scripts/stage4_benchmark.py --part cpu --index artifacts/stage4/index --out artifacts/stage4/benchmark
python scripts/stage4_report.py --raw submission/stage4/timings --screen submission/stage4/timings/screen --stage3 submission/stage4/timings/stage3-answers.json --out submission/stage4/measurements.md
python main.py index --profile stage3 --videos videos --out artifacts/stage4/stage3-index --device cuda
python main.py search --profile stage3 --index artifacts/stage4/stage3-index --queries submission/stage3/queries.json --device cuda --out artifacts/stage4/stage3-answers.json --top-matches artifacts/stage4/stage3-matches.json --metrics artifacts/stage4/stage3-metrics.json
python scripts/stage4_evidence.py --recorded submission/stage3/with-checker --replay artifacts/stage4 --profile submission/stage4/timings/stage3-profile.json --oracles submission/stage4/timings/stage3-oracles.json --out submission/stage4
```

The measurement tables include index cost, cold and warm results, the CPU sample, development screening and all 24 public answers. Stage 3 scores and both Stage 4 switch settings appear alongside each other for the overlapping 20 requests. Q21–Q24 first appear in Stage 4. [Measurement tables](measurements.md) · [Raw timing and run data](timings/)

Dataset attribution is recorded in the earlier submission. [Stage 3 attribution](../stage3/CREDIT.txt)
