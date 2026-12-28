# Stage 4 measurement tables

Both switch states use the same code, index and requests. The switch reuses full-frame image features within one request. Stage 3 is a separate replay.

The two GPU runs made the same 233 checks of ranked moments. 0 scores differ, by at most 0.

## Index

| Device | Frames | Build, s | Model setup, s | Size, bytes |
| --- | --- | --- | --- | --- |
| cuda | 480 | 75.88 | 13.94 | 187,900,228 |
| cpu | 480 | 436.87 | 13.91 | 187,900,228 |

## Speed

| Device | Switch | Cold first answer, s | Warm median, s | Warm p95, s | Peak GPU memory, GB | Peak host memory, GB | Checked timed requests |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GPU | off | 39.64 | 8.55 | 30.75 | 6.64 | 6.07 | 72/72 |
| GPU | on | 42.15 | 8.29 | 25.79 | 6.77 | 6.70 | 72/72 |

## Each request on the GPU, median of the timed passes

| Request | Off, s | On, s | Change | Reused images | Off answer | On answer |
| --- | --- | --- | --- | --- | --- | --- |
| Q01 | 9.11 | 8.87 | -3% | 0 | V1 48.500 s | V1 48.500 s |
| Q02 | 6.70 | 6.53 | -2% | 0 | V2 19.000 s | V2 19.000 s |
| Q03 | 8.38 | 8.16 | -3% | 0 | V2 32.500 s | V2 32.500 s |
| Q04 | 5.01 | 4.96 | -1% | 0 | V1 38.500 s | V1 38.500 s |
| Q05 | 15.57 | 14.95 | -4% | 1 | V2 50.000 s | V2 50.000 s |
| Q06 | 24.13 | 19.38 | -20% | 16 | V1 59.000 s | V1 59.000 s |
| Q07 | 30.42 | 25.79 | -15% | 16 | V2 47.000 s | V2 47.000 s |
| Q08 | 5.06 | 5.02 | -1% | 0 | V3 8.500 s | V3 8.500 s |
| Q09 | 5.00 | 5.03 | +1% | 0 | V4 52.500 s | V4 52.500 s |
| Q10 | 6.64 | 6.61 | -0% | 0 | V3 7.500 s | V3 7.500 s |
| Q11 | 7.83 | 7.92 | +1% | 0 | V4 33.000 s | V4 33.000 s |
| Q12 | 35.08 | 29.98 | -15% | 20 | V3 43.000 s | V3 43.000 s |
| Q13 | 4.90 | 4.99 | +2% | 0 | V4 10.000 s | V4 10.000 s |
| Q14 | 26.68 | 22.46 | -16% | 16 | NOT_FOUND | NOT_FOUND |
| Q15 | 4.98 | 5.03 | +1% | 0 | V1 43.000 s | V1 43.000 s |
| Q16 | 26.07 | 22.38 | -14% | 14 | NOT_FOUND | NOT_FOUND |
| Q17 | 5.01 | 5.01 | -0% | 0 | V1 0.000 s | V1 0.000 s |
| Q18 | 21.58 | 17.73 | -18% | 14 | NOT_FOUND | NOT_FOUND |
| Q19 | 7.91 | 7.93 | +0% | 0 | V4 51.500 s | V4 51.500 s |
| Q20 | 30.33 | 25.41 | -16% | 16 | NOT_FOUND | NOT_FOUND |
| Q21 | 4.98 | 5.01 | +1% | 0 | V2 47.500 s | V2 47.500 s |
| Q22 | 13.17 | 12.54 | -5% | 1 | V2 21.000 s | V2 21.000 s |
| Q23 | 15.51 | 15.07 | -3% | 0 | V4 49.500 s | V4 49.500 s |
| Q24 | 8.62 | 8.48 | -2% | 0 | V3 54.500 s | V3 54.500 s |

## Development checker screening

| Device | Variant | Three-query total, s | Peak host RSS, GB | Peak CUDA reserved, GB | Checks compared / run | Max checker score change | Changed answers | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cuda | off | 36.77 | 6.24 | 5.48 | 35/35 | 0.00000 | None | Complete |
| cuda | batch | 34.31 | 6.32 | 5.63 | 35/35 | 0.03060 | None | Complete |
| cuda | early | 38.27 | 6.33 | 5.48 | 35/35 | 0.00000 | None | Complete |
| cuda | reuse | 33.24 | 6.09 | 5.57 | 35/35 | 0.00000 | None | Complete |
| cuda | smaller | 24.83 | 6.17 | 5.13 | 35/35 | 0.24069 | C12 (V4 32.500 s → V4 47.500 s) | Complete |
| cpu | off | 366.66 | 5.99 | — | 35/35 | 0.00000 | None | Complete |
| cpu | batch | 355.39 | 5.87 | — | 35/35 | 0.01642 | None | Complete |
| cpu | early | 351.04 | 5.99 | — | 35/35 | 0.00000 | None | Complete |
| cpu | reuse | 271.69 | 5.98 | — | 35/35 | 0.00000 | None | Complete |
| cpu | smaller | 226.63 | 5.93 | — | 35/35 | 0.27485 | None | Complete |

## All 24 public answers

| ID | Stage 3 replay | Switch off | Switch on | Stage 3 → off | Off → on |
| --- | --- | --- | --- | --- | --- |
| Q01 | V1 48.500 s (0.157670) | V1 48.500 s (0.157670) | V1 48.500 s (0.157670) | — | — |
| Q02 | V2 19.000 s (0.165529) | V2 19.000 s (0.165529) | V2 19.000 s (0.165529) | — | — |
| Q03 | V2 32.500 s (0.163424) | V2 32.500 s (0.163424) | V2 32.500 s (0.163424) | — | — |
| Q04 | V1 38.500 s (0.161151) | V1 38.500 s (0.161151) | V1 38.500 s (0.161151) | — | — |
| Q05 | NOT_FOUND | V2 50.000 s (0.141560) | V2 50.000 s (0.141560) | Frame or status | — |
| Q06 | V1 46.500 s (0.118807) | V1 59.000 s (0.106801) | V1 59.000 s (0.106801) | Frame or status | — |
| Q07 | V2 47.000 s (0.122956) | V2 47.000 s (0.122956) | V2 47.000 s (0.122956) | — | — |
| Q08 | V3 8.500 s (0.148944) | V3 8.500 s (0.148944) | V3 8.500 s (0.148944) | — | — |
| Q09 | V4 52.500 s (0.169909) | V4 52.500 s (0.169909) | V4 52.500 s (0.169909) | — | — |
| Q10 | V3 7.500 s (0.196165) | V3 7.500 s (0.196165) | V3 7.500 s (0.196165) | — | — |
| Q11 | NOT_FOUND | V4 33.000 s (0.095693) | V4 33.000 s (0.095693) | Frame or status | — |
| Q12 | NOT_FOUND | V3 43.000 s (0.144160) | V3 43.000 s (0.144160) | Frame or status | — |
| Q13 | V4 10.000 s (0.178764) | V4 10.000 s (0.178764) | V4 10.000 s (0.178764) | — | — |
| Q14 | NOT_FOUND | NOT_FOUND | NOT_FOUND | — | — |
| Q15 | V1 43.000 s (0.132428) | V1 43.000 s (0.132428) | V1 43.000 s (0.132428) | — | — |
| Q16 | NOT_FOUND | NOT_FOUND | NOT_FOUND | — | — |
| Q17 | V1 0.000 s (0.132672) | V1 0.000 s (0.132672) | V1 0.000 s (0.132672) | — | — |
| Q18 | NOT_FOUND | NOT_FOUND | NOT_FOUND | — | — |
| Q19 | NOT_FOUND | V4 51.500 s (0.138741) | V4 51.500 s (0.138741) | Frame or status | — |
| Q20 | NOT_FOUND | NOT_FOUND | NOT_FOUND | — | — |
| Q21 | — | V2 47.500 s (0.170509) | V2 47.500 s (0.170509) | New query | — |
| Q22 | — | V2 21.000 s (0.123210) | V2 21.000 s (0.123210) | New query | — |
| Q23 | — | V4 49.500 s (0.144294) | V4 49.500 s (0.144294) | New query | — |
| Q24 | — | V3 54.500 s (0.195431) | V3 54.500 s (0.195431) | New query | — |

Parenthesized numbers are the public embedding scores. A frame change includes a change of video, timestamp or answer status.