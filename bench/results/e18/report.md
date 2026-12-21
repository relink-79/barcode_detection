# E18 queue and immediate merge

- Run manifest/order: **complete** (16/16), fixed source rows are unique, each output path is tied to its recorded attempt.
- Standalone 4/4 qualification: A4=False, M4=True, A6=True, M6=True.
- Recommendation: **M4** — M4 passes its four standalone run gates; retain it as the current candidate.
- Basic P95 uses frames with a unique `e15_workers.csv` completion; the P95/FPS latency gate is separate from the complete-worker-frame gate. Final P95 uses frames with the base record and all fixed request keys successfully merged. Request P95 excludes dropped/error/missing completion notices, including failures that have a merge timestamp; normal empty outputs remain included.
- Identity/output across 16 runs: books=289, located=283; minimum order agreement=99.883%; known book detected=True; labels=[12]; cross-shelf events=0; safety clean=True.

| slot | config | qmax | job drop | basic P95 | basic P99 / max | final n | final P95 | final P99 / max | req n | req P95 | req max / >500ms | prep→merge P95 | U | qualifies |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 1 | e18_1_A4 | 4/4 | 1 | 65.94 | 105.80 / 238.25 | 4336 | 100.90 | 167.40 / 367.00 | 8606 | 100.50 | 367.00 / 0 | 30.57 | 3.470 | False |
| 2 | e18_1_A6 | 3/6 | 0 | 64.60 | 89.65 / 188.47 | 4337 | 100.60 | 134.46 / 367.70 | 8608 | 100.36 | 367.70 / 0 | 30.40 | 3.478 | True |
| 3 | e18_1_M6 | 3/6 | 0 | 66.68 | 109.17 / 216.09 | 4337 | 90.14 | 147.76 / 329.50 | 8608 | 86.70 | 329.50 / 0 | 1.70 | 3.474 | True |
| 4 | e18_1_M4 | 4/4 | 0 | 69.05 | 135.85 / 236.22 | 4337 | 92.40 | 169.10 / 351.60 | 8608 | 89.40 | 351.60 / 0 | 1.70 | 3.477 | True |
| 5 | e18_2_A6 | 1/6 | 0 | 65.39 | 83.65 / 160.75 | 4337 | 100.50 | 134.56 / 333.60 | 8608 | 100.30 | 333.60 / 0 | 30.30 | 3.476 | True |
| 6 | e18_2_M4 | 2/4 | 0 | 67.64 | 103.42 / 149.55 | 4337 | 91.42 | 138.84 / 307.70 | 8608 | 87.90 | 307.70 / 0 | 1.70 | 3.468 | True |
| 7 | e18_2_A4 | 1/4 | 0 | 65.90 | 87.63 / 178.93 | 4337 | 100.80 | 134.80 / 366.90 | 8608 | 100.40 | 366.90 / 0 | 30.20 | 3.470 | True |
| 8 | e18_2_M6 | 3/6 | 0 | 67.79 | 105.68 / 195.74 | 4337 | 91.06 | 150.58 / 338.50 | 8608 | 87.66 | 338.50 / 0 | 1.60 | 3.475 | True |
| 9 | e18_3_M4 | 1/4 | 0 | 65.71 | 91.82 / 171.96 | 4337 | 88.10 | 133.73 / 330.70 | 8608 | 84.70 | 330.70 / 0 | 1.60 | 3.478 | True |
| 10 | e18_3_M6 | 2/6 | 0 | 65.60 | 98.99 / 180.60 | 4337 | 87.70 | 134.84 / 302.10 | 8608 | 83.66 | 302.10 / 0 | 1.60 | 3.477 | True |
| 11 | e18_3_A6 | 2/6 | 0 | 64.68 | 94.25 / 160.06 | 4337 | 100.90 | 139.81 / 398.00 | 8608 | 100.40 | 398.00 / 0 | 30.60 | 3.479 | True |
| 12 | e18_3_A4 | 4/4 | 1 | 66.10 | 115.84 / 246.21 | 4336 | 101.12 | 170.62 / 400.30 | 8606 | 100.70 | 400.30 / 0 | 30.40 | 3.478 | False |
| 13 | e18_4_M6 | 3/6 | 0 | 64.08 | 90.56 / 176.72 | 4337 | 85.60 | 131.06 / 299.60 | 8608 | 81.96 | 299.60 / 0 | 1.70 | 3.477 | True |
| 14 | e18_4_A4 | 2/4 | 0 | 78.06 | 109.12 / 181.46 | 4337 | 103.32 | 166.69 / 367.20 | 8608 | 101.90 | 367.20 / 0 | 30.66 | 3.460 | True |
| 15 | e18_4_M4 | 4/4 | 0 | 67.09 | 116.38 / 219.29 | 4337 | 89.72 | 162.48 / 320.60 | 8608 | 86.70 | 320.60 / 0 | 1.60 | 3.470 | True |
| 16 | e18_4_A6 | 2/6 | 0 | 66.00 | 92.76 / 153.51 | 4337 | 100.80 | 136.36 / 335.90 | 8608 | 100.40 | 335.90 / 0 | 30.40 | 3.476 | True |

## Output and safety checks

| config | selected / requests | normal empty | fallback outputs | observations | books / located | order match | known item | labels / cross-shelf | safety |
|---|---:|---:|---:|---:|---:|---:|:---:|---:|:---:|
| e18_1_A4 | 8606 / 8606 | 8396 | 211 | 8165 | 289 / 283 | 99.883% | True | 12 / 0 | True |
| e18_1_A6 | 8608 / 8608 | 8397 | 212 | 8171 | 289 / 283 | 99.883% | True | 12 / 0 | True |
| e18_1_M6 | 8608 / 8608 | 8397 | 212 | 8171 | 289 / 283 | 99.883% | True | 12 / 0 | True |
| e18_1_M4 | 8608 / 8608 | 8397 | 212 | 8171 | 289 / 283 | 99.883% | True | 12 / 0 | True |
| e18_2_A6 | 8608 / 8608 | 8397 | 212 | 8171 | 289 / 283 | 99.883% | True | 12 / 0 | True |
| e18_2_M4 | 8608 / 8608 | 8397 | 212 | 8171 | 289 / 283 | 99.883% | True | 12 / 0 | True |
| e18_2_A4 | 8608 / 8608 | 8397 | 212 | 8171 | 289 / 283 | 99.883% | True | 12 / 0 | True |
| e18_2_M6 | 8608 / 8608 | 8397 | 212 | 8171 | 289 / 283 | 99.883% | True | 12 / 0 | True |
| e18_3_M4 | 8608 / 8608 | 8397 | 212 | 8171 | 289 / 283 | 99.883% | True | 12 / 0 | True |
| e18_3_M6 | 8608 / 8608 | 8397 | 212 | 8171 | 289 / 283 | 99.883% | True | 12 / 0 | True |
| e18_3_A6 | 8608 / 8608 | 8397 | 212 | 8171 | 289 / 283 | 99.883% | True | 12 / 0 | True |
| e18_3_A4 | 8606 / 8606 | 8395 | 212 | 8167 | 289 / 283 | 99.883% | True | 12 / 0 | True |
| e18_4_M6 | 8608 / 8608 | 8397 | 212 | 8171 | 289 / 283 | 99.883% | True | 12 / 0 | True |
| e18_4_A4 | 8608 / 8608 | 8397 | 212 | 8171 | 289 / 283 | 99.883% | True | 12 / 0 | True |
| e18_4_M4 | 8608 / 8608 | 8397 | 212 | 8171 | 289 / 283 | 99.883% | True | 12 / 0 | True |
| e18_4_A6 | 8608 / 8608 | 8397 | 212 | 8171 | 289 / 283 | 99.883% | True | 12 / 0 | True |

## M6−A6 (primary)

- Complete four pairs: True; mean basic P95 Δ=0.87 ms, mean final P95 Δ=-12.07 ms, mean U Δ%=-0.05; plan rule=True.

| group | final P95 Δ ms | basic P95 Δ ms | final P99 Δ ms | final max Δ ms | U Δ% | req max Δ ms | >500ms Δ | eligible |
|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 1 | -10.46 | 2.08 | 13.30 | -38.20 | -0.10 | -38.20 | 0 | True |
| 2 | -9.44 | 2.40 | 16.03 | 4.90 | -0.04 | 4.90 | 0 | True |
| 3 | -13.20 | 0.92 | -4.97 | -95.90 | -0.08 | -95.90 | 0 | True |
| 4 | -15.20 | -1.92 | -5.30 | -36.30 | 0.02 | -36.30 | 0 | True |

## M4−A4

- Complete four pairs: False; mean basic P95 Δ=— ms, mean final P95 Δ=— ms, mean U Δ%=—; plan rule=False.

| group | final P95 Δ ms | basic P95 Δ ms | final P99 Δ ms | final max Δ ms | U Δ% | req max Δ ms | >500ms Δ | eligible |
|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 1 | -8.50 | 3.11 | 1.70 | -15.40 | 0.20 | -15.40 | 0 | False |
| 2 | -9.38 | 1.74 | 4.04 | -59.20 | -0.04 | -59.20 | 0 | True |
| 3 | -13.02 | -0.39 | -36.90 | -69.60 | -0.00 | -69.60 | 0 | False |
| 4 | -13.60 | -10.97 | -4.21 | -46.60 | 0.27 | -46.60 | 0 | True |

## Queue size effects

| mode | q4 job_drop | q6 job_drop | q4 qmax | q6 qmax | q6 all qualified | q4 drop / q6 no drop | mean final P95 Δ q6−q4 | mean final P99 Δ | mean U Δ% |
|---|---|---|---|---|:---:|:---:|---:|---:|---:|
| A | [1, 0, 1, 0] | [0, 0, 0, 0] | [4, 1, 4, 2] | [3, 1, 2, 2] | True | True | — | — | — |
| M | [0, 0, 0, 0] | [0, 0, 0, 0] | [4, 2, 1, 4] | [3, 3, 2, 3] | True | False | -1.78 | -9.98 | 0.07 |

- All q6 high-water marks are at most 3/6, so these runs provide no evidence that slots 5–6 were used. A q4 had two drops and q6 none in this sample, but the low q6 high-water marks do not establish that extra capacity caused the difference; M had no drops at either size.
- Queue-size/merge interaction (all four configurations 4/4 required): **False**, mean `(M6−A6)−(M4−A4)` final P95=— ms.

## Missing-frame diagnostics

- e18_1_A4: missing worker frame(s) [3567]; request/final denominators are 8606/4336.
  - k=3557: sched/tcap Δ=17.07, late=17.10, worker decode=118.98, queue wait=43.01, frame dec_cpu=118.98, lag=162.11, selections=2/2, observations=5/5.
  - k=3558: sched/tcap Δ=9.94, late=9.98, worker decode=127.90, queue wait=18.30, frame dec_cpu=127.90, lag=149.79, selections=2/2, observations=6/6.
  - k=3559: sched/tcap Δ=8.38, late=8.41, worker decode=101.75, queue wait=7.43, frame dec_cpu=101.75, lag=110.42, selections=2/2, observations=6/6.
  - k=3560: sched/tcap Δ=0.06, late=0.12, worker decode=118.70, queue wait=79.14, frame dec_cpu=118.70, lag=198.00, selections=2/2, observations=5/5.
  - k=3561: sched/tcap Δ=0.47, late=0.51, worker decode=133.59, queue wait=51.61, frame dec_cpu=133.59, lag=185.46, selections=2/2, observations=5/5.
  - k=3562: sched/tcap Δ=1.13, late=1.18, worker decode=140.49, queue wait=24.73, frame dec_cpu=140.48, lag=165.95, selections=2/2, observations=6/6.
  - k=3563: sched/tcap Δ=0.47, late=0.52, worker decode=119.07, queue wait=95.70, frame dec_cpu=119.08, lag=216.86, selections=2/2, observations=5/5.
  - k=3564: sched/tcap Δ=0.13, late=0.16, worker decode=152.25, queue wait=83.88, frame dec_cpu=152.25, lag=238.25, selections=2/2, observations=6/6.
  - k=3565: sched/tcap Δ=0.87, late=0.91, worker decode=137.17, queue wait=65.72, frame dec_cpu=137.17, lag=203.59, selections=2/2, observations=6/6.
  - k=3566: sched/tcap Δ=1.57, late=1.60, worker decode=81.16, queue wait=113.34, frame dec_cpu=81.16, lag=197.82, selections=2/2, observations=6/6.
  - k=3567: sched/tcap Δ=0.72, late=0.74, worker decode=—, queue wait=0.00, frame dec_cpu=0.00, lag=0.89, selections=0/2, observations=0/6.
  - k=3568: sched/tcap Δ=1.48, late=1.54, worker decode=100.34, queue wait=103.01, frame dec_cpu=100.33, lag=203.50, selections=2/2, observations=6/6.
  - k=3569: sched/tcap Δ=2.76, late=2.81, worker decode=98.35, queue wait=68.64, frame dec_cpu=98.35, lag=167.42, selections=2/2, observations=5/5.
  - k=3570: sched/tcap Δ=0.08, late=0.11, worker decode=99.30, queue wait=65.68, frame dec_cpu=99.30, lag=165.47, selections=2/2, observations=4/4.
  - k=3571: sched/tcap Δ=1.39, late=1.42, worker decode=99.90, queue wait=101.97, frame dec_cpu=99.90, lag=202.20, selections=2/2, observations=4/4.
  - k=3572: sched/tcap Δ=0.07, late=0.10, worker decode=85.96, queue wait=68.91, frame dec_cpu=85.97, lag=157.67, selections=2/2, observations=4/4.
  - k=3573: sched/tcap Δ=1.16, late=1.21, worker decode=77.10, queue wait=60.51, frame dec_cpu=77.10, lag=141.67, selections=2/2, observations=5/5.
  - k=3574: sched/tcap Δ=2.66, late=2.69, worker decode=75.85, queue wait=88.30, frame dec_cpu=75.85, lag=164.42, selections=2/2, observations=4/4.
  - k=3575: sched/tcap Δ=0.27, late=0.30, worker decode=92.54, queue wait=67.51, frame dec_cpu=92.54, lag=162.71, selections=2/2, observations=3/3.
  - k=3576: sched/tcap Δ=0.31, late=0.34, worker decode=97.63, queue wait=42.32, frame dec_cpu=97.63, lag=140.34, selections=2/2, observations=4/4.
  - k=3577: sched/tcap Δ=0.53, late=0.57, worker decode=60.53, queue wait=65.74, frame dec_cpu=60.53, lag=127.24, selections=2/2, observations=5/5.
- e18_3_A4: missing worker frame(s) [3969]; request/final denominators are 8606/4336.
  - k=3959: sched/tcap Δ=1.58, late=1.62, worker decode=125.75, queue wait=13.76, frame dec_cpu=125.75, lag=141.45, selections=2/2, observations=5/5.
  - k=3960: sched/tcap Δ=1.03, late=1.06, worker decode=114.20, queue wait=82.34, frame dec_cpu=114.20, lag=203.75, selections=2/2, observations=0/0.
  - k=3961: sched/tcap Δ=10.97, late=11.02, worker decode=115.42, queue wait=44.06, frame dec_cpu=115.42, lag=163.41, selections=2/2, observations=5/5.
  - k=3962: sched/tcap Δ=9.74, late=9.77, worker decode=95.47, queue wait=33.20, frame dec_cpu=95.47, lag=128.95, selections=2/2, observations=3/3.
  - k=3963: sched/tcap Δ=10.70, late=10.74, worker decode=115.34, queue wait=92.61, frame dec_cpu=115.34, lag=209.49, selections=2/2, observations=6/6.
  - k=3964: sched/tcap Δ=4.38, late=4.44, worker decode=139.98, queue wait=64.75, frame dec_cpu=139.99, lag=207.73, selections=2/2, observations=4/4.
  - k=3965: sched/tcap Δ=0.50, late=0.55, worker decode=134.40, queue wait=40.50, frame dec_cpu=134.40, lag=175.10, selections=2/2, observations=5/5.
  - k=3966: sched/tcap Δ=0.29, late=0.33, worker decode=115.12, queue wait=119.39, frame dec_cpu=115.12, lag=235.17, selections=2/2, observations=5/5.
  - k=3967: sched/tcap Δ=0.09, late=0.13, worker decode=137.19, queue wait=106.09, frame dec_cpu=137.19, lag=246.21, selections=2/2, observations=5/5.
  - k=3968: sched/tcap Δ=0.10, late=0.17, worker decode=111.35, queue wait=78.61, frame dec_cpu=111.35, lag=190.18, selections=2/2, observations=5/5.
  - k=3969: sched/tcap Δ=2.43, late=2.46, worker decode=—, queue wait=0.00, frame dec_cpu=0.00, lag=0.51, selections=0/2, observations=0/4.
  - k=3970: sched/tcap Δ=1.09, late=1.12, worker decode=89.02, queue wait=98.88, frame dec_cpu=89.02, lag=190.22, selections=2/2, observations=4/4.
  - k=3971: sched/tcap Δ=5.86, late=5.91, worker decode=91.30, queue wait=83.85, frame dec_cpu=91.30, lag=175.89, selections=2/2, observations=4/4.
  - k=3972: sched/tcap Δ=0.07, late=0.13, worker decode=81.10, queue wait=78.91, frame dec_cpu=81.10, lag=160.85, selections=2/2, observations=5/5.
  - k=3973: sched/tcap Δ=0.06, late=0.09, worker decode=93.30, queue wait=91.16, frame dec_cpu=93.30, lag=184.70, selections=2/2, observations=4/4.
  - k=3974: sched/tcap Δ=3.38, late=3.42, worker decode=101.56, queue wait=76.16, frame dec_cpu=101.56, lag=180.09, selections=2/2, observations=5/5.
  - k=3975: sched/tcap Δ=4.69, late=4.73, worker decode=72.04, queue wait=55.49, frame dec_cpu=72.04, lag=128.45, selections=2/2, observations=0/0.
  - k=3976: sched/tcap Δ=5.68, late=5.72, worker decode=78.38, queue wait=79.14, frame dec_cpu=78.38, lag=158.74, selections=2/2, observations=4/4.
  - k=3977: sched/tcap Δ=0.78, late=0.82, worker decode=75.09, queue wait=65.59, frame dec_cpu=75.09, lag=140.86, selections=2/2, observations=3/3.
  - k=3978: sched/tcap Δ=5.66, late=5.70, worker decode=63.67, queue wait=43.94, frame dec_cpu=63.67, lag=108.34, selections=2/2, observations=4/4.
  - k=3979: sched/tcap Δ=1.24, late=1.28, worker decode=63.00, queue wait=62.84, frame dec_cpu=63.00, lag=126.34, selections=2/2, observations=4/4.

Per-run eligibility criteria, fixed request-key errors, all nearby frame timing, exact run paths, safety counts and full metric arrays are in `report.json`. No operating defaults were changed.
