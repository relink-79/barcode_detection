# E17b full-video comparison

- Fixed E15e A comparison covers selected ROIs, completed fallback requests and outputs, per-frame strings, final centers, computed first frames, and motion. Final located-book count is recalculated directly from every final observation with `LocIndex.place`.
- Execution order matches plan: **True**; four runs per configuration. Each valid run passed the step0 contamination gate.

| group | config | basic P95 | P99 | FPS | U CPU/video s | final P95 | request P95 | books | located | job drop | audit | qualifies |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|
| 1 | A | 64.52 | 86.53 | 30.00 | 3.472 | 100.58 | 100.33 | 289 | 283 | 0 | True | True |
| 1 | G | 71.61 | 140.32 | 30.00 | 3.482 | 102.18 | 101.51 | 289 | 283 | 1 | True | False |
| 1 | M | 65.45 | 98.42 | 30.00 | 3.473 | 87.76 | 84.35 | 289 | 283 | 0 | True | True |
| 1 | C | 63.84 | 98.52 | 30.00 | 3.391 | 100.54 | 100.34 | 289 | 283 | 0 | True | True |
| 2 | G | 80.17 | 124.79 | 29.99 | 3.462 | 119.09 | 103.19 | 289 | 283 | 1 | True | False |
| 2 | C | 62.87 | 101.78 | 30.00 | 3.364 | 100.53 | 100.30 | 289 | 283 | 1 | True | False |
| 2 | A | 70.52 | 144.66 | 30.00 | 3.456 | 102.11 | 101.43 | 289 | 283 | 1 | True | False |
| 2 | M | 65.19 | 86.40 | 30.00 | 3.478 | 85.75 | 82.33 | 289 | 283 | 0 | True | True |
| 3 | C | 62.87 | 101.98 | 30.00 | 3.389 | 100.38 | 100.28 | 289 | 283 | 0 | True | True |
| 3 | M | 68.05 | 97.50 | 30.00 | 3.472 | 90.96 | 86.96 | 289 | 283 | 0 | True | True |
| 3 | G | 74.01 | 128.68 | 30.00 | 3.489 | 102.40 | 101.45 | 289 | 283 | 2 | True | False |
| 3 | A | 65.48 | 92.66 | 30.00 | 3.480 | 100.80 | 100.37 | 289 | 283 | 0 | True | True |
| 4 | M | 67.57 | 95.30 | 30.00 | 3.473 | 89.84 | 86.58 | 289 | 283 | 0 | True | True |
| 4 | A | 65.81 | 87.17 | 30.00 | 3.476 | 100.78 | 100.39 | 289 | 283 | 0 | True | True |
| 4 | C | 64.07 | 94.69 | 30.00 | 3.385 | 100.54 | 100.29 | 289 | 283 | 0 | True | True |
| 4 | G | 73.96 | 107.18 | 30.00 | 3.465 | 102.05 | 101.41 | 289 | 283 | 1 | True | False |

## Paired effects

| X vs A | complete pairs | mean basic P95 Δ | mean final P95 Δ | mean U reduction | 17b rule |
|---|---:|---:|---:|---:|:---:|
| G | 0/4 | — | — | — | False |
| C | 3/4 | — | — | — | False |
| M | 3/4 | — | — | — | False |
**17c/17d decision: HOLD.** A group 2 has a recorded job drop, so the required four-pair relative-effect decision and configuration selection are unavailable. No fallback `P=A` is assigned.

- 2_A: job_drop=1, decoded frames=4336/4337, input queue high-water=4/4, maximum input queue wait=129.02 ms.
- Undecoded frame indices: [2075]; missing fixed selections: [(2075, 0, (918, 478, 982, 522)), (2075, 1, (632, 10, 1220, 134))].
- M passes its four standalone run gates: True. Its A-relative improvement remains unproven because group 2 is not a valid pair.

No 17c/17d run is started. Existing data is retained; no remeasurement is made.

Detailed per-run checks, output mismatches, safety counts, queue timing, and pair deltas are in `17b_report.json`.
