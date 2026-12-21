# E19 supplementary inventory metrics

These metrics were computed from the 12 accepted run shelf assignments by `exp/inventory_metrics.py`. They are supplementary and do not change the E19 qualification decision. The misplacement score is a proxy against 13 previously reviewed books; physical absence recall is not inferred beyond the three known absent books in this video.

| Run | Listed read | Order agreement | Reviewed misplacements | Known video absences | False missing alerts | False alert rate / share | Other shelf | Unlisted |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| e19_1_R | 289 | 4275/4280 (99.883%) | 12/13 | 3/3 | 9 | 3.02% / 75.0% | 0 | 10 |
| e19_1_X | 292 | 4326/4331 (99.885%) | 12/13 | 3/3 | 6 | 2.01% / 66.7% | 0 | 10 |
| e19_1_Y | 293 | 4345/4350 (99.885%) | 12/13 | 3/3 | 5 | 1.68% / 62.5% | 0 | 10 |
| e19_2_Y | 293 | 4345/4350 (99.885%) | 12/13 | 3/3 | 5 | 1.68% / 62.5% | 0 | 10 |
| e19_2_X | 292 | 4326/4331 (99.885%) | 12/13 | 3/3 | 6 | 2.01% / 66.7% | 0 | 10 |
| e19_2_R | 289 | 4275/4280 (99.883%) | 12/13 | 3/3 | 9 | 3.02% / 75.0% | 0 | 10 |
| e19_3_X | 292 | 4326/4331 (99.885%) | 12/13 | 3/3 | 6 | 2.01% / 66.7% | 0 | 10 |
| e19_3_Y | 293 | 4345/4350 (99.885%) | 12/13 | 3/3 | 5 | 1.68% / 62.5% | 0 | 10 |
| e19_3_R | 289 | 4275/4280 (99.883%) | 12/13 | 3/3 | 9 | 3.02% / 75.0% | 0 | 10 |
| e19_4_R | 289 | 4275/4280 (99.883%) | 12/13 | 3/3 | 9 | 3.02% / 75.0% | 0 | 10 |
| e19_4_Y | 293 | 4345/4350 (99.885%) | 12/13 | 3/3 | 5 | 1.68% / 62.5% | 0 | 10 |
| e19_4_X | 292 | 4326/4331 (99.885%) | 12/13 | 3/3 | 6 | 2.01% / 66.7% | 0 | 10 |

## Misplacement proxy

- All 12 runs detected 12/13 reviewed misplacements (92.3%); `0343454` was missed in every run. Extra candidates outside the reviewed set: none.

## Known absences in this video

- All 12 runs detected all three known absent books (3/3). `physical_absence_recall` is `null`: this does not estimate absence recall for other videos or unreviewed books.

## False missing alerts

- R produced 9 false alerts: `0125775`, `0149088`, `0191833`, `0248921`, `0250932`, `0250937`, `0343454`, `0395094`, `0395095`.
- X produced 6: `0149088`, `0191833`, `0250932`, `0343454`, `0395094`, `0395095`.
- Y produced 5: `0149088`, `0191833`, `0343454`, `0395094`, `0395095`.
- False alert rate uses the 298 known-present catalogue books as its denominator; false share uses all alerts in that run.

Full inputs and per-run values: `results/e19/inventory_metrics.json` (video `camera-20261126-204150-617198.avi`).
