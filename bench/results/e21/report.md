# E21 YOLO decode queue — saved-run analysis

- Status: `complete`; run order: e21_A1 → e21_B1 → e21_B2 → e21_A2.
- Only realtime-qualified queue: **B (2/2)**. Per the E21 plan this is a five-offset verification candidate, not an operational adoption. E20b remains stopped; E21 is separate diagnostics.

| Run | Queue | Base P95/P99 ms | Final P95/P99 ms | 500 ms exceed | Base complete | Decode/merge | Queue max | Realtime | Auto located / 296 | Safety unresolved |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|---:|---:|
| e21_A1 | 1 | 61.89/81.22 | 206.55/270.06 | 1 | 4337/4337 | 866/866 | 1/1 | False | 293/296 | 8 |
| e21_B1 | 4 | 61.21/76.35 | 209.05/449.30 | 7 | 4337/4337 | 868/868 | 3/4 | True | 293/296 | 8 |
| e21_B2 | 4 | 60.31/69.21 | 210.94/428.97 | 8 | 4337/4337 | 868/868 | 4/4 | True | 293/296 | 8 |
| e21_A2 | 1 | 61.29/72.81 | 202.09/260.44 | 1 | 4337/4337 | 866/866 | 1/1 | False | 293/296 | 8 |

## Input and queue diagnosis

- **e21_A1**: input tcap interval P95/P99/max 33.50/34.62/56.19 ms; 0 gaps >100ms. Scheduled-arrival intervals P95/P99/max 166.77/167.31/177.91 ms; detector-start intervals 167.57458871870767 ms. Base missing []; queue drops decode [1395, 1405], detection []; incomplete [].
  Stage P95/P99/max ms: read 15.80/18.22/36.23; det 84.70/104.20/139.23; transfer 1.46/4.20/11.97; decode 122.11/178.80/294.07; decode queue wait 3.13/12.14/217.81; merge 0.30/0.44/0.78.
  GC overlaps: input read keys [572, 589, 655, 708, 899, 1039, 1078, 1200, 1425, 2660, 3590, 3728, 4261], >100ms-late keys []; overlap is temporal only, not causal.
- **e21_B1**: input tcap interval P95/P99/max 33.48/34.48/44.00 ms; 0 gaps >100ms. Scheduled-arrival intervals P95/P99/max 166.74/167.70/171.36 ms; detector-start intervals 167.860301505425 ms. Base missing []; queue drops decode [], detection []; incomplete [].
  Stage P95/P99/max ms: read 15.31/17.61/24.64; det 84.80/92.67/185.19; transfer 1.39/4.70/24.02; decode 121.47/190.21/349.26; decode queue wait 3.06/150.88/497.72; merge 0.31/0.47/1.60.
  GC overlaps: input read keys [637, 688, 929, 1040, 1201, 1261, 1279, 1297, 1492, 3163, 3409, 3761, 3800, 4144, 4195], >100ms-late keys []; overlap is temporal only, not causal.
- **e21_B2**: input tcap interval P95/P99/max 33.48/34.43/38.93 ms; 0 gaps >100ms. Scheduled-arrival intervals P95/P99/max 166.77/167.58/170.68 ms; detector-start intervals 167.61985461052973 ms. Base missing []; queue drops decode [], detection []; incomplete [].
  Stage P95/P99/max ms: read 15.19/17.31/24.57; det 85.04/91.19/123.60; transfer 1.66/4.51/10.89; decode 123.80/170.85/309.87; decode queue wait 3.06/180.61/541.64; merge 0.31/0.43/0.81.
  GC overlaps: input read keys [451, 619, 651, 705, 1016, 1301, 1406, 2787, 2947, 3324, 3388, 3544, 3801], >100ms-late keys []; overlap is temporal only, not causal.
- **e21_A2**: input tcap interval P95/P99/max 33.50/34.57/38.96 ms; 0 gaps >100ms. Scheduled-arrival intervals P95/P99/max 166.76/167.92/172.78 ms; detector-start intervals 167.80082479235716 ms. Base missing []; queue drops decode [1395, 1415], detection []; incomplete [].
  Stage P95/P99/max ms: read 15.62/17.75/24.93; det 83.41/90.58/130.83; transfer 1.50/4.60/9.88; decode 122.44/169.20/274.59; decode queue wait 2.72/9.26/229.48; merge 0.30/0.43/0.66.
  GC overlaps: input read keys [218, 603, 1057, 1239, 1521, 2713, 3369, 3544], >100ms-late keys []; overlap is temporal only, not causal.

## Paired queue comparison

- ['e21_A1', 'e21_B1']: comparable=False; shared keys=868; mismatches=2; B−A=None.
- ['e21_B2', 'e21_A2']: comparable=False; shared keys=868; mismatches=2; B−A=None.

## Shelf and safety

- **e21_A1**: listed 297, auto-located 293/296, order 4474/4479 (99.888%), misplacement proxy 13/13, video absence 3/3, false alerts 1/298, unresolved safety units 8; center-preserving observations 8719 rows / 8713 text-frame pairs (6 multi-center groups).
- **e21_B1**: listed 297, auto-located 293/296, order 4474/4479 (99.888%), misplacement proxy 13/13, video absence 3/3, false alerts 1/298, unresolved safety units 8; center-preserving observations 8732 rows / 8726 text-frame pairs (6 multi-center groups).
- **e21_B2**: listed 297, auto-located 293/296, order 4474/4479 (99.888%), misplacement proxy 13/13, video absence 3/3, false alerts 1/298, unresolved safety units 8; center-preserving observations 8732 rows / 8726 text-frame pairs (6 multi-center groups).
- **e21_A2**: listed 297, auto-located 293/296, order 4474/4479 (99.888%), misplacement proxy 13/13, video absence 3/3, false alerts 1/298, unresolved safety units 8; center-preserving observations 8719 rows / 8713 text-frame pairs (6 multi-center groups).

Output rows and full denominators are in `analysis.json`; per-run raw timestamps, stage records and shelf artifacts are kept in each `results/exp/e21_*/` directory.


## Decision limit

- B passed the real-time performance gate in both runs; A did not (two decode-queue drops in each A run). Each ABBA pair had two workload/status mismatches, so no B−A latency comparison is valid.
- B auxiliary P95 was 209.05 ms (B1) and 210.94 ms (B2), within the 500 ms P95 limit. The observed maxima were 730.94 ms and 789.40 ms; 7 and 8 individual completions exceeded 500 ms. These maxima are reported as tail-risk diagnostics and do not change the P95 gate.
- Recognition and safety remain on hold: automatic location was 293/296 and 8 unique review units remain unresolved. B is only a candidate for the plan's five-start-offset verification; no operating setting was changed.
- Preparation attempts 1 and 2 stopped before any full-video measurement (isolated import path; then a preparation summary-field mismatch). Their logs and partial preparation artifacts are preserved. Attempt 3 passed the actual-frame 1150–1449 A/B queue replay and injected-error/overflow/duplicate-center regression checks.
