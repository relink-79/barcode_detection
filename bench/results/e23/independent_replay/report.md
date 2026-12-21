# E23 independent replay

- Executed the current source analyzer (original SHA-256 `413161a5da2734e8ae14e4cf2ad198c853a4f4c3aa14b5ea81dac4fbbfe8f49d`) once in an isolated output tree. The original E23 source and result files were not overwritten.
- Raw analyzer result: `failed`, with no runtime errors. All 5 run gates, 4,337 merge-key checks, restored accepted-output comparisons, frame hashes and location-set checks passed.
- The raw sample comparator reported 102 records (52 detail comparisons and 50 candidate comparisons). After canonicalizing Python tuple/list containers, runtime detail differences, saved sample field differences and candidate differences are each `0`; the existing independent sample checker also reports 517/517 with zero differences.
- Preserved full actual and restored candidate records and every safety unit member in 5 candidate evidence files. All 468 actual/restored member records map to candidate record IDs; unmatched members: `0`.
- Input and current `exp/*.py` hashes were unchanged. The preexisting E23 analysis/report/sample/safety artifacts were unchanged.

## Aggregate checks

| Check | Result |
|---|---:|
| Skips redecoded | 7250 / 7250 |
| Saved samples compared | 517 / 517 |
| Frames with stored pixel hashes | 1856 / 1856 |
| Successful merge keys compared | 4337 / 4337 |
| Actual merge reproduction errors | 0 |
| Restored accepted multiset changes | 0 |
| Location sets matched | True |
| Realtime gates passed | True |
| Actual / restored full candidate records | 4505 / 11686 |
| Unmatched unit members | 0 actual / 0 restored |

## Per-run evidence

| Run | Skips | Samples | Raw mismatch records | Actual / restored full candidates | Actual / restored members |
|---|---:|---:|---:|---:|---:|
| e23_s2 | 1485 | 101 | 17 | 881 / 2355 | 45 / 54 |
| e23_s4 | 1460 | 103 | 21 | 910 / 2353 | 40 / 50 |
| e23_s0 | 1417 | 106 | 22 | 914 / 2320 | 39 / 49 |
| e23_s3 | 1431 | 103 | 20 | 881 / 2297 | 43 / 50 |
| e23_s1 | 1457 | 104 | 22 | 919 / 2361 | 44 / 54 |

## Files

- `replay_validation.json`: exact check summary and hashes.
- `replay_inputs.json`: 84 data input hashes, 153 current `exp` source hashes, and original E23 artifact hashes.
- `isolated_root/bench/results/e23/analysis.json` and `report.md`: unmodified raw analyzer output from this replay.
- `isolated_root/bench/results/e23/posthoc/e23_s*/candidate_sets_full.json`: complete candidate records, full actual/restored safety data, and unit-member crosswalk.
- `patches/`: exact output-only patches and hashes; original source copies are in `source/`.

The raw analyzer status remains recorded as failed because its equality check sees tuple/list representation differences. The normalized equivalence result above does not rewrite that raw output.
