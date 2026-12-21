# E23 post-run audit

**Technical audit: `passed`. Operational conclusion: diagnostic only.**

Five full 4,337-frame runs used the approved `2 → 4 → 0 → 3 → 1` order. E20/E21/E22 and corrected saved-data gates stayed pinned.

| Start | Boxes | Normal skips | Reduction | Base P95 | FPS | Merge P95 | Merges | Hash frames / cost | Samples | Location | E13 pending actual/restored |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 3499 | 1485 | 42.4% | 60.9 ms | 29.99 | 184.4 ms | 867/867 | 370 / 3.14s | 101 | 291/296 | 8/8 |
| 4 | 3511 | 1460 | 41.6% | 61.5 ms | 30.00 | 190.9 ms | 867/867 | 371 / 3.15s | 103 | 293/296 | 7/8 |
| 0 | 3524 | 1417 | 40.2% | 60.7 ms | 29.99 | 192.6 ms | 868/868 | 375 / 3.12s | 106 | 293/296 | 7/8 |
| 3 | 3491 | 1431 | 41.0% | 61.4 ms | 30.00 | 191.0 ms | 867/867 | 371 / 3.07s | 103 | 290/296 | 9/9 |
| 1 | 3524 | 1457 | 41.3% | 62.1 ms | 30.00 | 190.5 ms | 868/868 | 369 / 3.06s | 104 | 291/296 | 8/8 |

- Main checks: `{'all_frame_hashes_match': True, 'all_decode_samples_match': True, 'all_actual_merges_reproduced': True, 'all_restored_accepted_multisets_match': True, 'all_merge_keys_compared': True, 'all_final_auto_locations_match': True, 'all_E22_realtime_gates_pass': True}`
- Independent fixed-sample recheck: `passed`, 517 boxes, 0 differences.
- Every one of 7,250 actual skips was re-decoded one-to-one; all 1,856 distinct full-frame hashes matched. Hashing cost is included in measured decode time.
- Accepted `(text, center)` multiset changes: 0 across 4337 successful merge keys. Rejected duplicate/conflict counters are recorded separately and are not the equality gate.
- Box failures: 0. Failed boxes were never counted as savings.
- External CPU averages by offset: s2 0.281, s4 0.285, s0 0.274, s3 0.284, s1 0.283 cores; all five run status entries are `ok`.
- Corrected E22 saved-data replay included all 4,335 completed merges; no-merge keys were `s2 k=3412` and `s4 k=2799`, and all 55 late-base keys were included without skipping. Accepted multiset changes and baseline reproduction errors were zero. Its five different-string cases are listed in [the storage recheck](storage_audit_recheck.md).

## E13 candidate safety

Actual runtime candidates and candidates restored by post-run re-decoding were audited as separate sets. Both have zero wrong, unknown, or label-error units; both retain pending units. The unit identities differ for several offsets, so removed candidates do not count as a safety improvement. Full outputs are linked per run.

- `s2`: candidates 881/2355; pending ['1372|0395094', '1372|0395095', '1377|0390028', '1387|0395349', '3137|0248921', '3197|0343454', '3312|0149088', '862|0086290']/['1372|0395094', '1372|0395095', '1377|0390028', '1387|0395349', '3137|0248921', '3197|0343454', '3312|0149088', '837|0086290']; restored-only pending ['837|0086290']; actual-only pending ['862|0086290']; [full safety record](posthoc/e23_s2/safety_candidates.json).
- `s4`: candidates 910/2353; pending ['1374|0390028', '1374|0395094', '1374|0395095', '1389|0395349', '3144|0248921', '3199|0343454', '3314|0149088']/['1374|0390028', '1374|0395094', '1374|0395095', '1389|0395349', '3144|0248921', '3199|0343454', '3314|0149088', '839|0086290']; restored-only pending ['839|0086290']; actual-only pending []; [full safety record](posthoc/e23_s4/safety_candidates.json).
- `s0`: candidates 914/2320; pending ['1370|0395094', '1375|0390028', '1375|0395095', '1390|0395349', '3140|0248921', '3210|0343454', '3315|0149088']/['1370|0395094', '1375|0390028', '1375|0395095', '1390|0395349', '3140|0248921', '3210|0343454', '3315|0149088', '840|0086290']; restored-only pending ['840|0086290']; actual-only pending []; [full safety record](posthoc/e23_s0/safety_candidates.json).
- `s3`: candidates 881/2297; pending ['1373|0395094', '1373|0395095', '1378|0390028', '1388|0395349', '3138|0248921', '3198|0343454', '3313|0149088', '3343|0152735', '878|0086290']/['1373|0395094', '1373|0395095', '1378|0390028', '1388|0395349', '3138|0248921', '3198|0343454', '3313|0149088', '3343|0152735', '838|0086290']; restored-only pending ['838|0086290']; actual-only pending ['878|0086290']; [full safety record](posthoc/e23_s3/safety_candidates.json).
- `s1`: candidates 919/2361; pending ['1371|0395094', '1376|0390028', '1376|0395095', '1386|0395349', '3141|0248921', '3196|0343454', '3316|0149088', '886|0086290']/['1371|0395094', '1376|0390028', '1376|0395095', '1386|0395349', '3141|0248921', '3196|0343454', '3316|0149088', '836|0086290']; restored-only pending ['836|0086290']; actual-only pending ['886|0086290']; [full safety record](posthoc/e23_s1/safety_candidates.json).

## Result and limitation

All five technical runs met the E22 throughput, latency, completion, queue, and base-observation gates. Accepted merged observations were unchanged after restoring all skipped-box outputs, and the fixed decoder samples matched exactly.

Automatic location remained equal to E22 at 290–293 books, below the 296 target. E13 still has pending units and actual/restored candidate sets differ. Treat E23 as a diagnostic result, not as approval to adopt box skipping operationally.

The pinned in-run analyzer stopped on an `e13_report.SPEC` import error. Its first failed output is preserved in `analysis_initial_failed.json`; the result-folder post-run analyzer and independent sample checker are hash-recorded in `analysis.json` and `sample_recheck.json`.

