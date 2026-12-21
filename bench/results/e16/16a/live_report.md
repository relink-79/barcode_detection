# E16a 오프라인 캐시 검증

- E0 source: 4,337 frames, 17,549 boxes; engine SHA-256 `f60ce3c1f7b8472360a8dc4d48820432948eddd33c5eb8b1949eea33e85649dd`; E0 model 960, conf .25, IoU .7, margin 20.
- Decoder: `clahe_4x` first; only empty boxes reran fresh E13 Zr (10 px margin, tilt correction, ×4 CLAHE + zxing); accepted center checked inside original YOLO box ±5 px.
- First-pass audit (preserved at `results/e16/16a_first_pass_before_inside_filter`): 6,703 raw-empty plus 3 outside-only boxes → corrected 6,706 Zr retries; 20 multi-output boxes had exactly one in-box string. Its 1,049 Zr centers were all still in padded/upscaled crop coordinates (including k552), so none were eligible for final use.
- B baseline: 284 books, 278 automatically location-confirmed books. Motion file copied byte-for-byte.
- Corrected decode totals: Zr attempts 6706, Zr outputs 1051, restored Zr centers outside box 0, decode errors 0, multi-output holds 178, other holds 3.

| offset | scheduled | listed books | location-confirmed | new location | lost base | pair agree | 0372674 | labels | cross-shelf | tier2 | pending | wrong | new unlisted | status complete | pass |
|---:|---:|---:|---:|---:|---:|---:|:---:|---:|---:|---:|---:|---:|---:|:---:|:---:|
| 0 | 868 | 298 | 294 | 13 | 0 | 0.9989 | yes | 12/12 | 0 | 7 | 7 | 0 | 0 | yes | FAIL |
| 1 | 868 | 296 | 290 | 11 | 0 | 0.9989 | yes | 12/12 | 0 | 8 | 8 | 0 | 0 | yes | FAIL |
| 2 | 867 | 297 | 291 | 12 | 0 | 0.9989 | yes | 12/12 | 0 | 8 | 8 | 0 | 0 | yes | FAIL |
| 3 | 867 | 297 | 290 | 11 | 0 | 0.9989 | yes | 12/12 | 0 | 8 | 8 | 0 | 0 | yes | FAIL |
| 4 | 867 | 298 | 293 | 13 | 0 | 0.9989 | yes | 12/12 | 0 | 7 | 8 | 0 | 0 | yes | FAIL |

**16a overall: FAIL.**

Arrival-order self-check: each sampled frame was merged after reverse, rotated, and seeded-shuffle candidate order; all outputs and merge counts matched.
Held multi-output, non-Code128, outside-box, decode-error, and same-spot conflict counts are preserved in `offset_*/result.json` and cache frame records.

## Failure breakdown and corrected-data audit

- The 16a gate failed in every offset: location-confirmed totals were 294, 290, 291, 290, and 293 against 296 required. The 297-book labelable ceiling was verified from non-conflicting E13 track labels. The missing books below separate labeling/position limits from sampled detector misses and decode misses.
- Corrected cache audit: 17,549 boxes, exactly 6,706 Zr attempts, zero frame/box decoder errors, all retained Zr centers restored to original frame coordinates and within their YOLO boxes; all 4,337 scheduled frames had one completed status per offset; motion files matched B byte-for-byte.
- 16b and 16c were not started because 16a failed.

| offset | labelable books without confirmed location, by cause | pending (na2) | pending units |
|---:|---|---:|---|
| 0 | label_or_position_limit: 3 (0152119/0175650/0343454) | 7 | 1370|0395094, 1375|0390028, 1375|0395095, 1390|0395349, 3140|0248921, 3200|0343454, 3315|0149088 |
| 1 | decode_miss_on_detected_box: 2 (0125775/0250937), label_or_position_limit: 5 (0152119/0175650/0300679/0300682/0343454) | 8 | 886|0086290, 1376|0390028, 1376|0395094, 1376|0395095, 1386|0395349, 3141|0248921, 3196|0343454, 3316|0149088 |
| 2 | decode_miss_on_detected_box: 1 (0125775), label_or_position_limit: 5 (0152119/0175650/0300679/0300682/0343454) | 8 | 862|0086290, 1372|0395094, 1372|0395095, 1377|0390028, 1387|0395349, 3142|0248921, 3197|0343454, 3312|0149088 |
| 3 | label_or_position_limit: 6 (0152119/0175650/0300679/0300682/0343454/0395094), decode_miss_on_detected_box: 1 (0191833) | 8 | 878|0086290, 1373|0395094, 1373|0395095, 1378|0390028, 1388|0395349, 3138|0248921, 3198|0343454, 3313|0149088 |
| 4 | label_or_position_limit: 4 (0152119/0175650/0300679/0343454) | 8 | 1374|0390028, 1379|0395095, 1384|0395094, 1389|0395349, 3139|0248921, 3199|0343454, 3314|0149088, 3344|0152735 |
