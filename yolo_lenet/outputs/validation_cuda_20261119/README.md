# Full-video YOLO + LENet run

Input: `20261107.mp4`. Fresh YOLO inference on all 2 processed frames, stride 1. Cached localization results were not used. Every failed 1D crop receives LENet restoration and matching ZXing decoding, with a horizontal fallback. No target-video training was performed.

- `20261107_yolo_lenet.mp4`: native-resolution source video with restored barcode regions, detection boxes and decoding status.
- `20261107_original_vs_lenet.mp4`: full source video shown side by side, with original / restored / decoder-view crop panels. When there are more than four regions, the panels cycle to show the others.
- `frames.jsonl`: all per-frame detections, restoration status, decoded responses and processing timings.
- `decoded_observations.csv`: every valid decoder response, with short ITF responses explicitly marked unconfirmed.
- `decoded_crops/`: lossless source, restored and decoder-input images for returned candidates.
- `summary.json`: counts, configuration, provenance, timings and complete output-video frame-count checks.

The source is 137.94 seconds long. Source timestamps are displayed in both videos. Original audio is copied when present and compatible with MP4. Orange means detected but unreadable; cyan means a decoded candidate after restoration; green means decoded from the original crop; purple marks an unconfirmed short ITF response. None of the payloads have been independently matched to physical barcode labels.

Processed 2 frames in 1.17 seconds on NVIDIA GeForce RTX 5060 Ti; this is not a Jetson timing measurement. Original decoded crop observations: 0; LENet decoded crop observations: 1 (includes unconfirmed responses). See `decoder_candidates` in the JSON for repetition counts.

Both full MP4 outputs were reopened and every frame was decoded to verify the frame counts and dimensions.
