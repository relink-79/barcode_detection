"""Run fresh YOLO + original decoding + LENet fallback on every source frame and save videos."""

from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import os
import platform
import subprocess
import time
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
import torch

if __package__:
    from .lenet_utils import ROOT, decode, load_model, restore, sha256, write_image
else:
    from lenet_utils import ROOT, decode, load_model, restore, sha256, write_image

ORANGE = (0, 165, 255)
GREEN = (80, 230, 100)
CYAN = (255, 220, 40)
PURPLE = (220, 130, 220)
BLUE = (255, 150, 80)


class VideoEncoder:
    def __init__(self, path, size, fps, source, start_seconds, duration):
        self.path = path
        self.frames = 0
        self.log = path.with_suffix(".encode.log").open("w", encoding="utf-8")
        width, height = size
        command = [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y",
                   "-f", "rawvideo", "-pix_fmt", "bgr24", "-s:v", f"{width}x{height}",
                   "-r", f"{fps:.12f}", "-i", "pipe:0",
                   "-ss", f"{start_seconds:.9f}", "-t", f"{duration:.9f}", "-i", str(source),
                   "-map", "0:v:0", "-map", "1:a:0?", "-c:v", "libx264", "-preset", "veryfast",
                   "-crf", "16", "-threads", "2", "-pix_fmt", "yuv420p", "-c:a", "copy",
                   "-movflags", "+faststart", str(path)]
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                        stderr=self.log, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))

    def write(self, frame):
        try:
            self.process.stdin.write(np.ascontiguousarray(frame).tobytes())
        except BrokenPipeError as error:
            raise RuntimeError(f"Encoding failed; see {self.path.with_suffix('.encode.log')}") from error
        self.frames += 1

    def close(self):
        if self.process.stdin:
            self.process.stdin.close()
        code = self.process.wait(timeout=120)
        self.log.close()
        if code:
            raise RuntimeError(f"FFmpeg exited {code}: {self.path}")


def text(image, value, position, scale=.55, color=(235, 235, 235), thickness=1):
    cv2.putText(image, value, position, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def status_color(item, before=False):
    if item["class"] != "1D":
        return BLUE
    codes = item["original_codes"] if before else item["final_codes"]
    if not codes:
        return ORANGE
    if any(code["format"] == "ITF" and len(code["text"]) < 6 for code in codes):
        return PURPLE
    return GREEN if item["original_codes"] else CYAN


def draw_boxes(image, items, before=False):
    canvas = image.copy()
    for item in items:
        x1, y1, x2, y2 = map(int, item["xyxy"])
        color = status_color(item, before)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        codes = item["original_codes"] if before else item["final_codes"]
        label = f"ID {item['id']:02d}"
        if codes:
            label += " " + codes[0]["text"][:20]
        elif item["class"] == "2D":
            label += " 2D"
        width = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, .48, 1)[0][0] + 8
        tx, ty = max(0, x1 - 4), max(23, y1 - 6)
        cv2.rectangle(canvas, (tx, ty - 20), (min(image.shape[1], tx + width), ty + 4), (18, 18, 18), -1)
        text(canvas, label, (tx + 3, ty), .48, color)
    return canvas


def decoder_image(image, codes):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    big = cv2.resize(gray, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
    variant = codes[0]["variants"][0] if codes else "clahe_4x"
    if variant == "color":
        return image
    if variant == "gray":
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    if variant == "clahe_4x":
        big = cv2.createCLAHE(2.0, (8, 8)).apply(big)
    elif variant == "otsu_4x":
        big = cv2.threshold(big, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    elif variant == "unsharp_4x":
        big = cv2.addWeighted(big, 1.6, cv2.GaussianBlur(big, (0, 0), 1), -.6, 0)
    return cv2.cvtColor(big, cv2.COLOR_GRAY2BGR)


def fit_crop(canvas, crop, x, y, width, height):
    if crop.shape[0] > crop.shape[1]:
        crop = cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE)
    scale = min((width - 12) / crop.shape[1], (height - 8) / crop.shape[0])
    view = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    xx, yy = x + (width - view.shape[1]) // 2, y + (height - view.shape[0]) // 2
    canvas[yy:yy + view.shape[0], xx:xx + view.shape[1]] = view


def compare_canvas(before, after, items, frame_index, seconds, counts, values, fps):
    canvas = np.full((1080, 1920, 3), 28, np.uint8)
    text(canvas, "ORIGINAL + YOLO", (15, 28), .75)
    text(canvas, "LENet restored barcode regions + decoding", (975, 28), .75)
    canvas[40:580, :960] = cv2.resize(before, (960, 540), interpolation=cv2.INTER_AREA)
    canvas[40:580, 960:] = cv2.resize(after, (960, 540), interpolation=cv2.INTER_AREA)
    text(canvas, f"Frame {frame_index} | source {seconds:6.2f}s | current detections {len(items)} | restored crop observations {counts['restored_crops']}", (15, 607), .59)
    text(canvas, "Orange: unread | Cyan: LENet decoded candidate | Green: original decoded | Purple: short unconfirmed ITF", (15, 630), .52)
    linear = [item for item in items if item["class"] == "1D"]
    linear.sort(key=lambda item: item["xyxy"][0])
    offset = (frame_index // max(1, round(fps / 2))) * 4
    selection = [item for item in linear if item["final_codes"]][:4]
    selected_ids = {item["id"] for item in selection}
    for index in range(len(linear)):
        if len(selection) >= 4:
            break
        item = linear[(offset + index) % len(linear)]
        if item["id"] not in selected_ids:
            selection.append(item)
            selected_ids.add(item["id"])
    for index, item in enumerate(selection):
        x, y = index % 2 * 960, 644 + index // 2 * 208
        value = item["final_codes"][0]["text"] if item["final_codes"] else "unread"
        label = f"ID {item['id']:02d} | confidence {item['confidence']:.2f} | {item['stage']} | {value}"
        text(canvas, label, (x + 10, y + 20), .52, status_color(item))
        for col, (title, crop) in enumerate([("Original crop", item["original_image"]),
                                             ("LENet" if item["lenet_applied"] else "Original passed through", item["restored_image"]),
                                             ("Decoder view", item["decoder_image"])]):
            text(canvas, title, (x + col * 320 + 10, y + 43), .45)
            fit_crop(canvas, crop, x + col * 320, y + 48, 320, 152)
        cv2.rectangle(canvas, (x, y), (x + 959, y + 207), (80, 80, 80), 1)
    if not linear:
        text(canvas, "No 1D barcode detections in this source frame.", (35, 710), .8)
        text(canvas, "Every selected source frame is processed with fresh detections.", (35, 750), .6)
    history = [entry for entry in values.values() if not entry["short_unconfirmed"]]
    if history:
        latest = max(history, key=lambda entry: entry["last_frame"])
        banner = f"LAST CANDIDATE: {latest['text']} ({latest['format']}) | observed in {len(latest['frame_indices'])} frames | ground truth unverified"
        cv2.rectangle(canvas, (0, 1045), (1919, 1079), (15, 70, 65), -1)
        text(canvas, banner, (12, 1070), .62, CYAN)
    return canvas


def verify_video(path, expected_frames, expected_size, fps):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open encoded video: {path}")
    actual_size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    reported = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    output_fps = cap.get(cv2.CAP_PROP_FPS)
    decoded = 0
    while cap.grab():
        decoded += 1
    cap.release()
    assert actual_size == expected_size, (actual_size, expected_size)
    assert decoded == expected_frames == reported, (decoded, expected_frames, reported)
    assert abs(output_fps - fps) < .01
    return {"size": list(actual_size), "frames_reported": reported, "frames_decoded": decoded, "fps": output_fps, "passed": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True, help="Input video path")
    parser.add_argument("--model", type=Path, default=ROOT / "models/yolom_640_0.pt")
    parser.add_argument("--lenet-weights", type=Path, default=ROOT / "models/LENet.pth")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/run")
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--confidence", type=float, default=.25)
    parser.add_argument("--iou", type=float, default=.7)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    args = parser.parse_args()
    for label, path in (("Video", args.video), ("YOLO model", args.model), ("LENet weights", args.lenet_weights)):
        if not path.is_file():
            parser.error(f"{label} file not found: {path}. See yolo_lenet/README.md.")
    if args.imgsz < 32 or args.imgsz % 32:
        parser.error("--imgsz must be a positive multiple of 32")
    if not 0 < args.confidence <= 1 or not 0 < args.iou <= 1:
        parser.error("--confidence and --iou must be greater than 0 and at most 1")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable; install CUDA-enabled PyTorch or use --device cpu")
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "frames.jsonl").exists():
        parser.error("Output already contains a run. Choose a new --output directory.")
    if args.start_frame < 0 or args.max_frames < 0:
        parser.error("Frame limits must be nonnegative")
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "outputs/ultralytics_config"))
    from ultralytics import YOLO
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    detector = YOLO(str(args.model), task="detect")
    if set(detector.names.values()) != {"1D", "2D"}:
        parser.error("YOLO + LENet requires a BarBeR model with 1D and 2D classes; see README.md")

    def predict(frame):
        return detector.predict(frame, imgsz=args.imgsz, conf=args.confidence, iou=args.iou,
                                rect=False, device=str(device), verbose=False)[0]

    predict(np.zeros((args.imgsz, args.imgsz, 3), np.uint8))
    assert next(detector.model.parameters()).dtype == torch.float32
    torch.set_num_threads(1)
    lenet = load_model(args.lenet_weights, device)
    for _ in range(8):
        restore(lenet, np.full((128, 256, 3), 128, np.uint8), device)
    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot read video: {args.video}")
    width, height = int(cap.get(3)), int(cap.get(4))
    fps, total = float(cap.get(5)), int(cap.get(7))
    expected = min(args.max_frames or total, total - args.start_frame)
    if expected <= 0 or not math.isfinite(fps) or fps <= 0 or width <= 0 or height <= 0:
        cap.release()
        parser.error("Invalid video metadata or --start-frame is outside the video")
    if width % 2 or height % 2:
        cap.release()
        parser.error("H.264 output requires an input video with even width and height")
    if args.start_frame:
        cap.set(cv2.CAP_PROP_POS_FRAMES, args.start_frame)
    names = {"restored": args.output / f"{args.video.stem}_yolo_lenet.mp4",
             "comparison": args.output / f"{args.video.stem}_original_vs_lenet.mp4"}
    if args.video.resolve() in {path.resolve() for path in names.values()}:
        cap.release()
        parser.error("Output must not overwrite the source video; choose another --output directory")
    writers = {key: VideoEncoder(path, (width, height) if key == "restored" else (1920, 1080), fps,
                                args.video, args.start_frame / fps, expected / fps) for key, path in names.items()}
    counts = collections.Counter({key: 0 for key in ["frames_processed", "frames_with_detections", "detections_1D", "detections_2D",
                                                    "original_decoder_calls", "original_decoded_observations", "restored_crops",
                                                    "lenet_forward_calls", "lenet_decoder_calls", "lenet_decoded_observations",
                                                    "frames_with_original_decode", "frames_with_lenet_decode"]})
    values = {}
    frame_timings = []
    started = last_log = time.perf_counter()
    jsonl = (args.output / "frames.jsonl").open("w", encoding="utf-8")
    hits_file = (args.output / "decoded_observations.csv").open("w", newline="", encoding="utf-8-sig")
    hit_fields = ["frame_index", "timestamp_s", "region_id", "stage", "format", "text", "short_unconfirmed", "crop_xyxy", "variants"]
    hits_writer = csv.DictWriter(hits_file, fieldnames=hit_fields)
    hits_writer.writeheader()
    print(json.dumps({"starting": str(args.video), "source_frames": total, "frames_to_process": expected, "fresh_yolo": True,
                      "gpu": device_name, "outputs": {key: str(path) for key, path in names.items()}}), flush=True)
    try:
        for number in range(expected):
            frame_index = args.start_frame + number
            tick = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f"Source ended unexpectedly at frame {frame_index}")
            pred_start = time.perf_counter()
            result = predict(frame)
            boxes = result.boxes.xyxy.cpu().tolist()
            confidences = result.boxes.conf.cpu().tolist()
            class_ids = result.boxes.cls.cpu().tolist()
            inference_ms = (time.perf_counter() - pred_start) * 1000
            restored_frame = frame.copy()
            items = []
            for region_index, (box, confidence, class_id) in enumerate(zip(boxes, confidences, class_ids)):
                box = [round(value, 2) for value in box]
                cls = result.names[int(class_id)]
                x1, y1, x2, y2 = box
                a, b = max(0, math.floor(x1) - 20), max(0, math.floor(y1) - 20)
                c, d = min(width, math.ceil(x2) + 20), min(height, math.ceil(y2) + 20)
                if c <= a or d <= b:
                    continue
                item = {"id": region_index + 1, "class": cls, "confidence": round(confidence, 5), "xyxy": box,
                        "crop_xyxy": [a, b, c, d], "original_codes": [], "final_codes": [], "lenet_applied": False,
                        "stage": "2D not decoded", "restore_forward_ms": [], "decode_ms": 0.0}
                counts[f"detections_{cls}"] += 1
                if cls == "1D":
                    crop = frame[b:d, a:c].copy()
                    original_codes, decode_ms, calls = decode(crop, crop.shape)
                    counts["original_decoder_calls"] += calls
                    item["original_codes"] = original_codes
                    item["decode_ms"] += decode_ms
                    if original_codes:
                        final_codes, shown, view = original_codes, crop, crop
                        item["stage"] = "original decoded"
                        counts["original_decoded_observations"] += 1
                    else:
                        item["lenet_applied"] = True
                        counts["restored_crops"] += 1
                        native, timing = restore(lenet, crop, device)
                        item["restore_forward_ms"].append(timing["forward_ms"])
                        counts["lenet_forward_calls"] += 1
                        final_codes, ms, calls = decode(native, crop.shape)
                        item["decode_ms"] += ms
                        counts["lenet_decoder_calls"] += calls
                        shown, view = native, native
                        item["stage"] = "LENet native"
                        if not final_codes and crop.shape[0] > crop.shape[1]:
                            horizontal = cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE)
                            alternative, timing = restore(lenet, horizontal, device)
                            item["restore_forward_ms"].append(timing["forward_ms"])
                            counts["lenet_forward_calls"] += 1
                            alternative_codes, ms, calls = decode(alternative, horizontal.shape)
                            item["decode_ms"] += ms
                            counts["lenet_decoder_calls"] += calls
                            if alternative_codes:
                                final_codes, view = alternative_codes, alternative
                                shown = cv2.rotate(alternative, cv2.ROTATE_90_COUNTERCLOCKWISE)
                                item["stage"] = "LENet horizontal"
                        if final_codes:
                            counts["lenet_decoded_observations"] += 1
                    item["final_codes"] = final_codes
                    item.update({"original_image": crop, "restored_image": shown, "decoder_image": decoder_image(view, final_codes)})
                    restored_frame[b:d, a:c] = shown
                    for code in final_codes:
                        short = code["format"] == "ITF" and len(code["text"]) < 6
                        key = (code["format"], code["text"])
                        if key not in values:
                            values[key] = {"format": key[0], "text": key[1], "first_frame": frame_index,
                                           "first_time_s": frame_index / fps, "frame_indices": set(), "short_unconfirmed": short,
                                           "stages": set()}
                            print(json.dumps({"new_decoder_candidate": {"text": key[1], "format": key[0], "frame_index": frame_index,
                                                                      "time_s": frame_index / fps, "short_unconfirmed": short}}, ensure_ascii=True), flush=True)
                        entry = values[key]
                        entry["frame_indices"].add(frame_index)
                        entry["last_frame"] = frame_index
                        entry["stages"].add(item["stage"])
                        hits_writer.writerow({"frame_index": frame_index, "timestamp_s": round(frame_index / fps, 6),
                                              "region_id": item["id"], "stage": item["stage"], "format": key[0], "text": key[1],
                                              "short_unconfirmed": short, "crop_xyxy": json.dumps(item["crop_xyxy"]),
                                              "variants": json.dumps(code["variants"])})
                        stem = f"f{frame_index:06d}_id{item['id']:02d}"
                        for suffix, image in [("original", crop), ("lenet", shown), ("decoder", item["decoder_image"])]:
                            write_image(args.output / "decoded_crops" / f"{stem}_{suffix}.png", image)
                items.append(item)
            before = draw_boxes(frame, items, before=True)
            after = draw_boxes(restored_frame, items)
            current_recovered = [item for item in items if item["final_codes"] and not item["original_codes"]]
            counts["frames_with_detections"] += bool(items)
            counts["frames_with_original_decode"] += any(item["original_codes"] for item in items)
            counts["frames_with_lenet_decode"] += bool(current_recovered)
            comparison = compare_canvas(before, after, items, frame_index, frame_index / fps, counts, values, fps)
            hud_top = max(0, height - 90)
            cv2.rectangle(after, (0, hud_top), (width, height), (22, 22, 22), -1)
            text(after, f"YOLO + LENet | frame {frame_index}/{total - 1} | source {frame_index / fps:.2f}s | detections {len(items)}", (15, hud_top + 27), .65)
            text(after, "Orange: unread | Cyan: restored decoded candidate | Green: original decoded | Purple: unconfirmed short ITF", (15, hud_top + 53), .54)
            good_values = [entry for entry in values.values() if not entry["short_unconfirmed"]]
            if good_values:
                latest = max(good_values, key=lambda entry: entry["last_frame"])
                text(after, f"Last candidate: {latest['text']} ({latest['format']}), {len(latest['frame_indices'])} frames; ground truth unverified", (15, hud_top + 78), .58, CYAN)
            writers["restored"].write(after)
            writers["comparison"].write(comparison)
            if current_recovered or number in {0, expected - 1}:
                write_image(args.output / "frames" / f"frame_{frame_index:06d}_comparison.png", comparison)
            serialized = [{key: value for key, value in item.items() if not key.endswith("_image")} for item in items]
            elapsed_ms = (time.perf_counter() - tick) * 1000
            jsonl.write(json.dumps({"frame_index": frame_index, "timestamp_s": frame_index / fps,
                                    "fresh_yolo_ms": inference_ms, "pipeline_frame_ms": elapsed_ms, "regions": serialized}, ensure_ascii=False) + "\n")
            frame_timings.append({"yolo_ms": inference_ms, "pipeline_ms": elapsed_ms})
            counts["frames_processed"] += 1
            if time.perf_counter() - last_log > 10:
                jsonl.flush()
                hits_file.flush()
                elapsed = time.perf_counter() - started
                print(json.dumps({"frames": counts["frames_processed"], "total": expected,
                                  "progress_percent": round(100 * counts["frames_processed"] / expected, 1),
                                  "detections_1D": counts["detections_1D"], "lenet_decoded": counts["lenet_decoded_observations"],
                                  "pipeline_fps": round(counts["frames_processed"] / elapsed, 2), "elapsed_s": round(elapsed, 1)}), flush=True)
                last_log = time.perf_counter()
    finally:
        cap.release()
        jsonl.close()
        hits_file.close()
        for writer in writers.values():
            writer.close()
    elapsed = time.perf_counter() - started
    print(json.dumps({"encoding_finished": True, "checking_all_output_frames": counts["frames_processed"]}), flush=True)
    verification = {key: verify_video(path, expected, (width, height) if key == "restored" else (1920, 1080), fps)
                    for key, path in names.items()}
    value_rows = [{**entry, "frame_indices": sorted(entry["frame_indices"]), "stages": sorted(entry["stages"]),
                   "distinct_frame_count": len(entry["frame_indices"]), "ground_truth_verified": False} for entry in values.values()]
    summary = {"video": str(args.video.resolve()), "fresh_yolo_on_every_frame": True, "cached_detections_used": False,
               "source_frames": total, "start_frame": args.start_frame, "frames_processed": counts["frames_processed"],
               "fps": fps, "source_duration_s": total / fps, "model": str(args.model.resolve()), "model_sha256": sha256(args.model),
               "lenet_weights_sha256": sha256(args.lenet_weights),
               "configuration": {"imgsz": args.imgsz, "confidence": args.confidence, "iou": args.iou, "rect": False,
                                 "margin": 20, "precision": "FP32", "device": str(device), "frame_stride": 1,
                                 "restoration": "Original decode first; LENet on failed linear crops; horizontal fallback if native restoration remains unreadable.",
                                 "decoder": "Seven matching ZXing linear-barcode variants, including 4x CLAHE; only valid responses.",
                                 "comparison_display": "Original vs restored full frame and up to four crop triplets; gallery cycles when more than four regions are detected.",
                                 "audio": "Source audio copied when present and compatible with MP4."},
               "counts": dict(counts), "decoder_candidates": value_rows,
               "timing": {"wall_s": elapsed, "pipeline_fps": counts["frames_processed"] / elapsed,
                          "mean_yolo_ms": float(np.mean([row["yolo_ms"] for row in frame_timings])),
                          "median_pipeline_frame_ms": float(np.median([row["pipeline_ms"] for row in frame_timings]))},
               "environment": {"gpu": device_name, "torch": torch.__version__, "opencv": cv2.__version__, "platform": platform.platform()},
               "outputs": {key: str(path.resolve()) for key, path in names.items()}, "output_verification": verification,
               "limits": ["Desktop processing, not measured on Jetson.", "Detection observations include repetitions and possibly false detections.",
                          "Decoder payloads are candidates without supplied ground-truth labels. Short ITF responses are marked unconfirmed.",
                          "Only barcode crops are restored; source background is retained at native video resolution."]}
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    readme = f"""# Full-video YOLO + LENet run

Input: `{args.video.name}`. Fresh YOLO inference on all {counts['frames_processed']} processed frames, stride 1. Cached localization results were not used. Every failed 1D crop receives LENet restoration and matching ZXing decoding, with a horizontal fallback. No target-video training was performed.

- `{names["restored"].name}`: native-resolution source video with restored barcode regions, detection boxes and decoding status.
- `{names["comparison"].name}`: full source video shown side by side, with original / restored / decoder-view crop panels. When there are more than four regions, the panels cycle to show the others.
- `frames.jsonl`: all per-frame detections, restoration status, decoded responses and processing timings.
- `decoded_observations.csv`: every valid decoder response, with short ITF responses explicitly marked unconfirmed.
- `decoded_crops/`: lossless source, restored and decoder-input images for returned candidates.
- `summary.json`: counts, configuration, provenance, timings and complete output-video frame-count checks.

The source is {total / fps:.2f} seconds long. Source timestamps are displayed in both videos. Original audio is copied when present and compatible with MP4. Orange means detected but unreadable; cyan means a decoded candidate after restoration; green means decoded from the original crop; purple marks an unconfirmed short ITF response. None of the payloads have been independently matched to physical barcode labels.

Processed {counts['frames_processed']} frames in {elapsed:.2f} seconds on {summary['environment']['gpu']}; this is not a Jetson timing measurement. Original decoded crop observations: {counts['original_decoded_observations']}; LENet decoded crop observations: {counts['lenet_decoded_observations']} (includes unconfirmed responses). See `decoder_candidates` in the JSON for repetition counts.

Both full MP4 outputs were reopened and every frame was decoded to verify the frame counts and dimensions.
"""
    (args.output / "README.md").write_text(readme, encoding="utf-8")
    print(json.dumps({"completed": str(args.output), "counts": dict(counts), "candidates": value_rows,
                      "timing": summary["timing"], "verification": verification}, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
