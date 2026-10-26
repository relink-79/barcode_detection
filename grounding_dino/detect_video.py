from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import cv2
import imageio_ffmpeg
import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = ROOT / "outputs"


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def summarize_ms(samples: list[float]) -> dict[str, float] | None:
    if not samples:
        return None
    values = np.asarray(samples, dtype=np.float64) * 1000.0
    return {
        "mean_ms": round(float(values.mean()), 3),
        "median_ms": round(float(np.percentile(values, 50)), 3),
        "p95_ms": round(float(np.percentile(values, 95)), 3),
    }


def draw_detections(frame: np.ndarray, detections: list[dict[str, Any]]) -> None:
    for detection in detections:
        x1, y1, x2, y2 = [int(round(v)) for v in detection["xyxy"]]
        color = (0, 0, 255)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        caption = f"{detection['label']} {detection['confidence']:.2f}"
        cv2.putText(
            frame,
            caption,
            (x1, max(24, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2,
            cv2.LINE_AA,
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Detect barcode-like regions in a video with Grounding DINO."
    )
    parser.add_argument("--video", required=True, type=Path, help="Input video path.")
    parser.add_argument(
        "--model-id",
        default="IDEA-Research/grounding-dino-tiny",
        help="Hugging Face model ID. The model is downloaded on first use.",
    )
    parser.add_argument("--prompt", default="a barcode on a book spine")
    parser.add_argument("--box-threshold", type=float, default=0.20)
    parser.add_argument("--text-threshold", type=float, default=0.15)
    parser.add_argument("--stride", type=int, default=1, help="Infer every Nth frame.")
    parser.add_argument(
        "--roi",
        nargs=4,
        type=int,
        metavar=("X1", "Y1", "X2", "Y2"),
        help="Optional crop region in source-frame pixels.",
    )
    parser.add_argument("--min-aspect", type=float, default=2.5)
    parser.add_argument("--max-area-fraction", type=float, default=0.015)
    parser.add_argument("--device", choices=("cuda", "cpu", "auto"), default="cuda")
    parser.add_argument("--min-width-px", type=float, default=30.0)
    parser.add_argument("--min-height-px", type=float, default=8.0)
    parser.add_argument("--output-video", type=Path)
    parser.add_argument("--output-json", type=Path)
    args = parser.parse_args()

    if args.stride < 1:
        parser.error("--stride must be >= 1")
    if (
        args.min_aspect < 0
        or args.max_area_fraction <= 0
        or args.min_width_px < 0
        or args.min_height_px < 0
    ):
        parser.error("filter dimensions/aspect must be >= 0 and max-area-fraction must be > 0")
    if not args.video.is_file():
        raise FileNotFoundError(f"Video not found: {args.video}")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but this PyTorch build cannot use CUDA.")

    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto"
        else args.device
    )
    torch.set_num_threads(min(8, os.cpu_count() or 1))

    output_video = args.output_video or (
        DEFAULT_OUTPUT_DIR / f"{args.video.stem}_grounding_dino.mp4"
    )
    output_json = args.output_json or (
        DEFAULT_OUTPUT_DIR / f"{args.video.stem}_grounding_dino.json"
    )
    if output_video.resolve() == args.video.resolve():
        raise ValueError("Output video must not overwrite the input video.")
    output_video.parent.mkdir(parents=True, exist_ok=True)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    intermediate_video = output_video.with_name(
        f"{output_video.stem}_mp4v_intermediate.mp4"
    )
    intermediate_video.unlink(missing_ok=True)

    start = time.perf_counter()
    processor = AutoProcessor.from_pretrained(args.model_id)
    processor_load_s = time.perf_counter() - start

    start = time.perf_counter()
    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        args.model_id, use_safetensors=True
    ).eval()
    model_load_s = time.perf_counter() - start

    start = time.perf_counter()
    model.to(device)
    model_device_s = time.perf_counter() - start

    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        raise OSError(f"Could not open video: {args.video}")

    source_fps = float(capture.get(cv2.CAP_PROP_FPS))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if source_fps <= 0 or width <= 0 or height <= 0:
        capture.release()
        raise RuntimeError("Could not read video FPS or dimensions.")

    roi = tuple(args.roi) if args.roi else None
    if roi and not (0 <= roi[0] < roi[2] <= width and 0 <= roi[1] < roi[3] <= height):
        capture.release()
        raise ValueError(f"ROI {roi} is outside the {width}x{height} video frame.")

    writer = cv2.VideoWriter(
        str(intermediate_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        source_fps,
        (width, height),
    )
    if not writer.isOpened():
        capture.release()
        raise OSError(f"Could not create video: {intermediate_video}")

    stage_times: dict[str, list[float]] = {
        "preprocess": [],
        "host_to_device": [],
        "model_forward": [],
        "postprocess": [],
        "inference_total": [],
    }
    frames: list[dict[str, Any]] = []
    detected_frames = 0
    raw_candidate_frames = 0
    processed_frames = 0
    frame_index = 0
    loop_start = time.perf_counter()

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break

            if frame_index % args.stride == 0:
                frame_start = time.perf_counter()
                if roi:
                    x1, y1, x2, y2 = roi
                    inference_frame = frame[y1:y2, x1:x2]
                    offset_x, offset_y = x1, y1
                else:
                    inference_frame = frame
                    offset_x = offset_y = 0
                image = Image.fromarray(
                    cv2.cvtColor(inference_frame, cv2.COLOR_BGR2RGB)
                )

                sync(device)
                t0 = time.perf_counter()
                inputs = processor(
                    images=image,
                    text=[[args.prompt]],
                    return_tensors="pt",
                )
                stage_times["preprocess"].append(time.perf_counter() - t0)

                sync(device)
                t0 = time.perf_counter()
                inputs = inputs.to(device)
                sync(device)
                stage_times["host_to_device"].append(time.perf_counter() - t0)

                sync(device)
                t0 = time.perf_counter()
                with torch.inference_mode():
                    outputs = model(**inputs)
                sync(device)
                stage_times["model_forward"].append(time.perf_counter() - t0)

                sync(device)
                t0 = time.perf_counter()
                result = processor.post_process_grounded_object_detection(
                    outputs,
                    inputs.input_ids,
                    threshold=args.box_threshold,
                    text_threshold=args.text_threshold,
                    target_sizes=[(image.height, image.width)],
                    text_labels=[[args.prompt]],
                )[0]
                sync(device)
                stage_times["postprocess"].append(time.perf_counter() - t0)

                raw_detections = []
                detections = []
                for box, score, label in zip(
                    result["boxes"], result["scores"], result["labels"]
                ):
                    bx1, by1, bx2, by2 = [float(v) for v in box.tolist()]
                    bx1, bx2 = bx1 + offset_x, bx2 + offset_x
                    by1, by2 = by1 + offset_y, by2 + offset_y
                    box_width, box_height = bx2 - bx1, by2 - by1
                    row = {
                        "label": str(label),
                        "confidence": float(score.item()),
                        "xyxy": [round(bx1, 2), round(by1, 2), round(bx2, 2), round(by2, 2)],
                    }
                    raw_detections.append(row)
                    area_fraction = (box_width * box_height) / (width * height)
                    if (
                        box_width >= args.min_width_px
                        and box_height >= args.min_height_px
                        and box_width / max(box_height, 1.0) >= args.min_aspect
                        and area_fraction <= args.max_area_fraction
                    ):
                        detections.append(row)

                draw_detections(frame, detections)
                frames.append(
                    {
                        "frame_index": frame_index,
                        "timestamp_s": round(frame_index / source_fps, 3),
                        "raw_candidate_count": len(raw_detections),
                        "detection_count": len(detections),
                        "detections": detections,
                    }
                )
                raw_candidate_frames += bool(raw_detections)
                detected_frames += bool(detections)
                stage_times["inference_total"].append(
                    time.perf_counter() - frame_start
                )
                processed_frames += 1

                if processed_frames % 30 == 0:
                    elapsed = time.perf_counter() - loop_start
                    print(
                        f"processed={processed_frames}/{frame_count} "
                        f"detected_frames={detected_frames} elapsed={elapsed:.1f}s",
                        flush=True,
                    )

            writer.write(frame)
            frame_index += 1
    finally:
        capture.release()
        writer.release()

    frame_loop_s = time.perf_counter() - loop_start
    if frame_index == 0:
        intermediate_video.unlink(missing_ok=True)
        raise RuntimeError("The video contained no decodable frames.")

    encode_start = time.perf_counter()
    ffmpeg_command = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(intermediate_video),
        "-i",
        str(args.video),
        "-map",
        "0:v:0",
        "-map",
        "1:a?",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-shortest",
        "-movflags",
        "+faststart",
        str(output_video),
    ]
    try:
        encoded = subprocess.run(ffmpeg_command, capture_output=True, text=True)
        if encoded.returncode != 0:
            raise RuntimeError(f"H.264 encoding failed:\n{encoded.stderr}")
    finally:
        intermediate_video.unlink(missing_ok=True)
    encode_s = time.perf_counter() - encode_start

    end_to_end_s = frame_loop_s + encode_s
    metadata = {
        "video": str(args.video),
        "output_video": str(output_video),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "torch": torch.__version__,
        "transformers": __import__("transformers").__version__,
        "model_id": args.model_id,
        "prompt": args.prompt,
        "thresholds": {"box": args.box_threshold, "text": args.text_threshold},
        "candidate_filter": {
            "roi_xyxy": list(roi) if roi else None,
            "min_width_px": args.min_width_px,
            "min_height_px": args.min_height_px,
            "min_width_to_height_ratio": args.min_aspect,
            "max_box_area_fraction": args.max_area_fraction,
        },
        "source": {
            "width": width,
            "height": height,
            "fps": source_fps,
            "frame_count_reported": frame_count,
            "frame_count_decoded": frame_index,
            "duration_s": round(frame_index / source_fps, 3),
            "stride": args.stride,
        },
        "processing": {
            "frames_inferred": processed_frames,
            "frames_with_raw_candidates": int(raw_candidate_frames),
            "frames_with_detections": int(detected_frames),
            "frame_loop_s": round(frame_loop_s, 3),
            "inference_fps": round(processed_frames / max(frame_loop_s, 1e-9), 3),
            "h264_encode_s": round(encode_s, 3),
            "end_to_end_fps": round(processed_frames / max(end_to_end_s, 1e-9), 3),
            "processor_load_s": round(processor_load_s, 3),
            "model_load_s": round(model_load_s, 3),
            "model_device_transfer_s": round(model_device_s, 3),
            "stage_summary": {
                name: summarize_ms(samples) for name, samples in stage_times.items()
            },
        },
        "frames": frames,
    }
    output_json.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"device={device} model={args.model_id}")
    print(
        f"decoded={frame_index}/{frame_count} frames; inferred={processed_frames}; "
        f"detections in {detected_frames} frames"
    )
    print(
        f"inference FPS={metadata['processing']['inference_fps']}; "
        f"end-to-end FPS={metadata['processing']['end_to_end_fps']}"
    )
    for stage in ("preprocess", "host_to_device", "model_forward", "postprocess", "inference_total"):
        print(f"{stage}: {summarize_ms(stage_times[stage])}")
    print(f"annotated video: {output_video}")
    print(f"timing and detection JSON: {output_json}")


if __name__ == "__main__":
    main()
