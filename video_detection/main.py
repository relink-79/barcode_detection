"""Read videos from the project's video directory and scan linear barcodes."""
import argparse
import csv
import math
from pathlib import Path
import sys

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if __package__:
    from .barcode_engine import BarcodeEngine
else:
    from barcode_engine import BarcodeEngine

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".m4v", ".webm"}
WINDOW_NAME = "Video Barcode Detection - q: quit, n: next video"
CSV_FIELDS = ["video", "frame", "video_seconds", "barcode_format", "barcode_text",
              "confidence", "x1", "y1", "x2", "y2"]


def project_path(value):
    path = Path(value).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def find_videos(source):
    if source.is_file() and source.suffix.lower() in VIDEO_EXTENSIONS:
        return [source]
    if source.is_dir():
        return sorted(path for path in source.iterdir()
                      if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS)
    return []


def scan_video(path, engine, output_dir, *, preview=True, max_frames=0):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open video: {path}")
    seen = set()
    frame_number = 0
    detected_frames = 0
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not math.isfinite(fps) or fps <= 0:
        cap.release()
        raise RuntimeError(f"Video has no valid frame rate: {path}")
    csv_path = output_dir / f"{path.name}.scans.csv"
    print(f"[Video] {path.name} | {fps:.2f} FPS | results: {csv_path}")
    quit_all = False
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        with csv_path.open("w", newline="", encoding="utf-8-sig") as result_file:
            writer = csv.DictWriter(result_file, fieldnames=CSV_FIELDS)
            writer.writeheader()
            while not max_frames or frame_number < max_frames:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                # Scan every video frame, independently of the webcam's wall-clock timer.
                annotated, detections = engine.process_frame(frame, force_full_scan=True)
                seconds = frame_number / fps
                frame_number += 1
                detected_frames += bool(detections)
                for detection in detections:
                    text = detection.get("barcode_text")
                    if not text:
                        continue
                    key = (detection["barcode_format"], text)
                    if key in seen:
                        continue
                    seen.add(key)
                    x1, y1, x2, y2 = detection["bbox"]
                    writer.writerow({
                        "video": path.name, "frame": frame_number,
                        "video_seconds": round(seconds, 3),
                        "barcode_format": key[0], "barcode_text": text,
                        "confidence": detection["confidence"],
                        "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                    })
                    result_file.flush()
                    print(f" -> SCANNED at {seconds:.2f}s: [{key[0]}] {text}")
                if preview:
                    height, width = annotated.shape[:2]
                    scale = min(1.0, 1280 / width, 800 / height)
                    display = cv2.resize(annotated, None, fx=scale, fy=scale)
                    cv2.putText(display,
                                f"Frame {frame_number} | {seconds:.1f}s | Unique scans: {len(seen)}",
                                (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 200), 2)
                    cv2.imshow(WINDOW_NAME, display)
                    keypress = cv2.waitKey(1) & 0xFF
                    if keypress in (ord("q"), 27):
                        quit_all = True
                        break
                    if keypress == ord("n"):
                        break
                    if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                        quit_all = True
                        break
    finally:
        cap.release()
    print(f"[Done] {path.name}: {frame_number} frames, "
          f"{detected_frames} frames with detections, {len(seen)} unique barcode values")
    return quit_all


def main():
    parser = argparse.ArgumentParser(description="Scan videos in the project's video folder")
    parser.add_argument("--source", default="video", help="Video file or folder, relative to project root")
    parser.add_argument("--output", default="video_detection/results", help="CSV output folder")
    parser.add_argument("--model", help="Optional alternative .pt model path; must have a barcode class")
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--conf", type=float, default=0.15)
    parser.add_argument("--no-preview", action="store_true", help="Process without opening a window")
    parser.add_argument("--max-frames", type=int, default=0, help="Limit frames per video (0: all)")
    args = parser.parse_args()
    if args.imgsz < 32 or args.imgsz % 32:
        parser.error("--imgsz must be a positive multiple of 32")
    if not 0 < args.conf <= 1:
        parser.error("--conf must be greater than 0 and at most 1")
    if args.max_frames < 0:
        parser.error("--max-frames must be non-negative")
    videos = find_videos(project_path(args.source))
    if not videos:
        parser.error(f"No supported video files found: {project_path(args.source)}")
    model_path = project_path(args.model) if args.model else None
    if model_path is not None and not model_path.is_file():
        parser.error(f"Model file does not exist: {model_path}")
    engine = BarcodeEngine(model_path=model_path, conf_thresh=args.conf, imgsz=args.imgsz)
    failed = False
    try:
        for video in videos:
            try:
                if scan_video(video, engine, project_path(args.output),
                              preview=not args.no_preview, max_frames=args.max_frames):
                    break
            except RuntimeError as error:
                print(f"[Error] {error}", file=sys.stderr)
                failed = True
    finally:
        if not args.no_preview:
            cv2.destroyAllWindows()
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
