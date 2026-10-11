import cv2
import time
import winsound
import argparse
from threading import Lock, Thread
from barcode_engine import BarcodeEngine

_beep_lock = Lock()


def play_beep():
    if not _beep_lock.acquire(blocking=False):
        return
    try:
        winsound.Beep(2000, 150)
    except Exception:
        pass
    finally:
        _beep_lock.release()

def main():
    parser = argparse.ArgumentParser(description='Linear barcode scanner')
    parser.add_argument('--imgsz', type=int, default=1280,
                        help='YOLO input size (1280 default; lower values run faster)')
    parser.add_argument('--conf', type=float, default=0.15,
                        help='Minimum detection confidence (default: 0.15)')
    args = parser.parse_args()
    if args.imgsz < 32 or args.imgsz % 32:
        parser.error('--imgsz must be a positive multiple of 32')
    if not 0 < args.conf <= 1:
        parser.error('--conf must be greater than 0 and at most 1')
    print("=" * 60)
    print(" [YOLOv8s Barcode Detector Desktop Application]")
    print(" - Press 'q' or 'ESC' to exit")
    print(" - Press 'c' to clear history")
    print("=" * 60)

    # Initialize Engine
    engine = BarcodeEngine(conf_thresh=args.conf, imgsz=args.imgsz)

    # Open Camera (Device Index 0)
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        print("[Error] Could not open camera (index 0). Trying index 1...")
        cap = cv2.VideoCapture(1)
        if not cap.isOpened():
            print("[Error] No webcam found. Please check camera connections.")
            return

    # Camera resolution set
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    print(f"[Camera] {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
          f"{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))} | "
          f"YOLO imgsz={args.imgsz}, conf={args.conf}")

    recent_scans = {}
    scan_history = []

    fps_start_time = time.perf_counter()
    fps_frame_count = 0
    fps = 0.0

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            print("[Warning] Failed to grab frame from camera.")
            time.sleep(0.1)
            continue

        # Run Barcode Engine
        annotated_frame, detections = engine.process_frame(frame)
        now = time.monotonic()
        recent_scans = {key: stamp for key, stamp in recent_scans.items()
                        if now - stamp < 1.5}
        beep_needed = False

        # Process detected barcodes
        for det in detections:
            val = det.get("barcode_text")
            fmt = det.get("barcode_format")
            if val:
                key = f"{fmt}:{val}"
                # Debounce each barcode independently for 1.5 seconds.
                if key not in recent_scans:
                    beep_needed = True
                    recent_scans[key] = now
                    scan_entry = f"[{det['timestamp']}] [{fmt}] {val}"
                    print(f" -> SCANNED: {scan_entry}")
                    scan_history.append(scan_entry)

        if beep_needed:
            Thread(target=play_beep, daemon=True).start()
        fps_frame_count += 1
        measured_at = time.perf_counter()
        if measured_at - fps_start_time >= 1.0:
            fps = fps_frame_count / (measured_at - fps_start_time)
            fps_frame_count = 0
            fps_start_time = measured_at

        # Draw HUD Header on Frame
        h, w, _ = annotated_frame.shape
        cv2.rectangle(annotated_frame, (0, 0), (w, 50), (20, 20, 20), -1)
        
        status_text = f"YOLOv8s Barcode Detector | FPS: {fps:.1f} | Scanned Total: {len(scan_history)}"
        cv2.putText(annotated_frame, status_text, (15, 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 200), 2, cv2.LINE_AA)
        timing = engine.last_timings
        cv2.putText(annotated_frame,
                    f"YOLO: {timing.get('inference_ms', 0):.0f} ms | Decode: {timing.get('decode_ms', 0):.0f} ms",
                    (15, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)

        decoded_count = sum(bool(d.get('barcode_text')) for d in detections)
        if decoded_count:
            scan_status = f"BARCODE READ: {decoded_count}"
            status_color = (0, 255, 128)
        elif detections:
            scan_status = "BARCODE FOUND - reading failed; hold steady / move closer"
            status_color = (0, 165, 255)
        else:
            scan_status = "NO BARCODE FOUND - move closer / check focus"
            status_color = (0, 165, 255)
        cv2.putText(annotated_frame, scan_status, (15, 102),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)

        # Draw Latest Barcode Result Overlay at bottom
        if scan_history:
            latest = scan_history[-1]
            cv2.rectangle(annotated_frame, (0, h - 45), (w, h), (10, 40, 10), -1)
            cv2.putText(annotated_frame, f"LATEST: {latest}", (15, h - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 100), 2, cv2.LINE_AA)

        cv2.imshow("YOLOv8s Barcode Detector - Camera Feed", annotated_frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:  # 'q' or ESC
            break
        elif key == ord('c'):
            scan_history.clear()
            recent_scans.clear()
            print("[Info] Scan history cleared.")

    cap.release()
    cv2.destroyAllWindows()
    print("[Info] Application closed safely.")

if __name__ == "__main__":
    main()
