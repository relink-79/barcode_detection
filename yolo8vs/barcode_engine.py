import os
import logging
import time
import requests
import cv2
import numpy as np
from threading import Lock

try:
    from ultralytics import YOLO
    ULTRALYTICS_AVAILABLE = True
except ImportError:
    ULTRALYTICS_AVAILABLE = False

try:
    import zxingcpp
    ZXING_AVAILABLE = True
except ImportError:
    ZXING_AVAILABLE = False

MODEL_URL = "https://huggingface.co/Piero2411/YOLOV8s-Barcode-Detection/resolve/main/YOLOV8s_Barcode_Detection.pt"
MODEL_FILENAME = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              "models", "YOLOV8s_Barcode_Detection.pt")
logger = logging.getLogger(__name__)

def download_model_if_needed(model_path=MODEL_FILENAME):
    model_path = os.path.abspath(os.fspath(model_path))
    if os.path.exists(model_path) and os.path.getsize(model_path) > 1000000:
        print(f"[BarcodeEngine] Found existing model file: {model_path}")
        return model_path
    
    print(f"[BarcodeEngine] Downloading YOLOv8s Barcode model from Hugging Face...")
    temporary_path = model_path + ".part"
    try:
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        with requests.get(MODEL_URL, stream=True, timeout=30) as response:
            response.raise_for_status()
            with open(temporary_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
        if os.path.getsize(temporary_path) <= 1000000:
            raise ValueError("Downloaded model is incomplete or invalid")
        os.replace(temporary_path, model_path)
        print(f"[BarcodeEngine] Model downloaded successfully to {model_path}")
        return model_path
    except Exception as e:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)
        print(f"[BarcodeEngine] Warning: Could not download Hugging Face model: {e}")
        raise RuntimeError(f"Could not download the barcode detection model to {model_path}") from e

class BarcodeEngine:
    def __init__(self, model_path=None, conf_thresh=0.15, full_scan_interval=0.5, imgsz=1280):
        if not ULTRALYTICS_AVAILABLE:
            raise RuntimeError("ultralytics is missing. Run with the project's .venv Python.")
        self.conf_thresh = conf_thresh
        self.imgsz = imgsz
        self.full_scan_interval = max(0.0, full_scan_interval)
        self._last_full_scan = float('-inf')
        self._lock = Lock()
        self.last_timings = {}
        self._reported_errors = set()
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        if model_path is None:
            model_path = download_model_if_needed()
        
        self.model_path = model_path
        print(f"[BarcodeEngine] Loading YOLO model: {self.model_path}")
        if ULTRALYTICS_AVAILABLE:
            self.model = YOLO(self.model_path)
            self.barcode_classes = [
                cls for cls, name in self.model.names.items()
                if name.lower().replace('_', '').replace(' ', '') == 'barcode'
            ]
            if not self.barcode_classes:
                raise ValueError("The model must contain a barcode class")
        else:
            self.model = None

        # Initialize OpenCV decoders
        try:
            self.cv_barcode_detector = cv2.barcode.BarcodeDetector()
        except AttributeError:
            self.cv_barcode_detector = None

        if not ZXING_AVAILABLE and self.cv_barcode_detector is None:
            raise RuntimeError("No barcode decoder is available. Install zxing-cpp.")
        if not ZXING_AVAILABLE:
            logger.warning("zxing-cpp is missing; OpenCV supports fewer barcode formats.")

    def _report_decoder_error(self, decoder, error):
        if decoder not in self._reported_errors:
            self._reported_errors.add(decoder)
            logger.warning("%s barcode decoding failed: %s", decoder, error)

    def enhance_roi(self, roi):
        """Enhance cropped ROI for better barcode decoding rates."""
        if roi is None or roi.size == 0:
            return
        
        yield roi
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if len(roi.shape) == 3 else roi
        yield gray
        
        # Adaptive Threshold
        thresh = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
        )
        yield thresh
        
        # Contrast stretch
        yield self._clahe.apply(gray)

        # Keep quiet zones around cropped bars and enlarge small camera ROIs.
        scale = min(3.0, 1200 / max(gray.shape))
        if scale > 1.0:
            enlarged = cv2.resize(gray, None, fx=scale, fy=scale,
                                  interpolation=cv2.INTER_CUBIC)
            yield cv2.copyMakeBorder(enlarged, 20, 20, 20, 20,
                                     cv2.BORDER_CONSTANT, value=255)

    def decode_roi(self, roi):
        """Decode barcode text from ROI image."""
        if roi is None or roi.size == 0:
            return None, None

        # Restrict every decode path to linear barcodes; no QR decoding.
        if ZXING_AVAILABLE:
            for enhanced in self.enhance_roi(roi):
                try:
                    zxing_results = zxingcpp.read_barcodes(
                        enhanced, formats=zxingcpp.BarcodeFormat.LinearCodes)
                    for r in zxing_results:
                        if r.text:
                            return r.text.strip(), str(r.format).replace('BarcodeFormat.', '')
                except Exception as error:
                    self._report_decoder_error("ZXing ROI", error)

        # 2. Try OpenCV Barcode Detector
        if self.cv_barcode_detector is not None:
            try:
                retval, decoded_info, decoded_type, _ = self.cv_barcode_detector.detectAndDecodeWithType(roi)
                if retval and decoded_info and len(decoded_info) > 0 and decoded_info[0]:
                    fmt = decoded_type[0] if decoded_type and len(decoded_type) > 0 else "BARCODE"
                    return decoded_info[0].strip(), fmt
            except Exception as error:
                self._report_decoder_error("OpenCV", error)

        return None, None

    def process_frame(self, frame, *, force_full_scan=False):
        # Web uploads and streams share one model and its scan timer.
        with self._lock:
            return self._process_frame(frame, force_full_scan=force_full_scan)

    def _process_frame(self, frame, *, force_full_scan=False):
        """
        Process a single BGR camera frame with YOLOv8s detection + Barcode decoding.
        Returns: annotated_frame, list of detection dicts
        """
        if frame is None:
            return None, []

        started = time.perf_counter()
        decode_seconds = 0.0
        inference_seconds = 0.0
        h, w, _ = frame.shape
        annotated = frame.copy()
        detections = []

        # Run YOLO inference
        if self.model is not None:
            inference_start = time.perf_counter()
            results = self.model.predict(frame, conf=self.conf_thresh, verbose=False,
                                         classes=self.barcode_classes, imgsz=self.imgsz)
            inference_seconds = time.perf_counter() - inference_start
            for res in results:
                boxes = res.boxes
                if boxes is None:
                    continue
                for box in boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    conf = float(box.conf[0].item())
                    cls_id = int(box.cls[0].item())
                    if cls_id not in self.barcode_classes:
                        continue
                    label_name = self.model.names.get(cls_id, "barcode")

                    # Add margin for cropping ROI
                    pad = max(10, int(max(x2 - x1, y2 - y1) * 0.15))
                    crop_x1 = max(0, x1 - pad)
                    crop_y1 = max(0, y1 - pad)
                    crop_x2 = min(w, x2 + pad)
                    crop_y2 = min(h, y2 + pad)

                    roi = frame[crop_y1:crop_y2, crop_x1:crop_x2]
                    decode_start = time.perf_counter()
                    barcode_val, barcode_fmt = self.decode_roi(roi)
                    decode_seconds += time.perf_counter() - decode_start

                    # Draw Bounding Box & Label on Frame
                    color = (0, 255, 128) if barcode_val else (0, 165, 255)
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

                    display_str = f"{barcode_val}" if barcode_val else f"{label_name} ({conf:.2f})"
                    if barcode_fmt:
                        display_str = f"[{barcode_fmt}] {barcode_val}"

                    # Text background box
                    (tw, th), _ = cv2.getTextSize(display_str, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                    cv2.rectangle(annotated, (x1, max(0, y1 - 25)), (x1 + tw + 10, y1), color, -1)
                    cv2.putText(annotated, display_str, (x1 + 5, max(15, y1 - 7)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)

                    det_item = {
                        "bbox": [x1, y1, x2, y2],
                        "confidence": round(conf, 3),
                        "label": label_name,
                        "barcode_text": barcode_val,
                        "barcode_format": barcode_fmt or "UNKNOWN",
                        "timestamp": time.strftime("%H:%M:%S")
                    }
                    detections.append(det_item)

        # Fallback: If YOLO didn't detect or return barcode value, try scanning full frame with zxing
        now = time.monotonic()
        if (ZXING_AVAILABLE and not any(d["barcode_text"] for d in detections)
                and (force_full_scan or now - self._last_full_scan >= self.full_scan_interval)):
            self._last_full_scan = now
            decode_start = time.perf_counter()
            try:
                full_results = zxingcpp.read_barcodes(
                    frame, formats=zxingcpp.BarcodeFormat.LinearCodes)
                for r in full_results:
                    if r.text:
                        txt = r.text.strip()
                        fmt = str(r.format).replace('BarcodeFormat.', '')
                        # Draw overlay for fallback detection
                        if r.position:
                            corners = (r.position.top_left, r.position.top_right,
                                       r.position.bottom_right, r.position.bottom_left)
                            pts = np.array([[p.x, p.y] for p in corners], dtype=np.int32)
                            cv2.polylines(annotated, [pts], True, (0, 255, 128), 2)
                            x_min, y_min = pts.min(axis=0).tolist()
                            cv2.putText(annotated, f"[{fmt}] {txt}", (x_min, max(20, y_min - 10)),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 128), 2)

                        detections.append({
                            "bbox": [*pts.min(axis=0).tolist(), *pts.max(axis=0).tolist()] if r.position else [0, 0, w, h],
                            "confidence": 1.0,
                            "label": "barcode",
                            "barcode_text": txt,
                            "barcode_format": fmt,
                            "timestamp": time.strftime("%H:%M:%S")
                        })
            except Exception as error:
                self._report_decoder_error("ZXing full frame", error)
            decode_seconds += time.perf_counter() - decode_start

        self.last_timings = {
            "inference_ms": inference_seconds * 1000,
            "decode_ms": decode_seconds * 1000,
            "total_ms": (time.perf_counter() - started) * 1000,
        }
        return annotated, detections
