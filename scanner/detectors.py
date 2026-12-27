from pathlib import Path
import cv2
import numpy as np

MODELS = ('YOLO', 'RT-DETR', 'BaFaLo', 'Off')
WEIGHTS = Path(__file__).resolve().parent / 'models'


class NoDetector:
    label = 'Detector Off | full-frame decode'

    def regions(self, frame):
        return []


class Yolo:
    def __init__(self, path, device, confidence, size):
        from ultralytics import YOLO
        self.model = YOLO(str(path), task='detect')
        self.options = dict(imgsz=size, conf=confidence, device=device,
                            quantize=32 if device == 'cpu' else 16, verbose=False)
        self.label = f'YOLO TensorRT FP16 | conf {confidence:g}'

    def regions(self, frame):
        pred = self.model.predict(frame, **self.options)[0]
        return [(box.xyxy[0].tolist(), float(box.conf[0]), pred.names[int(box.cls[0])])
                for box in pred.boxes.cpu()]


class RtDetr:
    label = 'RT-DETRv2 R50 | CPU | conf 0.35'

    def __init__(self):
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = 3
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(WEIGHTS/'rtdetr.onnx'), options,
                                            providers=['CPUExecutionProvider'])

    def regions(self, frame):
        rgb = cv2.cvtColor(cv2.resize(frame, (480, 480)), cv2.COLOR_BGR2RGB)
        pixels = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32) / 255
        logits, boxes = self.session.run(['logits', 'pred_boxes'], {'pixel_values': pixels})
        scores = 1 / (1 + np.exp(-np.clip(logits[0, :, 0], -80, 80)))
        h, w = frame.shape[:2]
        regions = []
        for idx in np.flatnonzero(scores >= 0.35):
            x, y, bw, bh = boxes[0, idx]
            xyxy = np.clip([x-bw/2, y-bh/2, x+bw/2, y+bh/2], 0, 1) * [w,h,w,h]
            regions.append((xyxy.tolist(), float(scores[idx]), 'barcode'))
        return regions


class Bafalo:
    label = 'BaFaLo synthetic | CPU | mask 0.50'

    def __init__(self):
        import torch
        self.model = torch.jit.load(str(WEIGHTS/'bafalo-synthetic.ts'), map_location='cpu').eval()

    def regions(self, frame):
        import torch
        h, w = frame.shape[:2]
        gray = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (320, 320), interpolation=cv2.INTER_AREA)
        with torch.inference_mode():
            scores = self.model(torch.from_numpy(gray)[None,None].float()/255).sigmoid()[0,0].numpy()
        mask = np.uint8(scores >= .5)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        regions = []
        for i in range(1, count):
            x, y, bw, bh, area = stats[i]
            if area >= 24:
                box = [x*w/320, y*h/320, (x+bw)*w/320, (y+bh)*h/320]
                region = labels[y:y+bh,x:x+bw] == i
                regions.append((box, float(scores[y:y+bh,x:x+bw][region].mean()), 'barcode'))
        return regions
