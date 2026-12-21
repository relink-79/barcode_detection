"""zharkov ROI 찾기 (E10): BarBeR 의 바코드 전용 경량 분할 모델 ZharkovDilatedNet(공개 가중치, 학습·미세조정 없음)으로 프레임에서 바코드 ROI 를 찾는다.
계획서 plans/E10_zharkov_roi_20261214.md 5-1절. 모델 정의는 third_party/barber/models.py(원본 그대로, AGPL-3.0, SOURCE.md 참고).
전처리·후처리는 원본 algorithms/detectors/zharkov_detector.py 의 **추론 경로**를 따라 다시 쓴 것이다(계획 세션이 결과 보기 전에 고정):
  BGR 그대로(cv2 프레임), 패딩 없음, 긴 변을 N(zin)으로 INTER_CUBIC 리사이즈(높이는 16:9 유지하고 4의 배수), 0~255 float32 입력(첫 층 /255),
  출력 채널 0 = 검출 sigmoid > 0.5 → 연결요소(cv2.findContours) → 면적(cv2.contourArea, 출력 해상도) > 100 → 윤곽 평균 확률로 1D/2D 분류(채널 1·2 소프트맥스) → 1D 만 사용 → boundingRect ×4.
  (원본 안에서 학습은 RGB, 추론은 BGR 이다. 원본 추론 경로를 따른다.)
nd.py 로 넘기는 것: (x1, y1, x2, y2, o) 목록. 면적 내림차순 → MAX_ROIS → 여백 rm → 프레임 좌표. o = 박스가 가로로 길면 0, 세로로 길면 1.
백엔드: cpu(torch FP32, 스레드 1) / cuda(torch FP16) / trt(ONNX → trtexec FP16 엔진, 입력 크기 고정).
GPU 백엔드는 첫 층 가중치를 /255 하는 대신 입력에 ×(1/255)를 앞세운다(수학적으로 같고 FP16 하한 근처 값을 피한다). cpu 는 원본 그대로 가중치를 /255 한다.
"""
import copy
import importlib.util
import subprocess
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
TP = BENCH / 'third_party' / 'barber'
WDIR = Path('/home/jetson/cho/BarBeR_Models/Saved Models')
TH, MINAREA = 0.5, 100  # 원본 Zharkov_detector 기본값(th=0.5, minArea=100). 결과를 보고 바꾸지 않는다
ENGDIR = BENCH / 'engines'
TRTEXEC = '/usr/src/tensorrt/bin/trtexec'


class _Scaled(nn.Module):
    """입력 ×(1/255)를 앞세운 모델. 원본의 '첫 층 가중치 /255' 와 수학적으로 같다."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        return self.m(x * (1.0 / 255.0))


def load_model(path):
    """원본 가중치(모델 객체 전체 pickle)를 weights_only=True 로 연다. models.py(원본)의 클래스와 nn 기본 층만 허용한다."""
    spec = importlib.util.spec_from_file_location('models', TP / 'models.py')  # pickle 이 가리키는 모듈 이름 'models' 와 같아야 한다
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    torch.serialization.add_safe_globals([mod.ZharkovDilatedNet, mod.BaseDilatedNet, nn.Sequential, nn.Conv2d, nn.ReLU])
    p = Path(path)
    if not p.exists():
        p = WDIR / (str(path) if str(path).endswith('.pt') else f'{path}.pt')
    return torch.load(p, map_location='cpu', weights_only=True).eval()


def input_size(W, H, zin):
    """긴 변(폭) = zin, 높이는 16:9 를 유지하고 4의 배수로 맞춘다."""
    return int(zin), int(4 * round(H * zin / W / 4))


class _TRT:
    """ONNX → trtexec FP16 엔진(입력 크기 고정) → 스레드마다 실행 컨텍스트와 CUDA 스트림."""

    def __init__(self, model, name, Wn, Hn):
        import tensorrt as trt
        ENGDIR.mkdir(exist_ok=True)
        eng = ENGDIR / f'zharkov_{name}_{Wn}x{Hn}_fp16.engine'
        if not eng.exists():
            onnx = ENGDIR / f'zharkov_{name}_{Wn}x{Hn}.onnx'
            m = _Scaled(copy.deepcopy(model)).eval()
            try:
                torch.onnx.export(m, torch.zeros(1, 3, Hn, Wn), str(onnx), opset_version=17, input_names=['input'], output_names=['output'], dynamo=False)
            except TypeError:  # dynamo 인자가 없는 torch
                torch.onnx.export(m, torch.zeros(1, 3, Hn, Wn), str(onnx), opset_version=17, input_names=['input'], output_names=['output'])
            subprocess.run([TRTEXEC, f'--onnx={onnx}', f'--saveEngine={eng}', '--fp16'], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.trt = trt
        self.eng = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(eng.read_bytes())
        self.in_name, self.out_name = self.eng.get_tensor_name(0), self.eng.get_tensor_name(1)
        self.in_shape, self.out_shape = tuple(self.eng.get_tensor_shape(self.in_name)), tuple(self.eng.get_tensor_shape(self.out_name))
        self.tl = threading.local()
        self.path = eng

    def _ctx(self):
        c = getattr(self.tl, 'c', None)
        if c is None:
            ctx = self.eng.create_execution_context()
            x = torch.empty(self.in_shape, dtype=torch.float32, device='cuda')
            y = torch.empty(self.out_shape, dtype=torch.float32, device='cuda')
            ctx.set_tensor_address(self.in_name, x.data_ptr())
            ctx.set_tensor_address(self.out_name, y.data_ptr())
            c = self.tl.c = (ctx, x, y, torch.cuda.Stream())
        return c

    def __call__(self, img):  # img: (3,H,W) float32 numpy → (3,h,w) float32 logits
        ctx, x, y, s = self._ctx()
        with torch.cuda.stream(s):
            x[0].copy_(torch.from_numpy(img))
            assert ctx.execute_async_v3(s.cuda_stream)
        s.synchronize()
        return y[0].cpu().numpy()


class ZharkovROI:
    def __init__(self, zin=640, zbk='cpu', zw='zharkov_640_0', rm=10, maxrois=40, W=1920, H=1080):
        self.W, self.H, self.zin, self.zbk, self.rm, self.maxrois = W, H, int(zin), zbk, rm, maxrois
        self.Wn, self.Hn = input_size(W, H, zin)
        self.sx, self.sy = W / self.Wn, H / self.Hn
        self.name = Path(str(zw)).stem
        model = load_model(zw)
        if zbk == 'cpu':
            torch.set_num_threads(1)
            m = copy.deepcopy(model)
            m.net[0][0].weight.data = m.net[0][0].weight.data / 255.0  # 원본 그대로
            self.m = m.eval()
        elif zbk == 'cuda':
            self.m = _Scaled(copy.deepcopy(model)).half().cuda().eval()
        elif zbk == 'trt':
            self.m = _TRT(model, self.name, self.Wn, self.Hn)
        else:
            raise ValueError(f'zbk={zbk}')

    # ---------------- 추론 ----------------
    def _pre(self, frame):
        img = cv2.resize(frame, (self.Wn, self.Hn), interpolation=cv2.INTER_CUBIC)
        return np.ascontiguousarray(np.transpose(img, (2, 0, 1)), dtype=np.float32)

    def _inf(self, chw):
        if self.zbk == 'trt':
            return self.m(chw)
        with torch.inference_mode():
            x = torch.from_numpy(chw)[None]
            if self.zbk == 'cuda':
                out = self.m(x.cuda().half())
                torch.cuda.synchronize()
                return out[0].float().cpu().numpy()
            return self.m(x)[0].numpy()

    def logits(self, frame):
        """프레임 → (3, h/4, w/4) 로짓. 오버레이·백엔드 비교용."""
        return self._inf(self._pre(frame))

    # ---------------- 후처리 ----------------
    def _post(self, lg):
        det = 1.0 / (1.0 + np.exp(-lg[0]))
        mask = (det > TH).astype(np.uint8)
        cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cs = [(cv2.contourArea(c), c) for c in cs]
        cs = [(a, c) for a, c in cs if a > MINAREA]
        p1 = (1.0 / (1.0 + np.exp(-(lg[1] - lg[2])))).astype(np.float32)  # 채널 1 소프트맥스 확률. 윤곽 평균이 0.5 보다 크면 1D (원본: mean[0] > mean[1])
        out, n2d = [], 0
        for a, c in cs:
            x, y, w, h = cv2.boundingRect(c)
            sub = np.zeros((h, w), np.uint8)
            cv2.fillConvexPoly(sub, c - np.array([x, y]), 1)
            if cv2.mean(p1[y:y + h, x:x + w], mask=sub)[0] > 0.5:
                out.append((a, x * 4, y * 4, w * 4, h * 4))
            else:
                n2d += 1
        out.sort(key=lambda t: -t[0])
        s = self.rm
        boxes = []
        for a, x, y, w, h in out[:self.maxrois]:
            boxes.append((max(0, int(x * self.sx) - s), max(0, int(y * self.sy) - s), min(self.W, int((x + w) * self.sx) + s), min(self.H, int((y + h) * self.sy) + s), 0 if w > h else 1))
        return boxes, len(cs), n2d, len(out)

    def __call__(self, frame):
        """nd.py 가 쓰는 입구: 프레임(BGR) → [(x1, y1, x2, y2, o), ...]"""
        return self._post(self._inf(self._pre(frame)))[0]

    def analyze(self, frame):
        """속도 측정용: 단계별 시간(ms)과 윤곽 수를 함께 돌려준다."""
        t0 = time.perf_counter()
        chw = self._pre(frame)
        t1 = time.perf_counter()
        lg = self._inf(chw)
        t2 = time.perf_counter()
        boxes, n_cont, n2d, n1d = self._post(lg)
        t3 = time.perf_counter()
        return dict(boxes=boxes, pre_ms=(t1 - t0) * 1e3, inf_ms=(t2 - t1) * 1e3, post_ms=(t3 - t2) * 1e3, total_ms=(t3 - t0) * 1e3, n_cont=n_cont, n_2d=n2d, n_1d=n1d)

    def mask(self, lg):
        """검출 이진 마스크(출력 해상도). 백엔드 일치(IoU) 확인용."""
        return (1.0 / (1.0 + np.exp(-lg[0])) > TH)
