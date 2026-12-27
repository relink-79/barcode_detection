import json
import os
from pathlib import Path

import cv2
import numpy as np
import zxingcpp

MODELS = Path(__file__).resolve().parent / 'models'
DECODERS = ('ZXing', 'Dynamsoft AI', 'CTC v2 GPU', 'CTC v2 FP16')
TEST_MODELS = ('New BiGRU', 'New Barcode')
TEST_MODEL_SPECS = {
    'New BiGRU': {
        'onnx': MODELS / 'test_ctc_bigru_new.onnx',
        'fp32_engine': MODELS / 'test_ctc_bigru_new_fp32.engine',
        'fp16_engine': MODELS / 'test_ctc_bigru_new_fp16.engine',
    },
    'New Barcode': {
        'onnx': MODELS / 'test_ctc_barcode_new.onnx',
        'fp32_engine': MODELS / 'test_ctc_barcode_new_fp32.engine',
        'fp16_engine': MODELS / 'test_ctc_barcode_new_fp16.engine',
    },
}
FILTERS = ('Off', 'NN Barcode', 'Restormer')


class ZXing:
    def read(self, image):
        for item in zxingcpp.read_barcodes(image):
            if item.valid:
                p = item.position
                yield item.text, str(item.format), [(v.x, v.y) for v in
                    (p.top_left, p.top_right, p.bottom_right, p.bottom_left)]


class Dynamsoft:
    def __init__(self):
        import dynamsoft_capture_vision_bundle as sdk
        self.sdk = sdk
        key = os.getenv('DYNAMSOFT_LICENSE_KEY')
        if not key:
            raise RuntimeError('DYNAMSOFT_LICENSE_KEY environment variable is not set')
        code, msg = sdk.LicenseManager.init_license(key)
        if code not in (0, sdk.EnumErrorCode.EC_LICENSE_WARNING):
            raise RuntimeError(f'Dynamsoft license error {code}: {msg}')
        self.router = sdk.CaptureVisionRouter()
        self.template = sdk.EnumPresetTemplate.PT_READ_BARCODES.value
        code, raw, _ = self.router.output_settings(self.template)
        if code:
            raise RuntimeError(f'Dynamsoft template error {code}')
        template = json.loads(raw)
        task = template['BarcodeReaderTaskSettingOptions'][0]
        stage = next(s for section in task['SectionArray'] for s in section['StageArray']
                     if s['Stage'] == 'SST_DECODE_BARCODES')
        stage['DeblurModes'] = [
            {'Mode':'DM_NEURAL_NETWORK', 'ModelNameArray':['Code128Decoder','EAN13Decoder','Code39ITFDecoder']},
            {'Mode':'DM_BASED_ON_LOC_BIN'}, {'Mode':'DM_THRESHOLD_BINARIZATION'}]
        code, msg = self.router.init_settings(json.dumps(template))
        if code:
            raise RuntimeError(f'Dynamsoft AI settings error {code}: {msg}')

    def read(self, image):
        result = self.router.capture(np.ascontiguousarray(image), self.sdk.EnumImagePixelFormat.IPF_GRAYSCALED,
                                     self.template)
        if result.get_error_code():
            raise RuntimeError(f'Dynamsoft {result.get_error_code()}: {result.get_error_string()}')
        decoded = result.get_decoded_barcodes_result()
        if decoded:
            for item in decoded.get_items() or ():
                yield item.get_text(), item.get_format_string(), [(p.x,p.y) for p in item.get_location().points]


def _log_softmax(x):
    shifted = x - np.max(x, axis=-1, keepdims=True)
    return shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))


def _book_checksum(digits):
    d0, d1, d2, d3, d4, d5, d6 = digits
    return (105 + 1 * (10 * d0 + d1) + 2 * (10 * d2 + d3) + 3 * (10 * d4 + d5) + 4 * 100 + 5 * (16 + d6)) % 103


def _shelf_text(idxs):
    return (f'{idxs[0]}{chr(65 + idxs[1])}-{idxs[2]}-{chr(65 + idxs[3])}'
            f'-{idxs[4]}-{chr(97 + idxs[5])}')


def _shelf_checksum(text):
    return (104 + sum((i + 1) * (ord(c) - 32) for i, c in enumerate(text))) % 103


class _TrtRunner:
    def __init__(self, engine_path, input_shape=None):
        import tensorrt as trt
        import torch
        self.torch = torch
        self.logger = trt.Logger(trt.Logger.ERROR)
        self.runtime = trt.Runtime(self.logger)
        with open(engine_path, 'rb') as f:
            self.engine = self.runtime.deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError(f'Failed to deserialize TensorRT engine: {engine_path}')
        self.context = self.engine.create_execution_context()
        self.input_name = None
        self.output_names = []
        self.buffers = {}
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.input_name = name
                if input_shape is not None:
                    self.context.set_input_shape(name, input_shape)
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            shape = tuple(self.context.get_tensor_shape(name))
            dtype = trt.nptype(self.engine.get_tensor_dtype(name))
            tdtype = torch.from_numpy(np.empty(0, dtype=dtype)).dtype
            buf = torch.empty(shape, dtype=tdtype, device='cuda')
            self.buffers[name] = buf
            self.context.set_tensor_address(name, int(buf.data_ptr()))
            if self.engine.get_tensor_mode(name) != trt.TensorIOMode.INPUT:
                self.output_names.append(name)

    def run(self, tensor):
        torch = self.torch
        stream = torch.cuda.current_stream()
        self.buffers[self.input_name].copy_(torch.from_numpy(tensor), non_blocking=False)
        self.context.execute_async_v3(stream.cuda_stream)
        stream.synchronize()
        return [self.buffers[name].cpu().numpy() for name in self.output_names]


class ResNet50Onnx:
    roi_only = True

    def __init__(self, path=None):
        self.last_attempt = None
        engine_path = MODELS / 'resnet50-fp16.engine'
        self._trt = None
        self.session = None
        if path is None and engine_path.is_file():
            try:
                self._trt = _TrtRunner(engine_path)
                print(f'ResNet50 ONNX decoder: TensorRT FP16 GPU ({engine_path.name})', flush=True)
                return
            except Exception as exc:
                print(f'ResNet50 TensorRT load failed, falling back to ONNX Runtime CPU: {exc}', flush=True)
        import onnxruntime as ort
        model_path = Path(path) if path else MODELS / 'resnet50.onnx'
        if not model_path.is_file():
            raise FileNotFoundError(f'ONNX decoder model not found: {model_path}')
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.intra_op_num_threads = 3
        options.inter_op_num_threads = 1
        options.enable_mem_pattern = True
        options.enable_cpu_mem_arena = True
        available = ort.get_available_providers()
        providers = [p for p in ('CUDAExecutionProvider', 'CPUExecutionProvider') if p in available]
        self.session = ort.InferenceSession(str(model_path), options, providers=providers or ['CPUExecutionProvider'])
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]

    def _infer(self, img):
        if img.ndim == 2:
            rgb = cv2.cvtColor(cv2.resize(img, (320, 96)), cv2.COLOR_GRAY2RGB)
        else:
            rgb = cv2.cvtColor(cv2.resize(img, (320, 96)), cv2.COLOR_BGR2RGB)
        tensor = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
        if self._trt is not None:
            outs = self._trt.run(tensor)
        else:
            outs = self.session.run(self.output_names, {self.input_name: tensor})

        t_lp = _log_softmax(outs[0][0])
        t_idx = int(np.argmax(t_lp))
        type_prob = float(np.exp(t_lp[t_idx]))
        chk_lp = _log_softmax(outs[8][0])
        chk_pred = int(np.argmax(chk_lp))

        if t_idx == 0:
            lp = _log_softmax(outs[1][0])
            best = [int(np.argmax(lp[i])) for i in range(7)]
            best_score = sum(lp[i, best[i]] for i in range(7)) + chk_lp[_book_checksum(best)]
            best_digits = list(best)
            for i in range(7):
                for v in range(10):
                    if v == best[i]:
                        continue
                    cand = list(best)
                    cand[i] = v
                    sc = sum(lp[j, cand[j]] for j in range(7)) + chk_lp[_book_checksum(cand)]
                    if sc > best_score:
                        best_score, best_digits = sc, cand
            text = ''.join(str(d) for d in best_digits)
            chk_ok = (_book_checksum(best_digits) == chk_pred)
            return text, float(t_lp[0] + best_score), type_prob, chk_ok

        slots = [_log_softmax(outs[2 + i][0]) for i in range(6)]
        best = [int(np.argmax(s)) for s in slots]
        best_score = sum(slots[i][best[i]] for i in range(6)) + chk_lp[_shelf_checksum(_shelf_text(best))]
        best_idxs = list(best)
        for i in range(6):
            for v in range(len(slots[i])):
                if v == best[i]:
                    continue
                cand = list(best)
                cand[i] = v
                sc = sum(slots[j][cand[j]] for j in range(6)) + chk_lp[_shelf_checksum(_shelf_text(cand))]
                if sc > best_score:
                    best_score, best_idxs = sc, cand
        text = _shelf_text(best_idxs)
        chk_ok = (_shelf_checksum(text) == chk_pred)
        return text, float(t_lp[1] + best_score), type_prob, chk_ok

    def read(self, image):
        self.last_attempt = None
        if image is None or image.size == 0:
            self.last_attempt = {'reason': 'empty'}
            return
        h, w = image.shape[:2]
        if min(h, w) < 12 or image.min() == image.max():
            self.last_attempt = {'reason': 'too_small_or_flat'}
            return
        if h > w:
            orientations = (
                cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE),
                cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE),
            )
        else:
            orientations = (image, cv2.rotate(image, cv2.ROTATE_180))

        best = None
        for oriented in orientations:
            cand = self._infer(oriented)
            if best is None or (cand[3], cand[1]) > (best[3], best[1]):
                best = cand
            if cand[3] and cand[2] >= 0.8 and cand[1] >= -2.5:
                break

        text, score, type_prob, chk_ok = best
        accepted = bool(chk_ok and type_prob >= 0.6 and score >= -6.5)
        reasons = []
        if not chk_ok:
            reasons.append('checksum_fail')
        if type_prob < 0.6:
            reasons.append('low_type_prob')
        if score < -6.5:
            reasons.append('low_score')
        self.last_attempt = {
            'text': text,
            'score': score,
            'type_prob': type_prob,
            'chk_ok': chk_ok,
            'accepted': accepted,
            'reason': 'ok' if accepted else '+'.join(reasons),
        }
        if accepted:
            yield text, 'Code 128', [(0, 0), (w - 1, 0), (w - 1, h - 1), (0, h - 1)]


def _decode_code128_symbols(syms):
    if len(syms) < 3:
        return '', False, 'too_short'
    if syms[-1] == 106:
        syms = syms[:-1]
    if len(syms) < 2 or syms[0] not in (103, 104, 105):
        return '', False, 'bad_start'
    start = syms[0]
    payload = syms[1:-1]
    chk_sym = syms[-1]
    if not payload or not (0 <= chk_sym <= 102):
        return '', False, 'bad_payload'
    calc = (start + sum((i + 1) * v for i, v in enumerate(payload))) % 103
    chk_ok = (calc == chk_sym)
    mode = {103: 'A', 104: 'B', 105: 'C'}[start]
    out = []
    shift = False
    for v in payload:
        if mode == 'C':
            if v == 100:
                mode = 'B'
            elif v == 101:
                mode = 'A'
            elif 0 <= v <= 99:
                out.append(f'{v:02d}')
        elif mode == 'B':
            if v == 99:
                mode = 'C'
            elif v == 101:
                mode = 'A'
            elif v == 98:
                shift = True
            elif 0 <= v <= 94:
                out.append(chr(v + 32))
                shift = False
        else:
            if v == 99:
                mode = 'C'
            elif v == 100:
                mode = 'B'
            elif v == 98:
                shift = True
            elif 0 <= v <= 63:
                out.append(chr(v + 32))
                shift = False
            elif 64 <= v <= 95:
                out.append(chr(v - 64))
                shift = False
    text = ''.join(out)
    if not text:
        return '', False, 'empty_text'
    return text, chk_ok, ('ok' if chk_ok else 'checksum_fail')


class CtcOnnx:
    roi_only = True

    def __init__(self, path=None, engine_path=None):
        self.last_attempt = None
        self._trt = None
        self.session = None
        if engine_path is not None and Path(engine_path).is_file():
            try:
                self._trt = _TrtRunner(engine_path, input_shape=(1, 3, 64, 256))
                self.backend_label = f'TRT GPU ({Path(engine_path).name})'
                print(f'CTC ONNX decoder: TensorRT GPU ({Path(engine_path).name})', flush=True)
                return
            except Exception as exc:
                print(f'CTC TensorRT load failed, falling back to ONNX Runtime CPU: {exc}', flush=True)
        import onnxruntime as ort
        model_path = Path(path) if path else MODELS / 'ctc_barcode_decoder_v2.onnx'
        if not model_path.is_file():
            fallback = MODELS / 'ctc_barcode_decoder.onnx'
            if fallback.is_file():
                model_path = fallback
            else:
                raise FileNotFoundError(f'CTC ONNX decoder model not found: {model_path}')
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.intra_op_num_threads = 3
        options.inter_op_num_threads = 1
        options.enable_mem_pattern = True
        options.enable_cpu_mem_arena = True
        available = ort.get_available_providers()
        providers = [p for p in ('CUDAExecutionProvider', 'CPUExecutionProvider') if p in available]
        self.session = ort.InferenceSession(str(model_path), options, providers=providers or ['CPUExecutionProvider'])
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]
        self.backend_label = f'{self.session.get_providers()[0]} ({model_path.name})'
        print(f'CTC ONNX decoder: {self.session.get_providers()[0]} ({model_path.name})', flush=True)

    def _infer(self, img):
        if img.ndim == 2:
            rgb = cv2.cvtColor(cv2.resize(img, (256, 64)), cv2.COLOR_GRAY2RGB)
        else:
            rgb = cv2.cvtColor(cv2.resize(img, (256, 64)), cv2.COLOR_BGR2RGB)
        tensor = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
        if self._trt is not None:
            logits = self._trt.run(tensor)[0][0]
        else:
            logits = self.session.run(self.output_names, {self.input_name: tensor})[0][0]
        lp = _log_softmax(logits)
        seq = np.argmax(lp, axis=-1).tolist()
        syms = []
        scores = []
        prev = 0
        for t, s in enumerate(seq):
            if s != prev and s != 0:
                syms.append(s - 1)
                scores.append(float(lp[t, s]))
            prev = s
        text, chk_ok, reason = _decode_code128_symbols(syms)
        mean_lp = float(np.mean(scores)) if scores else -99.0
        return text, mean_lp, chk_ok, reason

    def read(self, image):
        self.last_attempt = None
        if image is None or image.size == 0:
            self.last_attempt = {'reason': 'empty'}
            return
        h, w = image.shape[:2]
        if min(h, w) < 12 or image.min() == image.max():
            self.last_attempt = {'reason': 'too_small_or_flat'}
            return
        if h > w:
            orientations = (
                cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE),
                cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE),
            )
        else:
            orientations = (image, cv2.rotate(image, cv2.ROTATE_180))

        best = None
        for oriented in orientations:
            cand = self._infer(oriented)
            if best is None or (cand[2], cand[1]) > (best[2], best[1]):
                best = cand
            if cand[2] and cand[1] >= -0.35:
                break

        text, mean_lp, chk_ok, reason = best
        accepted = bool(chk_ok and text)
        self.last_attempt = {
            'text': text,
            'score': mean_lp,
            'type_prob': 1.0 if accepted else 0.0,
            'chk_ok': chk_ok,
            'accepted': accepted,
            'reason': 'ok' if accepted else reason,
        }
        if accepted:
            yield text, 'Code 128', [(0, 0), (w - 1, 0), (w - 1, h - 1), (0, h - 1)]


def restormer_has_room():
    # Leave headroom in Jetson's unified memory for capture, display and detection.
    with open('/proc/meminfo', encoding='ascii') as stats:
        for line in stats:
            if line.startswith('MemAvailable:'):
                return int(line.split()[1]) >= 384 * 1024
    return False


class Restoration:
    def __init__(self, name, device):
        import torch
        self.name = name
        use_cuda = (device != 'cpu') and torch.cuda.is_available()
        self.device = torch.device(f'cuda:{device}' if use_cuda else 'cpu')
        self.fp16 = use_cuda
        if name == 'NN Barcode':
            self.net = torch.jit.load(str(MODELS/'nn-barcode.ts'), map_location=self.device).eval()
            if self.fp16:
                self.net = self.net.half()
        else:
            if not restormer_has_room():
                raise MemoryError('Restormer: low memory')
            if use_cuda and (MODELS / 'motion_deblurring.pth').is_file():
                from restormer_arch import Restormer
                net = Restormer()
                ckpt = torch.load(str(MODELS/'motion_deblurring.pth'), map_location='cpu', weights_only=True)
                state = ckpt['params'] if isinstance(ckpt, dict) and 'params' in ckpt else ckpt
                net.load_state_dict(state)
                self.net = net.to(self.device).eval().half()
            else:
                self.device = torch.device('cpu')
                self.fp16 = False
                self.net = torch.jit.load(str(MODELS/'restormer-cpu.ts'), map_location='cpu').eval()
        print(f'Restoration {name}: {self.device} (FP16={self.fp16})', flush=True)

    def apply(self, gray):
        import torch
        from torch.nn import functional as F
        h, w = gray.shape
        dtype = torch.float16 if self.fp16 else torch.float32
        with torch.inference_mode():
            if self.name == 'NN Barcode':
                resized = cv2.resize(gray, (512,512), interpolation=cv2.INTER_LINEAR)
                x = torch.from_numpy(resized).to(device=self.device, dtype=dtype)[None,None] / 255.0
                out = self.net(x)[0,0]
            else:
                scale = min(1., 320/max(h,w), (16384/(h*w))**0.5)
                resized = cv2.resize(gray,(max(1,round(w*scale)),max(1,round(h*scale))),interpolation=cv2.INTER_AREA)
                rh,rw = resized.shape
                x = torch.from_numpy(resized).to(device=self.device, dtype=dtype)[None,None].repeat(1,3,1,1) / 255.0
                x = F.pad(x,(0,(-rw)%8,0,(-rh)%8),mode='replicate')
                if self.fp16:
                    out = self.net(x)[0,:,:rh,:rw].mean(0)
                else:
                    with torch.jit.optimized_execution(False):
                        out = self.net(x)[0,:,:rh,:rw].mean(0)
            pixels = out.float().clamp(0,1).mul(255).round().byte().cpu().numpy()
        return cv2.resize(pixels,(w,h),interpolation=cv2.INTER_LINEAR)
