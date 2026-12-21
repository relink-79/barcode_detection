#!/usr/bin/env python3
"""E12 디코더 어댑터 (계획서 plans/E12_decoder_compare_20261216.md 2·3절). exp/nd.py 는 고치지 않는다.

공통 인터페이스: reader.read(gray) -> [(형식 문자열, 텍스트, [(x, y) * 4])]   (gray = 2차원 uint8)
  형식 문자열은 zxing-cpp 의 str(format)('Code 128')과 같게 맞춘다(출력의 (형식, 텍스트) 키가 같아야 중복이 합쳐진다).
  reader 는 호출마다 wall_s/cpu_s/calls 를 누적한다(프레임 단위는 호출자가 앞뒤 값 차로 본다).

  DynamsoftReader : Dynamsoft Capture Vision 3.6.6000 (venv-dbr 에서만 import 된다). 키는 환경변수 DYNAMSOFT_LICENSE_KEY 로만 받는다(파일·로그·예외 메시지에 남기지 않는다).
  QuaggaReader    : Quagga2 1.14.1 (Node 프로세스 하나 + exp/quagga_bridge.js). PNG 를 /dev/shm 에 쓰고 경로를 넘긴다.
                    wall_s = Python 쪽 왕복(PNG 쓰기 + 요청 + 응답), node_s = Node 안의 decodeSingle 전후, cpu_s = Node 프로세스의 CPU(/proc 의 utime+stime)

감싸기(NDPipeline 상속, nd9 경로 그대로 + ROI 해독만 바꾼다):
  AltPipeline(mode='replace')  D1·Q1: ROI 해독을 reader 가 한다(zxing 은 ROI 에서 부르지 않는다). 타일은 zxing.
  AltPipeline(mode='fallback') D2·Q2: ROI 를 zxing 이 먼저 읽고, 아무것도 못 읽은 ROI 만 같은 crop 으로 reader 가 다시 읽는다.
  FullFrame                    D0·Q0: 영상 전체 그레이(1920×1080)를 reader 에 그대로 준다.
입력 crop 은 zxing 이 받던 것과 같다(_decode_region 이 rpre=up2 를 적용한 뒤 _decode_one 에 넘기는 g). 한 스레드 오프라인(fpar·prof 없음) 전용이다.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from nd import NDPipeline  # noqa: E402

FMT = 'Code 128'  # zxingcpp 의 str(BarcodeFormat.Code128)
NODE = os.path.expanduser('~/opt/node-v24.24.0/bin/node')
BRIDGE = str(HERE / 'quagga_bridge.js')
_CLK = os.sysconf('SC_CLK_TCK')


def _norm_pts(pts):
    """꼭짓점 목록 -> [(x, y) float * n]"""
    return [(float(p[0]), float(p[1])) for p in pts]


def center(vs):
    xs, ys = [v[0] for v in vs], [v[1] for v in vs]
    return (sum(xs) / len(xs), sum(ys) / len(ys))


# ------------------------------------------------------------------ Dynamsoft
class DynamsoftReader:
    name = 'dynamsoft'

    def __init__(self, threads=1):
        key = os.environ.get('DYNAMSOFT_LICENSE_KEY', '')
        if not key:
            raise RuntimeError('환경변수 DYNAMSOFT_LICENSE_KEY 가 없다(키 파일 ~/.config/dbr/key 의 내용을 실행할 때 환경변수로만 넘긴다)')
        import dynamsoft_capture_vision_bundle as sdk
        self.sdk = sdk
        self.version = getattr(sdk, '__version__', '?')
        code, msg = sdk.LicenseManager.init_license(key)
        if code not in (0, sdk.EnumErrorCode.EC_LICENSE_WARNING):
            raise RuntimeError(f'Dynamsoft license error {code}: {str(msg).replace(key, "<KEY>")[:200]}')
        self.license_code, self.warn_code = int(code), int(sdk.EnumErrorCode.EC_LICENSE_WARNING)
        self.router = sdk.CaptureVisionRouter()
        self.tpl = sdk.EnumPresetTemplate.PT_READ_BARCODES.value
        code, raw, _ = self.router.output_settings(self.tpl)
        if code:
            raise RuntimeError(f'Dynamsoft template error {code}')
        t = json.loads(raw)
        # (1) 형식은 Code128 만(nd9 의 fmt=code128 과 같게). 템플릿 JSON 의 BarcodeFormatIds 만 고치면 SDK 가 기본 형식 명세(bfs*_default)를 다시 붙여 모든 형식이 켜진다(합성 EAN13·Code39·QR 이 읽혔다).
        #     그래서 아래 init_settings 뒤에 단순화 설정(barcode_format_ids)으로 좁히고 update_settings 로 넣는다.
        task = t['BarcodeReaderTaskSettingOptions'][0]
        # (2) 해독 단계 DeblurModes (계획서 2-1): 신경망 Code128Decoder, DM_BASED_ON_LOC_BIN, DM_THRESHOLD_BINARIZATION
        stage = next(s for sec in task['SectionArray'] for s in sec['StageArray'] if s['Stage'] == 'SST_DECODE_BARCODES')
        stage['DeblurModes'] = [{'Mode': 'DM_NEURAL_NETWORK', 'ModelNameArray': ['Code128Decoder']},
                                {'Mode': 'DM_BASED_ON_LOC_BIN'}, {'Mode': 'DM_THRESHOLD_BINARIZATION'}]
        # (3) 한 스레드: 병렬 작업 수와 신경망 추론 스레드를 모두 1 로 (계획서 2-1 "예: MaxParallelTasks" 의 취지, 계획 세션에 알림)
        t['CaptureVisionTemplates'][0]['MaxParallelTasks'] = int(threads)
        t.setdefault('GlobalParameter', {})['IntraOpNumThreads'] = int(threads)
        code, msg = self.router.init_settings(json.dumps(t))
        if code:
            raise RuntimeError(f'Dynamsoft settings error {code}: {str(msg)[:200]}')
        try:
            self.router.set_global_intra_op_num_threads(int(threads))
        except Exception:  # 없는 버전이면 템플릿 값만 쓴다
            pass
        code, msg, ss0 = self.router.get_simplified_settings(self.tpl)
        ss0.barcode_settings.barcode_format_ids = int(sdk.EnumBarcodeFormat.BF_CODE_128)
        # (4) 12a 스모크 보충(2026-12-16): MaxParallelTasks=1, IntraOpNumThreads=1 로도 한 호출이 코어를 1.4~2.3 개 쓴다(CPU/경과 > 1.2).
        #     한 작업 안의 스레드 수(max_threads_in_one_task, 기본 0=자동)를 1 로 두면 1.02, 출력은 두 설정에서 80프레임 모두 같았다. 계획 세션 승인 대기(승인 전에는 12b 를 시작하지 않는다).
        ss0.barcode_settings.max_threads_in_one_task = int(threads)
        code, msg = self.router.update_settings(self.tpl, ss0)
        if code:
            raise RuntimeError(f'Dynamsoft update_settings {code}: {str(msg)[:200]}')
        code, raw2, _ = self.router.output_settings(self.tpl)  # 설정이 들어갔는지 되읽어 기록한다
        t2 = json.loads(raw2)
        self.settings = dict(
            max_parallel=t2['CaptureVisionTemplates'][0].get('MaxParallelTasks'),
            intra_op=t2.get('GlobalParameter', {}).get('IntraOpNumThreads'),
            deblur=[m['Mode'] for sec in t2['BarcodeReaderTaskSettingOptions'][0]['SectionArray'] for s in sec['StageArray']
                    if s['Stage'] == 'SST_DECODE_BARCODES' for m in s.get('DeblurModes', [])],
            expected_count_template=t2['BarcodeReaderTaskSettingOptions'][0].get('ExpectedBarcodesCount'))
        # 계획 세션 결정(E12 9-3절): ExpectedBarcodesCount 는 템플릿 기본값 그대로 둔다(사용자 decoding.py 도 설정하지 않는다). 실제로 적용된 값을 되읽어 기록한다
        code, _msg, ss = self.router.get_simplified_settings(self.tpl)
        bs = ss.barcode_settings
        self.settings['effective'] = dict(barcode_format_ids=int(bs.barcode_format_ids), code128_id=int(sdk.EnumBarcodeFormat.BF_CODE_128),
                                          expected_barcodes_count=bs.expected_barcodes_count, max_parallel_tasks=ss.max_parallel_tasks,
                                          max_threads_in_one_task=bs.max_threads_in_one_task, timeout_ms=ss.timeout, scale_down_threshold=bs.scale_down_threshold,
                                          min_result_confidence=bs.min_result_confidence)
        self.wall_s = self.cpu_s = 0.0
        self.calls = 0
        self.warn_calls = 0

    def read(self, gray):
        g = np.ascontiguousarray(gray)
        w0, c0 = time.perf_counter(), time.process_time()
        res = self.router.capture(g, self.sdk.EnumImagePixelFormat.IPF_GRAYSCALED, self.tpl)
        self.wall_s += time.perf_counter() - w0
        self.cpu_s += time.process_time() - c0
        self.calls += 1
        ec = res.get_error_code()
        if ec == self.warn_code:
            self.warn_calls += 1
        elif ec:
            raise RuntimeError(f'Dynamsoft capture {ec}: {res.get_error_string()}')
        out = []
        dec = res.get_decoded_barcodes_result()
        for it in (dec.get_items() if dec else None) or ():
            text = it.get_text()
            if text:
                f = it.get_format_string()
                out.append((FMT if f.replace(' ', '_').upper() == 'CODE_128' else f'[{f}]', text, _norm_pts([(p.x, p.y) for p in it.get_location().points])))
        return out

    def close(self):
        pass


# ------------------------------------------------------------------ Quagga2
class QuaggaReader:
    name = 'quagga2'

    def __init__(self, multiple=True, shm='/dev/shm'):
        self.multiple = bool(multiple)
        self.png = f'{shm}/e12_quagga_{os.getpid()}.png'
        self.proc = subprocess.Popen([NODE, BRIDGE], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
        hello = json.loads(self.proc.stdout.readline())
        assert hello.get('ready'), hello
        self.node_version, self.version = hello['node'], hello['quagga']
        self.wall_s = self.node_s = self.node_cpu_s = 0.0
        self.calls = 0
        self.errors = 0
        self._id = 0

    def cpu_s(self):
        """Node 프로세스가 지금까지 쓴 CPU 초(/proc utime+stime)"""
        f = Path(f'/proc/{self.proc.pid}/stat').read_text().rsplit(')', 1)[1].split()
        return (int(f[11]) + int(f[12])) / _CLK

    def read(self, gray):
        g = np.ascontiguousarray(gray)
        w0 = time.perf_counter()
        cv2.imwrite(self.png, g, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        self._id += 1
        self.proc.stdin.write(json.dumps(dict(id=self._id, path=self.png, size=int(max(g.shape[:2])), multiple=self.multiple)) + '\n')
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        self.wall_s += time.perf_counter() - w0
        self.calls += 1
        if not line:
            raise RuntimeError(f'Quagga2 Node 프로세스가 끝났다(rc={self.proc.poll()})')
        r = json.loads(line)
        if not r.get('ok'):
            self.errors += 1
            return []
        self.node_s += r['node_ms'] / 1e3
        self.node_cpu_s += r.get('cpu_ms', 0.0) / 1e3
        out = []
        for c in r['codes']:
            pts = c['box'] or c['line']
            vs = _norm_pts(pts) if pts else [(0.0, 0.0)]
            out.append((FMT, c['text'], vs))
        return out

    def close(self):
        try:
            self.proc.stdin.write(json.dumps(dict(quit=True)) + '\n')
            self.proc.stdin.flush()
            self.proc.wait(timeout=10)
        except Exception:
            self.proc.kill()
        try:
            os.unlink(self.png)
        except OSError:
            pass


# ------------------------------------------------------------------ 영상 전체 (D0, Q0)
class FullFrame:
    """영상 전체 그레이를 reader 에 그대로 준다. 출력은 NDPipeline 과 같은 형식([{format, text, variants, c}])"""

    def __init__(self, reader):
        self.reader = reader

    def __call__(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        out = {}
        for fmt, text, vs in self.reader.read(gray):
            out.setdefault((fmt, text), center(vs))
        return [dict(format=f, text=t, variants=['alt'], c=c) for (f, t), c in out.items()]


# ------------------------------------------------------------------ nd9 경로 + ROI 해독만 바꾸기 (D1·D2·Q1·Q2)
class AltPipeline(NDPipeline):
    def __init__(self, spec, W, H, reader, mode):
        super().__init__(spec, W, H)
        assert mode in ('replace', 'fallback')
        assert self.hybrid and not self.fpar and not self.prof and self.par <= 1 and self.hw == 'cpu' and self.zh is None and self.rotmode == 'try', '한 스레드 오프라인 hybrid 경로 전용'
        self.reader, self.mode = reader, mode
        self._kind = None
        self.n_roi_calls = 0  # reader 를 부른 ROI 수 (프레임 단위는 호출자가 앞뒤 차로 본다)

    def _run(self, regions, kind=None):
        self._kind = kind  # 0 = 타일, 1 = ROI (nd.py __call__ hybrid 경로가 넘긴다). 한 스레드라 인스턴스 값으로 충분하다
        return super()._run(regions, kind)

    def _decode_one(self, g, orient):
        if self._kind != 1:
            return super()._decode_one(g, orient)
        if self.mode == 'fallback':
            r = super()._decode_one(g, orient)
            if r:
                return r
        self.n_roi_calls += 1
        out = {}
        for fmt, text, vs in self.reader.read(g):
            out.setdefault((fmt, text), center(vs))  # 영역(확대 crop) 좌표계의 중심. _decode_region 이 배율을 나눠 프레임 좌표로 바꾼다
        return out
