"""바코드 디코더 (실험용 옵션 포함).
기본 옵션은 yolo_lenet/lenet_utils.decode()와 같은 처리다(7변형 · LinearCodes · rotate/downscale/invert 켬). test_equiv()로 같은 결과인지 확인한다.
옵션으로 변형 부분집합 · Code128 전용 · 회전/다운스케일/반전 끄기 · 첫 성공에서 멈춤(early_exit)을 줄 수 있고, 필요한 변형의 이미지만 만든다(불필요한 변환 생략).
"""
import re

import cv2
import numpy as np
import zxingcpp

LA, GH = zxingcpp.Binarizer.LocalAverage, zxingcpp.Binarizer.GlobalHistogram
ALL = ['color', 'gray', 'gray_4x', 'gray_4x_global', 'clahe_4x', 'otsu_4x', 'unsharp_4x']


class Decoder:
    def __init__(self, variants=None, formats='linear', rotate=True, downscale=True, invert=True, early_exit=False):
        self.variants = list(variants or ALL)
        self.fmt = zxingcpp.BarcodeFormat.LinearCodes if formats == 'linear' else zxingcpp.BarcodeFormat.Code128
        self.kw = dict(try_rotate=rotate, try_downscale=downscale, try_invert=invert, return_errors=False)
        self.early = early_exit
        self.need4x = any('4x' in v for v in self.variants)

    def __call__(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        target = cv2.resize(gray, (image.shape[1] * 4, image.shape[0] * 4), interpolation=cv2.INTER_CUBIC) if self.need4x else None
        build = dict(color=lambda: (image, LA), gray=lambda: (gray, LA), gray_4x=lambda: (target, LA), gray_4x_global=lambda: (target, GH),
                     clahe_4x=lambda: (cv2.createCLAHE(2.0, (8, 8)).apply(target), LA),
                     otsu_4x=lambda: (cv2.threshold(target, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1], LA),
                     unsharp_4x=lambda: (cv2.addWeighted(target, 1.6, cv2.GaussianBlur(target, (0, 0), 1), -0.6, 0), LA))
        found = {}
        for name in self.variants:
            img, binarizer = build[name]()
            for code in zxingcpp.read_barcodes(np.ascontiguousarray(img), formats=self.fmt, binarizer=binarizer, **self.kw):
                if not code.valid or not code.text:
                    continue
                e = found.setdefault((str(code.format), code.text), dict(format=str(code.format), text=code.text, variants=[]))
                e['variants'].append(name)
            if self.early and found:
                break
        return list(found.values())


_GRID = re.compile(r'grid(\d+)x(\d+)(?:_ov(\d+))?$')


def parse_tiling(mode):
    """타일 방식 → (행, 열, 겹침 비율). 'tile2'=2x2, 'tile3'=3x3 (겹침 15%, 기존 Exp2 와 동일),
    'grid<행>x<열>[_ov<겹침%>]' 은 임의 격자·겹침 (예: grid2x3, grid2x2_ov30). 겹침 기본값 15%."""
    if mode == 'tile2':
        return 2, 2, 0.15
    if mode == 'tile3':
        return 3, 3, 0.15
    m = _GRID.match(mode)
    if not m:
        raise ValueError(f'알 수 없는 direct 모드: {mode} (full|down|tile2|tile3|grid<행>x<열>[_ov<겹침%>])')
    return int(m[1]), int(m[2]), int(m[3] or 15) / 100


def direct_decode(frame, mode):
    """YOLO 없이 프레임에서 바로 해독 (Exp 2, 타일링은 nd1). 한 번의 gray + LocalAverage 호출(전체 프레임 스캔과 같은 옵션)."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if mode == 'down':
        gray = cv2.resize(gray, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    H, W = gray.shape
    if mode in ('full', 'down'):
        regions = [gray]
    else:
        rows, cols, ov = parse_tiling(mode)
        th, tw = H / rows, W / cols
        regions = [gray[int(max(0, i * th - ov * th)):int(min(H, (i + 1) * th + ov * th)), int(max(0, j * tw - ov * tw)):int(min(W, (j + 1) * tw + ov * tw))]
                   for i in range(rows) for j in range(cols)]
    found = {}
    for r in regions:
        for code in zxingcpp.read_barcodes(np.ascontiguousarray(r), formats=zxingcpp.BarcodeFormat.LinearCodes, try_rotate=True, try_downscale=True,
                                           try_invert=True, binarizer=LA, return_errors=False):
            if code.valid and code.text:
                found.setdefault((str(code.format), code.text), dict(format=str(code.format), text=code.text, variants=[mode]))
    return list(found.values())


def test_equiv(crops):
    """기본 옵션의 Decoder 결과가 lenet_utils.decode와 같은지 확인 (불일치 크롭 수 반환)."""
    import sys
    sys.path.insert(0, '/home/jetson/cho/yolo_lenet')
    from lenet_utils import decode as ldec
    d, bad = Decoder(), 0
    for c in crops:
        a = {(x['format'], x['text']): sorted(x['variants']) for x in ldec(c, c.shape)[0]}
        b = {(x['format'], x['text']): sorted(x['variants']) for x in d(c)}
        bad += a != b
    return bad
