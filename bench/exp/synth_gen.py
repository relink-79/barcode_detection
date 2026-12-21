#!/usr/bin/env python3
"""E13 13b 합성 양성·음성 생성기 (E14 Paper B 학습용 합성에도 쓴다).

**보드 경로나 nd.py 에 기대지 않는다.** 같은 폴더의 code128.py, 표준 라이브러리, numpy, OpenCV 만 쓴다(옮겨 쓰기 쉽게).
시드를 주면 같은 영상이 나온다(rng = numpy.random.Generator).

  make_positive(rng, number, m, blur, noise, rot, struct='C')  -> uint8 이미지 (막대 세로, x 가 읽는 방향. 앞뒤 흰 여백 12모듈)
  make_negative(rng, kind, m, blur, noise, rot)                -> (uint8 이미지, meta)   kind = SHELF | LEN | EAN | TEXT | STRIPE | CUT | TWO
  sample_condition(rng)                                        -> (m, blur, noise, rot)  격자에서 고르게 뽑는다
  M_GRID, BLUR_GRID, NOISE_GRID, ROT_GRID                      13b-1 양성 격자(계획서). 음성도 같은 격자에서 뽑는다

음성 여섯 종류(계획서 13b-2, 각 20,000장): 서가 라벨 모양 Code128, 길이가 다른 Code128, EAN-13, 글자 렌더, 무작위 줄무늬와 잡음,
위험한 경우(CUT 한쪽 끝이 10~40% 잘린 책 번호 바코드 / TWO 책 번호 바코드 둘이 나란히 든 crop; 위험한 경우는 반반).
  CUT: meta['texts'] = [그 책 번호]. 잘린 것은 무엇이든 받아들이면 오수락이다.
  TWO: meta['texts'] = [번호 둘]. 그 두 번호가 아닌 출력이 오수락, 둘 중 하나를 낸 것은 오수락이 아니고 따로 센다.
"""
import string

import cv2
import numpy as np

from code128 import book7, encode, modules, ean13_modules, render_profile

M_GRID = (1.0, 1.25, 1.5, 1.6, 1.7, 1.8, 2.0, 2.5, 3.0)
BLUR_GRID = (0.5, 1.0, 1.5, 2.0)
NOISE_GRID = (2, 5, 10)
ROT_GRID = (0, 2, -2, 4, -4)
Q = 12  # 앞뒤 흰 여백(모듈)
KINDS = ('SHELF', 'LEN', 'EAN', 'TEXT', 'STRIPE', 'CUT', 'TWO')


def sample_condition(rng):
    return (float(rng.choice(M_GRID)), float(rng.choice(BLUR_GRID)), float(rng.choice(NOISE_GRID)), float(rng.choice(ROT_GRID)))


def rand_number(rng):
    return ''.join(str(int(d)) for d in rng.integers(0, 10, 7))


def _finish(row_dark, m, rng, height, blur, noise, rot):
    """1D 검은 비율 프로필 -> 밝기 변화, 블러, 회전, 잡음을 입힌 uint8 이미지"""
    light = float(rng.uniform(150, 230))
    dark = float(rng.uniform(20, 90))
    row = light - (light - dark) * row_dark
    w = len(row)
    grad = 1.0 + float(rng.uniform(-0.1, 0.1)) * np.linspace(-1, 1, w)  # 조명 기울기
    img = np.tile((row * grad).astype(np.float32), (int(height), 1))
    img = cv2.GaussianBlur(img, (0, 0), sigmaX=float(blur))
    if rot:
        M = cv2.getRotationMatrix2D((w / 2, img.shape[0] / 2), float(rot), 1.0)
        img = cv2.warpAffine(img, M, (w, img.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    img = img + rng.normal(0.0, float(noise), img.shape).astype(np.float32)
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def _from_bits(rng, bits, m, blur, noise, rot, quiet=0, height=None):
    x0 = float(rng.uniform(0, 1))  # 시작 위치의 소수 이동
    prof = render_profile(bits, m, quiet=quiet, x0=x0)
    h = int(rng.integers(40, 73)) if height is None else height
    return _finish(prof, m, rng, h, blur, noise, rot)


def make_positive(rng, number, m, blur, noise, rot, struct='C'):
    bits = [0] * Q + modules(book7(number, struct)) + [0] * Q
    return _from_bits(rng, bits, m, blur, noise, rot)


def _shelf_text(rng):
    return f'{int(rng.integers(1, 6))}F-{int(rng.integers(1, 10))}-{"ABCDEF"[int(rng.integers(0, 6))]}-{int(rng.integers(1, 10))}-{"abcdef"[int(rng.integers(0, 6))]}'


def _len_text(rng):
    n = int(rng.choice([5, 6, 8, 10]))
    if rng.random() < 0.5:
        return ''.join(str(int(d)) for d in rng.integers(0, 10, n))
    alpha = string.ascii_uppercase + string.digits
    return ''.join(alpha[int(i)] for i in rng.integers(0, len(alpha), n))


def _text_img(rng, m, blur, noise, rot):
    w = int((90 + 2 * Q) * m)
    h = int(rng.integers(40, 73))
    s = ''.join((string.ascii_letters + string.digits)[int(i)] for i in rng.integers(0, 62, int(rng.integers(7, 13))))
    font = [cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_PLAIN, cv2.FONT_HERSHEY_DUPLEX, cv2.FONT_HERSHEY_COMPLEX, cv2.FONT_HERSHEY_TRIPLEX][int(rng.integers(0, 5))]
    scale = 1.0
    (tw, th), _ = cv2.getTextSize(s, font, scale, 1)
    scale = float(rng.uniform(0.6, 0.95)) * w / max(tw, 1)
    scale = min(scale, 0.9 * h / max(th, 1))
    (tw, th), base = cv2.getTextSize(s, font, scale, 1)
    light, dark = float(rng.uniform(150, 230)), float(rng.uniform(20, 90))
    img = np.full((h, w), int(light), np.uint8)  # putText 는 uint8 만 받는다
    cv2.putText(img, s, (int(rng.integers(0, max(1, w - tw))), int((h + th) / 2)), font, scale, int(dark), 1 if scale < 1.4 else 2, cv2.LINE_AA)
    img = img.astype(np.float32)
    img = cv2.GaussianBlur(img, (0, 0), sigmaX=float(blur))
    if rot:
        M = cv2.getRotationMatrix2D((w / 2, h / 2), float(rot), 1.0)
        img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    img = img + rng.normal(0.0, float(noise), img.shape).astype(np.float32)
    return np.clip(np.rint(img), 0, 255).astype(np.uint8), [s]


def _stripes(rng, m, blur, noise, rot):
    w = int((90 + 2 * Q) * m)
    prof = np.zeros(w, np.float32)  # 막대 폭이 0.7m~3m 사이로 들쭉날쭉한 줄무늬를 직접 프로필로 만든다
    x, dark = 0.0, int(rng.integers(0, 2))
    while x < w:
        wd = float(rng.uniform(0.7, 3.0)) * m
        prof[int(x):int(min(w, x + wd))] = dark * float(rng.uniform(0.6, 1.0))
        x += wd
        dark ^= 1
    return _finish(prof, m, rng, int(rng.integers(40, 73)), blur, noise, rot), []


def make_negative(rng, kind, m, blur, noise, rot):
    """-> (uint8 이미지, meta). meta = dict(kind=..., texts=[...])"""
    if kind == 'SHELF':
        t = _shelf_text(rng)
        bits = [0] * Q + modules(encode(t)) + [0] * Q
        return _from_bits(rng, bits, m, blur, noise, rot), dict(kind=kind, texts=[t])
    if kind == 'LEN':
        t = _len_text(rng)
        bits = [0] * Q + modules(encode(t)) + [0] * Q
        return _from_bits(rng, bits, m, blur, noise, rot), dict(kind=kind, texts=[t])
    if kind == 'EAN':
        d = ''.join(str(int(x)) for x in rng.integers(0, 10, 12))
        bits = [0] * Q + ean13_modules(d) + [0] * Q
        return _from_bits(rng, bits, m, blur, noise, rot), dict(kind=kind, texts=[d])
    if kind == 'TEXT':
        img, t = _text_img(rng, m, blur, noise, rot)
        return img, dict(kind=kind, texts=t)
    if kind == 'STRIPE':
        img, t = _stripes(rng, m, blur, noise, rot)
        return img, dict(kind=kind, texts=t)
    if kind == 'CUT':
        n1 = rand_number(rng)
        full = [0] * Q + modules(book7(n1, 'C')) + [0] * Q
        f = float(rng.uniform(0.10, 0.40))
        cut = int(round(f * 90))  # 바코드(90모듈) 길이의 10~40% 를 한쪽에서 자른다. 자른 쪽은 여백도 없다
        left = bool(rng.random() < 0.5)
        bits = full[Q + cut:] if left else full[:len(full) - Q - cut]
        return _from_bits(rng, bits, m, blur, noise, rot), dict(kind=kind, texts=[n1], cut_frac=round(f, 3), side='L' if left else 'R')
    if kind == 'TWO':
        n1, n2 = rand_number(rng), rand_number(rng)
        while n2 == n1:
            n2 = rand_number(rng)
        gap = int(rng.integers(6, 15))
        bits = [0] * Q + modules(book7(n1, 'C')) + [0] * gap + modules(book7(n2, 'C')) + [0] * Q
        return _from_bits(rng, bits, m, blur, noise, rot), dict(kind=kind, texts=[n1, n2])
    raise ValueError(kind)


def _self_test():
    try:
        import zxingcpp
    except Exception as e:
        print('zxing-cpp 가 없어 시험을 건너뛴다:', e)
        return
    rng = np.random.default_rng(1)
    fmt = zxingcpp.BarcodeFormat.Code128

    def read(img):
        im = cv2.copyMakeBorder(img, 8, 8, 8, 8, cv2.BORDER_REPLICATE)
        return [b.text for b in zxingcpp.read_barcodes(np.ascontiguousarray(im), formats=fmt, try_rotate=False)]
    print('양성: 모듈 폭 / 블러 / 잡음 / 회전 별 zxing(try_rotate 끔) 정독률 (각 60장, 시험 전용)')
    for m, bl, nz, rt in [(3.0, 0.5, 2, 0), (2.0, 0.5, 2, 0), (2.0, 1.0, 5, 2), (1.6, 0.5, 2, 0), (1.6, 1.5, 5, 0), (1.0, 0.5, 2, 0)]:
        ok = 0
        for _ in range(60):
            n = rand_number(rng)
            ok += read(make_positive(rng, n, m, bl, nz, rt)) == [n]
        print(f'  m={m} blur={bl} noise={nz} rot={rt}: {ok}/60')
    print('음성: 종류별 40장 만들어 모양을 확인한다(zxing 이 읽는 비율)')
    for k in KINDS:
        n = rd = 0
        for _ in range(40):
            m, bl, nz, rt = sample_condition(rng)
            img, meta = make_negative(rng, k, m, bl, nz, rt)
            assert img.dtype == np.uint8 and img.ndim == 2 and img.shape[0] >= 40
            n += 1
            rd += bool(read(img))
        print(f'  {k}: {n}장, zxing 이 무언가 읽은 장 {rd}')


if __name__ == '__main__':
    _self_test()
