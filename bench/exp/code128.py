#!/usr/bin/env python3
"""Code128 인코더와 렌더러 (E13 13a-1, E14 합성 데이터에도 쓴다).

**이 파일은 보드 경로나 nd.py 에 기대지 않는다.** 표준 라이브러리와 numpy 만 쓴다(자체 시험은 zxing-cpp 와 OpenCV 가 있을 때만 돈다).
사용자가 데스크탑(Paper B 학습)으로 옮겨 쓸 수 있게 단독으로 만들었다.

  encode(text)                     임의 문자열(ASCII 32~126) -> 기호 값 목록 (START ... 체크섬 STOP). 숫자 4개 이상이면 C 집합을 쓴다
  book7(text, struct='C')          7자리 책 번호 -> 기호 값 목록
      struct='C' (기본, 사용자 앱 _book_checksum 과 같다): START C(105) + 쌍 3개 + CODE B(100) + B 숫자(16~25) + 체크섬 + STOP(106)
      struct='B'                  : START B(104) + B 숫자 + CODE C(99) + 쌍 3개 + 체크섬 + STOP
  checksum(values)                 (START + sum(i * 값_i)) mod 103, values 는 START 부터 체크섬 앞까지
  modules(symbols)                 기호 값 목록 -> 모듈 0/1 목록 (1 = 검은 막대). STOP 은 13모듈, 나머지 기호는 11모듈
  render_profile(bits, m, ...)     모듈 목록 -> 1D 밝기 프로필(면적 평균, 모듈 폭 m 은 소수 가능, 시작 위치 소수 이동 가능)
  render(symbols, m, height, ...)  2D uint8 이미지
  ean13_modules(digits)            EAN-13 모듈 목록(음성 합성용, 95모듈)
숫자 규약: 이미지에서 막대는 세로(x 방향이 읽는 방향), 값은 0(검정)~255(흰색).
"""
import numpy as np

# 기호 값 0~106 의 막대·공간 폭(막대, 공간, 막대, 공간, 막대, 공간). 106(STOP)은 7개.
_W = ('212222 222122 222221 121223 121322 131222 122213 122312 132212 221213 221312 231212 112232 122132 122231 113222 123122 123221 223211 221132 '
      '221231 213212 223112 312131 311222 321122 321221 312212 322112 322211 212123 212321 232121 111323 131123 131321 112313 132113 132311 211313 '
      '231113 231311 112133 112331 132131 113123 113321 133121 313121 211331 231131 213113 213311 213131 311123 311321 331121 312113 312311 332111 '
      '314111 221411 431111 111224 111422 121124 121421 141122 141221 112214 112412 122114 122411 142112 142211 241211 221114 413111 241112 134111 '
      '111242 121142 121241 114212 124112 124211 411212 421112 421211 212141 214121 412121 111143 111341 131141 114113 114311 411113 411311 113141 '
      '114131 311141 411131 211412 211214 211232 2331112').split()
PATTERNS = [tuple(int(c) for c in w) for w in _W]
assert len(PATTERNS) == 107 and all(sum(p) == 11 for p in PATTERNS[:106]) and sum(PATTERNS[106]) == 13
START_A, START_B, START_C, CODE_A, CODE_B, CODE_C, STOP = 103, 104, 105, 101, 100, 99, 106


def checksum(values):
    """values = START 부터 데이터까지(체크섬 앞). mod 103"""
    return (values[0] + sum(i * v for i, v in enumerate(values[1:], 1))) % 103


def _b_val(ch):
    o = ord(ch)
    if not 32 <= o <= 126:
        raise ValueError(f'Code128 B 집합 밖 문자: {ch!r}')
    return o - 32


def encode(text):
    """임의 문자열 -> 기호 값 목록(START ... 체크섬 STOP). 숫자가 시작에 4개 이상, 중간에 6개 이상 이어지면 C 집합으로 바꾼다."""
    n = len(text)
    out, mode, i = [], None, 0

    def digit_run(j):
        k = j
        while k < n and text[k].isdigit():
            k += 1
        return k - j

    r0 = digit_run(0)
    if n and (r0 >= 4 or (r0 == n and n % 2 == 0 and n >= 2)):
        mode = 'C'
        out.append(START_C)
    else:
        mode = 'B'
        out.append(START_B)
    while i < n:
        if mode == 'B':
            r = digit_run(i)
            if r >= 6 or (r >= 4 and i + r == n):  # 중간 6개 이상, 끝이면 4개 이상
                if r % 2:  # 홀수면 첫 숫자는 B 로 쓴 뒤 C 로 바꾼다
                    out.append(_b_val(text[i]))
                    i += 1
                out.append(CODE_C)
                mode = 'C'
                continue
            out.append(_b_val(text[i]))
            i += 1
        else:
            r = digit_run(i)
            if r >= 2:
                out.append(int(text[i:i + 2]))
                i += 2
            else:
                out.append(CODE_B)
                mode = 'B'
    out.append(checksum(out))
    out.append(STOP)
    return out


def book7(text, struct='C'):
    """7자리 책 번호 기호열. struct='C': START C + 쌍 3 + CODE B + B 숫자 / struct='B': START B + B 숫자 + CODE C + 쌍 3"""
    if len(text) != 7 or not text.isdigit():
        raise ValueError('7자리 숫자가 아니다: %r' % (text,))
    if struct == 'C':
        v = [START_C, int(text[0:2]), int(text[2:4]), int(text[4:6]), CODE_B, _b_val(text[6])]
    elif struct == 'B':
        v = [START_B, _b_val(text[0]), CODE_C, int(text[1:3]), int(text[3:5]), int(text[5:7])]
    else:
        raise ValueError(struct)
    v.append(checksum(v))
    v.append(STOP)
    return v


def modules(symbols):
    """기호 값 목록 -> 모듈 0/1 목록 (1 = 검은 막대). 막대로 시작해 막대로 끝난다."""
    bits = []
    for s in symbols:
        dark = 1
        for w in PATTERNS[s]:
            bits += [dark] * w
            dark ^= 1
    return bits


def ean13_modules(digits):
    """13자리(마지막이 체크 숫자) -> 95모듈. 숫자 12자리만 주면 체크 숫자를 붙인다."""
    L = ['0001101', '0011001', '0010011', '0111101', '0100011', '0110001', '0101111', '0111011', '0110111', '0001011']
    R = [''.join('1' if c == '0' else '0' for c in p) for p in L]
    G = [p[::-1] for p in R]
    par = ['LLLLLL', 'LLGLGG', 'LLGGLG', 'LLGGGL', 'LGLLGG', 'LGGLLG', 'LGGGLL', 'LGLGLG', 'LGLGGL', 'LGGLGL']
    d = [int(c) for c in digits]
    if len(d) == 12:
        d.append((10 - (sum(d[0::2]) + 3 * sum(d[1::2])) % 10) % 10)
    s = '101'
    for i in range(6):
        s += (L if par[d[0]][i] == 'L' else G)[d[1 + i]]
    s += '01010'
    for i in range(6):
        s += R[d[7 + i]]
    s += '101'
    return [int(c) for c in s]


def render_profile(bits, m, quiet=10.0, x0=0.0, pad_px=0, width=None):
    """모듈 목록을 1D 밝기 프로필(0=검정 ... 1=흰색 비율이 아니라 '검은 면적 비율')로 돌려준다.
    m: 모듈 폭(px, 소수 가능). quiet: 앞뒤 흰 여백(모듈 수). x0: 시작 위치의 소수 이동(px). 면적 평균이라 소수 폭이 정확히 반영된다.
    반환: 1D float32 배열, 각 값 = 그 픽셀 안에서 검은 막대가 차지하는 비율(0~1)."""
    bits = np.asarray(bits, dtype=np.float64)
    n = len(bits)
    total = (n + 2 * quiet) * m + x0 + 2 * pad_px
    w = int(np.ceil(total)) if width is None else int(width)
    # 모듈 경계 x 좌표와 누적 검은 길이
    xb = pad_px + x0 + quiet * m + np.arange(n + 1) * m
    cum = np.concatenate([[0.0], np.cumsum(bits * m)])
    edges = np.arange(w + 1, dtype=np.float64)
    c = np.interp(edges, xb, cum, left=0.0, right=cum[-1])
    return np.diff(c).astype(np.float32)


def render(symbols, m, height=60, quiet=10.0, x0=0.0, pad_px=0, dark=40, light=210, width=None, bits=None):
    """기호 값 목록(또는 bits=모듈 0/1 목록)을 2D uint8 이미지로. 막대 세로. 검은 막대 = dark, 바탕 = light"""
    bits = modules(symbols) if bits is None else bits
    prof = render_profile(bits, m, quiet=quiet, x0=x0, pad_px=pad_px, width=width)
    row = light - (light - dark) * prof
    return np.tile(np.clip(np.rint(row), 0, 255).astype(np.uint8), (int(height), 1))


def _self_test():
    import random
    try:
        import cv2
        import zxingcpp
    except Exception as e:  # 시험은 zxing-cpp 와 OpenCV 가 있을 때만
        print('자체 시험을 건너뛴다:', e)
        return
    rng = random.Random(12345)
    alpha = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-#{}[]/.,:+ !'
    cases = []
    for _ in range(300):  # 책 번호 7자리, 두 구조
        cases.append(('book7C', ''.join(rng.choice('0123456789') for _ in range(7))))
    for _ in range(100):
        cases.append(('book7B', ''.join(rng.choice('0123456789') for _ in range(7))))
    for _ in range(300):  # 서가 라벨 모양
        cases.append(('enc', f'{rng.randint(1, 5)}F-{rng.randint(1, 9)}-{rng.choice("ABCDEF")}-{rng.randint(1, 9)}-{rng.choice("abcdef")}'))
    for _ in range(300):  # 임의 길이·문자
        cases.append(('enc', ''.join(rng.choice(alpha) for _ in range(rng.randint(3, 14)))))
    for _ in range(100):  # 숫자 쌍 00~99 가 모두 나오게 긴 숫자열
        s = ''.join(f'{(i * 7 + j) % 100:02d}' for i in range(10) for j in range(10))
        cases.append(('enc', s[rng.randrange(0, 40):][:rng.choice([20, 21, 24, 30])]))
    seen, bad = set(), []
    for kind, t in cases:
        sym = book7(t, 'C') if kind == 'book7C' else book7(t, 'B') if kind == 'book7B' else encode(t)
        seen.update(sym)
        img = render(sym, rng.choice([2.0, 3.0, 4.0]), height=60, quiet=12, pad_px=8)
        img = cv2.copyMakeBorder(img, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=255)
        r = [b.text for b in zxingcpp.read_barcodes(np.ascontiguousarray(img), formats=zxingcpp.BarcodeFormat.Code128, try_rotate=False)]
        if r != [t]:
            bad.append((kind, t, r))
    # EAN-13
    for _ in range(50):
        d = ''.join(rng.choice('0123456789') for _ in range(12))
        img = render(None, 3.0, 60, quiet=12, pad_px=8, bits=ean13_modules(d))
        img = cv2.copyMakeBorder(img, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=255)
        r = [b.text for b in zxingcpp.read_barcodes(np.ascontiguousarray(img), formats=zxingcpp.BarcodeFormat.EAN13)]
        if len(r) != 1 or r[0][:12] != d:
            bad.append(('ean13', d, r))
    print(f'시험 {len(cases)}개 + EAN-13 50개, 실패 {len(bad)}개, 쓴 기호 값 {len(seen)}종(0~106 중) {sorted(set(range(107)) - seen)[:40]} 는 안 쓰임')
    for b in bad[:10]:
        print('  실패', b)
    raise SystemExit(1 if bad else 0)


if __name__ == '__main__':
    _self_test()
