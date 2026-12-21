#!/usr/bin/env python3
"""E14 14b-4 시간 관문 (계획서 2절 "k와 시간 관문", 8-6·8-7·8-8절). **단계 0 통과 뒤에, 한 프로세스·한 스레드로, 다른 실행과 겹치지 않게** 돌린다(BLAS 한 스레드).

표본 세 가지(해독 출력은 저장하지도 보지도 않고 시간과 시도 여부만 센다):
  S1 합성   모듈 폭 1.5~1.8 px 양성 crop 600장(E13 13b-5 와 같은 시드 20261218·같은 생성 순서)
  S2 실제   B0 실패 ROI 무작위 2,000개(13b-5 와 같은 시드·같은 선택: 같은 rng 에서 합성 600장 뒤에 뽑는다)
  S3 선택   E13 Zrrand_2 가 실제로 고른 ROI(results/e13/offline/Zrrand_2.json sel_log) 중 무작위 2,000개(시드 20261218, default_rng(20261218).choice, 정렬)
  S4 선택(lru)  E13 Zrlru_2 sel_log 중 무작위 2,000개(같은 방식). t_Zr(lru) 와 G1 검산 전용
해독기: Zr(대조군, 보드 Zr 과 같은 처리), T0(참고), T1, T2, T3, T4, T4o(참고), G1(동결 cascade τ_1, 검산 전용)
실제 ROI 시간 = 방향(nd9._orient) + 여백 확장 + 해독기(upright·읽기) 전부(13b-5 가 prep_roi 와 decode_roi 를 함께 잰 것과 같다). 프레임 읽기와 창 자르기는 시간 밖.
관문 식(2절, 8-7절): F + α·k·t <= 25 ms.  t = max(S1 평균, S2 평균, S3 평균).  α = 4.7 / t_Zr(lru)(S4 의 Zr 평균).  F = max(0, 10.4 - α × 1.99 × t_Zr(rand)), t_Zr(rand) = S3 의 Zr 평균.
검산(결과 전에 정함, 8-8절): F 는 0~1 ms 근처여야 한다. 3 ms 를 넘게 벗어나면 적되 값은 그대로 쓴다. 음수면 0.
사용: bash exp/tech_step0.sh && venv-dbr/bin/python exp/tech_b_time.py
결과: results/e14/board/time_gate.md, time_gate.json
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import synth_gen as sg  # noqa: E402
import tech_common as tc  # noqa: E402
import tech_b_lib as B  # noqa: E402
from gallo import Gallo  # noqa: E402

OUT = ROOT / 'results/e14/board'
E13 = ROOT / 'results/e13'
SEED = 20261218
N_REAL = 2000
PAD = 100            # 창 여백(px): 여백 확장(읽는 축 12모듈 <= 약 85 px)을 모두 담는다
ZR_RAND_MEAS, ZR_RAND_ATT = 10.4, 1.99       # E13 13d Zrrand_2: 더한 dec(ms), 시도/프레임
ALPHA_NUM = 4.7                              # E13 Zrlru 직선 맞춤 기울기(ms/ROI, 계획서 2절)
F_LRU = 6.9                                  # E13 Zrlru 직선 맞춤 절편(ms)
G1_MEAS = {1: 28.4, 2: 34.2}                 # E13 13d G1lru_1, G1lru_2 더한 dec(ms)
ZRLRU_MEAS = {1: 11.7, 2: 16.2, 4: 25.5}


def samples():
    rng = np.random.default_rng(SEED)
    syn = []
    for _ in range(600):                      # e13_synth_report.cmd_time 과 같은 순서로 난수를 쓴다
        m = float(rng.choice([1.5, 1.6, 1.7, 1.8]))
        bl, nz, rt = float(rng.choice(sg.BLUR_GRID)), float(rng.choice(sg.NOISE_GRID)), float(rng.choice(sg.ROT_GRID))
        syn.append(sg.make_positive(rng, sg.rand_number(rng), m, bl, nz, rt))
    rois = []
    for ln in open(E13 / 'nd9_rois.jsonl', encoding='utf-8'):
        d = json.loads(ln)
        for r in d['rois']:
            if not r[6]:
                rois.append((d['k'], r[0], r[1], r[2], r[3]))
    pick = sorted(rng.choice(len(rois), size=min(N_REAL, len(rois)), replace=False))
    s2 = [rois[i] for i in pick]

    def from_sel(arm):
        sl = json.load(open(E13 / f'offline/{arm}.json'))['sel_log']
        rr = np.random.default_rng(SEED)
        pk = sorted(rr.choice(len(sl), size=N_REAL, replace=False))
        return [tuple(sl[i]) for i in pk]
    return syn, s2, from_sel('Zrrand_2'), from_sel('Zrlru_2')


def windows(lists):
    """프레임을 한 번 읽어 필요한 ROI 마다 (창, 창 안 상대 ROI)를 만든다 -> {이름: [(win, rel)]}"""
    want = {}
    for nm, lst in lists.items():
        for idx, (k, x1, y1, x2, y2) in enumerate(lst):
            want.setdefault(k, []).append((nm, idx, (x1, y1, x2, y2)))
    out = {nm: [None] * len(lst) for nm, lst in lists.items()}
    cap = cv2.VideoCapture(B.VIDEO)
    for k in range(max(want) + 1):
        ok, f = cap.read()
        assert ok
        if k not in want:
            continue
        gray = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        H, W = gray.shape
        for nm, idx, (x1, y1, x2, y2) in want[k]:
            wx1, wy1, wx2, wy2 = max(0, x1 - PAD), max(0, y1 - PAD), min(W, x2 + PAD), min(H, y2 + PAD)
            out[nm][idx] = (np.ascontiguousarray(gray[wy1:wy2, wx1:wx2]), (x1 - wx1, y1 - wy1, x2 - wx1, y2 - wy1))
    return out


def stats(ts, att):
    a = np.array(ts)
    return dict(n=len(a), mean=float(a.mean()), med=float(np.median(a)), p95=float(np.percentile(a, 95)), attempted=int(att))


def main():
    t_start = time.time()
    fz = json.load(open(E13 / 'freeze.json'))
    tau1 = fz['tau']['1']
    syn, s2, s3, s4 = samples()
    SM = int(os.environ.get('TECH_B_TIME_SMOKE', '0'))      # 점검용(측정 아님): 표본을 앞 N개로 줄이고 결과를 *_smoke 파일에 쓴다
    if SM:
        syn, s2, s3, s4 = syn[:SM], s2[:SM], s3[:SM], s4[:SM]
    print(f'표본: 합성 {len(syn)}, 실제 {len(s2)}, Zrrand_2 선택 {len(s3)}, Zrlru_2 선택 {len(s4)}', flush=True)
    win = windows(dict(S2=s2, S3=s3, S4=s4))
    print(f'창 준비 끝 {time.time() - t_start:.0f}s', flush=True)
    cv2.setNumThreads(1)
    nd9 = B.get_nd9()
    from tech_t1_signal import T1Reader
    from tech_t2_vote import T2Reader
    from tech_t3_deblur import T3Reader
    zr = B.ZrBoard()
    G = Gallo()
    cb = (lambda r: bool(r['ck']) and r['gap'] >= tau1)
    rds = dict(T0=B.T0Reader(), T1=T1Reader(), T2=T2Reader('vote'), T3=T3Reader(), T4=B.T4Reader(True), T4o=B.T4Reader(False))

    def syn_fn(name):
        if name == 'Zr':
            def f(img):
                c = img
                ang = Gallo.tilt_deg(c)
                if 0.3 <= abs(ang) <= 25:
                    c, _ = Gallo.rotate(c, ang)
                nd9._decode_one(nd9._pre(c, ['up4', 'clahe']), None)
                return True
            return f
        if name == 'G1':
            return lambda img: bool(G.decode_crop(img, accept=cb)['attempted'])
        rd = rds[name]
        def f(img):
            rd.read(img)
            return rd.last_skip is None
        return f

    def real_fn(name):
        if name == 'Zr':
            return lambda w, rel: zr.read(w, rel) is not None
        if name == 'G1':
            def f(w, rel):
                o = nd9._orient(w[rel[1]:rel[3], rel[0]:rel[2]])
                return bool(G.decode_roi(w, rel, o, accept=cb)['attempted'])
            return f
        rd = rds[name]
        def f(w, rel):
            B.run_real(rd, w, rel, nd9)
            return rd.last_skip is None
        return f

    names = ['Zr', 'T0', 'T1', 'T2', 'T3', 'T4', 'T4o', 'G1']
    res = {}
    for nm in names:
        res[nm] = {}
        fn = syn_fn(nm)
        for im in syn[:20]:                    # 예열(시간 밖)
            fn(im)
        ts, att = [], 0
        for im in syn:
            t = time.perf_counter()
            a = fn(im)
            ts.append((time.perf_counter() - t) * 1000)
            att += bool(a)
        res[nm]['S1'] = stats(ts, att)
        fr = real_fn(nm)
        for sk in ('S2', 'S3', 'S4'):
            w = win[sk]
            for ww, rel in w[:20]:
                fr(ww, rel)
            ts, att = [], 0
            for ww, rel in w:
                t = time.perf_counter()
                a = fr(ww, rel)
                ts.append((time.perf_counter() - t) * 1000)
                att += bool(a)
            res[nm][sk] = stats(ts, att)
        print(f'  {nm}: ' + ' '.join(f'{sk} {res[nm][sk]["mean"]:.1f}' for sk in ('S1', 'S2', 'S3', 'S4')) + f' ms ({time.time() - t_start:.0f}s)', flush=True)

    t_zr_lru = res['Zr']['S4']['mean']
    t_zr_rand = res['Zr']['S3']['mean']
    alpha = ALPHA_NUM / t_zr_lru
    F_raw = ZR_RAND_MEAS - alpha * ZR_RAND_ATT * t_zr_rand
    F = max(0.0, F_raw)
    gate = {}
    for nm in names:
        t = max(res[nm]['S1']['mean'], res[nm]['S2']['mean'], res[nm]['S3']['mean'])
        gate[nm] = dict(t=t, pred={k: F + alpha * k * t for k in (1, 2, 4)}, ok={k: (F + alpha * k * t) <= 25.0 for k in (1, 2, 4)})
    t_g1_lru = res['G1']['S4']['mean']
    g1chk = {k: F_LRU + alpha * k * t_g1_lru for k in (1, 2)}
    zrchk = {k: F_LRU + alpha * k * t_zr_lru for k in (1, 2, 4)}
    zrrand = {k: F + alpha * k * t_zr_rand for k in (1, 2, 4)}
    J = dict(res=res, alpha=alpha, F=F, F_raw=F_raw, t_zr_lru=t_zr_lru, t_zr_rand=t_zr_rand, gate=gate, g1chk=g1chk, zrchk=zrchk, zrrand=zrrand, tau1=tau1,
             nd_sha256=B.sha_of(HERE / 'nd.py'), elapsed_s=time.time() - t_start, t_start=t_start, t_end=time.time())
    (OUT / ('time_gate_smoke.json' if SM else 'time_gate.json')).write_text(json.dumps(J, ensure_ascii=False, default=float), encoding='utf-8')
    L = ['# E14 14b-4 시간 관문 (한 프로세스·한 스레드, 단계 0 통과 뒤)', '',
         '- 표본: S1 합성 모듈 폭 1.5~1.8 px 양성 600장, S2 B0 실패 ROI 무작위 2,000개(E13 13b-5 와 같은 시드·선택), S3 E13 Zrrand_2 가 고른 ROI 중 무작위 2,000개, S4 E13 Zrlru_2 가 고른 ROI 중 무작위 2,000개(시드 20261218). 해독 출력은 저장하지도 보지도 않았다(시도 여부만 센다).',
         '- 실제 ROI 시간 = 방향 + 여백 확장 + 해독기 전부. 프레임 읽기와 창 자르기는 시간 밖. 모든 해독기를 같은 입력에 한 번씩(해독기마다 20개 예열 뒤).',
         f'- 식(2절, 8-7절): 관문 F + α·k·t ≤ 25 ms, t = max(S1, S2, S3 평균). α = {ALPHA_NUM} / t_Zr(lru) = {ALPHA_NUM} / {t_zr_lru:.2f} = **{alpha:.3f}**. F = 10.4 − α × 1.99 × t_Zr(rand) = 10.4 − {alpha:.3f} × 1.99 × {t_zr_rand:.2f} = **{F_raw:.2f} ms**'
         + (' (음수라 0 을 쓴다)' if F_raw < 0 else '') + f'. 검산: F 는 0~1 ms 근처여야 한다(3 ms 를 넘게 벗어나면 α 나 t_Zr(rand) 의 어긋남으로 적되 값은 그대로 쓴다): **{"벗어남" if abs(F_raw) > 3 else "범위 안(|F| ≤ 3)"}**.',
         f'- nd.py sha256 {J["nd_sha256"][:12]}…, 동결 G1 cascade τ_1 = {tau1}(검산 전용). 걸린 시간 {J["elapsed_s"]:.0f} s.', '',
         '## 해독기별 ROI당 시간 (ms, 평균 / 중앙값 / P95, 시도한 수/표본 수)', '', '| 해독기 | S1 합성 | S2 실제 | S3 Zrrand_2 선택 | S4 Zrlru_2 선택 |', '|---|---|---|---|---|']
    for nm in names:
        L.append(f'| {nm} | ' + ' | '.join(f'{res[nm][s]["mean"]:.1f} / {res[nm][s]["med"]:.1f} / {res[nm][s]["p95"]:.1f} ({res[nm][s]["attempted"]}/{res[nm][s]["n"]})' for s in ('S1', 'S2', 'S3', 'S4')) + ' |')
    L += ['', '## 관문 (F + α·k·t ≤ 25 ms)', '', '| 기법 | t = max(S1, S2, S3 평균) ms | k=1 | k=2 | k=4 | k 중 통과 |', '|---|---|---|---|---|---|']
    for nm in names:
        g = gate[nm]
        ks = [k for k in (1, 2, 4) if g['ok'][k]]
        tag = ' (참고 행)' if nm in ('T0', 'T4o') else (' (대조군)' if nm == 'Zr' else (' (동결 G1, 참고)' if nm == 'G1' else ''))
        L.append(f'| {nm}{tag} | {g["t"]:.1f} | ' + ' | '.join(f'{g["pred"][k]:.1f} ({"통과" if g["ok"][k] else "넘음"})' for k in (1, 2, 4)) + f' | {ks} |')
    L += ['', '## 식 검산 (참고, 관문 아님)', '',
          f'- Zr 대조군, S_rand 식 F + α·k·t_Zr(rand) (F = {F:.2f}): ' + ', '.join(f'k={k} {zrrand[k]:.1f}' for k in (1, 2, 4)) + ' ms. E13 실측 Zrrand_2(시도 1.99/프레임) +10.4 ms.',
          f'- Zr 대조군, S_lru 식 {F_LRU} + α·k·t_Zr(lru): ' + ', '.join(f'k={k} {zrchk[k]:.1f}' for k in (1, 2, 4)) + ' ms. E13 실측 Zrlru_1/2/4 ' + ' / '.join(f'+{ZRLRU_MEAS[k]}' for k in (1, 2, 4)) + ' ms.',
          f'- 동결 G1 (S4 평균 t_G1 = {t_g1_lru:.1f} ms, cascade τ_1): {F_LRU} + α·k·t_G1 = ' + ', '.join(f'k={k} {g1chk[k]:.1f}' for k in (1, 2)) + ' ms. E13 실측 G1lru_1 +28.4, G1lru_2 +34.2 ms. 식이 G1 을 못 맞히면 "조기 거절 해독기에서의 한계"로 적는다(G1 절편은 약 22.5 ms 로 Z·Zr 보다 약 15 ms 크다).', '']
    (OUT / ('time_gate_smoke.md' if SM else 'time_gate.md')).write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
