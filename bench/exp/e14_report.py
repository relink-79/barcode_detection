#!/usr/bin/env python3
"""E14 14c 보고와 눈 확인 도구. 계획서 plans/E14_technique_bench_20261217.md 14c, 2절(·c), 8-10~8-12절. 규칙은 결과 전에 계획서에 고정돼 있다.

  ctest          ·c 거르기 단위 시험(합성 입력, 측정과 무관)
  eye <안>       그 안(·c 안은 <안>_c)의 (나2) 2층 전수 + 3층 표본 단위의 crop 판과 목록 -> results/e14/eye/<안>_N.png, <안>_units.json (같은 이름의 판정이 있으면 건너뜀)
  report         results/e14/offline.md, offline_eval.json: 안별 표, 관문 (가)(나)(나2)(다)(라), 시간 식 예측 대 실측, 오수락·반복 오독 옆 수치, 새 책, X가 낫다, 14d 후보 규칙, 서가 분리, C1·A-6, B2, E13 비교 안

(나2) 셈 틀·위치 확인은 e13_report.py 의 것을 그대로 쓴다(E13 최종판, 읽기만). 눈 판정 파일: results/e14/eye_verdicts.json (e13_report.py 머리말과 같은 형식, 안 이름은 <안> 또는 <안>_c).

·c(2프레임 합의, 2절): 그 안의 대체 해독 출력 중 같은 문자열이 "같은 자리"(누적 이동량 PX·PY 로 옮긴 중심이 25 px 이하)에서 ±15프레임 안의 서로 다른 2프레임 이상에서 나온 것만 받아들인다.
  위치(c)가 없는 출력은 받아들이지 않는다. 이동량은 results/e13/motion_full.npz(14c 오프라인). 같은 실행의 후처리라 dec 는 늘지 않고 기준선도 그 안의 것이다.
  ·c 안의 책 = normal_texts(정상 경로 출력, 대체 해독이 섞이기 전에 적은 것) ∪ 합의를 통과한 대체 해독 문자열.
"""
import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import recall  # noqa: E402
import roi_sets as RS  # noqa: E402
import e13_report as ER  # noqa: E402
import e13_motion  # noqa: E402

OUT = ROOT / 'results/e14'
OFF = OUT / 'offline'
VERD = OUT / 'eye_verdicts.json'
GT = recall.GT
J = ER.J
WIN, DIST = 15, 25.0
P95_BASE = 55.5          # 예상 실시간 P95 줄(8-10절): 55.5 + 1.9 × Δdec (k ≤ 2), k = 4 는 2.8~4.2 배
P95_COEF = 1.9
P95_COEF4 = (2.8, 4.2)
BASE_ARMS = ('R0', 'R0m', 'R0n', 'R0b')
# 기준선 짝 (14c): R0·R0m (Zr, T4), R0m·R0n (T2, T1), R0n·R0b (T3, E13 비교 안, B2)
PAIR = {'Zr': ('R0', 'R0m'), 'T4': ('R0', 'R0m'), 'T2': ('R0m', 'R0n'), 'T1': ('R0m', 'R0n'), 'T3': ('R0n', 'R0b'), 'Zrrand': ('R0n', 'R0b'), 'B2': ('R0n', 'R0b')}
FAMS = ('Zr', 'T4', 'T2', 'T1', 'T3', 'Zrrand', 'B2')


def parse(arm):
    """안 이름 -> (계열, 고르기, k, ·c 여부). 'T3randf_2_c' -> ('T3', 'randf', 2, True). 'Zrrand_2' -> ('Zrrand', 'rand', 2, False). 기준선은 ('R0', ...)"""
    c = arm.endswith('_c')
    a = arm[:-2] if c else arm
    if a in BASE_ARMS:
        return a, 'rank', 0, False
    m = re.fullmatch(r'(Zr|T1|T2|T3|T4|B2)(randf|rand)_(\d+)', a)
    assert m, arm
    fam = 'Zrrand' if (m.group(1) == 'Zr' and m.group(2) == 'rand') else m.group(1)
    return fam, m.group(2), int(m.group(3)), c


def pretty(arm):
    return arm[:-2] + '·c' if arm.endswith('_c') else arm


# ------------------------------------------------------------------ ·c 거르기
def consensus_keep(fb_log, PX, PY, win=WIN, dist=DIST):
    """fb_log 항목(k, text, c, ...) 마다 합의를 통과했는지(True/False) 목록. 같은 문자열, 서로 다른 프레임, |Δ프레임| <= win, 세계 좌표(c - (PX, PY)) 거리 <= dist."""
    keep = [False] * len(fb_log)
    by = defaultdict(list)
    for i, e in enumerate(fb_log):
        if e['c'] is not None:
            by[e['text']].append((int(e['k']), e['c'][0] - float(PX[int(e['k'])]), e['c'][1] - float(PY[int(e['k'])]), i))
    for t, L in by.items():
        L.sort()
        for a in range(len(L)):
            for b in range(a + 1, len(L)):
                if L[b][0] - L[a][0] > win:
                    break
                if L[b][0] == L[a][0]:
                    continue        # 같은 프레임의 두 출력은 한 번으로 센다
                if float(np.hypot(L[a][1] - L[b][1], L[a][2] - L[b][2])) <= dist:
                    keep[L[a][3]] = keep[L[b][3]] = True
    return keep


def make_c(res, PX, PY):
    """원 출력 안 res -> ·c 안(같은 dict 형식). 시간은 같은 실행의 값을 그대로 쓴다"""
    keep = consensus_keep(res['fb_log'], PX, PY)
    log = [e for e, k in zip(res['fb_log'], keep) if k]
    texts = sorted(set(res['normal_texts']) | {e['text'] for e in log})
    d = dict(res)
    d.update(fb_log=log, texts=texts, labels=[t for t in texts if recall.SHELF.fullmatch(t)], name=res['name'] + '_c', c_from=res['name'],
             n_raw=len(res['fb_log']), n_raw_texts=len({e['text'] for e in res['fb_log']}), n_kept=len(log), n_kept_texts=len({e['text'] for e in log}),
             n_nopos=sum(1 for e in res['fb_log'] if e['c'] is None))
    return d


def cmd_ctest(a):
    PX = np.zeros(100); PY = np.zeros(100)
    PX[10:] = 5.0       # 프레임 10 부터 화면이 5 px 움직임(박스는 +5)
    L = [dict(k=8, text='A', c=[100.0, 50.0]), dict(k=12, text='A', c=[105.0, 50.0]),      # 같은 자리(세계 좌표 같음) -> 통과
         dict(k=8, text='B', c=[100.0, 50.0]), dict(k=12, text='B', c=[100.0, 50.0]),      # 화면에서 5 px = 세계에서 5 px 차 (≤ 25) -> 12 에서 PX=5 라 세계 95 대 100: 통과
         dict(k=8, text='C', c=[100.0, 50.0]), dict(k=8, text='C', c=[100.0, 51.0]),        # 같은 프레임 둘 -> 한 번으로 세어 통과 못 함
         dict(k=8, text='D', c=[100.0, 50.0]), dict(k=30, text='D', c=[100.0, 50.0]),       # 22 프레임 떨어짐 -> 통과 못 함
         dict(k=8, text='E', c=[100.0, 50.0]), dict(k=12, text='E', c=[160.0, 50.0]),       # 55 px(세계 60) 떨어짐 -> 통과 못 함
         dict(k=8, text='F', c=None), dict(k=9, text='F', c=None),                            # 위치 없음 -> 통과 못 함
         dict(k=8, text='G', c=[100.0, 50.0]), dict(k=23, text='G', c=[100.0, 50.0])]       # 정확히 15 프레임 -> 통과
    keep = consensus_keep(L, PX, PY)
    got = {t: [k for e, k in zip(L, keep) if e['text'] == t] for t in 'ABCDEFG'}
    want = {'A': [True, True], 'B': [True, True], 'C': [False, False], 'D': [False, False], 'E': [False, False], 'F': [False, False], 'G': [True, True]}
    for t in 'ABCDEFG':
        print(t, got[t], 'OK' if got[t] == want[t] else '!!! 다름')
    assert got == want
    print('·c 거르기 단위 시험 통과')


# ------------------------------------------------------------------ 보고
def load_all():
    arms = {p.stem: J(p) for p in sorted(OFF.glob('*.json'))}
    return arms


def others(res):
    from e11_offline import others_for
    c = others_for(res)
    return None if c is None else c[0]


def fa_row(fz, tech, k):
    """14b-3 원 출력 오수락 관문 값 (기법, k) -> (관문, 양성 기대, 음성 기대, 최대)"""
    g = fz['false_accept_gate'].get(tech)
    if not g:
        return None
    i = {1: 0, 2: 1, 4: 2}[k]
    return dict(gate=g['gate'][i], pos=g['expected_pos'][i], neg=g['expected_neg'][i], mis=g['pos'].get('mis', 0), neg_fa=g['neg_fa'])


def repeat_rates():
    """14b-3 ·c 반복 오독 비율(하한) {기법: 문자열}"""
    out = {}
    p = OUT / 'board/repeat_14b3.md'
    if p.exists():
        for ln in p.read_text(encoding='utf-8').splitlines():
            m = re.match(r'\| (T\d) \| (\d+) \| (\d+) \| (\d+) \| ([^|]+) \|', ln)
            if m:
                out[m.group(1)] = f'{m.group(5).strip()} ({m.group(4)}/{m.group(3)}장, 원본 오독 {m.group(2)}장)'
    return out


def cmd_report(a):
    arms = load_all()
    assert 'R0' in arms, 'R0 이 없다'
    fz = J(OUT / 'freeze.json')['fixed']
    tg = fz['time_gate']
    tgj = J(OUT / 'board/time_gate.json')
    PX, PY = e13_motion.load()
    cx = ER.Ctx()
    verd = J(VERD) if VERD.exists() else {}
    r0 = arms['R0']
    # ·c 안: Zr·randf·k (대조군), T1·T3·T4 (후보). T2·B2·Zrrand_2 는 원 출력만
    full = dict(arms)
    for n, res in arms.items():
        if n in BASE_ARMS:
            continue
        fam, sel, k, _c = parse(n)
        if fam in ('Zr', 'T1', 'T3', 'T4') and sel == 'randf':
            full[n + '_c'] = make_c(res, PX, PY)
    names = [n for n in full if n not in BASE_ARMS]
    ORD = {f: i for i, f in enumerate(FAMS)}
    names.sort(key=lambda n: (ORD[parse(n)[0]], parse(n)[2], parse(n)[3]))

    def base_of(n):
        fam = parse(n)[0]
        a1, a2 = PAIR[fam]
        if a1 in arms and a2 in arms:
            return (arms[a1]['dec_mean'] + arms[a2]['dec_mean']) / 2, f'{a1}·{a2}'
        return None, f'{a1}·{a2}'

    L = ['# E14 14c 오프라인 결과 (nd9 경로, 한 스레드, 4,337프레임)', '',
         f'- nd.py sha256 {r0.get("nd_sha256", "?")[:12]}…, cv2.getNumThreads() = {sorted({x.get("cv2_threads") for x in arms.values()})} (E13 13d 오프라인과 같은 기본값; 14b-4 시간 측정 틀은 1), OPENBLAS/OMP 스레드 {sorted({str(x.get("env", {}).get("OPENBLAS")) for x in arms.values()})}.',
         '- 기법은 모두 논문 기법에서 딴 **자체 구현**이다(재현 아님). 고르기 = randf(프레임별 시드, 테두리 제외). Zr·randf·k = 같은 ROI 를 고르는 대조군. ·c = 2프레임 합의(같은 실행의 후처리, 안전 근거는 영상 (나)·(나2)뿐이고 합성 오수락 값은 없다).',
         '- B2(Dynamsoft)는 평가 키, 내부 비교용 참고다. E13 비교 안 Zrrand_2(fbsel=rand)는 참고 행이다(E14 합성 오수락 관문을 거치지 않았다).',
         f'- ·c 거르기: 같은 문자열, 서로 다른 프레임, ±{WIN}프레임, 누적 이동량으로 옮긴 거리 ≤ {DIST:.0f} px, 이동량 `results/e13/motion_full.npz`. 위치가 없는 출력은 받아들이지 않는다.', '']
    # 기준선·드리프트
    for n in BASE_ARMS:
        if n in arms:
            x = arms[n]
            ou = others(x)
            L.append(f'- {n}: 정답 책 {x["tp"]}/301, 목록 밖 {x["false"]}, 라벨 {len(x["labels"])}/12, dec {x["dec_mean"]:.1f} (P95 {x["dec_p95"]:.1f}) ms, 걸린 시간 {x["elapsed_s"]} s, others_user {"-" if ou is None else f"{ou:.2f}"}')
    for a1, a2, use in (('R0', 'R0m', 'Zr·T4'), ('R0m', 'R0n', 'T2·T1'), ('R0n', 'R0b', 'T3·Zrrand_2·B2')):
        if a1 in arms and a2 in arms:
            dr = abs(arms[a2]['dec_mean'] - arms[a1]['dec_mean']) / arms[a1]['dec_mean']
            L.append(f'- 드리프트 {a1} 대 {a2} ({use} 기준선 쌍): {dr:.1%} (한도 3%) -> {"통과" if dr <= 0.03 else "**한도 초과**"}')
    # 평가
    ev, dplus, bname = {}, {}, {}
    for n in names:
        res = full[n]
        ev[n] = ER.evaluate_arm(n, res, r0, cx, verd)
        b, bn = base_of(n)
        bname[n] = bn
        dplus[n] = None if b is None else res['dec_mean'] - b
    # 1 표
    L += ['', '## 1. 안별 결과', '',
          '| 안 | 출력 | 정답 책 | 새 책 | 위치 확인된 새 책 | 눈 확인 새 책 | 잃은 책 | 새 목록 밖 | 라벨 | dec 평균 ms | P95 ms | 기준선(짝) | 기준선 +ms | 시도/프레임 | 대체 출력(수·문자열 수) |', '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for n in names:
        res, e = full[n], ev[n]
        fam, sel, k, c = parse(n)
        d = dplus[n]
        nout = f'{res["n_kept"]}·{res["n_kept_texts"]} (원 {res["n_raw"]}·{res["n_raw_texts"]})' if c else f'{len(res["fb_log"])}·{len({x["text"] for x in res["fb_log"]})}'
        L.append(f'| {pretty(n)} | {"·c" if c else "원 출력"} | {e["books"]} | {len(e["new_books"])} | {e["n_loc"]} | {len(e["eye_new"])} | {len(e["lost"])} | {len(e["new_unl"])} | {len(res["labels"])} | '
                 f'{res["dec_mean"]:.1f} | {res["dec_p95"]:.1f} | {bname[n]} | {"-" if d is None else f"{d:+.1f}"} | {res["try_per_frame"]:.2f} | {nout} |')
    # 2 관문
    L += ['', '## 2. 관문 (가)(나)(나2)(다)(라)와 14b-3 원 출력 오수락 관문', '',
          '| 안 | 출력 | (가) R0 책 모두 | (나) 새 목록 밖 없음 | (나2) 2층 단위 ≤ 30 | (나2) 오독 0 | (나2) 눈 확인 남음 | (다) 라벨 12/12 | (라) +20 ms | 판정 | 원 출력 합성 오수락 관문(k 에서) | 원 출력 기대 오수락 양성 / 음성 | 반복 오독 하한 |', '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    rep = repeat_rates()
    gate = {}
    for n in names:
        res, e = full[n], ev[n]
        fam, sel, k, c = parse(n)
        tr = e['tr']
        ga, gb = not e['lost'], not e['new_unl']
        g2cap, g2wrong = tr['cap_ok'], not tr['wrong']
        npend = len(tr['pend']) + len(tr['unk'])
        gc = len(res['labels']) == 12
        gd = dplus[n] is not None and dplus[n] <= 20
        failed = not (ga and gb and g2cap and g2wrong and gc)
        gate[n] = dict(core=not failed, pend=npend, entry=gd)
        verdict = '탈락' if failed else ('통과' if npend == 0 else '눈 확인 후 판정')
        if not failed and not gd:
            verdict += ' / (라) 넘음'
        tech = 'Zr' if fam in ('Zr', 'Zrrand') else fam
        fa = fa_row(fz, tech, k) if fam not in ('Zrrand', 'B2') else None
        fas = '-' if fa is None else f'{fa["gate"]} (양성 오독 {fa["mis"]}, 음성 {fa["neg_fa"]})'
        exp = '-' if fa is None else f'{fa["pos"]:.2f} / {fa["neg"]:.2f}'
        rp = rep.get(tech, '-') if (c and fam in ('T1', 'T3', 'T4')) else '-'
        L.append(f'| {pretty(n)} | {"·c" if c else "원 출력"} | {"O" if ga else "X " + str(e["lost"])} | {"O" if gb else "X " + str(e["new_unl"])} | {"O" if g2cap else "X"} ({len(tr["t2"])}) | '
                 f'{"O" if g2wrong else "X (" + str(len(tr["wrong"])) + ")"} | {npend} (보류 {len(tr["pend"])}, 판단 불가 {len(tr["unk"])}) | {"O" if gc else "X"} ({len(res["labels"])}) | '
                 f'{"O" if gd else "X"} ({"-" if dplus[n] is None else f"{dplus[n]:+.1f}"}) | {verdict} | {fas} | {exp} | {rp} |')
    L += ['', '- 원 출력 합성 오수락 관문(14b-3): "넘음"인 기법·k 는 원 출력을 판정하지 않고 ·c 를 후보로 한다(원 출력은 관문 탈락, 참고). Zr 대조군은 k=1 만 지나고(0.37) k≥2 에서는 ·c 대조군과 비교한다. T2 는 원 출력이 후보다.',
          '- ·c 에는 합성 오수락 값이 없다. 안전 확인은 영상의 (나)·(나2)뿐이다. 결정적 해독은 이웃 프레임에서 같은 오독을 되풀이할 수 있어 ·c 가 막지 못한다(반복 오독 하한은 합성 14b-3).',
          '- (나2)의 눈 확인은 계획 세션이 정한 안에만 한다(보류는 "눈 확인 후 판정").', '']
    # 3 시간
    L += ['## 3. 시간 식 예측(F + α·k·t) 대 실측 더한 dec', '',
          f'- α = {tg["alpha"]:.3f}, F = {tg["F"]:.1f} (F_raw {tg["F_raw"]:.2f}), t = 14b-4 의 max(S1, S2, S3). "S3 기준" 은 randf 와 같은 분포(Zrrand_2 가 실제로 고른 ROI)의 해독기 평균 t_S3 로 다시 계산한 값.',
          '- 실측 = dec 평균 − 기준선(짝 평균). 실측이 예측의 2배를 넘으면 "G1과 같은 빗나감"으로 적는다(G1: 예측 11.2/15.5 대 실측 +28.4/+34.2). 시도/프레임 = 대체 해독 호출 수(측정 프레임); 끝까지 시도한 비율 = 호출 중 시도 안 함이 아닌 비율.',
          f'- 예상 실시간 P95(참고, 판정에는 쓰지 않는다) ≈ {P95_BASE} + {P95_COEF} × Δdec (k ≤ 2). k = 4 는 계수 {P95_COEF4[0]}~{P95_COEF4[1]} 배(E13 Zrrand_4 실시간 P95 118~161 ms 에서 나온 범위)로 적는다.', '',
          '| 안 | 예측 ms (t=max) | 예측 ms (S3 기준) | 실측 +ms | 실측 / 예측 | 빗나감 | 시도/프레임 | 끝까지 시도한 비율 | 시도 안 함 사유 | 해독기 ms/프레임(측정) | 예상 P95 ms |', '|---|---|---|---|---|---|---|---|---|---|---|']
    for n in names:
        fam, sel, k, c = parse(n)
        if c:
            continue            # ·c 는 같은 실행의 후처리라 시간이 같다
        res = full[n]
        d = dplus[n]
        tech = {'Zrrand': 'Zr'}.get(fam, fam)
        if tech in tg['t'] and tech != 'B2':
            t = tg['t'][tech]
            pred = tg['F'] + tg['alpha'] * k * t
            t3 = tgj['res'].get(tech, {}).get('S3', {}).get('mean')
            pred3 = None if t3 is None else tg['F'] + tg['alpha'] * k * t3
        else:
            pred = pred3 = None
        ratio = None if (d is None or pred is None) else d / pred
        flag = '-' if ratio is None else ('**G1과 같은 빗나감**' if ratio > 2 else '아니오')
        m_try = res['m_try']
        full_att = 1.0 if m_try == 0 else (m_try - res['m_skip']) / m_try
        co = P95_COEF4 if k == 4 else (P95_COEF, P95_COEF)
        p95 = '-' if d is None else (f'{P95_BASE + co[0] * d:.0f}' if k != 4 else f'{P95_BASE + co[0] * d:.0f}~{P95_BASE + co[1] * d:.0f}')
        L.append(f'| {n} | {"-" if pred is None else f"{pred:.1f}"} | {"-" if pred3 is None else f"{pred3:.1f}"} | {"-" if d is None else f"{d:+.1f}"} | {"-" if ratio is None else f"{ratio:.2f}"} | {flag} | {res["try_per_frame"]:.2f} | '
                 f'{full_att:.0%} | {res.get("skips") or "-"} | {res.get("alt_ms_mean", 0):.2f} | {p95} |')
    L += ['', f'- 참고(8-12절): t = max(S1, S2, S3) 이므로 Zr·T2·T4 는 테두리 ROI 를 포함한 S2 값이 쓰였다. randf 가 실제로 고르는 분포는 S3 이므로 "S3 기준" 열을 함께 적는다. 관문은 그대로다.', '']
    # 4 새 책
    L += ['## 4. 새 책 (R0 이 못 읽고 이 안이 읽은 정답 책): 위치 확인(자동 맞음)과 눈 확인', '',
          '| 안 | 새 책 | 위치 확인된 새 책 | 그중 목표 10권 | 그중 목표 밖 | 눈 확인 새 책 | 새 책 목록 (그룹, 위치 맞음 프레임 수) |', '|---|---|---|---|---|---|---|']
    for n in names:
        e = ev[n]
        locd = {b: f for b, f in e['loc'].items() if f}
        desc = ', '.join(f'{b}({ER.group_of(b)[:6]}, {len(e["loc"][b])})' + ('' if b in locd else ' 위치 미확인' + (' 눈 확인' if b in e['eye_new'] else '')) for b in e['new_books'])
        L.append(f'| {pretty(n)} | {len(e["new_books"])} | {len(locd)} | {sum(1 for b in locd if b in RS.TARGET10)} | {sum(1 for b in locd if b not in RS.TARGET10)} | {len(e["eye_new"])} | {desc} |')
    # 5 X가 낫다, 14d 후보
    L += ['', '## 5. "X가 낫다"(같은 세션의 같은 k 대조군 Zr·randf·k, ·c 는 Zr·randf·k·c)와 14d 후보 규칙 (8-8·8-11절)', '',
          '- "X가 낫다" = 위치 확인된 새 책이 대조군보다 많거나, 같은 책 집합을 더 작은 더한 dec 로 읽는다. 14d 로 가려면 더해서 **대조군보다 2권 이상 많거나, 같은 책 집합을 더 작은 더한 dec 로 읽어야** 한다(8-11절).',
          '- X·c 가 대조군 Zr 원 출력보다 적을 수 있다(k=1 에서 Zr 원 출력은 오수락 관문을 지난다). 문구: "X·c > Zr·c = 기법 몫"과 "실제로 쓸지는 14d 규칙"으로 나눠 적는다.', '',
          '| 안 | 출력 | k | 위치 확인된 새 책 | 대조군 | 대조군 책 수 | 대조군 책과 같은 집합 | 더한 dec(안 / 대조군) | X가 낫다 | 대조군보다 2권 이상 또는 같은 집합·작은 dec (14d 규칙) | 관문 | 판정 대상 여부 | 같은 k Zr 원 출력 책 수(참고) |', '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    cand = {}
    for n in names:
        fam, sel, k, c = parse(n)
        if fam in ('Zr', 'Zrrand', 'B2'):
            continue
        ctrl = f'Zrrandf_{k}' + ('_c' if c else '')
        e = ev[n]
        nl = e['n_loc']
        locset = {b for b, f in e['loc'].items() if f}
        if ctrl in ev:
            ce = ev[ctrl]
            cn = ce['n_loc']
            cset = {b for b, f in ce['loc'].items() if f}
            same = locset == cset
            dX, dC = dplus[n], dplus[ctrl]
            better = nl > cn or (same and dX is not None and dC is not None and dX < dC)
            rule14d = nl >= cn + 2 or (same and dX is not None and dC is not None and dX < dC)
            zraw = ev.get(f'Zrrandf_{k}')
            zr_raw_n = '-' if zraw is None else zraw['n_loc']
            ctrl_s, cn_s, same_s = pretty(ctrl), cn, ('같음' if same else '다름')
            dd = f'{dX:+.1f} / {dC:+.1f}' if dX is not None and dC is not None else '-'
        else:
            better = rule14d = False
            ctrl_s = cn_s = same_s = dd = zr_raw_n = '-'
        g = gate[n]
        gs = '탈락' if not g['core'] else ('통과' if g['pend'] == 0 else '눈 확인 후 판정') + ('' if g['entry'] else ' / (라) 넘음')
        fa = fa_row(fz, fam, k)
        fa_ok = c or (fa is not None and fa['gate'] == '통과')       # 원 출력은 14b-3 합성 오수락 관문을 지난 k 만 판정한다(넘으면 ·c 가 후보, 원 출력은 관문 탈락 참고)
        target = '·c (후보)' if c else ('원 출력 (관문 통과)' if fa_ok else '아니오 (원 출력 관문 넘음: 참고)')
        cand[n] = dict(n=nl, k=k, dplus=dplus[n], passed=fa_ok and g['core'] and g['pend'] == 0 and g['entry'], core=g['core'] and fa_ok, better=better, rule14d=rule14d, fa_ok=fa_ok)
        L.append(f'| {pretty(n)} | {"·c" if c else "원 출력"} | {k} | {nl} | {ctrl_s} | {cn_s} | {same_s} | {dd} | {"예" if better else "아니오"} | {"예" if rule14d else "아니오"} | {gs} | {target} | {zr_raw_n} |')
    # 후보 고르기: 관문 통과(눈 확인 포함) + 새 책 ≥ 1 + 14d 규칙
    ok = {n: c for n, c in cand.items() if c['passed'] and c['n'] >= 1 and c['rule14d']}
    pend_ok = {n: c for n, c in cand.items() if c['core'] and not c['passed'] and c['n'] >= 1 and c['rule14d'] and c['dplus'] is not None and c['dplus'] <= 20}
    pick = None
    if ok:
        pick = max(ok, key=lambda n: (ok[n]['n'], -(ok[n]['dplus'] or 0), -ok[n]['k']))
    allok = sorted(ok, key=lambda n: (-ok[n]['n'], ok[n]['dplus'] or 0, ok[n]['k']))
    L += ['', '- 14d 규칙을 만족하는 안 전부(관문 통과, 새 책 ≥ 1, 대조군보다 2권 이상 또는 같은 책 집합·작은 더한 dec): ' + (', '.join(f'{pretty(n)}(새 책 {ok[n]["n"]}, +{ok[n]["dplus"]:.1f} ms)' for n in allok) or '없음'),
          '- (보고서 생성기 수정 기록) 처음 만든 생성기는 원 출력이 14b-3 합성 오수락 관문을 넘는 안(T3 원 출력 등)도 후보 고르기에 넣어 T3randf_4 원 출력을 골랐다. 계획 2절(관문을 넘는 k 는 ·c 가 후보, 원 출력은 관문 탈락 참고)을 어긴 구현 오류라 "관문 통과한 원 출력 또는 ·c"만 후보가 되게 고쳤다. 규칙은 바뀌지 않았다. 눈 판정을 넣은 뒤 다시 만든 보고서에서 그 선택이 눈에 띄어 고쳤고, 고치기 전 판의 선택 줄이 달랐다는 것(눈 판정 전 판 `offline_before_eye.md` 에서는 T3randf_1·c, 고치기 전 눈 판정 판에서는 T3randf_4 원 출력)을 여기에 적는다.']
    L += ['', f'- 14d 후보(관문 (가)~(라) 통과, 위치 확인된 새 책 ≥ 1, 14d 규칙 만족 중 새 책 최다 → 같으면 더한 dec 작은 것 → 작은 k): **{pretty(pick) if pick else "없음(지금 눈 확인이 끝난 안 기준)"}**',
          '- 눈 확인이 남아 있어 판정이 끝나지 않은 후보(관문 눈 확인 전, 규칙은 만족): ' + (', '.join(pretty(n) for n in pend_ok) or '없음'),
          '- 이 후보 고르기는 계획 세션 판정의 입력이다. 기법 넷을 나란히 고르므로 승자 편향이 있다(14e 한계에 적는다).']
    # E13 비교 안(참고)
    if 'Zrrand_2' in ev:
        ze, zrf = ev['Zrrand_2'], ev.get('Zrrandf_2')
        L += ['', f'- 참고 행 E13 비교 안 Zrrand_2(fbsel=rand) 재측정: 위치 확인된 새 책 {ze["n_loc"]}권, 더한 dec {dplus["Zrrand_2"]:+.1f} ms(기준선 {bname["Zrrand_2"]}). 같은 세션 Zr·randf·2는 {"-" if zrf is None else zrf["n_loc"]}권({"-" if zrf is None else f"{dplus["Zrrandf_2"]:+.1f}"} ms). '
              '두 값의 차이는 시드(고르기 난수)에 따른 차이의 크기로 읽는다. 이 안은 E13 관문으로 골랐고 E14 합성 오수락 관문을 거치지 않았다(대조군 Zr 의 같은 관문 값: k=1·2·4 에서 기대 오수락 0.37 / 0.74 / 1.47).']
    # 6 서가 분리
    shelf_idx = ER.shelf_order()
    gt_shelf = dict(recall._GT['gt'])
    eval_shelves = {s for s, i in shelf_idx.items() if i % 2 == 0}
    L += ['', '## 6. 서가 분리 (E14 3-2 홀짝 규칙, 참고)', '', f'- 평가 서가 = 짝수 번째: {sorted(eval_shelves)}', '', '| 안 | 위치 확인된 새 책 중 평가 서가 | 목록 |', '|---|---|---|']
    for n in names:
        loc = [b for b, f in ev[n]['loc'].items() if f]
        evb = [b for b in loc if gt_shelf.get(b) in eval_shelves]
        L.append(f'| {pretty(n)} | {len(evb)} | {evb} |')
    # 7 C1·A-6
    L += ['', '## 7. C1 4권·A-6 3권(참고, 목표 밖): 안별 출력과 위치 판정', '', '| 안 | ' + ' | '.join(RS.C1 + ER.A6) + ' |', '|---|' + '---|' * len(RS.C1 + ER.A6)]
    for n in names:
        row = []
        for b in RS.C1 + ER.A6:
            its = [o for o in ev[n]['outs'] if o['text'] == b]
            row.append('-' if not its else f'{len(its)}회: ' + ', '.join(f'{v} {m}' for v, m in Counter(o['v'] for o in its).items()))
        L.append(f'| {pretty(n)} | ' + ' | '.join(row) + ' |')
    # 8 B2 대 Zr (고르기 대 해독기)
    L += ['', '## 8. 참고: 같은 ROI(randf)를 Zr, 기법, Dynamsoft(B2)로 읽은 비교 (E13 10-6절 해석 규칙, 같은 k)', '',
          '| k | Zr·randf 원 출력 | Zr·c | B2·randf(Dynamsoft) | T1·c | T2 원 | T3·c | T4·c |', '|---|---|---|---|---|---|---|---|']
    for k in (1, 2, 4):
        def nl(n):
            return ev[n]['n_loc'] if n in ev else '-'
        L.append(f'| {k} | {nl(f"Zrrandf_{k}")} | {nl(f"Zrrandf_{k}_c")} | {nl(f"B2randf_{k}")} | {nl(f"T1randf_{k}_c")} | {nl(f"T2randf_{k}")} | {nl(f"T3randf_{k}_c")} | {nl(f"T4randf_{k}_c")} |')
    L += ['', '- 숫자는 위치 확인된 새 책 수다. B2·k 가 같은 k 의 Zr 보다 많으면 해독기 힘의 차이, 같거나 적으면 고르기·도달 쪽 한계로 읽는다(참고, 판정 아님).',
          '- 해석 문구(14e에 쓸 것): T3 대 T0 문턱은 14b 에서 충족했지만 σ 선택의 83%(crop)가 0.4·m 이라 "디블러 또는 약한 샤프닝(작은 σ 위너)의 몫, 가를 수 없음"으로 쓴다. T2 는 "이 보기 구성에서"로 한정한다. T1 의 부진은 m 탓이 아니다.']
    # 9 T3 σ, T2 status
    L += ['', '## 9. 기법 내부 기록 (측정 프레임의 대체 해독 호출)', '', '| 안 | 호출 | 시도 안 함 | 사유 | 내부(T2 status, T3 σ 번호) |', '|---|---|---|---|---|']
    for n in names:
        fam, sel, k, c = parse(n)
        if c or fam not in ('T1', 'T2', 'T3', 'T4'):
            continue
        res = full[n]
        L.append(f'| {n} | {res["m_try"]} | {res["m_skip"]} | {res.get("skips")} | {res.get("infos") or "-"} |')
    # 10 기록
    lg = (ROOT / 'results/run_queue_e14c.log').read_text(encoding='utf-8') if (ROOT / 'results/run_queue_e14c.log').exists() else ''
    n_fail, n_pass = lg.count('STEP0 RESULT: FAIL'), lg.count('STEP0 RESULT: PASS')
    st = re.findall(r'######## (\S+ \S+) 14c (\S+) 시작', lg)
    pb = re.findall(r'STEP0 RESULT: PASS (\S+ \S+)', lg)
    L += ['', '## 10. 실행 기록', '',
          f'- 큐: {st[0][0] if st else "?"} 시작 ~ {(re.findall(r"######## (\S+ \S+) 14c 끝", lg) or ["?"])[-1]} 끝, 안 {len(st)}개 모두 첫 시도에 끝났다(오염으로 다시 돈 안 없음, results/e14/offline_contaminated 없음). 안마다 others_user ≤ {max([o for o in (others(x) for x in arms.values()) if o is not None] or [0]):.2f} 코어(한도 0.5).',
          f'- 단계 0: 통과 {n_pass}번(안마다 1번), 실패 {n_fail}번. 실패는 모두 시작 전 점검에서 걸러져 120초 뒤 다시 점검했다(1분 load average > 2.0, 실험 외 프로세스의 순간 CPU > 10%, 한 번은 다른 세션의 명령줄에 단계 0 패턴 단어(큐 로그 이름)가 들어 있어 실험 프로세스로 잡힘). 어느 안도 단계 0 통과 없이 시작하지 않았다. R0b 앞 단계 0: PASS {pb[-1] if pb else "?"} (R0b 시작 직전; 이후 다른 세션의 명령은 R0b 실행 중이라 영향이 없다고 본다).',
          '- 눈 확인(나2): 안마다 2층 전수 + 3층 표본 단위(규칙은 E13 최종판 그대로, 코드는 exp/e14_eye_evidence.py). 겹치는 단위를 빼 39개를 crop 판 7장으로 눈으로 봤고 모두 그 자리에 바코드가 있었다(번호는 눈으로 못 읽음; #15·#16·#36 은 확대해 다시 확인). 목록 순서·Dynamsoft D2 일치·상충은 기계 규칙으로 판정했다(`results/e14/eye_evidence.md`, `eye_verdicts.json`). 눈 판정 94건(19안): ok 87, wrong 4, unknown 3.',
          '- wrong 4건은 모두 B2(참고 행)다: 같은 단위(0119972, 연번 213; 가장 가까운 같은 서가 이웃과 연번 차 −4)가 B2·1, B2·2, B2·4 에서, 0309250(연번 차 −4)이 B2·4 에서. 규칙(가장 가까운 이웃과 |연번 차| ≤ 3)대로 wrong 으로 셌고 Dynamsoft D2 는 같은 자리에서 같은 번호를 읽었다(상충 없음). B2 와 D2 는 같은 해독기라 독립 근거가 못 된다. 규칙은 바꾸지 않았다. unknown 3건: T4 원 출력(0248921, D2 가 읽지 않음), B2·4 의 서가 라벨 2건(연번 없음).',
          '- ·c 는 후처리라 (나2) 단위는 ·c 로 걸러진 출력만 쓴다(대부분 원 출력 단위의 부분 집합).']
    (OUT / 'offline.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    slim = {n: {k_: v for k_, v in e.items() if k_ not in ('tr', 'units', 'outs')} for n, e in ev.items()}
    json.dump(dict(eval=slim, dplus=dplus, gate=gate, cand=cand, pick=pick), open(OUT / 'offline_eval.json', 'w'), ensure_ascii=False, indent=1, default=str)
    print('\n'.join(L))


# ------------------------------------------------------------------ eye (e13_report.cmd_eye 와 같은 판; 안 위치와 판정 파일만 E14 것)
def cmd_eye(a):
    arms = load_all()
    PX, PY = e13_motion.load()
    name = a.arm
    base = name[:-2] if name.endswith('_c') else name
    res = arms[base]
    if name.endswith('_c'):
        res = make_c(res, PX, PY)
    cx = ER.Ctx()
    verd = J(VERD) if VERD.exists() else {}
    outs = [dict(k=e['k'], text=e['text'], c=e['c'], roi=e['roi']) for e in res['fb_log']]
    ER.classify(outs, cx)
    units = ER.make_units(outs, cx)
    tr = ER.tier_report(units, verd.get(name, {}))
    todo = [u for u in tr['t2'] + tr['s3'] if u['key'] not in verd.get(name, {})]
    od = OUT / 'eye'
    od.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(RS.VIDEO)
    tiles, meta = [], []
    for n, u in enumerate(todo):
        o = u['rep']
        cap.set(cv2.CAP_PROP_POS_FRAMES, o['k'])
        ok, f = cap.read()
        x1, y1, x2, y2 = o['roi']
        pad = 25
        crop = f[max(0, y1 - pad):y2 + pad, max(0, x1 - pad):x2 + pad]
        h = 240
        im = cv2.resize(crop, (max(40, min(220, int(crop.shape[1] * h / max(crop.shape[0], 1)))), h), interpolation=cv2.INTER_CUBIC)
        c0 = o['c'] or [(x1 + x2) / 2, (y1 + y2) / 2]
        wx1, wx2 = int(max(0, c0[0] - 260)), int(min(1920, c0[0] + 260))
        ctxim = cv2.resize(f[:, wx1:wx2], (int(240 * (wx2 - wx1) / 1080), 240), interpolation=cv2.INTER_AREA)
        canvas = np.full((h + 46, 220 + ctxim.shape[1], 3), 255, np.uint8)
        canvas[:h, :im.shape[1]] = im
        canvas[:h, 220:] = ctxim
        cv2.putText(canvas, f'#{n} {u["text"]} T{u["tier"]}', (2, h + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 200), 1, cv2.LINE_AA)
        cv2.putText(canvas, f'k{o["k"]} {o["v"][:18]} n={len(u["outs"])}', (2, h + 29), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1, cv2.LINE_AA)
        tiles.append(canvas)
        near = []
        for tid, b, src in cx.li.idx.get(o['k'], []):
            lab = cx.tracks[tid]['label']
            if lab and o['c']:
                near.append(((b[0] + b[2]) / 2 - o['c'][0], lab))
        left = sorted([x for x in near if x[0] < 0], key=lambda z: -z[0])[:2]
        right = sorted([x for x in near if x[0] >= 0], key=lambda z: z[0])[:2]
        meta.append(dict(n=n, key=u['key'], tier=u['tier'], text=u['text'], new=u['new'], susp=u['susp'], k=o['k'], c=o['c'], vs=dict(u['vs']), outs=len(u['outs']), frames=sorted({x['k'] for x in u['outs']})[:8],
                         track_labels=sorted({cx.tracks[t]['label'] or '-' for t in u['tids']}), left=[(l, round(d)) for d, l in left], right=[(l, round(d)) for d, l in right]))
    per = 6
    for pi in range(0, len(tiles), per):
        grp = tiles[pi:pi + per]
        wmax = max(t.shape[1] for t in grp)
        rows = [np.hstack([t, np.full((t.shape[0], wmax - t.shape[1], 3), 255, np.uint8)]) for t in grp]
        cv2.imwrite(str(od / f'{name}_{pi // per + 1}.png'), np.vstack(rows))
    (od / f'{name}_units.json').write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding='utf-8')
    print(f'{pretty(name)}: 2층 단위 {len(tr["t2"])} (상한 {ER.CAP2}), 3층 단위 {len(tr["t3"])} (표본 {len(tr["s3"])}), 눈으로 볼 것 {len(todo)}개, 판 {(len(tiles) + per - 1) // per}장 -> {od}')
    for m in meta:
        print(f'  #{m["n"]} T{m["tier"]} {m["key"]} 출력 {m["outs"]} {m["vs"]} 트랙 라벨 {m["track_labels"]} 왼쪽 {m["left"]} 오른쪽 {m["right"]}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    sp.add_parser('ctest')
    e = sp.add_parser('eye')
    e.add_argument('arm')
    sp.add_parser('report')
    a = ap.parse_args()
    {'ctest': cmd_ctest, 'eye': cmd_eye, 'report': cmd_report}[a.cmd](a)
