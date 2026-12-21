#!/usr/bin/env python3
"""E13 규칙 밖 탐색 보고 (계획서 plans/E13_gallo_structure_decode_20261216.md 10-12절 4). 정식 13d·13e 보고(offline.md, live.md)에 섞지 않는다. 보드 측정은 하지 않는다.
  offline   results/e13/explore_offline.md : 오프라인 탐색 (c) = R0d(새 nd.py 로 돈 기준선) + Zrrand_4(S_rand 대조, 시드 20261216). 정식 13d 의 Zrlru_2·Zrrand_2·Zrlru_4 와 같은 표 틀(새 책, 위치 확인, +ms, 관문 (가)~(라), (나2)).
  summary   results/e13/explore.md : 위 표 + 실시간 탐색 보고(live_explore_fb4.md, live_explore_fbr2.md)를 이어 붙인 "탐색" 절 (있는 것만).
규칙(결과 전에 정함): 시간 기준선은 두 가지를 같이 적는다. (A) 13d 와 같은 사후 안 기준선 R0c·R0b 평균(정식 표와 비교용), (B) 바로 앞에 돈 R0d(새 nd.py 판 기준선). (라) 는 두 기준선 모두에서 본다.
관문 (가)~(라), (나2) 셈 틀은 e13_report.py 와 같다. (나2) 눈 판정은 eye_verdicts.json 의 안별 단위 키(같은 규칙: e13_eye_evidence.py explore).
"""
import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import e13_report as R  # noqa: E402
import e11_offline as E11  # noqa: E402

OUT = R.OUT
COMP = ['Zrlru_2', 'Zrrand_2', 'Zrlru_4', 'Zrrand_4']      # 정식 13d 값(앞 셋)과 탐색(Zrrand_4)


def drift(a, b):
    return abs(b['dec_mean'] - a['dec_mean']) / a['dec_mean']


def cmd_offline(a):
    arms = R.load_arms()
    for need in ('R0', 'R0b', 'R0c', 'R0d', 'Zrrand_4', 'Zrlru_4'):
        assert need in arms, f'{need} 이 없다'
    cx = R.Ctx()
    verd = R.J(R.VERD)
    r0 = arms['R0']
    base_p = float(np.mean([arms[n]['dec_mean'] for n in ('R0c', 'R0b')]))
    base_d = arms['R0d']['dec_mean']
    L = ['# E13 규칙 밖 탐색 (c): 오프라인 R0d · Zrrand_4 (정식 13d·13e 와 별개)', '',
         '- 사용자 결정(12-18, 계획 세션 전달)으로 13d 결과(Zrlru_4: 294권, (라) +5.5 ms 초과)를 본 뒤 정한 규칙 밖 탐색이다. 정식 13e 판정(Zrlru_2)에 섞지 않는다. 같은 영상, 새 영상 없음.',
         f'- 시간 기준선 (A) 사후 안 기준선 R0c·R0b 평균 {base_p:.1f} ms (13d 와 같은 방식), (B) 바로 앞에 돈 R0d {base_d:.1f} ms. R0d 는 13e 에서 fb 옵션을 더한 nd.py 로 돈 기준선이다(기본값 동일성은 identity_13e.md 통과, 아래 R0d 출력이 R0b 와 같음을 확인).', '']
    for n in ('R0', 'R0c', 'R0b', 'R0d'):
        x = arms[n]
        o = E11.others_for(x)
        L.append(f'- {n}: 정답 책 {x["tp"]}/301, 목록 밖 {x["false"]}, 라벨 {len(x["labels"])}/12, dec {x["dec_mean"]:.1f} (P95 {x["dec_p95"]:.1f}) ms, nd.py sha256 {x.get("nd_sha256", "?")[:8]}…, others_user {"-" if o is None else f"{o[0]:.3f}"}')
    same = set(arms['R0d']['texts']) == set(arms['R0b']['texts']) and arms['R0d']['frames_by_text'] == arms['R0b']['frames_by_text']
    L += [f'- R0d 출력 = R0b 출력(문자열 집합·코드별 프레임 수): **{"같다" if same else "다르다"}**',
          f'- 드리프트(dec 평균): R0b 대 R0d {drift(arms["R0b"], arms["R0d"]):.1%}, R0c 대 R0b {drift(arms["R0c"], arms["R0b"]):.1%}, R0c 대 R0d {drift(arms["R0c"], arms["R0d"]):.1%} (13d 쌍 규칙 한도 3%)', '']
    L += ['## 1. 결과 (정답 책은 R0 이 못 읽은 책을 새 책으로 센다)', '',
          '| 안 | 구분 | 정답 책 | 새 책 | 위치 확인 새 책 | 눈 확인 새 책 | 잃은 책 | 새 목록 밖 | 라벨 | dec 평균 ms | P95 ms | +ms (A: R0c·R0b) | +ms (B: R0d) | 실패 ROI/프레임 | 시도/프레임 | 대체 출력 수 |', '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    ev, gate = {}, {}
    for arm in COMP:
        if arm not in arms:
            continue
        res = arms[arm]
        e = R.evaluate_arm(arm, res, r0, cx, verd)
        e['dA'], e['dB'] = res['dec_mean'] - base_p, res['dec_mean'] - base_d
        ev[arm] = e
        kind = '탐색' if arm in R.EXPLORE_ARMS else '정식 13d 값'
        L.append(f'| {arm} | {kind} | {e["books"]} | {len(e["new_books"])} | {e["n_loc"]} | {len(e["eye_new"])} | {len(e["lost"])} | {len(e["new_unl"])} | {len(res["labels"])} | {res["dec_mean"]:.1f} | {res["dec_p95"]:.1f} | '
                 f'{e["dA"]:+.1f} | {e["dB"]:+.1f} | {res["fail_roi_per_frame"]:.1f} | {res["try_per_frame"]:.2f} | {e["n_out"]} |')
    L += ['', '## 2. 관문 (정식 13d 와 같은 정의)', '',
          '| 안 | (가) R0 책 모두 | (나) 새 목록 밖 없음 | (나2) 2층 단위 ≤ 30 | (나2) 오독 0 | (나2) 눈 확인 남음 | (다) 라벨 12/12 | (라A) +20 ms (R0c·R0b) | (라B) +20 ms (R0d) | 판정(라A 기준, 13d 와 같은 방식) |', '|---|---|---|---|---|---|---|---|---|---|']
    for arm, e in ev.items():
        res, tr = arms[arm], e['tr']
        ga, gb = not e['lost'], not e['new_unl']
        g2cap, g2wrong = tr['cap_ok'], not tr['wrong']
        npend = len(tr['pend']) + len(tr['unk'])
        gc = len(res['labels']) == 12
        failed = not (ga and gb and g2cap and g2wrong and gc)
        verdict = '탈락' if failed else ('통과' if npend == 0 else '눈 확인 후 판정')
        if not failed and e['dA'] > 20:
            verdict += ' / (라A) 넘음'
        gate[arm] = dict(core=not failed, pend=npend)
        L.append(f'| {arm} | {"O" if ga else "X " + str(e["lost"])} | {"O" if gb else "X " + str(e["new_unl"])} | {"O" if g2cap else "X"} ({len(tr["t2"])}) | {"O" if g2wrong else "X (" + str(len(tr["wrong"])) + ")"} | '
                 f'{npend} (보류 {len(tr["pend"])}, 판단 불가 {len(tr["unk"])}) | {"O" if gc else "X"} ({len(res["labels"])}) | {"O" if e["dA"] <= 20 else "X"} ({e["dA"]:+.1f}) | {"O" if e["dB"] <= 20 else "X"} ({e["dB"]:+.1f}) | {verdict} |')
    L += ['', '## 3. 새 책 (R0 이 못 읽고 이 안이 읽은 정답 책)', '', '| 안 | 새 책 | 위치 확인된 새 책(위치 맞음 프레임 수) | 눈 확인 새 책 | 위치·눈 모두 미확인 |', '|---|---|---|---|---|']
    for arm, e in ev.items():
        locd = {b: len(f) for b, f in e['loc'].items() if f}
        rest = [b for b in e['new_books'] if b not in locd and b not in e['eye_new']]
        L.append(f'| {arm} | {len(e["new_books"])} | {", ".join(f"{b}({n})" for b, n in locd.items()) or "-"} | {", ".join(e["eye_new"]) or "-"} | {", ".join(rest) or "-"} |')
    if 'Zrlru_4' in ev and 'Zrrand_4' in ev:
        a, b = ev['Zrlru_4'], ev['Zrrand_4']
        la, lb = {x for x, f in a['loc'].items() if f}, {x for x, f in b['loc'].items() if f}
        L += ['', f'- Zrlru_4 대 Zrrand_4: 새 책 {len(a["new_books"])} 대 {len(b["new_books"])}, 위치 확인 새 책 {len(la)} 대 {len(lb)}. 둘 다 {sorted(la & lb)}, Zrlru_4 만 {sorted(la - lb)}, Zrrand_4 만 {sorted(lb - la)}. 시드는 1개뿐이다.']
    L += ['', '## 4. (나2) 눈 확인 단위', '', '| 안 | 출력 | 단위 2층 / 3층(표본) | 눈 ok / wrong / label_error / unknown / 보류 | 3층 wrong 0 일 때 Clopper-Pearson 상한 |', '|---|---|---|---|---|']
    for arm, e in ev.items():
        tr = e['tr']
        L.append(f'| {arm} | {e["n_out"]} | {len(tr["t2"])} / {len(tr["t3"])} ({len(tr["s3"])}) | {len(tr["ok_eye"])} / {len(tr["wrong"])} / {len(tr["lab_err"])} / {len(tr["unk"])} / {len(tr["pend"])} | {"-" if tr["cp"] is None else f"{tr["cp"]:.3f}"} |')
    L += ['', '- 눈 확인은 정식 13d 와 같은 "자리 일관성 확인"이다(숫자를 눈으로 읽은 것이 아님, `eye_evidence_explore.md`).']
    (OUT / 'explore_offline.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('\n'.join(L))


def cmd_summary(a):
    parts = ['# E13 규칙 밖 탐색 (정식 13e 와 섞지 않는다)', '',
             '- 정식 13e 결과(Zrlru_2, cvt=2 구성 3회 통과)와 판정은 `results/e13/live.md` 와 계획서 10-13절에 있다. 이 문서는 사용자 결정(12-18)으로 결과를 본 뒤 정한 "탐색"이다.',
             '- 구성: 오프라인 (c) R0d·Zrrand_4, 실시간 Zrrand_2(`e13_fbr2`)와 실시간 Zrrand_4(`e13_fbr4`)(사용자 결정으로 Zrlru_4 실시간은 재지 않고 무작위 4로 바꿈). 대조군은 탐색 전용(`e13x_br2`, `e13x_br4`, 인자는 정식 `e13_base` 와 같다).', '']
    for f in ('explore_offline.md', 'live_explore_fb4.md', 'live_explore_fbr2.md', 'live_explore_fbr4.md'):
        p = OUT / f
        if p.exists():
            parts += [p.read_text(encoding='utf-8'), '']
    (OUT / 'explore.md').write_text('\n'.join(parts), encoding='utf-8')
    print(f'explore.md ({sum(1 for f in ("explore_offline.md", "live_explore_fb4.md", "live_explore_fbr2.md", "live_explore_fbr4.md") if (OUT / f).exists())}개 절)')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    sp.add_parser('offline')
    sp.add_parser('summary')
    a = ap.parse_args()
    {'offline': cmd_offline, 'summary': cmd_summary}[a.cmd](a)
