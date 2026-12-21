#!/usr/bin/env python3
"""E11 11c 실시간 사다리: 회차 오염 판정(check)과 결과표·합격 기준 L1~L5·고르기 규칙(report). 계획서 plans/E11_nd9_speedup_20261215.md 3절, 9-5, 9-7절.
  check <run_dir> --cfg 설정 --round N   방금 돈 회차의 오염 판정. 오염이면 exit 9 (JSON 한 줄을 출력). 판정은 측정 중 단계 0 대신 아래를 본다:
        oc_events > 0, tj_max > 60 °C, e11_base 의 P95 가 85~121 ms 밖, 실험 외 CPU(others_user, 커널 스레드 제외) 평균 > 0.5 코어(계획서 9-5절).
        실험 외 CPU 는 results/e11/others_cpu.csv(10초 간격)에서 그 회차 tegrastats 구간 중 통째로 들어간 표본(t >= 시작 + 10, t <= 끝)만 평균한다.
  report                              results/e11/live_runs.jsonl 의 ok 회차로 results/e11/live.md 를 쓴다(보드 측정 없음).
회차 기록은 11c 큐 스크립트(run_queue_e11.sh)가 results/e11/live_runs.jsonl 에 한 줄씩 남긴다: cfg, round, pos, dir, avail_mb, attempt, status.
이 스크립트의 판정은 값과 기준의 기계적 비교이며, 최종 판정은 계획 세션이 한다.
"""
import argparse
import json
import re
import shutil
import statistics as st
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
E11 = ROOT / 'results/e11'
OTHERS = E11 / 'others_cpu.csv'
RECS = E11 / 'live_runs.jsonl'
PY = str(ROOT / 'venv-lab/bin/python')
OTH_MAX = 0.5
LADDER = ['e11_base', 'e11_m', 'e11_mf', 'e11_mfs', 'e11_mfsx', 'e11_last_t2']  # 사다리 순서 = 바꾼 것이 늘어나는 순서
A_ONLY = ['e11_m', 'e11_mf', 'e11_mfs']  # L1: 같은 회차 e11_base 와 비교
B_CFG = ['e11_mfsx', 'e11_last_t2']      # L1: 11b 오프라인 B2 결과와 비교
B_ARM = 'B2'
KNOWN = '0372674'
J = lambda p: json.loads(Path(p).read_text(encoding='utf-8'))


def tg_window(d):
    ln = (Path(d) / 'tegrastats.log').read_text().splitlines()
    ep = lambda l: time.mktime(time.strptime(re.match(r'(\d\d-\d\d-\d{4} \d\d:\d\d:\d\d)', l).group(1), '%m-%d-%Y %H:%M:%S'))
    return ep(ln[0]), ep(ln[-1])


def others_for(d):
    """(others_user, others_proc, others_sys, 표본 수) 또는 None"""
    if not OTHERS.exists():
        return None
    t0, t1 = tg_window(d)
    lines = OTHERS.read_text(encoding='utf-8').splitlines()
    col = {n: i for i, n in enumerate(lines[0].split(','))}
    rows = []
    for ln in lines[1:]:
        f = ln.split(',')
        try:
            t = float(f[col['t']])
            v = (float(f[col['others_user']]), float(f[col['others_proc']]), float(f[col['others_sys']]))
        except (ValueError, IndexError, KeyError):
            continue
        if t0 + 10 <= t <= t1:
            rows.append(v)
    return tuple(float(np.mean([r[i] for r in rows])) for i in range(3)) + (len(rows),) if len(rows) >= 3 else None


def cores_used(d):
    """tegrastats 의 CPU 사용률 합 / 100 (켜진 코어만)의 평균"""
    tot = []
    for l in (Path(d) / 'tegrastats.log').read_text().splitlines():
        m = re.search(r'CPU \[([^\]]*)\]', l)
        if m:
            tot.append(sum(int(x.split('%')[0]) for x in m.group(1).split(',') if '%' in x) / 100)
    return float(np.mean(tot)) if tot else float('nan')


def contamination(d, cfg):
    s = J(Path(d) / 'summary.json')
    flags = []
    if s['oc_events'] > 0:
        flags.append('oc_events>0')
    if s['tj_max'] > 60:
        flags.append('tj_max>60')
    if cfg == 'e11_base' and not (85 <= s['lag_p95_ms'] <= 121):
        flags.append('e11_base P95 범위 밖')
    o = others_for(d)
    if o is None:
        flags.append('실험 외 CPU 기록 없음')
    elif o[0] > OTH_MAX:
        flags.append(f'others_user>{OTH_MAX}')
    return flags, o, s


def cmd_check(a):
    flags, o, s = contamination(a.run_dir, a.cfg)
    res = dict(cfg=a.cfg, round=a.round, dir=Path(a.run_dir).name, flags=flags, others_user=None if o is None else round(o[0], 3), others_proc=None if o is None else round(o[1], 3),
               others_sys=None if o is None else round(o[2], 3), others_n=None if o is None else o[3], p95=round(s['lag_p95_ms'], 2), tj_max=s['tj_max'], oc_events=s['oc_events'])
    print(json.dumps(res, ensure_ascii=False))
    if a.pos:  # 큐가 부를 때: 회차 기록을 남기고, 오염이면 results/exp_contaminated/<설정>/ 으로 옮긴다
        rec = dict(cfg=a.cfg, round=a.round, pos=a.pos, dir=Path(a.run_dir).name, avail_mb=a.avail, attempt=a.attempt, status='contaminated' if flags else 'ok', reasons='; '.join(flags),
                   others_user=res['others_user'], p95=res['p95'])
        with open(RECS, 'a', encoding='utf-8') as f:
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
        if flags:
            dst = ROOT / 'results/exp_contaminated' / a.cfg
            dst.mkdir(parents=True, exist_ok=True)
            shutil.move(str(a.run_dir), str(dst / Path(a.run_dir).name))
    sys.exit(9 if flags else 0)


# ------------------------------------------------------------------ report
def obs_set(d):
    return {(t, k, cx, cy) for t, lst in J(Path(d) / 'obs.json').items() for k, cx, cy in lst}


def codes_set(d):
    return {(c['format'], c['text'], c['first_frame']) for c in J(Path(d) / 'codes.json')}


def posthoc(d, tag):
    """E7 12-3 명령과 같은 사후 계산(e8_table.py 와 같은 순서). 결과를 results/e11/posthoc/<tag>/ 에 둔다."""
    o = E11 / 'posthoc' / tag
    o.mkdir(parents=True, exist_ok=True)
    run = lambda args_, f: subprocess.run([PY] + args_, stdout=open(o / f, 'w'), stderr=open(o / (f + '.err'), 'w'), cwd=ROOT, check=True)
    run(['exp/nd_order.py', '--obs', str(d / 'obs.json'), '--motion', str(d / 'motion.csv'), '--out', str(o / 'nd')], 'nd_order.txt')
    run(['exp/order_eval.py', '--codes', str(o / 'nd_codes.json'), '--out', str(o / 'order.json')], 'order.txt')
    run(['exp/shelf_assign.py', '--obs', str(o / 'nd_obs.json'), '--out', str(o / 'shelf.json')], 'shelf.txt')
    ord_, shelf, codes = J(o / 'order.json'), J(o / 'shelf.json'), J(o / 'nd_codes.json')
    cross = sorted(c for c, b in shelf['books'].items() if b['cls'] == '타서가')
    return dict(pair=ord_['pair_agree'], known=(KNOWN in codes and bool(ord_['known_in_obs'])), labels=len(shelf['labels']), cross=cross)


def cmd_report(a):
    import recall  # noqa: E402  (exp/ 는 sys.path 에 있다)
    recs = [json.loads(l) for l in RECS.read_text(encoding='utf-8').splitlines() if l.strip()]
    ok = [r for r in recs if r['status'] == 'ok']
    bad = [r for r in recs if r['status'] != 'ok']
    byk = {(r['cfg'], r['round']): r for r in ok}
    rounds = sorted({r['round'] for r in ok})
    off = J(E11 / f'offline_pass2/{B_ARM}.json')
    off_codes, off_books = set(off['texts']), set(off['texts']) & set(recall.GT)
    L = ['# E11 11c: 실시간 사다리 (실시간 30 fps, 워커 3, 큐 4 drop_oldest, 영상 전체 4,337프레임)', '',
         '조건: Codex 없음, 가용 메모리는 회차마다 아래 열에 적었다(E9·E10 은 가용 약 3 GB, 다른 사용자 앱 상주 조건이었다). 단계 0 은 회차마다 3번 연속 통과 뒤에 시작했고(MEM_MIN 2800, 계획서 9-4), 측정 중 간섭은 `results/e11/others_cpu.csv` 의 others_user(커널 스레드 제외) 평균으로 본다(0.5 코어 초과면 오염, 계획서 9-5).',
         '합격 기준과 고르기 규칙은 계획서 3절(결과를 보기 전에 정함). 이 표는 값과 기준의 기계적 비교이고 최종 판정은 계획 세션이 한다.', '']
    rows = []
    base_of = {}
    for r in rounds:
        b = byk.get(('e11_base', r))
        base_of[r] = Path(ROOT / 'results/exp/e11_base' / b['dir']) if b else None
    for cfg in LADDER:
        for r in rounds:
            rec = byk.get((cfg, r))
            if not rec:
                continue
            d = ROOT / 'results/exp' / cfg / rec['dir']
            s = J(d / 'summary.json')
            f = pd.read_csv(d / 'frames.csv')
            o = others_for(d)
            ph = posthoc(d, f'{cfg}_{rec["dir"]}')
            row = dict(cfg=cfg, round=r, pos=rec['pos'], dir=rec['dir'], avail=rec['avail_mb'], p95=s['lag_p95_ms'], lag=s['lag_mean_ms'], dec=float(f.dec_cpu.mean()), dec95=float(np.percentile(f.dec_cpu, 95)),
                       wait=s['wait_mean_ms'], qwait=float(f.qwait.mean()), pw=s['power_mean_w'], cores=cores_used(d), tj=s['tj_max'], oc=s['oc_events'], fps=s['proc_fps'], drop=s['drop_pct'],
                       jd=s['job_drop'], ou=None if o is None else o[0], op=None if o is None else o[1], osy=None if o is None else o[2], ph=ph, attempt=rec['attempt'])
            codes = {c['text'] for c in J(d / 'codes.json')}
            books = codes & set(recall.GT)
            if cfg == 'e11_base':
                row['L1'] = None
                row['L1txt'] = f'기준(대조군): 코드 {len(codes)}개, 정답 책 {len(books)}'
            elif cfg in A_ONLY:
                b = base_of.get(r)
                same_obs = b is not None and obs_set(d) == obs_set(b)
                same_codes = b is not None and codes_set(d) == codes_set(b)
                row['L1'] = same_obs and same_codes
                row['L1txt'] = f'obs {"=" if same_obs else "≠"}, codes {"=" if same_codes else "≠"} (같은 회차 e11_base)'
            else:  # B2(dsc=0)가 들어가 출력이 달라지므로 L1 대상이 아니다(계획 세션 결정). 11b 오프라인 B2 와 같은지는 기록용 열로만 적는다
                row['L1'] = None
                row['L1txt'] = 'L1 대상 아님'
            row['b2'] = None if cfg not in B_CFG else (codes == off_codes and books == off_books)
            row['b2txt'] = '-' if cfg not in B_CFG else f'코드 {len(codes)}개 {"=" if codes == off_codes else "≠"} 11b {B_ARM} {len(off_codes)}개, 정답 책 {len(books)} {"=" if books == off_books else "≠"} {len(off_books)}'
            row['L2'] = round(s['proc_fps']) == 30 and s['drop_pct'] == 0 and s['job_drop'] == 0
            row['L3'] = s['lag_p95_ms'] <= 100
            row['L4'] = s['power_mean_w'] <= 8
            mot_same = cfg == 'e11_base' or (base_of.get(r) is not None and (d / 'motion.csv').read_text() == (base_of[r] / 'motion.csv').read_text())
            row['L5'] = ph['pair'] >= 0.995 and ph['known'] and ph['labels'] == 12 and not ph['cross'] and mot_same
            row['mot'] = mot_same
            rows.append(row)
    L += ['## 회차별 값', '', '| 설정 | 회차 | 순서 | 폴더 | 가용 MB | P95 ms | lag 평균 | dec 평균 | dec P95 | wait | qwait | 전력 W | 사용 코어 | tj max | oc | fps | drop% | job_drop | others_user (proc, sys) | 시도 |', '|' + '---|' * 20]
    for x in rows:
        ou = '-' if x['ou'] is None else f'{x["ou"]:.2f} ({x["op"]:.2f}, {x["osy"]:.2f})'
        L.append(f'| {x["cfg"]} | {x["round"]} | {x["pos"]} | {x["dir"]} | {x["avail"]} | {x["p95"]:.1f} | {x["lag"]:.1f} | {x["dec"]:.1f} | {x["dec95"]:.1f} | {x["wait"]:.2f} | {x["qwait"]:.2f} | {x["pw"]:.2f} | {x["cores"]:.2f} | {x["tj"]:.1f} | {x["oc"]} | {x["fps"]:.2f} | {x["drop"]} | {x["jd"]} | {ou} | {x["attempt"]} |')
    L += ['', '## 합격 기준 L1~L5 (회차별)', '', '| 설정 | 회차 | L1 결과 (A류만: 같은 회차 e11_base 와 obs·codes) | L2 30fps·drop 0·job_drop 0 | L3 P95≤100 | L4 전력≤8 W | L5 순서 쌍별 일치 / 0372674 / 라벨 / 타서가 / motion.csv | 기록용(판정 아님): B2 포함 설정의 코드 집합 = 11b 2차 B2 오프라인 |', '|---|---|---|---|---|---|---|---|']
    mk = lambda v: '-' if v is None else ('O' if v else '**X**')
    for x in rows:
        ph = x['ph']
        L.append(f'| {x["cfg"]} | {x["round"]} | {mk(x["L1"])} {x["L1txt"]} | {mk(x["L2"])} | {mk(x["L3"])} | {mk(x["L4"])} | {mk(x["L5"])} {100 * ph["pair"]:.2f}% / {ph["known"]} / {ph["labels"]}/12 / {len(ph["cross"])} / {"=" if x["mot"] else "≠"} | {mk(x["b2"])} {x["b2txt"]} |')
    badb2 = [f'{x["cfg"]} 회차 {x["round"]}' for x in rows if x['b2'] is False]
    L += ['', '- 기록용 확인: ' + ('**mfsx/last_t2 의 코드 집합이 11b 2차 B2 와 다른 회차가 있다 → 판정 전에 버그 가능성으로 먼저 계획 세션에 알린다: ' + ', '.join(badb2) + '**' if badb2 else 'B2 포함 설정의 모든 회차가 11b 2차 B2 의 코드 집합과 같다.')]
    # 설정별
    L += ['', '## 설정별 (3회)', '', '| 설정 | 회차 수 | P95 평균 ms (회차별) | e11_base 대비 P95 차 (같은 회차 쌍) | lag 평균 | dec 평균 | 전력 평균 W | 사용 코어 평균 | 모든 회차 L1~L5 | 대상 |', '|---|---|---|---|---|---|---|---|---|---|']
    cfgs = {}
    for cfg in LADDER:
        xs = [x for x in rows if x['cfg'] == cfg]
        if not xs:
            continue
        passed = all(x['L2'] and x['L3'] and x['L4'] and x['L5'] and (x['L1'] is not False) for x in xs) and len(xs) == len(rounds)
        cfgs[cfg] = dict(xs=xs, p95=st.mean(x['p95'] for x in xs), pw=st.mean(x['pw'] for x in xs), passed=passed)
        paired = [x['p95'] - byk_p for x in xs for byk_p in [next((y['p95'] for y in rows if y['cfg'] == 'e11_base' and y['round'] == x['round']), float('nan'))]]
        L.append(f'| {cfg} | {len(xs)} | {cfgs[cfg]["p95"]:.1f} ({", ".join(f"{x["p95"]:.1f}" for x in xs)}) | {st.mean(paired):+.1f} ({", ".join(f"{v:+.1f}" for v in paired)}) | {st.mean(x["lag"] for x in xs):.1f} | '
                 f'{st.mean(x["dec"] for x in xs):.1f} | {cfgs[cfg]["pw"]:.2f} | {st.mean(x["cores"] for x in xs):.2f} | {"O" if passed else "**X**"} | {"기준(대조군)" if cfg == "e11_base" else ""} |')
    # 고르기
    el = [c for c in LADDER if c in cfgs and cfgs[c]['passed']]  # e11_base 도 L2~L5 를 지나면 후보다(L1 대상 아님). 뽑히면 "변경 없음"
    L += ['', '## 고르기 규칙 (계획서 3절)', '']
    if not el:
        L.append('- L1~L5 를 3회 모두 지난 설정이 없다. → "E11 이득 없음"으로 보고하고 nd9 를 그대로 쓴다(계획 세션이 판단).')
    else:
        best = min(el, key=lambda c: cfgs[c]['p95'])
        pick = best
        for c in LADDER:  # 사다리 앞쪽 = 더 단순
            if c in el and LADDER.index(c) < LADDER.index(best) and cfgs[c]['p95'] - cfgs[best]['p95'] <= 2 and cfgs[c]['pw'] - cfgs[best]['pw'] <= 0.1:
                pick = c
                break
        base_p95 = cfgs['e11_base']['p95']
        gain = base_p95 - cfgs[pick]['p95']
        L += [f'- 지난 설정: {", ".join(f"{c}(P95 평균 {cfgs[c]["p95"]:.1f})" for c in el)}', f'- P95 평균이 가장 낮은 설정: {best} ({cfgs[best]["p95"]:.1f} ms)',
              f'- 단순한 설정 규칙(P95 2 ms 안, 전력 +0.1 W 이하) 적용 뒤 고른 설정: **{pick}** (P95 평균 {cfgs[pick]["p95"]:.1f} ms, 전력 평균 {cfgs[pick]["pw"]:.2f} W)',
              f'- e11_base P95 평균 {base_p95:.1f} ms 대비 {gain:+.1f} ms 낮다 → ' + ('**변경 없음** (e11_base 가 뽑혔다, nd10 후보 없음)' if pick == 'e11_base' else ('**nd10 후보** (5 ms 이상)' if gain >= 5 else '"E11 이득 없음" (5 ms 미만)'))]
    L += ['', '## 오염으로 옮긴 회차 (results/exp_contaminated/, 다시 돌았음)', '']
    L += [f'- {r["cfg"]} 라운드 {r["round"]} 순서 {r["pos"]} 시도 {r["attempt"]}: {r["dir"]} — {r.get("reasons", "")}' for r in bad] or ['- 없음']
    (E11 / 'live.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('\n'.join(L))


if __name__ == '__main__':
    sys.path.insert(0, str(ROOT / 'exp'))
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('check')
    c.add_argument('run_dir')
    c.add_argument('--cfg', required=True)
    c.add_argument('--round', type=int, required=True)
    c.add_argument('--pos', type=int, default=0)       # 큐가 줄 때만: 그 라운드의 순서
    c.add_argument('--avail', type=int, default=0)     # 시작 직전 MemAvailable (MB)
    c.add_argument('--attempt', type=int, default=1)
    sub.add_parser('report')
    a = ap.parse_args()
    {'check': cmd_check, 'report': cmd_report}[a.cmd](a)
