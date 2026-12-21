#!/usr/bin/env python3
"""E14 14d 실시간 (계획서 plans/E14_technique_bench_20261217.md 8-14·8-15·8-16·8-17절 14d 지시). 회차 오염 판정(check), 결과표·관문(report), (나2) 눈 확인 준비(eye).
E13 13e 의 e13_live.py 와 같은 틀(같은 오염 검사, 같은 F1~F4 정의에서 전력 조건만 뺌)이고, 대체 해독 판정 자료만 ·c 를 지난 관측(fb_obs_c.jsonl)으로 바꾼다.
  check <run_dir> --cfg 설정 --round N --pos P --avail MB --attempt A
        오염 판정(E13 13e 와 같다): oc_events>0, tj_max>60, 실험 외 CPU(others_user)>0.5 코어, 실험 외 CPU 기록 없음. e14d_base 에만 P95 범위 검사(11c e11_mfsx P95 ±10 ms = 40.5~61.2 ms).
        오염이면 results/exp_contaminated/<설정>/ 으로 옮기고 exit 9. 오염이 아니면 기록(results/e14/live_runs.jsonl)하고, e14d_t3c 는 선택·원 출력 일치(selcheck)를 적는다.
        e14d_t3c 가 오염되지 않았는데 F1(P95 ≤ 80, round(fps)=30, drop_pct=0, job_drop=0; 전력은 기록만)을 못 지나면 exit 8 = 조기 중단 조건(8-14절).
  report                     results/e14/live.md (보드 측정 없음). 합격 기준 F1~F4 는 값과 기준의 기계적 비교이고 판정은 계획 세션이 한다.
  eye <names...>             (나2) 눈 확인 준비: units | plates | evidence | verdicts. e14_eye_evidence 의 함수를 쓰되 쓰는 파일은 14c 것과 섞이지 않게 *_14d 로 따로 둔다.
합격 기준 (3회 모두, 8-14·8-15절): F1 P95 ≤ 80 ms, round(proc_fps) = 30, drop_pct = 0, job_drop = 0 (전력 조건 없음, 8-13절)
  F2 순서 쌍별 일치 ≥ 99.5%, 0372674, 라벨 12/12, 타서가 0, motion.csv 가 같은 회차 e14d_base 와 같음
  F3 같은 회차 e14d_base 가 읽은 정답 책을 모두 읽음
  F4 위치 확인된 새 책(같은 회차 e14d_base 가 못 읽은 정답 책 중 위치 규칙이 '맞음'을 낸 책) ≥ 1권, 새 목록 밖 문자열 0, (나2) wrong 0, 보류 0, (나2) 2층 단위 ≤ 30(cap_ok)
  F2~F4 는 ·c 뒤 자료(일반 해독 ∪ ·c 를 지난 관측)로 판정한다.
"""
import argparse
import json
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import e11_live as L11  # noqa: E402
import e13_live as L13  # noqa: E402
import e13_motion  # noqa: E402
import e13_report as R  # noqa: E402
import e14_report as R14  # noqa: E402
import recall  # noqa: E402

E14 = ROOT / 'results/e14'
LIVE = E14 / 'live'
RECS = E14 / 'live_runs.jsonl'
PY = str(ROOT / 'venv-lab/bin/python')
BASE, T3C, ZR2 = 'e14d_base', 'e14d_t3c', 'e14d_zr2'
CFGS = [BASE, T3C, ZR2]
T3_OFF = E14 / 'offline/T3randf_4.json'
VERD14C = E14 / 'eye_verdicts.json'
VERD14D = E14 / 'eye_verdicts_14d.json'
J = L13.J
JL = L13.JL
F1_MSG = 'P95 ≤ 80 ms · round(fps) = 30 · drop_pct = 0 · job_drop = 0'
EXPECT_P95 = '96~116'      # 14c 보고서의 T3·c·4 예상 실시간 P95(계수 2.8~4.2 줄, 판정에 안 쓴 참고)


def f1_of(s):
    return s['lag_p95_ms'] <= 80 and round(s['proc_fps']) == 30 and s['drop_pct'] == 0 and s['job_drop'] == 0


def contamination(d, cfg):
    s = J(Path(d) / 'summary.json')
    flags = []
    if s['oc_events'] > 0:
        flags.append('oc_events>0')
    if s['tj_max'] > 60:
        flags.append('tj_max>60')
    lo, hi = L13.p95_range()
    if cfg == BASE and not (lo <= s['lag_p95_ms'] <= hi):
        flags.append(f'{BASE} P95 범위 밖 ({lo:.1f}~{hi:.1f})')
    o = L11.others_for(d)
    if o is None:
        flags.append('실험 외 CPU 기록 없음')
    elif o[0] > L11.OTH_MAX:
        flags.append(f'others_user>{L11.OTH_MAX}')
    return flags, o, s


def cmd_check(a):
    flags, o, s = contamination(a.run_dir, a.cfg)
    f1 = f1_of(s)
    res = dict(cfg=a.cfg, round=a.round, dir=Path(a.run_dir).name, flags=flags, others_user=None if o is None else round(o[0], 3), others_proc=None if o is None else round(o[1], 3),
               others_sys=None if o is None else round(o[2], 3), others_n=None if o is None else o[3], p95=round(s['lag_p95_ms'], 2), fps=round(s['proc_fps'], 2), drop_pct=s['drop_pct'],
               job_drop=s['job_drop'], tj_max=s['tj_max'], oc_events=s['oc_events'], f1=f1)
    print(json.dumps(res, ensure_ascii=False))
    if a.pos:
        rec = dict(cfg=a.cfg, round=a.round, pos=a.pos, dir=Path(a.run_dir).name, avail_mb=a.avail, attempt=a.attempt, status='contaminated' if flags else 'ok', reasons='; '.join(flags),
                   others_user=res['others_user'], p95=res['p95'], f1=f1)
        with open(RECS, 'a', encoding='utf-8') as f:
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
        if flags:
            dst = ROOT / 'results/exp_contaminated' / a.cfg
            dst.mkdir(parents=True, exist_ok=True)
            shutil.move(str(a.run_dir), str(dst / Path(a.run_dir).name))
    if flags:
        sys.exit(9)
    if a.cfg == T3C and a.pos:       # 오염되지 않은 T3·c: 선택·원 출력 일치(기록만, 판정에 안 씀)를 적는다
        out = LIVE / f'selcheck_T3randf_4_r{a.round}_a{a.attempt}.md'
        r = subprocess.run([PY, '-I', str(HERE / 'e14_randf_live_check.py'), str(a.run_dir), '--off', str(T3_OFF), '--label', 'T3·randf·4', '--round', str(a.round), '--out', str(out)],
                           capture_output=True, text=True, cwd=ROOT)
        if r.returncode != 0:
            print('selcheck 실행 오류(측정은 유효): ' + r.stderr[-300:])
    if a.cfg == T3C and not f1:
        sys.exit(8)
    sys.exit(0)


# ------------------------------------------------------------------ report
def posthoc(d, tag):
    """E7 12-3 명령과 같은 사후 계산(e13_live.posthoc 와 같은 순서). 결과를 results/e14/live_posthoc/<tag>/ 에 둔다."""
    o = E14 / 'live_posthoc' / tag
    o.mkdir(parents=True, exist_ok=True)
    run = lambda args_, f: subprocess.run([PY] + args_, stdout=open(o / f, 'w'), stderr=open(o / (f + '.err'), 'w'), cwd=ROOT, check=True)
    run(['exp/nd_order.py', '--obs', str(d / 'obs.json'), '--motion', str(d / 'motion.csv'), '--out', str(o / 'nd')], 'nd_order.txt')
    run(['exp/order_eval.py', '--codes', str(o / 'nd_codes.json'), '--out', str(o / 'order.json')], 'order.txt')
    run(['exp/shelf_assign.py', '--obs', str(o / 'nd_obs.json'), '--out', str(o / 'shelf.json')], 'shelf.txt')
    ord_, shelf, codes = J(o / 'order.json'), J(o / 'shelf.json'), J(o / 'nd_codes.json')
    cross = sorted(c for c, b in shelf['books'].items() if b['cls'] == '타서가')
    return dict(pair=ord_['pair_agree'], known=(L11.KNOWN in codes and bool(ord_['known_in_obs'])), labels=len(shelf['labels']), cross=cross)


def code_texts(d):
    return {c['text'] for c in J(Path(d) / 'codes.json')}


def fb_res(d, cfg):
    """대체 해독 판정 자료. t3c = ·c 를 지난 관측(fb_obs_c.jsonl), zr2 = 받아들인 원 출력(fb_obs.jsonl, E13 방식). texts = 읽은 모든 문자열(일반 해독 ∪ 내보낸 대체 해독)"""
    fn = Path(d) / ('fb_obs_c.jsonl' if cfg == T3C else 'fb_obs.jsonl')
    obs = JL(fn) if fn.exists() and fn.stat().st_size > 1 else []
    return dict(fb_log=[dict(k=o['k'], text=o['text'], c=o['c'], roi=o['roi']) for o in obs], texts=sorted(code_texts(d))), obs


def verd_for(name, cfg, verd):
    """이 회차의 눈 판정 = 14c 오프라인 같은 안(t3c: T3randf_4_c, zr2: Zrrand_2)의 같은 단위(대표 프레임|문자열) 판정을 옮긴 것 + 이 회차 자기 판정(우선)"""
    v = dict(verd.get('T3randf_4_c' if cfg == T3C else 'Zrrand_2', {}))
    own = verd.get(name, {})
    v.update(own)
    return v, set(own)


def selnums(path):
    """selcheck md 에서 (선택 일치 프레임 / 전체, 원 출력 실시간 / 오프라인, 원 출력 목록 일치) 를 읽는다"""
    import re
    t = Path(path).read_text(encoding='utf-8')
    m1 = re.search(r'박스·순서까지 같은 프레임 \| (\d+) \(([\d.]+)%\)', t)
    m0 = re.search(r'선택이 있는 프레임\(.*?\) \| (\d+)', t)
    m2 = re.search(r'원 출력 \(실시간 / 오프라인\) \| (\d+) / (\d+) \((같음|\*\*다름\*\*)\)', t)
    return dict(same=int(m1.group(1)), pct=float(m1.group(2)), frames=int(m0.group(1)), n_live=int(m2.group(1)), n_off=int(m2.group(2)), raw_same=m2.group(3) == '같음', file=Path(path).name)


def sel_overlap_rand(d):
    """Zrrand_2: 실시간이 고른 ROI 대 E13 오프라인 Zrrand_2 의 sel_log (E13 13e 와 같은 겹침 비율)"""
    off = J(ROOT / 'results/e13/offline/Zrrand_2.json')['sel_log']
    A, B = defaultdict(set), defaultdict(set)
    for k, x1, y1, x2, y2 in off:
        A[k].add((x1, y1, x2, y2))
    for r in JL(Path(d) / 'fb_sel.jsonl'):
        B[r['k']].add(tuple(r['box']))
    ks = sorted(set(A) | set(B))
    both = sum(len(A[k] & B[k]) for k in ks)
    return dict(overlap=both / max(1, sum(len(A[k]) for k in ks)), live_lines=sum(len(B[k]) for k in ks), off_lines=sum(len(A[k]) for k in ks), same_frames=sum(1 for k in ks if A[k] == B[k]) / max(1, len(ks)))


def motion_diff(d):
    """실시간 움직임(motion.csv 의 누적 x, dy 를 누적한 y) 대 motion_full.npz 의 프레임별 차이(최대, P95). 참고"""
    m = pd.read_csv(Path(d) / 'motion.csv')
    PX, PY = e13_motion.load()
    n = min(len(m), len(PX))
    dx = np.abs(m['cum'].to_numpy()[:n] - PX[:n])
    dy = np.abs(np.cumsum(m['dy'].to_numpy())[:n] - PY[:n])
    return dict(xmax=float(dx.max()), x95=float(np.percentile(dx, 95)), ymax=float(dy.max()), y95=float(np.percentile(dy, 95)), n=n)


def cmd_report(a):
    recs = JL(RECS)
    ok = [r for r in recs if r['status'] == 'ok']
    bad = [r for r in recs if r['status'] != 'ok']
    byk = {(r['cfg'], r['round']): r for r in ok}
    rounds = sorted({r['round'] for r in recs})
    lo, hi = L13.p95_range()
    cx = R.Ctx()
    verd = J(VERD14D) if VERD14D.exists() else J(VERD14C)
    rows = []
    for r in rounds:
        for cfg in CFGS:
            rec = byk.get((cfg, r))
            if not rec:
                continue
            d = ROOT / 'results/exp' / cfg / rec['dir']
            s = J(d / 'summary.json')
            f = pd.read_csv(d / 'frames.csv')
            o = L11.others_for(d)
            ph = posthoc(d, f'{cfg}_{rec["dir"]}')
            row = dict(cfg=cfg, round=r, pos=rec['pos'], dir=rec['dir'], d=d, avail=rec['avail_mb'], p95=s['lag_p95_ms'], lag=s['lag_mean_ms'], dec=float(f.dec_cpu.mean()), dec95=float(np.percentile(f.dec_cpu, 95)),
                       wait=s['wait_mean_ms'], qwait=float(f.qwait.mean()), pw=s['power_mean_w'], cores=L11.cores_used(d), tj=s['tj_max'], oc=s['oc_events'], fps=s['proc_fps'], drop=s['drop_pct'],
                       jd=s['job_drop'], ou=None if o is None else o[0], attempt=rec['attempt'], codes=code_texts(d), ph=ph, s=s, mot=motion_diff(d))
            row['books'] = {t for t in row['codes'] if t in recall.GT}
            row['F1'] = f1_of(s)
            rows.append(row)
    by = {(x['cfg'], x['round']): x for x in rows}
    for x in rows:
        b = by.get((BASE, x['round']))
        x['same_mot'] = x['cfg'] == BASE or (b is not None and (x['d'] / 'motion.csv').read_text() == (b['d'] / 'motion.csv').read_text())
        ph = x['ph']
        x['F2'] = ph['pair'] >= 0.995 and ph['known'] and ph['labels'] == 12 and not ph['cross'] and x['same_mot']
        if x['cfg'] != BASE and b is not None:
            x['F3'] = x['books'] >= b['books']
            x['lost'] = sorted(b['books'] - x['books'])
            res, obs = fb_res(x['d'], x['cfg'])
            name = f'live14d_{x["dir"]}'
            v, own = verd_for(name, x['cfg'], verd)
            ev = R.evaluate_arm(name, res, dict(texts=sorted(b['codes'])), cx, {name: v})
            x['ev'], x['obs'], x['own_v'], x['v'] = ev, obs, own, v
            tr = ev['tr']
            x['F4'] = ev['n_loc'] >= 1 and not ev['new_unl'] and not tr['wrong'] and not tr['pend'] and tr['cap_ok']
            x['pass'] = x['F1'] and x['F2'] and x['F3'] and x['F4']
            x['fbst'] = J(x['d'] / 'fb_stats.json')
            if x['cfg'] == T3C:
                x['fbc'] = J(x['d'] / 'fbc_stats.json')
                sc = sorted(LIVE.glob(f'selcheck_T3randf_4_r{x["round"]}_a{x["attempt"]}.md'))
                x['sc'] = selnums(sc[0]) if sc else None
            else:
                x['ov'] = sel_overlap_rand(x['d'])
    mk = lambda v: '-' if v is None else ('O' if v else '**X**')
    t3 = [x for x in rows if x['cfg'] == T3C]
    stopped = [r for r in rounds if any(x['round'] == r and not x['F1'] for x in t3)]
    L = ['# E14 14d: 실시간 (T3·c, e13_base 기준선, Zrrand_2 같은 날 비교)', '',
         '실시간 30 fps, 워커 3, 큐 4 drop_oldest, 영상 전체 4,337프레임, `--motion post`, `cvt=2`(E13 13e 구성과 같다). 회차마다 e14d_base → e14d_t3c → e14d_zr2 순서로 돌았다(순서는 결과 전에 정함).',
         f'- `e14d_base` = E13 `e13_base` 와 인자가 같은 회차 기준선(결과 폴더만 E13 과 섞이지 않게 이름이 다르다). `e14d_t3c` = `e14d_base` + `fb=t3;fbk=4;fbsel=randf;fbc=1`(14b 동결 T3 로 randf 4개를 대체 해독, 실시간 ·c). `e14d_zr2` = `e14d_base` + `fb=zr;fbk=2;fbsel=rand`(E13 의 Zrrand_2, 같은 날 비교 안).',
         f'- 관문(8-14·8-15절): F1 = {F1_MSG}(전력은 기록만, 8-13절). F2~F4 는 ·c 뒤 자료(일반 해독 ∪ ·c 를 지난 관측)로 판정. F4 에 (나2) 2층 단위 ≤ 30(cap_ok)를 넣는다. 판정표는 값과 기준의 기계적 비교이고 최종 판정은 계획 세션이 한다.',
         f'- 오염 판정(결과 전에 정함, E13 13e 와 같다): oc_events>0, tj_max>60, others_user>{L11.OTH_MAX}, 실험 외 CPU 기록 없음. P95 범위 검사({lo:.1f}~{hi:.1f} ms = 11c e11_mfsx P95 ±{L13.MARGIN:.0f})는 e14d_base 에만 쓴다. 오염이면 results/exp_contaminated/ 로 옮기고 같은 회차를 다시 잰다.',
         f'- 조기 중단(사용자 결정 "규칙대로, 조기 중단"): 오염되지 않은 e14d_t3c 가 F1 을 못 지나면 그 회차의 e14d_zr2 까지 돌고 멈춘다. 이번 실행의 F1 미통과 회차: {stopped or "없음"}.',
         f'- 8-9절 문구: 오프라인 (라)는 실시간 통과를 보장하지 않는다(E13 Zrrand_4).', '']
    L += ['## 회차별 값', '', '| 설정 | 회차 | 순서 | 폴더 | 가용 MB | P95 ms | lag 평균 | dec 평균 | dec P95 | wait | qwait | 전력 W(기록) | 사용 코어 | tj max | oc | fps | drop% | job_drop | others_user | 시도 |',
          '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for x in rows:
        L.append(f'| {x["cfg"]} | {x["round"]} | {x["pos"]} | {x["dir"]} | {x["avail"]} | {x["p95"]:.1f} | {x["lag"]:.1f} | {x["dec"]:.1f} | {x["dec95"]:.1f} | {x["wait"]:.2f} | {x["qwait"]:.2f} | {x["pw"]:.2f} | {x["cores"]:.2f} | {x["tj"]:.1f} | '
                 f'{x["oc"]} | {x["fps"]:.2f} | {x["drop"]} | {x["jd"]} | {"-" if x["ou"] is None else format(x["ou"], ".2f")} | {x["attempt"]} |')
    L += ['', '## 같은 회차 쌍의 차이 (안 − e14d_base)', '', '| 설정 | 회차 | P95 ms | lag 평균 | dec 평균 | dec P95 | 전력 W | 사용 코어 |', '|---|---|---|---|---|---|---|---|']
    for x in rows:
        b = by.get((BASE, x['round']))
        if x['cfg'] != BASE and b:
            L.append(f'| {x["cfg"]} | {x["round"]} | {x["p95"] - b["p95"]:+.1f} | {x["lag"] - b["lag"]:+.1f} | {x["dec"] - b["dec"]:+.1f} | {x["dec95"] - b["dec95"]:+.1f} | {x["pw"] - b["pw"]:+.2f} | {x["cores"] - b["cores"]:+.2f} |')
    L += ['', '## 14c 예상 P95 줄 대 실측 (예상은 판정에 안 쓴다)', '', f'- 14c 보고서의 T3·c·randf·4 예상 실시간 P95 = {EXPECT_P95} ms (55.5 + Δdec × 계수 2.8~4.2, 14c Δdec +14.4 ms).', '', '| 회차 | e14d_t3c 실측 P95 ms | e14d_base 실측 P95 ms | 실측 Δ P95 | 예상 줄 안인가 |', '|---|---|---|---|---|']
    for x in t3:
        b = by.get((BASE, x['round']))
        L.append(f'| {x["round"]} | {x["p95"]:.1f} | {"-" if not b else format(b["p95"], ".1f")} | {"-" if not b else format(x["p95"] - b["p95"], "+.1f")} | {"예" if 96 <= x["p95"] <= 116 else "아니오"} |')
    L += ['', '## 합격 기준 (회차별)', '', f'| 설정 | 회차 | F1 {F1_MSG} | F2 쌍별 일치 / 0372674 / 라벨 / 타서가 / motion.csv | F3 e14d_base 책 모두 읽음 | F4 위치 확인 새 책 / 새 목록 밖 / (나2) wrong / 보류 / cap_ok(2층 단위) | 전체 |', '|---|---|---|---|---|---|---|']
    for x in rows:
        ph = x['ph']
        f2 = f'{mk(x["F2"])} {100 * ph["pair"]:.2f}% / {ph["known"]} / {ph["labels"]}/12 / {len(ph["cross"])} / {"=" if x["same_mot"] else "≠"}'
        if 'ev' in x:
            ev, tr = x['ev'], x['ev']['tr']
            f3 = mk(x['F3']) + (f' (못 읽음 {x["lost"]})' if x['lost'] else '')
            f4 = f'{mk(x["F4"])} {ev["n_loc"]}권 / {len(ev["new_unl"])} / {len(tr["wrong"])} / {len(tr["pend"])} / {mk(tr["cap_ok"])} ({len(tr["t2"])})'
            L.append(f'| {x["cfg"]}{" (참고: E13 방식 원 출력)" if x["cfg"] == ZR2 else ""} | {x["round"]} | {mk(x["F1"])} | {f2} | {f3} | {f4} | {mk(x["pass"])} |')
        else:
            L.append(f'| {x["cfg"]} | {x["round"]} | {mk(x["F1"])} | {f2} | - | - | (기준선) |')
    fbs = [x for x in rows if 'ev' in x]
    L += ['', '## 대체 해독 (회차별)', '', '| 설정 | 회차 | 새 책 | 위치 확인 새 책 | 눈 확인 새 책 | 새 책 목록 | 판정에 쓴 출력(·c 뒤 또는 원) | 실패 ROI/프레임 | 시도/프레임 |', '|---|---|---|---|---|---|---|---|---|']
    for x in fbs:
        ev, st_ = x['ev'], x['fbst']
        L.append(f'| {x["cfg"]} | {x["round"]} | {len(ev["new_books"])} | {ev["n_loc"]} | {len(ev["eye_new"])} | {", ".join(f"{b}({len(ev["loc"][b])}프레임)" for b in ev["new_books"]) or "-"} | {ev["n_out"]} | '
                 f'{st_["fail_roi"] / max(1, st_["frames"]):.2f} | {st_["tries"] / max(1, st_["frames"]):.2f} |')
    L += ['', '## e14d_t3c 의 ·c 와 지연 (회차별)', '',
          '프레임 지연(P95 판정)은 캡처 → 그 프레임 작업이 모두 끝난 시각(해독 + ·c 거르기 호출까지)이다. **합의 대기**(관측 프레임 캡처 → 합의 확정 시각)는 프레임 지연에 넣지 않고 따로 적으며 판정에 쓰지 않는다. 먼저 온 관측(소급)은 나중 프레임의 거르기에서 확정되므로 대기가 길다.', '',
          '| 회차 | ·c 전 원 출력 | ·c 통과(소급 포함) | 소급 확정 | 합의 못 한 관측(위치 있음/없음) | 거르기 호출 ms 평균 / P95 / 최대 (호출 수) | 거르기 합 ms | 움직임 계산 ms 평균 / P95 | 합의 대기 ms 중앙값 / P95 / 최대 (전체 확정 관측) | 소급 대기 ms 중앙값 / P95 / 최대 | 예측 움직임으로 확정한 쌍 | 짝 비교 수 |',
          '|---|---|---|---|---|---|---|---|---|---|---|---|']
    fm = lambda v: '-' if v is None else f'{v:.1f}'
    for x in t3:
        c = x['fbc']
        fl, wa, wr = c['filter_ms'], c['wait_ms_all'], c['wait_ms_retro']
        L.append(f'| {x["round"]} | {c["raw_in"]} | {c["kept"]} | {c["retro_kept"]} | {c["pending_pos"]} / {c["pending_nopos"]} | {fm(fl["mean"])} / {fm(fl["p95"])} / {fm(fl["max"])} ({fl["n"]}) | {fl["total"]:.0f} | {fm(c["motion_ms_mean"])} / {fm(c["motion_ms_p95"])} | '
                 f'{fm(wa["median"])} / {fm(wa["p95"])} / {fm(wa["max"])} ({wa["n"]}) | {fm(wr["median"])} / {fm(wr["p95"])} / {fm(wr["max"])} ({wr["n"]}) | {c["pred_pairs"]} | {c["pairs_checked"]} |')
    L += ['', '실시간 움직임 대 `motion_full.npz` (프레임별 누적 |차|, 참고): ' + ' / '.join(f'{x["cfg"]} 회차 {x["round"]}: x 최대 {x["mot"]["xmax"]:.2f}, P95 {x["mot"]["x95"]:.2f} · y 최대 {x["mot"]["ymax"]:.2f}, P95 {x["mot"]["y95"]:.2f}' for x in t3), '']
    L += ['## 선택·원 출력 일치 (기록만, 판정에 안 씀: 큐가 밀리면 낮아질 수 있다, 8-9절)', '', '### e14d_t3c: 실시간 선택·원 출력(·c 전) 대 14c 오프라인 T3randf_4', '',
          '| 회차 | 선택이 있는 프레임 | 박스·순서까지 같은 프레임 | 원 출력 (실시간 / 오프라인) 건수 | 원 출력 목록 완전 일치 | 기록 파일 |', '|---|---|---|---|---|---|']
    for x in t3:
        sc = x['sc']
        L.append(f'| {x["round"]} | ' + ('- | - | - | - | (기록 없음) |' if sc is None else f'{sc["frames"]} | {sc["same"]} ({sc["pct"]:.2f}%) | {sc["n_live"]} / {sc["n_off"]} | {"예" if sc["raw_same"] else "**아니오**"} | `{sc["file"]}` |'))
    L += ['', '### e14d_zr2: 선택 겹침(E13 13e 와 같은 비율, Zrrand_2 는 스모크 대상이 아니다)', '', '| 회차 | 선택 겹침(오프라인 줄 대비) | 같은 프레임 비율 | 실시간 줄 / 오프라인 줄 |', '|---|---|---|---|']
    for x in [x for x in rows if x['cfg'] == ZR2 and 'ov' in x]:
        L.append(f'| {x["round"]} | {100 * x["ov"]["overlap"]:.1f}% | {100 * x["ov"]["same_frames"]:.1f}% | {x["ov"]["live_lines"]} / {x["ov"]["off_lines"]} |')
    L += ['', '## (나2) 위치 확인 (13d 와 같은 셈 틀)', '', '| 설정 | 회차 | 출력 | 단위 2층 / 3층(표본) | 눈 확인 ok / wrong / label_error / unknown / 보류 | 옮겨 쓴 판정 / 이 회차 자기 판정 | 3층 wrong 0 일 때 상한 |', '|---|---|---|---|---|---|---|']
    for x in fbs:
        tr = x['ev']['tr']
        own = sum(1 for u in tr['t2'] + tr['s3'] if u['key'] in x['own_v'])
        cp = '-' if tr['cp'] is None else f'{tr["cp"]:.3f}'
        L.append(f'| {x["cfg"]} | {x["round"]} | {x["ev"]["n_out"]} | {len(tr["t2"])} / {len(tr["t3"])} ({len(tr["s3"])}) | {len(tr["ok_eye"])} / {len(tr["wrong"])} / {len(tr["lab_err"])} / {len(tr["unk"])} / {len(tr["pend"])} | '
                 f'{len(tr["t2"]) + len(tr["s3"]) - len(tr["pend"]) - own} / {own} | {cp} |')
    pend = [(x['cfg'], x['round'], x['dir'], u['key']) for x in fbs for u in x['ev']['tr']['pend']]
    if pend:
        L += ['', f'보류 단위(눈 확인 필요, `eye` 로 판을 만든다): {pend}']
    L += ['', '## 3회 모두 읽은 책', '']
    if len(t3) < 3:
        L.append(f'- **산출 불가**: e14d_t3c 유효 회차 {len(t3)}회(조기 중단 또는 미완료). 3회 공통 책은 계산하지 않는다.')
    for cfg in CFGS:
        xs = [x for x in rows if x['cfg'] == cfg]
        if len(xs) == 3:
            inter = set.intersection(*[x['books'] for x in xs])
            union = set.union(*[x['books'] for x in xs])
            L.append(f'- {cfg}: 3회 모두 읽은 정답 책 {len(inter)}권, 한 번이라도 읽은 책 {len(union)}권' + ('' if inter == union else f' (회차마다 다른 책: {sorted(union - inter)})'))
        elif xs:
            L.append(f'- {cfg}: 유효 회차 {len(xs)}회(3회 공통 산출 불가). 읽은 정답 책(회차별) {[len(x["books"]) for x in xs]}')
    if len(t3) == 3 and len(fbs) >= 3:
        news = [set(x['ev']['new_books']) for x in t3]
        L.append(f'- e14d_t3c 가 e14d_base 보다 더 읽은 책(같은 회차 쌍): ' + ' / '.join(f'회차 {x["round"]}: {sorted(set(x["ev"]["new_books"]))}' for x in t3))
        L.append(f'- e14d_t3c 3회 모두 더 읽은 책: {sorted(set.intersection(*news))}')
        L.append(f'- 위치 확인된 새 책이 3회 모두인 책: {sorted(set.intersection(*[{b for b in x["ev"]["new_books"] if x["ev"]["loc"][b]} for x in t3]))}')
    L += ['', '## 기계적 종합 (최종 판정은 계획 세션)', '']
    if len(t3) < 3 and stopped:
        L.append(f'- e14d_t3c 는 오염되지 않은 회차 {stopped} 에서 F1 을 지나지 못했다(조기 중단 조건). F1 미통과 값: ' + ', '.join(f'회차 {x["round"]} P95 {x["p95"]:.1f} ms, fps {x["fps"]:.2f}, drop {x["drop"]}%, job_drop {x["jd"]}' for x in t3 if not x['F1']))
    elif len(t3) == 3:
        L.append(f'- e14d_t3c 3회 모두 F1~F4 통과: **{"예" if all(x["pass"] for x in t3) else "아니오"}** (회차별 {[mk(x["pass"]) for x in t3]})')
    else:
        L.append(f'- 회차가 모자란다(e14d_t3c {len(t3)}).')
    bx = [x for x in rows if x['cfg'] == BASE]
    L.append(f'- e14d_base P95 {[round(x["p95"], 1) for x in bx]} (범위 {lo:.1f}~{hi:.1f} 안: {all(lo <= x["p95"] <= hi for x in bx)}), e14d_t3c P95 {[round(x["p95"], 1) for x in t3]}, e14d_zr2 P95 {[round(x["p95"], 1) for x in rows if x["cfg"] == ZR2]}')
    L += ['', '## 오염으로 옮긴 회차 (results/exp_contaminated/, 다시 돌았음)', '']
    L += [f'- {r["cfg"]} 라운드 {r["round"]} 순서 {r["pos"]} 시도 {r["attempt"]}: {r["dir"]} — {r.get("reasons", "")}' for r in bad] or ['- 없음']
    (E14 / 'live.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('\n'.join(L))


# ------------------------------------------------------------------ eye (측정 뒤)
def live_arms():
    """이 묶음의 e14d_t3c 유효 회차마다 이름 live14d_<폴더>(·c 를 지난 관측을 fb_log 로)"""
    out = {}
    for r in JL(RECS):
        if r['status'] == 'ok' and r['cfg'] in (T3C, ZR2):
            out[f'live14d_{r["dir"]}'] = fb_res(ROOT / 'results/exp' / r['cfg'] / r['dir'], r['cfg'])[0]
    return out


def cmd_eye(a):
    import e14_eye_evidence as EV
    arms0 = R14.load_all
    live = live_arms()
    R14.load_all = lambda: {**arms0(), **live}
    EV.EYE, EV.VIEW = E14 / 'eye_14d', E14 / 'eye_plate_view_14d.json'
    EV.EV_JSON, EV.EV_MD = E14 / 'eye_evidence_14d.json', E14 / 'eye_evidence_14d.md'
    for p_, q_ in ((VERD14C, VERD14D), (E14 / 'eye_plate_view.json', EV.VIEW)):
        if not q_.exists():
            shutil.copy(p_, q_)       # 14c 판정·눈 본 결과를 옮겨 놓고 거기에 더한다(14c 파일은 건드리지 않는다)
    R14.VERD = VERD14D
    EV.EYE.mkdir(parents=True, exist_ok=True)
    names = a.names or list(live)
    {'units': EV.cmd_units, 'plates': EV.cmd_plates, 'evidence': EV.cmd_evidence, 'verdicts': EV.cmd_verdicts}[a.step](names)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('check')
    c.add_argument('run_dir')
    c.add_argument('--cfg', required=True)
    c.add_argument('--round', type=int, required=True)
    c.add_argument('--pos', type=int, default=0)
    c.add_argument('--avail', type=int, default=0)
    c.add_argument('--attempt', type=int, default=1)
    sub.add_parser('report')
    e = sub.add_parser('eye')
    e.add_argument('step', choices=['units', 'plates', 'evidence', 'verdicts'])
    e.add_argument('names', nargs='*')
    a = ap.parse_args()
    {'check': cmd_check, 'report': cmd_report, 'eye': cmd_eye}[a.cmd](a)
