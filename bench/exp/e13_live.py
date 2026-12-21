#!/usr/bin/env python3
"""E13 13e 실시간 3회 (계획서 plans/E13_gallo_structure_decode_20261216.md 13e, 10-11절). 회차 오염 판정(check), 결과표·합격 기준(report), (나2) 눈 확인 판(eye).
  check <run_dir> --cfg 설정 --round N --pos P --avail MB --attempt A   방금 돈 회차의 오염 판정. 오염이면 exit 9 (JSON 한 줄). 큐(run_queue_e13_live.sh)가 부른다.
        오염 = oc_events > 0, tj_max > 60 °C, e13_base 의 P95 가 11c e11_mfsx 의 P95 범위(results/e11/live_runs.jsonl 의 ok 회차) ±10 ms 밖, 실험 외 CPU(others_user) 평균 > 0.5 코어.
        실험 외 CPU 는 results/e11/others_cpu.csv(10초 간격)에서 그 회차 tegrastats 구간 안의 표본만 평균한다(E11 11c 와 같은 정의, e11_live.others_for).
        회차 기록은 results/e13/live_runs.jsonl. 오염이면 results/exp_contaminated/<설정>/ 으로 옮긴다.
  report                                  results/e13/live.md (보드 측정 없음). 합격 기준 F1~F4 는 계획서 13e 의 값과 기준의 기계적 비교이고 최종 판정은 계획 세션이 한다.
  eye <run_dir>                           그 e13_fb 회차의 (나2) 눈으로 볼 단위의 crop 판과 목록(results/e13/eye/live_<폴더>_N.png, _units.json). 같은 단위(프레임·문자열)가 오프라인 Zrlru_2 에서 이미 판정됐으면 그 판정을 옮겨 쓰므로 거기에 없는 단위만 만든다.
합격 기준 (3회 모두, 계획서 13e)
  F1  P95 ≤ 80 ms, 30 fps, drop 0, job_drop 0, 전력 ≤ 8 W
  F2  순서 쌍별 일치 ≥ 99.5%, 0372674, 라벨 12/12, 타서가 0, motion.csv 가 같은 회차 e13_base 와 같음
  F3  같은 회차 e13_base 가 읽은 정답 책을 모두 읽음
  F4  위치 확인된 새 책(같은 회차 e13_base 가 못 읽은 정답 책 중 13d (나2) 위치 규칙이 자동으로 '맞음'을 낸 책) ≥ 1권, 새 목록 밖 문자열 0, fb_obs.jsonl 의 (나2) 오독(wrong) 0, 보류 0
위치 판정에 쓰는 실시간 프레임 번호 = 영상 프레임 번호(drop 0 일 때). 값은 expbench 가 fb_obs.jsonl 에 적은 k 이다.
"""
import argparse
import json
import re
import shutil
import statistics as st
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
import e13_report as R  # noqa: E402
import recall  # noqa: E402

E13 = ROOT / 'results/e13'
PY = str(ROOT / 'venv-lab/bin/python')
# 실험 묶음. main = 정식 13e. fb4·fbr2 = 규칙 밖 탐색(계획서 10-12절 4, 12-18 계획 세션 전달 사용자 결정): 같은 큐 틀, 탐색 전용 같은 날 대조군(인자는 e13_base 와 같다), 기록·보고서도 따로 둔다.
SETS = {
    'main': dict(base='e13_base', fb='e13_fb', recs='live_runs.jsonl', md='live.md', arm='Zrlru_2', explore=False, fbopt='fb=zr;fbk=2;fbsel=lru'),
    'fb4': dict(base='e13x_b4', fb='e13_fb4', recs='livex_fb4_runs.jsonl', md='live_explore_fb4.md', arm='Zrlru_4', explore=True, fbopt='fb=zr;fbk=4;fbsel=lru'),
    'fbr2': dict(base='e13x_br2', fb='e13_fbr2', recs='livex_fbr2_runs.jsonl', md='live_explore_fbr2.md', arm='Zrrand_2', explore=True, fbopt='fb=zr;fbk=2;fbsel=rand'),
    'fbr4': dict(base='e13x_br4', fb='e13_fbr4', recs='livex_fbr4_runs.jsonl', md='live_explore_fbr4.md', arm='Zrrand_4', explore=True, fbopt='fb=zr;fbk=4;fbsel=rand'),
}
SET = 'main'
S = SETS[SET]
BASE, FB = S['base'], S['fb']
CFGS = [BASE, FB]
RECS = E13 / S['recs']
ARM = S['arm']      # 오프라인 비교 안(선택 겹침·눈 판정 옮겨 쓰기)


def use_set(name):
    global SET, S, BASE, FB, CFGS, RECS, ARM
    SET, S = name, SETS[name]
    BASE, FB, ARM = S['base'], S['fb'], S['arm']
    CFGS = [BASE, FB]
    RECS = E13 / S['recs']


MARGIN = 10.0     # 11c e11_mfsx P95 범위 ± (계획서 13e)
J = lambda p: json.loads(Path(p).read_text(encoding='utf-8'))
JL = lambda p: [json.loads(l) for l in Path(p).read_text(encoding='utf-8').splitlines() if l.strip()]


def p95_range():
    xs = [r['p95'] for r in JL(L11.RECS) if r['cfg'] == 'e11_mfsx' and r['status'] == 'ok']
    assert len(xs) == 3, xs
    return min(xs) - MARGIN, max(xs) + MARGIN


# ------------------------------------------------------------------ check
def contamination(d, cfg):
    s = J(Path(d) / 'summary.json')
    flags = []
    if s['oc_events'] > 0:
        flags.append('oc_events>0')
    if s['tj_max'] > 60:
        flags.append('tj_max>60')
    lo, hi = p95_range()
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
    res = dict(cfg=a.cfg, round=a.round, dir=Path(a.run_dir).name, flags=flags, others_user=None if o is None else round(o[0], 3), others_proc=None if o is None else round(o[1], 3),
               others_sys=None if o is None else round(o[2], 3), others_n=None if o is None else o[3], p95=round(s['lag_p95_ms'], 2), tj_max=s['tj_max'], oc_events=s['oc_events'])
    print(json.dumps(res, ensure_ascii=False))
    if a.pos:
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
def posthoc(d, tag):
    """E7 12-3 명령과 같은 사후 계산(e11_live.posthoc 와 같은 순서). 결과를 results/e13/live_posthoc/<tag>/ 에 둔다."""
    o = E13 / 'live_posthoc' / tag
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


def fb_res(d):
    """e13_fb 회차 -> evaluate_arm 이 받는 res(fb_log = 받아들인 대체 해독 출력, texts = 읽은 모든 문자열)"""
    obs = JL(Path(d) / 'fb_obs.jsonl') if (Path(d) / 'fb_obs.jsonl').exists() else []
    return dict(fb_log=[dict(k=o['k'], text=o['text'], c=o['c'], roi=o['roi']) for o in obs], texts=sorted(code_texts(d))), obs


def verdicts_for(name, verd):
    """이 회차의 눈 판정 = 오프라인 같은 안(main: Zrlru_2, fb4: Zrlru_4, fbr2: Zrrand_2)의 같은 단위(대표 프레임|문자열) 판정을 옮긴 것 + 이 회차 자기 판정(우선)"""
    v = dict(verd.get(ARM, {}))
    own = verd.get(name, {})
    v.update(own)
    return v, set(own)


def sel_overlap(d):
    """실시간이 프레임마다 고른 ROI(fb_sel.jsonl) 대 오프라인 같은 안(ARM)의 sel_log. (겹침 = 같은 박스 수 / 오프라인 줄 수, 같은 집합인 프레임 비율, 프레임 수)"""
    off = R.J(R.OUT / f'offline/{ARM}.json')['sel_log']
    A, B = defaultdict(set), defaultdict(set)
    for k, x1, y1, x2, y2 in off:
        A[k].add((x1, y1, x2, y2))
    for r in JL(Path(d) / 'fb_sel.jsonl'):
        B[r['k']].add(tuple(r['box']))
    ks = sorted(set(A) | set(B))
    both = sum(len(A[k] & B[k]) for k in ks)
    nl = sum(len(B[k]) for k in ks)
    return dict(overlap=both / max(1, sum(len(A[k]) for k in ks)), live_lines=nl, off_lines=sum(len(A[k]) for k in ks), same_frames=sum(1 for k in ks if A[k] == B[k]) / max(1, len(ks)), frames=len(ks))


def cmd_report(a):
    recs = JL(RECS)
    ok = [r for r in recs if r['status'] == 'ok']
    bad = [r for r in recs if r['status'] != 'ok']
    byk = {(r['cfg'], r['round']): r for r in ok}
    rounds = sorted({r['round'] for r in ok})
    lo, hi = p95_range()
    cx = R.Ctx()
    verd = J(R.VERD)
    off_ev = R.evaluate_arm(ARM, R.J(R.OUT / f'offline/{ARM}.json'), R.J(R.OUT / 'offline/R0.json'), cx, verd)
    OFFLOC = [b for b in off_ev['new_books'] if off_ev['loc'][b]]      # 오프라인 같은 안의 위치 확인 새 책
    rows, evs = [], {}
    for cfg in CFGS:
        for r in rounds:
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
                       jd=s['job_drop'], ou=None if o is None else o[0], op=None if o is None else o[1], osy=None if o is None else o[2], ph=ph, attempt=rec['attempt'], codes=code_texts(d))
            row['books'] = {t for t in row['codes'] if t in recall.GT}
            row['F1'] = s['lag_p95_ms'] <= 80 and round(s['proc_fps']) == 30 and s['drop_pct'] == 0 and s['job_drop'] == 0 and s['power_mean_w'] <= 8
            rows.append(row)
    by = {(x['cfg'], x['round']): x for x in rows}
    for x in rows:
        b = by.get((BASE, x['round']))
        x['mot'] = x['cfg'] == BASE or (b is not None and (x['d'] / 'motion.csv').read_text() == (b['d'] / 'motion.csv').read_text())
        ph = x['ph']
        x['F2'] = ph['pair'] >= 0.995 and ph['known'] and ph['labels'] == 12 and not ph['cross'] and x['mot']
        if x['cfg'] == FB and b is not None:
            x['F3'] = x['books'] >= b['books']
            x['lost'] = sorted(b['books'] - x['books'])
            res, obs = fb_res(x['d'])
            name = f'live_{x["dir"]}'
            v, own = verdicts_for(name, verd)
            ev = R.evaluate_arm(name, res, dict(texts=sorted(b['codes'])), cx, {name: v})
            x['ev'], x['obs'], x['own_v'] = ev, obs, own
            x['stats'] = J(x['d'] / 'fb_stats.json')
            x['ov'] = sel_overlap(x['d'])
            tr = ev['tr']
            x['F4'] = ev['n_loc'] >= 1 and not ev['new_unl'] and not tr['wrong'] and not tr['pend'] and tr['cap_ok']
            x['pass'] = x['F1'] and x['F2'] and x['F3'] and x['F4']
    if S['explore']:
        L = [f'# E13 규칙 밖 탐색 ({FB}): 실시간 3회 (실시간 30 fps, 워커 3, 큐 4 drop_oldest, 영상 전체 4,337프레임)', '',
             f'`{BASE}` = 이 탐색 전용 같은 날 대조군(인자는 정식 `e13_base` 와 같다: `e11_mfsx` 인자 + `cvt=2`). `{FB}` = `{BASE}` + `{S["fbopt"]}` (오프라인 비교 안 {ARM}). 3회씩, 순서를 돌아가며 돌았다(아래 순서 열).',
             '', '**규칙 밖 탐색이다 (정식 13e 판정과 섞지 않는다).** 13d·13e 결과를 본 뒤 사용자 결정(12-18, 계획 세션 전달)으로 고른 안이다. 아래 F1~F4 표는 정식 13e 와 같은 기준을 같은 방식으로 적용한 기계적 비교값일 뿐 합격 판정이 아니다. '
             '`cvt=2` 는 정식 13e 에서 시험 뒤 고른 구성을 그대로 따랐다(`results/e13/live.md` 머리의 "구성 변경 공개" 참고). 같은 영상, 새 영상 없음.'
             + (' 실시간에서 rand 고르기는 워커 3개가 프레임을 나눠 처리해 난수를 쓰는 순서가 오프라인(프레임 순서)과 달라지므로 시드가 같아도 고른 ROI 가 오프라인과 다를 수 있다(아래 "선택 겹침" 열).' if S['fbopt'].endswith('rand') else ''), '',
             f'오염 판정(결과 전에 정함, 정식 13e 와 같다): oc_events>0, tj_max>60, `{BASE}` P95 가 11c `e11_mfsx` 범위 ±{MARGIN:.0f} ms ({lo:.1f}~{hi:.1f}) 밖, others_user>{L11.OTH_MAX}. 오염이면 results/exp_contaminated/ 로 옮기고 다시 돌았다.',
             '이 표는 값과 기준의 기계적 비교이고 최종 판정은 계획 세션이 한다.', '']
    else:
      L = ['# E13 13e: 실시간 3회 (실시간 30 fps, 워커 3, 큐 4 drop_oldest, 영상 전체 4,337프레임)', '',
         '`e13_base` = `e11_mfsx` 인자 + `cvt=2` (같은 날 대조군; E11 의 `e11_last_t2` 와 인자가 같다). `e13_fb` = `e13_base` + `fb=zr;fbk=2;fbsel=lru` (13d 사후 후보 Zrlru_2). 3회씩, 순서를 돌아가며 돌았다(아래 순서 열).',
         '', '**구성 변경 공개 (계획 세션 결정 12-18, 계획서 10-12절):** `cvt=2` 는 **시험 결과를 본 뒤 고른 구성**이다. 계획 구성(`cvt` 없음, `e13_base` = `e11_mfsx` 인자 그대로)은 본 측정을 하지 않았다. '
         '시험 1회(단계 0 없음, 측정으로 세지 않음)에서 `e13_fb` P95 가 94 ms(첫 시험은 232 ms, job_drop 103, 손질 뒤 94 ms)였고 cv2 스레드 과다가 주된 원인으로 보여 `cvt=2`(E11 A1 에서 출력이 같음을 확인한 옵션)를 두 설정에 똑같이 넣었다. '
         '시험값(측정 아님): `e11_mfsx` 11c P95 51.2 → `e13_base`+cvt=2 55.2 ms, `e13_fb`+cvt=2 75.9 ms(기준 80 ms 와 4 ms 차이), `e13_fb` cvt 없음 93.9 ms. 판정 기준·오염 기준은 바꾸지 않았다. '
         '또한 `fb` 구현은 첫 시험 뒤 효율 손질(자리 기억 선택·막대 점수·기울기 계산, 선택 결과는 오프라인과 같음을 `fbcheck_13e_Zrlru_2.md` 로 확인)을 거쳤다.', '',
         f'오염 판정(결과 전에 정함): oc_events>0, tj_max>60, `e13_base` P95 가 11c `e11_mfsx` 범위 ±{MARGIN:.0f} ms ({lo:.1f}~{hi:.1f}) 밖, others_user>{L11.OTH_MAX}. 오염이면 results/exp_contaminated/ 로 옮기고 다시 돌았다.',
         '이 표는 값과 기준의 기계적 비교이고 최종 판정은 계획 세션이 한다.', '']
    L += ['## 회차별 값', '', '| 설정 | 회차 | 순서 | 폴더 | 가용 MB | P95 ms | lag 평균 | dec 평균 | dec P95 | wait | qwait | 전력 W | 사용 코어 | tj max | oc | fps | drop% | job_drop | others_user (proc, sys) | 시도 |',
          '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for x in rows:
        ou = '-' if x['ou'] is None else f'{x["ou"]:.2f} ({x["op"]:.2f}, {x["osy"]:.2f})'
        L.append(f'| {x["cfg"]} | {x["round"]} | {x["pos"]} | {x["dir"]} | {x["avail"]} | {x["p95"]:.1f} | {x["lag"]:.1f} | {x["dec"]:.1f} | {x["dec95"]:.1f} | {x["wait"]:.2f} | {x["qwait"]:.2f} | {x["pw"]:.2f} | {x["cores"]:.2f} | {x["tj"]:.1f} | '
                 f'{x["oc"]} | {x["fps"]:.2f} | {x["drop"]} | {x["jd"]} | {ou} | {x["attempt"]} |')
    L += ['', f'## 같은 회차 쌍의 차이 ({FB} − {BASE})', '', '| 회차 | P95 ms | lag 평균 | dec 평균 | dec P95 | 전력 W | 사용 코어 |', '|---|---|---|---|---|---|---|']
    for r in rounds:
        x, b = by.get((FB, r)), by.get((BASE, r))
        if x and b:
            L.append(f'| {r} | {x["p95"] - b["p95"]:+.1f} | {x["lag"] - b["lag"]:+.1f} | {x["dec"] - b["dec"]:+.1f} | {x["dec95"] - b["dec95"]:+.1f} | {x["pw"] - b["pw"]:+.2f} | {x["cores"] - b["cores"]:+.2f} |')
    mk = lambda v: '-' if v is None else ('O' if v else '**X**')
    L += ['', '## 합격 기준 (회차별)', '', '| 설정 | 회차 | F1 P95≤80·30fps·drop 0·job_drop 0·≤8 W | F2 쌍별 일치 / 0372674 / 라벨 / 타서가 / motion.csv | F3 ' + BASE + ' 책 모두 읽음 | F4 위치 확인 새 책 / 새 목록 밖 / (나2) 오독 / 보류 | 종합 |', '|---|---|---|---|---|---|---|']
    for x in rows:
        ph = x['ph']
        f2 = f'{mk(x["F2"])} {100 * ph["pair"]:.2f}% / {ph["known"]} / {ph["labels"]}/12 / {len(ph["cross"])} / {"=" if x["mot"] else "≠"}'
        if x['cfg'] == FB and 'ev' in x:
            ev, tr = x['ev'], x['ev']['tr']
            f3 = f'{mk(x["F3"])}' + (f' (못 읽음 {x["lost"]})' if x['lost'] else '')
            f4 = f'{mk(x["F4"])} {ev["n_loc"]}권 / {len(ev["new_unl"])} / {len(tr["wrong"])} / {len(tr["pend"])}'
            L.append(f'| {x["cfg"]} | {x["round"]} | {mk(x["F1"])} | {f2} | {f3} | {f4} | {mk(x["pass"])} |')
        else:
            L.append(f'| {x["cfg"]} | {x["round"]} | {mk(x["F1"])} | {f2} | - | - | (대조군) |')
    fbs = [x for x in rows if x['cfg'] == FB and 'ev' in x]
    L += ['', f'## {FB} 의 대체 해독 (회차별)', '', '| 회차 | 새 책 | 위치 확인 새 책 | 눈 확인 새 책 | 새 책 목록 | 받아들인 출력 | 실패 ROI/프레임 | 시도/프레임 | 이동량 예측 횟수 | 선택 겹침(오프라인 ' + ARM + ') | 같은 집합인 프레임 | 보조 스레드 출력 |', '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for x in fbs:
        ev, st_ = x['ev'], x['stats']
        n_aux = sum(1 for o in x['obs'] if o.get('th') == 'a')
        L.append(f'| {x["round"]} | {len(ev["new_books"])} | {ev["n_loc"]} | {len(ev["eye_new"])} | {", ".join(f"{b}({len(ev["loc"][b])}프레임)" for b in ev["new_books"]) or "-"} | {ev["n_out"]} | {st_["fail_roi"] / max(1, st_["frames"]):.2f} | '
                 f'{st_["tries"] / max(1, st_["frames"]):.2f} | {st_["motion_pred"]} / {st_["frames"]} | {100 * x["ov"]["overlap"]:.1f}% ({x["ov"]["live_lines"]}/{x["ov"]["off_lines"]}줄) | {100 * x["ov"]["same_frames"]:.1f}% | {n_aux} / {len(x["obs"])} |')
    L += ['', f'## {FB} (나2) 위치 확인 (13d 와 같은 셈 틀, fb_obs.jsonl)', '', '| 회차 | 출력 | 단위 2층 / 3층(표본) | 눈 확인 ok / wrong / label_error / unknown / 보류 | 옮겨 쓴 판정 / 이 회차 자기 판정 | 3층 wrong 0 일 때 Clopper-Pearson 상한 |', '|---|---|---|---|---|---|']
    for x in fbs:
        tr = x['ev']['tr']
        own = sum(1 for u in tr['t2'] + tr['s3'] if u['key'] in x['own_v'])
        cp = '-' if tr['cp'] is None else f'{tr["cp"]:.3f}'
        L.append(f'| {x["round"]} | {x["ev"]["n_out"]} | {len(tr["t2"])} / {len(tr["t3"])} ({len(tr["s3"])}) | {len(tr["ok_eye"])} / {len(tr["wrong"])} / {len(tr["lab_err"])} / {len(tr["unk"])} / {len(tr["pend"])} | '
                 f'{len(tr["t2"]) + len(tr["s3"]) - len(tr["pend"]) - own} / {own} | {cp} |')
    pend = [(x['round'], u['key']) for x in fbs for u in x['ev']['tr']['pend']]
    if pend:
        L += ['', f'보류 단위(눈 확인 필요, `eye <폴더>` 로 판을 만든다): {pend}']
    # 모든 회차에서 읽은 책
    L += ['', '## 3회 모두 읽은 책', '']
    for cfg in CFGS:
        xs = [x for x in rows if x['cfg'] == cfg]
        if xs:
            inter = set.intersection(*[x['books'] for x in xs])
            union = set.union(*[x['books'] for x in xs])
            L.append(f'- {cfg}: 3회 모두 읽은 정답 책 {len(inter)}권, 한 번이라도 읽은 책 {len(union)}권' + ('' if inter == union else f' (회차마다 다른 책: {sorted(union - inter)})'))
    bx = [x for x in rows if x['cfg'] == BASE]
    if bx and fbs:
        bu = set.union(*[x['books'] for x in bx])
        news = [set(x['ev']['new_books']) for x in fbs]
        L.append(f'- {FB} 가 {BASE} 보다 더 읽은 책(회차별 같은 회차 쌍 기준): ' + ' / '.join(f'회차 {x["round"]}: {sorted(set(x["ev"]["new_books"]))}' for x in fbs))
        L.append(f'- {FB} 3회 모두 더 읽은 책: {sorted(set.intersection(*news))}')
        L.append(f'- 위치 확인된 새 책이 3회 모두인 책: {sorted(set.intersection(*[{b for b in x["ev"]["new_books"] if x["ev"]["loc"][b]} for x in fbs]))}')
        L.append(f'- 오프라인 {ARM} 의 위치 확인 새 책({", ".join(OFFLOC)}) 중 실시간에서 위치 확인된 책(회차별): ' + ' / '.join(
            f'회차 {x["round"]}: {sorted(b for b in OFFLOC if x["ev"]["loc"].get(b))}' for x in fbs))
    # 종합
    L += ['', '## 기계적 종합 (최종 판정은 계획 세션)', '']
    if len(fbs) < 3 or len(bx) < 3:
        L.append(f'- 회차가 모자란다({BASE} {len(bx)}, {FB} {len(fbs)}).')
    else:
        allp = all(x['pass'] for x in fbs)
        L.append(f'- {FB} 3회 모두 F1~F4 통과' + (' (탐색: 정식 기준을 같은 방식으로 적용한 값, 판정 아님)' if S['explore'] else '') + f': **{"예" if allp else "아니오"}** (회차별 {[mk(x["pass"]) for x in fbs]})')
        L.append(f'- {BASE} P95 {[round(x["p95"], 1) for x in bx]} (범위 {lo:.1f}~{hi:.1f} 안: {all(lo <= x["p95"] <= hi for x in bx)}), {FB} P95 {[round(x["p95"], 1) for x in fbs]}')
    L += ['', '## 오염으로 옮긴 회차 (results/exp_contaminated/, 다시 돌았음)', '']
    L += [f'- {r["cfg"]} 라운드 {r["round"]} 순서 {r["pos"]} 시도 {r["attempt"]}: {r["dir"]} — {r.get("reasons", "")}' for r in bad] or ['- 없음']
    (E13 / S['md']).write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('\n'.join(L))


# ------------------------------------------------------------------ eye
def cmd_eye(a):
    d = Path(a.run_dir)
    name = f'live_{d.name}'
    res, _ = fb_res(d)
    verd = J(R.VERD)
    v, own = verdicts_for(name, verd)
    tmp = E13 / f'eye_verdicts_{name}.tmp.json'
    tmp.write_text(json.dumps({name: v}, ensure_ascii=False), encoding='utf-8')   # 옮겨 쓴 판정을 이미 있는 것으로 보게 한다(eye_verdicts.json 은 건드리지 않는다)
    R.VERD = tmp
    R.load_arms = lambda: {name: res}
    R.cmd_eye(argparse.Namespace(arm=name))
    tmp.unlink()


def cmd_verdicts(a):
    """눈으로 판을 본 뒤(eye) 이 묶음 회차의 보류 단위 판정을 eye_verdicts.json 에 더한다('live_<폴더>' 키). 규칙은 e13_eye_evidence.verdicts 와 같다(목록 순서 + D2 같은 자리 같은 번호 + 눈: 그 자리에 바코드).
    오프라인 같은 안에서 이미 판정된 단위(같은 대표 프레임|문자열 키)는 옮겨 쓰는 것으로 두고 새로 더하지 않는다. 증거표는 eye_evidence_live_<묶음>.md"""
    import e13_eye_evidence as EV
    verd = J(R.VERD)
    live = {}
    for r in JL(RECS):
        if r['status'] == 'ok' and r['cfg'] == FB:
            live[f'live_{r["dir"]}'] = fb_res(ROOT / 'results/exp' / FB / r['dir'])[0]
    arms0 = R.load_arms()
    R.load_arms = lambda: {**arms0, **live}
    R.EXPLORE_ARMS = tuple(live)
    sfx = f'_live_{SET}'
    EV.main(explore=True, sfx=sfx)
    EV.verdicts(explore=True, sfx=sfx, skip=lambda e: e['key'] in verd.get(ARM, {}))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', default='main', choices=list(SETS), help='main = 정식 13e, fb4·fbr2 = 규칙 밖 탐색')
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
    e.add_argument('run_dir')
    sub.add_parser('verdicts')
    a = ap.parse_args()
    use_set(a.set)
    {'check': cmd_check, 'report': cmd_report, 'eye': cmd_eye, 'verdicts': cmd_verdicts}[a.cmd](a)
