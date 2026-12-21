#!/usr/bin/env python3
"""E11 11a 실시간 확인 (계획서 plans/E11_nd9_speedup_20261215.md 11a 4·5번). 읽기만 한다.
  a2   <run_dir> : --motion post 로 만든 motion.csv 가 e9_off 3회의 것과 행마다 완전히 같은가, 코드 집합이 e9_off 와 같은가(A2 확인)
  live <run_dir> : e11_m_live 의 판정 예외 0, 이동량 대기 5초 제한 0회, 이벤트가 e8_live 와 같은가
  이벤트 "같음"의 기준(결과 전에 정함, e8_live 3회가 서로 이 기준으로 모두 같음을 먼저 확인했다): 시각 필드(k, cum, wx)와 heartbeat(hb)를 뺀 아래 필드의 다중집합이 같고, cand 이벤트의 (코드, on) 이력 순서까지 같다.
    label (shelf) / book (code, shelf, cls, call) / close (shelf, order, cands, cross, unlisted, missing, seq) / cand (code, shelf, on) / end (labels, books, closes, cands)
사용: venv-lab/bin/python exp/e11_check.py a2 results/exp/e11_m/rep1-... | live results/exp/e11_m_live/rep1-...
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
rep = lambda name: sorted((ROOT / 'results/exp' / name).glob('rep*/'))
codes_of = lambda d: {(c['format'], c['text']) for c in json.load(open(Path(d) / 'codes.json'))}


def keyset(d):
    out = defaultdict(list)
    for l in open(Path(d) / 'events.jsonl'):
        if not l.strip():
            continue
        e = json.loads(l)
        t = e['ev']
        if t == 'label':
            out[t].append((e['shelf'],))
        elif t == 'book':
            out[t].append((e['code'], e['shelf'], e['cls'], e.get('call')))
        elif t == 'close':
            out[t].append((e['shelf'], repr(e['order']), repr(e.get('cands')), repr(e.get('cross')), repr(e.get('unlisted')), repr(e.get('missing')), e.get('seq')))
        elif t == 'cand':
            out[t].append((e['code'], e['shelf'], e['on']))
        elif t == 'end':
            out[t].append((e['labels'], e['books'], e['closes'], e['cands']))
    return {t: sorted(v, key=repr) for t, v in out.items()}


def cand_hist(d):
    return [(e['code'], e['on']) for e in (json.loads(l) for l in open(Path(d) / 'events.jsonl') if l.strip()) if e['ev'] == 'cand']


def a2(d):
    mine = list(csv.reader(open(Path(d) / 'motion.csv')))
    ok = True
    for r in rep('e9_off'):
        ref = list(csv.reader(open(r / 'motion.csv')))
        same = mine == ref
        first = next((i for i, (x, y) in enumerate(zip(mine, ref)) if x != y), None)
        print(f'motion.csv 대 {r.name}: 행 {len(mine)}/{len(ref)}, 완전히 같음 {same}' + ('' if same else f' (처음 다른 행 {first}: {mine[first] if first is not None else "-"} / {ref[first] if first is not None else "-"})'))
        ok &= same
    cm = codes_of(d)
    for r in rep('e9_off'):
        cr = codes_of(r)
        print(f'코드 집합 대 {r.name}: 같음 {cm == cr} (이쪽만 {sorted(cm - cr)}, 그쪽만 {sorted(cr - cm)})')
    s = json.load(open(Path(d) / 'summary.json'))
    print(f'summary: proc_fps {s["proc_fps"]:.2f} drop_pct {s["drop_pct"]} job_drop {s["job_drop"]} lag P95 {s["lag_p95_ms"]:.1f} wait 평균 {s["wait_mean_ms"]:.2f} ms 이동량 평균 {s["motion_ms_mean"]:.2f} ms (보고만)')
    print('A2 motion.csv:', '통과' if ok else '미통과')
    return ok


def live(d):
    s = json.load(open(Path(d) / 'summary.json'))
    exc, to, waits, wmax = s['judge_exceptions'], s.get('judge_mot_timeouts'), s.get('judge_mot_waits'), s.get('judge_mot_wait_max_ms')
    print(f'judge_exceptions {exc}, judge_mot_timeouts {to}, judge_mot_waits {waits}, 최대 대기 {wmax} ms, emit_errors {s["emit_errors"]}, judge_events {s["judge_events"]}')
    mine, mh = keyset(d), cand_hist(d)
    ok = exc == 0 and to == 0
    for r in rep('e8_live'):
        ref, rh = keyset(r), cand_hist(r)
        diff = [t for t in sorted(set(mine) | set(ref)) if mine.get(t) != ref.get(t)]
        same = not diff and mh == rh
        print(f'이벤트 대 e8_live {r.name}: 종류별 개수 {({t: len(v) for t, v in mine.items()})} / {({t: len(v) for t, v in ref.items()})}, 다른 종류 {diff}, cand 이력 같음 {mh == rh}, 같음 {same}')
        ok &= same
    print('live-judge 확인:', '통과' if ok else '미통과')
    return ok


if __name__ == '__main__':
    sys.exit(0 if {'a2': a2, 'live': live}[sys.argv[1]](sys.argv[2]) else 1)
