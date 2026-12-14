"""E6 요약: 회전 변형을 넣은 라이브 측정(run_queue_rot.sh)의 결과를 정책별로 묶는다.
- 실시간 s_rt2_{A1,A1R,D,DR} (3회), 고정 작업량 s_off2_{A1R,DR,A1,D} (1회)
- 표: 반복 평균(최소~최대). 추가로 A-4 의 세 권(0395095/0390028/0395348)을 몇 번 중 몇 번 읽었는지, 반복별로 읽지 못한 정답책, 목록 밖 코드 목록.
사용: venv-lab/bin/python -I exp/rot_live_summary.py [결과 폴더] > results/slot_live/rot_live_summary.txt"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
root = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / 'results/slot_live'
GT = set(json.load(open(HERE / 'gt_books.json'))['gt'])
A4 = ['0395095', '0390028', '0395348']
cols = [('processed', '처리프레임', '{:.0f}'), ('proc_fps', 'fps', '{:.1f}'), ('gt', 'GT/301', '{:.1f}'), ('extra', '목록밖+', '{:.1f}'), ('ms_mean', 'ms/프레임', '{:.1f}'),
        ('ms_p95', 'p95ms', '{:.0f}'), ('lag_p95_ms', '지연p95', '{:.0f}'), ('decode_ms', '해독ms', '{:.1f}'), ('rot_ms', '회전ms', '{:.1f}'), ('rot_runs', '회전횟수', '{:.0f}'),
        ('jobs', '해독박스', '{:.0f}'), ('skipped', '생략', '{:.0f}'), ('power_mean_w', 'W', '{:.2f}'), ('energy_j', 'J', '{:.0f}'), ('tj_max', 'tj', '{:.0f}')]


def load(name):
    runs = []
    for d in sorted((root / name).glob('rep*')):
        if (d / 'summary.json').exists():
            runs.append((json.load(open(d / 'summary.json')), json.load(open(d / 'codes.json'))))
    return runs


for title, prefix, order in [('실시간 (30fps 입력, 처리가 느리면 프레임을 버림)', 's_rt2_', ['A1', 'A1R', 'D', 'DR']), ('고정 작업량 (모든 프레임 순차 처리)', 's_off2_', ['A1R', 'DR', 'A1', 'D'])]:
    print(f'\n## {title}')
    print(f'{"정책":5} {"n":>2} ' + ' '.join(f'{c[1]:>13}' for c in cols))
    detail = []
    for p in order:
        runs = load(prefix + p)
        if not runs:
            continue
        cells = []
        for key, _, fmt in cols:
            v = np.array([s[key] for s, _ in runs if s.get(key) is not None], float)
            if not len(v):
                cells.append('-'.rjust(13)); continue
            cells.append((f'{fmt.format(v.mean())}' + (f' ({fmt.format(v.min())}~{fmt.format(v.max())})' if len(v) > 1 and v.min() != v.max() else '')).rjust(13))
        print(f'{p:5} {len(runs):2d} ' + ' '.join(cells))
        reads = [sum(t in c for t in A4) for _, c in runs]
        books = [{t for t, e in c.items() if e['book']} for _, c in runs]
        miss = [sorted(GT - b) for b in books]
        union = set().union(*books)
        always = set.intersection(*books) if books else set()
        detail.append((p, reads, miss, sorted(GT - union), len(always & GT), len(union & GT), sorted(set().union(*[b - GT for b in books]))))
    print('\n정책 | A-4 세 권을 읽은 수(반복별) | 반복별 못 읽은 정답책 수 | 모든 반복에서 못 읽은 정답책 | 모든 반복에서 읽은 정답책 | 한 번이라도 읽은 정답책 | 목록 밖 코드(합집합)')
    for p, reads, miss, never, always, union, extra in detail:
        print(f'{p:5} | {reads} | {[len(m) for m in miss]} | {never} | {always} | {union} | {extra}')
