"""E2 요약: results/slot_live/<설정>/rep*/summary.json 을 설정별로 평균±표준편차로 묶어 표로 낸다.
사용: venv-lab/bin/python exp/slot_summary.py [결과 폴더] > results/slot_live_summary.txt"""
import json
import sys
from pathlib import Path

import numpy as np

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / 'results/slot_live'
cols = [('processed', 'frames', '{:.0f}'), ('gt', 'GT', '{:.1f}'), ('extra', '+', '{:.1f}'), ('ms_mean', 'ms/f', '{:.1f}'), ('ms_p95', 'p95', '{:.0f}'), ('lag_p95_ms', 'lag95', '{:.0f}'),
        ('jobs', 'jobs', '{:.0f}'), ('skipped', 'skip', '{:.0f}'), ('motion_ms', 'mot', '{:.1f}'), ('decode_ms', 'dec', '{:.1f}'), ('power_mean_w', 'W', '{:.2f}'),
        ('energy_j', 'J', '{:.0f}'), ('cpu_util_mean', 'cpu%', '{:.0f}'), ('proc_fps', 'fps', '{:.1f}'), ('tj_max', 'tj', '{:.0f}')]
print(f'{"설정":16} {"n":>2} ' + ' '.join(f'{c[1]:>11}' for c in cols))
for d in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith('smoke')):
    S = [json.load(open(f)) for f in sorted(d.glob('rep*/summary.json'))]
    if not S:
        continue
    cells = []
    for key, _, fmt in cols:
        v = np.array([s[key] for s in S if s.get(key) is not None], float)
        cells.append(f'{fmt.format(v.mean())}±{fmt.format(v.std())}'.rjust(11) if len(v) > 1 else fmt.format(v.mean()).rjust(11))
    print(f'{d.name:16} {len(S):2d} ' + ' '.join(cells))
