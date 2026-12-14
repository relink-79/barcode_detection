"""slotmap.SlotMap(실시간용)이 replay_policies.SlotPolicy(E1 에서 쓴 구현)와 같은 캐시에서 같은 결정을 내리는지 확인한다.
같으면 E1 의 모의 결과를 E2 라이브 구현에도 그대로 적용할 수 있다. 다르면 종료 코드 1.
사용: venv-lab/bin/python exp/check_slotmap.py [캐시 폴더]   (GPU 없이 CPU 만, 약 20초)
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
cache = sys.argv[1] if len(sys.argv) > 1 else str(HERE.parent / 'results/slot_cache/camera-20261126-204150-617198')
sys.argv = ['replay_policies', '--cache', cache]
import replay_policies as R  # noqa: E402
from slotmap import SHELF, SUB3, SlotMap  # noqa: E402


def mine(tier1):
    sm = SlotMap(tier1=tier1, need=2, escalate=3, ttl=R.args.ttl)
    jobs = vruns = 0
    decoded = set()
    for fr in R.F:
        k = fr['k']
        bx = [b for b in fr['boxes'] if b['ok']]
        for b, (vs, s, w) in zip(bx, sm.plan(k, [b['b'] for b in bx], R.CUM[k])):
            if vs is None:
                continue
            if s is not None:
                sm.observe(k, s, w, set().union(*(b['own'][v] for v in vs)))
            decoded |= set().union(*(b['texts'][v] for v in vs))
            jobs += 1; vruns += len(vs)
    books = {c for c in decoded if not SHELF.fullmatch(c)}
    return dict(jobs=jobs, var_runs=vruns, skipped=sm.stats['skipped'], gt=len(books & R.gt), **{k: v for k, v in sm.summary().items() if k.startswith('slots')})


bad = 0
for name, tier1 in (('D', SUB3), ('D1', ('clahe_4x',))):
    ref = R.run(name, False, 0.0)
    mine_ = mine(tier1)
    keys = ['jobs', 'var_runs', 'skipped', 'gt', 'slots', 'slots_confirmed', 'slots_conflict']
    same = all(ref[k] == mine_[k] for k in keys)
    bad += not same
    print(f'{name}: {"SAME" if same else "DIFFERENT"} | replay {[ref[k] for k in keys]} | slotmap {[mine_[k] for k in keys]}  ({keys})')
sys.exit(1 if bad else 0)
