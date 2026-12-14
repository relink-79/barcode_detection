"""E8 8b: E7 라이브 실행의 obs.json + motion.csv 를 프레임 순으로 LiveJudge 에 넣어, 주행 중 판정과 같은 이벤트를 오프라인으로 만든다(보드 측정 아님).
같은 프레임 안의 순서는 obs.json 의 텍스트 순서(= 처음 읽힌 순서). 매 프레임 뒤에 tick(k), 마지막에 finish().
사용: venv-lab/bin/python exp/live_replay.py <rep 폴더> [--out results/e8/replay/<rep 이름>]   (기본 출력은 아래 경로)
"""
import argparse
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import live_judge  # noqa: E402


def replay(rep, cat=None):
    rep = Path(rep)
    obs = json.load(open(rep / 'obs.json'))
    cum = [float(r['cum']) for r in csv.DictReader(open(rep / 'motion.csv'))]
    by_k = {}
    for text, lst in obs.items():
        for k, cx, _cy in lst:
            by_k.setdefault(k, []).append((text, cx))
    j = live_judge.LiveJudge(cat or live_judge.load_catalog(), lambda k: cum[k])
    for k in range(len(cum)):
        for text, cx in by_k.get(k, ()):
            j.feed(k, text, cx)
        j.tick(k)
    j.finish(len(cum) - 1)
    return j


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('rep')
    ap.add_argument('--out', default='')
    a = ap.parse_args()
    out = Path(a.out) if a.out else HERE.parent / 'results' / 'e8' / 'replay' / Path(a.rep).name
    out.mkdir(parents=True, exist_ok=True)
    j = replay(a.rep)
    (out / 'events.jsonl').write_text('\n'.join(j.lines) + '\n')
    print(f'{out}/events.jsonl  이벤트 {j.stats["events"]}개 {j.stats["bytes"]} B (최대 {j.stats["max_bytes"]} B) {j.stats["by_ev"]}')
