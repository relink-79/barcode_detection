#!/usr/bin/env python3
"""Compare full-video E17 G/C offline outputs with the fixed E15 CPU run."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'results/e15/check/zr2c_off.json'
OUT = ROOT / 'results/e17/identity/full'
N = 4337


def read(path):
    return json.loads(Path(path).read_text())


def first_frames(frames):
    result = {}
    for k, rows in enumerate(frames):
        for text, _center in rows:
            result.setdefault(text, k)
    return result


def main():
    base = read(BASE)
    assert len(base['frames']) == N and len(base['sel']) == 8608 and len(base['obs']) == 212
    expected_first = first_frames(base['frames'])
    rows = {}
    for name in ('G', 'C'):
        run = read(OUT / f'e17_{name}_full.json')
        assert len(run['frames']) == N, (name, len(run['frames']))
        mismatches = [k for k, (a, b) in enumerate(zip(base['frames'], run['frames'])) if a != b]
        first = first_frames(run['frames'])
        first_mismatches = [(t, expected_first.get(t), first.get(t))
                            for t in sorted(set(expected_first) | set(first)) if expected_first.get(t) != first.get(t)]
        rows[name] = dict(frames=len(run['frames']), outputs=sum(map(len, run['frames'])),
                          selected=len(run.get('sel', [])), fallback_outputs=len(run.get('obs', [])),
                          frame_outputs_equal=not mismatches, selection_equal=run.get('sel') == base['sel'],
                          fallback_centers_equal=run.get('obs') == base['obs'],
                          first_frames_equal=first == expected_first, mismatch_frames=mismatches[:20],
                          first_frame_mismatches=first_mismatches[:20], stats=run.get('stats'))
        rows[name]['passed'] = all(rows[name][key] for key in
                                   ('frame_outputs_equal', 'selection_equal', 'fallback_centers_equal', 'first_frames_equal'))
    report = dict(reference=str(BASE), video_frames=N, runs=rows, passed=all(x['passed'] for x in rows.values()))
    (OUT / 'full_output_identity.json').write_text(json.dumps(report, ensure_ascii=False, indent=1) + '\n')
    (OUT / 'full_output_identity.md').write_text(
        '# E17 G/C full-video output identity\n\n'
        f'- Fixed E15 CPU reference: `{BASE.relative_to(ROOT)}`; each path processed {N} frames.\n'
        + ''.join(f'- {name}: outputs {r["outputs"]}, selections {r["selected"]}/8608, fallback centers {r["fallback_outputs"]}/212; '
                  f'frame outputs, selection, centers, and computed first frames exact={r["passed"]}.\n'
                  for name, r in rows.items())
        + f'\n**{"PASS" if report["passed"] else "FAIL"}**\n', encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=1))
    assert report['passed'], 'E17 G/C full-video output identity failed'


if __name__ == '__main__':
    main()
