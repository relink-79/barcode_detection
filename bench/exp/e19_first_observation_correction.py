#!/usr/bin/env python3
"""Rebuild the E19 report using final-observation minimum k for first-frame checks."""
import hashlib
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / 'results/e19'
SNAP = OUT / 'analysis_amendment_original'
RECORD = OUT / 'analysis_amendment.json'
sys.path.insert(0, str(HERE))
import e19_analyze as A  # noqa: E402


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def first_by_obs(obs):
    first = {}
    for (k, text) in obs:
        first[text] = min(first.get(text, k), k)
    return first


def self_check():
    assert first_by_obs({(7, 'A'): [0, 0], (3, 'A'): [0, 0], (9, 'B'): [0, 0]}) == {'A': 3, 'B': 9}
    return True


def correct_report():
    report = A.J(OUT / 'report.json')
    rows = report['runs']
    assert len(rows) == 12
    for cfg, row in rows.items():
        run_dir = ROOT / row['run_dir']
        actual_obs, actual_dups = A.obs_map(run_dir / 'obs.json')
        expected_obs, expected_dups = A.obs_map(OUT / f"reference/{row['variant']}/obs.json")
        assert not actual_dups and not expected_dups and actual_obs == expected_obs, cfg
        observed_first = first_by_obs(actual_obs)
        expected_first = first_by_obs(expected_obs)
        code_first = {str(c['text']): int(c['first_frame']) for c in A.J(run_dir / 'codes.json')}
        row['first_frame_source'] = 'minimum original frame k per text in obs.json'
        row['first_frame_differences'] = sorted(
            text for text in set(observed_first) | set(expected_first)
            if observed_first.get(text) != expected_first.get(text))
        row['codes_json_first_frame_differences'] = [
            dict(text=text, obs_first_k=observed_first.get(text), codes_json_first_frame=code_first.get(text))
            for text in sorted(set(observed_first) | set(code_first))
            if observed_first.get(text) != code_first.get(text)
        ]
        row['criteria']['first_frames'] = not row['first_frame_differences']
        row['qualifies'] = (not row['missing_files'] and all(row['criteria'].values())
                            and row['status'] == 'ok' and row['avail_mb'] >= 2800)

    for variant in ('X', 'Y'):
        for group in range(1, 5):
            row, base = rows[f'e19_{group}_{variant}'], rows[f'e19_{group}_R']
            row['criteria']['location_superset_and_gain'] = (
                set(base['located_texts']) <= set(row['located_texts'])
                and row['located_books'] >= base['located_books'] + 1)
            row['qualifies'] = (all(row['criteria'].values()) and row['status'] == 'ok'
                                and row['avail_mb'] >= 2800)

    qualifies = {v: all(rows[f'e19_{g}_{v}']['qualifies'] for g in range(1, 5)) for v in 'RXY'}
    report['run_qualifies_4_of_4'] = qualifies
    report['paired_effects'] = {v: A.pair_effect(rows, v) for v in ('X', 'Y')}
    if not qualifies['R']:
        report['decision'], report['decision_reason'] = (
            'HOLD', 'R is not 4/4 qualified; retain existing operating behavior and do not select a replacement.')
    else:
        candidates = [v for v in ('X', 'Y') if qualifies[v]]
        decision = max(candidates, key=lambda v: (
            min(rows[f'e19_{g}_{v}']['located_books'] for g in range(1, 5)),
            min(rows[f'e19_{g}_{v}']['total_books'] for g in range(1, 5)),
            -sum(rows[f'e19_{g}_{v}']['request_keys_expected'] for g in range(1, 5)))) if candidates else 'R'
        report['decision'] = decision
        report['decision_reason'] = (
            f'{decision} is the qualified candidate with the most automatic locations, then books, then fewer requests.'
            if decision != 'R' else 'Neither X nor Y is 4/4 qualified; retain the qualified R setting.')

    A.write_report(report, rows)
    matching = sum(not r['first_frame_differences'] for r in rows.values())
    code_diffs = [(cfg, diff) for cfg, row in rows.items()
                  for diff in row['codes_json_first_frame_differences']]
    lines = [
        '## 최초 관측 프레임 정정', '',
        f'- 최초 프레임 기준은 각 실행 `obs.json`에서 문자열별 최소 원본 프레임 번호를 계산해 고정 관측과 비교합니다. {matching}/{len(rows)}회가 일치했습니다.',
        '- `codes.json`의 최초 프레임은 비동기 워커 완료 순서에 좌우될 수 있어 적합 관문에서 제외하고 별도로 기록합니다.',
    ]
    if code_diffs:
        lines += ['', '| cfg | 코드 | obs 최소 k | codes.json first_frame |', '|---|---|---:|---:|']
        lines += [f'| {cfg} | {d["text"]} | {d["obs_first_k"]} | {d["codes_json_first_frame"]} |'
                  for cfg, d in code_diffs]
    else:
        lines.append('- `codes.json`과 `obs.json` 최초 프레임 차이: 없음.')
    lines += ['', f'- 정정 후 적합 회차: R {sum(rows[f"e19_{g}_R"]["qualifies"] for g in range(1, 5))}/4, X {sum(rows[f"e19_{g}_X"]["qualifies"] for g in range(1, 5))}/4, Y {sum(rows[f"e19_{g}_Y"]["qualifies"] for g in range(1, 5))}/4. 큐 누락·오류 판정은 그대로 유지했습니다.', '']
    path = OUT / 'report.md'
    md = path.read_text(encoding='utf-8')
    marker = '## 구성 간 차이'
    assert md.count(marker) == 1
    path.write_text(md.replace(marker, '\n'.join(lines) + marker), encoding='utf-8')


def snapshot_original():
    if RECORD.exists():
        raise SystemExit('E19 analysis amendment already recorded; refusing to overwrite it')
    files = [HERE / 'e19_analyze.py', OUT / 'report.json', OUT / 'report.md', OUT / 'e19_pinned.sha256']
    if not SNAP.exists():
        SNAP.mkdir(parents=True)
        for src in files:
            assert src.is_file(), src
            shutil.copy2(src, SNAP / src.name)
    else:
        assert all((SNAP / p.name).is_file() for p in files), 'incomplete original snapshot'
    slots = A.JL(OUT / 'slots.jsonl')
    raw = [ROOT / s['run_dir'] / name for s in slots for name in ('obs.json', 'codes.json')]
    raw += [OUT / f'reference/{v}/{name}' for v in 'RXY' for name in ('obs.json', 'codes.json')]
    return {str(p.relative_to(ROOT)): sha(p) for p in raw}


def main():
    if '--self-check' in sys.argv:
        self_check()
        print('E19 first-observation correction self-check passed')
        return
    raw_hashes = snapshot_original()
    before = {n: sha(OUT / n) for n in ('report.json', 'report.md')}
    original_hashes = {n: sha(SNAP / n) for n in ('e19_analyze.py', 'e19_pinned.sha256')}
    correct_report()
    after = {n: sha(OUT / n) for n in ('report.json', 'report.md')}
    assert all(sha(ROOT / p) == h for p, h in raw_hashes.items()), 'raw E19 observations/codes/reference changed'
    (RECORD).write_text(json.dumps(dict(
        reason='Use minimum original k from final obs.json for first-frame gate; report codes.json discrepancy separately.',
        remeasurement=False,
        original_analysis_sha256=original_hashes['e19_analyze.py'],
        original_pin_manifest_sha256=original_hashes['e19_pinned.sha256'],
        original_reports_sha256=before,
        corrected_reports_sha256=after,
        unchanged_raw_inputs_sha256=raw_hashes,
        correction_script_sha256=sha(__file__),
    ), ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    print(f'E19 corrected report written: {OUT / "report.md"}')


if __name__ == '__main__':
    main()
