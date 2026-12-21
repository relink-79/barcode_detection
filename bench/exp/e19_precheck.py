#!/usr/bin/env python3
"""E19 option self-check and original-frame preparation replay."""
import argparse
import hashlib
import json
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / 'results/e19'
N = 4337
VIDEO = ROOT.parent / 'barcode-reader/video/camera-20261126-204150-617198.avi'
BASE = ROOT / 'results/exp/e15_base/rep1-20261218-183612'
BASE_SPEC = 'grid=2x1;ov=15;fmt=code128;roi=sobel;ck=15x3;hybrid=1;rpre=up2;skipcov=1;rm=10;fpar=1;rsplit=2;dsc=0;cvt=2;fb=zr;fbk=2;fbsel=randf;fbasync=1;fbq=16;fbthreads=1'


def J(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def obs_map(path):
    return {(int(k), text): (round(float(x), 1), round(float(y), 1))
            for text, rows in J(path).items() for k, x, y in rows}


def first600_checks(reference, candidate, reference_books, all_books):
    shared = set(reference) & set(candidate)
    centers_equal = all(reference[key] == candidate[key] for key in shared)
    new_books = {text for (k, text) in candidate if k < 600 and text in all_books} - set(reference_books)
    return centers_equal, sorted(new_books)


def logic_check():
    import sys
    sys.path.insert(0, str(HERE))
    from nd import _fb_randf_ordered, _fbextra_config_ok, _fbextra_ok

    good = [0, 0, 20, 40]
    thin = [0, 0, 20, 39]
    boxes = [good, good, thin, good, good, good]
    assert _fbextra_ok(good) and _fbextra_ok([0, 0, 96, 216])
    assert not _fbextra_ok(thin) and not _fbextra_ok([0, 0, 0, 2])
    assert not _fbextra_ok([0, 0, 97, 214])
    assert _fb_randf_ordered(list(range(6)), boxes, 2, 0) == [0, 1]
    assert _fb_randf_ordered(list(range(6)), boxes, 2, 1) == [0, 1, 3]
    assert _fb_randf_ordered(list(range(6)), [good] * 6, 2, 2) == [0, 1, 2, 3]
    assert _fb_randf_ordered(list(range(6)), [good, good, thin, thin, good, good], 2, 2) == [0, 1]
    assert _fb_randf_ordered([0], boxes, 2, 2) == [0]
    assert _fbextra_config_ok(0, 'z', 'rank', 1, False)
    assert all(_fbextra_config_ok(x, 'zr', 'randf', 2, True) for x in range(3))
    for x in (1, 2):
        assert not _fbextra_config_ok(x, 'zr', 'rank', 2, True)
        assert not _fbextra_config_ok(x, 'z', 'randf', 2, True)
        assert not _fbextra_config_ok(x, 'zr', 'randf', 1, True)
        assert not _fbextra_config_ok(x, 'zr', 'randf', 2, False)
    assert not _fbextra_config_ok(-1, 'zr', 'randf', 2, True)
    assert not _fbextra_config_ok(3, 'zr', 'randf', 2, True)
    center_ok, new_books = first600_checks({(1, 'A'): (1.0, 2.0)},
                                           {(1, 'A'): (1.0, 2.0), (588, 'B'): (3.0, 4.0)}, {'A', 'B'}, {'A', 'B', 'C'})
    assert center_ok and not new_books
    center_ok, _ = first600_checks({(1, 'A'): (1.0, 2.0)}, {(1, 'A'): (9.0, 2.0)}, {'A'}, {'A'})
    assert not center_ok
    _, new_books = first600_checks({}, {(588, 'C'): (3.0, 4.0)}, {'A', 'B'}, {'A', 'B', 'C'})
    assert new_books == ['C']

    gate = J(OUT / 'reference_gate.json')
    assert gate['status'] == 'ready' and gate['R_proceed']
    for cfg, extra in (('R', 0), ('X', 1), ('Y', 2)):
        ref = J(OUT / f'reference/reference_{cfg}.json')
        rows = defaultdict(list)
        for r in ref['selection']:
            rows[int(r['k'])].append(r)
        source = J(ROOT / 'results/e14/offline/Zrrandf_4.json')
        candidates = defaultdict(list)
        for k, x1, y1, x2, y2 in source['sel_log']:
            candidates[int(k)].append([int(x1), int(y1), int(x2), int(y2)])
        assert source['frames'] == N
        for k in range(N):
            boxes_k = candidates.get(k, [])[:4]
            got = _fb_randf_ordered(list(range(len(boxes_k))), boxes_k, 2, extra)
            actual = [int(r['candidate']) for r in sorted(rows.get(k, []), key=lambda r: int(r['pick']))]
            assert got == actual, (cfg, k, got, actual)
    return dict(boundaries=True, configurations=True, all_frame_selections=True)


def prepare(cfg):
    import sys
    sys.path.insert(0, str(HERE))
    from nd import NDPipeline
    import e13_report as E13

    if cfg not in ('R', 'X', 'Y'):
        raise ValueError(cfg)
    output = OUT / f'precheck_{cfg}.json'
    if output.exists():
        raise FileExistsError(output)
    ref = J(OUT / f'reference/reference_{cfg}.json')
    gate = J(OUT / 'reference_gate.json')
    assert gate['candidates'][cfg]['proceed'] is True
    base_obs = obs_map(BASE / 'obs.json')
    expected_obs = obs_map(OUT / f'reference/{cfg}/obs.json')
    selection_ref = defaultdict(list)
    for r in ref['selection']:
        selection_ref[int(r['k'])].append((int(r['pick']), tuple(map(int, r['box']))))
    fallback_ref = Counter((int(r['k']), int(r['pick']), tuple(map(int, r['roi'])), r['text'],
                            None if r['c'] is None else tuple(round(float(x), 1) for x in r['c']))
                           for r in ref['fallback'])
    targets = set(range(600)) | set(map(int, gate['special_original_frames']))
    assert set(range(3132, 3151)) <= targets
    assert {int(x[0]) for x in ref.get('center_changes_vs_R', [])} <= targets
    assert min(targets) == 0 and max(targets) < N

    cap = cv2.VideoCapture(str(VIDEO))
    if not cap.isOpened():
        raise RuntimeError(f'cannot open {VIDEO}')
    frame_count, source_fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), float(cap.get(cv2.CAP_PROP_FPS))
    ok, first = cap.read()
    if not ok or first is None or frame_count != N or abs(source_fps - 30) > 0.01:
        cap.release()
        raise RuntimeError(f'video metadata/frame0 mismatch: {frame_count=} {source_fps=} {ok=}')
    h, w = first.shape[:2]
    spec = BASE_SPEC + f';fbextra={ref["extra_cap"]}'
    ndp = NDPipeline(spec, w, h)
    ndp.e17audit = True
    for _ in range(3):
        ndp(first)
    ndp.fb_reset()

    cv = threading.Condition()
    stopped = object()
    done_rows, done_by_k, output_rows = [], Counter(), Counter()
    empty_outputs = 0
    actual_sel, actual_base, actual_final, frame_hashes = [], {}, {}, {}
    code_texts = set()
    error_rows = []

    def put(k, text, center, rank):
        key = (text, k)
        if center is None:
            return
        v = (round(float(center[0]), 1), round(float(center[1]), 1))
        if key not in actual_final or rank >= actual_final[key][0]:
            actual_final[key] = (rank, v)

    def collector():
        nonlocal empty_outputs
        while True:
            row = ndp._fb_async_done.get()
            if row is stopped:
                return
            with cv:
                done_rows.append(row)
                done_by_k[int(row['k'])] += 1
                if not row.get('outputs'):
                    empty_outputs += 1
                if row.get('dropped') or row.get('error') is not None:
                    error_rows.append(dict(k=row['k'], seq=row['seq'], dropped=row.get('dropped'), error=row.get('error')))
                for o in row.get('outputs', []):
                    output_rows[(int(o['k']), int(o['seq'][1]), tuple(map(int, o['roi'])), o['text'],
                                 None if o['c'] is None else tuple(round(float(x), 1) for x in o['c']))] += 1
                    code_texts.add(o['text'])
                    put(int(o['k']), o['text'], o['c'], (1, int(o['seq'][0]), int(o['seq'][1])))
                cv.notify_all()

    thread = threading.Thread(target=collector, daemon=True, name='e19-precheck-merge')
    thread.start()
    failures = []

    def process(k, frame):
        frame_hashes[k] = hashlib.sha256(frame.tobytes()).hexdigest()
        before = len(ndp.fb_sel_log)
        ndp.set_frame(k, time.perf_counter(), fbjob=0)
        codes = ndp(frame)
        rows = ndp.fb_sel_log[before:]
        actual_sel.extend(dict(k=int(r['k']), pick=int(r['pick']), box=tuple(map(int, r['box']))) for r in rows)
        base_this = {}
        for c in codes:
            code_texts.add(c['text'])
            if c.get('c') is not None:
                base_this[(k, c['text'])] = (round(float(c['c'][0]), 1), round(float(c['c'][1]), 1))
                put(k, c['text'], c['c'], (0, 0, 0))
        actual_base.update(base_this)
        expected_n = len(rows)
        if expected_n:
            deadline = time.monotonic() + 120
            with cv:
                while done_by_k[k] < expected_n:
                    left = deadline - time.monotonic()
                    if left <= 0:
                        raise TimeoutError(f'async completion timeout at original frame {k}: {done_by_k[k]}/{expected_n}')
                    cv.wait(min(left, 1.0))

    try:
        for k in range(N):
            frame = first if k == 0 else None
            if frame is None:
                ok, frame = cap.read()
                if not ok or frame is None:
                    raise RuntimeError(f'video ended before original frame {k}')
            if k in targets:
                process(k, frame)
    finally:
        cap.release()
        ndp.fb_async_close()
        ndp._fb_async_done.put(stopped)
        thread.join(timeout=10)
        if thread.is_alive():
            raise RuntimeError('precheck immediate-merge collector did not stop')

    wanted_selection = [(k, p, box) for k in sorted(targets) for p, box in selection_ref.get(k, [])]
    got_selection = sorted((int(r['k']), int(r['pick']), tuple(r['box'])) for r in actual_sel)
    wanted_selection = sorted(wanted_selection)
    wanted_fallback = Counter(x for x in fallback_ref if x[0] in targets for _ in range(fallback_ref[x]))
    got_fallback = Counter(output_rows)
    got_base = {key: value for key, value in actual_base.items() if key[0] in targets}
    wanted_base = {key: value for key, value in base_obs.items() if key[0] in targets}
    got_final = {(k, text): value[1] for (text, k), value in actual_final.items() if k in targets}
    wanted_final = {key: value for key, value in expected_obs.items() if key[0] in targets}
    checks = dict(selection=got_selection == wanted_selection,
                   completions=len(done_rows) == len(wanted_selection) and not error_rows,
                   fallback_outputs=got_fallback == wanted_fallback,
                   base_observations=got_base == wanted_base,
                   final_observations=got_final == wanted_final,
                   original_frames=sorted(frame_hashes) == sorted(targets),
                   first600_no_new_book_text=True, first600_no_center_change=True,
                   center_changes_match_reference=True)

    if cfg in ('X', 'Y'):
        changes = ref['center_changes_vs_R']
        actual_changes = []
        r_obs = obs_map(OUT / 'reference/R/obs.json')
        for k, text, old, new in changes:
            key = (int(k), text)
            actual_new = got_final.get(key)
            if actual_new != tuple(new) or r_obs.get(key) != tuple(old):
                checks['center_changes_match_reference'] = False
            actual_changes.append(dict(k=k, text=text, R=r_obs.get(key), actual=actual_new, expected=new))
        checks['center_change_count'] = len(changes) == 16
    if cfg == 'R':
        changes = []
        checks['center_change_count'] = True
    if cfg in ('X', 'Y'):
        R = J(OUT / 'precheck_R.json')
        r_first = {(int(k), text): (round(float(x), 1), round(float(y), 1))
                   for text, rows in R['actual_target_observations'].items() for k, x, y in rows if int(k) < 600}
        current = {key: value for key, value in got_final.items() if key[0] < 600}
        r_full_books = set(J(OUT / 'reference/reference_R.json')['books'])
        checks['first600_no_center_change'], new_books = first600_checks(r_first, current, r_full_books, E13.GT)
        checks['first600_no_new_book_text'] = not new_books

    def grouped(mapping):
        out = defaultdict(list)
        for (k, text), (x, y) in sorted(mapping.items()):
            out[text].append([k, x, y])
        return dict(sorted(out.items()))

    checks = {k: bool(v) for k, v in checks.items()}
    record = dict(status='ready' if all(checks.values()) else 'failed', config=cfg, extra_cap=ref['extra_cap'],
                  video_sha256=sha(VIDEO), original_frames=sorted(targets), frame_sha256=frame_hashes,
                  selected_requests=len(got_selection), expected_requests=sum(len(selection_ref[k]) for k in targets),
                  fallback_outputs=sum(got_fallback.values()), expected_fallback_outputs=sum(wanted_fallback.values()),
                  completions=len(done_rows), normal_empty_outputs=empty_outputs,
                  actual_target_observations=grouped(got_final), checks=checks,
                  center_changes=changes, error_rows=error_rows,
                  source_hashes=dict(plan=gate['plan_sha256'], reference=sha(OUT / f'reference/reference_{cfg}.json'),
                                     nd=sha(HERE / 'nd.py'), precheck=sha(Path(__file__))))
    output.write_text(json.dumps(record, ensure_ascii=False, indent=1, sort_keys=True) + '\n', encoding='utf-8')
    print(json.dumps(dict(cfg=cfg, status=record['status'], checks=checks,
                          requests=record['selected_requests'], fallback_outputs=record['fallback_outputs'],
                          observations=len(got_final), output=str(output)), ensure_ascii=False, indent=1))
    if record['status'] != 'ready':
        raise SystemExit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--logic', action='store_true')
    ap.add_argument('--prepare', choices=('R', 'X', 'Y'))
    a = ap.parse_args()
    if a.logic:
        result = logic_check()
        print(json.dumps(dict(status='ready', checks=result), ensure_ascii=False, indent=1))
    elif a.prepare:
        prepare(a.prepare)
    else:
        ap.error('choose --logic or --prepare')


if __name__ == '__main__':
    main()
