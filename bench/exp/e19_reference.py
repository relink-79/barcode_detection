#!/usr/bin/env python3
"""Build independent E19 expectations from the saved E14 selection/output logs."""
import hashlib
import json
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / 'results/e19'
REF = OUT / 'reference'
N = 4337
PLAN = ROOT / 'plans/E19_selective_fallback_20261220.md'
SRC4 = ROOT / 'results/e14/offline/Zrrandf_4.json'
SRC2 = ROOT / 'results/e14/offline/Zrrandf_2.json'
BASE = ROOT / 'results/exp/e15_base/rep1-20261218-183612'
FIXED = ROOT / 'results/exp/e15e_a1/rep1-20261219-185238'
E14_EVIDENCE = ROOT / 'results/e14/eye_evidence.json'
E14_VERDICTS = ROOT / 'results/e14/eye_verdicts.json'
E13_EVIDENCE = ROOT / 'results/e13/eye_evidence.json'


def J(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=1, sort_keys=True) + '\n', encoding='utf-8')


def source_candidates(source):
    rows = defaultdict(list)
    for ix, row in enumerate(source['sel_log']):
        assert len(row) == 5, (ix, row)
        k, x1, y1, x2, y2 = map(int, row)
        assert 0 <= k < N and x2 > x1 and y2 > y1, (ix, row)
        rows[k].append(dict(source_row=ix, box=[x1, y1, x2, y2]))
    return rows


def box_ok(box):
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    return w > 0 and h > 0 and h >= 2 * w and 100 * w * h <= 1920 * 1080


def map_obs(path):
    obs = {}
    dup = 0
    for text, rows in J(path).items():
        for k, x, y in rows:
            key = (int(k), str(text))
            dup += key in obs
            obs[key] = [round(float(x), 1), round(float(y), 1)]
    return obs, dup


def obs_json(obs):
    out = defaultdict(list)
    for (k, text), (x, y) in sorted(obs.items()):
        out[text].append([k, x, y])
    return dict(sorted(out.items()))


def obs_key_map(grouped):
    return {f'{int(k)}|{text}': [round(float(x), 1), round(float(y), 1)]
            for text, rows in grouped.items() for k, x, y in rows}


def key_rows(rows):
    return Counter((int(r['k']), tuple(r['roi']), r['text'], None if r.get('c') is None else tuple(r['c'])) for r in rows)


def unit_signature(unit):
    return sorted((int(o['k']), o['text'], tuple(o['roi']), None if o['c'] is None else tuple(o['c']), o['v'],
                   o['tid'], tuple(sorted(o['tids'])), o['res']) for o in unit['outs'])


def signature_hash(sig):
    return hashlib.sha256(json.dumps(sig, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()


def evaluate_outputs(outputs, texts, base_texts, cx, arm):
    import e13_report as E13
    res = dict(fb_log=[dict(k=o['k'], text=o['text'], c=o['c'], roi=o['roi']) for o in outputs], texts=sorted(texts))
    ev = E13.evaluate_arm(arm, res, dict(texts=sorted(base_texts)), cx, {})
    return res, ev


def unit_reuse(current_units, source_units, evidence_rows, source_verdicts, cx):
    """Reuse only an explicit old verdict whose complete E13 unit and evidence signature match."""
    reused, unresolved = {}, []
    evidence_by = {(e['arm'], e['key']): e for e in evidence_rows}
    for unit in current_units:
        key = unit['key']
        sig = unit_signature(unit)
        candidates = []
        for arm, units in source_units.items():
            old = next((u for u in units if u['key'] == key and unit_signature(u) == sig), None)
            if old is None:
                continue
            ev = evidence_by.get((arm, key))
            vd = source_verdicts.get(arm, {}).get(key)
            labels = sorted({cx.tracks[tid]['label'] or '-' for tid in old['tids']})
            if (ev is None or vd is None or ev['tier'] != old['tier'] or ev['n_out'] != len(old['outs'])
                    or ev['vs'] != dict(old['vs']) or ev['new'] != old['new'] or ev['susp'] != old['susp']
                    or ev['labels'] != labels or vd.get('v') not in ('ok', 'wrong', 'label_error', 'unknown')):
                continue
            candidates.append((len(old['outs']), arm, vd, ev, signature_hash(sig)))
        if not candidates:
            unresolved.append(dict(key=key, signature_sha256=signature_hash(sig), outputs=len(unit['outs']), tier=unit['tier']))
            continue
        _n, arm, vd, ev, sig_hash = min(candidates, key=lambda row: (row[0], row[1]))
        reused[key] = dict(v=vd['v'], note=vd.get('note', ''), source_arm=arm,
                           source_unit_signature_sha256=sig_hash, source_verdict_sha256=hashlib.sha256(
                               json.dumps(vd, ensure_ascii=False, sort_keys=True).encode()).hexdigest(),
                           evidence=dict(key=ev['key'], tier=ev['tier'], n_out=ev['n_out'], vs=ev['vs'],
                                         d2_same_outputs=ev['d2_same_outputs'], d2_other_strings=ev['d2_other_strings'],
                                         r0_other_strings=ev['r0_other_strings'], labels=ev['labels']))
    return reused, unresolved


def run_posthoc(cfg, path):
    post = path / 'posthoc'
    post.mkdir(parents=True, exist_ok=True)
    cmds = [
        [sys.executable, '-I', str(HERE / 'nd_order.py'), '--obs', str(path / 'obs.json'), '--motion', str(path / 'motion.csv'), '--out', str(post / 'nd')],
        [sys.executable, '-I', str(HERE / 'order_eval.py'), '--codes', str(post / 'nd_codes.json'), '--out', str(post / 'order.json')],
        [sys.executable, '-I', str(HERE / 'shelf_assign.py'), '--obs', str(post / 'nd_obs.json'), '--out', str(post / 'shelf.json')],
    ]
    for i, cmd in enumerate(cmds, 1):
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        (post / f'command_{i}.log').write_text(p.stdout + p.stderr, encoding='utf-8')
        if p.returncode:
            raise RuntimeError(f'{cfg}: {cmd[-4]} failed: {p.stderr[-1000:]}')
    order, shelf, codes = J(post / 'order.json'), J(post / 'shelf.json'), J(post / 'nd_codes.json')
    return dict(pair_agree=order['pair_agree'], known_0372674=('0372674' in codes and bool(order['known_in_obs'])),
                labels=len(shelf['labels']), cross_shelf=sorted(t for t, b in shelf['books'].items() if b['cls'] == '타서가'))


def main():
    sys.path.insert(0, str(HERE))
    import e13_report as E13
    import e15e_async_k2_report as E15

    assert not REF.exists(), f'reference output already exists: {REF}'
    OUT.mkdir(parents=True, exist_ok=True)
    s4, s2 = J(SRC4), J(SRC2)
    cand = source_candidates(s4)
    cand2 = source_candidates(s2)
    assert s4['frames'] == s2['frames'] == N
    assert len(cand) <= N and all(len(cand[k]) <= 40 for k in cand)
    assert all([r['box'] for r in cand2.get(k, [])] == [r['box'] for r in cand.get(k, [])[:2]] for k in range(N))
    for k, rows in cand.items():
        assert len({tuple(r['box']) for r in rows[:4]}) == len(rows[:4]), (k, rows[:4])
    selected_sources = {(k, tuple(r['box'])): i for k, rows in cand.items() for i, r in enumerate(rows[:4])}
    assert len(selected_sources) == sum(min(4, len(rows)) for rows in cand.values())
    fb_by = defaultdict(list)
    for ix, o in enumerate(s4['fb_log']):
        key = (int(o['k']), tuple(map(int, o['roi'])))
        assert key in selected_sources and o['c'] is not None, (ix, o)
        fb_by[key].append((ix, o))
    assert not any(n > 1 for n in Counter((o['k'], tuple(o['roi']), o['text']) for o in s4['fb_log']).values())
    s2_outputs = [o for o in s4['fb_log'] if selected_sources[(o['k'], tuple(o['roi']))] < 2]
    assert key_rows(s2_outputs) == key_rows(s2['fb_log'])

    base_obs, base_dups = map_obs(BASE / 'obs.json')
    fixed_obs, fixed_dups = map_obs(FIXED / 'obs.json')
    assert base_dups == fixed_dups == 0
    base_codes = J(BASE / 'codes.json')
    fixed_codes = J(FIXED / 'codes.json')
    base_texts = {c['text'] for c in base_codes}
    fixed_texts = {c['text'] for c in fixed_codes}
    fixed_first = {c['text']: int(c['first_frame']) for c in fixed_codes}
    fixed_sel = E15.JL(FIXED / 'fb_sel.jsonl')
    actual_sel = defaultdict(list)
    for r in fixed_sel:
        actual_sel[int(r['k'])].append(r)
    for k in actual_sel:
        actual_sel[k].sort(key=lambda r: r['seq'])
    assert all([r['box'] for r in actual_sel.get(k, [])] == [r['box'] for r in cand.get(k, [])[:2]] for k in range(N))
    actual_fb = E15.JL(FIXED / 'fb_obs.jsonl')
    actual_fb_key = Counter((int(o['k']), int(o['seq']), tuple(o['roi']), o['text'], None if o['c'] is None else tuple(o['c'])) for o in actual_fb)
    expected_fb_key = Counter((int(o['k']), selected_sources[(o['k'], tuple(o['roi']))], tuple(o['roi']), o['text'], tuple(o['c']))
                              for o in s2_outputs)
    assert actual_fb_key == expected_fb_key
    assert (BASE / 'motion.csv').read_bytes() == (FIXED / 'motion.csv').read_bytes()

    base_book_texts = base_texts & E13.GT
    cx = E13.Ctx()
    source_units, source_names = {}, {1: 'Zrrandf_1', 2: 'Zrrandf_2', 4: 'Zrrandf_4'}
    source_logs = {}
    for n, name in source_names.items():
        data = J(ROOT / f'results/e14/offline/{name}.json')
        assert data['frames'] == N and data['k'] == n and data['mode'] == 'zr'
        source_logs[name] = data['fb_log']
        outs = [dict(k=o['k'], text=o['text'], c=o['c'], roi=o['roi']) for o in data['fb_log']]
        E13.classify(outs, cx)
        source_units[name] = E13.make_units(outs, cx)
    eye_ev, eye_verdicts = J(E14_EVIDENCE), J(E14_VERDICTS)
    fixed_loc = set()
    for text, rows in J(FIXED / 'obs.json').items():
        if text in E13.GT and any(cx.li.place(int(k), (float(x), float(y)), text)[0] == '맞음' for k, x, y in rows):
            fixed_loc.add(text)

    configs, common_changes = {}, set()
    base_expected = {0: (8608, 212, 8171, 289), 1: (10462, 387, 8330, 292), 2: (10859, 421, 8364, 293)}
    for name, extras in (('R', 0), ('X', 1), ('Y', 2)):
        selection, decisions = [], []
        for k in range(N):
            rows = cand.get(k, [])[:4]
            frame_selection = []
            for i, r in enumerate(rows[:2]):
                frame_selection.append(dict(k=k, pick=i, candidate=i, box=r['box'], role='baseline'))
            added = 0
            for i in range(2, min(4, len(rows))):
                if not extras or added >= extras:
                    decisions.append(dict(k=k, candidate=i, box=rows[i]['box'], eligible=None, selected=False, reason='not_examined'))
                    continue
                box = rows[i]['box']
                ok = box_ok(box)
                chosen = ok
                decisions.append(dict(k=k, candidate=i, box=box, eligible=ok, selected=chosen,
                                      reason='selected' if chosen else 'not_eligible'))
                if chosen:
                    frame_selection.append(dict(k=k, pick=len(frame_selection), candidate=i, box=box, role='extra'))
                    added += 1
            selection.extend(frame_selection)
        by_key = {(r['k'], tuple(r['box'])): r for r in selection}
        assert len(by_key) == len(selection), f'{name}: selected ROI mapping not unique'
        outputs = []
        for (k, box), pick in by_key.items():
            for src_ix, o in fb_by.get((k, box), []):
                outputs.append(dict(k=k, pick=pick['pick'], seq=pick['pick'], source_candidate=pick['candidate'],
                                    source_row=src_ix, roi=list(box), text=o['text'], c=[round(float(v), 1) for v in o['c']]))
        outputs.sort(key=lambda o: (o['k'], o['pick'], o['source_row']))
        key_count = Counter((o['k'], o['text']) for o in outputs)
        seen_key = Counter()
        for o in outputs:
            kkey = (o['k'], o['text'])
            seen_key[kkey] += 1
            o['same_frame_text_outputs'] = key_count[kkey]
            o['duplicate_ordinal'] = seen_key[kkey] - 1
        obs = dict(base_obs)
        for o in outputs:
            code_text = o['text']
            k = o['k']
            if o['c'] is not None:
                key = (k, code_text)
                obs[key] = o['c']
        texts = base_texts | {o['text'] for o in outputs}
        base_first = {c['text']: int(c['first_frame']) for c in base_codes}
        first = dict(base_first)
        for o in outputs:
            first[o['text']] = min(first.get(o['text'], o['k']), o['k'])
        book_texts = texts & E13.GT
        located = set()
        for (k, text), c in obs.items():
            if text in E13.GT and cx.li.place(k, c, text)[0] == '맞음':
                located.add(text)
        current_res = dict(fb_log=outputs, texts=sorted(texts))
        arm = f'E19_{name}'
        _res, initial_ev = evaluate_outputs(outputs, texts, base_texts, cx, arm)
        current_units = initial_ev['tr']['t2'] + initial_ev['tr']['s3']
        reused, unresolved = unit_reuse(current_units, source_units, eye_ev, eye_verdicts, cx)
        sheet = {arm: {k: dict(v=v['v'], note=v['note']) for k, v in reused.items()}}
        final_ev = E13.evaluate_arm(arm, current_res, dict(texts=sorted(base_texts)), cx, sheet)
        tr = final_ev['tr']
        ref_dir = REF / name
        ref_dir.mkdir(parents=True, exist_ok=True)
        (ref_dir / 'motion.csv').write_bytes((BASE / 'motion.csv').read_bytes())
        write(ref_dir / 'obs.json', obs_json(obs))
        codes = [dict(format='Code128', text=t, first_frame=int(first[t]), variants=['nd']) for t in sorted(texts)]
        write(ref_dir / 'codes.json', codes)
        posthoc = run_posthoc(name, ref_dir)
        record = dict(config=name, extra_cap=extras, source='E14 Zrrandf_4 candidates and outputs + E15 base',
                      requests=len(selection), fallback_outputs=len(outputs), observations=len(obs),
                      selection=selection, candidate_decisions=decisions, fallback=outputs,
                      observations_by_text=obs_json(obs), observation_file=f'results/e19/reference/{name}/obs.json',
                      observation_sha256=sha(ref_dir / 'obs.json'), code_file=f'results/e19/reference/{name}/codes.json',
                      code_file_sha256=sha(ref_dir / 'codes.json'),
                      code_texts=sorted(texts), first_frame=first, books=sorted(book_texts),
                      new_books=sorted(book_texts - base_book_texts), location_books=sorted(located),
                      position=posthoc, eye_verdicts=reused, unresolved_eye_units=unresolved,
                      safety=dict(lost=final_ev['lost'], new_unlisted=final_ev['new_unl'], new_books=final_ev['new_books'],
                                  new_location_books=final_ev['n_loc'], wrong=[u['key'] for u in tr['wrong']],
                                  pending=[u['key'] for u in tr['pend']], unknown=[u['key'] for u in tr['unk']],
                                  label_errors=[u['key'] for u in tr['lab_err']], tier2=len(tr['t2']), tier3_sample=len(tr['s3']), cap_ok=tr['cap_ok']),
                      expected=dict(requests=base_expected[extras][0], fallback_outputs=base_expected[extras][1],
                                    observations=base_expected[extras][2], books=base_expected[extras][3]),
                      source_hashes={str(p.relative_to(ROOT)): sha(p) for p in (SRC4, SRC2, BASE / 'obs.json', BASE / 'codes.json', BASE / 'motion.csv', FIXED / 'obs.json', FIXED / 'fb_sel.jsonl', FIXED / 'fb_obs.jsonl')})
        assert (record['requests'], record['fallback_outputs'], record['observations'], len(book_texts)) == base_expected[extras], (name, record['requests'], record['fallback_outputs'], record['observations'], len(book_texts))
        configs[name] = record

    r_obs = obs_key_map(configs['R']['observations_by_text'])
    for name in ('X', 'Y'):
        xobs = obs_key_map(configs[name]['observations_by_text'])
        all_keys = set(r_obs) | set(xobs)
        changed = [(int(k.split('|', 1)[0]), k.split('|', 1)[1], r_obs[k], xobs[k])
                   for k in all_keys if k in r_obs and k in xobs and r_obs[k] != xobs[k]]
        configs[name]['center_changes_vs_R'] = sorted(changed)
        common_changes |= {x[0] for x in changed}
    special = sorted(set(range(3132, 3151)) | common_changes)
    for name in ('R', 'X', 'Y'):
        configs[name]['special_original_frames'] = special

    e18_texts = {c['text'] for c in fixed_codes}
    e18_first = {c['text']: int(c['first_frame']) for c in fixed_codes}
    r = configs['R']
    r_sel = {(x['k'], x['pick'], tuple(x['box'])) for x in r['selection']}
    fixed_sel_key = {(int(x['k']), int(x['seq']), tuple(x['box'])) for x in fixed_sel}
    r_fb_key = {(o['k'], o['pick'], tuple(o['roi']), o['text'], tuple(o['c'])) for o in r['fallback']}
    fixed_fb_key = {(int(o['k']), int(o['seq']), tuple(o['roi']), o['text'], tuple(o['c'])) for o in actual_fb}
    r = configs['R']
    r_first600_new = any(r['first_frame'].get(t, N) < 600 for t in r['new_books'])
    for name in ('R', 'X', 'Y'):
        gate = configs[name]
        gate['gates'] = dict(reference_counts=True, safety=(not gate['safety']['lost'] and not gate['safety']['new_unlisted']
                                  and not gate['safety']['wrong'] and not gate['safety']['pending']
                                  and not gate['safety']['unknown'] and not gate['safety']['label_errors']
                                  and gate['safety']['cap_ok'] and not gate['unresolved_eye_units']),
                             position=(gate['position']['pair_agree'] >= .995 and gate['position']['known_0372674']
                                       and gate['position']['labels'] == 12 and not gate['position']['cross_shelf']),
                             list_count=len(gate['books']) == gate['expected']['books'])
        if name == 'R':
            gate['gates'].update(fixed_obs=(r['observations_by_text'] == obs_json(fixed_obs)),
                                 fixed_selection=(r_sel == fixed_sel_key), fixed_fallback=(r_fb_key == fixed_fb_key),
                                 fixed_code_texts=(set(r['code_texts']) == e18_texts), fixed_first_frames=(r['first_frame'] == e18_first),
                                 fixed_motion=((REF / 'R' / 'motion.csv').read_bytes() == (FIXED / 'motion.csv').read_bytes()),
                                 fixed_locations=(set(r['location_books']) == fixed_loc and len(fixed_loc) == 283),
                                 first600_clean=not r_first600_new)
        else:
            first600_new_books = sorted(t for t in set(gate['books']) - set(r['books']) if gate['first_frame'].get(t, N) < 600)
            gate['first600_new_books'] = first600_new_books
            gate['first600_clean'] = not first600_new_books and not any(x[0] < 600 for x in gate['center_changes_vs_R'])
            gate['gates'].update(first600_clean=gate['first600_clean'], center_changes_expected=(len(gate['center_changes_vs_R']) == 16))

    loc_r = set(configs['R']['location_books'])
    for name in ('X', 'Y'):
        loc = set(configs[name]['location_books'])
        configs[name]['gates']['location_superset_and_gain'] = loc_r <= loc and len(loc - loc_r) >= 1
    # E19 R is a hard stop; only gated candidates proceed.
    configs['R']['proceed'] = all(configs['R']['gates'].values())
    candidates = [name for name in ('X', 'Y') if all(configs[name]['gates'].values())]
    candidate_summary = {}
    for name, rec in configs.items():
        candidate_summary[name] = dict(gates=rec['gates'], proceed=(rec['proceed'] if name == 'R' else name in candidates),
                                       requests=rec['requests'], fallback_outputs=rec['fallback_outputs'], observations=rec['observations'],
                                       books=len(rec['books']), location_books=len(rec['location_books']), new_books=rec['new_books'],
                                       location_gain_vs_R=(0 if name == 'R' else len(set(rec['location_books']) - loc_r)),
                                       center_changes=len(rec.get('center_changes_vs_R', [])),
                                       first600_new_books=rec.get('first600_new_books', []), safety=rec['safety'],
                                       unresolved_eye_units=rec['unresolved_eye_units'])
    gate = dict(status='ready' if configs['R']['proceed'] and candidates else 'hold',
                R_proceed=configs['R']['proceed'], candidates_proceed=candidates,
                plan_sha256=sha(PLAN), generator_sha256=sha(HERE / 'e19_reference.py'),
                source_hashes={str(p.relative_to(ROOT)): sha(p) for p in (PLAN, SRC4, SRC2, E14_EVIDENCE, E14_VERDICTS, E13_EVIDENCE,
                                  BASE / 'obs.json', BASE / 'codes.json', BASE / 'motion.csv', FIXED / 'obs.json', FIXED / 'codes.json',
                                  FIXED / 'fb_sel.jsonl', FIXED / 'fb_obs.jsonl', FIXED / 'motion.csv')},
                candidates=candidate_summary, special_original_frames=special)
    reference_hashes = {}
    for name, rec in configs.items():
        ref_path = REF / f'reference_{name}.json'
        compact = {k: v for k, v in rec.items() if k != 'observations_by_text'}
        write(ref_path, compact)
        reference_hashes[name] = dict(reference=sha(ref_path), observations=sha(REF / name / 'obs.json'), codes=sha(REF / name / 'codes.json'),
                                      motion=sha(REF / name / 'motion.csv'))
        proof = {k: v for k, v in rec['eye_verdicts'].items()}
        write(OUT / f'safety_verdicts_{name}.json', dict(config=name, arm=f'E19_{name}', verdicts=proof,
              code_set_sha256=hashlib.sha256('\n'.join(rec['code_texts']).encode()).hexdigest(),
              fallback_output_sha256=hashlib.sha256(json.dumps(rec['fallback'], sort_keys=True, separators=(',', ':')).encode()).hexdigest()))
    gate['reference_hashes'] = reference_hashes
    write(OUT / 'reference_gate.json', gate)
    print(json.dumps(dict(status=gate['status'], R_proceed=gate['R_proceed'], candidates_proceed=candidates,
                          counts={n: {k: configs[n][k] for k in ('requests', 'fallback_outputs', 'observations')} | {'books': len(configs[n]['books']), 'location_books': len(configs[n]['location_books'])} for n in configs},
                          center_changes={n: len(configs[n].get('center_changes_vs_R', [])) for n in ('X', 'Y')},
                          gates={n: configs[n]['gates'] for n in configs}), ensure_ascii=False, indent=2))
    if gate['status'] != 'ready':
        raise SystemExit('E19 reference/safety/position precheck did not permit measurement')


if __name__ == '__main__':
    main()
