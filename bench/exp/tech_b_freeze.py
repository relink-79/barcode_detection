#!/usr/bin/env python3
"""E14 14b-6 동결: 모듈 sha256과 고정값을 results/e14/freeze.json·freeze.md 에 적는다(계획서 14b 6번). 이 뒤 바꾸면 "사후 안"이다.
읽기만 하고 새로 재지 않는다. 입력: results/e14/board/{time_gate,gate_14b3,crop}.json, results/e13/crop.json(약한 라벨), results/e14/{identity_randf,randf_unit,randf_live_smoke}.md, 코드 파일들.
사용: venv-lab/bin/python exp/tech_b_freeze.py
"""
import hashlib
import importlib.metadata as md
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
E14 = ROOT / 'results/e14'
BD = E14 / 'board'
KS = (1, 2, 4)
TECH = ('T1', 'T2', 'T3', 'T4')

MODULES = {
    '데스크탑 모듈(보드로 복사, 고정값 동결)': ['exp/tech_common.py', 'exp/tech_t1_signal.py', 'exp/tech_t2_vote.py', 'exp/tech_t3_deblur.py', 'exp/zbar_reader.py', 'exp/test_tech.py', 'exp/tech_synth_check.py'],
    '보드 쪽 새 파일(14b)': ['exp/tech_b_lib.py', 'exp/tech_b_check.py', 'exp/tech_b_synth.py', 'exp/tech_b_time.py', 'exp/tech_b_crop.py', 'exp/tech_b_oth.py', 'exp/tech_step0.sh', 'run_queue_e14b.sh'],
    'nd.py·측정 틀': ['exp/nd.py', 'exp/expbench.py', 'exp/matrix.py', 'exp/e13_offline.py', 'exp/e13_identity.py', 'exp/e13_lru.py', 'exp/e13_motion.py', 'exp/e11_offline.py', 'exp/roi_sets.py', 'exp/recall.py'],
    'randf 확인(8-10·8-11절)': ['exp/e14_randf_unit.py', 'exp/e14_randf_live_check.py'],
    'E13 동결 파일': ['exp/gallo.py', 'exp/code128.py', 'exp/synth_gen.py'],
}
E13_FROZEN = {'exp/gallo.py': '29aa380f9f196df77e77d02d7dfe60b8c1cd412249d35a673cffcc0ee3c43d01', 'exp/code128.py': '25bc39c2718f50bb1a52120937268c7ece113b160a7d2811bca924e44a34b8f1',
              'exp/synth_gen.py': '3ca4180240f256a7369744746db819ac83258479a04f5ecfc06ce7b70ca3d8a8'}
ND_E14 = '26b68bfd65ae3097760c48cf2833666b868220f715079648158314c4f132f221'
ND_13E = '743c767e373719c0e4093d6eebafbf09536f25a7e24dfe4867b3caba9dbc356c'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def J(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def main():
    tg, gt, cj = J(BD / 'time_gate.json'), J(BD / 'gate_14b3.json'), J(BD / 'crop.json')
    e13c = J(ROOT / 'results/e13/crop.json')
    base = {(r['k'], r['di']): r for r in e13c['recs']}
    shas = {}
    for grp, fs in MODULES.items():
        for f in fs:
            shas[f] = sha(ROOT / f)
    for f, v in E13_FROZEN.items():
        assert shas[f] == v, f'{f}: E13 동결 파일이 바뀌었다 {shas[f]}'
    assert shas['exp/nd.py'] == ND_E14, f'nd.py sha256 이 기록값이 아니다: {shas["exp/nd.py"]}'
    assert tg['nd_sha256'] == ND_E14 and cj['nd_sha256'] == ND_E14, '시간·crop 실행의 nd.py sha 가 다르다'
    # 오수락 관문(원 출력) 대 시간 관문 -> 14c 후보(기법, k, 판정할 출력)
    fa = {t: dict(zip(KS, gt['summ'][t]['gate'])) for t in TECH}
    tok = {t: {k: bool(tg['gate'][t]['ok'][str(k)]) for k in KS} for t in TECH}
    # 14b-5 생략 규칙: 실패 crop 에서 받아들인 것(약한 라벨과 같음 + 확인 불가)이 하나도 없는 기법은 14c 안을 돌리지 않는다
    acc = {}
    for t in TECH:
        n = 0
        for m in cj['recs']:
            if m['kind'] != 'fail':
                continue
            tx = m['res'][t]['texts']
            if not tx:
                continue
            lab = base[(m['k'], m['di'])]['label']
            if lab is None or lab == tx[0]:
                n += 1
        acc[t] = n
    cand = []
    for t in TECH:
        for k in KS:
            if not tok[t][k] or acc[t] == 0:
                continue
            cand.append(dict(tech=t, k=k, output='raw' if fa[t][k] == '통과' else 'c', fa_gate=fa[t][k], dec_pred=tg['gate'][t]['pred'][str(k)]))
    ctrl = sorted({c['k'] for c in cand})
    ctrl_c = sorted({c['k'] for c in cand if c['output'] == 'c'})
    fixed = dict(
        time_gate=dict(alpha=tg['alpha'], F=tg['F'], F_raw=tg['F_raw'], t_zr_lru=tg['t_zr_lru'], t_zr_rand=tg['t_zr_rand'], tau1_g1=tg['tau1'],
                       t={t: tg['gate'][t]['t'] for t in tg['gate']}, pred={t: tg['gate'][t]['pred'] for t in tg['gate']}, ok={t: tg['gate'][t]['ok'] for t in tg['gate']},
                       g1_check=tg['g1chk'], zr_lru_check=tg['zrchk'], zr_rand_check=tg['zrrand']),
        false_accept_gate={t: dict(pos=gt['summ'][t]['pos'], neg_fa=gt['summ'][t]['fa'], bound_pos=gt['summ'][t]['up'], bound_neg=gt['summ'][t]['un'], expected_pos=gt['summ'][t]['ep'],
                                   expected_neg=gt['summ'][t]['en'], gate=gt['summ'][t]['gate']) for t in gt['summ']},
        crop_accepted_failed=acc,
        c14_candidates=cand, c14_controls_Zr_randf_k=ctrl, c14_controls_Zr_randf_k_c=ctrl_c,
        c_filter=dict(frames=15, px=25, motion='results/e13/motion_full.npz (14c 오프라인), 실시간은 set_motion'),
        randf=dict(definition='후보(테두리 제외, 원래 ROI 순서)에 default_rng([20261216, f]).permutation(len(후보)) 앞 k개', nd_sha256=ND_E14, nd_sha256_13e=ND_13E),
        e13_comparison_arm='Zrrand_2 (fbsel=rand, E13 코드; 14c 재측정은 참고 행, 14d 같은 날 E13 안도 fbsel=rand)',
        seeds=dict(synth_pos=20261216, synth_neg=20261217, repeat='SeedSequence([20261601, ti, i, j])', time_gate=20261218, crop=20261220, s_rand=20261216, randf_shuffle_unit=20261801),
    )
    ver = {}
    for p in ('zxing-cpp', 'opencv-python', 'numpy', 'pyzbar', 'scipy'):
        try:
            ver[p] = md.version(p)
        except Exception:
            ver[p] = '-'
    ver['python'] = sys.version.split()[0]
    ver['zbar_system'] = '0.23.93 (시스템 libzbar; 14b-1 에서 확인)'
    out = dict(date=time.strftime('%F %T'), nd_sha256=ND_E14, module_sha256=shas, versions=ver, fixed=fixed,
               checks=dict(identity_randf=(E14 / 'identity_randf.md').read_text(encoding='utf-8').count('기본값 동일성: 통과') == 1,
                           randf_unit=('fbsel=randf 단위 확인: 통과' in (E14 / 'randf_unit.md').read_text(encoding='utf-8')),
                           randf_live_smoke=('통과 (프레임 번호 체계가 같고' in (E14 / 'randf_live_smoke.md').read_text(encoding='utf-8')),
                           fbcheck_Zrrandf_2=('Zrrandf_2: 통과' in (ROOT / 'results/e13/fbcheck_13e_Zrrandf_2.md').read_text(encoding='utf-8'))))
    assert all(out['checks'].values()), out['checks']
    (E14 / 'freeze.json').write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding='utf-8')
    L = ['# E14 14b-6 동결 (' + out['date'] + ')', '',
         '이 기록 뒤에 아래 파일·고정값을 바꾸면 "사후 안"이다(바꾸면 이유와 시각을 적는다). 이 문서는 읽기만 해서 만들었고 새로 재지 않았다(`exp/tech_b_freeze.py`).', '',
         f'- `nd.py` sha256 `{ND_E14}` (E13 13e·13f 실시간은 `{ND_13E[:12]}…` 판으로 쟀다. 차이 = `fbsel=randf`만 더함; 기본값 동일성 `results/e14/identity_randf.md` 통과, 단위 `randf_unit.md` 통과, 오프라인 fbcheck 통과, 실시간 스모크 `randf_live_smoke.md` 100%).',
         '- 확인: ' + ', '.join(f'{k} {"통과" if v else "미통과"}' for k, v in out['checks'].items()),
         '- 판: ' + ', '.join(f'{k} {v}' for k, v in ver.items()) + ' (데스크탑: OpenCV 5.0.0, ZBar 휠 0.10)', '',
         '## 모듈 sha256', '']
    for grp, fs in MODULES.items():
        L += [f'### {grp}', '', '| 파일 | sha256 |', '|---|---|'] + [f'| `{f}` | `{shas[f]}` |' for f in fs] + ['']
    tgf = fixed['time_gate']
    L += ['## 고정값', '', '### 시간 관문 (14b-4, 단계 0 통과, 오염 0건)', '',
          f'- α = 4.7 / t_Zr(lru) = {tgf["alpha"]:.4f} (t_Zr(lru) = {tgf["t_zr_lru"]:.2f} ms), t_Zr(rand) = {tgf["t_zr_rand"]:.2f} ms, F = max(0, {tgf["F_raw"]:.2f}) = **{tgf["F"]:.2f} ms**(검산: 0~1 ms 근처 {"맞음" if -3 <= tgf["F_raw"] <= 3 else "어긋남"}).',
          '- 식: 더한 dec 예상 = F + α·k·t, 관문 25 ms 이하. t = max(S1 합성, S2 실제 실패 ROI, S3 Zrrand_2 선택 ROI 평균).', '',
          '| 기법 | t (ms) | k=1 | k=2 | k=4 | 통과한 k |', '|---|---|---|---|---|---|']
    for t in ('Zr', 'T0', 'T1', 'T2', 'T3', 'T4', 'T4o', 'G1'):
        g = tg['gate'][t]
        L.append(f'| {t} | {g["t"]:.2f} | ' + ' | '.join(f'{g["pred"][str(k)]:.1f} ({"통과" if g["ok"][str(k)] else "넘음"})' for k in KS) + ' | ' + str([k for k in KS if g['ok'][str(k)]]) + ' |')
    L += ['', f'- G1 검산(참고): F_lru 6.9 + α·k·t_G1(S4 평균 {tg["res"]["G1"]["S4"]["mean"]:.1f} ms) = k=1 {tg["g1chk"]["1"]:.1f}, k=2 {tg["g1chk"]["2"]:.1f} ms. E13 실측 G1lru_1 +28.4, G1lru_2 +34.2 ms. 식이 G1 을 크게 못 맞힌다(조기 거절 해독기의 한계; G1 절편은 Z·Zr 보다 약 15 ms 크다).', '',
          '### 오수락 관문 (14b-3, 원 출력)', '', '| 기법 | 양성 오독 | 음성 오수락 | 기대 오수락 양성 k=1/2/4 | 기대 오수락 음성 k=1/2/4 | k=1 | k=2 | k=4 |', '|---|---|---|---|---|---|---|---|']
    for t in ('T0', 'T1', 'T2', 'T3', 'T4', 'Zr'):
        s = gt['summ'][t]
        L.append(f'| {t} | {s["pos"].get("mis", 0)} | {s["fa"]} | ' + ' / '.join(f'{x:.2f}' for x in s['ep']) + ' | ' + ' / '.join(f'{x:.2f}' for x in s['en']) + ' | ' + ' | '.join(s['gate']) + ' |')
    L += ['', '### crop 단위 14c 생략 규칙 (실패 crop 6,444개 중 약한 라벨 "같음" + "확인 불가")', '', '| 기법 | 받아들인 실패 crop | 14c |', '|---|---|---|'] + [f'| {t} | {acc[t]} | {"진행" if acc[t] else "생략(실패 crop 정독 0)"} |' for t in TECH]
    L += ['', '### 14c 안 (시간 관문을 지난 k, 오수락 관문 판정에 따라 원 출력 또는 ·c)', '', '| 기법 | k | 판정할 출력 | 오수락 관문(원 출력) | 예상 더한 dec (ms) |', '|---|---|---|---|---|']
    L += [f'| {c["tech"]} | {c["k"]} | {"원 출력" if c["output"] == "raw" else "·c (2프레임 합의)"} | {c["fa_gate"]} | {c["dec_pred"]:.1f} |' for c in cand]
    L += ['', f'- 대조군 Zr·randf·k: k = {ctrl} (기법이 도는 k마다 같은 세션에서). ·c 후보가 있는 k = {ctrl_c} 에서는 Zr·randf·k·c 도 함께 적고 그것과 비교한다.',
          f'- ·c: 같은 문자열, 같은 자리(누적 움직임으로 옮긴 중심 거리 ≤ {fixed["c_filter"]["px"]} px), ±{fixed["c_filter"]["frames"]} 프레임 안 2프레임. 14c 는 `motion_full.npz` 를 쓴다. ·c 에는 합성 오수락 값이 없다(안전 확인은 영상의 (나)·(나2)뿐).',
          '- randf: ' + fixed['randf']['definition'] + '. E13 비교 안 Zrrand_2(`fbsel=rand`) 재측정은 참고 행이고, 14d 로 가는 기준은 같은 세션 Zr·randf·k 대비 위치 확인된 새 책 +2권 이상(또는 같은 책 집합을 더 작은 dec 로)이다(8-11절).',
          '- 참고 행(14c 안 아님): T0, T4o. 14c 순서·기준선·관문은 계획서 14c.', '']
    (E14 / 'freeze.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
