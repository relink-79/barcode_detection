"""E1 재생: dump_cache.py 가 만든 캐시 위에서 해독 정책을 결정론적으로 재생·비교한다 (새 해독·새 검출 없음, 영상은 추적기 B 와 이동량 비용 측정에만 다시 읽는다).

정책 = "프레임마다 어떤 박스를 어떤 변형으로 해독할지" 결정 규칙. 결과(읽힌 코드)·변형별 시간은 캐시에서 가져온다.
  A    전부 해독, 7변형 (상한·기준선)            A3 전부 해독, 3변형 (color,gray_4x,clahe_4x)       A1 전부 해독, clahe_4x 만
  B    Track-ID 캐시: tracker.py(LK+IoU 헝가리안) 로 박스에 ID 를 붙이고, 코드를 읽은 트랙은 건너뜀 (기존 --track --dedup cache 와 같은 규칙)
  C*   Spatial SlotMap: 전역 이동량으로 보정한 world-x 에서 박스를 슬롯에 대응, 확정된 슬롯은 건너뜀 (C1/C2/C3 = 확정 표 수 1/2/3, 허용 범위 전역 0.35*159px)
  C2L  C2 + 국소 허용 범위(이웃 슬롯 간격의 0.4배, 하한 25px)
  D    C2L + 적응형 해독: 미확정 슬롯은 3변형, 실패 3회째부터 7변형         D1 같은데 1단계가 clahe_4x      DV D + 확정 슬롯 10회째마다 clahe_4x 재확인

모드: offline = 모든 프레임을 처리(버림 없음, 같은 입력 비교) / realtime = 30fps 입력에서 처리 시간만큼 프레임을 버리는 시뮬레이션
  (프레임당 시간 = YOLO 평균 + 기타 오버헤드 + 정책 오버헤드 + 해당 작업의 캐시 측정 시간. 상수는 기존 실시간 실행 frames.csv 에서 가져온다.)
  realtime 모의의 world-x 는 기본(--motion pair)으로 실제 처리한 프레임 쌍 사이에서 phase correlation 을 직접 계산해 누적한다. --motion all 은 버려진 프레임을 포함한 전 프레임 누적 cum[k](낙관적).
  SlotMap 공통 규칙(E1 에서 실패 원인을 보고 추가): 서가 라벨 코드로는 슬롯을 확정하지 않음(--label-skip 로 해제), 슬롯 수명 --ttl 150 프레임
  (카메라가 다른 서가에서 같은 world-x 를 다시 지나갈 때의 충돌 방지). v1 결과 = 두 규칙 없음 + --motion all, v2 = + pair·라벨 규칙, v3 = + TTL.

잘못된 건너뜀 = 건너뛴 박스의 'own 코드'(zxing 중심이 박스 안, 캐시의 7변형 전체 기준)가 확정 코드와 다름. own 코드가 없으면 판정불가(unjudged).
--analysis 는 E1a: 같은 책의 world-x 편차 꼬리와 이웃 책 간격 분포(허용 범위 대비 혼동 위험).

사용: venv-lab/bin/python exp/replay_policies.py [--mode offline|realtime|both] [--policies A,B,...] [--analysis] [--out FILE.json]
"""
import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from decoders import ALL  # noqa: E402
from tracker import Tracker  # noqa: E402

BENCH = Path(__file__).resolve().parent.parent
VIDEO = '/home/jetson/cho/barcode-reader/video/camera-20261126-204150-617198.avi'
CACHE = BENCH / 'results/slot_cache/camera-20261126-204150-617198'
RT_RUN = BENCH / 'results/exp_video/video_trt_fp16/rep1-20261204-115824'
SHELF = re.compile(r'[0-9]+F(?:-[A-Z0-9]+){2,}', re.I)
SUB3 = ('color', 'gray_4x', 'clahe_4x')
PITCH = 159.0                 # 인접 도서 world-x 간격 중앙값(px). 전역 허용 범위 = 0.35 * PITCH
OWN_TOL = 5                   # zxing 폴리곤 중심이 YOLO 박스 안(±5px)이면 그 박스의 own 코드
EDGE = 10                     # 박스가 프레임 가장자리 10px 안에 닿으면 슬롯 생성·확정에서 제외
FPS = 30.0

ap = argparse.ArgumentParser()
ap.add_argument('--mode', default='both', choices=['offline', 'realtime', 'both'])
ap.add_argument('--policies', default='A,A3,A1,B,C1,C2,C3,C2L,D,D1,DV')
ap.add_argument('--cache', default=str(CACHE))
ap.add_argument('--analysis', action='store_true')
ap.add_argument('--out', default='')
ap.add_argument('--motion', default='pair', choices=['all', 'pair'], help='realtime 모드의 world-x: pair=실제 처리한 프레임 쌍 사이에서 직접 추정해 누적(현실적), all=버려진 프레임 포함 전 프레임 누적 cum[k](낙관적)')
ap.add_argument('--ttl', type=int, default=150, help='슬롯 수명(처리 프레임 기준 k 차이): 이 프레임 수 넘게 관측되지 않은 슬롯은 대응 후보에서 제외(카메라가 같은 world-x 를 다른 서가에서 다시 지나가는 경우의 충돌 방지). 0=무제한')
ap.add_argument('--label-skip', action='store_true', help='서가 라벨 슬롯도 확정·건너뜀 허용(기본은 금지: 라벨은 책 바코드와 world-x 가 겹침)')
ap.add_argument('--show-wrong', type=int, default=0, help='정책별 잘못된 건너뜀 예시 N건 출력')
args = ap.parse_args()


# ------------------------------------------------------------------ 캐시 로드
def load(cache):
    F, cum = [], [0.0]
    for line in open(Path(cache) / 'frames.jsonl'):
        r = json.loads(line)
        k = r['k']
        cum.append(cum[-1] + r['dx']) if k > 0 else None
        boxes = []
        for b in r['boxes']:
            x1, y1, x2, y2 = b['b']
            e = dict(b=b['b'], cx=(x1 + x2) / 2, edge=x1 < EDGE or x2 > 1920 - EDGE, ok='v' in b)
            if e['ok']:
                e['prep'] = b['prep_ms']
                e['ms'] = {v: b['v'][v]['ms'] for v in ALL}
                e['texts'], e['own'] = {}, {}
                for v in ALL:
                    res = b['v'][v]['r']
                    e['texts'][v] = {t for t, _, _ in res}
                    own = set()
                    for t, _, p in res:
                        px, py = sum(p[0::2]) / 4, sum(p[1::2]) / 4
                        if x1 - OWN_TOL <= px <= x2 + OWN_TOL and y1 - OWN_TOL <= py <= y2 + OWN_TOL:
                            own.add(t)
                    e['own'][v] = own
                e['own7'] = set().union(*e['own'].values())
            boxes.append(e)
        F.append(dict(k=k, boxes=boxes))
    return F, np.array(cum)


F, CUM = load(args.cache)
N = len(F)
gt = set(json.load(open(BENCH / 'exp/gt_books.json'))['gt'])
fr_rt = list(csv.DictReader(open(RT_RUN / 'frames.csv')))
YOLO_MS = float(np.mean([float(r['pre']) + float(r['inf']) + float(r['post']) + float(r['d2h']) for r in fr_rt]))
OVER_MS = float(np.mean([float(r['total']) - (float(r['pre']) + float(r['inf']) + float(r['post']) + float(r['d2h'])) - float(r['decode']) for r in fr_rt]))


def measure_motion_ms(n=120):
    """전역 이동량 추정(480x270 gray + phaseCorrelate) 실제 비용을 이 장비에서 측정."""
    cap = cv2.VideoCapture(VIDEO)
    win, prev, ts = None, None, []
    for _ in range(n):
        ok, f = cap.read()
        if not ok:
            break
        t = time.perf_counter()
        g = cv2.cvtColor(cv2.resize(f, (480, 270), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
        if win is None:
            win = cv2.createHanningWindow(g.shape[::-1], cv2.CV_32F)
        if prev is not None:
            cv2.phaseCorrelate(prev, g, win)
            ts.append((time.perf_counter() - t) * 1000)
        prev = g
    return float(np.mean(ts[10:]))


class Frames:
    """영상을 순서대로 읽는다(추적기 정책 B 용). 건너뛴 프레임은 grab 만."""
    def __init__(self):
        self.cap, self.pos = cv2.VideoCapture(VIDEO), 0

    def get(self, k):
        while self.pos < k:
            self.cap.grab(); self.pos += 1
        ok, f = self.cap.read(); self.pos += 1
        return f


# ------------------------------------------------------------------ 정책
class Job:
    __slots__ = ('i', 'variants', 'slot', 'kind', 'w', 'track')

    def __init__(self, i, variants, slot=None, kind='decode', w=0.0, track=None):
        self.i, self.variants, self.slot, self.kind, self.w, self.track = i, tuple(variants), slot, kind, w, track


class Slot:
    __slots__ = ('obs', 'votes', 'attempts', 'conf', 'state', 'since_verify')

    def __init__(self):
        self.obs, self.votes, self.attempts, self.conf, self.state, self.since_verify = [], {}, 0, None, 'unknown', 0


class SlotPolicy:
    needs_frames = False

    def __init__(self, skip=True, need=2, gate='global', tier1=ALL, escalate=None, verify=0, verify_variant='clahe_4x'):
        self.skip, self.need, self.gate, self.tier1, self.escalate, self.verify, self.vv = skip, need, gate, tuple(tier1), escalate, verify, verify_variant
        self.uses_motion = skip or escalate is not None
        self.slots, self.P, self.n = [], np.zeros(4096), 0
        self.L = np.full(4096, -10**9)   # 슬롯별 마지막 관측 프레임
        self.extra_ms = 0.0
        self.stats = dict(skipped=0, right=0, wrong=0, unjudged=0, verify=0, wrong_ex=[], skipped_codes=set(), wrong_codes=set())

    # -- 슬롯 대응
    def _gate(self, s_idx, elig):
        G = 0.35 * PITCH
        if self.gate == 'global' or self.n < 2:
            return G
        d = np.abs(self.P[:self.n] - self.P[s_idx]); d[s_idx] = np.inf; d[~elig] = np.inf
        return min(G, max(25.0, 0.4 * float(d.min())))

    def _match(self, w, used, k):
        if self.n:
            elig = (k - self.L[:self.n]) <= args.ttl if args.ttl else np.ones(self.n, bool)
            d = np.abs(self.P[:self.n] - w); d[~elig] = np.inf
            for s_idx in np.argsort(d)[:3]:
                if int(s_idx) not in used and d[s_idx] < self._gate(int(s_idx), elig):
                    return int(s_idx)
        return None

    def _new(self, w, k):
        s = Slot(); self.slots.append(s); self.P[self.n] = w; self.L[self.n] = k; self.n += 1
        return self.n - 1

    def plan(self, k, n, boxes, frame, cumk):
        jobs, used = [], set()
        for i, b in enumerate(boxes):
            if not b['ok']:
                continue
            if not self.uses_motion or b['edge']:
                jobs.append(Job(i, self.tier1)); continue
            w = b['cx'] - cumk
            s_idx = self._match(w, used, k)
            if s_idx is None:
                s_idx = self._new(w, k)
            used.add(s_idx)
            s = self.slots[s_idx]
            if self.skip and s.state == 'confirmed':
                if self.verify and s.since_verify >= self.verify:
                    jobs.append(Job(i, (self.vv,), s_idx, 'verify', w)); s.since_verify = 0; self.stats['verify'] += 1
                    continue
                s.since_verify += 1
                st = self.stats
                st['skipped'] += 1; st['skipped_codes'] |= b['own7']
                if not b['own7']:
                    st['unjudged'] += 1
                elif s.conf in b['own7']:
                    st['right'] += 1
                else:
                    st['wrong'] += 1; st['wrong_codes'] |= b['texts_all'] if 'texts_all' in b else set().union(*b['texts'].values())
                    st['wrong_ex'].append((k, s.conf, sorted(b['own7']), round(w)))
                s.obs.append(w); self.P[s_idx] = float(np.median(s.obs[-15:])); self.L[s_idx] = k
                continue
            tier = ALL if (self.escalate is not None and s.attempts >= self.escalate) else self.tier1
            jobs.append(Job(i, tier, s_idx, 'decode', w))
        return jobs

    def observe(self, k, boxes, jobs, res):
        for j, r in zip(jobs, res):
            if j.slot is None:
                continue
            s = self.slots[j.slot]
            own = r['own']
            s.obs.append(j.w); self.P[j.slot] = float(np.median(s.obs[-15:])); self.L[j.slot] = k
            if len(own) == 1:
                c = next(iter(own)); s.votes[c] = s.votes.get(c, 0) + 1
            elif j.kind == 'decode':
                s.attempts += 1
            top = sorted(s.votes.items(), key=lambda x: -x[1])
            if top and top[0][1] >= self.need and (len(top) == 1 or top[0][1] >= 2 * top[1][1]) and (args.label_skip or not SHELF.fullmatch(top[0][0])):
                s.state, s.conf = 'confirmed', top[0][0]
            elif len(top) > 1:
                s.state, s.conf = 'conflict', None
            else:
                s.state, s.conf = ('candidate' if top else 'unknown'), None

    def summary(self):
        st = [s.state for s in self.slots]
        return dict(slots=len(st), slots_confirmed=st.count('confirmed'), slots_conflict=st.count('conflict'))


class TrackDedup:
    """기존 expbench --track --dedup cache 와 같은 규칙(tracker.py 그대로, interval 1)."""
    needs_frames, uses_motion = True, False

    def __init__(self):
        self.tr = Tracker(W=1920, H=1080)
        self.extra_ms = 0.0
        self.stats = dict(skipped=0, right=0, wrong=0, unjudged=0, verify=0, wrong_ex=[], skipped_codes=set(), wrong_codes=set())

    def plan(self, k, n, boxes, frame, cumk):
        t0 = time.perf_counter()
        self.tr.propagate(frame)
        dets = [(*b['b'], 1.0) for b in boxes]
        self.tr.update(dets, n)
        self.extra_ms = (time.perf_counter() - t0) * 1000
        idx = {tuple(d[:4]): i for i, d in enumerate(dets)}
        jobs = []
        for t in self.tr.tracks:
            if t.misses:
                continue
            i = idx.get(tuple(t.box))
            if i is None or not boxes[i]['ok']:
                continue
            if t.decoded:
                b, st = boxes[i], self.stats
                st['skipped'] += 1; st['skipped_codes'] |= b['own7']
                if not b['own7']:
                    st['unjudged'] += 1
                elif b['own7'] & {x for x in t.decoded}:
                    st['right'] += 1
                else:
                    st['wrong'] += 1; st['wrong_codes'] |= set().union(*b['texts'].values())
                    st['wrong_ex'].append((k, sorted(t.decoded), sorted(b['own7']), t.id))
                continue
            jobs.append(Job(i, ALL, track=t))
        return jobs

    def observe(self, k, boxes, jobs, res):
        for j, r in zip(jobs, res):
            for c in r['codes']:
                j.track.decoded.setdefault(c, k)

    def summary(self):
        return dict(tracks_created=self.tr.created)


POLICIES = {
    'A': lambda: SlotPolicy(skip=False, tier1=ALL),
    'A3': lambda: SlotPolicy(skip=False, tier1=SUB3),
    'A1': lambda: SlotPolicy(skip=False, tier1=('clahe_4x',)),
    'B': lambda: TrackDedup(),
    'C1': lambda: SlotPolicy(need=1),
    'C2': lambda: SlotPolicy(need=2),
    'C3': lambda: SlotPolicy(need=3),
    'C2L': lambda: SlotPolicy(need=2, gate='local'),
    'D': lambda: SlotPolicy(need=2, gate='local', tier1=SUB3, escalate=3),
    'D1': lambda: SlotPolicy(need=2, gate='local', tier1=('clahe_4x',), escalate=3),
    'DV': lambda: SlotPolicy(need=2, gate='local', tier1=SUB3, escalate=3, verify=10),
}


# ------------------------------------------------------------------ 엔진
def run(name, realtime, motion_ms):
    pol = POLICIES[name]()
    need_pair = realtime and pol.uses_motion and args.motion == 'pair'
    frames = Frames() if (pol.needs_frames or need_pair) else None
    prev_g, win, cum_pair, cum_err = None, None, 0.0, []
    decoded, first = set(), {}
    cost_list, boxes_per_frame = [], []
    jobs_n = vruns = 0
    dec_ms = 0.0
    t, last = 0.0, -1
    while True:
        k = max(last + 1, int(t * FPS + 1e-9)) if realtime else last + 1
        if k >= N:
            break
        if realtime:
            t = max(t, k / FPS)
        boxes = F[k]['boxes']
        frame = frames.get(k) if frames else None
        cumk = CUM[k]
        if need_pair:
            g = cv2.cvtColor(cv2.resize(frame, (480, 270), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
            if win is None:
                win = cv2.createHanningWindow(g.shape[::-1], cv2.CV_32F)
            if prev_g is not None:
                (dx, _), _ = cv2.phaseCorrelate(prev_g, g, win)
                cum_pair += dx * 4
            prev_g, cumk = g, cum_pair
            cum_err.append(abs(cum_pair - CUM[k]))
        jobs = pol.plan(k, len(cost_list), boxes, frame, cumk)
        cost = YOLO_MS + OVER_MS + (motion_ms if pol.uses_motion else 0.0) + pol.extra_ms
        res = []
        for j in jobs:
            b = boxes[j.i]
            codes = set().union(*(b['texts'][v] for v in j.variants))
            own = set().union(*(b['own'][v] for v in j.variants))
            res.append(dict(codes=codes, own=own))
            c = sum(b['ms'][v] for v in j.variants) + (b['prep'] if any('4x' in v for v in j.variants) else 0.0)
            cost += c; dec_ms += c; vruns += len(j.variants)
            for x in codes:
                if x not in first:
                    first[x] = k
            decoded |= codes
        jobs_n += len(jobs)
        pol.observe(k, boxes, jobs, res)
        cost_list.append(cost); boxes_per_frame.append(len(boxes))
        if realtime:
            t += cost / 1000
        last = k
    books = {c for c in decoded if not SHELF.fullmatch(c)}
    cl = np.array(cost_list); bp = np.array(boxes_per_frame)
    row = dict(policy=name, frames=len(cl), jobs=jobs_n, var_runs=vruns, decode_s=round(dec_ms / 1000, 1), ms_mean=round(float(cl.mean()), 1),
               ms_p95=round(float(np.percentile(cl, 95)), 1), ms_p95_boxed=round(float(np.percentile(cl[bp > 0], 95)), 1) if (bp > 0).any() else None,
               cap_fps=round(1000 / float(cl.mean()), 1), gt=len(books & gt), extra=len(books - gt), books=books,
               skipped=pol.stats['skipped'], right=pol.stats['right'], wrong=pol.stats['wrong'], unjudged=pol.stats['unjudged'], verify=pol.stats['verify'])
    row['wrong_codes'] = pol.stats['wrong_codes']
    if cum_err:
        row['cum_err_mean'], row['cum_err_max'] = round(float(np.mean(cum_err)), 1), round(float(np.max(cum_err)), 1)
    row.update(pol.summary())
    row['wrong_ex'] = pol.stats['wrong_ex']
    return row


def table(rows, ceiling, title):
    print(f'\n=== {title} ===')
    print(f'{"pol":4} {"frames":>6} {"jobs":>6} {"var":>6} {"dec_s":>6} {"ms/f":>6} {"p95":>6} {"cap":>5} | {"GT":>3} {"lost":>4} {"+":>3} | {"skip":>5} {"right":>5} {"WRONG":>5} {"unj":>4} {"ver":>4} | slots conf cflt')
    for r in rows:
        lost = len((ceiling & gt) - r['books'])
        wl = len((r['wrong_codes'] & gt) - r['books'])
        print(f'{r["policy"]:4} {r["frames"]:6d} {r["jobs"]:6d} {r["var_runs"]:6d} {r["decode_s"]:6.1f} {r["ms_mean"]:6.1f} {r["ms_p95"]:6.1f} {r["cap_fps"]:5.1f} | {r["gt"]:3d} {lost:4d} {r["extra"]:3d} | '
              f'{r["skipped"]:5d} {r["right"]:5d} {r["wrong"]:5d} {r["unjudged"]:4d} {r["verify"]:4d} | {r.get("slots", "-"):>5} {r.get("slots_confirmed", "-"):>4} {r.get("slots_conflict", "-"):>4}'
              + (f'   (wrong-skip books lost: {wl})' if r['wrong'] else ''))
        if args.show_wrong:
            for e in r['wrong_ex'][:args.show_wrong]:
                print('      wrong skip:', e)


# ------------------------------------------------------------------ E1a: 위치 오탐 분석
def analysis():
    from openpyxl import load_workbook
    cat = {str(r[1]).strip(): (r[2], r[8]) for r in load_workbook(BENCH.parent / 'barcode-reader/csv/4층 책 리스트.xlsx', read_only=True, data_only=True).worksheets[0].iter_rows(min_row=2, values_only=True) if r[1]}
    obs = {}
    for fr in F:
        k = fr['k']
        for b in fr['boxes']:
            if not b['ok'] or b['edge'] or len(b['own7']) != 1:
                continue
            c = next(iter(b['own7']))
            if not SHELF.fullmatch(c):
                obs.setdefault(c, []).append(b['cx'] - CUM[k])
    dev = np.concatenate([np.abs(np.array(v) - np.median(v)) for v in obs.values() if len(v) >= 2])
    ptp = np.array([np.ptp(v) for v in obs.values() if len(v) >= 2])
    G = 0.35 * PITCH
    print(f'\n=== E1a: world-x 편차 (책 {len(obs)}권, 관측 {sum(len(v) for v in obs.values())}건; 박스 중심, 가장자리·다중코드 박스 제외) ===')
    print('중앙값 대비 편차 px: p50 %.1f p90 %.1f p99 %.1f p99.9 %.1f max %.1f | 책별 최대-최소 p50 %.1f p90 %.1f max %.1f' % (
        *np.percentile(dev, [50, 90, 99, 99.9]), dev.max(), *np.percentile(ptp, [50, 90]), ptp.max()))
    print(f'전역 허용 범위 {G:.1f}px 를 넘는 편차: {int((dev > G).sum())}건 ({(dev > G).mean() * 100:.2f}%) | 책별 최대-최소가 허용 범위 초과: {int((ptp > G).sum())}권')
    med = sorted((float(np.median(v)), c) for c, v in obs.items())
    gaps = np.diff([m for m, _ in med])
    print('이웃 책 world-x 간격 px: min %.1f p1 %.1f p5 %.1f p50 %.1f' % (gaps.min(), *np.percentile(gaps, [1, 5, 50])))
    for lab, thr in (('< 전역 허용 범위', G), ('< 허용 범위의 절반', G / 2), ('< 2 x p99 편차', 2 * np.percentile(dev, 99))):
        print(f'   간격 {lab} ({thr:.1f}px): {int((gaps < thr).sum())}쌍 → 이 쌍은 한 슬롯으로 합쳐질 수 있음')
    print('가장 가까운 이웃 쌍 10개 (world-x 간격, 두 책, 청구기호):')
    for g, j in sorted(zip(gaps, range(len(gaps))))[:10]:
        a, b = med[j][1], med[j + 1][1]
        print(f'   {g:6.1f}px  {a} [{cat.get(a, ("?", "?"))[1]}]  ~  {b} [{cat.get(b, ("?", "?"))[1]}]')


# ------------------------------------------------------------------ 실행
if __name__ == '__main__':
    names = args.policies.split(',')
    print(f'cache {args.cache}: {N} frames, {sum(len(f["boxes"]) for f in F)} boxes | YOLO {YOLO_MS:.1f} ms + overhead {OVER_MS:.2f} ms per frame (기존 실시간 실행 frames.csv) | GT {len(gt)}')
    motion_ms = measure_motion_ms()
    print(f'전역 이동량 추정 비용(이 장비 측정): {motion_ms:.2f} ms/frame')
    out = {}
    base = None
    for mode in (['offline', 'realtime'] if args.mode == 'both' else [args.mode]):
        rows = []
        for nme in names:
            r = run(nme, mode == 'realtime', motion_ms)
            rows.append(r)
            if nme == 'A' and mode == 'offline':
                base = r['books']
        if base is None:
            base = run('A', False, motion_ms)['books']
        table(rows, base, f'{mode}' + (f' (처리 프레임 수가 실측과 같은지 확인: 기존 실행 {len(fr_rt)}프레임, GT 284)' if mode == 'realtime' else ' (모든 프레임 처리)'))
        out[mode] = [{k: (sorted(v) if isinstance(v, set) else v) for k, v in r.items() if k not in ('books', 'wrong_codes')} for r in rows]
    if args.analysis:
        analysis()
    if args.out:
        Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str))
        print('saved', args.out)
