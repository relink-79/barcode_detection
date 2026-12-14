"""E8 라이브 판정 모듈: 주행 중에 들어오는 바코드 관측으로 서가 배정·분류·오배가(LIS) 판정을 하고, 짧은 이벤트(JSON 한 줄 = UDP 데이터그램 하나)로 내보낸다.
계획서 plans/E8_live_judge_20261213.md 6-1, 6-2. 규칙은 E4/E7 의 사후 계산(shelf_assign.py)과 같다. 새로 정한 파라미터는 없다.

사후 계산과 같게 맞춘 것
  - ckey, lis_keep       shelf_assign.py 에서 그대로 복사 (8a 회귀 R2: 목록 전체 행에서 order_eval.py·shelf_assign.py 의 ckey 와 같은 값)
  - 서가 배정            label_before/locate 규칙(tau 60), 라벨은 시간(중앙값 k) 순, '책보다 앞선 마지막 라벨'
  - world-x              cx - cum[k]. 입력 정의를 obs.json·motion.csv 와 맞추려고 cx 는 0.1, cum 은 0.001, world-x 는 0.01 로 반올림(사후 계산 입력과 같은 값)
  - 코드별 값            지금까지 관측의 중앙값(k, world-x)
  - 분류·순서·LIS        정위치 / 타서가 / 미등록. 순서와 LIS 는 그 서가에 실제로 꽂힌 목록 책(정위치 + 타서가) 전부, 진행 방향 부호는 +1 로 고정(사후 계산은 연번 일치로 자동 판별하지만 이 영상은 부호 반전이 필요 없다)

이벤트 (ev): label, book, cand, close, hb, end  (계획서 6-2). 마감(close)은 '다음 라벨의 첫 관측 k + 60프레임'이 지난 뒤 tick(k) 에서 한다(마지막 서가는 finish()).
  close 는 order(world-x 순 코드 전부), cands, cross(타서가), unlisted(미등록), missing(미확인)을 담는다. 1 KB 를 넘으면 필드별로 나눠 seq/of 를 붙인다(받는 쪽이 이어 붙임).

사용: LiveJudge(cat, cum_of, sink=None)  cum_of(k) → 누적 이동량.  feed(k, text, cx) → tick(k) → ... → finish(k).
      sink(bytes) 가 있으면 데이터그램마다 부른다. 모든 이벤트는 .lines(JSON 문자열 목록)에도 쌓인다.
"""
import bisect
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
XLSX = HERE.parent.parent / 'barcode-reader' / 'csv' / '4층 책 리스트.xlsx'
SHELF = re.compile(r'[0-9]+F(?:-[A-Z0-9]+){2,}', re.I)
BOOK = re.compile(r'\d{7}')
CONS = 'ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ'
CLOSE_FIELDS = ('order', 'cands', 'cross', 'unlisted', 'missing')


def ckey(call):  # shelf_assign.py 에서 그대로 복사 (그 파일은 order_eval.py 에서 복사함)
    t = call.split()
    cls = float(re.match(r'[\d.]+', t[0]).group()) if t and re.match(r'[\d.]+', t[0]) else 1e9
    rest = ' '.join(t[1:])
    m = re.match(r'([^\d\s])(\d+)([^\s\d]*)(\d*)', rest)
    letter = CONS.find(m.group(1)) if m and m.group(1) in CONS else (100 + ord(m.group(1)[0]) if m else 999)
    num = float('0.' + m.group(2)) if m else 0
    v, c, yr = re.search(r'v\.\s*(\d+)(?:-(\d+))?', rest), re.search(r'c\.\s*(\d+)', rest), re.search(r'\b(1[89]\d\d|20\d\d)\b', rest)
    return (cls, letter, num, m.group(3) if m else '', int(m.group(4)) if m and m.group(4) else 0, int(yr.group(1)) if yr else 0,
            int(v.group(1)) if v else 0, int(v.group(2) or 0) if v else 0, int(c.group(1)) if c else 1)


def lis_keep(seq):  # shelf_assign.py 에서 그대로 복사
    tails, tidx, prev = [], [], [-1] * len(seq)
    for i, v in enumerate(seq):
        j = bisect.bisect_left(tails, v)
        if j == len(tails):
            tails.append(v); tidx.append(i)
        else:
            tails[j] = v; tidx[j] = i
        prev[i] = tidx[j - 1] if j else -1
    keep, i = set(), tidx[-1] if tidx else -1
    while i >= 0:
        keep.add(i); i = prev[i]
    return keep


def load_catalog(xlsx=XLSX):
    """목록 엑셀 → {등록번호: dict(seq, shelf(대문자), call, ck)}. ck 는 청구기호 키를 미리 계산해 둔 것(판정 중에는 정규식을 안 돈다)."""
    from openpyxl import load_workbook
    cat = {}
    for r in load_workbook(xlsx, read_only=True, data_only=True).worksheets[0].iter_rows(min_row=2, values_only=True):
        if r[1]:
            call = str(r[8] or '')
            cat[str(r[1]).strip()] = dict(seq=r[0], shelf=str(r[2]).strip().upper(), call=call, ck=ckey(call))
    return cat


def _med(s):  # statistics.median 과 같은 값(정렬된 리스트)
    n, i = len(s), len(s) // 2
    return s[i] if n % 2 else (s[i - 1] + s[i]) / 2


def _dumps(ev):
    return json.dumps(ev, ensure_ascii=False, separators=(',', ':'))


class LiveJudge:
    def __init__(self, cat, cum_of, sink=None, tau=60, close_margin=60, fps=30, sign=1, max_dgram=1000, chunk=50):
        self.cat, self.cum_of, self.sink = cat, cum_of, sink
        self.tau, self.close_margin, self.fps, self.sign, self.max_dgram, self.chunk = tau, close_margin, fps, sign, max_dgram, chunk
        self.by_shelf = {}                       # 목록 서가 → [등록번호] (미확인 계산용)
        for c, m in cat.items():
            self.by_shelf.setdefault(m['shelf'], []).append(c)
        self.kind, self.obs, self.med = {}, {}, {}   # 텍스트 → 'L'|'B'|'' / [정렬된 k, 정렬된 world-x] / (k 중앙값, world-x 중앙값)
        self.first_k = {}                        # 라벨 텍스트 → 첫 관측 k
        self.lab_order = []                      # [(첫 관측 k, 라벨 텍스트)] 마감 순서
        self.lab_sorted = []                     # [(k 중앙값, world-x 중앙값, 라벨 코드(대문자))] 사후 계산의 labels 와 같은 정렬
        self.books = {}                          # 본 책 코드(7자리), 처음 본 순서
        self.members, self.cur_cand = {}, {}     # 서가 → 잠정 소속 목록 책 집합 / 잠정 후보 집합
        self.closed = {}                         # 서가 → 마감 결과
        self.next_close, self.k_now, self.last_hb = 0, -1, -10 ** 9
        self.lines = []
        self.stats = dict(events=0, bytes=0, max_bytes=0, by_ev={}, late_obs=0, late_new_books=0, cand_on=0, cand_off=0, split_close=0)

    # ---------------- 출력
    def _emit(self, ev):
        line = _dumps(ev)
        data = line.encode()
        s = self.stats
        s['events'] += 1
        s['bytes'] += len(data)
        s['max_bytes'] = max(s['max_bytes'], len(data))
        s['by_ev'][ev['ev']] = s['by_ev'].get(ev['ev'], 0) + 1
        self.lines.append(line)
        if self.sink is not None:
            self.sink(data)

    def _emit_close(self, k, shelf, res):
        ev = dict(ev='close', k=k, shelf=shelf, **{f: res[f] for f in CLOSE_FIELDS})
        if len(_dumps(ev).encode()) <= self.max_dgram:
            self._emit(ev)
            return
        parts = [(f, res[f][i:i + self.chunk]) for f in CLOSE_FIELDS for i in range(0, len(res[f]), self.chunk)]
        self.stats['split_close'] += 1
        for n, (f, lst) in enumerate(parts):
            self._emit(dict(ev='close', k=k, shelf=shelf, seq=n, of=len(parts), **{f: lst}))

    # ---------------- 입력
    def feed(self, k, text, cx):
        kind = self.kind.get(text)
        if kind is None:
            kind = self.kind[text] = 'L' if SHELF.fullmatch(text) else 'B' if BOOK.fullmatch(text) else ''
        if not kind:
            return                                # 라벨도 7자리 책도 아닌 코드는 무시(사후 계산과 같음)
        wx = round(round(cx, 1) - round(self.cum_of(k), 3), 2)
        o = self.obs.get(text)
        new = o is None
        if new:
            o = self.obs[text] = ([], [])
        bisect.insort(o[0], k)
        bisect.insort(o[1], wx)
        self.med[text] = (_med(o[0]), _med(o[1]))
        if kind == 'L':
            self._label(k, text, new)
        else:
            if new:
                self.books[text] = None
                self._new_book(k, text)
            else:
                sh = self.books_shelf_closed(text)
                if sh:
                    self.stats['late_obs'] += 1

    def books_shelf_closed(self, c):
        """이 책의 잠정 서가가 이미 마감됐으면 그 서가(마감 뒤 도착한 관측 세기용)."""
        sh = self.books.get(c)
        return sh if sh in self.closed else None

    def _label(self, k, text, new):
        if new:
            self.first_k[text] = k
            bisect.insort(self.lab_order, (k, text))
            self._emit(dict(ev='label', k=k, shelf=text.upper()))
        elif k < self.first_k[text]:
            self.lab_order.remove((self.first_k[text], text))
            self.first_k[text] = k
            bisect.insort(self.lab_order, (k, text))
        self.lab_sorted = sorted((self.med[t][0], self.med[t][1], t.upper()) for t in self.first_k)

    def _locate(self, kb, xb):
        """shelf_assign.py 의 label_before/locate: 책보다 앞선 마지막 라벨의 서가."""
        idx, tau = -1, self.tau
        for i, L in enumerate(self.lab_sorted):
            d = kb - L[0]
            if d > tau or (d >= -tau and xb >= L[1]):
                idx = i
        return self.lab_sorted[idx][2] if idx >= 0 else None

    def _cls(self, c, shelf):
        if shelf is None:
            return '라벨 이전'
        m = self.cat.get(c)
        return '미등록' if m is None else '정위치' if m['shelf'] == shelf else '타서가'

    def _lis(self, codes):
        """목록 책 코드들 → 청구기호 LIS 밖 책(오배가 후보) 집합과 world-x 순서."""
        bs = sorted(codes, key=lambda c: (self.sign * self.med[c][1], c))
        rank = {c: i for i, c in enumerate(sorted(bs, key=lambda c: self.cat[c]['ck']))}
        keep = lis_keep([rank[c] for c in bs])
        return {bs[i] for i in range(len(bs)) if i not in keep}

    def _new_book(self, k, c):
        kb, xb = self.med[c]
        sh = self._locate(kb, xb)
        self.books[c] = sh
        m = self.cat.get(c)
        self._emit(dict(ev='book', k=k, code=c, shelf=sh, cls=self._cls(c, sh), call=m['call'] if m else '', wx=round(xb, 1)))
        if sh is None or m is None:
            return
        if sh in self.closed:
            self.stats['late_new_books'] += 1       # 마감된 서가에 뒤늦게 처음 보인 책: 잠정 표시를 더 하지 않는다
            return
        mem = self.members.setdefault(sh, set())
        mem.add(c)
        prev, new = self.cur_cand.get(sh, set()), (self._lis(mem) if len(mem) >= 2 else set())
        self.cur_cand[sh] = new
        for x in sorted(new - prev):
            self.stats['cand_on'] += 1
            self._emit(dict(ev='cand', k=k, code=x, shelf=sh, on=True))
        for x in sorted(prev - new):
            self.stats['cand_off'] += 1
            self._emit(dict(ev='cand', k=k, code=x, shelf=sh, on=False))

    # ---------------- 시간과 마감
    def tick(self, k):
        if k > self.k_now:
            self.k_now = k
        k = self.k_now
        if k - self.last_hb >= self.fps:
            self.last_hb = k
            self._emit(dict(ev='hb', k=k, cum=round(self.cum_of(k), 1)))
        while self.next_close + 1 < len(self.lab_order) and self.lab_order[self.next_close + 1][0] + self.close_margin <= k:
            self._close(self.lab_order[self.next_close][1], k)
            self.next_close += 1

    def _close(self, label, k):
        S = label.upper()
        order = []
        for c in self.books:                          # 지금까지의 관측으로 배정을 다시 계산(경계 근처 책 포함)
            sh = self._locate(*self.med[c])
            self.books[c] = sh
            if sh == S:
                order.append(c)
        order.sort(key=lambda c: (self.sign * self.med[c][1], c))
        listed = [c for c in order if c in self.cat]
        cands = sorted(self._lis(listed)) if len(listed) >= 2 else []
        cands = [c for c in order if c in cands]      # world-x 순으로
        cross = [c for c in listed if self.cat[c]['shelf'] != S]
        unlisted = [c for c in order if c not in self.cat]
        missing = sorted((c for c in self.by_shelf.get(S, ()) if c not in self.books), key=lambda c: self.cat[c]['seq'])
        res = dict(order=order, cands=cands, cross=cross, unlisted=unlisted, missing=missing)
        self.closed[S] = dict(k=k, **res)
        self._emit_close(k, S, res)

    def finish(self, k=None):
        """실행 끝: 아직 안 닫힌 서가(마지막 서가 등)를 모두 마감하고 end 를 보낸다."""
        if k is not None and k > self.k_now:
            self.k_now = k
        while self.next_close < len(self.lab_order):
            self._close(self.lab_order[self.next_close][1], self.k_now)
            self.next_close += 1
        self._emit(dict(ev='end', k=self.k_now, labels=len(self.lab_order), books=len(self.books), closes=len(self.closed),
                        cands=sum(len(r['cands']) for r in self.closed.values())))
