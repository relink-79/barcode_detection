"""E8 표시 프로그램(PC에서 실행). 표준 라이브러리만 쓴다(tkinter + socket). 보드 측정 중에는 Jetson 에서 실행하지 않는다.
Jetson 은 짧은 판정 이벤트(UDP JSON 한 줄)만 보내고, 그림은 여기서 그린다(계획서 6-4, 옵션 ①).

  python live_viewer.py --udp 9999                       # 라이브 수신(Jetson: expbench.py ... --emit <이 PC 주소>:9999)
  python live_viewer.py --replay events.jsonl [--speed 1]  # 파일 재생(네트워크 없이 시연). k/30 초 간격으로 이벤트를 재생
  python live_viewer.py --replay events.jsonl --png out.png  # (선택) 끝 상태를 PNG 로 저장하고 종료. 창 없이 확인할 때. Pillow 가 있어야 함

색: 회색 = 정위치, 노랑 = 잠정 후보(서가를 지나는 중 순서가 어긋나 보임), 빨강 = 확정 오배가 후보(서가 마감 뒤), 보라 = 타서가,
    파랑 = 미등록, 점선 칸 = 미확인(목록에는 있는데 한 번도 안 읽힘), 하늘색 테두리 = 지금 카메라 위치(hb).
"""
import argparse
import json
import socket
import sys
import time

FPS, FRAME_W = 30, 1920
COLORS = dict(ok='#c9ced6', prov='#f2c200', cand='#d92d20', cross='#8e44ad', unreg='#2e7dd7', miss='#ffffff')
BOX, GAP, ROW_H, LEFT, TOP = 13, 2, 30, 96, 34
LEGEND = [('정위치', 'ok'), ('잠정 후보', 'prov'), ('확정 후보', 'cand'), ('타서가', 'cross'), ('미등록', 'unreg'), ('미확인', 'miss')]


class State:
    """이벤트를 받아 화면 상태를 갖는 부분(그리기와 분리해 창 없이도 시험할 수 있다)."""

    def __init__(self):
        self.shelves = []                 # 라벨 순 서가 이름
        self.books = {}                   # 서가 → {code: dict(cls, call, wx, prov)}
        self.closed = {}                  # 서가 → dict(order, cands, cross, unlisted, missing)
        self.pending = {}                 # 쪼개진 close: (shelf, k) → {seq: ev}
        self.calls = {}                   # code → 청구기호
        self.k, self.cum, self.ended = 0, 0.0, None
        self.n_ev = 0

    def apply(self, e):
        self.n_ev += 1
        t = e.get('ev')
        if 'k' in e:
            self.k = max(self.k, e['k'])
        if t == 'label':
            if e['shelf'] not in self.shelves:
                self.shelves.append(e['shelf'])
                self.books.setdefault(e['shelf'], {})
        elif t == 'book':
            sh = e.get('shelf')
            self.calls[e['code']] = e.get('call', '')
            if sh is not None and sh not in self.closed:
                self.books.setdefault(sh, {})[e['code']] = dict(cls=e['cls'], call=e.get('call', ''), wx=e.get('wx', 0), prov=False)
        elif t == 'cand':
            b = self.books.get(e['shelf'], {}).get(e['code'])
            if b is not None:
                b['prov'] = bool(e['on'])
        elif t == 'close':
            if 'seq' in e:
                got = self.pending.setdefault((e['shelf'], e['k']), {})
                got[e['seq']] = e
                if len(got) < e['of']:
                    return
                merged = dict(ev='close', k=e['k'], shelf=e['shelf'], order=[], cands=[], cross=[], unlisted=[], missing=[])
                for i in sorted(got):
                    for f in ('order', 'cands', 'cross', 'unlisted', 'missing'):
                        merged[f] += got[i].get(f, [])
                e = merged
                del self.pending[(e['shelf'], e['k'])]
            self.closed[e['shelf']] = e
            if e['shelf'] not in self.shelves:
                self.shelves.append(e['shelf'])
        elif t == 'hb':
            self.cum = e['cum']
        elif t == 'end':
            self.ended = e

    def row(self, shelf):
        """한 서가의 칸 목록 [(code, color, call, label)] 과 지금 위치 칸."""
        cells = []
        c = self.closed.get(shelf)
        if c is not None:
            cands, cross, unl = set(c['cands']), set(c['cross']), set(c['unlisted'])
            for code in c['order']:
                col = 'cand' if code in cands else 'cross' if code in cross else 'unreg' if code in unl else 'ok'
                cells.append((code, col, self.calls.get(code, '')))
            cells += [(code, 'miss', '') for code in c['missing']]
        else:
            for code, b in sorted(self.books.get(shelf, {}).items(), key=lambda kv: (kv[1]['wx'], kv[0])):
                col = 'prov' if b['prov'] else 'cross' if b['cls'] == '타서가' else 'unreg' if b['cls'] == '미등록' else 'ok'
                cells.append((code, col, b['call']))
        return cells

    def active_shelf(self):
        for s in reversed(self.shelves):
            if s not in self.closed:
                return s
        return self.shelves[-1] if self.shelves else None

    def here(self):
        """지금 카메라 중심에 가장 가까운 책 칸(활성 서가에서)."""
        s = self.active_shelf()
        bs = self.books.get(s, {}) if s and s not in self.closed else {}
        if not bs:
            return None, None
        xv = FRAME_W / 2 - self.cum
        return s, min(bs, key=lambda c: abs(bs[c]['wx'] - xv))

    def confirmed(self):
        out = []
        for s in self.shelves:
            c = self.closed.get(s)
            if c:
                out += [(code, self.calls.get(code, ''), s) for code in c['cands']]
        return out


def layout(st):
    """그릴 것의 목록: ('rect', x1, y1, x2, y2, fill, outline, dash) / ('text', x, y, text, anchor, size, bold). tkinter 와 PNG 가 같이 쓴다."""
    prim, hs, hc = [], *st.here()
    for i, s in enumerate(st.shelves):
        y = TOP + i * ROW_H
        done = s in st.closed
        prim.append(('text', 6, y + BOX // 2 + 2, s.replace('4F-1-', '').rstrip('-F') + ('  확정' if done else '  …'), 'w', 9, done))
        for j, (code, col, call) in enumerate(st.row(s)):
            x = LEFT + j * (BOX + GAP)
            miss = col == 'miss'
            outline = '#00b4d8' if (s == hs and code == hc) else ('#666666' if miss else '')
            prim.append(('rect', x, y, x + BOX, y + BOX + 6, COLORS[col], outline, miss))
    px = 760 if len(st.shelves) else 0
    y0 = TOP + 12 * ROW_H + 6
    prim.append(('text', 6, y0 + 6, f'확정 오배가 후보 {len(st.confirmed())}권', 'w', 10, True))
    for n, (code, call, s) in enumerate(st.confirmed()):
        prim.append(('text', 6 + (n // 6) * 330, y0 + 26 + (n % 6) * 17, f'{code}  [{call}]  {s.replace("4F-1-", "")[:-2]}', 'w', 9, False))
    prim.append(('text', 6, 12, f'k={st.k} ({st.k / FPS:.0f}s)   위치 x={FRAME_W / 2 - st.cum:.0f}   이벤트 {st.n_ev}' + ('   [끝]' if st.ended else ''), 'w', 9, False))
    for n, (name, col) in enumerate(LEGEND):
        x = 470 + n * 90
        prim.append(('rect', x, 6, x + 11, 17, COLORS[col], '#666666' if col == 'miss' else '', col == 'miss'))
        prim.append(('text', x + 15, 12, name, 'w', 8, False))
    return prim, y0 + 26 + 6 * 17 + 8


def read_events(path):
    return [json.loads(line) for line in open(path) if line.strip()]


def save_png(st, path):
    from PIL import Image, ImageDraw, ImageFont
    prim, h = layout(st)
    W = LEFT + 60 * (BOX + GAP) + 20
    im = Image.new('RGB', (W, h), 'white')
    d = ImageDraw.Draw(im)
    fonts = {}

    def font(size):
        if size not in fonts:
            for f in ('/usr/share/fonts/truetype/nanum/NanumGothic.ttf', '/usr/share/fonts/truetype/nanum/NanumSquareR.ttf', 'malgun.ttf', 'DejaVuSans.ttf'):
                try:
                    fonts[size] = ImageFont.truetype(f, size + 2)
                    break
                except OSError:
                    continue
            else:
                fonts[size] = ImageFont.load_default()
        return fonts[size]
    for p in prim:
        if p[0] == 'rect':
            _, x1, y1, x2, y2, fill, outline, dash = p
            d.rectangle([x1, y1, x2, y2], fill=fill, outline=outline or None, width=2 if outline == '#00b4d8' else 1)
        else:
            _, x, y, text, anchor, size, bold = p
            d.text((x, y), text, fill='#222222', font=font(size), anchor='lm')
    im.save(path)


def run_gui(st, source, speed):
    import tkinter as tk
    root = tk.Tk()
    root.title('서가 오배열 라이브 판정')
    cv = tk.Canvas(root, width=LEFT + 60 * (BOX + GAP) + 20, height=520, bg='white', highlightthickness=0)
    cv.pack(fill='both', expand=True)

    def redraw():
        cv.delete('all')
        prim, _ = layout(st)
        for p in prim:
            if p[0] == 'rect':
                _, x1, y1, x2, y2, fill, outline, dash = p
                cv.create_rectangle(x1, y1, x2, y2, fill=fill, outline=outline or fill, dash=(3, 2) if dash else None, width=2 if outline == '#00b4d8' else 1)
            else:
                _, x, y, text, anchor, size, bold = p
                cv.create_text(x, y, text=text, anchor=anchor, font=('TkDefaultFont', size, 'bold' if bold else 'normal'))
    t0 = time.monotonic()
    if isinstance(source, list):          # 재생: 이벤트의 k/30 초에 맞춰 적용
        i = [0]

        def step():
            now = (time.monotonic() - t0) * speed
            changed = False
            while i[0] < len(source) and source[i[0]].get('k', 0) / FPS <= now:
                st.apply(source[i[0]])
                i[0] += 1
                changed = True
            if changed:
                redraw()
            if i[0] < len(source):
                root.after(30, step)
        step()
    else:                                  # UDP: 받은 데이터그램을 바로 적용
        def step():
            changed = False
            for _ in range(500):
                try:
                    data = source.recv(65535)
                except BlockingIOError:
                    break
                try:
                    st.apply(json.loads(data.decode()))
                    changed = True
                except ValueError:
                    pass
            if changed:
                redraw()
            root.after(30, step)
        step()
    redraw()
    root.mainloop()


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--udp', type=int, metavar='PORT')
    g.add_argument('--replay', metavar='events.jsonl')
    ap.add_argument('--speed', type=float, default=1.0)
    ap.add_argument('--png', default='', help='(--replay 와 같이) 끝 상태를 PNG 로 저장하고 종료')
    a = ap.parse_args()
    st = State()
    if a.replay:
        ev = read_events(a.replay)
        if a.png:
            for e in ev:
                st.apply(e)
            save_png(st, a.png)
            print(f'저장: {a.png} (이벤트 {st.n_ev}개, 서가 {len(st.shelves)}, 확정 후보 {len(st.confirmed())}권)')
            sys.exit(0)
        run_gui(st, ev, a.speed)
    else:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.bind(('0.0.0.0', a.udp))
        s.setblocking(False)
        run_gui(st, s, 1.0)
