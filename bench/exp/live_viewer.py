"""E8 표시 프로그램(PC에서 실행). 표준 라이브러리만 쓴다(tkinter + socket). 보드 측정 중에는 Jetson 에서 실행하지 않는다.
Jetson 은 짧은 판정 이벤트(UDP JSON 한 줄)만 보내고, 그림은 여기서 그린다(계획서 6-4, 옵션 ①).

  python live_viewer.py --udp 9999                       # 라이브 수신(Jetson: expbench.py ... --emit <이 PC 주소>:9999)
  python live_viewer.py --replay events.jsonl [--speed 1]  # 파일 재생(네트워크 없이 시연). k/30 초 간격으로 이벤트를 재생
  python live_viewer.py --replay events.jsonl --png out.png  # (선택) 끝 상태를 PNG 로 저장하고 종료. 창 없이 확인할 때. Pillow 가 있어야 함
  python live_viewer.py --ssh jetson@100.111.44.108 [--port 59999]  # 라이브(계획서 15절): PC 가 ssh 를 자식으로 띄워 Jetson 의 udp_tap.py 출력을 읽음
  python live_viewer.py --stdin                           # 표준입력(UTF-8 한 줄 = 이벤트 하나)에서 읽음. --png 와 같이 쓰면 EOF 까지 읽고 PNG 저장

색: 회색 = 정위치, 노랑 = 잠정 후보(서가를 지나는 중 순서가 어긋나 보임), 빨강 = 확정 오배가 후보(서가 마감 뒤), 보라 = 타서가,
    파랑 = 미등록, 점선 칸 = 미확인(목록에는 있는데 한 번도 안 읽힘), 하늘색 테두리 = 지금 카메라 위치(hb).
"""
import argparse
import json
import queue
import socket
import sys
import threading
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
    with open(path, encoding='utf-8') as f:   # Windows 기본 인코딩(cp949)에서도 한글 이벤트가 깨지지 않게
        return [json.loads(line) for line in f if line.strip()]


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


TAP_CMD = '/usr/bin/python3 -u /home/jetson/cho/bench/exp/udp_tap.py {port}'


class LineFeed:
    """바이너리 스트림(표준입력 또는 ssh 자식 프로세스의 표준출력)을 줄 단위로 읽는 스레드. 줄은 bytes 그대로 큐에 넣고
    (UTF-8 은 json.loads 가 읽는다) 끝(EOF)이면 None 을 넣는다. 셸 파이프를 안 쓰는 이유: PowerShell 5.1 파이프가 한글을 깨뜨린다."""

    def __init__(self, stream, proc=None):
        self.q, self.proc, self.eof = queue.Queue(), proc, False
        threading.Thread(target=self._run, args=(stream,), daemon=True).start()

    def _run(self, stream):
        try:
            for line in stream:
                if line.strip():
                    self.q.put(line)
        finally:
            self.q.put(None)

    def close(self):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()


def open_feed(a):
    if a.stdin:
        return LineFeed(sys.stdin.buffer)
    import subprocess
    # -T: 터미널을 안 잡는다(줄바꿈이 바뀌지 않게). stdin 은 상속해 비밀번호 입력이 되게 한다. 끊긴 연결은 5 초 안에 알아챈다.
    cmd = ['ssh', '-T', '-o', 'ServerAliveInterval=5', a.ssh, TAP_CMD.format(port=a.port)]
    try:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    except FileNotFoundError:
        sys.exit('ssh 프로그램을 찾을 수 없습니다(Windows 의 OpenSSH 클라이언트가 필요).')
    return LineFeed(p.stdout, p)


def apply_line(st, line):
    try:
        st.apply(json.loads(line))
        return True
    except (ValueError, KeyError):   # JSON 이 아니거나 UTF-8 이 아닌 줄, 필수 칸이 없는 줄은 건너뛴다
        return False


def run_gui(st, source, speed):
    import tkinter as tk
    root = tk.Tk()
    title = '서가 오배열 라이브 판정'
    root.title(title)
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
    elif isinstance(source, LineFeed):     # 표준입력 / ssh: 읽기 스레드가 큐에 넣은 줄을 30 ms 마다 비워 적용
        def step():
            changed = False
            for _ in range(500):
                try:
                    line = source.q.get_nowait()
                except queue.Empty:
                    break
                if line is None:           # EOF: ssh 가 끊겼거나 tap 이 끝남
                    source.eof = True
                    root.title(title + ' — 연결 끊김')
                    break
                changed |= apply_line(st, line)
            if changed:
                redraw()
            if not source.eof:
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
    def on_close():                        # 창을 닫으면 ssh 자식도 끝낸다(Jetson 의 tap 은 1 초 안에 스스로 끝남)
        if isinstance(source, LineFeed):
            source.close()
        root.destroy()
    root.protocol('WM_DELETE_WINDOW', on_close)
    redraw()
    root.mainloop()
    if isinstance(source, LineFeed):
        source.close()


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--udp', type=int, metavar='PORT')
    g.add_argument('--replay', metavar='events.jsonl')
    g.add_argument('--stdin', action='store_true', help='표준입력에서 읽는다(UTF-8, 한 줄 = 이벤트 하나)')
    g.add_argument('--ssh', metavar='USER@HOST', help='ssh 로 Jetson 의 udp_tap.py 를 띄워 그 출력을 읽는다(PC→Jetson 방향 연결)')
    ap.add_argument('--port', type=int, default=59999, help='(--ssh) Jetson 안 tap 이 받는 포트')
    ap.add_argument('--speed', type=float, default=1.0)
    ap.add_argument('--png', default='', help='(--replay/--stdin/--ssh 와 같이) 끝 상태를 PNG 로 저장하고 종료. --stdin/--ssh 는 EOF 까지 읽는다')
    a = ap.parse_args()
    if a.png and a.udp is not None:
        ap.error('--png 는 --udp 와 같이 쓸 수 없다')
    st = State()
    if a.stdin or a.ssh:
        feed = open_feed(a)
        if a.png:                          # 창 없이 점검: EOF 까지 읽고 끝 상태를 저장
            bad = 0
            while True:
                line = feed.q.get()
                if line is None:
                    break
                bad += not apply_line(st, line)
            if feed.proc is not None:
                feed.proc.wait()
            save_png(st, a.png)
            print(f'저장: {a.png} (이벤트 {st.n_ev}개, 읽지 못한 줄 {bad}, 서가 {len(st.shelves)}, 확정 후보 {len(st.confirmed())}권)')
            sys.exit(0)
        run_gui(st, feed, 1.0)
    elif a.replay:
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
