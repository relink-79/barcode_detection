#!/usr/bin/env python3
"""Zero-invasion web viewer for scanner.py / video_scanner.py over HTTP."""
import http.server
import os
import queue
import runpy
import shutil
import socketserver
import sys
import threading
import time
import urllib.parse
import webbrowser
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent

state = {
    'jpeg': None,
    'width': 1440,
    'height': 1010,
    'mouse_cb': None,
    'trackbar_cb': None,
    'trackbar_pos': 0,
    'trackbar_max': 1000,
    'last_opened': None,
}
frame_cond = threading.Condition()
key_queue: "queue.Queue[int]" = queue.Queue()

HTML = """<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<title>test-tenor-decoder Web Viewer</title>
<style>
  body { margin: 0; background: #111; color: #eee; font-family: sans-serif; display: flex; flex-direction: column; align-items: center; }
  #bar { width: 100%; max-width: 1440px; padding: 8px 12px; box-sizing: border-box; display: flex; gap: 10px; align-items: center; background: #1e242c; font-size: 14px; flex-wrap: wrap; }
  #bar button { background: #334155; color: #fff; border: 1px solid #475569; border-radius: 6px; padding: 5px 10px; cursor: pointer; }
  #bar button:hover { background: #475569; }
  #bar a { color: #7dd3fc; text-decoration: none; }
  #view { max-width: 100vw; max-height: calc(100vh - 54px); cursor: pointer; display: block; user-select: none; }
</style>
</head>
<body>
<div id="bar">
  <strong>test-tenor-decoder</strong>
  <span>화면 버튼 클릭 · 키보드 단축키(9, E, V, G, F, L, C, P, N, M, Space) 그대로 동작</span>
  <button onclick="sendKey('m')" style="background:#0369a1;border-color:#0284c7">M Test Mode</button>
  <button onclick="sendKey('9')">9 960x960</button>
  <button onclick="sendKey('e')">E 성능향상(스킵)</button>
  <button onclick="sendKey('v')">V 영상전환</button>
  <button onclick="sendKey('c')">C 엑셀대조</button>
  <button onclick="sendKey('p')">P 파노라마</button>
  <button onclick="sendKey('n')">N 새맵</button>
  <button id="restartBtn" onclick="restartApp()" style="background:#b45309;border-color:#d97706">앱 재시작</button>
  <a id="opened" href="/opened" target="_blank" style="display:none;background:#0ea5e9;color:#fff;padding:5px 10px;border-radius:6px;font-weight:600">최근 리포트 열기</a>
</div>
<img id="view" src="/stream" alt="live stream">
<script>
const img = document.getElementById('view');
img.addEventListener('click', (e) => {
  const rect = img.getBoundingClientRect();
  const x = Math.round((e.clientX - rect.left) * img.naturalWidth / rect.width);
  const y = Math.round((e.clientY - rect.top) * img.naturalHeight / rect.height);
  fetch(`/click?x=${x}&y=${y}`);
});
function sendKey(ch) {
  fetch(`/key?k=${ch.charCodeAt(0)}`);
}
async function restartApp() {
  const btn = document.getElementById('restartBtn');
  btn.disabled = true;
  btn.textContent = '재시작 중...';
  try { await fetch('/restart'); } catch {}
  setTimeout(async function waitBack() {
    try {
      const r = await fetch('/status', { cache: 'no-store' });
      if (r.ok) { location.reload(); return; }
    } catch {}
    setTimeout(waitBack, 800);
  }, 1500);
}
window.addEventListener('keydown', (e) => {
  if (e.target.tagName === 'INPUT') return;
  let code = null;
  if (e.key === 'Escape') code = 27;
  else if (e.key === ' ') { code = 32; e.preventDefault(); }
  else if (e.key.length === 1) code = e.key.charCodeAt(0);
  if (code !== null) fetch(`/key?k=${code}`);
});
let lastOpenSeq = 0;
setInterval(async () => {
  try {
    const r = await fetch('/status');
    const s = await r.json();
    const link = document.getElementById('opened');
    if (s.last_url) {
      link.style.display = 'inline';
      link.href = s.last_url;
      link.textContent = '열기: ' + s.last_opened;
      if (s.open_seq && s.open_seq !== lastOpenSeq) {
        lastOpenSeq = s.open_seq;
        window.open(s.last_url, '_blank');
      }
    }
  } catch {}
}, 1000);
</script>
</body>
</html>
"""


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        params = urllib.parse.parse_qs(parsed.query)

        if parsed.path == '/':
            body = HTML.encode('utf-8')
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if parsed.path == '/stream':
            self.send_response(200)
            self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
            self.end_headers()
            try:
                while True:
                    with frame_cond:
                        frame_cond.wait(timeout=1.0)
                        jpg = state['jpeg']
                    if not jpg:
                        continue
                    self.wfile.write(
                        b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: '
                        + str(len(jpg)).encode()
                        + b'\r\n\r\n'
                        + jpg
                        + b'\r\n'
                    )
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                return

        if parsed.path == '/click':
            x = int(params.get('x', [0])[0])
            y = int(params.get('y', [0])[0])
            cb = state['mouse_cb']
            if cb is not None:
                cb(cv2.EVENT_LBUTTONUP, x, y, 0, None)
            self.send_response(204)
            self.end_headers()
            return

        if parsed.path == '/key':
            k = int(params.get('k', [0])[0])
            if k:
                key_queue.put(k)
            self.send_response(204)
            self.end_headers()
            return

        if parsed.path == '/restart':
            state['restart'] = True
            key_queue.put(ord('q'))
            self.send_response(204)
            self.end_headers()
            return

        if parsed.path == '/status':
            import json
            p = state['last_opened']
            rel_url = None
            if p is not None:
                try:
                    rel = p.resolve().relative_to((ROOT / 'results').resolve())
                    rel_url = '/results/' + urllib.parse.quote(rel.as_posix())
                except ValueError:
                    rel_url = '/opened'
            body = json.dumps({
                'last_opened': p.name if p else None,
                'last_url': rel_url,
                'open_seq': state.get('open_seq', 0),
            }).encode('utf-8')
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if parsed.path == '/opened' or parsed.path.startswith('/results/'):
            target = state['last_opened']
            if parsed.path.startswith('/results/'):
                rel = urllib.parse.unquote(parsed.path[len('/results/'):])
                base = (ROOT / 'results').resolve()
                cand = (base / rel).resolve()
                target = cand if base in cand.parents or cand == base else None
            if target and target.is_file():
                data = target.read_bytes()
                suf = target.suffix.lower()
                ctype = ('text/html; charset=utf-8' if suf == '.html' else
                         'image/jpeg' if suf in ('.jpg', '.jpeg') else
                         'image/png' if suf == '.png' else
                         'application/json; charset=utf-8' if suf == '.json' else
                         'application/octet-stream')
                self.send_response(200)
                self.send_header('Content-Type', ctype)
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

        self.send_response(404)
        self.end_headers()


class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def install_shims():
    cv2.namedWindow = lambda *a, **kw: None
    cv2.resizeWindow = lambda *a, **kw: None
    cv2.destroyAllWindows = lambda *a, **kw: None
    cv2.destroyWindow = lambda *a, **kw: None
    cv2.getWindowProperty = lambda *a, **kw: 1.0

    def set_mouse(win, cb, param=None):
        state['mouse_cb'] = cb

    def create_trackbar(name, win, val, count, cb):
        state['trackbar_cb'] = cb
        state['trackbar_max'] = count
        state['trackbar_pos'] = val

    def set_trackbar_pos(name, win, pos):
        state['trackbar_pos'] = pos

    def imshow(win, img):
        h, w = img.shape[:2]
        ok, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            with frame_cond:
                state['jpeg'] = buf.tobytes()
                state['width'], state['height'] = w, h
                frame_cond.notify_all()

    def wait_key(delay=1):
        timeout = max(0.005, (delay or 1) / 1000.0)
        try:
            return key_queue.get(timeout=timeout)
        except queue.Empty:
            return -1

    def open_url(url, *a, **kw):
        if url.startswith('file://'):
            state['last_opened'] = Path(urllib.parse.unquote(url[7:]))
        else:
            state['last_opened'] = Path(url)
        state['open_seq'] = state.get('open_seq', 0) + 1
        return True

    orig_which = shutil.which

    def which_shim(cmd, *a, **kw):
        if cmd in ('firefox', 'chromium', 'google-chrome', 'xdg-open'):
            return None
        return orig_which(cmd, *a, **kw)

    cv2.setMouseCallback = set_mouse
    cv2.createTrackbar = create_trackbar
    cv2.setTrackbarPos = set_trackbar_pos
    cv2.imshow = imshow
    cv2.waitKey = wait_key
    webbrowser.open = open_url
    shutil.which = which_shim


def main():
    orig_argv = list(sys.argv)
    port = 8080
    target = str(ROOT / 'scanner.py')
    args = list(sys.argv[1:])
    if args and args[0].startswith('--port='):
        port = int(args.pop(0).split('=', 1)[1])
    if args and args[0].endswith('.py'):
        target = args.pop(0)

    install_shims()
    server = ThreadingHTTPServer(('0.0.0.0', port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f'Web viewer running at http://0.0.0.0:{port}/ (target: {target})', flush=True)

    sys.argv = [target, *args]
    try:
        runpy.run_path(target, run_name='__main__')
    finally:
        server.shutdown()
        server.server_close()

    if state.get('restart'):
        print('Restarting web viewer...', flush=True)
        os.execv(sys.executable, [sys.executable, *orig_argv])


if __name__ == '__main__':
    main()
