"""R3 스모크 전용: 127.0.0.1:59999 로 오는 데이터그램을 세고 최대 크기를 기록한다(8c 측정에서는 쓰지 않는다 — 거기서는 받는 프로세스가 없다)."""
import socket, sys, json, time
s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.bind(('127.0.0.1', 59999)); s.settimeout(1.0)
n = tot = mx = bad = 0; kinds = {}; t0 = time.time(); end = None
while True:
    try:
        d = s.recv(65535)
    except socket.timeout:
        if end and time.time() - end > 3: break
        if time.time() - t0 > 200: break
        continue
    n += 1; tot += len(d); mx = max(mx, len(d))
    try:
        e = json.loads(d.decode()); kinds[e['ev']] = kinds.get(e['ev'], 0) + 1
        if e['ev'] == 'end': end = time.time()
    except Exception:
        bad += 1
json.dump(dict(datagrams=n, bytes=tot, max_bytes=mx, undecodable=bad, by_ev=kinds), open(sys.argv[1], 'w'))
