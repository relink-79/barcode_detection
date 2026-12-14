"""E8 8d: Jetson 안의 작은 UDP 수신기. 127.0.0.1:PORT 로 받은 데이터그램을 한 줄씩 표준출력(UTF-8)으로 내보낸다.
PC 의 live_viewer.py --ssh 가 SSH 로 이 프로그램을 띄워 그 출력을 읽는다(계획서 15절). 표준 라이브러리만 쓴다.

  python3 -u udp_tap.py 59999 [--save FILE]

- 127.0.0.1 에만 bind 한다(밖에서 들어오는 UDP 는 받지 않는다). 포트가 이미 쓰이고 있으면 끝낸다(남은 tap 이 있다는 뜻).
- 받을 때마다 write + flush. 이벤트 한 줄 = 데이터그램 하나(줄바꿈 없음)라는 expbench --emit 의 형식에 기댄다.
- SSH 가 끊기면 1 초 안에 스스로 끝난다: 1 초마다 부모 프로세스가 바뀌었는지 보고, 출력 파이프가 끊겨도 끝낸다.
- 끝날 때 받은 개수를 stderr 에 적는다.
"""
import argparse
import os
import signal
import socket
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('port', type=int)
    ap.add_argument('--save', metavar='FILE', help='받은 줄을 파일에도 쓴다(점검용)')
    a = ap.parse_args()
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.bind(('127.0.0.1', a.port))
    except OSError as e:
        print(f'udp_tap: 127.0.0.1:{a.port} bind 실패: {e}', file=sys.stderr)
        return 2
    s.settimeout(1.0)
    ppid = os.getppid()
    out = sys.stdout.buffer
    save = open(a.save, 'wb') if a.save else None
    n, why = 0, '종료'

    def stop(*_):
        raise SystemExit(0)
    for sg in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
        signal.signal(sg, stop)
    try:
        while True:
            try:
                data = s.recv(65535)
            except socket.timeout:
                if os.getppid() != ppid:
                    why = '부모 프로세스(ssh) 종료'
                    break
                continue
            line = data.rstrip(b'\r\n') + b'\n'
            try:
                out.write(line)
                out.flush()
            except OSError:                       # BrokenPipeError 포함
                why = '출력 파이프 끊김'
                os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())   # 종료 때 flush 오류가 안 나게
                break
            if save:
                save.write(line)
                save.flush()
            n += 1
    except SystemExit:
        why = '신호로 종료'
    finally:
        print(f'udp_tap: 받은 데이터그램 {n}개 ({why})', file=sys.stderr)
    return 0


if __name__ == '__main__':
    sys.exit(main())
