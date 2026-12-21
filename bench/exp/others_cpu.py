#!/usr/bin/env python3
"""실험 외 프로세스의 CPU 사용량 기록기 (E11 계획서 9-5절). 12-17 재부팅으로 임시 폴더의 원본이 지워져 같은 정의로 다시 썼다(정의·열·판정값 그대로).
10초마다 /proc/[pid]/stat 의 utime+stime 을 읽어 CSV 한 줄을 쓴다. 파일이 이미 있으면 머리줄 없이 이어 쓴다.

  others_proc : 실험 프로세스 트리 밖 프로세스들의 CPU(코어 수) = Σ Δ(utime+stime) / (CLK_TCK × Δt). 새로 생긴 pid 는 그 누적 전부를 센다. 구간 안에 끝난 프로세스는 놓친다
  others_sys  : 참고용. /proc/stat 의 전체 busy 증가분(user+nice+system+irq+softirq+steal) − 실험 트리 증가분. 짧게 살다 간 프로세스·커널 일도 포함
  exp         : 실험 트리의 CPU(코어 수)
  others_user : 판정값. others_proc 에서 커널 스레드(kworker 등, ppid 가 2 인 것)를 뺀 값
  top         : 실험 밖 CPU 상위 3개 (이름:pid:코어)
실험 트리 = 명령줄에 ROOT_PAT 가 들어간 프로세스와 그 자손. 이 기록기 자신은 뺀다.
이 파일의 경로와 명령줄에는 단계 0 의 pgrep 패턴이 들어가면 안 된다(실험 프로세스로 오인됨).
사용: python3 others_cpu.py <csv 경로> [간격초=10]
"""
import os
import re
import sys
import time

CSV = sys.argv[1]
DT = float(sys.argv[2]) if len(sys.argv) > 2 else 10.0
TCK = os.sysconf('SC_CLK_TCK')
ROOT_PAT = re.compile(r'run_queue|run_exp\.sh|expbench|e11_offline|e11_check|e11_step0|e10_|nd_obs|slotlive|tegrastats|udp_tap|live_viewer|trtexec|dump_cache|replay_policies|check_slotmap')
ME = os.getpid()


def snap():
    """{pid: (ppid, comm, jiffies, cmdline)}"""
    out = {}
    for d in os.listdir('/proc'):
        if not d.isdigit():
            continue
        pid = int(d)
        try:
            with open(f'/proc/{d}/stat', 'rb') as f:
                s = f.read().decode('utf-8', 'replace')
            r = s.rfind(')')
            comm = s[s.find('(') + 1:r]
            fl = s[r + 2:].split()
            ppid, ut, st, t0 = int(fl[1]), int(fl[11]), int(fl[12]), int(fl[19])   # t0 = 시작 시각(pid 재사용 구분용; kworker 는 comm 이 계속 바뀐다)
            try:
                with open(f'/proc/{d}/cmdline', 'rb') as f:
                    cmd = f.read().replace(b'\0', b' ').decode('utf-8', 'replace')
            except OSError:
                cmd = ''
            out[pid] = (ppid, comm, ut + st, cmd, t0)
        except (OSError, ValueError, IndexError):
            continue
    return out


def sys_busy():
    with open('/proc/stat') as f:
        v = [int(x) for x in f.readline().split()[1:]]
    return v[0] + v[1] + v[2] + v[5] + v[6] + (v[7] if len(v) > 7 else 0)


def exp_set(sn):
    roots = {p for p, (pp, c, j, cmd, t0) in sn.items() if p != ME and ROOT_PAT.search(cmd)}
    ch = {}
    for p, (pp, *_r) in sn.items():
        ch.setdefault(pp, []).append(p)
    seen, stack = set(), list(roots)
    while stack:
        p = stack.pop()
        if p in seen or p == ME:
            continue
        seen.add(p)
        stack.extend(ch.get(p, []))
    return seen


def main():
    new = not os.path.exists(CSV) or os.path.getsize(CSV) == 0
    fh = open(CSV, 'a', buffering=1)
    if new:
        fh.write('t,others_proc,others_sys,exp,others_user,top\n')
    prev, pb, pt = snap(), sys_busy(), time.time()
    while True:
        time.sleep(DT)
        cur, cb, ct = snap(), sys_busy(), time.time()
        dt = ct - pt
        ex = exp_set(cur)
        d_other, d_user, d_exp = {}, 0.0, 0.0
        tot_other = tot_user = 0
        for p, (pp, comm, j, cmd, t0) in cur.items():
            if p == ME:
                continue
            j0 = prev[p][2] if p in prev and prev[p][4] == t0 else 0     # 새 pid(또는 pid 재사용)는 누적 전부를 센다
            dj = max(j - j0, 0)
            if p in ex:
                d_exp += dj
            else:
                tot_other += dj
                if pp != 2 and p != 2:
                    tot_user += dj
                d_other[p] = (dj, comm)
        top = sorted(d_other.items(), key=lambda kv: -kv[1][0])[:3]
        k = TCK * dt
        others_sys = max((cb - pb) - d_exp - 0.0, 0.0) / k
        fh.write(f'{ct:.1f},{tot_other / k:.3f},{others_sys:.3f},{d_exp / k:.3f},{tot_user / k:.3f},' + ';'.join(f'{c}:{p}:{dj / k:.2f}' for p, (dj, c) in top) + '\n')
        prev, pb, pt = cur, cb, ct


if __name__ == '__main__':
    main()
