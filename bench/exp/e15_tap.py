#!/usr/bin/env python3
"""E15 15a: sample per-thread scheduler counters while a child command runs."""
import argparse
import csv
import json
import os
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path


def tasks(pid):
    root = Path(f'/proc/{pid}/task')
    for d in root.iterdir():
        try:
            tid = int(d.name)
            comm = (d / 'comm').read_text().strip()
            sched = [int(x) for x in (d / 'schedstat').read_text().split()]
            status = {}
            for line in (d / 'status').read_text().splitlines():
                if line.startswith(('voluntary_ctxt_switches:', 'nonvoluntary_ctxt_switches:')):
                    k, v = line.split(':', 1)
                    status[k] = int(v)
            stat = (d / 'stat').read_text()
            fields = stat[stat.rfind(')') + 2:].split()
            cpu = int(fields[36])
            yield (tid, comm, sched[0], sched[1], sched[2], status.get('voluntary_ctxt_switches', 0),
                   status.get('nonvoluntary_ctxt_switches', 0), cpu)
        except (OSError, ValueError, IndexError):
            continue


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--period', type=float, default=0.1)
    ap.add_argument('--cfg', choices=['e15_r', 'e15_k4s'])
    ap.add_argument('--exp-out', default='results/exp')
    ap.add_argument('--e15', action='store_true')
    ap.add_argument('--e15-workers', action='store_true')
    ap.add_argument('--sample-sched', action='store_true')
    ap.add_argument('--sample-freq', action='store_true')
    ap.add_argument('--perf-out', default='')
    ap.add_argument('--perf-events', default='cycles:u,instructions:u,armv8_cortex_a78/l2d_cache_refill/u')
    ap.add_argument('--nsys-out', default='')
    ap.add_argument('--nvtx', action='store_true')
    ap.add_argument('--track-as', default='expbench')  # others_cpu.py classifies this wrapper with the measured process
    ap.add_argument('command', nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.command[1:] if a.command[:1] == ['--'] else a.command
    if not cmd and a.cfg:
        bench = Path(__file__).resolve().parents[1]
        py = bench / 'venv-lab/bin/python'
        spec = subprocess.check_output([str(py), '-I', 'exp/matrix.py', 'cmd', a.cfg], cwd=bench, text=True)
        cmd = [str(py), '-I', 'exp/expbench.py', *shlex.split(spec), '--out', a.exp_out]
        if a.e15:
            cmd.append('--e15')
        if a.e15_workers:
            cmd.append('--e15-workers')
    if not cmd:
        ap.error('use --cfg or a command after --')
    if a.nsys_out:
        nsys_out = Path(a.nsys_out)
        nsys_out.parent.mkdir(parents=True, exist_ok=True)
        cmd = ['/usr/local/bin/nsys', 'profile', '--trace=osrt,nvtx', '--sample=cpu', '--output', str(nsys_out), *cmd]
    env = os.environ.copy()
    if a.nvtx:
        env['E15_NVTX'] = '1'
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(command=cmd, period_s=a.period, started_wall_ns=time.time_ns(), started_mono_ns=time.monotonic_ns())
    proc = subprocess.Popen(cmd, env=env)
    meta['pid'] = proc.pid
    meta['frequency_path'] = str(out.with_name('cpufreq.csv')) if a.sample_freq else None
    perf = None
    if a.perf_out:
        perf_out = Path(a.perf_out)
        perf_out.parent.mkdir(parents=True, exist_ok=True)
        perf_bin = '/usr/lib/linux-tools/6.8.0-1042-nvidia-tegra/perf'
        tids = [proc.pid]
        if a.cfg and a.e15_workers:
            tidfile = Path(a.exp_out) / a.cfg
            deadline = time.monotonic() + 20
            while time.monotonic() < deadline:
                files = sorted(tidfile.glob('rep*/e15_worker_tids.csv'), key=lambda p: p.stat().st_mtime)
                if files:
                    tids = [int(row['tid']) for row in csv.DictReader(files[-1].open())]
                    if len(tids) >= 3:
                        break
                time.sleep(0.02)
            if len(tids) < 3:
                proc.terminate()
                proc.wait(timeout=5)
                raise RuntimeError(f'3 worker TIDs were not recorded in {tidfile}')
        meta['perf_tids'] = tids
        perf = subprocess.Popen([perf_bin, 'stat', '-e', a.perf_events, '-t', ','.join(map(str, tids)), '--per-thread', '-o', str(perf_out)])
        meta['perf_pid'] = perf.pid
        meta['perf_events'] = a.perf_events
    n = 0
    fh = out.open('w', newline='') if a.sample_sched else None
    ff = out.with_name('cpufreq.csv').open('w', newline='') if a.sample_freq else None
    try:
        if fh:
            w = csv.writer(fh)
            w.writerow(['t_mono_ns', 'tid', 'comm', 'run_time_ns', 'run_delay_ns', 'timeslices', 'voluntary_cs', 'nonvoluntary_cs', 'cpu'])
        if ff:
            wf = csv.writer(ff)
            cpus = sorted(int(p.name[3:]) for p in Path('/sys/devices/system/cpu').glob('cpu[0-9]*') if (p / 'cpufreq').is_dir())
            wf.writerow(['t_mono_ns'] + [f'cpu{c}_mhz' for c in cpus])
        due = time.monotonic()
        while proc.poll() is None:
            if fh or ff:
                now = time.monotonic()
                if now < due:
                    time.sleep(due - now)
                stamp = time.monotonic_ns()
                if fh:
                    w.writerows((stamp, *row) for row in tasks(proc.pid))
                    fh.flush()
                if ff:
                    freq = []
                    for c in cpus:
                        try:
                            freq.append(int(Path(f'/sys/devices/system/cpu/cpu{c}/cpufreq/scaling_cur_freq').read_text()) / 1000)
                        except (OSError, ValueError):
                            freq.append('')
                    wf.writerow([stamp] + freq)
                    ff.flush()
                n += 1
                due = max(due + a.period, time.monotonic())
            else:
                time.sleep(0.1)
        rc = proc.wait()
    finally:
        if fh:
            fh.close()
        if ff:
            ff.close()
    if perf:
        if perf.poll() is None:
            perf.send_signal(signal.SIGINT)
        meta['perf_exit_code'] = perf.wait(timeout=15)
    meta.update(ended_wall_ns=time.time_ns(), ended_mono_ns=time.monotonic_ns(), samples=n, exit_code=rc)
    out.with_suffix('.meta.json').write_text(json.dumps(meta, indent=1), encoding='utf-8')
    print(f'E15 tap: samples={n}, exit_code={rc}, output={out}', flush=True)
    return rc


if __name__ == '__main__':
    sys.exit(main())
