"""E15 15a: 계측 기록 도우미 (계획서 plans/E15_cpu_relief_gpu_20261218.md 15a, 9-2절). expbench(--prof, --e15)와 e15_offline_prof.py 가 같이 쓴다.
기본값은 꺼짐: expbench 에서 --e15 가 없으면 이 모듈을 부르지 않는다(import 도 하지 않는다).

  InstLock       : threading.Lock 과 같게 쓰는 잠금. 얻기까지 기다린 시간과 쥐고 있던 시간을 호출마다 적는다(finalize 의 잠금 대기 / 기록 작업, Codex 4판 A)
  SysfsSampler   : 100 ms 마다 코어별 cpufreq, EMC(devfreq bwmgr) 클럭, GPU 클럭, 열 구역 온도를 적는다(⓪층, sudo 없음). EMC 사용률은 이 보드에서 sudo 없이 못 읽는다(exp/sensors.py 머리글)
  proc_cpu       : /proc/self/task/*/stat 의 스레드별 CPU(utime+stime, 초)와 이름 -> 단계별 합과 대조("귀속 안 됨")
  static_env     : 전원 모드(nvpmodel -q), governor, cpufreq 상한·하한, devfreq 상한·하한, perf_event_paranoid 등 정적 기록(⓪층)
  write_fb       : prof 기록(rec)의 대체 해독 단계를 fb_frames.csv(프레임당 한 줄), fb_prof.csv(대체 해독 호출당 한 줄)로
"""
import csv
import os
import subprocess
import threading
import time
from pathlib import Path

CLK = os.sysconf('SC_CLK_TCK')
FB_STAGES = ['fb', 'fb_sel', 'fb_w', 'fb_wait', 'fb_a', 'fb_lat']   # nd.py rec 의 (벽시계, 스레드 CPU) 쌍. fb = 워커가 대체 해독 단계에 쓴 전체, fb_sel = 고르기, fb_w = 워커 몫 호출, fb_wait = 보조를 기다림, fb_a = 보조 몫 호출, fb_lat = 맡긴 뒤 보조가 시작하기까지
_ms = lambda v: round(v * 1000, 4)


class InstLock:
    def __init__(self):
        self._l = threading.Lock()
        self.rows = []          # (스레드 이름, 얻은 시각 perf_counter, 기다린 s, 쥔 s)
        self._t = threading.local()

    def __enter__(self):
        a = time.perf_counter()
        self._l.acquire()
        b = time.perf_counter()
        self._t.s = (a, b)
        return self

    def __exit__(self, *exc):
        c = time.perf_counter()
        a, b = self._t.s
        self._l.release()
        self.rows.append((threading.current_thread().name, b, b - a, c - b))
        return False

    def acquire(self, *a, **k):  # 이 파일의 사용처는 with 뿐이지만 같은 모양으로 둔다
        return self._l.acquire(*a, **k)

    def release(self):
        self._l.release()


class SysfsSampler:
    def __init__(self, period=0.1):
        self.period = period
        self.cpus = sorted(int(p.name[3:]) for p in Path('/sys/devices/system/cpu').glob('cpu[0-9]*') if (p / 'cpufreq').is_dir())
        self.zones = [(z.name, (z / 'type').read_text().strip()) for z in sorted(Path('/sys/class/thermal').glob('thermal_zone*'))]
        self.emc, self.gpu = Path('/sys/class/devfreq/bwmgr/cur_freq'), Path('/sys/class/devfreq/17000000.gpu/cur_freq')
        self.rows, self._stop = [], False

    def _read(self, p):
        try:
            return int(Path(p).read_text())
        except Exception:
            return -1

    def _loop(self):
        while not self._stop:
            t = time.perf_counter()
            row = [t] + [self._read(f'/sys/devices/system/cpu/cpu{c}/cpufreq/scaling_cur_freq') / 1000.0 for c in self.cpus] + [self._read(self.emc) / 1e6, self._read(self.gpu) / 1e6] + \
                  [self._read(f'/sys/class/thermal/{z}/temp') / 1000.0 for z, _ in self.zones]
            self.rows.append(row)
            time.sleep(max(0.0, self.period - (time.perf_counter() - t)))

    def start(self):
        self.th = threading.Thread(target=self._loop, daemon=True, name='e15-sysfs')
        self.th.start()

    def stop(self):
        self._stop = True
        self.th.join()

    def write(self, path, t0):
        with open(path, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['t_ms'] + [f'cpu{c}_mhz' for c in self.cpus] + ['emc_mhz', 'gpu_mhz'] + [f'temp_{n}' for _, n in self.zones])
            for r in self.rows:
                w.writerow([round((r[0] - t0) * 1000, 1)] + [round(v, 3) for v in r[1:]])


def proc_cpu():
    """{tid: (이름, CPU 초)} 지금 살아 있는 스레드. 끝난 스레드는 없다(프로세스 전체는 resource.getrusage 가 갖는다)."""
    out = {}
    for d in Path('/proc/self/task').iterdir():
        try:
            s = (d / 'stat').read_text()
            r = s.rfind(')')
            name = s[s.find('(') + 1:r]
            fl = s[r + 2:].split()
            out[int(d.name)] = (name, (int(fl[11]) + int(fl[12])) / CLK)
        except Exception:
            pass
    return out


def static_env():
    def sh(cmd):
        try:
            return subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout.strip()
        except Exception as e:
            return f'(실패: {e})'
    rd = lambda p: Path(p).read_text().strip() if Path(p).exists() else None
    cpus = sorted(int(p.name[3:]) for p in Path('/sys/devices/system/cpu').glob('cpu[0-9]*') if (p / 'cpufreq').is_dir())
    env = dict(nvpmodel=sh(['nvpmodel', '-q']), kernel=sh(['uname', '-r']), perf_event_paranoid=rd('/proc/sys/kernel/perf_event_paranoid'),
               cpu_online=rd('/sys/devices/system/cpu/online'),
               cpufreq={c: {k: rd(f'/sys/devices/system/cpu/cpu{c}/cpufreq/{k}') for k in ('scaling_governor', 'scaling_min_freq', 'scaling_max_freq', 'cpuinfo_max_freq', 'scaling_cur_freq')} for c in cpus},
               devfreq={n: {k: rd(f'/sys/class/devfreq/{n}/{k}') for k in ('governor', 'min_freq', 'max_freq', 'cur_freq', 'available_frequencies')} for n in ('bwmgr', '17000000.gpu')},
               emc_usage_note='EMC 사용률은 sudo 없이 읽을 수 없다(exp/sensors.py): devfreq bwmgr 클럭만 기록', cooling_devices=len(list(Path('/sys/class/thermal').glob('cooling_device*'))),
               tegrastats_interval_ms=500)
    return env


def write_fb(out, rows):
    """rows = [dict(k, wid, rec)]. rec 는 nd.py take_prof() 의 기록(fb 단계와 fbcalls 가 있을 때만 값이 찬다)."""
    out = Path(out)
    cols = ['k', 'wid', 'n_fb_fail', 'n_fb_try', 'n_fb_calls'] + [f'{s_}_{x}' for s_ in FB_STAGES for x in ('w', 'c')]
    with open(out / 'fb_frames.csv', 'w', newline='') as ff, open(out / 'fb_prof.csv', 'w', newline='') as fc:
        wf, wc = csv.writer(ff), csv.writer(fc)
        wf.writerow(cols)
        wc.writerow(['k', 'wid', 'thr', 'idx', 'w', 'h', 'prep_ms', 'prep_cpu', 'up4_ms', 'up4_cpu', 'clahe_ms', 'clahe_cpu', 'zx_ms', 'zx_cpu', 'post_ms', 'post_cpu', 'nread'])
        for pr in sorted(rows, key=lambda d: d['k']):
            rec = pr['rec'] or {}
            calls = rec.get('fbcalls', [])
            wf.writerow([pr['k'], pr['wid'], rec.get('n_fb_fail', 0), rec.get('n_fb_try', 0), len(calls)] + [_ms(v) for s_ in FB_STAGES for v in rec.get(s_, (0.0, 0.0))])
            for i, c in enumerate(calls):
                thr, w, h = c[0], c[1], c[2]
                wc.writerow([pr['k'], pr['wid'], thr, i, w, h] + [_ms(v) for v in c[3:13]] + [c[13]])
