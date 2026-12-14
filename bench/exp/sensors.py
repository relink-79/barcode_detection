"""하드웨어 상태 측정: 전력(INA3221 VDD_IN, 20Hz 적분 → 에너지), 온도, 과전류 이벤트, GPU/CPU/EMC 클럭, tegrastats(CPU 코어별·GPU 사용률).
EMC '사용률'은 이 보드에서 sudo 없이 읽을 수 없다(tegrastats에 EMC_FREQ 항목이 없고 debugfs는 root 전용) → EMC는 devfreq(bwmgr) 클럭만 기록한다.
"""
import re
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

rd = lambda p: int(Path(p).read_text())


def _hwmon(name):
    return next(h for h in Path('/sys/class/hwmon').glob('hwmon*') if (h / 'name').read_text().strip() == name)


class Sensors:
    def __init__(self, outdir, period=0.05):
        self.out = Path(outdir)
        self.ina, self.ocd = _hwmon('ina3221'), _hwmon('soctherm_oc')
        self.tjz = next(z for z in Path('/sys/class/thermal').glob('thermal_zone*') if (z / 'type').read_text().strip() == 'tj-thermal')
        self.gpu, self.emc = Path('/sys/class/devfreq/17000000.gpu'), Path('/sys/class/devfreq/bwmgr')
        self.cpu0 = Path('/sys/devices/system/cpu/cpu0/cpufreq')
        self.period = period

    tj = property(lambda s: rd(s.tjz / 'temp') / 1000)
    oc = property(lambda s: sum(rd(f) for f in s.ocd.glob('oc*_event_cnt')))

    def start(self):
        self.oc0, self.stop_flag, self.S = self.oc, False, []
        self.cap0 = (rd(self.gpu / 'max_freq') / 1e6, rd(self.cpu0 / 'scaling_max_freq') / 1e3)
        self.tg = subprocess.Popen(['tegrastats', '--interval', '500', '--logfile', str(self.out / 'tegrastats.log')],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.t0 = time.perf_counter()
        self.th = threading.Thread(target=self._loop, daemon=True)
        self.th.start()

    def _loop(self):
        while not self.stop_flag:
            t = time.perf_counter()
            try:
                p = rd(self.ina / 'curr1_input') * rd(self.ina / 'in1_input') / 1e6  # mA * mV -> W
                self.S.append((t, p, self.tj, rd(self.gpu / 'cur_freq') / 1e6, rd(self.gpu / 'max_freq') / 1e6, rd(self.emc / 'cur_freq') / 1e6,
                               rd(self.cpu0 / 'scaling_cur_freq') / 1e3, rd(self.cpu0 / 'scaling_max_freq') / 1e3))
            except Exception:
                pass
            time.sleep(max(0, self.period - (time.perf_counter() - t)))

    def stop(self):
        self.stop_flag = True
        self.th.join()
        time.sleep(0.6)
        self.tg.terminate()
        self.tg.wait(timeout=5)
        a = np.array(self.S)
        t, p = a[:, 0], a[:, 1]
        energy = float(np.sum((p[:-1] + p[1:]) / 2 * np.diff(t)))  # 사다리꼴 적분, J
        G, C, ram = [], [], []
        for line in (self.out / 'tegrastats.log').read_text().splitlines():
            m, g, r = re.search(r'CPU \[([^\]]+)\]', line), re.search(r'GR3D_FREQ (\d+)%', line), re.search(r'RAM (\d+)/', line)
            if m and g:
                G.append(int(g.group(1)))
                C.append([int(x.split('%')[0]) for x in m.group(1).split(',') if 'off' not in x])
            if r:
                ram.append(int(r.group(1)))
        core = [float(np.mean([c[i] for c in C])) for i in range(len(C[0]))] if C else []
        return dict(sensor_s=float(t[-1] - t[0]), power_mean_w=float(p.mean()), power_max_w=float(p.max()), energy_j=energy,
                    tj_start=float(a[0, 2]), tj_max=float(a[:, 2].max()), oc_events=self.oc - self.oc0,
                    gpu_util_mean=float(np.mean(G)) if G else None, cpu_core_util=[round(x) for x in core],
                    cpu_util_mean=float(np.mean(core)) if core else None, cpu_util_busiest=max(core) if core else None,
                    gpu_mhz_mean=float(a[:, 3].mean()), gpu_mhz_min=float(a[:, 3].min()), gpu_mhz_cap=self.cap0[0],
                    gpu_below_cap_pct=float(np.mean(a[:, 3] < a[:, 4] - 1) * 100),  # GPU 클럭이 그 시점 상한보다 낮았던 시간 비율(저부하 시 자연히 낮아짐)
                    gpu_cap_min=float(a[:, 4].min()), cpu_cap_min=float(a[:, 7].min()), cpu_cap0=self.cap0[1], cpu_mhz_mean=float(a[:, 6].mean()),
                    emc_mhz_mean=float(a[:, 5].mean()), emc_mhz_max=float(a[:, 5].max()), ram_peak_mb=max(ram) if ram else None)
