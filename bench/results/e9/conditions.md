# E9 9a. 측정 조건 기록

기록 시각: 2026-12-14 01:31:38 KST (조회만 했다. 보드 설정은 바꾸지 않았다.)
계획서: plans/E9_profile_nd9_20261214.md 단계 1(9a). 출력은 명령 결과 그대로다.

## 1. 보드

### nvpmodel -q

```
NV Power Mode: 15W
0
```

### /etc/nv_tegra_release

```
# R39 (release), REVISION: 2.1, GCID: 46758480, BOARD: generic, EABI: aarch64, DATE: Fri Aug  7 05:54:22 AM UTC 2026
# KERNEL_VARIANT: oot
TARGET_USERSPACE_LIB_DIR=nvidia
TARGET_USERSPACE_LIB_DIR_PATH=usr/lib/aarch64-linux-gnu/nvidia
```

### uname -a

```
Linux jetson 6.8.12-1021-tegra #1 SMP PREEMPT Thu Aug  6 21:56:04 PDT 2026 aarch64 aarch64 aarch64 GNU/Linux
```

### 온라인/가능 코어

```
online=0-5 possible=0-5
```

## 2. CPU 클럭 (조회 시점의 값; 클럭 고정 안 함)

### 코어별 governor·min·max·cur·하드웨어 최대(kHz)

```
cpu0 gov=schedutil min=729600 max=1497600 cur=1497600 cpuinfo_max=1728000
cpu1 gov=schedutil min=729600 max=1497600 cur=1420800 cpuinfo_max=1728000
cpu2 gov=schedutil min=729600 max=1497600 cur=1344000 cpuinfo_max=1728000
cpu3 gov=schedutil min=729600 max=1497600 cur=1497600 cpuinfo_max=1728000
cpu4 gov=schedutil min=729600 max=1497600 cur=729600 cpuinfo_max=1728000
cpu5 gov=schedutil min=729600 max=1497600 cur=1113600 cpuinfo_max=1728000
```

### 사용 가능한 governor

```
ondemand userspace performance schedutil 
```

### GPU devfreq(governor·max·cur, Hz)와 EMC(bwmgr) cur

```
gpu_governor=nvhost_podgov gpu_max=612000000 gpu_cur=306000000
emc_cur=2133000000
```

- jetson_clocks는 sudo가 필요하다(`sudo -n true`: 암호가 필요합니다). 그래서 **클럭 고정 안 함**이다. CPU governor는 schedutil이고 15W 모드의 CPU 상한은 1497.6 MHz(하드웨어 최대 1728 MHz)다.
- 측정마다 코어별 클럭이 달라지므로 `tegrastats.log`(500 ms)에 남은 값이 그 회차의 실제 클럭이다.

## 3. 메모리

### free -m

```
               총계         사용        여분      공유    버퍼/캐시    가용
메모리:         7485        3123         118          29        4497        4362
스  왑:            0           0           0
```

### swapon --show (빈 출력 = 스왑 없음)

```
(rc=0, 줄 수 0)
```

- 실행 하니스(`exp/run_exp.sh`)는 `systemd-run --user --scope -p MemoryMax=4500M -p MemorySwapMax=0` 안에서 `choom -n 1000`으로 돌린다. 메모리가 모자라면 측정 프로세스가 먼저 죽는다.

## 4. 소프트웨어

### Python / OpenCV / numpy / zxing-cpp (venv-lab)

```
python 3.12.3
opencv 5.1.0 | getNumThreads 6 | useOptimized True | getNumberOfCPUs 6
numpy 2.5.5
zxing-cpp: import zxingcpp 에는 버전 속성이 없다(아래 pip 줄이 버전이다)
```

### pip: zxing-cpp, opencv, numpy

```
numpy                  2.5.5
opencv-python          5.1.0.95
zxing-cpp              3.1.1
```

### cv2 빌드 정보 중 스레드·병렬·CPU 최적화 줄

```
  Version control:               5.1.0-dirty
  CPU/HW features:
    Baseline:                    NEON FP16
    Dispatched code generation:  NEON_DOTPROD NEON_FP16 NEON_BF16
    C++ standard:                17
    C++ Compiler:                /opt/rh/gcc-toolset-14/root/usr/bin/c++  (ver 14.2.1)
    C Compiler:                  /opt/rh/gcc-toolset-14/root/usr/bin/cc
  Parallel framework:            pthreads
```

## 5. 측정 방법 (코드에서 확인한 것)

- **전력**: `exp/sensors.py` — INA3221 VDD_IN의 전류×전압을 20 Hz(`period=0.05`)로 읽어 사다리꼴 적분해 에너지(J)를 얻고, 평균 전력은 표본 평균이다. 보드 전체(VDD_IN)이며 프로세스 단독 값이 아니다.
- **tegrastats**: `tegrastats --interval 500`(500 ms)을 측정 구간 동안 띄워 `tegrastats.log`에 남긴다(코어별 CPU%, RAM, GR3D 사용률). 센서 스레드는 측정 프로세스 안에서 같이 돈다.
- **지연(lag) 정의**: `lag` = (해독 완료 시각 − 카메라 도착 시각 `tcap`). `tcap`은 입력 스레드가 30 fps 속도를 맞춘 직후의 `perf_counter()`다. 이동량(`--motion thread`) 계산은 `tcap` **뒤**, 프레임을 넘기기 **전**에 같은 입력 스레드에서 돌아서 `lag`에 포함된다(`wait`가 그만큼 는다). 워커 모드의 해독 완료 = 그 프레임의 마지막 job이 끝난 시각(`job_done`).
- **P95 계산 범위**: `np.percentile(lag, 95)`를 처리된 프레임 전부에 쓴다. **처음 프레임을 빼지 않는다**(워밍업 구간 제외 없음). 대신 측정 시작 전에 `first` 프레임으로 파이프라인을 3번 미리 돌려 워밍업하고 통계를 0으로 되돌린다(`ndp.stats.update`). 즉 워밍업은 측정 밖에서 하고 측정 안에서는 제외하지 않는다.
- **프레임 수·버림**: 입력은 30 fps 실시간 스트림이고 느리면 최신 프레임만 남긴다. 처리 프레임 수와 `drop_pct`는 `summary.json`에 있다.
- **반복**: 설정마다 3회(`--reps`). 회차마다 `exp/run_exp.sh`가 `--reps r`로 불러 이미 r−1회분이 있는 설정은 이어서 한 번만 돈다. 두 설정의 실행 순서는 회차마다 교대한다(r1 A→B, r2 B→A, r3 A→B; `run_queue_e8.sh` 방식). 각 반복 전에 `tj`가 `--cooldown`(기본 58 °C) 이하가 될 때까지 최대 120초 기다리고 시작 온도는 `tj_before`로 남긴다.
- **오염 판정**: 측정 중 단계 0(보드 비움·VS Code 없음·가용 메모리·RustDesk 연결) 깨짐, `oc_events > 0`, `tj_max > 60 °C`, 기준 설정 P95가 범위 밖이면 그 회차를 `results/exp_contaminated/`로 옮기고 다시 돈다(E8과 같음).

## 6. 입력

### 기준 녹화 영상의 해상도·프레임 수

```
frames 4337 | src_fps 30.0 | size 1920 x 1080
```

- 입력은 `camera-20261126-204150-617198.avi`를 30 fps로 실시간처럼 흘려 넣은 것이다. 실제 카메라나 로봇 주행이 아니다(E0~E8 공통).

## 7. 조회 시점의 보드 상태 (참고)

### load average, 온도(m°C)

```
0.43 0.31 0.22 1/846 3090336
cpu-thermal 45312
gpu-thermal 46843
soc0-thermal 45125
soc1-thermal 46500
soc2-thermal 45187
tj-thermal 46968
```

### 보드 작업 프로세스(없어야 함)

```
(출력 끝)
```

### RustDesk TCP 연결(없어야 함; 서비스 프로세스는 상시 떠 있다)

```
0
   2208 /usr/bin/rustdesk --service
3062671 sudo -E XDG_RUNTIME_DIR=/run/user/1000 -u jetson /usr/share/rustdesk/rustdesk --server
3062674 /usr/share/rustdesk/rustdesk --server
3062681 /usr/share/rustdesk/rustdesk --tray
```
