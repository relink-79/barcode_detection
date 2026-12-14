# E8 8d: 데스크탑에서 라이브 판정 보기 (Windows 기준)

> 아래 명령의 `py -3`는 `python`으로 바꿔도 됩니다(이 PC처럼 `py`가 없을 때).

Jetson은 판정 이벤트(짧은 글자 한 줄)만 만들고, 그림은 데스크탑의 `live_viewer.py`가 그립니다.
데스크탑이 SSH로 Jetson에 접속해 그 이벤트를 받아 옵니다(데스크탑 → Jetson 방향이라 방화벽·Tailscale 공유 설정과 무관).

## 1. Python 확인

```powershell
py -3 -c "import tkinter; print('ok')"
```

`ok`가 나오면 됩니다(python.org 설치본에는 tkinter가 들어 있습니다). 오류가 나면 그 메시지를 알려 주세요. `py`가 인식되지 않으면 `python`으로 바꿔 입력하세요(아래 모든 명령 동일). macOS/Linux는 `python3`를 씁니다.

## 2. 파일 받기 (Jetson 비밀번호를 묻습니다)

```powershell
scp jetson@100.111.44.108:/home/jetson/cho/bench/exp/live_viewer.py .
scp jetson@100.111.44.108:/home/jetson/cho/bench/results/e8/demo/events_e8_live_r3.jsonl .
```

## 3. 재생 시연 (네트워크 없이, 녹화된 이벤트를 실제 속도로 재생, 약 2분 반)

```powershell
py -3 live_viewer.py --replay events_e8_live_r3.jsonl
```

서가 12줄이 왼쪽 위에서부터 채워지고, 노란 칸(잠정 후보)이 서가가 끝나면 빨강(확정)으로 바뀝니다. 빨리 보려면 `--speed 4`를 붙이세요.

## 4. 라이브 시연

```powershell
py -3 live_viewer.py --ssh jetson@100.111.44.108
```

비밀번호를 물으면 입력합니다. 빈 창이 뜨면 실행 세션에 **"켰다"**고 알려 주세요. 그러면 Jetson에서 주행 1회(약 145초)를 시작하고, 창이 실시간으로 채워집니다.

끝나면 창 맨 위 줄의 **"이벤트 N"** 숫자와 아래쪽 **"확정 오배가 후보 N권"** 숫자를 알려 주세요(이 실행은 측정이 아니라 시연입니다).

- 창 제목에 "연결 끊김"이 뜨면 SSH가 끊긴 것입니다. 창을 닫고 다시 실행하세요.
- 창을 닫으면 Jetson 쪽 수신기도 1초 안에 스스로 끝납니다.

색: 회색 = 정위치, 노랑 = 잠정 후보, 빨강 = 확정 오배가 후보, 보라 = 타서가, 파랑 = 미등록, 점선 = 미확인, 하늘색 테두리 = 카메라 현재 위치.
