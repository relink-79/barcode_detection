# 웹캠 바코드 검출

Windows 웹캠을 실시간 처리합니다. 아래는 Python 3.12를 사용하는 프로젝트 루트 기준 명령입니다.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r .\yolo8vs\requirements.txt
```

가상환경이 이미 있다면 생성 명령은 건너뜁니다. 실행 명령은 다음과 같습니다.

```powershell
.\.venv\Scripts\python.exe .\yolo8vs\main_desktop.py
```

기본 검출 입력 크기는 1280, 최소 신뢰도는 0.15입니다.
모델은 `yolo8vs/models/YOLOV8s_Barcode_Detection.pt`에서 불러옵니다.
모델이 없으면 폴더를 생성하고 그 경로에 자동 다운로드합니다.
다운로드가 중단되면 임시 파일을 제거하고 다음 실행에서 다시 시도합니다.
`cd yolo8vs` 후 `..\.venv\Scripts\python.exe main_desktop.py`로 실행해도 같은 모델을 사용합니다.
작은 바코드 검출을 위해 입력 크기를 높였으므로 기존보다 FPS가 낮아질 수 있습니다.

- 초록색: 바코드 값을 읽었습니다. 값이 화면과 콘솔에 표시되고 알림음이 납니다.
- 주황색: 바코드 위치를 찾았지만 값을 읽지 못했습니다.
- `NO BARCODE FOUND`: 위치도 찾지 못했습니다. 바코드를 더 가까이 비추고 초점을 확인하세요.

설정을 직접 조정할 수도 있습니다.

```powershell
.\.venv\Scripts\python.exe .\yolo8vs\main_desktop.py --imgsz 1280 --conf 0.1
```

`q` / `Esc`: 종료, `c`: 기록 초기화.
