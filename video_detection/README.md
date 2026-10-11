# 영상 바코드 검출

프로젝트 루트의 `video/` 폴더에 있는 영상을 이름순으로 읽어 바코드를 검출합니다.
웹캠을 사용하지 않습니다. `.venv`와 `yolo8vs`의 바코드 엔진·모델을 공유합니다.

## 설치 및 실행

프로젝트 루트에서 실행합니다. 기존 웹캠 실행 환경이 있다면 바로 실행할 수 있습니다.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\yolo8vs\requirements.txt
.\.venv\Scripts\python.exe .\video_detection\main.py
```

`video_detection` 폴더에서 `..\.venv\Scripts\python.exe main.py`로 실행해도 됩니다.
기본 모델은 `yolo8vs/models/YOLOV8s_Barcode_Detection.pt`입니다.
모델이 없으면 해당 위치에 자동 다운로드합니다.

- 초록색 박스: 바코드 값을 읽음. 콘솔과 CSV에 결과를 기록합니다.
- 주황색 박스: 위치 검출 성공, 값 읽기 실패.
- `q` / `Esc` / 창 닫기: 전체 종료. `n`: 다음 영상.
- 결과: `video_detection/results/<영상 이름>.scans.csv`. 같은 바코드 값은 영상마다 처음 읽은 위치와 시간만 기록합니다.
- 같은 영상의 CSV는 재실행 시 덮어씁니다. 별도 보관하려면 `--output`을 지정하세요.

지원 확장자: `.mp4`, `.avi`, `.mov`, `.mkv`, `.wmv`, `.m4v`, `.webm`.
하위 폴더는 검색하지 않습니다. 모든 프레임을 처리하므로 재생 속도는 모델 처리 속도에 따라 달라집니다.

## 옵션

```powershell
# 특정 영상만 처리 (상대 경로는 프로젝트 루트 기준)
.\.venv\Scripts\python.exe .\video_detection\main.py --source "video/연속촬영.mp4"

# 창 없이 처음 30프레임만 테스트
.\.venv\Scripts\python.exe .\video_detection\main.py --no-preview --max-frames 30

# 별도 모델과 결과 폴더 사용
.\.venv\Scripts\python.exe .\video_detection\main.py --model "video_detection/models/custom.pt" --output "video_detection/results/custom"
```

별도 모델은 Ultralytics로 로드할 수 있고 `barcode` 클래스가 있어야 합니다.
다른 모델 방식이나 클래스 이름을 사용하려면 영상 코드와 함께 엔진도 별도로 수정해야 합니다.
검출 입력 크기와 신뢰도는 `--imgsz 1280 --conf 0.15`로 조정합니다.
