# AI 허수아비

밭에서 혼자 일하는 어르신이 쓰러지면 스스로 알아채고, 말을 걸고, 반응이 없으면 도움을 부르는 허수아비.
영상은 기기 안에서만 처리하고 밖으로 보내지 않는다.

- MVP 범위와 완료 기준: [docs/mvp.md](docs/mvp.md)
- 지금 단계: 키트 없이 노트북 웹캠으로 전체 흐름을 확인하는 시제품

## 실행

Python 3.10 이상이 필요하다. 처음 실행할 때 자세 추정 모델(약 8MB)을 내려받는다.

```bash
python3 -m venv .venv
source .venv/bin/activate      # 윈도우: .venv\Scripts\activate
pip install -r requirements.txt
python -m scarecrow.app --fast
```

맥에서는 터미널 앱에 카메라 권한을 허용해야 한다.

| 키 | 동작 |
|---|---|
| `r` | 빨간 버튼: 도와주세요 |
| `g` | 초록 버튼: 괜찮아요 |
| `q` | 종료 |

(영상 창을 클릭한 상태에서 누른다.)

| 옵션 | 뜻 |
|---|---|
| `--fast` | 앉은 자세 3분 → 20초, 휴식 권고 1시간 → 1분, 재질문 5분 → 30초, 자리 비움 5분 → 20초 |
| `--source 영상.mp4` | 웹캠 대신 영상 파일 사용 |
| `--log 기록.csv` | 사건이 일어난 시각 저장 |
| `--save 화면.mp4` | 화면을 영상으로 저장 (웹캠은 10 FPS로 저장돼 재생 속도가 실제와 다를 수 있음) |
| `--model yolo26s-pose.pt` | 다른 자세 추정 모델 사용 |
| `--mute` | 소리 끄기 |

## 5분 확인 순서

온몸이 화면에 들어오게 노트북을 두고 `--fast --log test.csv`로 실행한다.

1. 쪼그려 앉아 손을 움직이며 30초 → 질문하지 않아야 한다.
2. 허리를 굽혀 30초 일하는 척하기 → 질문하지 않아야 한다.
3. 누워서 가만히 있기 → 약 10초 뒤 질문, 다시 10초 뒤 사이렌과 `1번 밭, 쓰러짐 감지`
4. `g` → 사이렌이 멈추고 `1번 밭, 취소`
5. 일어났다가 다시 눕고, 질문을 들은 뒤 팔 흔들기 → 경보 없이 정상으로 돌아와야 한다.
6. `r` → 바로 사이렌과 `1번 밭, 버튼 호출`

3번은 카메라에 옆모습이 보이게 한 번, 머리나 발이 카메라를 향하게 한 번 해 본다. 두 번째 방향은 놓칠 수 있다.

## 구조

| 파일 | 역할 |
|---|---|
| `scarecrow/config.py` | 기준 시간과 임계값 |
| `scarecrow/pose.py` | 영상 → 관절 좌표. 키트에서는 여기를 NPU용으로 교체 |
| `scarecrow/posture.py` | 관절 → 자세, 움직임, 팔 흔들기 |
| `scarecrow/state.py` | 정상 · 확인 · 경보 상태 전이 |
| `scarecrow/pipeline.py` | 위 판정과 상태 전이를 한 흐름으로 묶음 |
| `scarecrow/outputs.py` | 사이렌, 음성, LoRa 알림(지금은 모의 송신) |
| `scarecrow/app.py` | 실행과 화면 표시 |
| `tools/evaluate.py` | 시험 영상 평가 ([촬영 안내](docs/test-plan.md)) |
| `demo/index.html` | 브라우저에서 눌러 보는 동작 모형. 실제 감지는 하지 않음 |

테스트: `python -m pytest`

## 라이선스 참고

자세 추정에 쓰는 [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)는 AGPL-3.0이다.
