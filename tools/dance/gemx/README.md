# 영상 → 키포인트 (GEM-X 단계)

댄스 파이프라인의 첫 단계입니다. 춤 영상에서 NVIDIA GEM-X로 사람의 전신 동작을 추정하고, 리타게터(`tools/dance/retarget_dance.py`)가
읽는 키포인트 파일(77관절 위치와 관절 프레임 회전, Z-up, 30 fps)을 만듭니다. 전체 흐름은 [`docs/dance_pipeline.md`](../../../docs/dance_pipeline.md)에 있습니다.

**이미 있는 키포인트로 리타게팅·학습만 하려면 이 단계는 설치하지 않아도 됩니다.** 현재 모션의 입력이 `keypoints/`에 들어 있습니다.

| 파일 | 내용 |
|---|---|
| `setup_gemx.sh` | GEM-X 소스(커밋 고정), 전용 Python 환경, 가중치, SOMA-X 자산을 이 폴더에 설치 |
| `run_gemx.sh` | 영상 → `motion.pt` (GEM-X 추론, 고정 카메라, 접촉/IK 후처리) |
| `export_keypoints.py` | `motion.pt` → 키포인트 `.npz` (SOMA-X 정기구학) |
| `versions.txt` | 검증한 환경의 패키지 버전 목록(2026-11-03, `uv pip freeze`) |
| `keypoints/upload_T_F-B7fyTlc_63-75.npz` | 현재 모션(`upload_63-77_crisp_v*`)의 입력. 곡 63–75.1초 구간, 364프레임 |
| `keypoints/upload_T_F-B7fyTlc_63-75_rot.npz` | 같은 구간에 관절 프레임 회전(`rotations`)을 더한 파일. 회귀 골든 G4와 `--hand-frame joint`가 사용 |

## 요구 사항

- NVIDIA GPU와 CUDA 12.8을 지원하는 드라이버. RTX 5090(32 GB)에서 검증했고, 추론 중 GPU 메모리는 5–7 GB를 씁니다.
- 디스크 약 18 GB(Python 환경 9.5 GB, 가중치와 검출기 7.4 GB, SOMA-X 자산 0.1 GB).
- `git`, `curl`, [`uv`](https://docs.astral.sh/uv/).
- 네트워크: `github.com`, `download.pytorch.org`, `pypi.org`, `huggingface.co`, `download.openmmlab.com`. 가중치 저장소는 공개이며 로그인이 필요 없습니다.
- 시스템 패키지는 설치하지 않습니다. ffmpeg은 `imageio-ffmpeg` 휠에 든 실행 파일을 씁니다.

## 설치

```bash
tools/dance/gemx/setup_gemx.sh --dry-run   # 실행할 명령만 출력
tools/dance/gemx/setup_gemx.sh             # 설치 (약 18 GB)
```

끝난 단계는 건너뛰므로 다시 실행해도 됩니다. 내려받다 끊기면 이어받습니다. 설치물(`GEM-X/`, `.venv/`, `bin/`, `weights/`)은 모두
이 폴더 안에 생기고 Git이 추적하지 않습니다. 이 폴더 밖에서 바뀌는 것은 uv의 다운로드 캐시뿐입니다.

고정한 버전: GEM-X 커밋 `4aef1452`(2026-11-02), Python 3.11, torch 2.10.0(cu128), SOMA-X 자산 v0.3.3. 그 밖의 패키지는 GEM-X의
`pyproject.toml`이 정하는 범위에서 설치 시점의 최신이 들어갑니다. 설치가 맞지 않으면 `versions.txt`와 비교하십시오.

## 실행

```bash
cd tools/dance/gemx

# 1. 영상 → motion.pt (60초 이하 구간. 5090에서 영상 1초에 약 7초)
./run_gemx.sh <영상.mp4> outputs/<clip> [--start 초] [--duration 초] [--render]

# 2. motion.pt → 키포인트
WARP_CACHE_PATH=.warp_cache .venv/bin/python export_keypoints.py \
    --input outputs/<clip>/motion.pt --output keypoints/<clip>.npz [--song-time 초] [--end-time 초]

# 3. 리타게팅 (저장소 루트에서, 랩 환경으로)
cd ../../.. && uv run --extra isaacsim python tools/dance/retarget_dance.py \
    --keypoints tools/dance/gemx/keypoints/<clip>.npz --output src/rby1_lab/assets/data/motions/<clip>.npz
```

- `--render`는 추정 결과를 원본 영상 위(`render/overlay.mp4`)와 고정 시점(`render/world.mp4`)으로 그립니다. CPU 렌더러여서 추론만큼
  더 걸립니다. 새 영상은 한 번 그려서 추정이 맞는지 확인하십시오.
- `--song-time`은 첫 프레임의 곡 시각(음악 동기용 기록), `--end-time`은 그 시각 뒤를 잘라냅니다.
- 촬영 규격(고정 카메라, 정면 전신, 한 명)은 `docs/dance_pipeline.md`의 '촬영 규격'을 따릅니다.

들어 있는 키포인트를 만든 명령(원본 영상과 `motion.pt`는 저장소에 없습니다):

```bash
./run_gemx.sh clips/upload_T_F-B7fyTlc/cut_63-77.mp4 outputs/upload_T_F-B7fyTlc_63-77
WARP_CACHE_PATH=.warp_cache .venv/bin/python export_keypoints.py \
    --input outputs/upload_T_F-B7fyTlc_63-77/motion.pt \
    --output keypoints/upload_T_F-B7fyTlc_63-75_rot.npz --song-time 63 --end-time 12.1
```

12.1초에서 자른 것은 댄서가 12.2초부터 한 바퀴 돌기 때문입니다. 이 명령을 2026-12-14에 다시 실행한 결과는 저장된 파일과 회전·시각·접촉
값이 같고 위치가 5e-7 m 이내로 같았습니다(GPU 연산 순서 차이).

## 키포인트 파일 형식

| 항목 | 형태 | 내용 |
|---|---|---|
| `fps` | 스칼라 | 30.0 |
| `times` | (T,) | 첫 프레임부터의 시각 [s] |
| `joint_names` | (77,) | SOMA-X 관절 이름(`Hips`, `Chest`, `LeftArm`, `LeftForeArm`, `LeftHand`, ...) |
| `positions` | (T, 77, 3) float32 | 관절 위치 [m]. Z-up: x' = x_gem, y' = −z_gem, z' = y_gem. 카메라를 향한 댄서의 정면은 +y' |
| `rotations` | (T, 77, 3, 3) float32 | 각 관절 프레임의 월드 회전, 같은 Z-up 좌표계 (`_rot` 파일에만 있음) |
| `static_contact_logits` | (T, 6) | 접촉 로짓: 왼 발목, 왼발, 오른 발목, 오른발, 왼 손목, 오른 손목 |
| `metadata` | JSON 문자열 | 원본 경로, 추정기, 좌표 규약, 곡 시각, 자른 구간 |

## 라이선스 규칙 (상업용)

| 사용 | 사용하지 않음 |
|---|---|
| GEM-X 코드(Apache-2.0)와 가중치(NVIDIA Open Model License, 상업 사용 명시) | SMPL, SMPL-X, MANO 모델 파일(비상업 라이선스) |
| SOMA-X 자산 v0.3.3(Apache-2.0) | GVHMR(비상업) |
| YOLOX HumanArt onnx(OpenMMLab 배포), GEM-X 번들의 ViTPose | ViPE 이동 카메라 추정기(의존 모델이 CC BY-NC), EgoHand-v1(승인제) |

- `setup_gemx.sh`는 위 '사용' 열의 것만 받습니다. GEM-X의 `hand`, `benchmark`(smplx), `train` 추가 항목은 설치하지 않습니다.
- ViPE가 없으므로 카메라 모드는 `static`입니다. 카메라가 움직이는 영상은 지원하지 않습니다.
- 가중치와 자산은 이 저장소에 넣지 않고 각 배포처에서 직접 받습니다. 재배포하려면 각 라이선스를 다시 확인하십시오.
- 음원과 안무의 사용 허락은 이 규칙과 별개이며 따로 받아야 합니다.

## 알려진 사항

- 추론 시간의 약 75 %는 CPU에서 도는 사람 검출기(YOLOX-X, ONNX Runtime)입니다. `onnxruntime-gpu`로 바꾸면 줄어들지만 시험하지 않았습니다.
- GEM-X의 월드 좌표계는 첫 프레임의 중력 정렬 좌표계이며 실제 무대 위치와 묶여 있지 않습니다. 이동 거리는 단안 추정값입니다.
- 설치 스크립트 전체를 빈 폴더에서 끝까지 실행해 본 적은 없습니다(2026-12-14 기준). 명령은 2026-11-03 설치 기록과 같고, `--dry-run`
  출력과 내려받기 주소·고정 커밋의 유효성만 확인했습니다. `run_gemx.sh`와 `export_keypoints.py`는 기존 설치로 실행을 확인했습니다.
