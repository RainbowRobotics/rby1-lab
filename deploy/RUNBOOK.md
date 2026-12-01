# RB-Y1 Reach 정책 실기 적용 런북

`rby1_lab`에서 학습한 오른팔 Reach 정책(`Rby1Lab-Deploy-Reach-RBY1-M`)을 RB-Y1에 올리는 절차입니다.
정책은 Model M으로 학습했고, 상체가 같은 Model A에서도 `--robot-model a`로 실행합니다.
이 디렉터리(`deploy/`)는 Isaac Lab 없이 동작하며, 로봇 쪽에서는 NumPy와 `rby1_sdk`만 사용합니다.

> **검증 범위 (2026-10-13).** 실기 Model A v1.2에서 3.0(읽기 전용), 3.2(자세 유지), 3.4(정책 적용)를 실행했고,
> 학습 범위 전체를 쓰는 목표 20개 시퀀스를 두 번 완주했습니다. 결과는 [실기 실행 기록](#실기-실행-기록-2026-10-13)에 있습니다.
> 실행은 개발 PC에서 LAN으로 로봇에 붙여서 했습니다. 3.1(드라이런), 3.3(궤적 재생), 벤더 시뮬레이터 예행(2),
> 로봇 UPC에서의 실행(1), Model M 실기는 아직 하지 않았습니다.
>
> 그 뒤 정책이 목표를 보는 프레임을 `base`에서 `link_torso_5`로 바꿨습니다(계약 버전 2). 정책은 같고, 새 번들로는 실기에서
> 읽기 전용과 드라이런까지만 확인했습니다. 팔을 움직이는 실행은 3.4의 (1)부터 다시 밟습니다.

## 안전 원칙

- 동작 명령을 보내는 모든 단계는 **사람이 로봇 옆에서 비상정지를 쥔 상태로** 실행합니다.
- 런타임의 안전 장치는 비상정지를 대신하지 않습니다. 로봇 제어기는 자체 충돌에 자동 정지하지 않고,
  런타임은 로봇 주변의 사람·물체를 보지 못합니다.
- 한 번에 한 가지만 바꿉니다. 각 단계는 실행 시간이 제한되어 있고, 기록을 검토해 통과한 뒤에만 다음으로 갑니다.
- 고장(fault)은 원인을 확인하기 전에는 리셋하지 않습니다. 런타임은 `--reset-fault`를 주지 않으면 리셋하지 않습니다.
- 그리퍼 프로세스와 다른 제어 프로그램은 시작 전에 모두 끕니다. 명령 스트림은 하나만 있어야 합니다.

## 구성

| 경로 | 내용 |
|---|---|
| `run_reach.py` | 단계별 실행 CLI (`--mode read-only \| dry-run \| hold \| replay \| control`) |
| `rby1_reach_runtime/` | 번들 로드(`contract`), 추론(`policy`), 관측(`observation`), 기구학·링크 간 거리(`kinematics`), 학습 범위(`workspace`), 목표(`targets`), 안전(`safety`), SDK 입출력(`robot_io`), 실행 루프(`session`), 기록(`run_log`), 제어기 모델(`reference_model`) |
| `tools/benchmark_policy.py` | 이 기계에서 추론·기구학 한 번에 걸리는 시간 측정 |
| `tools/analyze_run.py` | 실행 기록을 학습 때 쓴 제어기 모델과 비교 |
| `tests/` | 가짜 로봇으로 도는 테스트 |
| `bundles/<이름>/` | 정책 번들 (`scripts/export_policy.py`가 생성) |
| `targets/` | 목표 시퀀스 (`tools/workspace/build_reach_sequence.py`가 생성). `--target sequence`로 사용 |
| `runs/<시각>_<모드>/` | 실행 기록 (`steps.csv`, `run.json`) |

번들은 `contract.json`(관절 순서, 액션 변환, 제어 값, 파일 체크섬), `policy.npz`, `policy.onnx`, `workspace.npz`(학습 목표 범위),
`trace.npz`(시뮬레이션 기록)로 이루어집니다. 번들 파일은 손으로 고치지 않습니다. 체크섬이 다르면 런타임이 거부합니다.

### 제어 계약

학습 환경과 런타임이 공유하는 값입니다. 실제 값은 번들의 `contract.json`이 기준입니다.

| 항목 | 값 |
|---|---|
| 정책·명령 주기 | 100 Hz. 정책 출력은 목표 포즈에만 의존하므로 주기와 무관하게 같음 (학습은 10 Hz로 결정) |
| `minimum_time` | 0.1 s (매 명령에 실어 보냄) |
| 속도 / 가속도 제한 | 0.5 rad/s / 2.0 rad/s² (매 명령에 실어 보냄) |
| 명령 필터 | `joint_position_command.cutoff_frequency` = 5 Hz (실행 중에만 비영구 적용, 종료 시 원복) |
| `control_hold_time` | 1.0 s (런타임이 멈추면 로봇은 1초 뒤 위치를 유지) |
| 스트림 구성 | 토르소·왼팔은 학습 자세(모두 0 rad)로 매 틱 명령, 오른팔만 정책 목표. 머리·바퀴는 명령하지 않음 |
| 관측 (7) | 목표 포즈 xyz + xyzw를 `link_torso_5`(팔이 달린 링크) 기준으로 바꾼 값. 로봇 상태는 관측하지 않음 |
| 액션 (7) | `q_target = q_work + 0.5 · a`, 학습 관절 한계로 클립. 보내기 직전에 측정 위치 ± 0.1 rad로 클립하므로 먼 목표에는 속도 제한으로 한 걸음씩 접근 |
| 정책의 역할 | 목표 포즈 → 관절 목표. 이동과 정지는 로봇 제어기가 수행. 목표가 그대로면 관절 목표도 그대로라 도착 후 팔은 정지 |
| 손목 포즈 | 기록·오차 계산·학습 범위 판정에만 사용 (`robot.get_dynamics()`로 계산) |
| 목표 프레임 | 연결된 로봇의 `base` 기준 `link_right_arm_6`(손목 링크)의 포즈. 그리퍼 끝이 아님 (그리퍼 장착면은 손목 −z 방향 0.1261 m) |
| 정책 프레임 | `link_torso_5`. 런타임이 토르소에 명령하는 자세로 이 링크의 포즈를 계산해 목표를 변환. 학습 범위도 이 프레임에서 판정 |

### 임피던스 번들 (`control.mode = "impedance"`, 계약 schema 3)

| 항목 | 값 |
|---|---|
| 오른팔 명령 | `JointImpedanceControlCommand`: 강성 900/900/900/500/500/500/1000 N·m/rad, 감쇠비 1.0, 토크 한계 70/70/70/40/15/15/20 N·m (URDF 손목 10/8은 드라이버 포화가 아니며, 롤은 마찰만 4 N·m라 8에서 벤더 시뮬 재생이 포화됨) |
| 토르소·왼팔 | 위치 명령(위와 같음) |
| 생성기 한계 | 위치모드와 같음(0.5 rad/s, 2.0 rad/s², `minimum_time` 0.1 s). 명령 필터는 없음 - `cutoff_frequency` 파라미터를 바꾸지 않음 |
| 기록 | 명령 피드백의 `set_position`(`reference_*`; 로봇 상태의 `target_position`은 측정 위치와 같음), 팔 토크(`torque_*`) |
| 추가 정지 조건 | 피드백 참조와 측정 위치 차이 > 0.03 rad(`impedance_tracking`), 토크 한계 95% 이상 5스텝(`torque_saturation`), 스트림 0.5 s 안에 측정 자세 근처의 참조가 안 옴(`impedance_feedback`; 첫 피드백의 0·쓰레기 참조는 무시) |
| 종료 | 스트림 취소 전에 위치 명령 1회로 팔을 그 자리에 고정 |

현재 번들: `bundles/impedance_finetune_wrist_limits_model_1298`(release 정책을 임피던스 환경에서 300 iteration 미세조정, 2026-10-15;
시뮬 위치 0.61 cm, 자세 2.32°). 벤더 코어 경유로 hold·replay ×1.0·20목표 시퀀스를 마쳤습니다(평가서 7g/7h).

```bash
B=bundles/impedance_finetune_wrist_limits_model_1298; A=192.168.30.1:50051
uv run python run_reach.py --bundle $B --address $A --robot-model a --mode read-only --duration 5
uv run python run_reach.py --bundle $B --address $A --robot-model a --mode dry-run --duration 20
uv run python run_reach.py --bundle $B --address $A --robot-model a --mode hold --duration 10 --move-to-posture --enable-motion
uv run python run_reach.py --bundle $B --address $A --robot-model a --mode replay --replay-scale 0.25 --duration 20 --move-to-posture --enable-motion
uv run python tools/analyze_run.py --bundle $B --run runs/<기록>   # 매 실행 뒤
```

실행 순서는 3.0~3.4와 같습니다. 단계별 추가 확인:

- 3.0 읽기 전용: 출력에 `controller: joint impedance on right_arm, stiffness [...]`가 나오는지.
- 3.2 자세 유지: 위치 → 임피던스 전환 시 오른팔 순간 변위 0.5° 이하, 정지 오차(참조 - 측정)가 arm_1·arm_3에서 0.35° 이하이고 부호가
  중력 처짐 방향인지(`tools/analyze_run.py`의 `final error`).
- 3.3 궤적 재생: `--replay-scale 0.25`부터. `analyze_run.py`의 "generated reference against the controller model" rms 0.002 rad 이하
  (최적 지연 0~12 ms), 추종 오차 p99.9가 시뮬의 2배 이하. **right_arm_6** 속도·토크(`torque_right_arm_6`)가 10 Hz로 커지면
  속도 감시(1 rad/s)가 멈추기 전이라도 다음 배율로 가지 않습니다(벤더 시뮬은 손목 토크 지연 14~16 ms에서 이 발진을 냄; 실기 right_arm_6 임피던스
  스텝은 안정했음). 벤더 시뮬 기록을 분석할 때는 시뮬 로그의 `rtf`를 `--time-scale`로 줍니다.
- 3.4 정책 적용: 목표별 오차가 시뮬 p95 + 0.3 cm / + 1.5° 이하, `impedance_tracking`·`torque_saturation` 정지 없음.
- 로봇 소프트웨어가 바뀌면(읽기 전용 출력의 robot software) 실현 강성 비율이 달라질 수 있습니다. rby1_sysid로 arm_1·arm_3 임피던스
  스텝(약 2분)을 다시 재서 학습값과 10% 이내인지 확인합니다.

### 안전 장치

모두 기본으로 켜져 있고, 위반하면 스트림을 취소하고 종료합니다. 임계값은 `run_reach.py --help`의 "safety thresholds"로 바꿀 수 있습니다.

| 항목 | 기본값 | 동작 |
|---|---|---|
| 관절 목표 범위 | 학습 한계 ∩ 로봇이 보고하는 한계의 95% | 목표를 클립 |
| 목표 선행 제한 | 측정 위치 ± 0.1 rad (학습값. 줄일 수만 있음) | 목표를 클립. 런타임이 멈춰도 관절은 이 거리 이상 가지 않음 |
| 링크 간 최소 거리 | 3 cm (현재 자세와 목표 방향 0.1 rad 앞) | 중단. 로봇의 모델로 계산하고, 명령하는 팔의 링크가 포함된 쌍만 봄 (늘어뜨린 왼팔과 몸통 사이는 3.05 cm라 제외) |
| 추종 오차 | 제어기 기준값과 측정 위치 차 0.3 rad | 중단 |
| 관절 속도 | 1.0 rad/s | 중단 |
| 상태 지연 | 0.1 s | 중단 |
| 루프 지연 | 0.05 s | 중단. 한 스텝이 늦으면 다음 스텝부터 일정을 다시 맞추므로 지연이 쌓이지 않음 |
| 제어 매니저 | `Enabled`가 아님 | 중단 (리셋하지 않음) |
| 목표 포즈 | 학습 범위(뱅크) 밖 | 시작 전에 거부 |
| 시작 자세 | 토르소·왼팔이 학습 자세에서 0.05 rad 이내 (오른팔은 어디서 시작해도 됨). `--hold-current-posture`를 주면 검사하지 않음 | 시작 전에 거부 |
| 로봇 모델 | 모델명이 번들(또는 `--robot-model`)과 같은지, 관절 이름, `link_torso_5` 기준 명령 점(계약 5: 핑거 끝 중점, 2·3: 손목) 포즈가 시뮬레이션과 2 mm / 0.01 rad 이내인지 | 접속 시 거부 |
| 목표 파일의 점 | 시퀀스 파일이 번들과 같은 명령 점(링크와 오프셋) 기준인지. 손목 기준 파일을 핑거 끝 번들에 주면(또는 그 반대) | 시작 전에 거부 |
| 실행 시간 | 최대 600 s, 항상 유한 | — |
| 동작 허용 | `--enable-motion` + 확인 입력(`yes`) | 없으면 명령을 보내지 않음 |

목표 선행 제한은 학습 환경에도 같은 값으로 들어 있습니다. 제어기는 목표가 `v²/(2a)` = 0.0625 rad보다 멀면 어차피
속도 제한으로 움직이므로, 이 제한은 팔을 느리게 하지 않습니다.

## 로봇 모델과 실행 위치

### 프레임

- **명령하는 점은 번들이 정합니다.** 계약 버전 5 번들(2026-11-20 이후)은 그리퍼 핑거 끝 중점(`link_right_arm_6`에서 −z로 0.2616 m,
  `contract.json`의 `command.body_offset`)을, 버전 2·3 번들은 손목 `link_right_arm_6` 원점을 명령합니다. 자세는 둘 다 손목의 자세입니다.
  `--pose`, `--offset`, 오차, `body_*` 기록은 모두 이 점의 값입니다.
- **목표와 기록은 연결된 로봇의 `base` 기준입니다.** `--pose`, `--offset`, 터미널의 오차, `steps.csv`의 `body_*`와 `command_*`,
  `run.json`의 `targets`가 모두 그렇습니다. `base`의 원점은 바닥이고 x가 앞, y가 왼쪽, z가 위입니다.
- **정책은 목표를 `link_torso_5` 기준으로 봅니다.** 팔 관절이 같으면 이 링크 기준 명령 점의 포즈는 토르소 자세와 로봇 모델에 상관없이 같습니다.
  런타임은 시작할 때 `link_torso_5`가 `base`의 어디에 있는지 한 줄로 출력하고, `run.json`의 `policy_frame`에 남깁니다.
- 변환에는 토르소의 측정값이 아니라 **토르소에 명령하는 자세**를 씁니다. 실행 중에 값이 변하지 않으므로 정책 출력도 변하지 않습니다.
- **목표 파일은 자기 프레임과 점을 적어 둡니다.** `targets/`의 시퀀스 파일은 `link_torso_5` 기준이라, 같은 파일이 시뮬레이션과 어느 모델의
  실기에서든 같은 팔 동작을 냅니다. `base` 기준 파일은 연결된 로봇의 `base`로 읽습니다. 지금 `targets/`의 파일은 핑거 끝 중점 기준
  (2026-11-20 재생성)이라 버전 2·3(손목) 번들과는 쓸 수 없습니다. 이전 번들로 시퀀스를 돌리려면 손목 뱅크로 다시 만들어야 합니다
  (`build_reach_bank.py --tool wrist`, 그 뱅크로 `build_reach_sequence.py`).

### 다른 모델의 로봇 (Model A)

번들은 Model M으로 학습했습니다. Model A는 토르소와 팔이 같으므로 같은 번들을 씁니다.
모든 명령에 `--robot-model a`를 붙입니다. 붙이지 않으면 모델명이 달라 접속 단계에서 거부합니다.

- 관절은 번호가 아니라 이름으로 다시 매핑합니다(Model A는 바퀴가 2개라 번호가 다릅니다).
- 번들에 기록된 관절 자세들의 명령 점 포즈를 로봇 자신의 모델로 `link_torso_5` 기준으로 계산해 시뮬레이션과 같은지 확인합니다.
  두 모델은 `base`에서 `link_torso_5`까지의 높이가 16 mm 다르지만, 정책은 `link_torso_5` 기준으로 보므로 보정할 것이 없습니다.
- 로봇의 모델에 상태에 없는 관절(그리퍼 손가락 4개)이 있어 `get_dynamics()`가 실패하면, 로봇의 URDF에서 그 관절을 고정해 기구학을 만듭니다.

### 토르소와 왼팔의 자세

정책은 토르소와 왼팔이 모두 0 rad인 자세에서 학습했습니다. 두 가지 중 하나로 실행합니다.

- `--move-to-posture`: 토르소·양팔을 학습 자세로 옮기고 시작합니다. 확인 입력을 한 번 더 받습니다.
- `--hold-current-posture`: 토르소와 왼팔을 지금 자리에 둔 채 오른팔만 움직입니다. `--move-to-posture`와 함께 주면 자세 이동이 우선합니다.

토르소가 어떤 자세에 있어도 정책은 유효합니다. 다만 다음이 달라집니다.

- **자체 충돌 여유**: 학습 목표의 3 cm 여유는 한 자세에서 계산한 것입니다. 토르소를 숙이거나 비틀면 팔과 하체 사이 거리가 달라지고,
  이때 방어는 런타임의 링크 간 거리 감시뿐입니다. 가짜 로봇에서 토르소를 숙이고 비튼 자세로 전체 범위 시퀀스를 돌리면 10번째 목표로
  가는 길에 `self_collision`으로 멈춥니다.
- **`base` 기준 목표의 범위**: 학습 범위는 토르소를 따라 움직입니다. 같은 `base` 기준 목표가 토르소 자세에 따라 범위 밖이 될 수 있고,
  그러면 시작 전에 거부합니다.
- **검증 범위**: 토르소를 0 rad가 아닌 자세에 두고 팔을 움직이는 실행은 실기에서 한 적이 없습니다. 준비 자세(토르소 0.1, −0.2, 0.1)에서는
  드라이런까지 확인했습니다.

머리와 바퀴의 서보를 켜지 않고 실행하려면 `--servo "^(torso|right_arm|left_arm)_.*"`로 켜져 있어야 하는 관절만 지정합니다.

### 개발 PC에서 LAN으로 실행할 때

로봇 UPC가 아닌 PC에서 로봇의 RPC 포트(50051)에 직접 붙일 수도 있습니다. `python3` 대신 `uv run python`을 씁니다.

- 명령 전송 시간이 UPC보다 길고 들쭉날쭉합니다. 실측은 중앙값 5.5 ms, 99% 17~64 ms, 최대 0.3~1.0초였습니다.
  기본 루프 지연 임계값(0.05초)으로는 수 초 안에 `loop_delay`로 중단되므로 `--max-loop-delay 0.2`를 줍니다.
- 전송이 늦은 스텝만큼 실행이 길어집니다. 80초 분량의 목표가 96~100초 걸렸습니다.
- 로봇은 `control_hold_time` 1.0초 동안 새 명령이 없으면 그 자리에서 위치를 유지합니다. 임계값을 이보다 크게 올리지 않습니다.

## 0. 준비 (개발 PC)

```bash
# rby1_lab 루트에서: 정책을 번들로 내보낸다 (torch 추론과 1e-5 이내로 일치하지 않으면 번들을 만들지 않음)
uv run --extra isaacsim python scripts/export_policy.py --task Rby1Lab-Deploy-Reach-RBY1-M
```

```bash
# deploy/ 에서: 런타임 테스트 (가짜 로봇)
uv run pytest
```

`deploy/` 디렉터리 전체(번들 포함)를 UPC로 복사합니다. UPC에는 패키지를 새로 설치하지 않습니다.

## 1. UPC(Jetson Orin) 확인

```bash
python3 -c "import sys, numpy, rby1_sdk; print(sys.version); print(numpy.__version__, rby1_sdk.__version__)"
```

- Python 3.10 이상, `rby1_sdk` 0.10.x가 필요합니다. 버전이 다르면 진행하지 말고 알려 주세요.
- 전원 모드를 최대 성능으로 둡니다: `sudo nvpmodel -q`로 확인, 필요하면 `sudo nvpmodel -m 0`과 `sudo jetson_clocks`.

```bash
python3 tools/benchmark_policy.py --bundle bundles/<이름> --output benchmark.json
```

- **통과 기준**: 선택한 백엔드의 p99.9가 1 ms 미만. `onnxruntime`이 UPC에 없으면 NumPy로 갑니다.
- 결과에서 가장 빠른 백엔드를 이후 명령에 `--backend`로 줍니다. `benchmark.json`은 보관합니다.

## 2. 벤더 MuJoCo 시뮬레이터에서 전 단계 예행 (선택이지만 권장)

실기와 같은 제어기 프로그램이 도는 벤더 이미지에 주소만 바꿔 붙여 3.0~3.4를 먼저 수행합니다.

```bash
docker run --rm -e DISPLAY=$DISPLAY -v /tmp/.X11-unix:/tmp/.X11-unix -p 127.0.0.1:50062:50051 rainbowroboticsofficial/rby1-sim:0.10.6-m_v1.2
```

- 이후 명령의 `--address`를 `127.0.0.1:50062`로 둡니다. 실기 주소와 헷갈리지 않도록 50051을 쓰지 않습니다.
- 시뮬레이터에는 그리퍼가 없고 물리 모델이 Isaac과 다릅니다. 여기서의 통과 기준은 정확도가 아니라
  **고장·한계 오류·진동 없이 절차가 끝나는가**입니다.
- 2 ms 제어 주기를 엄격히 지켜서 VM에서는 오류가 보고된 적이 있습니다. VM에서 실패하면 일반 리눅스 PC에서 돌립니다.
- 시뮬레이터가 보고하는 관절 한계가 URDF와 다르다는 사례가 있으므로 3.0의 `joint_limits`를 확인합니다.
- 이 단계를 건너뛰면 3.3(궤적 재생)을 반드시 3.4보다 먼저 합니다.

## 3. 실기 단계

아래에서 `ADDR`는 로봇 주소(UPC에서는 보통 `192.168.30.1:50051`), `B`는 번들 경로입니다.
각 실행은 `runs/` 아래에 기록을 남기고, 마지막 줄에 그 경로를 출력합니다.

### 3.0 읽기 전용

```bash
python3 run_reach.py --bundle $B --address $ADDR --mode read-only --duration 5
```

아무것도 보내지 않고 아무것도 바꾸지 않습니다. `report.json`에 로봇·SDK 버전, 관절 이름, 관절 한계, 전체 파라미터,
상태 수신 주기, 현재 자세, 링크 간 최소 거리가 남습니다.

- **통과 기준**
  - 오류 없이 끝난다 (관절 이름·순서와 기구학 검사를 통과했다는 뜻).
  - 상태 수신 주기가 요청값(200 Hz)의 ±5% 이내.
  - `trained_limits_outside_robot_limits`가 비어 있다. 비어 있지 않으면 해당 관절 목표가 로봇 한계로 잘립니다. 알려 주세요.
- **기록해서 알려 줄 것**: `joint_position_command.cutoff_frequency`의 현재값, `control_manager.time_scale`(1.0이어야 학습 조건과 같음),
  `robot_version`, `sdk_version`.

### 3.1 드라이런

```bash
python3 run_reach.py --bundle $B --address $ADDR --mode dry-run --duration 20
```

실제 상태로 관측과 액션을 계산하지만 명령은 보내지 않습니다. 서보가 꺼져 있어도 됩니다.
기본 목표는 "현재 손목 포즈"입니다. 정책은 같은 손목 포즈에 대해 항상 같은 관절 형상을 내는데, 그 형상이 지금 팔의 형상과
같다는 보장은 없습니다. 요약의 `largest_policy_target_distance_rad`가 "정책을 적용하면 관절이 최대 얼마나 움직이는가"입니다.

- **통과 기준**
  - `step_period_ms`의 p99가 11 ms 이하, `step_lateness_ms`의 최대가 5 ms 이하.
  - `state_age_ms`의 p99가 10 ms 이하.
  - `compute_time_ms`의 p99가 2 ms 이하.
  - `largest_policy_target_distance_rad`를 확인한다. 학습 자세에서 1 rad 안쪽이어야 정상이고, 이 값이 3.4의 첫 실행에서
    팔이 움직일 양이다.
- 여기서 재는 것은 계산과 상태 수신뿐입니다. 명령 전송 시간(`send_time_ms`)은 3.2에서 처음 나옵니다.

### 3.2 사전 자세 이동 → 자세 유지

로봇을 알려진 안전한 자세(예: 벤더 준비 자세)에 두고, 팔이 지나갈 공간을 비운 뒤 실행합니다.
사전 자세 이동은 관절 공간 직선 보간이라, 시작 자세에 따라 팔이 몸 가까이를 지날 수 있습니다. 눈으로 지켜봅니다.

```bash
python3 run_reach.py --bundle $B --address $ADDR --mode hold --enable-motion --move-to-posture --duration 5
```

토르소·양팔을 8초 이상에 걸쳐 학습 자세(토르소·왼팔 0 rad, 오른팔 작업 자세)로 옮긴 뒤, 그 자세를 5초간 100 Hz로 스트림합니다. 정책은 계산만 하고 적용하지 않습니다.
전원·서보·제어 매니저가 켜져 있지 않으면 거부합니다. 런타임이 켜게 하려면 `--bring-up`을 추가합니다(확인 입력을 받습니다).

- **통과 기준**
  - `completed`로 끝나고 `controller_idle_after_cancel`이 `true`.
  - `step_period_ms` p99 ≤ 11 ms, `send_time_ms` p99 ≤ 8 ms. 넘으면 100 Hz 루프가 불안정하다는 뜻입니다. 알려 주세요
    (명령 전송을 별도 스레드로 분리하거나 주기를 낮추는 안을 다시 정합니다).
  - 유지 중 관절이 움직이지 않는다: `peak_joint_speed_rad_s` < 0.02.
  - `parameters_not_restored`가 비어 있다.
- 분석: `python3 tools/analyze_run.py --bundle $B --run runs/<기록>` 의 "reference the robot reports" 두 줄을 알려 주세요.
  로봇이 보고하는 `target_position`이 필터된 기준값인지 원 명령인지 여기서 확인됩니다.

### 3.3 궤적 재생 (정책 제외)

시뮬레이션에서 정책이 낸 관절 목표(목표 포즈가 바뀔 때마다 한 번씩 계단처럼 바뀜)를 작업 자세 기준으로 축소해 재생합니다.
정책은 적용하지 않습니다. 로봇이 **이미 알려진 관절 목표**로 어떻게 움직이는지, 학습 때 가정한 제어기 모델과 얼마나 같은지 봅니다.

```bash
python3 run_reach.py --bundle $B --address $ADDR --mode replay --enable-motion --replay-scale 0.25 --duration 20
python3 tools/analyze_run.py --bundle $B --run runs/<기록>
```

`--replay-scale`을 0.25 → 0.5 → 1.0 순으로 올립니다. 매번 분석 결과를 보고 다음으로 갑니다.

- **통과 기준**
  - 고장·중단 없이 끝난다.
  - `peak_joint_speed_rad_s` ≤ 0.55 (명령에 실은 속도 제한 0.5 rad/s가 지켜진다).
  - 목표가 바뀐 뒤 팔이 지나치지 않고 멈춘다: `steps.csv`에서 각 계단 이후 `q_*`가 목표를 넘어갔다 돌아오지 않는다.
  - `analyze_run.py`의 학습값 기준 rms 오차가 0.02 rad 이하.
- 정책은 팔의 움직임에 반응하지 않으므로, 제어기가 모델과 달라도 도착 시간이 달라질 뿐 불안정해지지는 않습니다.
  그래도 속도 제한이 지켜지지 않거나 지나침이 보이면 3.4로 가지 말고 분석 출력을 주세요.

### 3.4 정책 적용

목표를 가까운 것부터 넓혀 갑니다. 매 실행 뒤 기록을 봅니다. 자세(방향) 목표는 위치가 안정된 뒤에 엽니다.

첫 실행에서 팔은 정책이 고른 관절 형상으로 움직입니다. 목표가 "현재 손목 포즈"여도 마찬가지이며, 움직일 양은 3.1에서 확인한 값입니다.
목표 사이의 이동은 관절 공간에서 거의 직선입니다. 경로 위의 자체 충돌은 학습에서 검사하지 않았고, 런타임의 링크 간 거리 감시가 막습니다.

```bash
# (1) 현재 손목 포즈
python3 run_reach.py --bundle $B --address $ADDR --mode control --enable-motion --target current --duration 8

# (2) 중심에서 3 cm
python3 run_reach.py --bundle $B --address $ADDR --mode control --enable-motion --target offset --offset 0 0 0.03 --duration 8

# (3) 한 변 6 cm 사각형 → 10 cm → 20 cm (목표마다 8초)
python3 run_reach.py --bundle $B --address $ADDR --mode control --enable-motion --target square --size 0.03 --duration 40
python3 run_reach.py --bundle $B --address $ADDR --mode control --enable-motion --target square --size 0.05 --duration 40
python3 run_reach.py --bundle $B --address $ADDR --mode control --enable-motion --target square --size 0.10 --duration 40

# (4) 학습 범위에서 무작위: 반경과 기울기를 단계적으로 넓힌다
python3 run_reach.py --bundle $B --address $ADDR --mode control --enable-motion --target random --radius 0.10 --max-tilt 0.2 --count 5 --duration 40
python3 run_reach.py --bundle $B --address $ADDR --mode control --enable-motion --target random --radius 0.20 --max-tilt 0.5 --count 5 --duration 40
python3 run_reach.py --bundle $B --address $ADDR --mode control --enable-motion --target random --radius 0.60 --max-tilt 0.9 --count 5 --duration 40

# (5) 고정 목표 시퀀스: 시뮬레이션과 같은 목표를 같은 간격으로 준다 (작은 걸음 20개 × 3초, 전체 범위 20개 × 4초)
python3 run_reach.py --bundle $B --address $ADDR --mode control --enable-motion --target sequence --target-file targets/reach_sequence_m_right.npz --hold-time 3 --duration 60
python3 run_reach.py --bundle $B --address $ADDR --mode control --enable-motion --target sequence --target-file targets/reach_sequence_m_right_full.npz --hold-time 4 --duration 80
```

목표가 여럿이면 다음 목표로 넘어가기 직전에 `target k/N: position error X cm, orientation error Y deg`를 출력합니다.
시퀀스 파일은 두 가지이고 둘 다 `link_torso_5` 기준입니다. `reach_sequence_m_right.npz`는 걸음이 작고(8~18 cm, 20° 이내),
`reach_sequence_m_right_full.npz`는 학습 범위 전체를 씁니다(걸음 평균 44 cm, 57°, 관절당 최대 1.6 rad).
같은 파일을 시뮬레이션에서 재생한 영상이 `docs/`에 있어 동작을 그대로 비교할 수 있습니다.

실행이 끝나면 팔은 그 자리에서 1초에 걸쳐 멈춥니다. 다음 실행은 팔이 어디에 있든 시작할 수 있습니다
(토르소·왼팔만 학습 자세여야 합니다). 처음 자세로 되돌리려면 `--mode hold --move-to-posture`를 씁니다.

- **통과 기준** (단계마다)
  - `completed`로 끝난다. 중단 사유가 없다.
  - 도착 후 팔이 멈춘다: `steps.csv`의 마지막 1초 동안 `body_x/y/z`의 표준편차가 1 mm 미만, `qd_*`가 0.01 rad/s 미만.
  - `final_position_error_m`, `final_orientation_error_rad`가 시뮬레이션 평가의 95% 값 이내 (README의 학습 결과 표).
    실기의 오차는 시뮬레이션의 오차에 로봇의 기구학 보정 오차가 더해진 값입니다. 정책은 손목 포즈를 되먹임하지 않습니다.
  - `peak_joint_speed_rad_s` ≤ 0.55, `min_link_distance_m` ≥ 0.05.
- 범위 가장자리(반경 0.3 m 이상)는 관절 한계와 자체 충돌 여유가 작습니다. 마지막에, 속도를 확인한 뒤에 엽니다.

## 댄스 (`run_dance.py`, 계약 schema 4)

Model M 전용입니다. 몸(토르소·양팔)과 머리를 관절 위치로, 베이스를 SE(2) 속도로 한 스트림에 보냅니다.
파이프라인은 [docs/dance_pipeline.md](../docs/dance_pipeline.md)에 있습니다. 모든 동작 단계는 사람이 비상정지를 잡고,
확인 질문에 직접 `yes`를 입력해서 진행합니다.

**바닥:** 출발 위치 기준 `--stage-half-size`(기본 ±2 m) 사각형 안이 비어 있어야 합니다. 베이스가 이 범위를 벗어나거나
모션 경로에서 0.5 m 넘게 벗어나면 정지합니다.

| 단계 | 명령 | 통과 기준 |
|---|---|---|
| D0 번들 확인 | `.venv/bin/python tools/check_motion_clearance.py <motion.npz>` | 최소 링크 거리 ≥ 4 cm |
| D1 드라이런 | `run_dance.py --bundle B --address A --mode dry-run --duration 5` | 보내는 것 없음, 루프 지연 p99 ≤ 11 ms |
| D2 자세 유지 | `--mode hold --enable-motion` | 시작 자세 도달, 오도메트리 읽힘 |
| D3 재생 0.25배 | `--mode playback --enable-motion --speed-scale 0.25 --stage-half-size 1.5 1.5` | 완주, 관절 추종 오차 최대 < 0.15 rad, 베이스 오차 < 0.3 m |
| D4 재생 0.5배 → 1.0배 | `--speed-scale 0.5`, `1.0` | 같은 기준, 넘어짐 징후 없음 |
| D5 정책 | `--mode control --enable-motion` (정책 번들) | D4보다 추종 오차가 작음 |
| D6 음악 | `--audio song.mp3 --audio-song-time <s> --audio-latency <s>` | 박수 테스트로 지연 측정 후 맞춤 |

**기록:** 실행마다 `runs/<날짜>_dance-<모드>/`에 세 파일이 남습니다. `run.json`(옵션, 결과, 요약), `steps.csv`(제어 스텝 100 Hz:
측정·목표·참조 관절, 오도메트리, SE2 명령, 링크 거리, 정책 행동), `state.npz`(로봇이 보낸 모든 상태 200 Hz: 위치, 속도, 토크, 모터 전류,
온도, 제어기 기준, 오도메트리, 무게중심, 배터리; 시작 자세 이동·댄스·정지 구간 표시). 끄려면 `--no-state-record`.
요약과 재생용 모션 추출(UPC에서 NumPy만으로 동작):

    python3 tools/analyze_dance_run.py runs/<run>                          # 관절별 최대 속도/URDF, 기준 오차, 토크, 전류, 온도 상승, 최소 링크 거리
    python3 tools/analyze_dance_run.py runs/<run> --export-motion measured.npz   # VM의 tools/dance/render_motion.py로 영상화

**Model A 로봇 (`--robot-model a`):** 토르소·팔·머리가 Model M과 같으므로(torso_0 원점만 16 mm 낮음) 같은 번들을 관절 이름으로
옮겨 실행합니다. 베이스가 다르므로(차동 구동, 옆 이동 불가) `playback`과 `control`은 `--no-base`가 있어야 시작합니다.
로봇이 보고하는 모델과 `--robot-model`이 다르면 연결 단계에서 멈춥니다. 링크 거리 검사는 로봇이 가진 모델을 쓰며, 그리퍼
손가락처럼 상태에 없는 관절은 고정해서 불러옵니다. 베이스 무게와 지지 형태가 달라 전도 여유는 학습과 다르니 0.25배부터 올립니다.

**정책 실행 옵션 (`--mode control`):**
- `--speed-scale 0.05~1`: 모션 시계를 느리게 돌립니다. 정책은 훈련 때처럼 모션 시간 기준 관측을 받고, 관절 보정과
  베이스 속도는 속도 배율만큼 줄여서 보냅니다. 음악(`--audio`)은 1배에서만 씁니다.
- `--no-base`: 베이스는 매 명령 속도 0으로 제자리에 두고 상체만 춥니다. 정책에는 베이스가 경로를 정확히 따른다고
  알려 줍니다(자세 오차 0, 참조 속도). 경로 이탈 검사 대신 무대 범위 검사만 합니다.
- `--policy-ramp-time`(기본 1 s): 정책 보정을 처음 1초에 걸쳐 키웁니다. 학습은 이미 움직이는 상태에서 에피소드를
  시작하므로, 정지 상태에서 보정을 한 번에 주면 팔이 크게 튑니다(가짜 로봇에서 0.1초 만에 충돌 정지).

**best_v1 정책 예행 결과 (2026-11-04, 벤더 MuJoCo, `--freeze-head`):** 0.5배 + `--no-base` 완주(링크 최소 2.3 cm).
0.5배 + 베이스는 8.7초에 손목–가슴 1.9 cm로 정지(정지선 2 cm; 1 cm로 낮추면 완주, 최소 1.7 cm). 1.0배는 정지선 1 cm에서도
5.2초에 left_arm_3 속도가 URDF 한계의 1.15배에 닿아 정지(최소 1.2 cm). 실기는 0.5배 `--no-base`부터 시작합니다.
정지 직후 팔이 가까운 자세에 남으면 다음 실행의 시작 자세 이동도 같은 검사로 멈출 수 있습니다.

**관절 가속 한계:** 댄스 번들은 매 명령에 번들(`contract.json`의 `acceleration_limit`)에 적힌 값을 보냅니다. 2026-11-12 이후의
`crisp` 번들은 토르소 20, 팔·머리 80 rad/s²이고 그 전 번들은 20/40입니다. URDF 값 5/10의 4–8배이고, 이 안무는 URDF 값을
대부분 구간에서 넘습니다. 역동역학 토크는 한계의 0.8배 이하로 계산되지만 80 rad/s²는 실기 검증이 아직 없습니다. 처음에는 D3를
0.25배로 하고, 전류와 진동, 제어기 추종 오차를 보고 나서 올립니다. `crisp` 기준 모션의 D0 최소 링크 거리는 3.6 cm입니다.

**정지 조건(기본값):** 제어기 기준과 관절 차이 0.15 rad(코어는 0.2 rad에서 MajorFault), 관절 속도 URDF 한계의 1.15배,
링크 거리 2 cm, 상태 수명 0.1 s, 루프 지연 50 ms, 무대 이탈, 베이스 경로 이탈 0.5 m. 정지하면 베이스에 속도 0을 보내고
스트림을 취소합니다. 모빌리티 명령의 hold time은 0.3 s라서 런타임이 멈춰도 베이스는 곧 섭니다.

**벤더 시뮬레이터 예행:** `docker run -d --rm --name dance-sim-m -e DISPLAY=:1 -e XAUTHORITY=/tmp/.Xauthority
-v /run/user/1000/gdm/Xauthority:/tmp/.Xauthority:ro -v /tmp/.X11-unix:/tmp/.X11-unix -p 127.0.0.1:50063:50051
rainbowroboticsofficial/rby1-sim:0.10.6-m_v1.2` 후 `--address 127.0.0.1:50063 --bring-up --yes --freeze-head`.
이 시뮬레이터의 머리는 스트림을 따르지 않고 토르소는 과감쇠라서 추종 오차는 참고만 합니다.

## 중단되었을 때

런타임이 스스로 멈추면 `stopped - [코드] 사유`를 출력하고 스트림을 취소합니다. 로봇은 그 자리에서 위치를 유지합니다.

| 코드 | 뜻 | 조치 |
|---|---|---|
| `stale_state` | 상태가 0.1초 넘게 오지 않음 | 네트워크·UPC 부하 확인. 다른 프로세스가 상태 스트림을 쓰는지 확인 |
| `loop_delay` | 제어 스텝이 임계값(기본 50 ms) 넘게 늦음 | UPC 부하·전원 모드 확인. `send_time_ms` 확인. LAN으로 붙인 PC에서는 `--max-loop-delay 0.2` |
| `tracking` | 제어기 기준값과 실제 위치가 0.3 rad 넘게 벌어짐 | 팔이 무언가에 닿았는지 확인. 3.2의 분석 결과와 대조 |
| `joint_speed` | 관절 속도 1 rad/s 초과 | 기록을 주세요. 재시도하지 않습니다 |
| `self_collision` | 링크 간 거리 3 cm 미만(현재 또는 진행 방향) | 목표가 몸 가까이인지 확인. 임계값을 낮추지 않습니다 |
| `control_manager` | 제어 매니저가 `Enabled`가 아님 | 로봇의 고장 원인을 먼저 확인. 원인을 모르면 리셋하지 않습니다 |
| `not_finite` | 상태·액션에 NaN | 기록을 주세요 |
| `posture` | 토르소·왼팔이 학습 자세와 다름 | `--mode hold --move-to-posture` |

- Ctrl-C는 스트림을 즉시 취소합니다. 비상 상황에서는 Ctrl-C가 아니라 **비상정지**를 씁니다.
- 터미널을 닫거나 프로세스를 종료(SIGTERM, SIGHUP)해도 Ctrl-C와 같이 스트림을 취소하고 기록을 남깁니다.
  정리 중에는 신호를 무시하므로 Ctrl-C를 여러 번 눌러도 기록이 끊기지 않습니다.
- 한 스텝이 2초 넘게 끝나지 않으면 어디서 멈췄는지 스택을 터미널에 출력합니다. 그 출력을 보관해 주세요.
- 어떤 경우든 `runs/<기록>/`(`steps.csv`, `run.json`)을 보관해서 전달해 주세요.

## 기록 파일

- `run.json`: 모드, 옵션, 번들 체크섬, 로봇 정보, 목표, 결과(`outcome`), 요약(`summary`), 실행 전 필터 값, 원복하지 못한 파라미터.
- `steps.csv`: 제어 스텝마다 한 줄. `time`, `step_lateness`, `compute_time`, `send_time`, `state_age`, `target_index`,
  `position_error`, `orientation_error`, `link_distance`, 그리고 오른팔 관절별 `q_*`(측정 위치), `qd_*`(측정 속도),
  `reference_*`(로봇이 보고하는 기준값), `target_*`(보낸 목표. 드라이런에서는 정책이 보냈을 목표), `action_*`(정책 출력),
  `body_*`(손목 포즈), `command_*`(목표 포즈).

## 실기 실행 기록 (2026-10-13)

Model A v1.2, 개발 PC에서 LAN으로 실행, 번들 `2026-10-13_12-43-57_release_model_999`(정책이 목표를 `base` 기준으로 보던 계약 버전 1).
기록은 `runs/20261013_*`에 있습니다. 현재 번들 `2026-10-13_12-43-57_release_torso_frame_model_999`는 같은 정책이고, 가짜 로봇에서
같은 시퀀스의 목표별 오차가 아래 기록과 0.01 cm, 0.02° 이내로 같습니다.

| 단계 | 실행 | 결과 |
|---|---|---|
| 3.0 읽기 전용 | 2회 | 통과. 상태 수신 199.8 Hz, `time_scale` 1.0, 학습 한계가 모두 로봇 한계 안. 로봇의 명령 필터는 3.0 Hz |
| 3.1 드라이런 | 하지 않음 | — |
| 3.2 자세 유지 | 1회 | 4.8초 뒤 `loop_delay`(55 ms)로 중단. 유지 중 관절 속도 0.0015 rad/s |
| 3.3 궤적 재생 | 하지 않음 | — |
| 3.4 무작위 목표 | 5회 | 3회는 0.5~7초 뒤 `loop_delay`로 중단. 일정 재동기와 `--max-loop-delay 0.2` 적용 뒤 2회는 46~49초 수행하고 사람이 중단 |
| 3.4 전체 범위 시퀀스 | 3회 | 1회는 68초에 사람이 중단, **2회 완주** |

완주한 두 번(`20261013_164012_control`, `20261013_164607_control`)의 값입니다.

| 항목 | 실기 | 시뮬레이션 | 이 문서의 통과 기준 |
|---|---|---|---|
| 위치 오차 평균 / 최대 | 0.65 cm / 1.64 cm | 0.65 cm / 1.63 cm | 시뮬레이션 95% 값(1.28 cm) 이내: 20개 중 3개가 넘음 (시뮬레이션에서도 같은 3개) |
| 자세 오차 평균 / 최대 | 2.77° / 7.58° | 2.78° / 7.56° | 시뮬레이션 95% 값(5.57°) 이내: 20개 중 1개가 넘음 (시뮬레이션에서도 같은 1개) |
| `peak_joint_speed_rad_s` | 0.63 | 0.50 | ≤ 0.55: **미충족** |
| `min_link_distance_m` | 0.046 | 0.046 (사전 계산) | ≥ 0.05: 미충족 (중단 임계값 0.03보다는 큼) |
| `send_time_ms` 중앙값 / p99 / 최대 | 5.5 / 35~64 / 307~995 | — | p99 ≤ 8: 미충족 (LAN 경유) |
| `compute_time_ms` p99 | 0.8 | — | ≤ 2: 충족 |
| `controller_idle_after_cancel` | `true` | — | 충족 |
| `parameters_not_restored` | 비어 있음 | — | 충족 |

- 목표별로 봐도 시뮬레이션과의 차이는 최대 0.03 cm, 0.07°이고, 두 번의 실행끼리는 0.01 단위까지 같습니다. 오차는 정책이 학습한 사상의 오차이고 실기에서 더해진 것은 없습니다.
- 관절 속도는 모든 `control` 실행에서 0.60~0.63 rad/s가 나왔습니다. 명령에 실은 제한은 0.5 rad/s입니다. 원인은 확인하지 않았고,
  3.3(궤적 재생)과 `tools/analyze_run.py`로 볼 항목입니다.
- 로봇이 보고한 SDK 버전은 15시대 실행에서 0.9.1, 16시대 실행에서 0.10.0입니다. 결과는 같았습니다.

## 알려진 한계와 미확정 사항

- **관절 속도**: 실기에서 측정 관절 속도가 명령 제한 0.5 rad/s를 넘어 0.63 rad/s까지 나옵니다(위 실행 기록). 중단 임계값은 1.0 rad/s입니다.
- **학습 자세**: 시뮬레이션에서 토르소와 왼팔은 0 rad에 머뭅니다(로봇 설정의 준비 자세가 아님). 번들은 이 자세를 기록하고 런타임은
  그대로 따릅니다. 뱅크는 토르소 준비 자세로 만들어져 뱅크의 관절 자세가 닿는 곳과 학습 범위가 3.5 mm 다르며, 테스트가 이 차이를 1 cm 이내로 확인합니다.
- **이전 번들**: 계약 버전 1 번들(`..._release_model_999`)은 실행 기록이 참조해서 남겨 두었지만 현재 런타임은 읽지 않습니다.

- **위치 서보 게인**: 시뮬레이션은 벤더 시뮬레이터의 게인을 썼습니다. 실기와 같다는 근거가 부족해 게인을 ×0.8~1.2로 랜덤화했고, 3.3에서 확인합니다.
- **제어기 모델과의 차이**: 정책은 팔의 상태에 반응하지 않으므로, 실기 제어기의 궤적·필터·지연이 시뮬레이션과 달라도 도착 시간이
  달라질 뿐입니다. 3.3에서 속도 제한과 지나침만 확인합니다.
- **정밀도**: 정책은 손목 포즈 오차를 되먹임하지 않습니다. 도착 정밀도는 정책이 학습한 포즈→관절 사상의 오차(README의 평가 값)와
  로봇의 기구학 보정 오차로 정해지고, 실행 중에 줄어들지 않습니다.
- **관절 형상과 경로**: 같은 손목 포즈에 대해 정책은 항상 같은 관절 형상을 냅니다. 목표 사이의 이동은 관절 공간에서 거의 직선이고,
  경로 위의 자체 충돌은 학습에서 검사하지 않았습니다. 런타임의 링크 간 거리 감시가 유일한 방어입니다.
- **자체 충돌**: 학습 목표(뱅크)는 URDF의 충돌 캡슐로 3 cm 여유를 두고 걸렀고, 런타임이 같은 모델로 매 틱 감시합니다.
  두 겹 모두 URDF 캡슐에 의존합니다. 그리퍼 손가락과 머리는 URDF에 충돌체가 없습니다(뱅크는 머리에 보수적인 구를 추가).
  Isaac에서의 접촉 재현 검증은 하지 못했습니다. 벤더 USD의 충돌체는 인접하지 않은 링크끼리 겹쳐 있어 자체 충돌을 켜면 시뮬레이션이 발산합니다.
- **그리퍼**: 구동하지 않습니다. 시뮬레이션에서는 손가락을 닫힌 위치에 고정한 0.534 kg 하중으로만 넣었습니다.
  로봇에 로드된 모델이 그리퍼를 포함하지 않으면 제어기의 중력 보상이 그만큼 어긋납니다. 3.2에서 자세 유지 중 처짐으로 드러납니다.
- **토르소·왼팔·머리·바퀴**: 토르소와 왼팔은 학습 자세로 매 틱 명령합니다. 머리와 바퀴는 명령하지 않습니다.
- **범위 밖**: 양팔 정책, 그리퍼 구동, 카메라·UI 목표 입력, 이동 베이스.
