# RB-Y1 Reach 정책 실기 적용 런북

`rby1_lab`에서 학습한 오른팔 Reach 정책(`Rby1Lab-Deploy-Reach-RBY1-M`)을 RB-Y1에 올리는 절차입니다.
정책은 Model M으로 학습했고, 상체가 같은 Model A에서도 `--robot-model a`로 실행합니다.
이 디렉터리(`deploy/`)는 Isaac Lab 없이 동작하며, 로봇 쪽에서는 NumPy와 `rby1_sdk`만 사용합니다.

> **검증 범위 (2026-10-13).** 실기 Model A v1.2에서 3.0(읽기 전용), 3.2(자세 유지), 3.4(정책 적용)를 실행했고,
> 학습 범위 전체를 쓰는 목표 20개 시퀀스를 두 번 완주했습니다. 결과는 [실기 실행 기록](#실기-실행-기록-2026-10-13)에 있습니다.
> 실행은 개발 PC에서 LAN으로 로봇에 붙여서 했습니다. 3.1(드라이런), 3.3(궤적 재생), 벤더 시뮬레이터 예행(2),
> 로봇 UPC에서의 실행(1), Model M 실기는 아직 하지 않았습니다.
>
> 위 실행은 이전 번들 기준입니다(`2026-10-13_12-43-57_release_model_999`, 계약 버전 1, 커밋 `2766e52`에 있음).
> 그 뒤 정책이 목표를 보는 프레임을 `base`에서 `link_torso_5`로 바꿨습니다(계약 버전 2, 이전 번들
> `2026-10-13_12-43-57_release_torso_frame_model_999`, 커밋 `2766e52`에 있음). 정책은 같고, 그 번들로는 실기에서
> 읽기 전용과 드라이런까지만 확인했습니다.
>
> **현재 번들 (2026-12-14).** 저장소의 Reach 번들은 둘입니다.
>
> | 제어 | 번들 | 계약 | 명령하는 점 | 검증 |
> |---|---|---|---|---|
> | 관절 위치 | `bundles/2026-11-20_06-41-48_tcp_continue_model_1498` | 버전 5 | 그리퍼 핑거 끝 중점 | 시뮬레이션 검증(가짜 로봇 테스트). 실기 미실행 |
> | 관절 임피던스 | `bundles/impedance_finetune_wrist_limits_model_1298` | 버전 3 | 손목 `link_right_arm_6` 원점 | 시뮬레이션 검증([임피던스 번들](#임피던스-번들-controlmode--impedance-계약-schema-3)). 실기 기록은 저장소에서 확인하지 못함 |
>
> 위치 번들은 2026-10-13 실기의 정책과 다른 정책이고 명령하는 점도 다릅니다. 실기에서는 3.0(읽기 전용)부터 순서대로 다시 밟습니다.
> `targets/`의 시퀀스 파일은 위치 번들과만 맞습니다.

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
| `runs/<시각>_<모드>/` | 실행 기록 (`steps.csv`, `run.json`). git에는 넣지 않음(`.gitignore`) |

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
| 명령 점의 포즈 | 기록·오차 계산·학습 범위 판정에만 사용 (`robot.get_dynamics()`로 계산) |
| 목표 프레임 | 연결된 로봇의 `base` 기준 명령 점의 포즈. 명령 점은 번들이 정함([프레임](#프레임)): 현재 위치 번들(계약 버전 5)은 그리퍼 핑거 끝 중점, 임피던스 번들(버전 3)은 손목 `link_right_arm_6` 원점(그리퍼 끝이 아님. 그리퍼 장착면은 손목 −z 방향 0.1261 m) |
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

현재 임피던스 번들: `bundles/impedance_finetune_wrist_limits_model_1298`(release 정책을 임피던스 환경에서 300 iteration 미세조정, 2026-10-15;
시뮬 위치 0.61 cm, 자세 2.32°). 벤더 코어 경유로 hold·replay ×1.0·20목표 시퀀스를 마쳤습니다.
저장소에 있는 임피던스 번들은 이것 하나입니다.

- **release 정책**: 이전 번들 `2026-10-13_12-43-57_release_model_999`, `2026-10-13_12-43-57_release_torso_frame_model_999`의 정책입니다
  (커밋 `2766e52`에 있음).
- **검증 범위**: 시뮬레이션 검증입니다. "벤더 코어 경유"는 벤더 시뮬레이터의 코어에 이 런타임을 붙인 리허설입니다. 실기에서 이 번들을
  실행한 기록은 저장소에서 확인하지 못했습니다.
- **명령하는 점**: 이 번들은 손목 `link_right_arm_6` 원점을 명령합니다(계약 버전 3). `targets/`의 시퀀스 파일은 핑거 끝 기준이라
  3.4의 (5)는 시작 전에 거부됩니다. (1)~(4)는 그대로 쓰고, `--pose`, `--offset`과 오차는 손목 원점의 값입니다.

> **주의: `right_arm_6` 토크 한계와 코어 버전.** 이 번들은 `right_arm_6`에 토크 한계 20을 명령합니다.
>
> - rby1 코어 dev `4cea75c`(2026-11-30, arm_6 토크 상수를 실제 값 0.0414 N·m/A로 고침)부터는 이 20이 실제 20 N·m입니다.
> - 그 전 코어는 예전 상수(0.0837 N·m/A, 실제의 2.02배)로 환산합니다. 같은 명령이 약 9.9 N·m(0.4946 × 20)만 허용한 것으로 봅니다.
>   이 값은 추정이고 측정하지 않았습니다.
> - 이 번들의 검증(위 리허설, 2026-10-15)은 `4cea75c` 이전 코어에서 했습니다. `4cea75c` 이후 코어에서 실행한 기록은 확인하지 못했습니다.
>   벤더 시뮬레이터의 코어가 예전 상수로 환산했는지도 저장소에서 확인하지 못했습니다.
> - 그래서 `4cea75c` 이후 코어의 로봇에서는 같은 명령이 이전 코어의 로봇보다 약 2배의 `right_arm_6` 토크를 허용합니다. 3.2·3.3에서
>   `torque_right_arm_6`을 먼저 확인하고 배율을 올립니다. 읽기 전용 출력의 `robot software`로 코어 커밋을 알 수 있는지는 확인하지 못했습니다.
>   로봇 관리자에게 코어 버전을 확인합니다.
> - `left_arm_6`도 코어의 토크 상수는 같습니다. 이 번들은 오른팔만 임피던스로 명령합니다.
> - 런타임이 받는 상한(`ARM_TORQUE_LIMITS`)의 arm_6 값 44와 시뮬레이션의 `right_arm_6` 값(위 표의 마찰 4 N·m 포함)은 예전 단위입니다
>   (실제는 ×0.4946).
>
> 근거: `tools/workspace/gravity_caps.py` 상단 docstring, `deploy/rby1_reach_runtime/contract.py`의 `ARM_TORQUE_LIMITS`,
> `src/rby1_lab/assets/robots/rby1.py` 상단 docstring, [docs/urdf_update_plan.md](../docs/urdf_update_plan.md) 11절 "자산·구동기 후속 변경".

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
  속도 감시(1 rad/s)가 멈추기 전이라도 다음 배율로 가지 않습니다(벤더 시뮬은 손목 토크 지연 14~16 ms에서 이 발진을 냄). 벤더 시뮬 기록을 분석할 때는 시뮬 로그의 `rtf`를 `--time-scale`로 줍니다.
- 3.4 정책 적용: 목표별 오차가 시뮬 p95 + 0.3 cm / + 1.5° 이하, `impedance_tracking`·`torque_saturation` 정지 없음.
- 로봇 소프트웨어가 바뀌면(읽기 전용 출력의 robot software) 실효 강성 비율이 달라질 수 있습니다. 식별 도구(이 저장소에 없음)로 arm_1·arm_3 임피던스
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

- **명령하는 점은 번들이 정합니다.** 계약 버전 5 번들(2026-11-20 이후, 현재 위치 번들)은 그리퍼 핑거 끝 중점(`link_right_arm_6`에서 −z로 0.2616 m,
  `contract.json`의 `command.body_offset`)을, 버전 2·3 번들(현재 임피던스 번들은 버전 3)은 손목 `link_right_arm_6` 원점을 명령합니다. 자세는 둘 다 손목의 자세입니다.
  `--pose`, `--offset`, 오차, `body_*` 기록은 모두 이 점의 값입니다.
- **목표와 기록은 연결된 로봇의 `base` 기준입니다.** `--pose`, `--offset`, 터미널의 오차, `steps.csv`의 `body_*`와 `command_*`,
  `run.json`의 `targets`가 모두 그렇습니다. `base`의 원점은 바닥이고 x가 앞, y가 왼쪽, z가 위입니다.
- **정책은 목표를 `link_torso_5` 기준으로 봅니다.** 팔 관절이 같으면 이 링크 기준 명령 점의 포즈는 토르소 자세와 로봇 모델에 상관없이 같습니다.
  런타임은 시작할 때 `link_torso_5`가 `base`의 어디에 있는지 한 줄로 출력하고, `run.json`의 `policy_frame`에 남깁니다.
- 변환에는 토르소의 측정값이 아니라 **토르소에 명령하는 자세**를 씁니다. 실행 중에 값이 변하지 않으므로 정책 출력도 변하지 않습니다.
- **목표 파일은 자기 프레임과 점을 적어 둡니다.** `targets/`의 시퀀스 파일은 `link_torso_5` 기준이라, 같은 파일이 시뮬레이션과 어느 모델의
  실기에서든 같은 팔 동작을 냅니다. `base` 기준 파일은 연결된 로봇의 `base`로 읽습니다. 지금 `targets/`의 파일은 핑거 끝 중점 기준
  (2026-11-20 재생성)이라 버전 2·3(손목) 번들과는 쓸 수 없습니다. 손목 기준 번들(지금 트리에서는 임피던스 번들)로 시퀀스를 돌리려면
  손목 뱅크로 다시 만들어야 합니다(`build_reach_bank.py --tool wrist`, 그 뱅크로 `build_reach_sequence.py`).
  두 도구는 같은 뱅크 파일(`src/rby1_lab/assets/data/robots/rby1/workspace/reach_bank_m_right.npz`)을 쓰고 읽으므로, 이 순서는 학습에 쓰는
  핑거 끝 뱅크를 덮어씁니다. 시퀀스는 `--output`으로 다른 이름에 쓰고, 끝나면 뱅크 파일을 git에서 되돌립니다. 이 절차는 2026-12-14
  문서 갱신 때 다시 실행해 보지 않았습니다.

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
  댄스(`run_dance.py`)는 이때 스케줄 슬립 한계도 그 2배(0.4초)가 됩니다.
- 전송이 늦은 스텝만큼 실행이 길어집니다. 80초 분량의 목표가 96~100초 걸렸습니다.
- 로봇은 `control_hold_time` 1.0초 동안 새 명령이 없으면 그 자리에서 위치를 유지합니다. 임계값을 이보다 크게 올리지 않습니다.

## 0. 준비 (개발 PC)

```bash
# rby1_lab 루트에서: 정책을 번들로 내보낸다 (torch 추론과 1e-5 이내로 일치하지 않으면 번들을 만들지 않음)
uv run --extra isaacsim python scripts/export_policy.py --task Rby1Lab-Deploy-Reach-RBY1-M
```

```bash
# deploy/ 에서: 런타임 테스트 (가짜 로봇). 기본은 위치 번들, 환경 변수를 주면 임피던스 번들로 돈다
uv run pytest
RBY1_REACH_BUNDLE_MODE=impedance uv run pytest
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
위치 번들은 `B=bundles/2026-11-20_06-41-48_tcp_continue_model_1498`, 임피던스 번들은 "임피던스 번들" 절의 값을 씁니다.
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
`reach_sequence_m_right_full.npz`는 학습 범위 전체를 씁니다(걸음 25~59 cm, 평균 43 cm, 49°).
`docs/`의 시퀀스 재생 영상은 2026-10-13에 이전 번들과 당시의 손목 기준 시퀀스로 만든 것이라(이전 번들 기준), 지금 파일의 동작과 다릅니다.

실행이 끝나면 팔은 그 자리에서 1초에 걸쳐 멈춥니다. 다음 실행은 팔이 어디에 있든 시작할 수 있습니다
(토르소·왼팔만 학습 자세여야 합니다). 처음 자세로 되돌리려면 `--mode hold --move-to-posture`를 씁니다.

- **통과 기준** (단계마다)
  - `completed`로 끝난다. 중단 사유가 없다.
  - 도착 후 팔이 멈춘다: `steps.csv`의 마지막 1초 동안 `body_x/y/z`의 표준편차가 1 mm 미만, `qd_*`가 0.01 rad/s 미만.
  - `final_position_error_m`, `final_orientation_error_rad`가 시뮬레이션 평가의 95% 값 이내 (README의 평가 결과 표).
    그 표는 이전 번들 기준(`2026-10-13_12-43-57_release_model_999`, 손목 기준, 커밋 `2766e52`에 있음)입니다. 현재 위치 번들의
    평가 값은 저장소 문서에서 확인하지 못했습니다. 실기 실행 전에 `scripts/evaluate_reach.py`로 재서 기준을 정합니다
    (체크포인트는 작성자 PC의 `logs/`에 있음. 내부 기록, 저장소에 없음).
    실기의 오차는 시뮬레이션의 오차에 로봇의 기구학 보정 오차가 더해진 값입니다. 정책은 손목 포즈를 되먹임하지 않습니다.
  - `peak_joint_speed_rad_s` ≤ 0.55, `min_link_distance_m` ≥ 0.05.
- 범위 가장자리(반경 0.3 m 이상)는 관절 한계와 자체 충돌 여유가 작습니다. 마지막에, 속도를 확인한 뒤에 엽니다.

## 댄스 (`run_dance.py`, 계약 schema 4)

이 절은 2026-12-28 저장소의 `run_dance.py`, 쇼 프로그램(`show_agent.py`, `show_console.py`)과 댄스 도구(`tools/`)를 설명합니다.
2026-12-02 뒤로 바뀐 것은 네 가지입니다: `tools/make_playback_bundle.py`의 기본 제어 블록(arm_3 명령 가속 60 rad/s², 2026-12-09),
`tools/fake_rehearsal.py`(2026-12-14 추가), 런타임의 하드웨어 버전 검사(2026-12-27, 아래 "하드웨어 버전 검사"), 그리고 예약 시작과 쇼
프로그램(2026-12-28, 아래 "쇼: 음악과 함께 시작"). `run_dance.py`를 직접 실행할 때 보내는 명령은 2026-12-02 런타임과 같습니다
(예약 시작을 더하기 전의 런타임과 가짜 로봇에서 명령과 `steps.csv`를 대조함, 2026-12-28).
이 동작을 바꾸는 코드 변경은 같은 단계에서 이 절도 고칩니다.
UPC에는 이 `RUNBOOK.md`를 `run_dance.py`, `show_agent.py`, `rby1_reach_runtime/`, `tools/`와 함께 올립니다. 이전 런타임이 깔린 로봇(1.80 UPC는
2026-11-13 런타임)에서는 그 런타임과 함께 올라간 이전 RUNBOOK이 맞습니다. 바뀐 파일만 골라 올릴 때는 2026-12-01·02에 새로 생긴
`rby1_reach_runtime/stop_signals.py`(신호 처리)와 `rby1_reach_runtime/dance_command_law.py`(명령 법칙: 스텝마다 보내는 관절 목표와
베이스 속도, 정책 관측의 계산)를 빠뜨리지 않습니다. 하나라도 없으면 `dance_session.py`를 불러오지 못해 어떤 모드도 시작하지 않습니다.
올린 뒤 UPC에서 `python3 run_dance.py --help`가 도움말을 내면 댄스 런타임 모듈이 모두 있는 것입니다(`rby1_sdk`는 연결할 때 불러옴).
쇼에 더 필요한 파일과 운영 PC에 둘 파일은 아래 "쇼: 음악과 함께 시작"의 "복사할 것"에 있습니다.
이 절의 `python3`는 `rby1_sdk`와 NumPy가 있는 파이썬입니다. UPC의 시스템 파이썬에 `rby1_sdk`가 없으면 그것이 설치된 환경의
파이썬으로 바꿔 씁니다(로봇 1.30의 UPC는 `~/miniforge3/envs/umi/bin/python`, 2026-12-11). 확인: `python3 -c "import rby1_sdk"`.
새로 내보낸 정책 번들은 그 번들을 내보낸 저장소의 런타임과 함께 올립니다(아래 "정책 번들과 런타임").

번들은 Model M용입니다. Model A 로봇에서는 같은 번들로 토르소·팔·머리만 `--robot-model a --no-base`로 춥니다(아래 "Model A 로봇").
번들은 만든 하드웨어 버전(v1.2 또는 v1.3)의 로봇에서만 실행됩니다(아래 "하드웨어 버전 검사").
몸(토르소·양팔)과 머리를 관절 위치로, 베이스를 SE(2) 속도로 한 스트림에 보냅니다.
파이프라인은 [docs/dance_pipeline.md](../docs/dance_pipeline.md)에 있습니다. 모든 동작 단계는 사람이 비상정지를 잡고,
확인 질문에 직접 `yes`를 입력해서 진행합니다. 질문을 모두 건너뛰는 `--yes`는 시뮬레이터용입니다. hold·playback·control에서는
루프백 주소(`127.0.0.1`, `localhost`, `[::1]`)에서만 받고, 다른 주소면 연결하기 전에 종료 코드 2로 끝납니다. 드라이런은 묻는 것이
없어 그대로 받습니다. 로봇의 포트를 루프백으로 포워딩하면 이 검사를 지나므로 그렇게 쓰지 않습니다.

> **검증 범위 (실행 기록 `deploy/runs/`, 내부 기록이며 저장소에는 없음).** 이 절의 런타임(2026-12-01: 신호 처리, 시작 자세 관문,
> 스케줄 슬립, outcome `error`, `--yes` 제한; 2026-12-02: 정책의 베이스 속도 소스 검사, 첫 결정의 베이스 속도 관측 0, 명령 법칙을
> `dance_command_law.py`로 분리)은 가짜 로봇 테스트와 아래 첫 항목의 실기 실행(control 모드)까지 했습니다. 이 런타임의 playback·hold
> 모드, 기본 정지선으로 한 실행, 벤더 시뮬레이터 실행은 아직 없습니다(미실행). 2026-12-27에 더한 하드웨어 버전 검사는 가짜 로봇
> 테스트까지만 했습니다(실기 미실행). 2026-12-28에 더한 예약 시작과 쇼 프로그램도 가짜 로봇 테스트와 헤드리스 브라우저까지만
> 했습니다(실기 미실행, 아래 "쇼: 음악과 함께 시작"). 명령 법칙 분리는 보내는 명령을 바꾸지 않습니다
> (가짜 로봇의 명령 골든과 v15 가짜 리허설의 `steps.csv`가 분리 전과 같음). 둘째 항목부터는 이전 런타임으로 한 실행입니다.
>
> - **로봇 1.30 (Model M), 정책 번들 `dance_upload_63-77_crisp_v17`, 2026-12-11, 이 절의 런타임:** control 0.5배 1회와 1.0배 5회를
>   모두 완주했습니다. 전부 `--joint-speed-factor 2.0`으로 한 소유자 실행이고, 기본 정지선(1.15배)으로 한 실행은 없습니다.
>   1.0배에서 최소 링크 거리 2.65–2.70 cm(정지선 2 cm), `left_arm_3` 속도가 URDF 속도의 1.20배, 제어기 기준 오차 최대 0.050 rad였습니다.
>   이 로봇에 CAN 드라이버 패치(아래 '전제')가 있는지는 확인하지 못했습니다. 재생 번들 `dance_upload_63-77_crisp_v8_playback`은
>   실기에서 실행하지 않았습니다.
> - **로봇 1.60 (Model M), 재생 번들 `dance_upload_63-77_crisp_v6_playback`:** 2026-11-23(구동기 CAN 드라이버 패치 전) 0.25배 완주,
>   0.8배 2회 완주, 0.9·0.93·1.0배는 0.2–0.6초에 `[joint_speed]`(right_arm_3)로 정지. 2026-11-24(10:33 패치 뒤) 0.9배는 기본
>   정지선으로 2회 완주(left_arm_3가 URDF 속도의 1.13–1.14배, 정지선 1.15배), 1.0배는 기본 정지선에서 정지하고
>   `--joint-speed-factor` 1.4와 1.8에서 각 2회 완주(최소 링크 거리 2.64–2.69 cm).
> - **같은 로봇, 정책 번들 `dance_upload_63-77_crisp_v15` (2026-11-24):** 0.7배 완주(정지선 1.4배, 최대 속도 URDF의 0.84배),
>   1.0배는 정지선 1.4배에서 5.3초에 `[joint_speed]`(left_arm_3)로 정지, 2.0배에서 2회 완주(최소 링크 거리 2.04/2.28 cm, 정지선 2 cm).
>   기본 정지선으로 한 정책 실행은 없습니다.
> - **로봇 1.40 (Model A), 2026-11-04, `--no-base`:** 이전 기준 모션의 재생 번들 `dance_upload_63-77_chest_pelvis_roll_playback`을
>   기본 정지선으로 0.25–0.8배 완주. 정책 `best_v1` 0.5배는 1.4초에 `[control_manager]`(MajorFault)로 정지.
>   두 번들은 지금 트리에 없고 커밋 `2766e52`에 있습니다. crisp_v6·crisp_v8 재생 번들과 v15·v17은 Model A에서 실행하지 않았습니다.
> - **벤더 MuJoCo (2026-11-04, `best_v1`, `--freeze-head`):** 0.5배 `--no-base` 완주(최소 링크 거리 2.3 cm). 0.5배 + 베이스는
>   8.7초에 손목–가슴 1.9 cm로 정지, 1.0배는 5.2초에 left_arm_3 속도가 URDF 한계의 1.15배에 닿아 정지.
> - **전제:** CAN 드라이버 패치가 없는 로봇은 arm_3–6의 보고 속도가 9.7–10.5 % 흔들려(1.60, 11-23) 0.9배에서 속도 정지했습니다.
>   로봇에 이 패치가 있는지 모르면 D4 전에 Rainbow Robotics에 확인합니다.

**가짜 로봇 리허설 (로봇 연결 없음):** 번들을 로봇에 올리기 전에, 런타임의 세션 코드를 테스트의 가짜 로봇에 붙여 한 번 돌려 봅니다.

    .venv/bin/python tools/fake_rehearsal.py bundles/<B>                      # 저장소의 deploy/ 에서
    python3 tools/fake_rehearsal.py bundles/<B> --urdf-dir <URDF가 있는 폴더>   # deploy/ 만 복사한 곳(UPC). tests/ 도 함께 있어야 함

정책 번들은 내보낸 기록과의 일치, 드라이런, control(`--speed`의 배속마다 Model M + 베이스, Model A 제자리), 재생 1배를 차례로 하고,
재생 번들은 드라이런과 재생만 합니다. 가짜 로봇은 번들의 하드웨어 버전으로 만들며, Model A가 없는 버전(v1.3)의 번들은 Model M
실행만 합니다. `--urdf-dir`의 폴더에는 그 버전의 URDF가 있어야 합니다(v1.2: `rby1_m_v1.2.urdf`와 `rby1_a_v1.2.urdf`, v1.3:
`rby1_m_v1.3.urdf`). 실행마다 결과, 스텝 수, 최소 링크 거리와 그 시각, 베이스·추종 오차를 한 줄로 냅니다.
종료 코드는 0(모두 완주), 1(정지하거나 예외), 2(실행 불가: `rby1_sdk`나 URDF가 없음, 런타임이 거부한 번들)입니다.
가짜 로봇은 명령을 그대로 따르고 동역학이 없습니다. 그래서 번들·계약·정책·명령 경로가 서로 맞는지와 명령대로 움직였을 때의 링크 거리만
보여 주며, 실기의 추종 지연, 속도·전류 한계, 균형은 보여 주지 않습니다. `dance_upload_63-77_crisp_v17`은 6회 모두 완주합니다
(1배 최소 링크 거리 2.97 cm, 시뮬레이션 검증).

**바닥:** 출발 위치 기준 `--stage-half-size`(기본 ±2 m) 사각형 안이 비어 있어야 합니다. 베이스가 이 범위를 벗어나거나
모션 경로에서 0.5 m 넘게, 방향이 0.8 rad 넘게 벗어나면 정지합니다.

| 단계 | 명령 | 통과 기준 |
|---|---|---|
| D0 번들 확인 | `.venv/bin/python tools/check_motion_clearance.py bundles/<B>` (모션 파일도 받음. URDF는 번들이나 모션에 적힌 하드웨어 버전의 것을 고르고, 출력의 `robot_description`에 그 이름이 나옴. 저장소 없이 복사한 `deploy/`에서는 저장소의 `src/rby1_lab/assets/data/robots/rby1/urdf/rby1_m_v1.2.urdf`(v1.3 번들은 `rby1_m_v1.3.urdf`)를 함께 복사해 `python3 tools/check_motion_clearance.py bundles/<B> --urdf rby1_m_v1.2.urdf`, Model A 로봇은 `rby1_a_v1.2.urdf`와 `--robot-model a`. 로봇에서 가져온 URDF처럼 그리퍼 관절이 있는 모델은 종료 코드 2) | 종료 코드 0: 기준 모션의 최소 링크 거리 ≥ 모션의 `--min-distance` − 2 mm(하한 3.8 cm; crisp_v6는 3.98 cm로 통과). 1은 불합격, 2는 검사 불가(URDF·충돌 형상·rby1-sdk 없음, 번들 계약·체크섬 오류) |
| D1 드라이런 | `run_dance.py --bundle B --address A --mode dry-run --duration 5` | 보내는 것 없음. `run.json` 요약의 `step_period_ms` p99 ≤ 11 ms, `schedule_slip_ms_max` < 10 ms. `step_period_ms`의 최대는 첫 추론이 든 0→1 스텝 간격을 포함하므로 보지 않음 |
| D2 자세 유지 | `--mode hold --enable-motion` | `completed`, `start_posture_error_rad` ≤ 0.05, `steps.csv`의 `odometry_*`가 숫자(오도메트리 읽힘) |
| D3 재생 0.25배 | `--mode playback --enable-motion --speed-scale 0.25 --stage-half-size 1.5 1.5` | `completed`. 다음 배속(D4)은 이 기록이 아래 "다음 배속 조건"을 만족할 때만 |
| D4 재생 0.5배 → 0.8배 → 0.9배 | `--speed-scale 0.5`, `0.8`, `0.9` | 배속마다 `completed`, 넘어짐 징후 없음. 각 배속은 바로 아래 배속의 기록이 "다음 배속 조건"을 만족할 때만 실행. 고객 절차는 0.9배에서 끝납니다(1.0배는 1.60에서 기본 정지선으로 `[joint_speed]` 정지) |
| D5 정책 | `--mode control --enable-motion --speed-scale 0.5` (정책 번들. 정책의 베이스 속도 소스가 `pose_difference`인 번들만, 아래 "정책 번들과 런타임")부터 D4에서 완주한 가장 높은 재생 배속까지, 같은 "다음 배속 조건"으로 올림 | 배속마다 `completed`, 같은 배속의 재생보다 추종 오차가 작음. 기본 정지선으로 한 실기 기록은 아직 없음 |
| D6 음악과 함께 시작 (쇼) | UPC마다 `show_agent.py`, 운영 PC에서 `show_console.py` (아래 "쇼: 음악과 함께 시작". 로봇 한 대나 여러 대, 음악은 운영 PC가 재생) | 먼저 리허설(에이전트에 `--enable-motion` 없음)에서 쇼가 `completed`이고 "최근 쇼" 표의 시작 지연이 10 ms 이하. 그다음 D2–D5를 통과한 모드·배속으로만 실제 동작. 음악은 `--speed-scale 1`에서만 쓰므로 v15·crisp_v6에서는 소유자 전용 실행에 속함. 쇼는 실제 로봇에서 실행한 적이 없음(미실행, 2026-12-28). 이전 방식 `--audio song.mp3 --audio-song-time <s> --audio-latency <s>`(UPC가 ffplay로 재생, 박수 테스트로 지연을 재서 맞춤)도 `run_dance.py`를 직접 실행할 때는 그대로 쓸 수 있고, 쇼 에이전트의 댄스 옵션에는 쓸 수 없음 |

**다음 배속 조건 (제안 기준, 2026-12-01 기준 소유자 확인 전):** `python3 tools/analyze_dance_run.py runs/<run>`의 `closest_to_stop`에서 관절 속도(`joint_speed`) `fraction` ≤ 0.95,
제어기 기준 오차(`tracking`) ≤ 0.10 rad, 링크 거리(`link_distance`) ≥ 2.5 cm이고, 베이스를 쓰는 실행은 베이스 경로 오차(`base_path`)
≤ 0.3 m, 방향 오차(`base_yaw`) ≤ 0.4 rad일 때만 배속을 올립니다. `--no-base` 실행에는 베이스 항목이 없고, 2026-12-01 이전 런타임의
기록에는 `base_yaw`가 없습니다. 이 조건은 다음 배속을 실행할지만 정하며, 각 배속의 통과는 `completed`입니다.
1.60의 0.8배 재생(11-23)은 관절 속도 0.92–0.94, 0.026 rad, 3.21–3.33 cm, 베이스 경로 1.7 cm였습니다. 0.9배 재생(11-24)은 관절 속도가
0.98–0.99로 조건을 넘으므로 그 위로 올리지 않으며, 고객 절차가 0.9배에서 끝나는 것과 같습니다. v15 정책의 베이스는 0.7배와 1배에서
경로 0.14–0.15 m, 방향 0.025 rad까지 벗어났습니다(1.60, 11-24). 조건을 넘으면 그 배속에서 멈추고 기록을 전달합니다. 통과시키려고
`--joint-speed-factor`를 올리거나 `--min-link-distance`를 낮추지 않습니다.
D0는 기준 모션만 검사하며 로봇에서의 여유를 보장하지 않습니다. 1배속에서 측정 자세는 기준보다 1.3–1.9 cm 가까웠습니다
(1.60: 정책 2.04–2.28 cm, 재생 2.64–2.69 cm, 정지선 2 cm).

**기록:** 실행마다 `runs/<날짜>_<시각>_dance-<모드>/`에 세 파일이 남습니다. 같은 초에 기록이 또 생기면 `_2`, `_3`이 붙고
덮어쓰지 않습니다. 기록이 남지 않는 경우는 "댄스 정지 코드" 아래에 있습니다.

- `run.json`: 옵션(`options.safety`가 그 실행의 정지선), 번들(`bundle.base_velocity_source`는 정책의 베이스 속도 소스, 정책 없는
  번들은 `null`), 결과 `outcome.result`(`completed`, `stopped`, `declined`, `interrupted`, `error`)와 `outcome.reason`, 오류의
  `error`(type, message, traceback), 실패한 정리 단계 `cleanup_errors`, `controller_idle_after_cancel`,
  `parameters_not_restored`, `state_record`(states, dropped), `disabled_checks`, `start_posture_error_rad`, `schedule_slip_limit_s`,
  요약 `summary`(`step_period_ms`, `compute_time_ms`, `send_time_ms`, `schedule_slip_ms_max`, 추종·베이스 오차, 최소 링크 거리).
  `schedule`(2026-12-28부터)은 예약 시작의 기록입니다. `run_dance.py`를 직접 실행하면 `null`이고, 쇼 에이전트가 시작한 실행에서는
  `start_time_s`(UPC 시계의 시작 시각), `step0_delay_s`(스텝 0이 그보다 늦게 시작한 시간), `first_command_delay_s`(시작 시각부터 스텝
  0의 명령 전송이 끝난 때까지, 드라이런은 `null`), `stream_opened_before_s`(스트림을 시작 몇 초 전에 열었는지, 드라이런은 `null`)와
  콘솔이 준 값(`show_id`, `show`, `robot`, `agent`, `console_t0_s`, `start_offset_s`,
  `clock_offset_s`, `clock_uncertainty_s`, `clock_rtt_s`)이 들어갑니다. 실행이 거기까지 가지 못한 값은 `null`입니다.
- `steps.csv`(제어 스텝 100 Hz): `time`(스텝 번호 × 주기), `step_lateness`, `state_age`, `motion_time`, `link_distance`,
  `base_error`(드라이런·hold·`--no-base`에서는 NaN), `odometry_*`, `reference_base_*`, `se2_*`, `q_*`(측정 위치), `controller_*`(제어기 기준),
  `target_*`(보낸 목표), `qref_*`(기준 모션), `action_*`(정책 행동), 끝에 `wall_time`, `compute_time`, `send_time`,
  `schedule_slip`(2026-12-01부터). 예약 시작(쇼)에서는 `schedule_slip`이 시작 시각 기준이라 스텝 0에도 값이 있고, 직접 실행에서는
  스텝 0이 NaN입니다. 정지는 그 스텝이 기록되기 전에 일어나므로 정지한 값은 `outcome.reason`에 있습니다.
- `state.npz`(로봇이 보낸 상태 200 Hz: 위치, 속도, 토크, 모터 전류, 온도, 제어기 기준, 오도메트리, 무게중심, 배터리;
  대기·시작 자세 이동·댄스·정지·카운트다운 구간 표시 `idle`, `posture`, `dance`, `stop`, `countdown`). 쇼가 시작한 실행에서는 GO부터
  시작 시각까지가 `countdown`이고 `dance` 구간은 시작 시각에 시작합니다(2026-12-28 이전의 기록에는 `countdown`이 없고 그 대기가
  `posture`에 들어 있음). 버퍼는 (시작 자세 이동 시간 + 댄스 + 20 s) × 초당 500 상태이고, 차면 이후 상태를
  버립니다. `state_record.dropped` > 0이면 댄스 구간이 잘렸을 수 있습니다. 확인 질문을 기다리는 동안은 상태를 쌓지 않으며,
  그 대기는 `received`의 한 간격으로 남아 질문 앞 구간의 `phase_seconds`에 들어갑니다. 쇼에서 GO를 기다리는 동안도 쌓지 않고,
  GO 뒤 카운트다운 동안은 쌓습니다(버퍼의 20 s 여유에서 나가며, `--state-rate 500`에 카운트다운이 20 s에 가까우면 여유를 다 써서
  정지 구간의 상태가 버려질 수 있음). 끄려면 `--no-state-record`.

요약과 재생용 모션 추출(UPC에서 NumPy만으로 동작):

    python3 tools/analyze_dance_run.py runs/<run>   # 관절별 최대 속도/URDF, 기준 오차, 토크, 전류(Model M은 펌웨어 전류 한계 대비), 댄스 구간 온도 상승, 최소 링크 거리; safety(실행에 적용된 정지선)와 closest_to_stop(정지선까지의 비율, 1이 정지선; stopped_the_run은 실행을 멈춘 검사; 쇼가 시작한 실행에는 스텝 0의 시작 지연 start_delay도 있음)
    python3 tools/analyze_dance_run.py runs/<run> --export-motion measured.npz   # 로봇 시계(robot_time) 기준; VM의 tools/dance/render_motion.py로 영상화, motion_torques.py의 모델 토크는 참고값
    python3 tools/analyze_dance_run.py runs/<run> --limits-from rby1_m_limits.json   # dance_phase에 감속기 정격·전류 한계 대비 추가

요약은 `summary_version` 2입니다(온도 상승이 실행 전체가 아니라 댄스 구간 기준). 기록의 구동 한계 판정은 측정 전류
(`peak_current_over_firmware_limit`, `time_at_current_limit_s`)로 합니다. rby1 코어 dev 4cea75c(2026-11-30) 이전 코어의 기록(1.60의
11-23/24 포함)은 arm_6 토크가 2.02배 크게 찍혀 있어 도구가 ×0.4946으로 고칩니다(`arm6_torque_scale`). 정지한 실행은 정지선을 넘은
스텝이 기록되지 않으므로 `stopped_the_run` 항목의 비율이 1보다 작을 수 있고, 정지 값은 `outcome.reason`에 있습니다.
`--export-motion`으로 만든 모션에는 실행의 하드웨어 버전이 기록됩니다(Model M, `run.json`의 `robot_model_version.robot`). VM의
`tools/dance` 도구는 그 버전의 URDF로 읽습니다. 버전 검사 전(2026-12-27 전)의 기록은 버전이 없어 v1.2로 읽습니다.
`warning:` 줄은 기록이 잘렸거나, `--limits-from` 파일이 기록과 다른 모델용이거나 기록의 댄스 관절을 빠뜨렸다는 뜻입니다.

`--limits-from`은 관절별 한계 파일을 읽어 `dance_phase`에 감속기 순간 정격 대비 최대 토크(`peak_torque_over_gear_rating`, arm_6
보정 뒤), 반복 정격을 넘은 시간(`time_above_repeated_rating_s`), 파일의 전류 한계 대비 최대 전류(`peak_current_over_limit`)를 더하고,
읽은 파일을 `limits_from`에 적습니다. 파일은 손으로 쓰지 않고 VM의 저장소 루트에서 만듭니다.

    .venv/bin/python tools/dance/write_limits_file.py rby1_m_limits.json   # 구동기 표(rby1_drive_data)와 저장소 rby1_m_v1.2.urdf의 effort, Model M v1.2 값

UPC에서는 이 파일을 `run_dance.py`, `tools/`와 같은 디렉터리(올린 배포 디렉터리의 최상위)에 두어 위 명령을 그대로 씁니다. 파일의
`source`에 만든 URDF와 구동기 표의 sha256이 있으므로, 둘 중 하나가 바뀌면 다시 만들어 올립니다. Model A 기록에 쓰면 모델이
다르다는 `warning:`이 나오고 비율은 Model M 한계로 계산됩니다. 읽을 수 없거나 표가 빠진 파일은 기록을 읽기 전에 종료 코드 2로 끝납니다.

**정책 번들과 런타임 (2026-12-02):** 정책 번들은 VM의 `scripts/export_dance_policy.py`가 만듭니다. 내보내기는 번들을 쓰기 전에
시뮬레이션 기록(`trace.npz`)을 이 런타임의 코드로 다시 계산해 대조하고, 다르면 번들을 쓰지 않습니다. 관측은 항목별로 런타임의 관측
계산과, 관절 목표와 베이스 명령은 런타임의 명령 법칙(`rby1_reach_runtime/dance_command_law.py`)과 같아야 합니다. 명령 대조는 학습과
같은 조건의 control만 봅니다: 1배속, 정책 보정 램프 없음, 베이스 사용, 머리 고정 없음, 시뮬레이션 기록의 모션 시각, 학습 과제의 관절
범위(`contract.json`의 `parity.command_range`에 `"task soft limits"`로 적힘). 그래서 `--speed-scale`, `--policy-ramp-time`(기본 1 s),
`--no-base`, `--freeze-head`, `--start-time`과 로봇 모델의 관절 범위로 자르는 것은 대조 밖입니다. 대조는 내보낸 저장소의 런타임
파일로 했으므로 새 정책 번들은 같은 저장소의 `rby1_reach_runtime/`과 함께 올립니다.

정책은 베이스 속도를 관측하고, 계약의 `policy.observation.base_velocity_source`가 그 정의입니다. 이 런타임은 결정 사이 오도메트리
자세의 차분을 두 상태를 받은 시각의 차(명목상 결정 주기 0.1 s)로 나눈 값(`pose_difference`)만 계산하므로, 다른 값(`instantaneous`)이
적힌 번들의 control은 연결하기 전에 종료 코드 2로 끝납니다. 첫 결정은 정지 상태에서 시작하므로 0을 관측하고(2026-12-02부터. 이전
런타임은 스트림을 연 때의 상태부터 몇 ms 사이의 차분), 새 상태가 오지 않은 결정은 이전 값을 유지합니다. playback·hold·dry-run은 정책에
관측을 넣지 않으므로 그대로 실행합니다. 키가 없는 이전 번들(v15 등)은 `pose_difference`로 읽으며, 첫 결정을 빼면 2026-11-24 실기와
같은 입력을 받습니다. 이 키가 생기기 전에 학습한 체크포인트를 다시 내보내면
계약에는 `pose_difference`가, `training.base_velocity_source`에는 학습 때의 `instantaneous`가 적히고 내보내기가 경고를 냅니다.
`instantaneous`가 적힌 번들은 학습 설정에서 소스를 `instantaneous`로 바꿔 학습한 실행에서만 나오며 재생 전용입니다.

**재생 번들 만들기 (NumPy만으로 동작):**

    python3 tools/make_playback_bundle.py --motion <motion.npz> --output bundles/<이름>_playback
    python3 tools/make_playback_bundle.py --motion bundles/<정책 번들>/motion.npz --output bundles/<정책 번들>_playback --control-from bundles/<정책 번들>

`--control-from`은 정책 번들(Model M)의 제어 블록을 복사해, 재생이 그 정책의 실행과 같은 한계·필터·보간으로 보내게 합니다.
번들은 `<output>.staging`에서 만들어 런타임의 로더로 검사한 뒤 바꿔 넣습니다. `--overwrite`는 빈 디렉터리나 정확한 재생 번들(정책 없음,
`contract.json`과 거기 적힌 파일뿐)만 바꿉니다. 거부하면 `error: ...; nothing changed` 한 줄과 종료 코드 1로 끝나고 아무것도 바뀌지
않습니다. 이전 실행이 남긴 `.staging`·`.previous` 디렉터리가 있으면 거부하므로 확인하고 지웁니다.
요약의 `feasibility:` 줄은 모션을 로봇의 관절 범위·속도·토크 한계에 대본 판정(`failed:`)과 경고(`warnings:` 토크 정격 여유, ZMP 지지
여유, 런타임이 자르는 관절 범위, 코어 관절 범위 없이 한 검사)입니다(랩의 `tools/dance/motion_feasibility.py`, Pinocchio 필요). 저장소의
`.venv/bin/python`으로 만들면 판정이 나오고, 랩 도구나 Pinocchio가 없으면(`deploy/`만 있는 UPC 등) `not computed`로 나오므로 VM의
저장소 루트에서 `.venv/bin/python tools/dance/motion_feasibility.py <motion.npz>`로 봅니다. 판정은 번들을 막지 않습니다. crisp_v6는
구동 한계 초과로 `failed: torque_ratings; warnings: torque_margin, runtime_range`입니다(아래 "관절 가속과 구동 한계").

**Model A 로봇 (`--robot-model a`):** 토르소·팔·머리가 Model M과 같으므로(torso_0 원점만 16 mm 낮음) 같은 번들을 관절 이름으로
옮겨 실행합니다. 베이스가 다르므로(차동 구동, 옆 이동 불가) `playback`과 `control`은 `--no-base`가 있어야 시작합니다.
로봇이 보고하는 모델과 `--robot-model`이 다르면 연결 단계에서 멈춥니다. 링크 거리 검사는 로봇이 가진 모델을 쓰며, 그리퍼
손가락처럼 상태에 없는 관절은 고정해서 불러옵니다. 베이스 무게와 지지 형태가 달라 전도 여유는 학습과 다르니 0.25배부터 올립니다.

**실행 옵션:**
- `--speed-scale 0.05~1`: 모션 시계를 느리게 돌립니다. 정책은 훈련 때처럼 모션 시간 기준 관측을 받고, 관절 보정과
  베이스 속도는 속도 배율만큼 줄여서 보냅니다. 음악(`--audio`)은 1배에서만 씁니다.
- `--no-base`: 베이스는 매 명령 속도 0으로 제자리에 두고 상체만 춥니다. 정책에는 베이스가 경로를 정확히 따른다고
  알려 줍니다(자세 오차 0, 참조 속도). 경로·방향 검사 대신 무대 범위 검사만 하고, `base_error`는 NaN으로 남습니다.
- `--policy-ramp-time`(기본 1 s): 정책 보정을 처음 1초에 걸쳐 키웁니다. 학습은 이미 움직이는 상태에서 에피소드를
  시작하므로, 정지 상태에서 보정을 한 번에 주면 팔이 크게 튑니다(가짜 로봇에서 0.1초 만에 충돌 정지).
- `--start-time <s>`: 모션 중간에서 정지 상태로 시작합니다. 시작 자세 이동은 그 시점의 자세로 가고, 베이스 경로는 그 시점의 기준
  자세를 출발점으로 옮겨 따릅니다(0이면 모션 그대로). 시작 질문이 처음 0.5초 동안 명령 한계에 가장 가까운 관절과 그 속도를 알려 줍니다.
- `--robot-model-version vX.Y`: 하드웨어 버전을 보고하지 않는 로봇의 버전을 적습니다(위 "하드웨어 버전 검사"). 버전을 보고하는
  로봇에서는 쓰지 않습니다.
- `--no-move-to-start`: 시작 자세 이동을 건너뜁니다. 스트림을 열 때 관절이 시작 자세에서 `--max-start-posture-error`(0.05 rad)보다
  멀면 `[posture]`로 멈춥니다.
- 종료 코드: 0 완주, 130 중단(Ctrl-C·신호), 1 정지·거절·오류, 2 옵션 오류. 옵션 오류는 연결하기 전에 끝납니다: `--enable-motion`
  없는 hold·playback·control, 루프백이 아닌 주소의 `--yes`, 정책 없는 번들의 control, 정책의 베이스 속도 소스가
  `pose_difference`가 아닌 번들의 control, `--robot-model a`에서 `--no-base` 없는 playback·control, 범위 밖
  `--speed-scale`·`--start-time`·`--duration`, 1배가 아닌 배속의 `--audio`, 한 제어 스텝보다 짧은 실행, hold의 `--duration inf`,
  NaN 임계값, 0 이하나 무한대인 `--max-start-posture-error`·`--max-base-yaw-error`·`--max-schedule-slip`·`--max-start-delay`.
  쓸 뜻이 없는 값도 여기서 끝납니다: 시작 자세 이동을 하는 실행의 0 이하나 무한대인 `--posture-duration`
  (`--no-move-to-start`에서는 음수, 무한대, NaN만), 음수나 무한대인 `--lead-time`(0은 받음), 0 이하나 무한대인 `--state-rate`,
  0 이하인 `--stage-half-size`·`--max-loop-delay`·`--max-state-age`(이 셋의 무한대는 "한계 없음"으로 받음).
  **2026-12-29 전의 런타임과 달라진 점:** 이 값들 가운데 일부는 전에는 옵션 오류가 아니었고, 가짜 로봇에서는 실행이 끝까지
  갔습니다(한 변이 0 이하인 `--stage-half-size`의 드라이런과 hold, 음수나 무한대인 `--lead-time`, 0 이하인 `--posture-duration`,
  0인 `--max-loop-delay`·`--max-state-age`. `--state-rate 0`은 말없이 200 Hz로 읽었음). 그런 값을 쓰던 명령줄은 이제 연결 전에 종료
  코드 2로 끝나므로 값을 고칩니다.

**관절 가속과 구동 한계 (2026-12-01 기준):** 댄스 번들은 매 명령에 번들(`contract.json`의 `acceleration_limit`)에 적힌 값을 보냅니다.
2026-11-12 이후의 `crisp` 번들은 토르소 20, 팔·머리 80 rad/s²이고 그 전 번들은 20/40입니다. URDF 값 5/10의 4–8배이고, 이 안무는
URDF 값을 대부분 구간에서 넘습니다.

- 기준 모션 `crisp_v6`(v15 정책과 `crisp_v6_playback` 번들의 모션)은 측정 질량 URDF(rby1-sdk dev 1ac54c7, 2026-11-27)로 계산하면
  구동기 전류 한계 토크의 1.20배(left_arm_0), 1.07배(right_arm_3), 1.03배(left_arm_3)가 필요하고, left_arm_0은 감속기 순간
  정격(URDF effort)의 1.005배입니다(`tools/dance/motion_io.check_motion`). 스트림이 스텝마다 명령하는 가속(1스텝 추정)으로는
  left_arm_0이 구동 한계의 1.38배, 감속기 정격의 1.13배입니다(`tools/dance/motion_feasibility.py`). 구동 한계 안에 들지 않는 모션입니다.
- 로봇 1.60의 1배속 실행(2026-11-24, 재생과 정책)에서 right_arm_3·left_arm_3는 전류 상한 9 A에 닿았고, 제어기 기준 오차가
  0.10–0.11 rad(정지선 0.15 rad)까지 커졌으며, 속도는 URDF 한계의 1.2–1.4배까지 올라갔습니다. 1배속의 속도 정지는 보고 속도 잡음이
  아니라 이 실제 넘침 때문입니다.
- 그래서 고객 절차는 재생 0.9배까지입니다(D4). v15의 1배속은 `--joint-speed-factor`를 완화해야 하는 소유자 전용 실행이고
  (1.60에서 재생은 1.4·1.8, 정책은 2.0을 썼음), 로봇 소유자가 실행마다 정합니다. 이 완화는 arm_3의 넘침을 잡는 유일한 런타임
  검사를 푸는 것입니다.

**하드웨어 버전 검사 (2026-12-27):** v1.2와 v1.3은 관절 이름이 같지만 손목의 축, 관절 범위, 링크 길이가 다릅니다. 번들의 계약은
만든 버전을 `robot.model_version`에 적고(이 항목이 없는 이전 번들은 v1.2로 읽음), 런타임은 연결할 때 로봇이 보고한 버전과 주·부
번호(`v1.3`의 1과 3)를 비교해 다르면 어떤 모드도 시작하지 않습니다. 모션이 적은 버전과 계약의 버전이 다른 번들은 불러올 때 거부합니다.

- 버전 없이 빌드한 코어(개발 빌드, 시뮬레이터 이미지)는 버전을 빈 값이나 `v1.0`으로 보고합니다. 이런 로봇에서는 로봇의 하드웨어
  버전을 직접 확인해 `--robot-model-version v1.2`처럼 적어 줍니다. 이 옵션 없이는 연결 단계에서 멈춥니다. **2026-12-27 전에는 이런
  로봇에서도 옵션 없이 실행됐으므로, 그런 로봇에서 쓰던 명령에는 이 옵션을 더해야 합니다.**
- 로봇이 버전을 보고하면 그 값이 기준입니다. 옵션의 값이 보고와 다르면 멈춥니다.
- `run.json`의 `robot_model_version`에 번들의 버전(`bundle`), 검사에 쓴 로봇 버전(`robot`), 로봇의 보고(`reported`), 옵션의 값
  (`stated`)이 남습니다.
- Model A 로봇의 손목은 v1.2이므로 v1.3 번들은 Model A에서 실행되지 않습니다.
- 링크 거리 검사는 로봇이 준 모델의 캡슐을 씁니다. v1.3의 손(그리퍼)은 `*_arm_6`이 돌면 `link_*_arm_5` 캡슐 밖으로 나가는데,
  학습과 리타게팅은 손 캡슐을 더해 이를 보지만 런타임의 검사에는 그 캡슐이 없습니다(알려진 한계).
- 검증: 가짜 로봇 테스트까지입니다(시뮬레이션 검증). v1.3 로봇과 버전을 보고하지 않는 실제 코어에서는 실행하지 않았고(미실행),
  v1.3 로봇의 SDK 모델이 v1.2와 같은 관절 목록을 주는지도 확인하지 못했습니다.

**벤더 시뮬레이터 예행:** 컨테이너를 띄운 뒤 `--address 127.0.0.1:50063 --bring-up --yes --freeze-head`로 실행합니다. 시뮬레이터가
하드웨어 버전을 보고하지 않아 연결에서 멈추면 `--robot-model-version v1.2`를 더합니다(2026-12-27 런타임으로는 실행해 보지 않았습니다).

    docker run -d --rm --name dance-sim-m -e DISPLAY=:1 -e XAUTHORITY=/tmp/.Xauthority -v /run/user/1000/gdm/Xauthority:/tmp/.Xauthority:ro -v /tmp/.X11-unix:/tmp/.X11-unix -p 127.0.0.1:50063:50051 rainbowroboticsofficial/rby1-sim:0.10.6-m_v1.2

이 시뮬레이터의 머리는 스트림을 따르지 않고 토르소는 과감쇠라서 추종 오차는 참고만 합니다. 시작 자세 관문(0.05 rad)은 이
시뮬레이터에서 재지 않았습니다. `[posture]`로 멈추면 시뮬레이터에서만 `--max-start-posture-error`를 올립니다.

### 쇼: 음악과 함께 시작 (`show_agent.py`, `show_console.py`)

이 소절은 2026-12-29 저장소의 쇼 프로그램을 설명합니다. 로봇 한 대나 여러 대가, 운영 PC가 공연장 스피커로 트는 음악에 맞춰 정해진
시각에 함께 춤을 시작합니다. 하드웨어 v1.2와 v1.3 로봇을 한 쇼에 섞을 수 있습니다. `run_dance.py`를 직접 실행하는 위의 절차(D0–D5)는
그대로이고, 쇼는 그 절차를 통과한 로봇·번들·옵션을 정해진 시각에 시작하는 방법입니다.

> **검증 범위 (2026-12-29).** 가짜 로봇(테스트의 가짜 SDK), 한 PC 안의 루프백 통신, 헤드리스 Firefox 162까지만 확인했습니다(시뮬레이션
> 검증). 실제 로봇, UPC(Jetson), 벤더 시뮬레이터, 실제 LAN, 실제 스피커 출력, Windows·macOS, Chrome·Edge·Safari에서는 한 번도 실행하지
> 않았습니다(미실행). 아래 절차는 실제 로봇에서 밟아 본 적이 없습니다. 처음에는 "리허설 (동작 없음)"부터 하고, 실제 동작 전에
> "첫 실기 전에 확인할 것"을 봅니다.

**무엇이 어디서 도는가:**

| 위치 | 프로그램 | 하는 일 | 필요한 것 |
|---|---|---|---|
| 운영 PC (음향 장비에 연결한 PC 한 대) | `show_console.py`와 브라우저 페이지(`show_ui/`) | 로봇 표, 음악 재생, 공통 시계, Arm·GO·전체 정지, 쇼 로그 | Python 3.10 이상과 브라우저. 표준 라이브러리만 쓰므로 `rby1_sdk`와 NumPy는 필요 없음 |
| 로봇마다 그 로봇의 UPC | `show_agent.py` | 그 로봇의 `run_dance.py` 실행을 댄스 프로세스로 띄우고, 콘솔의 점검·준비·시작·정지를 그 프로세스에 전달 | `run_dance.py`를 실행하는 파이썬(`rby1_sdk`, NumPy). Linux |

- 춤의 내용(번들, 로봇 주소, 모드, 배속, 무대 크기, 정지선)은 UPC에서 에이전트를 시작하는 명령줄로만 정합니다. 네트워크로는 점검, 준비,
  Arm, GO, 취소, 정지만 가고, 옵션·번들·주소는 가지 않습니다. 콘솔의 요청은 모두 공유 키로 서명하며(HMAC-SHA256) 키 자체는 보내지
  않습니다. 서명에는 그 요청을 받을 로봇의 이름이 들어가고, 무언가를 시작하는 요청과 하트비트에는 에이전트가 방금 내준 값(챌린지)이
  들어갑니다. 에이전트도 자기 응답에 서명하고, 콘솔은 서명이 맞지 않는 응답을 응답이 없는 것으로 봅니다(아래 "콘솔과 에이전트 사이의
  프로토콜").
- 콘솔과 모든 에이전트는 **같은 버전의 쇼 프로그램**이어야 합니다. 파일을 바꿀 때는 운영 PC와 모든 UPC를 함께 바꿉니다. 요청과 응답은
  헤더 `X-Show-Protocol`에 프로토콜 버전(지금 `1`)을 싣고, 그 버전은 서명에 들어갑니다. 에이전트는 버전이 다른 콘솔의 요청을
  거부하고(426 `protocol`) 아무것도 실행하지 않으며, 콘솔은 버전이 다른 에이전트의 응답을 쓰지 않습니다(시계 응답도 쓰지 않음). 그
  로봇의 카드에는 콘솔의 문장 `agent speaks protocol N, this console 1: update both`가 페이지의 말로 나오고(한국어 화면: "…양쪽을 같은
  버전의 쇼 소프트웨어로 업데이트하십시오. 그때까지 이 콘솔은 이 로봇을 ARM하지 않습니다"), 상태가 보이지 않으며 점검·준비·Arm이 되지
  않습니다(로봇은 움직이지 않음). **정지는 예외입니다**: 에이전트는 버전이 다른 콘솔의 정지도 따르고, 콘솔은 버전이 다른 에이전트가
  서명한 정지 응답도 확인으로 칩니다. 헤더가 없거나 값이 버전으로 읽히지 않는 메시지는 버전 0으로 세고 서명도 그 0으로 확인합니다.
  그래서 오가는 길에 헤더가 바뀌거나 떼인 메시지는 "버전이 다름"이 아니라 서명이 틀린 메시지가 됩니다(아래 "안전 규칙" 8). 버전을
  달리 말하는 가짜 에이전트와 콘솔로 확인했습니다(시뮬레이션 검증).
- 브라우저는 운영 PC 안의 콘솔(`127.0.0.1:8760`)하고만 통신하고, 콘솔이 각 UPC의 에이전트(TCP 8770)에 접속합니다. 운영 PC에서 UPC의
  8770 포트에 닿아야 합니다. 운영 PC와 UPC의 시계를 맞춰 둘 필요는 없습니다. 콘솔이 Arm과 GO 때 에이전트마다 시계 차이를 잽니다.
- 시작 시각 T0는 GO를 누른 때 + 리드 타임(프리셋의 `lead_time`, 기본 10 s)입니다. 각 로봇은 T0 + `start_offset`을 자기 시계로 바꾼
  시각에 제어 스텝 0을 시작하고, 페이지는 같은 T0에 곡이 들리도록 음악을 예약합니다.
- 댄스 프로세스는 `run_dance.py`의 코드 그대로입니다. 100 Hz 루프 안에는 네트워크나 스레드가 더해지지 않았고, 네트워크에서 온 정지는
  그 프로세스에 SIGTERM으로 전달됩니다(아래 "신호와 멈춘 실행"의 경로).

**복사할 것:**

- **UPC:** `deploy/`의 `run_dance.py`, `show_agent.py`, `rby1_reach_runtime/`, `tools/`, 실행할 번들, 이 `RUNBOOK.md`, 그리고 키 파일.
  바뀐 파일만 올릴 때 쇼에 필요한 것은 `show_agent.py`, `run_dance.py`, `rby1_reach_runtime/dance_session.py`와 새 모듈
  `rby1_reach_runtime/show_protocol.py`, `rby1_reach_runtime/show_http.py`, `rby1_reach_runtime/show_operator.py`,
  `rby1_reach_runtime/show_supervisor.py`입니다. 올린 뒤 `python3 show_agent.py --help`가 도움말을 내는지 봅니다. 이 확인은
  `show_http.py`를 불러오지 않으므로(에이전트가 요청을 받기 시작할 때 불러옴) 그 파일은 있는지 따로 봅니다.
- **운영 PC:** `show_console.py`, `show_ui/`(`index.html`, `show.js`, `show.css`), `rby1_reach_runtime/`(콘솔은
  `rby1_reach_runtime/show_protocol.py`, `rby1_reach_runtime/show_clock.py`, `rby1_reach_runtime/show_http.py`,
  `rby1_reach_runtime/show_preset.py`, `rby1_reach_runtime/show_conductor.py`를 씀), `shows/`의 프리셋, 음악 파일, 키 파일.
  `deploy/`를 통째로 복사해도 됩니다(`bundles/`는 없어도 됨). 확인: `python3 show_console.py --help`.
- **키 파일:** 한 번 만들어 운영 PC와 모든 UPC에 같은 파일을 둡니다. 이 키를 가진 콘솔은 `--enable-motion`으로 시작한 에이전트의 로봇을
  움직일 수 있으므로 저장소나 메신저에 올리지 않습니다(저장소의 `.gitignore`가 `*.key`를 제외함).

**한 대로 하는 절차:**

1. **키 만들기 (운영 PC, 한 번).** 파일은 소유자만 읽게 만들어지고(모드 0600), 같은 이름이 이미 있으면 덮어쓰지 않고 종료 코드 1로
   끝납니다. 만든 파일을 UPC의 `show_agent.py` 옆에 복사합니다.

        python3 show_console.py --new-key show.key

2. **프리셋 쓰기 (운영 PC).** `shows/example_show.json`을 `shows/my_show.json`처럼 다른 이름으로 복사해 맨 위의 `name`(쇼 이름, 쇼 로그의
   디렉터리 이름에 들어감), 로봇의 `name`, `agent`(UPC의 주소와 포트 8770), `model_version`과 `audio.file`을 고칩니다. 로봇의 `name`은 그
   로봇 에이전트의 `--name`과 글자까지 같아야 합니다. 다르면 그 로봇은 이 콘솔의 요청을 정지까지 모두 거부합니다(아래 "안전 규칙" 8).
   음악 파일은 저장소에 없습니다. 자기 파일을 `audio.file`이 가리키는 곳에 둡니다(상대 경로는 프리셋 파일 기준, 예제는
   `shows/music/song.wav`). 저장소 안에서 작업할 때 `shows/`에 만든 자기 프리셋(`example_`로 시작하지 않는 `*.json`), 음악, 공연장
   파일은 `.gitignore`가 제외하므로 커밋되지 않습니다. 파일 앞의 바이트 순서 표시(BOM, Windows의 일부 편집기가 붙임)는 있어도 읽습니다.
   키는 아래 "프리셋"에 있습니다.
3. **에이전트 시작 (UPC).** `--` 뒤는 그 로봇에서 D0–D5를 통과한 `run_dance.py` 옵션 그대로입니다.

        python3 show_agent.py --name robot1 --key show.key --enable-motion -- \
            --bundle bundles/<B> --address 192.168.30.1:50051 --mode playback --stage-half-size 2 3

   - 번들 이름, 하드웨어 버전, 계약 sha256, 모션 길이, 풀어 쓴 옵션 전체를 출력한 뒤 `Type 'yes' to continue:`를 묻습니다. 출력이
     의도한 번들·모드·배속·무대 크기인지 읽고 직접 `yes`를 입력합니다. 다른 답, 입력의 끝, 닫힌 입력이면 시작하지 않습니다(종료 코드 1).
     이 `yes`가 그 뒤 콘솔이 보내는 모든 시작의 전제입니다.
   - `--` 뒤에 `--yes`, `--audio`와 그 옵션을 쓰면 거부합니다(종료 코드 2). 질문은 콘솔을 거쳐 답하고 음악은 콘솔이 틉니다.
     `--enable-motion`은 에이전트의 옵션이므로 `--` 앞에 씁니다.
   - `run_dance.py`가 받지 않을 댄스 옵션은 에이전트가 시작할 때, 질문과 로봇 연결 전에 거부합니다(종료 코드 2, `error: <사유>` 한
     줄). 에이전트는 `--` 뒤의 옵션과 그것으로 만든 점검(드라이런)의 옵션을 `run_dance.py`가 연결 전에 하는 옵션 검사에 그대로
     넘기므로, 거부하는 값은 위 "종료 코드"에 적은 옵션 오류와 같고(범위 밖 `--speed-scale`·`--start-time`·`--duration`, 한 제어
     스텝보다 짧은 실행, NaN 임계값, 0 이하나 무한대인 `--max-start-delay` 등) 사유도 `run_dance.py`의 문장입니다(예:
     `--speed-scale must be between 0.05 and 1.`, `--max-start-delay is not a number.`). 쓸 뜻이 없는 값의 규칙도 런타임의 그
     검사 한 곳에 있습니다:
     `--posture-duration must be more than 0 and finite.`(시작 자세 이동을 하는 실행),
     `--stage-half-size must be more than 0 in x and y.`, `--state-rate must be more than 0 and finite.`,
     `--lead-time must be at least 0 and finite.`, `--max-loop-delay must be more than 0.`, `--max-state-age must be more than 0.`.
     `run_dance.py`를 직접 실행해도 같은 문장과 종료 코드 2로 끝납니다. 댄스 옵션에 대한 에이전트만의 규칙은 바로 위의 거부
     (`--yes`, `--audio`와 그 옵션, `--` 앞에 없이 뒤에만 쓴 `--enable-motion`)뿐입니다. 정책 없는 번들의 `--mode control`은 종료
     코드 1입니다.
   - `--name`은 글자·숫자·`_`·`-`·`.`로 64자까지이고 `-`나 `.`로 시작할 수 없습니다(종료 코드 2).
   - `listening on 0.0.0.0:8770 (log: runs/show_agent/...)`가 나오면 콘솔을 기다리는 중입니다. 이때는 로봇에 연결하지 않습니다.
     특정 네트워크로만 받으려면 `--listen <UPC 주소>:8770`을 줍니다.
   - 로봇의 전원·서보·제어 매니저를 댄스 프로세스가 켜게 하려면 `--` 뒤에 `--bring-up`을, `--` 앞에 `--allow-bring-up`을 둘 다 줍니다.
     하나라도 없으면 켜지 않고, 준비되지 않은 로봇의 실행은 `error`로 끝납니다.
   - 에이전트는 터미널을 잡고 계속 돕니다. Ctrl-C, `kill`, 터미널 닫기는 댄스 프로세스를 먼저 멈추고 기다린 뒤 에이전트를
     끝냅니다(종료 코드 130). **`nohup`은 에이전트를 붙잡아 두지 못합니다.** 에이전트는 터미널이 닫힐 때의 신호(SIGHUP)를 직접 받아
     춤을 멈추고 끝나므로, `nohup`으로 시작해도 그 터미널이나 ssh 접속이 닫히면 끝납니다(`run_dance.py`를 직접 실행할 때와 다름).
     접속이 끊겨도 에이전트를 남기려면 tmux나 screen 안에서 시작합니다.
4. **콘솔 시작 (운영 PC).**

        python3 show_console.py --preset shows/my_show.json --key show.key

   `open this page on this PC:  http://127.0.0.1:8760/?token=...` 주소를 출력하고 기본 브라우저로 엽니다(`--no-open-browser`는 주소만
   출력). 주소의 토큰이 없으면 페이지는 동작하지 않습니다. 페이지는 이 PC에서만 열립니다(`--listen`은 `127.0.0.1`과 `localhost`만
   받음). 콘솔의 Ctrl-C는 모든 로봇에 정지를 보내고 끝납니다(종료 코드 130). 콘솔은 시작할 때 정지에 쓸 스레드를 로봇마다 모두
   만들어 둡니다(아래 "안전 규칙" 2). 하나라도 만들지 못하면 `error: The console cannot start: its thread '...' could not be started
   (...) ...`를 출력하고 종료 코드 1로 끝납니다(텍스트 모드도 같음). 운영 PC의 다른 프로그램을 닫아 메모리와 스레드 수를 비운 뒤 다시
   시작합니다.
5. **페이지에서, 위에서 아래로.** 페이지 글자는 한국어와 영어를 고를 수 있습니다(괄호 안은 영어 화면의 이름).
   1. **음악:** 곡 디코딩이 끝나면 "오디오 켜기"(Enable audio)를 누릅니다. 브라우저는 사람이 누르기 전에는 소리를 내지 않습니다.
   2. **점검:** 로봇 카드에서 하드웨어 버전, 번들과 sha256, 실행(모드, 배속, 무대 크기, 모션 길이)이 맞는지 읽고 "점검"(Check)을
      누릅니다. UPC에서 2초짜리 드라이런이 돌아 로봇에 연결하고, 하드웨어 버전을 비교하고, 상태를 읽습니다. 로봇에 보내는 것은
      없습니다. 결과는 카드의 "최근 결과"에 나옵니다.
   3. **준비:** 로봇과 그 주변을 직접 보고 체크 두 개("이 로봇이 보이고 주변에 사람과 장애물이 없습니다", "로봇이 바닥 표시 위에
      있습니다")를 켠 뒤 "준비"(Prepare)를 1초간 길게 누릅니다. 댄스 프로세스가 시작되어 로봇이 시작 자세로 움직입니다
      (`run_dance.py`의 시작 자세 이동 질문에 `yes`로 답하는 것과 같음). 끝나면 카드가 READY(시작 대기 중)가 됩니다. READY는 기본
      300초 동안 유지되고(`--ready-timeout`), 그 안에 GO가 없으면 시작이 취소되어 다시 준비해야 합니다. "시작 취소"(Call the start
      off)는 준비한 로봇의 시작을 거둡니다.
      - **준비하는 동안 콘솔이 조용해지면 로봇이 멈춥니다.** 시작 자세로 움직이는 중(bring-up 포함)에 콘솔의 하트비트가
        `--link-loss-timeout`(기본 2초) 넘게 끊기면 에이전트가 댄스 프로세스를 멈춥니다(정지 원인 `link_loss`). `--on-link-loss
        continue`로 시작한 에이전트도 같습니다. 준비를 누른 뒤에는 쇼를 제어하는 페이지를 닫지 않습니다. 점검(드라이런)과 READY로
        기다리는 동안에는 이 규칙이 없습니다. 같은 까닭으로, 쇼를 제어하는 페이지(텍스트 모드에서는 그 터미널)가 붙어 있지 않은
        콘솔은 준비를 보내지 않고 거부합니다(Arm, GO와 같음).
      - 준비나 점검, Arm에 에이전트의 응답이 없으면 페이지는 "응답 없음. 명령이 2 s 안에 실행될 수 있으니 로봇을
        지켜보십시오" (no answer; it may still be carried out within 2 s)라고 알립니다. 그 요청은 2초 안에 에이전트에
        닿으면 실행되고 그 뒤에는 거부되므로(그 사이에 누른 전체 정지가 에이전트에 닿았으면 그 뒤에 닿은 요청도 거부됨),
        2초 동안 로봇을 지켜본 뒤 다시 누릅니다.
   4. **Arm과 GO:** 모든 로봇이 준비되면 쇼 상태가 READY가 됩니다. "ARM"을 1초간 길게 누르면 시계를 재고 ARMED가 되며, 60초 안에
      GO가 없으면 풀립니다("ARM 해제"(Disarm)로도 풉니다. 이 버튼은 어떤 상태에서도 눌리고 모든 에이전트에 해제를 보냅니다).
      "GO"를 1초간 길게 누르면 카운트다운이 시작되고, 리드 타임 뒤 T0에 로봇과 음악이 시작합니다. GO 한 번에는 Arm 한 번이
      필요합니다. 길게 누르는 동안 손가락이나 포인터가 버튼을 벗어나면 누르기가 취소됩니다. 정지가 확인되지 않은 로봇이 있는 동안과,
      음악이 있는 쇼에서 페이지 시계의 불확도가 프리셋의 `max_clock_uncertainty`를 넘는 동안에는 Arm이 눌리지 않고 이유가 버튼 옆에
      나옵니다. GO를 한 대라도 받지 않으면 콘솔이 모든 로봇에 정지를 보내고 `GO failed (...). Every robot was sent a stop.`을 알립니다
      (아래 "안전 규칙" 6). 그 뒤에는 준비부터 다시 합니다.
   5. **끝:** 모든 로봇이 끝나면 쇼 상태가 FINISHED가 되고 "최근 쇼"에 동기 표가 나옵니다.
   6. **전체 정지:** 화면 맨 위의 "전체 정지"(STOP ALL) 버튼, Space, Esc입니다. 확인을 묻지 않고, 어떤 상태에서도 눌립니다. 음악을
      먼저 끄고 모든 로봇에 정지를 보냅니다. 에이전트가 정지에 답하지 않은 로봇은 카드에 "정지가 확인되지 않음"(unconfirmed)과 시도 횟수가
      나오고 화면 위에 경고 배너가 뜨며, 콘솔은 확인될 때까지 정지를 계속 보냅니다(여러 번 눌러도 더 빨리 보내지 않음). 그동안 그
      로봇의 점검과 준비는 보내지 않고 거부하며 Arm도 눌리지 않습니다. 에이전트가 정지에 답했는데도 댄스 프로세스가 남아 있어 콘솔이
      다시 연 정지는 다른 배너("다음 로봇의 정지가 다시 열렸습니다: …")로 알립니다. 전체 정지 전에 눌렀지만 아직 나가지 않은 점검·준비·
      Arm·GO는 정지 뒤에 보내지 않으므로(`... a stop arrived; the Prepare was not sent.`) 정지 뒤에는 명령을 다시 누릅니다. 이 정지는
      비상정지가 아닙니다(아래 "안전 규칙").

**페이지를 여럿 열거나 새로 고칠 때:**

- 쇼를 제어하고 음악을 트는 페이지는 먼저 연 하나입니다. 나중에 연 페이지는 보기와 전체 정지만 됩니다. 페이지는 **세 개까지** 열 수
  있고, 세 개가 열리면 배너로 알립니다. 넷째 페이지는 "이 쇼의 페이지가 너무 많이 열려 있습니다"라고 알리고 자리가 날 때까지 스스로 다시
  묻습니다(처음 1.5초는 0.25초마다, 그 뒤 1초마다). 마지막 한 자리를 두 페이지가 동시에 청해 진 쪽도 곧바로 같은 안내를 띄웁니다.
  그 페이지에서도 전체 정지는 눌립니다. 브라우저는 한 주소에 연결을 여섯 개까지만 열기 때문에, 이 제한이 없으면 페이지를 여섯 개 연
  브라우저에서는 전체 정지를 포함한 어떤 요청도 나가지 못합니다.
- 제어하는 페이지를 **같은 탭에서 새로 고치면**(새로 고침 버튼, 또는 그 탭의 주소 칸에서 다시 열기) 새로 열린 페이지가 제어를
  이어받고, 그 사이 하트비트는 끊기지 않습니다. 아래의 예외가 아닐 때입니다. 페이지는 불러올 때마다 새 id를 받고, 브라우저가 탭마다
  간직하는 값(`sessionStorage`)으로 자기가 그 탭의 어느 페이지를 이은 것인지 콘솔에 알립니다. 페이지는 콘솔의 첫 상태를 받은 때(콘솔이
  그 페이지를 받아들인 때) 자기 id를 그 값에 적습니다. 그래서 스트림이 붙기도 전에 다시 불러온 페이지가 사이에 끼어도, 그다음 페이지는
  콘솔이 아는 페이지의 id를 댑니다. 콘솔은 제어하던 페이지가 닫힌 것을 알았을 때, 그 페이지를 이었다고 알린 페이지가 붙은 지 1초
  안이면 자리를 넘깁니다. 쇼 도중에 새로 고친 페이지는 "오디오 켜기"를 눌러야 곡의 지금 위치부터 다시 소리를 냅니다.
  - **다른 탭은 이어받지 않습니다.** 제어하는 탭을 닫기 직전에 다른 탭을 열어 두어도 그 탭은 제어를 넘겨받지 않습니다. 탭을 닫은
    때와 똑같이 제어하는 페이지가 없는 것이 되어 하트비트가 끊깁니다(아래 "안전 규칙" 3).
  - **복제한 탭은 별개의 페이지입니다.** 세 개 가운데 하나로 세고, 보기와 전체 정지만 됩니다. 제어하는 탭을 복제한 뒤 원래 탭을
    닫아서 제어를 옮기려 하지 않습니다(복제한 탭이 붙은 지 1초 안에 원래 탭이 닫힌 경우만 콘솔이 새로 고침과 구별하지 못해 넘김).
  - **페이지가 이미 세 개 열려 있으면 새로 고침은 이어받기가 아닙니다.** 새로 고친 페이지는 이전 페이지가 닫힌 것을 콘솔이 알 때까지
    넷째 페이지로 거부되므로 이었다는 말이 콘솔에 남지 않고, 이전 페이지가 닫히면 자리가 빕니다. ARMED에서는 그때 Arm이 풀리고, 쇼가
    쉬는 상태가 되므로 먼저 보던 **다른 페이지**가 제어를 넘겨받습니다(새로 고친 탭에는 "다른 페이지가 쇼를 제어합니다."가 나옴).
    카운트다운과 춤추는 중에는 보던 페이지가 넘겨받지 않으므로, 새로 고친 페이지가 다시 물어(처음 1.5초는 0.25초마다) 빈 자리를 차지합니다
    (헤드리스 Firefox와 루프백의 테스트에서 하트비트의 틈은 1초 미만, 시뮬레이션 검증). 쇼를 제어하는 브라우저에는 페이지를 둘까지만
    열어 둡니다.
  - 새 페이지가 붙은 뒤 1초가 넘도록 이전 페이지가 닫히지 않았거나, 브라우저가 이 페이지의 값을 간직하지 못하면(`sessionStorage`가
    꺼져 있거나 가득 찬 브라우저) 새로 고친 페이지는 이어받지 못하고, 이전 페이지가 닫힐 때 제어하는 페이지가 없는 것이 됩니다.
    값을 간직하지 못하는 브라우저에서는 **쇼를 제어하는 페이지에 배너가 뜹니다**: "이 브라우저는 이 탭에 아무것도 저장하지
    않습니다(세션 저장소가 꺼져 있거나 가득 참). 그래서 이 페이지를 새로 고치면 콘솔은 새 페이지로 봅니다. 쇼 중에는 이 페이지를 새로
    고치지 마십시오. ARM 상태의 쇼는 ARM이 해제되고, 진행 중인 쇼는 하트비트가 끊겨 로봇이 정지합니다." 보기만 하는 페이지에는 뜨지
    않습니다(새로 고쳐도 잃는 것이 없음). 이 배너가 보이면 그 브라우저의 설정을 고치거나 다른 브라우저를 씁니다.
  - 콘솔이 이전 페이지가 닫힌 것을 새 페이지가 붙기 **전에** 알아채는 새로 고침도 있습니다(헤드리스 Firefox와 루프백에서 38번 가운데
    4번, 2026-12-29, 시뮬레이션 검증). 이때는 자리가 잠깐 비었다가 새 페이지가 빈 자리를 차지합니다. 춤추는 중에는 그 38번 모두
    하트비트의 간격이 평소(0.25초)를 넘지 않았지만, ARMED에서는 그 사이에 Arm이 풀릴 수 있습니다. 풀리면 다시 Arm을 누릅니다.
- 제어하던 페이지가 닫혀 아무도 제어하지 않으면 남은 페이지에 "쇼를 제어하는 페이지가 없습니다. 콘솔이 로봇에 하트비트를 보내지
  않습니다. 제어하려면 이 페이지를 새로 고치십시오."가 나옵니다. 쇼가 ARMED·카운트다운·진행 중이 아닐 때는 보던 페이지가 스스로
  넘겨받습니다.
- **페이지가 콘솔의 소식을 받지 못하면** 전체 정지 줄 아래에 마지막으로 받은 시각과 함께 경고가 뜨고, 로봇 카드와 쇼 칸이 흐려지며
  상태 앞에 `?`가 붙고, T+ 시계가 멈춘 채 줄이 그어집니다. 그때 화면의 상태는 마지막으로 받은 것입니다. 명령 버튼은 눌리지 않고,
  전체 정지는 그대로 눌리며 음악은 계속 나옵니다. 콘솔 프로그램이 죽었으면 로봇은 하트비트가 끊겨 "안전 규칙" 3대로 멈춥니다.
- **제어하는 페이지는 살아 있다는 표시를 보내야 합니다.** 브라우저 안에서 페이지가 멈춰도(화면이 바뀌지 않고 버튼이 눌리지 않음) 그
  페이지의 이벤트 스트림은 열린 채입니다. 그래서 쇼를 제어하는 페이지는 자기 주 스레드에서 0.5초마다 콘솔에 표시를 보내고
  (`POST /api/alive`), 콘솔은 0.25초마다 그 표시가 언제 왔는지 봅니다. 제어하는 페이지의 표시가 3초 넘게 없으면 콘솔은 그 페이지를
  **닫힌 페이지와 똑같이** 다룹니다: 자리가 비고, 하트비트가 끊기고, ARMED의 쇼는 Arm이 풀리고, 춤추는 로봇은 "안전 규칙" 3대로
  멈춥니다(같은 탭의 새로 고침이 1초 안에 붙어 있었으면 그 페이지가 이어받음). 콘솔의 터미널에는
  `page: the controlling page (<id>) gave no sign of life for 3 s (...): it counts as closed, and the robots get no heartbeat`가 나옵니다.
  보기만 하는 페이지는 표시를 보내지 않으며 이 규칙에 들지 않습니다. 텍스트 모드에는 페이지가 없으므로 이 규칙도 없습니다.
  - 3초는 콘솔이 깨어 있던 시간으로 셉니다(콘솔이 한 번 볼 때 0.5초까지만 더함). 그래서 콘솔 자신이 멈췄다 깨어나도 살아 있는 페이지를
    닫힌 것으로 보지 않습니다. 제어를 막 넘겨받은 페이지는 첫 표시까지 3초를 온전히 받습니다. 페이지가 멈춘 때부터 하트비트가 끊기기까지는
    마지막 표시 뒤 3초에 콘솔이 보는 간격을 더한 시간입니다(헤드리스 Firefox와 루프백의 테스트가 허용하는 범위는 마지막 표시 뒤
    3.0–4.5초, 시뮬레이션 검증).
  - **멈췄던 페이지가 다시 움직이면** "이 페이지가 3 s 넘게 멈춰 있었습니다(…에 확인). …" 배너가 뜨고 그 페이지의 다음
    Arm까지 남습니다. 그 페이지는 보기만 하는 페이지가 되어 있습니다. 하트비트가 끊기면 기본 설정의 로봇은 Arm이
    풀리거나 멈추므로 쇼는 대개 쉬는 상태로 돌아와 있습니다. 쇼가 쉬는 상태가 되면 콘솔은 열려 있는 페이지 가운데 멈춰
    있지 않은, 가장 먼저 연 페이지에 자리를 줍니다: 그때까지 멈췄던 페이지가 움직이지 않았으면 다른 페이지가 자리를
    넘겨받고 멈췄던 페이지는 보기만 하는 페이지로 남으며("다른 페이지가 쇼를 제어합니다."), 열린 페이지가 그것뿐이거나
    쇼가 쉬는 상태가 되기 전에 다시 움직였으면 그 페이지가 제어를 돌려받습니다. 쇼가 카운트다운·진행 중인 동안에는(기본
    설정에서는 하트비트가 끊긴 뒤 로봇이 멈추기까지 잠깐, `--on-link-loss continue`에서는 춤이 끝날 때까지. ARMED는
    콘솔이 곧바로 풀므로 남지 않음) 자리가 비어 있으므로("쇼를 제어하는 페이지가 없습니다. …"), 로봇이 계속 춤추고
    있으면 그 페이지를 새로 고치거나 다른 페이지를 열어 자리를 차지합니다. 닫힌 것으로 본 페이지는 표시를 다시 보내기
    전에는 자리를 받지 못합니다(그 페이지의 연결이 모두 닫힌 뒤 새로 연결한 경우는 예외).
  - **쇼 동안 제어하는 탭을 열어 두고 맨 앞에 둡니다.** 브라우저는 가려진 탭의 타이머를 늦춥니다. 헤드리스 Firefox 162에서 가려진
    탭의 표시는 오디오를 켠 페이지에서 0.5초, 음악 없는 쇼의 페이지에서 1초 간격이었고 400초까지 그대로였습니다(시뮬레이션 검증). 다른
    브라우저, 최소화한 창, 잠긴 화면, 절전에서는 재지 않았습니다(미실행). 가려진 탭의 타이머를 3초 넘게 늦추는 브라우저에서는 그 탭이
    닫힌 것으로 처리되어 Arm이 풀리거나 로봇이 멈춥니다. 공연에 쓸 운영 PC와 브라우저로 리허설에서 먼저 확인합니다.
  - 제어하는 자리를 쥔 프로그램은 무엇이든 이 표시를 보내야 합니다. 이벤트 스트림만 여는 스크립트는 3초 뒤 자리를 잃습니다.
  - 멈춘 페이지의 전체 정지는 눌리지 않습니다. 다른 페이지의 전체 정지, 콘솔을 띄운 터미널의 Ctrl-C, 비상정지를 씁니다. 그래서 쇼 동안
    보기용 페이지를 하나 더 열어 둡니다(페이지는 모두 둘까지: 위). Firefox 162에서 본 멈춤의 원인 하나는 페이지가 피합니다(아래 "공연장
    음향 지연 보정"의 Firefox 항목).

**에이전트와 콘솔의 옵션:** 에이전트의 옵션은 `--` 앞에 쓰고, `--` 뒤는 `run_dance.py`의 옵션입니다.

<!-- show-agent-options:begin -->
| `show_agent.py` | 기본값 | 뜻 |
|---|---|---|
| `--name` | (필수) | 쇼에서 이 로봇의 이름. 프리셋의 `robots[].name`과 같아야 함 |
| `--key` | (필수) | 콘솔과 함께 쓰는 키 파일 |
| `--listen` | `0.0.0.0:8770` | 콘솔의 접속을 받는 주소와 포트 |
| `--enable-motion` | 끔 | 로봇을 움직이는 실행을 허용하고 시작할 때 `yes`를 물음. 없으면 모든 실행이 드라이런 |
| `--allow-bring-up` | 끔 | 전원·서보·제어 매니저를 켜는 질문에 `yes`로 답함. 댄스 옵션에 `--bring-up`이 있어야 그 질문이 나옴 |
| `--on-link-loss` | `stop` | 춤추는 중 콘솔이 조용해졌을 때 `stop`(멈춤) 또는 `continue`(계속 춤). 춤에만 해당하며, 준비(자세 이동)·ARMED·카운트다운은 값과 상관없이 멈춤 |
| `--link-loss-timeout` | `2.0` | 춤추는 중, 그리고 준비(자세 이동) 중 콘솔이 조용해진 뒤 멈추기까지 [s] |
| `--ready-timeout` | `300.0` | 준비한 로봇이 GO를 기다리는 가장 긴 시간 [s]. 지나면 시작을 취소 |
| `--log-dir` | `runs/show_agent` | 에이전트 자신의 로그 디렉터리 |
<!-- show-agent-options:end -->

<!-- show-console-options:begin -->
| `show_console.py` | 기본값 | 뜻 |
|---|---|---|
| `--preset` | (필수) | 쇼 프리셋(JSON) |
| `--key` | (필수) | 모든 에이전트와 함께 쓰는 키 파일 |
| `--listen` | `127.0.0.1:8760` | 페이지를 여는 주소와 포트. 호스트는 `127.0.0.1`이나 `localhost`만 |
| `--console` | 끔 | 텍스트 모드(브라우저와 음악 없음) |
| `--no-open-browser` | 끔 | 브라우저를 열지 않고 페이지 주소만 출력 |
| `--log-dir` | `shows_log` | 쇼 로그의 디렉터리 |
| `--new-key` | (없음) | 키 파일을 새로 쓰고 끝남. 다른 일은 하지 않음 |
<!-- show-console-options:end -->

**프리셋 (`shows/*.json`, 운영 PC에만 있음):** 모르는 키가 있으면 거부합니다(오타가 조용히 기본값으로 돌지 않게). `comment` 키는 어디에나
메모로 쓸 수 있습니다. 잘못된 프리셋은 콘솔이 시작할 때 파일과 키 이름을 대고 종료 코드 1로 끝납니다.

<!-- show-preset:begin -->
| 키 | 기본값 | 뜻 |
|---|---|---|
| `schema_version` | (필수) 1 | 프리셋 형식 버전 |
| `name` | (필수) | 쇼 이름. 쇼 로그의 디렉터리 이름에 들어감(글자·숫자·`_`·`-`·`.` 64자까지) |
| `audio` | `null` | `null`이면 음악 없는 쇼. `{"file": 경로, "song_time": 초}`: `song_time`은 모션 시각 0에 들려야 하는 곡의 위치(0 이상) |
| `lead_time` | 10 | GO부터 T0까지 [s]. 5–15 |
| `max_clock_uncertainty` | 0.010 | 시계 차이의 불확도가 이 값 [s]을 넘는 로봇이 있으면 Arm과 GO를 거부 |
| `on_robot_stop` | `stop_all` | 쇼 도중 한 대가 멈추면 나머지와 음악을 멈춤. `continue`는 아래 "안전 규칙" 4 |
| `robots[].name` | (필수) | 로봇 이름. 그 로봇 에이전트의 `--name`과 같아야 함 |
| `robots[].agent` | (필수) | 에이전트 주소 `호스트:포트`(포트를 빼면 8770) |
| `robots[].model_version` | `null` | 에이전트가 보고해야 하는 번들의 하드웨어 버전(`v1.2`, `v1.3`). `null`이면 비교하지 않음 |
| `robots[].contract_sha256` | `null` | 에이전트가 보고해야 하는 번들 `contract.json`의 sha256. `null`이면 비교하지 않음 |
| `robots[].start_offset` | 0 | 이 로봇의 시작에 더하는 시간 [s]. 양수면 늦게. `lead_time` + `start_offset`은 4–20 s여야 함 |
| `robots[].position` | `null` | 바닥 표시 `[x, y, yaw]`(m, m, rad), 모든 로봇이 함께 쓰는 바닥 좌표. `on_robot_stop: continue`의 무대 겹침 판정에만 씀 |
<!-- show-preset:end -->

**여러 대, v1.2와 v1.3 혼합:** 예제는 `shows/example_two_robots.json`입니다.

- UPC마다 에이전트를 하나씩 띄우고, 각 에이전트는 **자기 로봇의 하드웨어 버전으로 만든 번들**을 지정합니다. 런타임의 하드웨어 버전
  검사(위 "하드웨어 버전 검사")는 쇼에서도 그대로여서, 버전이 다른 번들은 점검이나 준비에서 댄스 프로세스가 연결 단계에 멈추고 그 로봇은
  READY가 되지 않습니다. 사유는 카드의 "최근 결과"와 Arm 거부 문구에 나옵니다.
- 하드웨어 버전을 보고하지 않는 코어의 로봇은 그 UPC의 댄스 옵션(`--` 뒤)에 `--robot-model-version v1.3`처럼 적습니다.
- 프리셋의 `model_version`은 콘솔이 에이전트가 보고한 번들의 버전과 비교하는 값입니다. 다르면 그 로봇은 준비도 Arm도 되지 않습니다.
  로봇 자체의 버전은 콘솔이 아니라 UPC의 런타임이 검사합니다.
- GO는 모든 로봇이 ARMED이고, 모션 시작 시각(`--start-time`)이 서로 같고, 음악이 있으면 모든 로봇의 배속이 1이고, 시계 불확도가
  `max_clock_uncertainty` 안일 때만 나갑니다. 모션 길이가 서로 다르면 배너로 알리기만 합니다.
- 로봇마다 음악과의 어긋남이 다르면 `start_offset`으로 로봇별로 옮깁니다.
- 프리셋의 로봇은 전부 쇼에 들어갑니다. 한 대를 빼고 하려면 그 로봇이 없는 프리셋을 따로 만듭니다.
- 한 번에 한 콘솔만 로봇을 제어합니다. 둘째 콘솔은 보기와 정지만 할 수 있고, 첫 콘솔이 5초 넘게 조용하거나 로봇이 쉬는
  상태(IDLE, DONE)일 때 운영자의 명령으로 제어를 넘겨받습니다. 둘째 콘솔의 정지는 그 순간 로봇에서 돌고 있는 것을 멈출
  뿐, 제어하는 콘솔이 이미 보낸 명령을 막지 않습니다(정지 횟수는 콘솔마다 따로 셈): 그 명령이 정지보다 늦게 닿으면
  실행됩니다(늦게 닿은 준비는 로봇을 시작 자세로 움직임). 제어하는 콘솔의 전체 정지는 그 콘솔이 보낸 명령을 에이전트가
  거부하게 하고, 아직 보내지 않은 명령을 거두고, 가는 중이던 명령이 돌아오면 정지를 한 번 더 보냅니다. 그래서 쇼를 멈출
  때는 제어하는 콘솔에서 전체 정지를 누르거나 비상정지를 씁니다. 둘째 콘솔에서 눌렀으면 몇 초 동안 로봇을 지켜보고, 다시
  움직이면 한 번 더 누르거나 비상정지를 씁니다. 둘째 콘솔이 보내는 정지는 그 운영자가 누른 것뿐입니다: 콘솔이 답을 받은
  정지를 스스로 다시 여는 것은 그 응답이 보인 바로 그 댄스 프로세스가 남아 있고 자기가 그 로봇을 제어하는
  동안뿐이라("안전 규칙" 2), 쉬는 로봇에 누른 정지가 나중에 다른 콘솔이 시작한 쇼를 멈추는 일은 없습니다. 그래서 보기만
  하는 콘솔이 누른 정지는 댄스 프로세스가 끝나지 않아도 그 콘솔이 다시 열지 않습니다(그 로봇의 줄에 `its dance process
  did not end after a stop`만 나옴. 에이전트가 12초 뒤 강제로 끝냄). 브라우저 탭도 먼저 연 페이지 하나만 쇼를 제어하고
  음악을 틀며, 페이지는 세 개까지만 열립니다(위 "페이지를 여럿 열거나 새로 고칠 때").
- 프리셋의 로봇 이름이 그 에이전트의 `--name`과 다르거나 키 파일이 다르면 그 로봇의 카드에 "이 콘솔은 이 로봇에 명령하거나 이 로봇을
  정지시킬 수 없습니다"가 나옵니다. 이름을 서명에 넣기 때문에, 한 로봇에 보낸 요청을 망 안의 기기가 다른 로봇에 보내도 받아들여지지
  않습니다. 대신 **이름이 틀린 콘솔은 그 로봇을 웹으로 멈출 수도 없으므로** 쇼 전에 모든 카드에 이 문구가 없는지 봅니다.

**리허설 (동작 없음):** 에이전트를 `--enable-motion` 없이 시작하면 `yes`를 묻지 않고, 그 에이전트의 모든 실행이 `--mode dry-run`이 됩니다.

    python3 show_agent.py --name robot1 --key show.key -- \
        --bundle bundles/<B> --address 192.168.30.1:50051 --mode playback --stage-half-size 2 3

댄스 프로세스는 로봇에 연결해 상태를 읽고 매 스텝의 명령을 계산하지만 아무것도 보내지 않습니다. 콘솔과 페이지에서는 점검 → 준비 → Arm →
GO → 음악이 실제 쇼와 똑같이 진행되고, 페이지에 "드라이런: 다음 로봇은 움직이지 않습니다" 배너가 뜹니다. 새 장소에서는 이것부터 해서
네트워크, 시계 불확도, 음악, 그리고 "최근 쇼" 표의 시작 지연(10 ms 이하여야 함)과 최대 스케줄 슬립을 봅니다. 표의 "첫 명령 전송"은
드라이런에서는 비어 있습니다(보낸 명령이 없음).

**텍스트 모드:** 브라우저와 음악 없이 터미널에서 명령을 입력합니다(음악 파일이 없어도 시작함).

    python3 show_console.py --preset shows/my_show.json --key show.key --console

명령은 `status`, `check <로봇>`, `prepare <로봇>`(로봇이 보이는지, 주변이 비었는지, 바닥 표시 위인지 묻고 `yes`를 입력해야 함),
`cancel <로봇>`, `arm`, `disarm`, `go`, `wait [초]`, `stop`, `quit`, `help`입니다. Ctrl-C는 전체 정지입니다. 쇼 도중에는 `quit`을
받지 않으며(`stop` 먼저), 쇼 도중 입력이 끝나면(터미널 닫힘) 모든 로봇을 멈춥니다.

- `status`는 로봇마다 최근 실행의 결과와 사유를 `last: <결과> (<사유>)`로 보여 줍니다. 결과를 남기지 못한 실행(점검이 연결 단계에서
  끝난 경우 등)은 `last: failed (<사유>)`입니다. 점검이 왜 실패했는지는 여기서 봅니다.
- `disarm`은 어느 상태에서나 받아 모든 로봇에 보냅니다. 응답을 잃은 Arm 때문에 한 로봇만 ARMED로 남았을 때도 이것으로 풉니다.
- 정지가 확인되지 않은 로봇이 있으면 `status`에 그 로봇과 함께 나오고 `arm`과 그 로봇의 `check`·`prepare`를 받지 않습니다
  (`... its stop is not confirmed ... The Check was not sent.`. 다시 연 정지는 `... its stop is open again ...`). 콘솔을 Ctrl-C나
  종료 신호로 끝내면(페이지 모드의 콘솔도 같음) 모든 로봇에 정지를 보내고, 정지가 확인되지 않은 로봇이 남아 있으면 3초까지 더
  시도한 뒤 `NO ANSWER TO THE STOP FROM <로봇>, and the console sends none after it ended. Use the robot's emergency stop if it still
  moves.`를 출력하고 끝납니다. 답이 없었다는 뜻이며, 답하지 못한 에이전트가 정지를 이미 따랐을 수도 있습니다. 텍스트 모드의 `quit`과
  입력의 끝은 이 3초와 이 줄 없이 끝납니다(확인되지 않은 정지는 끝나면서 한 번 더 보낼 뿐임). 그래서 `status`에 확인되지 않은 정지가
  보이는 동안에는 `quit`으로 끝내지 않습니다. 끝난 콘솔은 정지를 더 보내지 않습니다.

**공연장 음향 지연 보정:** 운영 PC가 소리를 장치에 넘긴 때부터 그 소리가 무대에서 들릴 때까지의 시간(사운드 카드, 케이블, 앰프·스피커의
처리, 공기 1 m에 약 3 ms)을 "출력 트림"으로 적어 음악을 그만큼 일찍 보냅니다. "지연 바이어스"는 쇼의 음악을 일부러 늦추는 시간이며
보정용 클릭음에는 들어가지 않습니다(클릭음은 출력 트림만큼만 일찍 나가므로, 바이어스를 적어 둔 채 보정해도 트림이 달라지지 않음). 값은
프리셋 옆의 `<프리셋 이름>.venue.json`에 콘솔이 저장합니다. 파일이 없으면 둘 다 0이고 페이지에 "이 공연장의 음향 지연이 보정되지
않았습니다" 배너가 뜹니다(쇼를 막지는 않음).

1. 공연에 쓸 출력 장치, 음량, 스피커 배치를 그대로 연결하고 "오디오 켜기"를 누릅니다.
2. "이 공연장의 음향 지연"을 펼치고 "클릭음 시작"(Start the click)을 누릅니다. 1초마다 클릭음이 나고, 그 소리가 들려야 하는 순간에
   화면의 칸이 번쩍입니다.
3. 관객 자리에서 듣고 보면서 소리와 번쩍임이 맞을 때까지 출력 트림을 ±1·±10 ms 버튼으로 옮깁니다.
4. "보정값으로 저장"(Save as calibrated)을 누릅니다. "입력값으로 저장"(Save as typed)은 값만 저장하고 보정했다는 표시는 남기지 않습니다.

- **한계:** 눈과 귀로 맞추는 방법이라 정밀도는 사람이 구별하는 만큼입니다(이 저장소에서 재지 않음). 번쩍임은 화면 지연(1–3프레임)만큼
  늦습니다. 마이크로 자동 측정하는 기능은 없습니다. 트림은 보정한 자리 하나에 맞으며, 스피커에서 더 먼 자리는 1 m에 약 3 ms씩 늦게
  듣습니다. 값은 ±1 s 안에서만 받습니다.
- **블루투스 스피커·이어폰, HDMI로 연결한 TV·AV 리시버는 쓰지 않습니다.** 지연이 크고 연결할 때마다 달라질 수 있어 한 번 잰 트림이
  맞는다고 볼 수 없습니다(이 저장소에서 재지 않음). 유선 출력을 씁니다.
- **쇼 동안 쇼를 제어하는 탭을 화면에 보이게 두고, PC의 절전과 화면 잠금을 끕니다.** 브라우저는 가려진 탭의 타이머를 늦추므로 음악 예약의
  측정이 나빠지고, 3초 넘게 늦어지면 콘솔이 그 페이지를 닫힌 것으로 봅니다(위 "페이지를 여럿 열거나 새로 고칠 때"). PC가 잠들면 음악과
  하트비트가 끊겨 로봇이 멈춥니다(아래 "안전 규칙" 3).
- **출력 장치가 바뀌면**(헤드폰을 꽂음, 출력 전환) 페이지가 알리고 "오디오 다시 켜기"(Enable audio again)를 요구합니다. 누르기 전에는
  Arm과 GO가 눌리지 않습니다. 장치가 달라졌으면 보정도 다시 합니다.
- **음악의 예약에 음향 장치의 지연이 들어 있지 않을 수 있고, Firefox에서는 언제나 들어 있지 않습니다.** 페이지는 Firefox(Gecko 계열
  브라우저 전부, 브라우저가 밝히는 이름으로 구별)에는 출력 타임스탬프와 출력 지연을 **묻지 않습니다**. Firefox 162에서 그 질문이
  페이지를 영영 멈추게 하는 일이 있었기 때문입니다(Mozilla 버그 2087988. 헤드리스 Firefox 162와 루프백에서, 묻는 페이지는 2447번
  불러와 9번 멈췄고 묻지 않는 페이지는 6285번에 0번, 2026-12-29, 시뮬레이션 검증). 대신 오디오 시계와 페이지 시계를 직접 짝지어
  예약하며, 이는 Firefox의 타임스탬프가 주던 것과 같은 대응입니다. 그래서 Firefox에서는 음악이 음향 장치의 지연만큼 늦게 나가고
  (2026-12-28의 헤드리스 측정에서 Firefox가 보고한 값은 24–33 ms), 페이지는 이를 **자동으로 보상하지 않으며** 그 값을 알지도
  못합니다: 출력 지연 칸은 비고, 쇼 로그의 `output_latency_s`는 `null`, `carried_s`는 0입니다. 오디오 칸에는 늘 "이 페이지는 이
  브라우저에 출력 타임스탬프와 음향 장치의 지연을 묻지 않습니다. …"가 뜹니다. 다른 브라우저에는 묻고, 타임스탬프에 든 지연이 0에
  가깝고 보고된 출력 지연이 3 ms를 넘으면 "이 브라우저의 타임스탬프에는 음향 장치의 지연(보고값 …)이 포함되지 않습니다. 이
  브라우저와 이 음향 장치로 공연장 음향 지연을 보정하십시오."를 띄웁니다. 클릭음도 같은 경로를 쓰므로 그 브라우저와 그 장치로 보정한
  트림에는 이 값이 들어가지만, 보정하지 않은 쇼는 그만큼 늦습니다. 그래서 **보정한 브라우저와 장치를 쇼에서도 그대로 씁니다**(다른
  브라우저로 옮기면 다시 보정). 쇼 로그에는 타임스탬프에 든 지연(`carried_s`)과 보고된 출력 지연(`output_latency_s`)이 남습니다
  (헤드리스 Firefox에서 시뮬레이션 검증. 묻는 브라우저의 경로는 가짜 오디오 장치로만 테스트했고, Chrome·Edge·Safari와 실제 음향
  장치에서는 실행하지 않음, 미실행).

**안전 규칙:**

1. **웹의 전체 정지는 비상정지가 아닙니다.** 운영 PC, 브라우저와 콘솔, 네트워크, UPC, 에이전트, 댄스 프로세스가 모두 동작해야 로봇에
   닿습니다. 쇼 동안 **로봇마다 한 사람이 그 로봇의 비상정지를 쥐고** 있습니다. 페이지나 콘솔이 정지가 확인되지 않았다고 알리면
   (페이지의 "정지가 확인되지 않았습니다" 배너, 콘솔이 끝날 때의 `NO ANSWER TO THE STOP FROM ...`) 로봇이 아직 움직이는 한 비상정지를 누릅니다.
   프리셋의 로봇 이름이 에이전트의 `--name`과 다르거나 키가 다른 콘솔은 그 로봇을 **멈출 수도 없습니다**(카드에 "이 콘솔은 이 로봇에
   명령하거나 이 로봇을 정지시킬 수 없습니다"). 쇼 전에 이 문구가 없는지 확인합니다.
2. **정지에 걸리는 시간.** 전체 정지는 콘솔이 모든 에이전트에 동시에 보내고, 에이전트가 댄스 프로세스에 SIGTERM을 보내며, 런타임은
   Ctrl-C와 같은 경로로 끝냅니다(베이스 속도 0, 스트림 취소, 파라미터 원복, 기록). 에이전트의 주 스레드가 0.5초 안에 정지를 넘겨받지
   못하면 요청을 받은 스레드가 SIGTERM을 직접 보냅니다. 그래서 댄스 프로세스는 같은 정지에 신호를 여러 번 받을 수 있고, 첫 신호만
   따릅니다. 그때 댄스 프로세스가 아직 없으면(준비를 막 시작하는 중) 신호는 보내지 않고 정지를 기억해 두었다가, 주 스레드가 돌아오면
   그 사이에 시작된 것에 적용합니다.
   - **정지는 확인될 때까지 계속 보냅니다.** 로봇마다 0.25초 간격으로 다시 보내고(시도마다 1초까지 기다림, 횟수 제한 없음), 시도마다 새
     연결과 세션의 연결 두 길로 함께 보냅니다. 새 시도는 앞 시도의 요청이 끝났든 아니든 제 간격에 시작하고, 1초 안에 답이 없는 시도는
     그 요청이 무엇을 하고 있든(붙잡힌 연결, 한 바이트씩 오는 응답) 실패로 셉니다. 에이전트가 정지에 답하거나, 그 뒤에 받은 상태가
     댄스 프로세스가 없음(IDLE, DONE)을 보이면 그칩니다. 콘솔이 끝나면 더 보내지 않습니다. 버튼은 1초 안에 돌아오고, 그때까지 답이 없는
     로봇은 "정지가 확인되지 않음"으로 표시된 채 뒤에서 계속 시도합니다. 콘솔 로그의 첫 줄은 `NO ANSWER TO THE STOP YET`입니다(답이
     아직 없다는 뜻이며, 답이 늦는 에이전트는 정지를 이미 따랐을 수 있음). 에이전트가 서명한 거부로 답했으면 `THE STOP WAS REFUSED`
     입니다. 서명 없는 거부는 누가 보냈는지 알 수 없으므로 답이 없는 것으로 적습니다.
   - **전체 정지를 여러 번 눌러도 시도의 간격은 그대로입니다.** 새 정지의 첫 시도는 곧바로 나가고 그 뒤로는 0.25초마다 하나입니다.
     정지를 되풀이하고 있는 로봇에 전체 정지를 다시 누르면 원인과 횟수만 적고 시도를 따로 시작하지 않습니다(스레드를 그 간격에 맞춰
     세어 두었으므로, 몰아서 시작하면 제때 나갈 다음 시도에 쓸 스레드가 남지 않음). 확인된 뒤에 누른 정지는 다시 곧바로 나가고, 콘솔이
     끝날 때는 열려 있는 정지를 마지막으로 한 번 더 보냅니다. 그 로봇의 정지 스레드가(새 연결용도 세션의 연결용도) 모두 요청에 묶여
     있고 그 가운데 가장 오래된 요청이 시한 1초를 넘겼을 때만 카드에
     `no further stop can be sent for now: every request sent so far is still under way, the oldest beyond its time limit of 1 s`가
     나옵니다. 스레드가 시한 안의 요청으로 바쁠 뿐일 때는 나오지 않습니다.
   - **정지 전에 누른 명령은 정지 뒤에 나가지 않습니다.** 점검, 준비, Arm, GO는 누른 때의 정지 횟수를 기억하고, 다른
     명령이나 정지의 요청을 기다리는 사이에 정지(전체 정지든 콘솔이 스스로 건 정지든)가 왔으면 보내지 않고 거부합니다:
     `<로봇>: a stop arrived; the Check was not sent.`, `<로봇>: a stop arrived; the Prepare was not sent.`, `A stop
     arrived; the Arm was not sent.`, `A stop arrived; the GO was not sent.`. Arm은 로봇마다 보내기 직전에, GO는 시계를
     잰 뒤 보내기 직전에 한 번 더 봅니다. Arm을 보내는 도중에 정지가 왔으면 이미 Arm한 로봇을 해제하고 `A stop arrived
     while the Arm was sent: no show is armed.`를 알립니다. 정지가 그 Arm이나 GO를 앞질러 에이전트에 먼저 닿았으면
     에이전트의 거부 문장이 대신 나옵니다(`<로봇>: This console asked for a stop after it made this command; the command
     was not carried out.`, GO는 `GO failed (<로봇>: This console asked for a stop ...). Every robot was sent a stop.`).
     어느 쪽이든 쇼는 ARMED가 되지 않고 시작하지 않습니다. 명령이 이미 나간 뒤에 온 정지는 그 명령이 돌아온 때 모든
     로봇에 한 번 더 보냅니다(`... a stop arrived while the Prepare of <로봇> was sent. Every robot was sent the stop
     again.`). 그 명령이 정지보다 늦게 에이전트에 닿아도 에이전트는 실행하지 않습니다: 점검, 준비, Arm, GO와 정지는
     콘솔의 정지 횟수를 싣고, 에이전트는 자기가 받은 정지보다 먼저 만든 명령을 409 `stopped`로 거부합니다(아래 "콘솔과
     에이전트 사이의 프로토콜"의 "정지 표식"). 정지보다 먼저 닿은 명령이 시작한 것은 그 정지가 끝냅니다. 시작 취소와 ARM
     해제는 정지 뒤에도 보냅니다(끝내거나 거두는 명령). 정지 뒤에는 필요한 명령을 다시 누릅니다.
   - **정지에 쓰는 스레드는 콘솔이 시작할 때 모두 만들어 둡니다.** 로봇마다 일곱 개입니다: 시도를 시작하고 시한을 세는 스레드 하나, 새
     연결로 보내는 스레드 다섯, 세션의 연결로 보내는 스레드 하나. 전체 정지(버튼, 텍스트 모드의 `stop`, 콘솔이 스스로 거는 정지)는
     스레드를 새로 만들지 않고 이 스레드들을 깨우기만 하므로, 쇼 도중에 운영 PC가 스레드를 더 만들지 못하게 되어도 정지는 모든 로봇에
     나가고 되풀이됩니다. 이 스레드를 하나라도 시작하지 못한 콘솔은 뜨지 않습니다(`error: The console cannot start: ...`, 종료 코드
     1). 시작한 뒤 콘솔이 스레드를 새로 만드는 것은 GO를 보낼 때뿐이고, 그때 만들지 못하면 GO 전체가 실패해 모든 로봇이 정지를
     받습니다(규칙 6). 남는 한계: 페이지의 전체 정지 버튼이 콘솔에 닿으려면 콘솔의 페이지 서버가 그 연결을 받을 스레드를 만들 수 있어야
     합니다. 그런 PC에서 버튼이 듣지 않으면 콘솔을 띄운 터미널의 Ctrl-C와 비상정지를 씁니다.
   - **확인으로 치는 것은 에이전트가 서명한 응답뿐입니다.** 정지의 응답도 그 뒤의 상태도 그 요청에 묶인 에이전트의 서명이 맞아야
     하고, 서명이 없거나 틀린 `200`은 응답이 없는 것과 똑같이 다룹니다(확인되지 않음, 배너, 다시 보냄). 망 안의 기기가 에이전트 대신
     "멈췄다"고 답해도 정지는 확인되지 않고, 그 로봇의 하트비트는 끊깁니다(규칙 8).
   - **정지가 확인되지 않은 로봇에는 하트비트를 보내지 않습니다**(상태만 물음). 에이전트가 정지에 답하지 않은 경우의 대비책입니다
     (답하고도 댄스 프로세스가 남아 다시 연 정지는 아래). 그래서 그 로봇의 에이전트는 아래의 "하트비트가 끊긴"
     규칙으로 스스로 멈춥니다: 정지 요청만 닿지 않고 다른 요청은 닿는 경우에도 그렇습니다. 그동안 Arm은 받지 않고, 그 로봇의 점검과
     준비도 보내지 않고 거부합니다(정지 시도가 운영자의 명령 때문에 늦어지는 일이 없음). 에이전트를
     `--on-link-loss continue`로 시작했으면 이 대비책이 없습니다(규칙 3).
   - **에이전트가 답한 정지도 상태와 맞춰 봅니다.** 정지의 응답(에이전트의 상태)에 댄스 프로세스가 있었으면 콘솔은 그 프로세스를
     기억합니다. 에이전트가 정지에 답한 뒤 14초(강제 종료의 12초 + 2초)가 지나도 그 에이전트의 상태가 **같은** 댄스 프로세스가 남아
     있다고 하면 콘솔은 그 정지를 다시 엽니다: 카드가 "정지가 확인되지 않음"으로 돌아가고(콘솔 로그 `THE STOP IS OPEN AGAIN`), 하트비트를
     끊고, 정지를 다시 보냅니다. 다시 연 정지는 정지 요청의 응답으로는 닫히지 않고 그 프로세스가 없다는 상태(댄스 프로세스 없음, 또는
     다른 댄스 프로세스)가 와야 닫히며, 그때까지 그 로봇은 하트비트를 받지 못합니다. 이 경우에는 하트비트가 끊겨도 로봇이 스스로
     멈추리라고 기대할 수 없습니다: 에이전트의 정지와 12초 뒤의 강제 종료가 그 프로세스를 끝내지 못한 상태이고, 하트비트가 끊겼을 때
     에이전트가 하는 일도 같은 정지입니다. 로봇이 움직이면 비상정지를 씁니다. 페이지는 이 경우를 확인되지 않은 정지와 다른
     경고 배너("다음 로봇의 정지가 다시 열렸습니다: …")와 카드 문구("이 로봇의 정지가 다시 열렸습니다(…)")로 알립니다. 카드에 함께
     나오는 사유 `its agent answered the stop N s ago and still reports the same dance process (...)`는 콘솔의 문장 그대로라 한국어
     화면에서도 영어이고, 콘솔의 문제 줄 `its stop is open again: ...`은 페이지가 자기 말로 옮깁니다("정지가 다시 열림: …").
     응답에 댄스 프로세스가 없었던 정지(쉬는 로봇에 누른 정지)는 지켜보지 않습니다: 그 뒤에 그 로봇에서 시작된 춤은 이 정지와
     무관합니다. 다른 댄스 프로세스가 보이거나 이 콘솔이 그 로봇을 제어하지 않게 된 상태가 오면, 또 운영자가 그 로봇에 점검이나
     준비를 새로 보내면 지켜보기를 그칩니다.
   - 가짜 로봇 테스트에서는 버튼부터 로봇의 정지 명령까지 1.4–7 ms, 댄스 프로세스가 끝나기까지 0.53–0.61 s였습니다(2026-12-29, 한 PC
     안, 시뮬레이션 검증). 실제 로봇과 실제 네트워크에서 잰 값은 없습니다(미실행).
   - 정지 요청이 닿지 않으면(네트워크 끊김, 운영 PC 고장, 에이전트가 정지 요청에만 답하지 못함) 에이전트가 콘솔의 하트비트(0.25초
     간격)가 끊긴 것을 보고 스스로 멈춥니다: 춤추는 중과 준비(자세 이동) 중에는 기본 2.0초 뒤(`--link-loss-timeout`), 카운트다운 중에는
     1.0초 뒤입니다. 망이 요청을 막기만 한다면 이것이 소프트웨어 정지가 시작되기까지의 가장 긴 시간입니다. 하트비트를 붙잡았다가 늦게
     넘기는 기기가 있어도 여기에 챌린지의 유효 시간 2초가 더해질 뿐입니다(규칙 8). 가짜 로봇 테스트에서 정지 요청만 닿지 않게 한 로봇은
     버튼 뒤 약 2.6초에 댄스 프로세스가 끝났습니다(`link_loss`. 2026-12-29, 한 PC 안, 시뮬레이션 검증).
   - 댄스 프로세스가 SIGTERM에 끝나지 않으면(SDK 호출 안에서 멈춤) 8초 뒤 로봇 카드에 표시하고 12초 뒤 강제로 끝냅니다(SIGKILL).
     그때 로봇은 번들의 hold time(v15: 관절 1.0 s, 베이스 0.3 s) 뒤에 서고 바꾼 파라미터는 원복되지 않습니다(아래 "신호와 멈춘 실행"의
     `kill -9`와 같음).
   - 에이전트가 죽으면(`kill -9` 포함) Linux 커널이 댄스 프로세스에 SIGTERM을 보냅니다. UPC가 통째로 멈추면 로봇은 hold time 뒤에 섭니다.
3. **콘솔과 연결이 끊기면 멈춥니다(기본).** 준비의 시작 자세 이동 중에는 `--link-loss-timeout`(2.0초) 조용하면 이동을 멈추고, ARMED에서는
   1초 조용하면 Arm이 풀리고, 카운트다운에서는 1초 조용하면 시작하지 않으며, 춤추는 중에는 `--link-loss-timeout`(2.0초) 뒤 멈춥니다.
   점검(드라이런)과 READY로 서 있는 동안은 이 규칙에 들지 않습니다(움직이는 것이 없음. READY는 `--ready-timeout` 뒤 시작을 취소).
   하트비트는 쇼를 제어하는 페이지가 열려 있고 살아 있다는 표시를 보내는 동안만 나가므로, **그 탭을 닫거나, 그 페이지가 3초 넘게
   멈추거나, 운영 PC가 잠들어도 로봇이 멈춥니다**(위 "페이지를 여럿 열거나 새로 고칠 때"). 제어하는 페이지를
   같은 탭에서 새로 고치는 것은 끊긴 것으로 보지 않습니다(새 페이지가 붙은 뒤 1초 안에 이전 페이지가 닫힌 경우. 다른 탭이나 복제한
   탭은 이어받지 않음). 예외가 있습니다(위 "페이지를 여럿 열거나 새로 고칠 때"): 페이지가 이미 세 개 열려 있을 때의 새로 고침은
   이어받기가 아니어서 ARMED면 Arm이 풀리고 제어가 다른 페이지로 넘어갈 수 있고, 콘솔이 이전 페이지가 닫힌 것을 먼저 알아챈 새로 고침도
   ARMED에서 Arm을 풀 수 있으며, 탭의 값을 간직하지 못하는 브라우저(제어하는 페이지가 배너로 알림)에서는 새로 고침이 탭을 닫은 것과
   같습니다. 반대로, 복제한 탭이 붙은 지 1초 안에 원래 탭이 닫히면 콘솔은 그것을 새로 고침으로 보고 제어를 넘깁니다.
   - **하트비트는 에이전트의 응답이 콘솔에 닿고 있어야 세어집니다.** 하트비트는 에이전트의 직전 응답에 실려 온 챌린지를 싣고, 에이전트는
     하트비트 하나를 그 챌린지를 낸 때부터 2초까지만 콘솔이 있다는 표시로 셉니다(아래 "콘솔과 에이전트 사이의 프로토콜"). 그래서
     하트비트는 에이전트에 닿는데 에이전트의 응답이 콘솔에 닿지 않는 망에서는, 콘솔이 마지막 응답을 받은 뒤 2초 + `--link-loss-timeout`
     (기본 4초) 안에 춤이 멈춥니다. 이때는 콘솔도 3초 동안 응답이 없는 그 로봇을 잃은 것으로 보고 쇼를 멈춥니다(규칙 4). 챌린지가
     오래되어 거부된 하트비트의 응답(409 `stale`)도 에이전트가 서명한 응답이고 상태와 새 챌린지를 싣습니다. 콘솔은 그것을 그 로봇의
     응답으로 세므로, 응답을 여러 번 잃은 뒤 그 거부 하나만 닿아도 로봇을 잃은 것으로 보지 않고 다음 하트비트부터 다시 세어집니다.
   - 에이전트를 `--on-link-loss continue`로 시작하면 **춤추는 중에는** 연결이 끊겨도 끝까지 춥니다. 이 옵션은 춤에만 해당하고, 준비·ARMED·
     카운트다운의 규칙은 옵션과 상관없이 같습니다.
   - `continue`는 소프트웨어 대비책을 포기하는 선택입니다. 연결이 끊긴 동안은 물론, **정지 요청이 닿지 않는 로봇도 하트비트가 끊겨서
     멈추지 않습니다**(규칙 2의 대비책 없음). 콘솔은 정지를 계속 보내고 배너를 띄우지만 그 로봇의 춤을 끝내는 것은 런타임의 검사와
     비상정지뿐입니다. 그래서 페이지에 배너가 뜨고 에이전트가 시작할 때 경고를 출력합니다.
4. **한 대가 멈추면 모두 멈춥니다(기본 `on_robot_stop: stop_all`).** 쇼 도중 한 로봇이 정지 코드, 오류, 거절로 끝나거나 3초 동안
   응답하지 않으면 콘솔이 나머지 로봇과 음악을 멈춥니다. 이 침묵은 콘솔이 깨어 있던 시간으로 셉니다: 콘솔은 규칙을 볼 때마다(0.05초
   간격) 그 사이에 응답한 로봇의 침묵을 0으로 돌리고, 응답하지 않은 로봇에는 지난번에 본 뒤로 흐른 시간을 0.5초까지만 더합니다.
   그래서 콘솔 자신이 돌지 못한 시간(운영 PC가 멈췄다 깨어남)은 아무리 길어도 0.5초로만 세고, 한 번의 멈춤으로는 응답하던 로봇을 잃은
   것으로 보지 않습니다(그동안 하트비트가 끊겼으므로 로봇은 규칙 3대로 이미 멈췄을 수 있고, 그때는 "멈춘 로봇"임). 물은 것이 실패했는지는
   따지지 않습니다: 답이 없는 질문, 끝나지 않는 질문, 묻지 못한 질문이 똑같이 침묵입니다. 깨어 있는 콘솔은 사라진 로봇을 마지막 응답 뒤 3초를
   조금 넘겨 알아채고, 자꾸 멈추는 콘솔도 일곱 번 멈춘 뒤에는 알아챕니다(멈춤 하나가 0.5초로 세어짐). ARMED의 쇼도 같은 침묵으로 로봇을 잃으면 Arm이 풀립니다.
   `continue`는 나머지가 계속 추게 합니다. 멈춘 로봇은 자기 무대 안 어디든 서
   있을 수 있고 나머지는 그것을 보지 못하므로, 모든 로봇에 `position`이 있고 무대 사각형(바닥 표시 ± 그 에이전트의
   `--stage-half-size`)이 서로 겹치지 않을 때만 받아들입니다(겹치거나 닿으면 Arm 거부). 이 사각형은 베이스 중심이 머무는 범위일 뿐 팔과
   몸의 폭은 들어 있지 않고, 표시의 yaw는 계산에 쓰지 않습니다(로봇이 바닥 좌표의 x축을 보고 설 때만 정확). 무대 사이에 팔 길이
   이상의 간격을 따로 둡니다.
5. **시작 시각을 못 맞춘 로봇은 시작하지 않습니다.** 보장하는 것은 셋입니다: 춤 명령은 시작 시각 전에 나가지 않고, 시작 시각이 이미
   지났거나 0.2초 안으로 남은 실행은 스트림을 열지 않고 `declined`(`start time missed`)로 끝나며, 스텝 0이 시작 시각보다 10 ms 넘게
   늦게 시작하면(`--max-start-delay`) 아무것도 보내기 전에 `[loop_delay]`로 멈춥니다. 에이전트는 시작 시각이 자기 시계로 3–20초 뒤인
   GO만 받습니다. 시작하지 못한 로봇은 4의 "멈춘 로봇"입니다.
   - **보장하지 않는 것:** 스텝 0 안에서 하는 일(정책 모드의 첫 추론, 스트림의 첫 전송)은 위 검사 뒤에 오므로 첫 명령은 스텝 0의 시작보다
     늦게 나갑니다. 그 시각이 기록의 `first_command_delay_s`(동기 표의 "첫 명령 전송")입니다. 그리고 **잃은 시간은 따라잡지 않습니다**:
     한 주기 안의 지연은 다음 스텝들이 곧바로 시작해 메우지만, 그보다 길게 늦은 스텝 뒤에는 그만큼 뒤처진 채 끝까지 춥니다. 그런 실행도
     `completed`로 끝나며, 뒤처짐이 슬립 한계(기본 100 ms)를 넘어야 `[loop_delay]`로 멈춥니다. 그래서 시작 지연만 보지 않고 첫 명령
     전송과 최대 스케줄 슬립을 함께 봅니다.
6. **음악이 예약되지 않으면 아무도 시작하지 않습니다.** 음악이 있는 쇼에서 페이지가 첫 로봇의 시작 2초 전까지 예약을 확인해 주지
   않으면 콘솔이 모든 로봇을 시작 전에 멈춥니다. GO를 한 대라도 받지 않았을 때도 모두 멈춥니다: 에이전트가 거부했거나, 2.5초 안에 답이
   없거나(그 요청이 그 뒤 어떻게 되든), 운영 PC가 그 GO를 보낼 스레드를 만들지 못했거나, GO를 보내는 중에 콘솔 안에서 다른 오류가 난
   때입니다. 콘솔은 `GO failed (...). Every robot was sent a stop.`을 알리고, 이미 시작 시각을 받은 로봇도 정지를 받으므로 혼자
   시작하지 않습니다.
7. **움직임은 언제나 사람의 행위 뒤에만 옵니다.** UPC에서 입력한 `yes`, 로봇마다 체크 두 개와 길게 누르는 준비, 길게 누르는 Arm(60초 뒤
   풀림), 길게 누르는 GO(Arm 한 번에 한 번)입니다.
8. **쇼 네트워크는 로봇 전용 유선망으로 두고 외부망과 분리합니다.** 서명은 아래까지만 막아 주므로 전용 유선망은 그대로 필요합니다
   (프로토콜은 아래 "콘솔과 에이전트 사이의 프로토콜").
   - 키가 없는 망 안의 기기가 **할 수 없는 것:** 요청을 지어내기, 한 로봇에 보낸 요청을 다른 로봇이 따르게 하기(서명에
     로봇 이름이 들어감), 시작 쪽 명령(세션, 점검, 준비, Arm, GO)을 붙잡았다가 그 챌린지가 나온 지 2초가 넘은 뒤에
     따르게 하기, 같은 요청을 두 번 따르게 하기(정지 요청은 아래 "할 수 있는 것"의 예외), 이 콘솔의 정지가
     에이전트에 닿은 뒤에 그 전에 만든 시작 쪽 명령을 따르게 하기(명령과 정지가 콘솔의 정지 횟수를 싣고, 에이전트는 그
     횟수를 적어도 60초 동안 기억함. 녹화해 둔 다른 콘솔의 정지를 아무리 많이 다시 보내도 그동안은 밀려나지 않음. 두
     경우는 여기에 들지 않음: 정지 뒤에 에이전트를 다시 시작했고 그 명령이 새 에이전트와 연 세션으로 나간 경우(새
     에이전트에는 정지의 기억이 없음), 콘솔이 정지한 지 60초가 넘은 뒤에 같은 명령에 다시 서명했고 그 사이 다른 콘솔의
     정지가 그 횟수를 밀어낸 경우(돌고 있는 콘솔은 정지 횟수를 본 뒤 약 9초 안에 그만두므로, 운영 PC가 절전했다가
     깨어났거나 콘솔 프로세스를 세웠다가 다시 돌린 때에 해당). 두 경우에는 점검이나 준비가 실행될 수 있고, 콘솔이 명령이
     돌아온 때 다시 보내는 정지가 끝냄), 시계 측정을 그 측정이 밝힌 불확도보다 크게 옮기기(시계 응답은 서명하며,
     서명이 맞지 않는 응답은 버리고 16번 중 8번이 남지 않으면 Arm과 GO를 거부함), **에이전트 대신 답하기**(에이전트는
     서명이 맞은 요청의 응답마다 그 요청에 묶은 서명을 싣고, 콘솔은 그 서명이 맞지 않는 `200`을 응답이 없는 것으로 봄.
     그래서 정지를 확인된 것으로 만들거나, 콘솔에 거짓 상태를 보이거나, 다른 요청·다른 로봇의 응답이나 녹화해 둔 상태를
     대신 넘길 수 없음), 붙잡아 둔 하트비트로 콘솔이 조용해진 뒤에도 로봇을 계속 춤추게 하기(하트비트는 거기 실린
     챌린지를 낸 때부터 2초까지만 콘솔이 있는 것으로 셈. 콘솔이 마지막 하트비트에 서명한 뒤 2초 + `--link-loss-timeout`,
     기본 4초 안에 춤이 멈춤), 버전 헤더(`X-Show-Protocol`)를 바꾸거나 떼어 "버전이 다름"을 지어내기(버전은 요청, 응답,
     시계 응답의 서명에 들어감. 헤더가 바뀐 요청은 서명이 틀린 요청이라 에이전트가 따르지 않고 서명 없는 401로 답하며,
     헤더가 바뀐 응답은 콘솔이 에이전트의 응답으로 받지 않음. 그래서 에이전트가 따른 명령에 대해 에이전트가 서명한
     거부를 받아 내거나, 카드에 버전 문구를 띄울 수 없음).
   - 여전히 **할 수 있는 것:** 통신을 막기와 늦추기(콘솔은 그 로봇을 응답 없음으로, 그 정지를 확인되지 않음으로 보이고,
     로봇은 규칙 2·3대로 스스로 멈춤. 응답을 한 바이트씩 흘려도 콘솔의 요청마다 전체 시한이 있어 그 시한에 응답 없음으로
     끝남). 에이전트의 응답을 서명 없는 거부로 바꾸기, 같은 요청을 한 번 더 보내 받은 에이전트의 `replay` 거부를 원래
     응답 대신 넘기기(둘 다 콘솔에는 명령의 실패로만 보임. 콘솔은 서명 없는 응답에서 상태 코드만 받고, 그 문장을 카드에
     보이지 않으며, 챌린지도 세션이 끝났다는 말도 명령을 다시 보내라는 말도 받지 않음). 버전 헤더를 바꾸거나 떼는 것은
     그 메시지를 막는 것과 같습니다: 정지 요청도 그 시도는 따르지 않고(서명 없는 401), 콘솔의 다음 시도들이 이어지며
     서명한 대로 닿은 첫 시도를 따릅니다. 어느 경우든 **응답을 잃은 명령은 실행되지 않은 명령이 아닙니다**: 기기가 원래
     요청은 넘기고 그 응답만 버리거나 바꾸면 에이전트는 명령을 따랐는데 콘솔은 응답 없음이나 서명 없는 거부를 봅니다.
     서명 없는 401이면 카드에 "이 콘솔은 이 로봇에 명령하거나 이 로봇을 정지시킬 수 없습니다"가 나오는데, 이 문구는
     이름이나 키가 틀린 때와 같으므로, 조금 전까지 응답하던 로봇에 이 문구가 뜨면 망 안의 기기를 의심하고 로봇과 다음
     상태를 봅니다. 에이전트를 다시 시작하면, 또는 에이전트가 그 뒤로 새 세션·정지 요청을 4096개 더 받아들이면(되풀이를
     가려내는 기억이 거기까지임), 그 전에 녹화된 정지 요청이 같은 로봇에 한 번 더 받아들여질 수 있습니다(정지 방향).
     암호화하지 않으므로 모든 내용을 읽을 수 있습니다.
   - 그래서 망 안에 다른 기기를 두지 않고, 로봇마다 비상정지를 쥔 사람을 둡니다(규칙 1).

**쇼의 시간 규칙 (코드의 값, 단위 s):** 위 규칙에 나온 시간은 아래 상수이고, 옵션이나 프리셋 키가 있는 것만 바꿀 수 있습니다.

<!-- show-times:begin -->
| 규칙 | 코드 | 값 |
|---|---|---|
| 콘솔이 에이전트에 하트비트를 보내는 간격 | `show_protocol.HEARTBEAT_PERIOD` | `0.25` |
| ARMED와 카운트다운에서 콘솔이 조용해도 되는 시간 | `show_protocol.PRE_START_SILENCE_LIMIT` | `1` |
| 춤추는 중과 준비(자세 이동) 중 콘솔이 조용해도 되는 시간의 기본값(`--link-loss-timeout`) | `show_protocol.LINK_LOSS_TIMEOUT_DEFAULT` | `2` |
| ARMED·카운트다운·춤추는 중의 로봇이 응답하지 않으면 잃은 것으로 보는 시간(콘솔이 깨어 있던 시간으로 셈) | `ConductorTiming.robot_silence_limit` | `3` |
| 다른 콘솔이 제어를 넘겨받을 수 있는, 제어 콘솔의 침묵 | `show_protocol.CONTROLLER_TIMEOUT` | `5` |
| Arm이 유지되는 시간 | `show_protocol.ARM_LIFETIME` | `60` |
| 준비한 로봇이 GO를 기다리는 시간의 기본값(`--ready-timeout`) | `show_protocol.READY_TIMEOUT_DEFAULT` | `300` |
| 리드 타임(`lead_time`)의 기본값 | `show_protocol.LEAD_TIME_DEFAULT` | `10` |
| 리드 타임의 최소 | `show_protocol.LEAD_TIME_MIN` | `5` |
| 리드 타임의 최대 | `show_protocol.LEAD_TIME_MAX` | `15` |
| 에이전트가 받는 시작 시각: GO를 받은 때부터 최소 | `show_protocol.GO_WINDOW_MIN` | `3` |
| 에이전트가 받는 시작 시각: GO를 받은 때부터 최대 | `show_protocol.GO_WINDOW_MAX` | `20` |
| GO가 에이전트에 닿는 데 남겨 두는 시간(`lead_time` + `start_offset`의 최소는 여기에 위 최소를 더한 값) | `show_preset.GO_SEND_ALLOWANCE` | `1` |
| 시계 불확도 한계(`max_clock_uncertainty`)의 기본값 | `show_protocol.MAX_CLOCK_UNCERTAINTY_DEFAULT` | `0.01` |
| Arm과 GO 때 로봇마다 시계를 재는 교환 횟수 [회] | `show_protocol.CLOCK_EXCHANGES` | `16` |
| 그중 서명이 맞고 쓸 수 있어야 하는 교환의 최소 [회]. 모자라면 시계를 재지 못한 것으로 봄 | `show_protocol.CLOCK_MIN_VALID` | `8` |
| 에이전트가 새 챌린지를 내는 간격 | `show_protocol.CHALLENGE_PERIOD` | `0.25` |
| 에이전트가 시작 쪽 명령과 하트비트의 챌린지를 받아 주는 시간(명령을 붙잡아 둘 수 있는 가장 긴 시간, 하트비트 하나가 콘솔이 있음을 보이는 가장 긴 시간) | `show_protocol.CHALLENGE_LIFETIME` | `2` |
| 콘솔이 가진 챌린지가 이보다 오래되면 시작 쪽 명령 전에 상태부터 물음(하트비트 앞에서는 묻지 않음) | `show_protocol.CHALLENGE_REFRESH` | `1` |
| 페이지가 음악 예약을 확인해야 하는 기한: 첫 로봇의 시작 전 | `show_protocol.AUDIO_SCHEDULED_DEADLINE` | `2` |
| 런타임이 받는 시작 시각의 최소 여유 | `dance_session.MIN_START_LEAD` | `0.2` |
| 명령 스트림을 여는 때: 시작 시각 전 | `dance_session.STREAM_OPEN_LEAD` | `0.02` |
| 스텝 0이 시작 시각보다 늦어도 되는 시간(`--max-start-delay`) | `DanceSafetyConfig.max_start_delay` | `0.01` |
| 콘솔이 명령(세션, 점검, 준비, Arm, GO, 해제, 취소) 하나에 주는 시한. 연결부터 응답 전체까지 | `ConductorTiming.request_timeout` | `2` |
| 콘솔이 하트비트·상태 질문·시계 교환 하나에 주는 시한. 연결부터 응답 전체까지 | `ConductorTiming.poll_timeout` | `0.5` |
| GO의 응답을 기다리는 시간(지나면 GO 실패로 모든 로봇에 정지) | `ConductorTiming.go_timeout` | `2.5` |
| 콘솔이 정지 시도 하나에 주는 시한(지나면 그 요청이 무엇을 하든 실패로 셈) | `ConductorTiming.stop_timeout` | `1` |
| 정지가 확인되지 않은 에이전트에 정지를 다시 보내는 간격(횟수 제한 없음) | `ConductorTiming.stop_period` | `0.25` |
| 로봇마다 새 연결로 정지를 보내는 스레드 [개]. 콘솔이 시작할 때 만들어 두며, 세션의 연결용과 시도를 세는 스레드가 하나씩 더 있음 | `ConductorTiming.stop_workers` | `5` |
| 전체 정지 버튼이 에이전트의 답을 기다리는 시간(그 뒤에는 뒤에서 계속 보냄) | `ConductorTiming.stop_wait` | `1` |
| 에이전트가 정지에 답한 뒤에도 상태가 같은 댄스 프로세스를 보이면 그 정지를 다시 여는 때 | `ConductorTiming.stop_contradiction` | `14` |
| 콘솔이 규칙을 한 번 볼 때, 그 사이 응답하지 않은 로봇의 침묵에 더하는 시간의 상한(그보다 긴 틈은 콘솔이 돌지 못한 시간으로 봄) | `ConductorTiming.silence_step_limit` | `0.5` |
| 에이전트의 주 스레드가 정지를 넘겨받기를 기다리는 시간(지나면 요청을 받은 스레드가 정지 신호를 직접 보냄) | `show_supervisor.STOP_COMMAND_TIMEOUT` | `0.5` |
| 콘솔이 끝날 때 확인되지 않은 정지를 더 시도하는 시간 | `show_console.EXIT_WAIT` | `3` |
| 정지 뒤에도 댄스 프로세스가 남아 있으면 로봇 카드에 표시 | `show_protocol.STOP_REPORT_AFTER` | `8` |
| 정지 뒤에도 댄스 프로세스가 남아 있으면 강제 종료 | `show_protocol.STOP_KILL_AFTER` | `12` |
| 시작을 취소한 뒤 댄스 프로세스가 끝나기를 기다리는 시간(지나면 정지 신호) | `show_supervisor.CANCEL_GRACE` | `10` |
| 점검의 드라이런 길이 | `show_agent.CHECK_DURATION` | `2` |
| 한 콘솔이 받는 페이지 수 [개] | `show_console.PAGE_LIMIT` | `3` |
| 제어하는 페이지가 살아 있다는 표시 없이 있어도 되는 시간(넘으면 닫힌 페이지로 봄) | `show_console.PAGE_SILENCE_LIMIT` | `3` |
| 콘솔이 제어하는 페이지의 표시를 보는 간격 | `show_console.PAGE_CHECK_PERIOD` | `0.25` |
| 콘솔이 한 번 볼 때 그 페이지의 침묵에 더하는 시간의 상한(콘솔이 돌지 못한 시간은 세지 않음) | `show_console.PAGE_LONGEST_STEP` | `0.5` |
| 제어하던 페이지가 닫힐 때, 그 페이지를 이었다고 알린 페이지(같은 탭의 새로 고침)가 이 시간 안에 붙었으면 제어를 넘김 | `show_console.RELOAD_WINDOW` | `1` |
| 에이전트와 콘솔이 받는 연결 수: 전체 [개] | `show_http.MAX_CONNECTIONS` | `64` |
| 에이전트와 콘솔이 받는 연결 수: 주소 하나에서 [개] | `show_http.MAX_CONNECTIONS_PER_PEER` | `16` |
| 연결을 열고 요청의 머리(요청 줄과 헤더)를 다 보내야 하는 시간 | `show_http.HEAD_TIMEOUT` | `5` |
| 요청 사이에 조용한 연결을 닫는 시간 | `show_http.IDLE_TIMEOUT` | `30` |
<!-- show-times:end -->

**콘솔과 에이전트 사이의 프로토콜 (HTTP, 평문 JSON):** 다른 프로그램으로 에이전트를 부르거나 망의 기록을 읽을 때 필요한 내용입니다.
운영자는 몰라도 됩니다. 요청과 응답은 프로토콜 버전을 싣고(아래 "버전"), 콘솔과 모든 에이전트는 같은 버전이어야 합니다.

- **서명:** `GET /time`을 뺀 모든 요청은 헤더 `X-Show-Mac`, `X-Show-Session`, `X-Show-Counter`를 싣습니다. MAC은 키 파일의 키로 만든
  HMAC-SHA256이고, 서명하는 글은 메서드, 경로, **로봇 이름**, 세션 id, 카운터, 본문의 sha256, 프로토콜 버전을 줄바꿈으로 이은
  것입니다. 콘솔은 프리셋의 `robots[].name`으로 서명하고 에이전트는 자기 `--name`으로 확인합니다. 키는 모든 로봇이 함께 쓰므로 요청을
  로봇 하나에 묶는 것은 이 이름입니다. 버전은 그 메시지가 헤더에 실은 값입니다(아래 "버전").
- **세션과 카운터:** 콘솔은 `POST /session`으로 세션 id를 받고, 그 뒤 요청마다 카운터를 키웁니다. 같거나 작은 카운터는 거부합니다.
  에이전트는 세션을 메모리에만 두므로 다시 시작한 에이전트는 예전 세션을 모릅니다. 한 번에 한 세션만 제어하고 나머지는 보기와 정지만
  합니다.
- **챌린지:** 카운터는 요청이 새것임을 말할 뿐 방금 보낸 것임을 말하지 않습니다. 에이전트는 응답마다 무작위 `challenge`(16진수 32자)를
  싣고(0.25초마다 새것), 시작 쪽 명령은 서명한 본문에 콘솔이 가진 가장 새 챌린지를 실어야 합니다. 에이전트가 2초 안에 낸 것이 아니면
  409 `stale`로 거부합니다. 그 거부에도 챌린지가 실리므로 세션이 없는 콘솔의 첫 `POST /session`은 한 번 거부된 뒤 두 번째에 받아들여집니다.
  콘솔은 `stale`을 받으면 새 챌린지로 한 번만 다시 보냅니다.
- **정지 표식:** 챌린지는 명령이 방금 보낸 것임을 말할 뿐 콘솔의 마지막 말임을 말하지 않습니다. 망이나 망 안의 기기가
  요청 하나를 붙들었다가 다음 요청보다 늦게 넘기면 정지가 그보다 먼저 보낸 명령을 앞지릅니다. 그래서 시작 쪽
  명령(`/check`, `/prepare`, `/arm`, `/go`, 하트비트가 되풀이하는 GO)과 정지는 본문에 `console`(콘솔이 시작할 때 만든
  무작위 id)과 `stops`(콘솔이 지금까지 요청한 정지의 수)를 싣습니다. 명령은 운영자가 그 명령을 누른 때의 수를, 정지는
  자신을 포함한 수를 싣습니다. 에이전트는 콘솔마다 받은 정지의 가장 큰 수를 기억하고(메모리에만. 콘솔이 32개를 넘으면
  정지한 지 60초가 지난 것부터 잊음), 그보다 작은 수를 실은 시작 쪽 명령을 409 `stopped`로 거부합니다(하트비트가
  되풀이하는 GO는 받지 않을 뿐이고, 그 하트비트에는 200으로 답함). 정지의 수는 정지를 처리 순서에 넣기 전에 적으므로, 그
  뒤에 차례가 온 명령은 거부되고 그 전에 실행된 명령은 그 정지가 끝냅니다. 다른 콘솔의 정지는 이 콘솔의 명령을 막지
  않고, 표식이 없는 명령과 정지에는 이 규칙이 적용되지 않습니다. `/disarm`과 `/cancel`은 막지 않습니다.
- **하트비트의 챌린지:** 하트비트도 콘솔이 가진 가장 새 챌린지를 싣습니다. 첫 것은 `POST /session`의 응답에서 오고, 그 뒤로는 하트비트의
  응답이 다음 하트비트의 챌린지를 줍니다. 콘솔은 하트비트 때문에 챌린지를 따로 묻지 않고(요청이 늘지 않음) 가진 것을 그대로 싣습니다.
  에이전트는 하트비트 하나를 거기 실린 챌린지를 낸 때부터 2초까지만 콘솔이 있다는 표시로 셉니다. 낸 지 2초 안의 챌린지면 그
  하트비트가 도착한 때까지 셉니다. 2초가 넘은 챌린지면 그 2초가 끝난 때(이미 지난 때)까지만 세고, 409 `stale`과 새 챌린지로 답하며,
  그 하트비트에 실린 GO는 받지 않습니다. 에이전트가 낸 적이 없거나 4초가 넘어 잊은 챌린지, 챌린지가 없는 하트비트는 세지 않습니다.
  다음 하트비트가 그 거부에 실린 챌린지를 실어 다시 세어집니다. 하트비트의 `stale` 거부는 본문에 에이전트의 상태(`status`: 받아들인
  하트비트의 응답과 같은 내용)도 싣고 다른 응답처럼 서명되므로, 콘솔은 그것을 그 로봇의 상태로 받습니다. 시작 쪽 명령의 `stale`
  거부에는 상태가 없습니다.
- **응답의 서명:** 에이전트는 MAC이 맞은 요청의 응답마다, 받아들였든 거부했든(403, 404, 405, 409, 426, 500도), 헤더
  `X-Show-Answer-Mac`을 싣습니다. 서명하는 글은 `answer`, 로봇 이름, 그 요청의 `X-Show-Mac`, 응답의 상태 코드, 응답 본문의 sha256,
  응답이 헤더에 실은 프로토콜 버전을 줄바꿈으로 이은 것이라, 응답 하나는 그 요청 하나에만 맞습니다. 상태 질문 `GET /status`도 세션의 서명한 요청이므로(카운터가 물을 때마다 다름) 그 응답은 이
  MAC으로 그 질문에 묶입니다: 지어낸 상태, 녹화해 둔 상태, 다른 로봇의 상태는 그 질문의 응답이 되지 못합니다. 콘솔은 서명한 요청의
  `200`을 이 MAC이 맞을 때만 에이전트의 응답으로 받고, 아니면 응답이 없는 것으로 봅니다(카드와 로그의 사유
  `an answer came that its agent did not sign`). 서명이 붙지 않는 응답은 MAC이 틀린 요청의 401,
  요청을 읽기 전의 거부(400, 411, 413, 431), 그리고 MAC을 본문에 싣는 `GET /time`입니다. 서명 없는 거부에서 콘솔이 받는 것은 상태 코드뿐입니다: 카드와 로그에는 그 응답의
  문장이 아니라 콘솔의 문장 `HTTP status N, not signed by the agent (...)`가 나오고, 거기서 오류 코드도 챌린지도 세션이 끝났다는
  말도 받지 않으며, 서명 없는 `stale`로는 명령을 다시 보내지 않습니다. 서명이 맞지 않는 응답이 온 연결은 콘솔이 닫고, 다음 요청은
  새 연결로 보냅니다.
- **버전:** 모든 요청(세션, 상태, 하트비트, 명령, 정지, 시계 교환)과 에이전트가 요청을 읽고 낸 모든 응답(서명이 붙지
  않는 401도)은 헤더 `X-Show-Protocol: 1`을 싣습니다. 보내는 쪽은 자기 버전을 헤더에 적고 그 값을 서명하는 글의 마지막
  줄에 넣습니다(요청의 MAC, 응답의 MAC, 시계 응답의 `mac` 모두). 받는 쪽은 그 메시지가 헤더에 실은 버전으로 MAC을
  확인합니다. 헤더가 없거나 값이 `0` 또는 0으로 시작하지 않는 아홉 자리까지의 십진수가 아니면(`01`, 열 자리 수, 숫자가
  아닌 글, 한 줄에 값이 둘 실린 `1, 1`) 버전 0으로 세고 MAC도 0으로 확인합니다. 그래서 버전이 정말 다른 상대의 메시지는
  MAC이 맞고, 오가는 길에 헤더가 바뀌거나 떼인 메시지는 MAC이 틀립니다.
  - 에이전트는 MAC이 맞은 요청의 버전이 자기와 다르면 426 `protocol`로 거부하고(본문의 `protocol`이 에이전트의 버전, 응답은 서명함)
    아무것도 실행하지 않습니다. 헤더가 바뀐 요청은 MAC이 틀린 요청이라 서명 없는 401 `bad_mac`을 받고, 카운터도 정지의 `nonce`도
    쓰이지 않습니다.
  - `POST /stop`은 버전을 보지 않고 따릅니다(MAC은 그 요청이 실은 버전으로 확인). 헤더가 바뀐 정지 요청은 다른 MAC이 틀린 요청처럼
    따르지 않으며, 콘솔의 다음 정지 시도가 이어집니다.
  - 콘솔은 MAC이 맞아도 버전이 다른 응답은 쓰지 않고 그 로봇의 카드에 `agent speaks protocol N, this console 1: update both`를
    보입니다. 정지의 응답은 버전과 상관없이 씁니다. 헤더가 바뀐 응답은 MAC이 틀린 응답입니다: `200`이면 응답이 없는 것으로, 거부면
    `HTTP status N, not signed by the agent (...)`로 보이고 버전 문구는 나오지 않습니다.
  - `GET /time`의 요청은 서명이 없으므로 에이전트가 그 버전을 보지 않습니다. 콘솔은 시계 응답의 `mac`을 응답이 실은 버전으로 확인하고,
    MAC이 맞아도 버전이 다른 응답은 측정에 쓰지 않습니다(둘 다 쓸 수 없는 교환으로 셈).
  - 버전은 `show_protocol.PROTOCOL_VERSION`이며, 서로 다른 버전의 콘솔과 에이전트가 상대를 잘못 읽게 되는 변경 때 올립니다.
- **콘솔의 시한:** 콘솔이 에이전트에 보내는 요청은 하나하나에 전체 시한이 있습니다(아래 시간 표의 값: 명령 2초, 하트비트·상태·시계
  교환 0.5초, 정지 1초). 시한은 그 세션의 연결이 앞 요청으로 바쁜 동안 기다린 시간, 연결, 전송, 응답 전체를 합친 것이라, 응답을 한
  바이트씩 흘려도 시한에 응답 없음으로 끝납니다. 앞 요청 뒤에서 시한을 다 기다린 요청은 보내지 않습니다. 호스트 이름을 주소로 바꾸는
  시간은 시한 밖이므로 프리셋의 `agent`에는 IP 주소를 씁니다.

<!-- show-protocol:begin -->
| 요청 | 서명 | 챌린지 | 누가 | 하는 일 |
|---|---|---|---|---|
| `GET /time?n=<16진수 32자>` | 요청은 없음. 응답에 `mac` | 없음 | 누구나 | 시계 교환. 응답 `{t_receive, t_send, mac}`의 `mac`은 `time`, 로봇 이름, `n`, 두 시각, 응답이 실은 프로토콜 버전에 대한 HMAC |
| `POST /session` | 있음 (세션 `-`, 카운터 0) | 필요 | 누구나 | 세션을 엶. 본문에 무작위 `console_nonce` |
| `GET /status` | 있음 | 없음 | 모든 세션 | 상태를 읽음. 응답은 응답의 서명으로 이 질문에 묶임 |
| `POST /heartbeat` | 있음 | 필요 (묻지 않고 가진 것을 실음) | 제어 세션만 콘솔이 있는 것으로 셈 | 0.25초마다. GO부터 시작까지는 그 GO를 `go`에 다시 실음 |
| `POST /check` | 있음 | 필요 | 제어 세션 | 점검(드라이런) |
| `POST /prepare` | 있음 | 필요 | 제어 세션 | 준비(시작 자세 이동) |
| `POST /arm` | 있음 | 필요 | 제어 세션 | Arm |
| `POST /go` | 있음 | 필요 | 제어 세션 | 시작 시각을 줌 |
| `POST /disarm` | 있음 | 없음 | 제어 세션 | Arm 해제 |
| `POST /cancel` | 있음 | 없음 | 제어 세션 | 시작 취소 |
| `POST /stop` | 있음 | 없음 | 모든 세션, 세션 없이도(세션 `-`, 본문에 무작위 `nonce`) | 정지 |
<!-- show-protocol:end -->

정지 쪽 요청(`/stop`, `/disarm`, `/cancel`)에는 챌린지가 없습니다. 정지 앞에 새 조건을 두지 않기 위해서이며, 그 대가는
"안전 규칙" 8에 적은 한계(에이전트를 다시 시작했거나 요청 4096개가 더 쌓인 뒤의 녹화된 정지)입니다. 응답의 서명은
에이전트가 정지를 따른 뒤 응답을 내보낼 때 붙으므로 정지 앞의 조건이 아닙니다(서명을 만들지 못하면 응답이 서명 없이 나갈
뿐 정지는 그대로임).

| 거부 | `error` | 뜻 |
|---|---|---|
| 400 | `malformed` | 본문이나 값이 형식에 맞지 않음. `n`이 없거나 틀린 `GET /time`도 여기 |
| 401 | `bad_mac` | 서명이 맞지 않음: 다른 키, 다른 로봇 이름으로 한 서명, 서명 없는 요청, 오가는 길에 버전 헤더가 바뀌거나 떼인 요청. 정지도 같음. 이 응답에는 응답의 서명이 없음 |
| 403 | `not_controller` | 제어 세션이 아닌 세션의 명령 |
| 409 | `replay` | 이미 쓴 카운터나 정지 `nonce` |
| 409 | `unknown_session` | 에이전트가 모르는 세션(에이전트를 다시 시작함). 콘솔이 세션을 다시 엶 |
| 409 | `stopped` | 콘솔이 이 명령을 만든 뒤에 요청한 정지를 에이전트가 이미 받았음(본문의 `stops`가 그 콘솔의 정지에 실려 온 가장 큰 `stops`보다 작음). `/check`, `/prepare`, `/arm`, `/go`. 실행하지 않았고, 콘솔은 다시 보내지 않음 |
| 409 | `stale` | 챌린지가 없거나 에이전트가 2초 안에 낸 것이 아님. 시작 쪽 명령과 하트비트. 하트비트의 거부에는 에이전트의 상태(`status`)도 실림 |
| 426 | `protocol` | 요청을 보낸 콘솔의 프로토콜 버전이 에이전트와 다름(그 버전으로 서명한 요청에만 냄). 본문의 `protocol`이 에이전트의 버전. 정지에는 내지 않음 |
| 413 | (없음) | 본문이 65536바이트를 넘음 |
| 431 | (없음) | 헤더가 64줄 또는 16384바이트를 넘음 |

- **연결 제한:** 에이전트와 콘솔의 서버는 열린 연결을 전체 64개, 주소 하나에서 16개까지 받고 그 이상은 받자마자 닫습니다. 요청의 머리는
  연결을 연 뒤 5초 안에 다 와야 하고, 요청 사이에 30초 조용한 연결은 닫습니다. 에이전트는 시작할 때 열 수 있는 파일 수의 한도를 올리고
  (65536까지) `open files: at most N`을 출력합니다. 연결을 많이 열어 두는 기기가 정지를 막지 못하게 하려는 것이지만, 같은 주소에서 16개를
  다 쓰는 프로그램이 운영 PC에 있으면 콘솔 자신의 연결도 거부됩니다. 운영 PC에서 에이전트를 부르는 다른 프로그램을 돌리지 않습니다.
- **페이지와 콘솔 사이(`/api/...`):** 운영 PC 안(`127.0.0.1`)에서만 열리고 요청마다 콘솔이 출력한 주소의 토큰이 필요합니다. 페이지는
  이벤트 스트림을 열 때 자기 id(`client`, 페이지를 불러올 때마다 새 값)를 보내고, 같은 탭에서 바로 전에 불러온 페이지가 있으면 첫
  상태를 받을 때까지 그 id(`previous`)도 보냅니다. 페이지가 세 개를 넘으면 이벤트 스트림 요청은 429와 `code: too_many_pages`로
  거부됩니다. 마지막 자리를 동시에 청해 스트림이 시작된 뒤에 진 페이지는 같은 내용을 `refused` 이벤트 하나로 받고 그 스트림은 끝납니다.
  쇼를 제어하는 페이지는 0.5초마다 `POST /api/alive`(토큰과 페이지 id의 헤더 `X-Show-Client`, 본문은 읽지 않음)로 살아 있다는 표시를
  보내고, 응답은 `{"ok": true, "silenced": <그 페이지가 닫힌 것으로 처리된 뒤의 첫 표시인지>}`입니다. 페이지에 가는 상태의 `page`에는
  `silenced`와 `silence_limit`(3)이 있습니다.

**반복 공연:** 쇼가 끝나면(완주든 정지든) 에이전트는 DONE이 되고, 다음 쇼는 다시 준비 → Arm → GO입니다.

- 준비의 시작 자세 이동이 상체(토르소, 양팔, 머리)를 시작 자세로 되돌립니다.
- **베이스는 되돌아가지 않습니다.** 춤이 끝난 자리에 그대로 섭니다. 무대 범위와 경로 검사는 준비할 때 로봇이 선 자리를 기준으로 하므로
  (그때 오도메트리를 초기화함), 준비 전에 사람이 로봇을 바닥 표시 위에 다시 세웁니다. 로봇을 옮기는 데 쓴 다른 제어 프로그램은 준비 전에
  끕니다. 체크 "로봇이 바닥 표시 위에 있습니다"가 이 확인이고, 체크는 준비할 때마다 지워집니다.
- 정지 직후 팔이 몸 가까이 남아 시작 자세 이동이 `[self_collision]`으로 멈추면 아래 "댄스 정지 코드" 표의 복구 절차를 UPC에서
  `run_dance.py`로 직접 합니다. 에이전트는 쉬는 동안(IDLE, DONE) 로봇에 연결하지 않으므로 켜 둔 채로 할 수 있습니다.

**쇼 로그와 동기 표:** 콘솔은 GO마다 `shows_log/<날짜>_<시각>_<쇼 이름>/show.json`을 씁니다(콘솔을 시작한 디렉터리 기준, `--log-dir`로
바꿈). GO 때 한 번 쓰고, 쇼 동안 내용이 늘 때마다(1초에 한 번까지) 다시 쓰며, 로봇의 결과를 받고 시계를 다시 잰 뒤 완성합니다(`complete`가
`true`). 그래서 쇼 도중 콘솔이 죽어도 그때까지의 로그가 남습니다(`complete`가 `false`). GO 전에 끝난 쇼(Arm 해제, 받지 않은 GO)는
로그가 없습니다. 로봇 쪽 기록은 UPC에 있습니다: 실행마다 `runs/<날짜>_<시각>_dance-<모드>/`(아래 "기록")와 에이전트의
`runs/show_agent/<날짜>_<시각>_<이름>.log`.

| `show.json`의 키 | 내용 |
|---|---|
| `preset`, `venue`, `lead_time_s`, `t0_console_s` | 그 쇼에 쓴 프리셋과 음향 지연 값, 콘솔 시계의 T0 |
| `robots.<이름>` | GO 때 에이전트의 상태(`status_at_go`), 시계 측정(`clock.arm`, `clock.go`, `clock.after`), 시작 시각(`start_time.console_s`, `start_time.agent_s`), `outcome`, `reason`, `lost`, 에이전트가 보낸 결과(`result`: 실행 결과와 요약, 기록 디렉터리, 정지 원인 `stop_cause`), `schedule` |
| `audio` | 곡 위치, 목표 시각, 페이지가 보고한 예약(`scheduled`)과 초마다의 출력 타임스탬프(`log`). 그 쇼의 곡에서 나온 항목만 들어감 |
| `sync` | 아래 동기 표 |
| `stops`, `events` | 정지마다의 원인·시각·로봇별 전달 결과(`stopped`, `unconfirmed`, 아직 보내는 중이면 `pending`), 콘솔 로그 |

동기 표(`sync`, 페이지의 "최근 쇼")를 읽는 법:

| 값 | 뜻 | 볼 것 |
|---|---|---|
| `sync.robots.<이름>.step0_delay_s` (시작 지연) | 스텝 0이 그 로봇의 시작 시각보다 늦게 시작한 시간 | 0에 가깝고 0.01 이하. 넘으면 그 로봇은 시작하지 않았음 |
| `sync.robots.<이름>.first_command_delay_s` (첫 명령 전송) | 시작 시각부터 스텝 0의 명령 전송이 끝난 때까지. 드라이런에서는 `null` | 시작 지연보다 스텝 0에 쓴 시간(첫 추론, 첫 전송)만큼 큼. 두 주기(20 ms)를 넘으면 그 뒤처짐이 끝까지 남음 |
| `sync.robots.<이름>.max_slip_s` (최대 스케줄 슬립) | 춤 동안 스텝이 시작 시각 기준 시계보다 가장 많이 뒤처진 시간. 따라잡지 않으므로 한 번 생긴 뒤처짐은 끝까지 남음 | 음악·다른 로봇과 이만큼 어긋남. 정지선은 "댄스 정지 코드"의 `loop_delay`(슬립 한계, 기본 100 ms) |
| `sync.robots.<이름>.clock_drift_s` (시계 드리프트) | GO 때와 쇼 뒤에 잰 시계 차이의 변화: 쇼 동안 운영 PC와 UPC의 시계가 벌어진 양 | 곡 끝에서 로봇이 음악과 이만큼 어긋남 |
| `sync.robots.<이름>.clock_uncertainty_s` | GO 때 시계 측정의 불확도(왕복 시간의 절반) | 시작 시각 오차의 상한 |
| `sync.audio.scheduled_minus_target_s` | 페이지가 예약한 출력 시각 − 목표 시각(T0 + 지연 바이어스 − 출력 트림). 예약의 자체 점검값 | 같은 환산을 갔다가 되돌린 값이라 어느 브라우저에서나 0에 가까움. **곡이 늦게 합류한 경우만 드러나며** 브라우저나 음향 장치의 지연은 보이지 않음 |
| `sync.audio.scheduled_minus_t0_s` | 페이지가 예약한 출력 시각 − T0 | 지연 바이어스 − 출력 트림에 가까워야 함(위와 같은 자체 점검값) |
| `sync.audio.carried_s`, `output_latency_s` | 출력 타임스탬프에 이미 든 지연, 브라우저가 보고한 출력 지연 | 앞의 값이 0에 가깝고 뒤의 값이 3 ms를 넘으면 음악이 뒤의 값만큼 늦게 나감: 그 브라우저와 장치로 보정했는지 확인. Firefox에서는 페이지가 묻지 않으므로 앞의 값은 0, 뒤의 값은 `null`이고, 음악은 페이지가 모르는 장치 지연만큼 늦게 나감 |
| `sync.audio.clock_drift_s`, `clock_drift_span_s` | 오디오 장치의 시계가 페이지 시계에서 벗어난 양과 그 구간의 길이 | 보정하지 않으므로 긴 곡에서는 이만큼 어긋남 |

동기 표는 명령과 소리를 **언제 내보냈는지**까지만 말합니다. 소리가 무대에서 실제로 언제 들렸는지, 관절이 실제로 언제 움직였는지는
들어 있지 않습니다. 한계: 준비한 로봇의 시작이 취소되면(시작 취소, 대기 시간 초과, 에이전트 종료) `run.json`에는 `declined`와
`playback declined` 같은 사유만 남고 취소한 까닭은 에이전트 로그에만 있습니다. 정지 원인(`operator_stop`, `link_loss`, `agent_exit`,
`disarm_timeout`)도 `run.json`이 아니라 에이전트 로그와 쇼 로그의 `result.stop_cause`에 있습니다. 기록을 남기지 못하고 끝난 댄스
프로세스(번들을 읽거나 로봇에 연결하는 중에 끝남)는 `run.json`이 없으며, 그 사유는 프로세스가 마지막으로 출력한 `error:` 줄이거나,
그때 정지를 받았으면 `interrupted outside the run; no record was written`(종료 코드 130)이고 로봇 카드의 "최근 결과"와 쇼 로그의
`result`에 나옵니다.

**오차 예산 (음악과 동작이 어긋나는 원인):** 측정은 모두 2026-12-28–29의 가짜 로봇·루프백·헤드리스 브라우저 테스트의 값이고(시뮬레이션
검증), 실제 로봇·네트워크·스피커에서 잰 값은 하나도 없습니다(미실행).

| 원인 | 구분 | 값 | 실제 쇼에서 |
|---|---|---|---|
| 운영 PC와 UPC의 시계 차이 측정 | 측정 (한 PC 안) | 불확도 0.09–0.14 ms, 시작 시각 환산 오차 0.03 ms 이하 | 상한은 왕복 시간의 절반이고 10 ms를 넘으면 Arm·GO를 거부함. 유선 LAN에서의 값은 재지 않음 |
| 스텝 0이 시작 시각보다 늦는 시간 | 측정 (x86 PC, 가짜 로봇) | 0.5–3.8 ms | 10 ms를 넘으면 시작하지 않음(상한). Jetson UPC에서는 재지 않음 |
| 첫 명령이 나가기까지와 그 뒤의 뒤처짐 | 미검증 | 스텝 0에 쓴 시간(정책 모드의 첫 추론, 첫 전송). 따라잡지 않음 | 쇼 로그의 `first_command_delay_s`와 `max_slip_s`. 100 ms까지는 멈추지 않고 그만큼 늦게 춤. Jetson UPC와 실제 코어에서는 재지 않음 |
| 두 로봇의 스텝 0 간격 | 측정 (한 PC 안) | 목표 350 ms에 349.39–351.00 ms | 위 두 항의 합 |
| 페이지의 음악 예약 | 측정 (헤드리스 Firefox, 소리 장치 없음) | 예약 시각이 목표와 5 ms 안(테스트의 허용치) | 자체 점검값이라 늦은 합류만 드러남. 브라우저·장치의 지연은 쇼 로그로 알 수 없고 귀와 눈의 보정으로만 뺌 |
| 페이지가 예약에 넣지 않는 출력 지연(Firefox) | 측정 (헤드리스 Firefox 162, 2026-12-28. 지금의 페이지는 Firefox에 이 값을 묻지 않음) | Firefox가 보고한 24–33 ms만큼 늦게 나감. 자동 보상 없음 | 그 브라우저와 장치로 보정한 트림에 들어감. Firefox에서는 쇼 로그에 남지 않음(`output_latency_s`가 `null`). Chrome과 실제 음향 장치에서는 재지 않음 |
| 쇼 동안 PC 시계가 벌어지는 양 | 추정 | PC 시계의 오차를 수십 ppm으로 보면 1분에 몇 ms 이하 | 쇼 로그의 `clock_drift_s`가 그 쇼의 값 |
| 오디오 장치 시계가 벌어지는 양 | 추정 | 위와 같은 크기 | 쇼 로그의 `sync.audio.clock_drift_s`. 보정하지 않음 |
| 음향 장치의 지연과 공기 전파 | 미검증 | 출력 트림으로 뺌. 공기는 1 m에 약 3 ms | 귀와 눈으로 한 보정의 정밀도는 재지 않음 |
| 로봇이 명령을 따라가는 지연 | 미검증 | 명령 필터와 서보의 지연만큼 동작이 명령보다 늦고 모드와 로봇마다 다름 | 영상으로 재서 `start_offset`이나 지연 바이어스로 옮김 |
| 코어가 스트림의 첫 명령을 받아 움직이기까지 | 미검증 | 스트림은 시작 20 ms 전에 엶 | 실제 코어에서 확인하지 않음 |

**첫 실기 전에 확인할 것 (제안이며 소유자 확인 전):** 아래는 모두 미실행입니다.

1. UPC에서 리허설(동작 없음)을 여러 번 돌려 시작 지연이 10 ms 안인지, 최대 스케줄 슬립이 작은지 봅니다. 예약 시작에서는 스텝 0에 쓴
   시간(첫 추론, 첫 전송)도 슬립에 들어갑니다. 스텝 0이 두 주기(20 ms)보다 길면 그 시간은 따라잡지 않고, 실행은 뒤처짐이 슬립 한계(기본
   100 ms)를 넘어야 `[loop_delay]`로 멈추므로 그 안에서는 **멈추지 않고 그만큼 늦게 춥니다.** 시작 지연만 보면 이것이 보이지 않습니다.
   리허설은 아무것도 보내지 않아 `first_command_delay_s`가 비므로, 첫 전송에 걸리는 시간은 2의 실행에서 봅니다.
2. 실제 코어에서 스트림을 열고 20 ms 뒤에 첫 명령을 보내는 것과, 준비 뒤 카운트다운이 끝날 때까지 로봇이 명령 스트림 없이 서 있는
   것(지금도 시작 질문을 기다리는 동안과 같음)을 `--mode hold`와 음악 없는 프리셋(`"audio": null`)으로 한 대에서 먼저 봅니다.
3. 그다음은 단계 표(D3–D5)의 순서 그대로입니다: 재생 0.25배부터 배속을 올리고(음악 없는 프리셋은 배속에 제한이 없음), 음악은 1배에서만
   붙입니다.
4. 전체 정지, 탭 닫기, 탭 새로 고침(춤이 이어져야 함), LAN 케이블 뽑기를 낮은 배속의 `--no-base` 재생에서 한 번씩 해 보고 로봇이 서는
   것과 기록을 확인합니다. 준비의 시작 자세 이동 중에 탭을 닫거나 콘솔을 끝냈을 때 이동이 2초 뒤 멈추는 것도 봅니다. 공연에 쓸 운영
   PC와 브라우저에서 제어하는 탭을 가렸을 때(다른 탭을 앞에 둠, 창 최소화, 화면 잠금) 콘솔이 그 페이지를 닫힌 것으로 보는지도
   리허설로 봅니다(콘솔 터미널의 `page: the controlling page ...` 줄).
5. Jetson UPC에서 에이전트를 `kill -9`로 끝냈을 때 댄스 프로세스가 끝나는지 리허설로 확인합니다(x86 Linux에서만 확인함).

**넣지 않은 것:** 시작 전에 자세 유지 스트림을 미리 열어 두는 프리롤(실제 코어에서 확인하지 못해 뺌), 시작 표시로의 자동 복귀 주행,
LED 상태 표시, 마이크를 쓴 자동 음향 보정, LTC·OSC 타임코드 입력, 프리셋 안에서 일부 로봇만 고르기. 런타임의 열린 두 항목(v1.3
손 캡슐이 링크 거리 검사에 없음, `--robot-model-version`으로 적은 버전의 교차 검사)도 이 작업에서 고치지 않았습니다.

### 댄스 정지 코드

런타임이 스스로 멈추면 `stopped: [코드] 사유`를 출력합니다. 그다음 베이스에 속도 0을 보내고(관절은 마지막 측정 위치에 둠),
스트림을 취소하고, 바꾼 파라미터를 원복하고, 기록을 씁니다(outcome `stopped`, 종료 코드 1). 이 정리 단계 하나가 실패해도
(`warning: could not ...`) 나머지 단계와 기록은 계속하고, 실패는 `run.json`의 `cleanup_errors`에 남습니다. 런타임이 멈춰도 로봇은 번들의
hold time(v15: 관절 1.0 s, 베이스 0.3 s) 뒤에 섭니다. 그 실행에 쓴 값은 `run.json`의 `options.safety`에 있고, 기본값은
`run_dance.py --help`의 "safety thresholds"와 같습니다.

| 코드 | 정지 조건 | 옵션과 기본값 | 적용 | 조치 |
|---|---|---|---|---|
| `stale_state` | 가장 새 로봇 상태가 0.1 s보다 오래됨. 시작 자세 이동 중과 이동 직후에도 봄 | `--max-state-age 0.1` | 모든 모드 | 네트워크·UPC 부하 확인. 다른 프로세스가 상태 스트림을 쓰는지 확인 |
| `loop_delay` | 제어 스텝 시작이 50 ms 넘게 늦음(`The control step is N ms late`), 또는 댄스가 두 번째 스텝의 시계보다 max(0.1 s, 2 × `--max-loop-delay`) 넘게 뒤처짐(`The dance is N ms behind its clock`). 둘 다 두 번째 스텝부터. 예약 시작(쇼)에서는 시계가 시작 시각이라 스텝 0에 쓴 시간도 슬립에 들어가고, 스텝 0이 시작 시각보다 10 ms 넘게 늦으면 아무것도 보내기 전에 멈춤(`The dance would start N ms after its start time`) | `--max-loop-delay 0.05`, `--max-schedule-slip`, `--max-start-delay 0.01`(예약 시작에서만 씀) | 모든 모드 | UPC 부하·전원 모드 확인. `steps.csv`의 `compute_time`, `send_time`, `schedule_slip`과 요약의 `schedule_slip_ms_max` 확인. LAN으로 붙인 PC에서는 `--max-loop-delay 0.2`(슬립 한계 0.4 s). `--max-schedule-slip`을 따로 주지 않고 `--max-loop-delay`를 무한대로 주면 슬립 정지도 꺼지고 경고 한 줄이 나옴. 쇼에서 시작이 늦어 멈춘 로봇은 다시 준비해서 시작하며, 통과시키려고 `--max-start-delay`를 올리면 그만큼 음악과 어긋난 채 시작함 |
| `not_finite` | 로봇 상태(위치·속도), 모션의 시작 자세, 정책 출력, 보낼 명령(관절 목표·베이스 속도)에 NaN이나 무한대 | — | 상태는 모든 모드, 명령은 hold·playback·control, 정책 출력은 control | 기록을 주세요. 정지 명령은 유한한 측정 위치나 마지막으로 보낸 목표로 관절을 잡음 |
| `joint_speed` | 보고 관절 속도가 URDF 속도 한계(계약 `urdf_velocity_limit`, 2026-11-19 이전 번들은 명령 속도 한계 ÷ 0.9)의 1.15배 초과. 메시지는 rad/s와 URDF 한계의 배수(2026-12-01 이전 기록은 정지선 대비 비율) | `--joint-speed-factor 1.15` | 모든 모드 | 기록을 주세요. 고객 절차에서는 올리지 않습니다(위 "관절 가속과 구동 한계"). CAN 드라이버 패치가 없는 로봇은 보고 속도가 흔들려 더 일찍 멈춤 |
| `tracking` | 제어기 기준과 측정 위치의 차이 0.15 rad 초과(코어는 0.2 rad에서 MajorFault) | `--max-tracking-error 0.15` | hold·playback·control | 팔이 무언가에 닿았는지 확인. 기록을 주세요 |
| `control_manager` | 제어 매니저가 `Enabled`가 아님. 시작 자세 이동 중에도 봄(이동 명령 뒤에 온 상태로) | — | hold·playback·control | 로봇의 고장 원인을 먼저 확인. 원인을 모르면 리셋하지 않습니다(`--reset-fault`는 `--bring-up`과 함께만 동작) |
| `self_collision` | 측정 자세에서 팔 링크와 다른 링크의 거리 2 cm 미만(진행 방향은 보지 않음). 시작 자세 이동 중에도 봄. 로봇의 모델에 충돌 캡슐이 있는 링크만 봄(저장소 URDF에서는 머리·베이스·torso_3에 캡슐이 없음) | `--min-link-distance 0.02` | 로봇 모델이 있는 모든 모드 | playback·control에서는 낮추지 않습니다. 정지 직후 팔이 가까운 자세에 남아 다음 시작 자세 이동도 이 검사로 멈추면, 그 이동만 `--mode hold`에서 `--min-link-distance`를 `[self_collision]` 메시지의 거리보다 조금 낮게 주고 옮깁니다(1 cm 아래로는 내리지 않음. 비상정지를 쥐고, 팔이 몸에서 멀어지는지 봄). 이동이 팔을 더 가까이 가져가면 다시 멈춥니다. 다음 실행은 기본값으로 돌리고, 1 cm로도 멈추면 소유자에게 알립니다 (이 복구 절차는 제안이며 소유자 확인 전) |
| `posture` | 스트림을 열 때 관절이 모션의 시작 자세에서 0.05 rad보다 멂: 시작 자세 이동이 덜 끝남, `--no-move-to-start`, 질문을 기다리는 동안 로봇이 움직임 | `--max-start-posture-error 0.05` | hold·playback·control(드라이런은 `note:` 한 줄) | `--no-move-to-start`를 빼고 다시 실행. 이동 뒤에도 멈추면 기록을 주세요 |
| `stage` | 오도메트리가 출발 위치 기준 사각형 밖 | `--stage-half-size 2.0 2.0` | 오도메트리가 있는 playback·control(`--no-base` 포함) | 바닥 공간과 오도메트리 확인 |
| `base_tracking` | 오도메트리가 기준 경로에서 0.5 m 넘게 벗어남, 또는 방향이 0.8 rad 넘게 다름(학습의 종료 조건과 같음) | `--max-base-position-error 0.5`, `--max-base-yaw-error 0.8` | 베이스를 쓰는 playback·control(오도메트리 있음) | 바퀴 미끄러짐·바닥·장애물 확인 |

**코드 없이 끝나는 경우:**
- `declined`(종료 코드 1): 확인 질문에 `yes`가 아닌 답, 또는 입력의 끝(Ctrl-D, 입력을 `/dev/null`에서 받을 때). 기록이 남습니다.
  질문 중에 터미널이나 ssh 세션을 닫으면 SIGHUP이므로 아래 `interrupted`입니다. 쇼에서는 준비한 로봇의 시작이 취소될 때(콘솔의 시작
  취소, GO 없이 `--ready-timeout` 경과)와 시작 시각을 놓쳤을 때(`start time missed`)가 `declined`입니다. 스트림을 열기 전이라 로봇에
  춤 명령은 가지 않았습니다.
- `interrupted`(종료 코드 130): Ctrl-C, SIGTERM(`kill`), SIGHUP(터미널·ssh 세션 종료). 기록이 남습니다.
- `error`(종료 코드 1): 그 밖의 예외(로봇이 준비되지 않음, 시작 자세 이동 실패, 연결 끊김 등). `error: ...` 한 줄을 출력하고,
  기록의 `run.json`에 `error`(traceback 포함)와 `cleanup_errors`가 남습니다.
- 기록 없이 끝나는 것: 옵션 오류(종료 코드 2), 번들 오류와 연결 실패(`error:` 한 줄, 종료 코드 1), 아래 `--allow-missing-checks`가
  필요한 거부(종료 코드 1). 번들 오류는 체크섬이 없거나 다른 모션·정책 파일, 번들에 목록이 없는 `--backend`의 정책 파일,
  비었거나 잘린 npz, 런타임이 모르는 보간 방식 등입니다.

**`--allow-missing-checks`:** 로봇의 모델을 불러오지 못하면(링크 거리 검사와 관절 범위 제한이 없음) hold·playback·control을
거부하고, 베이스를 쓰는 재생에서 오도메트리가 없으면(무대·경로 검사가 없음) 거부합니다. 이 옵션을 주면 그 검사 없이 실행하며,
확인 질문에 `Not checked: ...`가 붙고 `run.json`의 `disabled_checks`에 남습니다. 베이스를 쓰는 control은 정책이 오도메트리로 베이스를
조종하므로 이 옵션으로도 실행하지 않습니다(`--no-base`로 실행).

**신호와 멈춘 실행:**
- Ctrl-C, SIGTERM, SIGHUP은 SDK 호출 사이에서 Ctrl-C와 같이 실행을 끝냅니다(outcome `interrupted`): 베이스 속도 0, 스트림 취소,
  파라미터 원복, 기록. 정리 중의 신호는 무시하므로 Ctrl-C를 여러 번 눌러도 정리가 끊기지 않습니다. 쇼의 정지(전체 정지, 연결 끊김,
  에이전트 종료)도 에이전트가 댄스 프로세스에 보내는 SIGTERM이라 이 경로입니다. 준비 뒤 GO를 기다리는 동안과 카운트다운 동안에 온
  신호도 같은 경로로 끝납니다.
- SDK 호출 안에서 멈춘 실행이나 정리는 그 호출이 돌아와야 신호를 처리합니다. 그때는 `Ctrl-\`(SIGQUIT)나 `kill -9`로 끝내고, 로봇은
  번들의 hold time 뒤에 섭니다. 이 경우 명령 필터(`joint_position_command.cutoff_frequency`, v15 10 Hz)가 원복되지 않아 다음 실행이
  그 값을 원래 값으로 압니다. 아무것도 보내지 않는 아래 명령으로 값을 읽어(`'m'`은 Model A에서 `'a'`) 기록과 함께 알려 주세요(로봇
  재시작으로 돌아오는지는 확인하지 않음). Reach 번들이 있으면 3.0(읽기 전용)의 `report.json`(전체 파라미터)에도 이 값이 있습니다.

        python3 -c "import rby1_sdk as s; r = s.create_robot('<A>', 'm'); assert r.connect(); print(r.get_parameter('joint_position_command.cutoff_frequency'))"

- `nohup`으로 시작한 실행은 SIGHUP을 무시한 채 두므로 터미널이 닫혀도 계속 춥니다. tmux·screen 안의 실행도 ssh가 끊겨도
  계속됩니다. 이때 실행을 멈추는 것은 검사와 비상정지뿐입니다. GNU `nohup`은 터미널 입력을 끊으므로 확인 질문이 있는 실행은
  첫 질문에서 `error`(OSError)로 끝납니다.
- 한 스텝이 2초, 정리 단계가 5초 넘게 끝나지 않으면 어디서 멈췄는지 스택을 터미널(stderr)에 출력합니다. 그 출력을 보관해 주세요.
- 실기에서 아직 확인하지 않은 것: ssh가 실제로 끊길 때의 신호 경로, 시작 자세 관문, UPC에서의 스케줄 슬립, 쇼 에이전트가 보내는 정지와
  에이전트가 죽었을 때 커널이 보내는 SIGTERM(2026-12-28, x86 Linux의 가짜 로봇에서만 확인).

## 중단되었을 때

런타임이 스스로 멈추면 스트림을 취소하고 기록을 남깁니다. 로봇은 그 자리에서 위치를 유지합니다.
아래 표는 Reach(`run_reach.py`, 출력 `<모드>: stopped - [코드] 사유`)의 코드와 기본값입니다. 댄스는 코드와 정지선이 달라
"댄스" 절의 "댄스 정지 코드" 표를 봅니다.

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
| `limits` | 로봇과 번들의 관절 한계가 명령할 범위를 남기지 않음 | 3.0의 `joint_limits`를 확인하고 알려 주세요 |

- Ctrl-C는 스트림을 즉시 취소합니다. 비상 상황에서는 Ctrl-C가 아니라 **비상정지**를 씁니다.
- 터미널을 닫거나 프로세스를 종료(SIGTERM, SIGHUP)해도 Ctrl-C와 같이 스트림을 취소하고 기록을 남깁니다(Reach와 댄스 모두, SDK 호출
  사이에서). 정리 중에는 신호를 무시하므로 Ctrl-C를 여러 번 눌러도 기록이 끊기지 않습니다. `nohup`으로 시작한 실행은 SIGHUP을
  무시한 채 계속됩니다.
- 한 스텝이 2초 넘게 끝나지 않으면 어디서 멈췄는지 스택을 터미널에 출력합니다. 그 출력을 보관해 주세요.
- Reach: 어떤 경우든 `runs/<기록>/`(`steps.csv`, `run.json`)을 보관해서 전달해 주세요. 댄스는 `state.npz`도 함께이며, 기록이 남지
  않는 경우는 "댄스 정지 코드" 아래에 있습니다.

## 기록 파일 (Reach)

댄스(`run_dance.py`)의 기록은 "댄스" 절의 "기록"을 봅니다.

- `run.json`: 모드, 옵션, 번들 체크섬, 로봇 정보, 목표, 결과(`outcome`), 요약(`summary`), 실행 전 필터 값, 원복하지 못한 파라미터.
- `steps.csv`: 제어 스텝마다 한 줄. `time`, `step_lateness`, `compute_time`, `send_time`, `state_age`, `target_index`,
  `position_error`, `orientation_error`, `link_distance`, 그리고 오른팔 관절별 `q_*`(측정 위치), `qd_*`(측정 속도),
  `reference_*`(로봇이 보고하는 기준값), `target_*`(보낸 목표. 드라이런에서는 정책이 보냈을 목표), `action_*`(정책 출력),
  `body_*`(손목 포즈), `command_*`(목표 포즈).

## 실기 실행 기록 (2026-10-13)

Model A v1.2, 개발 PC에서 LAN으로 실행했습니다. 실제 로봇 검증이고, 이전 번들 기준입니다:
`2026-10-13_12-43-57_release_model_999`(정책이 목표를 `base` 기준으로 보던 계약 버전 1, 손목 기준. 커밋 `2766e52`에 있음).
기록은 `runs/20261013_*`에 있습니다(내부 기록, 저장소에 없음). 같은 정책의 토르소 기준 번들
`2026-10-13_12-43-57_release_torso_frame_model_999`(계약 버전 2, 이전 번들, 커밋 `2766e52`에 있음)는 가짜 로봇에서
같은 시퀀스의 목표별 오차가 아래 기록과 0.01 cm, 0.02° 이내로 같았습니다. 현재 위치 번들
(`bundles/2026-11-20_06-41-48_tcp_continue_model_1498`)의 실기 기록은 없습니다(미실행).

| 단계 | 실행 | 결과 |
|---|---|---|
| 3.0 읽기 전용 | 2회 | 통과. 상태 수신 199.8 Hz, `time_scale` 1.0, 학습 한계가 모두 로봇 한계 안. 로봇의 명령 필터는 3.0 Hz |
| 3.1 드라이런 | 하지 않음 | — |
| 3.2 자세 유지 | 1회 | 4.8초 뒤 `loop_delay`(55 ms)로 중단. 유지 중 관절 속도 0.0015 rad/s |
| 3.3 궤적 재생 | 하지 않음 | — |
| 3.4 무작위 목표 | 5회 | 3회는 0.5~7초 뒤 `loop_delay`로 중단. 일정 재동기와 `--max-loop-delay 0.2` 적용 뒤 2회는 46~49초 수행하고 사람이 중단 |
| 3.4 전체 범위 시퀀스 | 3회 | 1회는 68초에 사람이 중단, **2회 완주** |

완주한 두 번(`runs/`의 `20261013_164012_control`, `20261013_164607_control`. 내부 기록, 저장소에 없음)의 값입니다.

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
- **이전 번들**: 위 실행 기록의 번들(`2026-10-13_12-43-57_release_model_999`, 계약 버전 1)을 포함한 이전 Reach 번들 다섯 개는
  2026-12-14에 트리에서 뺐고 커밋 `2766e52`에 있습니다. 계약 버전 1은 현재 런타임이 읽지 않습니다. 목록과 꺼내는 명령은
  [docs/reach_implementation.md](../docs/reach_implementation.md#현재-상태-2026-12-14)에 있습니다.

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
- **그리퍼**: 구동하지 않습니다. 시뮬레이션에서는 손가락을 닫힌 위치에 고정한 하중으로만 넣었습니다(지금 설치된 Reach 번들을
  학습한 2026-11-27 이전 자산은 한쪽 0.534 kg, 이후 자산은 0.68 kg).
  로봇에 로드된 모델이 그리퍼를 포함하지 않으면 제어기의 중력 보상이 그만큼 어긋납니다. 3.2에서 자세 유지 중 처짐으로 드러납니다.
- **토르소·왼팔·머리·바퀴**: 토르소와 왼팔은 학습 자세로 매 틱 명령합니다. 머리와 바퀴는 명령하지 않습니다.
- **범위 밖**: 양팔 정책, 그리퍼 구동, 카메라·UI 목표 입력, 이동 베이스.
