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

이 절은 2026-12-27 저장소의 `run_dance.py`와 댄스 도구(`tools/`)를 설명합니다. 2026-12-02 뒤로 바뀐 것은 세 가지입니다:
`tools/make_playback_bundle.py`의 기본 제어 블록(arm_3 명령 가속 60 rad/s², 2026-12-09), `tools/fake_rehearsal.py`(2026-12-14 추가),
그리고 런타임의 하드웨어 버전 검사(2026-12-27, 아래 "하드웨어 버전 검사"). 보내는 명령은 2026-12-02 런타임과 같습니다.
이 동작을 바꾸는 코드 변경은 같은 단계에서 이 절도 고칩니다.
UPC에는 이 `RUNBOOK.md`를 `run_dance.py`, `rby1_reach_runtime/`, `tools/`와 함께 올립니다. 이전 런타임이 깔린 로봇(1.80 UPC는
2026-11-13 런타임)에서는 그 런타임과 함께 올라간 이전 RUNBOOK이 맞습니다. 바뀐 파일만 골라 올릴 때는 2026-12-01·02에 새로 생긴
`rby1_reach_runtime/stop_signals.py`(신호 처리)와 `rby1_reach_runtime/dance_command_law.py`(명령 법칙: 스텝마다 보내는 관절 목표와
베이스 속도, 정책 관측의 계산)를 빠뜨리지 않습니다. 하나라도 없으면 `dance_session.py`를 불러오지 못해 어떤 모드도 시작하지 않습니다.
올린 뒤 UPC에서 `python3 run_dance.py --help`가 도움말을 내면 댄스 런타임 모듈이 모두 있는 것입니다(`rby1_sdk`는 연결할 때 불러옴).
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
> 테스트까지만 했습니다(실기 미실행). 명령 법칙 분리는 보내는 명령을 바꾸지 않습니다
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
| D6 음악 | `--audio song.mp3 --audio-song-time <s> --audio-latency <s>` | 박수 테스트로 지연 측정 후 맞춤. 음악은 `--speed-scale 1`에서만 쓰므로 v15·crisp_v6에서는 소유자 전용 실행에 속함 |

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
- `steps.csv`(제어 스텝 100 Hz): `time`(스텝 번호 × 주기), `step_lateness`, `state_age`, `motion_time`, `link_distance`,
  `base_error`(드라이런·hold·`--no-base`에서는 NaN), `odometry_*`, `reference_base_*`, `se2_*`, `q_*`(측정 위치), `controller_*`(제어기 기준),
  `target_*`(보낸 목표), `qref_*`(기준 모션), `action_*`(정책 행동), 끝에 `wall_time`, `compute_time`, `send_time`,
  `schedule_slip`(2026-12-01부터). 정지는 그 스텝이 기록되기 전에 일어나므로 정지한 값은 `outcome.reason`에 있습니다.
- `state.npz`(로봇이 보낸 상태 200 Hz: 위치, 속도, 토크, 모터 전류, 온도, 제어기 기준, 오도메트리, 무게중심, 배터리;
  대기·시작 자세 이동·댄스·정지 구간 표시). 버퍼는 (시작 자세 이동 시간 + 댄스 + 20 s) × 초당 500 상태이고, 차면 이후 상태를
  버립니다. `state_record.dropped` > 0이면 댄스 구간이 잘렸을 수 있습니다. 확인 질문을 기다리는 동안은 상태를 쌓지 않으며,
  그 대기는 `received`의 한 간격으로 남아 질문 앞 구간의 `phase_seconds`에 들어갑니다. 끄려면 `--no-state-record`.

요약과 재생용 모션 추출(UPC에서 NumPy만으로 동작):

    python3 tools/analyze_dance_run.py runs/<run>   # 관절별 최대 속도/URDF, 기준 오차, 토크, 전류(Model M은 펌웨어 전류 한계 대비), 댄스 구간 온도 상승, 최소 링크 거리; safety(실행에 적용된 정지선)와 closest_to_stop(정지선까지의 비율, 1이 정지선; stopped_the_run은 실행을 멈춘 검사)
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
  NaN 임계값, 0 이하나 무한대인 `--max-start-posture-error`·`--max-base-yaw-error`·`--max-schedule-slip`.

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

### 댄스 정지 코드

런타임이 스스로 멈추면 `stopped: [코드] 사유`를 출력합니다. 그다음 베이스에 속도 0을 보내고(관절은 마지막 측정 위치에 둠),
스트림을 취소하고, 바꾼 파라미터를 원복하고, 기록을 씁니다(outcome `stopped`, 종료 코드 1). 이 정리 단계 하나가 실패해도
(`warning: could not ...`) 나머지 단계와 기록은 계속하고, 실패는 `run.json`의 `cleanup_errors`에 남습니다. 런타임이 멈춰도 로봇은 번들의
hold time(v15: 관절 1.0 s, 베이스 0.3 s) 뒤에 섭니다. 그 실행에 쓴 값은 `run.json`의 `options.safety`에 있고, 기본값은
`run_dance.py --help`의 "safety thresholds"와 같습니다.

| 코드 | 정지 조건 | 옵션과 기본값 | 적용 | 조치 |
|---|---|---|---|---|
| `stale_state` | 가장 새 로봇 상태가 0.1 s보다 오래됨. 시작 자세 이동 중과 이동 직후에도 봄 | `--max-state-age 0.1` | 모든 모드 | 네트워크·UPC 부하 확인. 다른 프로세스가 상태 스트림을 쓰는지 확인 |
| `loop_delay` | 제어 스텝 시작이 50 ms 넘게 늦음(`The control step is N ms late`), 또는 댄스가 두 번째 스텝의 시계보다 max(0.1 s, 2 × `--max-loop-delay`) 넘게 뒤처짐(`The dance is N ms behind its clock`). 둘 다 두 번째 스텝부터 | `--max-loop-delay 0.05`, `--max-schedule-slip` | 모든 모드 | UPC 부하·전원 모드 확인. `steps.csv`의 `compute_time`, `send_time`, `schedule_slip`과 요약의 `schedule_slip_ms_max` 확인. LAN으로 붙인 PC에서는 `--max-loop-delay 0.2`(슬립 한계 0.4 s). `--max-schedule-slip`을 따로 주지 않고 `--max-loop-delay`를 무한대로 주면 슬립 정지도 꺼지고 경고 한 줄이 나옴 |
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
  질문 중에 터미널이나 ssh 세션을 닫으면 SIGHUP이므로 아래 `interrupted`입니다.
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
  파라미터 원복, 기록. 정리 중의 신호는 무시하므로 Ctrl-C를 여러 번 눌러도 정리가 끊기지 않습니다.
- SDK 호출 안에서 멈춘 실행이나 정리는 그 호출이 돌아와야 신호를 처리합니다. 그때는 `Ctrl-\`(SIGQUIT)나 `kill -9`로 끝내고, 로봇은
  번들의 hold time 뒤에 섭니다. 이 경우 명령 필터(`joint_position_command.cutoff_frequency`, v15 10 Hz)가 원복되지 않아 다음 실행이
  그 값을 원래 값으로 압니다. 아무것도 보내지 않는 아래 명령으로 값을 읽어(`'m'`은 Model A에서 `'a'`) 기록과 함께 알려 주세요(로봇
  재시작으로 돌아오는지는 확인하지 않음). Reach 번들이 있으면 3.0(읽기 전용)의 `report.json`(전체 파라미터)에도 이 값이 있습니다.

        python3 -c "import rby1_sdk as s; r = s.create_robot('<A>', 'm'); assert r.connect(); print(r.get_parameter('joint_position_command.cutoff_frequency'))"

- `nohup`으로 시작한 실행은 SIGHUP을 무시한 채 두므로 터미널이 닫혀도 계속 춥니다. tmux·screen 안의 실행도 ssh가 끊겨도
  계속됩니다. 이때 실행을 멈추는 것은 검사와 비상정지뿐입니다. GNU `nohup`은 터미널 입력을 끊으므로 확인 질문이 있는 실행은
  첫 질문에서 `error`(OSError)로 끝납니다.
- 한 스텝이 2초, 정리 단계가 5초 넘게 끝나지 않으면 어디서 멈췄는지 스택을 터미널(stderr)에 출력합니다. 그 출력을 보관해 주세요.
- 실기에서 아직 확인하지 않은 것: ssh가 실제로 끊길 때의 신호 경로, 시작 자세 관문, UPC에서의 스케줄 슬립.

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
  Isaac에서의 접촉 재현 검증은 하지 못했습니다. 에셋의 충돌 형상은 기본 자세에서도 인접하지 않은 링크끼리 겹칩니다. 벤더 충돌체를 쓰던
  때에는 자체 충돌을 켜면 시뮬레이션이 발산했고, 지금 형상으로는 켜 보지 않았습니다.
- **그리퍼**: 구동하지 않습니다. 시뮬레이션에서는 손가락을 닫힌 위치에 고정한 하중으로만 넣었습니다(지금 설치된 Reach 번들을
  학습한 2026-11-27 이전 자산은 한쪽 0.534 kg, 이후 자산은 0.68 kg).
  로봇에 로드된 모델이 그리퍼를 포함하지 않으면 제어기의 중력 보상이 그만큼 어긋납니다. 3.2에서 자세 유지 중 처짐으로 드러납니다.
- **토르소·왼팔·머리·바퀴**: 토르소와 왼팔은 학습 자세로 매 틱 명령합니다. 머리와 바퀴는 명령하지 않습니다.
- **범위 밖**: 양팔 정책, 그리퍼 구동, 카메라·UI 목표 입력, 이동 베이스.
