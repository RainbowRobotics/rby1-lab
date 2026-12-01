# rby1_lab

Rainbow Robotics RB-Y1용 Isaac Lab 3.0 태스크 패키지입니다. 표준 uv `src` 레이아웃의 외부 프로젝트이며,
설치하면 태스크가 `isaaclab` CLI에 자동으로 등록됩니다.

| 태스크 ID | 내용 |
|---|---|
| `Rby1Lab-Reach-RBY1-A` | Model A, 오른팔 7축으로 목표 포즈 추종 |
| `Rby1Lab-Reach-RBY1-M` | Model M, 오른팔 7축으로 목표 포즈 추종 |
| `Rby1Lab-Reach-RBY1-A-Bi` | Model A, 양팔 14축으로 팔마다 목표 포즈 추종 |
| `Rby1Lab-Reach-RBY1-M-Bi` | Model M, 양팔 14축으로 팔마다 목표 포즈 추종 |
| `Rby1Lab-Deploy-Reach-RBY1-M` | Model M + 그리퍼, 오른팔 7축. 실기 제어기에 맞춘 실기 적용용 태스크 ([실기 적용](#실기-적용) 참고) |
| `Rby1Lab-Deploy-Reach-RBY1-M-Impedance` | 위 태스크의 관절 임피던스 제어기 버전 ([임피던스 제어 경로](#임피던스-제어-경로-rby1lab-deploy-reach-rby1-m-impedance)) |
| `Rby1Lab-GearAssembly-RBY1-A` | Model A + 구동 오른손 그리퍼, 쥔 기어를 축에 끼우기 (Isaac Lab 기어 조립 예제 이식, 임피던스 제어기 모델) |
| `Rby1Lab-GearAssembly-RBY1-A-ROS-Inference` | 위 태스크 + Isaac ROS 추론 노드가 읽는 env.yaml 키 |
| `Rby1Lab-GearAssembly-RBY1-A-CoreLaw` | 기어 조립 태스크의 오른팔 토크를 로봇 코어의 관절 임피던스 법칙으로 직접 계산하는 버전 |
| `Rby1Lab-Dance-RBY1-M` | Model M + 그리퍼, 토르소·양팔·머리와 평면 베이스로 기준 춤 모션 추종 ([댄스](#댄스) 참고) |

Reach와 기어 조립 태스크는 베이스를 고정합니다. 제어하지 않는 관절(토르소, 머리, 휠, 한 팔 태스크의 왼팔)은 리셋도
명령도 받지 않아(기어 조립은 고정 관절로 잠가) 0 rad에 머뭅니다. 로봇 설정의 준비 자세는 이 태스크들에서 적용되지 않습니다.
댄스 태스크는 고정 루트 위의 평면 관절(`base_x`, `base_y`, `base_yaw`)로 베이스를 움직이고, 토르소와 머리도 명령합니다.
예제 태스크 네 개의 엔드이펙터는 손목 링크(`link_{left,right}_arm_6`) 원점이고, 그리퍼 없는 로봇을 씁니다.
실기 적용용 태스크는 그리퍼를 장착한 로봇을 쓰고(그리퍼는 구동하지 않는 하중입니다), 엔드이펙터는 그리퍼의 핑거 끝 중점
(손목 링크에서 공구 축 −z로 0.2616 m, 자세는 손목과 같음)입니다. 자세한 정의는 [docs/mdp.md](docs/mdp.md#엔드-이펙터ee의-위치)에 있습니다.

기본 예제에서 현재 환경까지 무엇을 바꿨는지는 [docs/reach_implementation.md](docs/reach_implementation.md)에 단계별로 정리돼 있습니다.
기어 조립 환경의 설계와 측정값은 [docs/gear_assembly_implementation.md](docs/gear_assembly_implementation.md)에 있습니다.
모든 환경의 관측, 행동, 보상은 그림과 수식으로 [docs/mdp.md](docs/mdp.md)에 정리돼 있습니다.
댄스의 영상 → 기준 모션 → 학습 → 실기 과정과 현재 상태는 [docs/dance_pipeline.md](docs/dance_pipeline.md)에,
실기 실행 절차는 [deploy/RUNBOOK.md](deploy/RUNBOOK.md)의 "댄스" 절에 있습니다.
측정 질량 URDF로 에셋을 바꾼 기록과 시뮬레이션·실기 대조는 [docs/urdf_update_plan.md](docs/urdf_update_plan.md)에 있습니다.

## 설치

[uv](https://docs.astral.sh/uv/getting-started/installation/)와 Isaac Lab `release/3.0.0` 체크아웃이 필요합니다.
`pyproject.toml`의 `[tool.uv.sources]`가 Isaac Lab 체크아웃을 상대 경로(`../IsaacLab`)로 참조하므로,
두 디렉터리의 위치가 바뀌면 이 경로를 고쳐야 합니다.

```bash
uv sync --extra isaacsim
```

USD 파일은 Git LFS로 관리합니다. 클론하기 전에 `git lfs install`을 한 번 실행하세요.

PhysX 백엔드는 Isaac Sim이 필요하므로 아래 명령은 모두 `--extra isaacsim`을 붙입니다.
이 옵션을 빼고 `uv run`을 실행하면 uv가 환경을 다시 맞추면서 Isaac Sim을 제거합니다.
`uv sync --extra isaacsim` 뒤의 `.venv/bin/python <스크립트>`는 같은 환경을 다시 맞추지 않고 쓰는 동등한 형태입니다.
Isaac Sim 첫 실행 때는 NVIDIA Omniverse EULA에 동의해야 합니다(비대화형 실행은 `OMNI_KIT_ACCEPT_EULA=YES`).

## 실행

```bash
# 등록된 태스크와 물리 프리셋 확인
uv run --extra isaacsim isaaclab list_envs --show_presets

# 정책 없이 환경 확인
uv run --extra isaacsim isaaclab zero_agent --task Rby1Lab-Reach-RBY1-A --num_envs 16

# 학습 (기본 4096 환경)
uv run --extra isaacsim isaaclab train --task Rby1Lab-Reach-RBY1-A

# 학습된 정책 재생 (GUI)
uv run --extra isaacsim isaaclab play --task Rby1Lab-Reach-RBY1-A --checkpoint latest --viz kit

# 학습된 정책의 정착 오차 평가
uv run --extra isaacsim python scripts/evaluate_reach.py --task Rby1Lab-Reach-RBY1-A
```

물리 백엔드는 `physics=<프리셋>`으로 고릅니다. 기본값은 `isaacsim_physx`이고 `newton_mjwarp`도 선택할 수 있습니다.

## 학습 결과

RTX 5090, 4096 환경 기준입니다. 정착 오차는 `scripts/evaluate_reach.py`로 측정한 값으로,
목표가 바뀌기 직전(목표 유지 4초의 마지막 스텝)의 오차를 관측 노이즈 없이 결정적 정책으로 잰 것입니다.

| 태스크 | 학습 iteration | 위치 오차 평균 / 95% | 자세 오차 평균 / 95% | 5cm·11.5° 이내 | 학습 속도 (PhysX) |
|---|---|---|---|---|---|
| `Rby1Lab-Reach-RBY1-A` | 1000 | 0.29cm / 0.82cm | 1.5° / 4.0° | 99.7% | 약 149,000 steps/s |
| `Rby1Lab-Reach-RBY1-M` | 500 | 0.27cm / 0.64cm | 1.8° / 4.7° | 99.7% | 약 61,000 steps/s |
| `Rby1Lab-Reach-RBY1-A-Bi` | 1500 | 왼팔 0.35 / 0.86cm, 오른팔 0.36 / 0.92cm | 2.1° / 5.2° | 99.6% 이상 | 약 130,000 steps/s |
| `Rby1Lab-Reach-RBY1-M-Bi` | 700 | 왼팔 0.37 / 0.88cm, 오른팔 0.40 / 1.01cm | 2.3° / 5.6° | 99.6% 이상 | 약 57,000 steps/s |

- 네 태스크 모두 약 400 iteration에서 수렴합니다. 기본 `max_iterations`(한 팔 1000, 양팔 1500)는 여유를 둔 값입니다.
- Model M은 수동 롤러 32개가 아티큘레이션에 포함돼 Model A보다 2.4배가량 느립니다.
- Newton(`physics=newton_mjwarp`)에서는 Model A 한 팔 태스크가 약 297,000 steps/s로 돕니다. Newton에서는 로봇 동적 검증과
  환경 구동, 그리고 PhysX로 학습한 정책의 평가(0.27cm, 1.4°)까지 확인했고, 수렴까지의 학습은 돌리지 않았습니다.

![Model A 양팔 Reach 재생 화면](docs/reach_bimanual_rby1_a.png)

재생 영상은 `docs/reach_bimanual_rby1_a.mp4`에 있습니다. 영상 녹화에는 `video` extra가 필요합니다.

```bash
uv run --extra isaacsim --extra video isaaclab play --task Rby1Lab-Reach-RBY1-A-Bi --checkpoint latest --video --video_length 250
```

학습 로그의 `Metrics/ee_pose/position_error`는 에피소드 리셋 시점의 값이라 정착 오차와 다릅니다.
정확도는 평가 스크립트로 확인하세요.

## 프로젝트 구조

```
tools/assets/build_rby1_usd.py     벤더 USD를 받아 보정한 에셋을 만드는 빌드 스크립트 (--check: 출하 파일과 빌더 출력 대조)
tools/workspace/build_reach_bank.py 도달 가능한 공구 포즈 뱅크 생성 (실기 적용용 태스크의 목표 범위, 기본은 핑거 끝 중점)
tools/workspace/build_reach_sequence.py 뱅크에서 고정 목표 시퀀스 생성 (시뮬레이션과 실기에 같은 목표를 주는 용도)
tools/workspace/gravity_caps.py    Reach·기어 조립의 중력 차감 토크 상한을 URDF로 다시 계산해 설정값과 비교 (읽기 전용)
tools/dance/                       댄스 기준 모션 도구 (Isaac Sim을 띄우지 않음)
    retarget_dance.py              댄서 키포인트 → 기준 모션 (IK, 토크 성형, 실현성 판정)
    torque_shaping.py              리타게터가 IK 뒤에 부르는 토크 성형 단계
    motion_feasibility.py          기존 모션 파일을 지금의 한계표로 다시 판정 (파일은 바꾸지 않음)
    motion_torques.py              기준 모션·시뮬레이션 롤아웃·실기 기록의 링크 토크와 구동 토크 보고서
    write_limits_file.py           실기 기록 분석(deploy/tools/analyze_dance_run.py --limits-from)이 읽는 한계 파일 생성
    make_test_motion.py            합성 테스트 모션 (태스크의 기본 모션)
    render_motion.py               모션 파일을 MuJoCo로 영상화
scripts/check_robot.py             로봇 설정 동적 검증 (URDF FK 대조, 중력 유지, 스텝 응답)
scripts/evaluate_reach.py          학습된 Reach 정책의 정착 오차 평가
scripts/export_policy.py           학습된 정책을 실기 런타임용 번들로 내보내기
scripts/evaluate_dance.py          댄스 정책 또는 기준 모션 재생을 모션 끝까지 평가
scripts/export_dance_policy.py     댄스 정책을 실기 런타임용 번들로 내보내기
scripts/record_dance_rollout.py    댄스 롤아웃 한 번을 모션 파일로 기록 (영상화, 비교)
src/rby1_lab/assets/robots/rby1.py 로봇 설정 (RBY1_A_CFG, RBY1_M_CFG, HIGH_PD·GRIPPER·PLANAR 변형, 댄스 설정, 작업 자세)
src/rby1_lab/assets/rby1_drive_data.py 댄스 구동기 값(로터 관성, 마찰, 전류 한계, 토크 한계)과 관절 명령 한계
src/rby1_lab/assets/data/robots/rby1/
    rby1_a.usd, rby1_m.usd         보정된 USD (Git LFS)
    gripper/                       보정된 RB 그리퍼 USD (좌, 우)
    rby1_{a,m}_gripper.usd         로봇 + 그리퍼를 참조로 결합한 USD
    rby1_{a,m}_planar.usd          그리퍼 결합 USD + 평면 베이스 관절 (댄스)
    urdf/                          기준 URDF (rby1-sdk 원본 사본, 메시 제외)와 코어 관절 범위(core_joint_limits.json)
    workspace/                     도달 가능 포즈 뱅크
    PROVENANCE.md                  출처, 해시, 적용한 보정 목록
src/rby1_lab/assets/data/motions/  댄스 기준 모션
src/rby1_lab/tasks/reach/          한 팔 Reach. Isaac Lab의 core reach 태스크를 상속
    mdp/                           실기 제어기의 목표 생성기를 모사한 액션 항, 포즈 뱅크 명령 항, 토르소 기준 목표 관측 항
    config/rby1/deploy_env_cfg.py  실기 적용용 태스크 설정
src/rby1_lab/tasks/reach_bimanual/ 양팔 Reach. 자체 기본 설정 + RB-Y1 설정
src/rby1_lab/tasks/gear_assembly/  기어 조립
src/rby1_lab/tasks/dance/          댄스. 기준 모션 명령, 제어기 모사 액션, 평면 베이스 액션, 캡슐 자체 충돌
    rollout.py                     평가·내보내기·기록 스크립트가 함께 쓰는 롤아웃 정의
tests/                             등록, 에셋 불변식, 댄스 도구, 문서와 코드 대조, 환경 스모크 테스트
deploy/                            실기 런타임 (Isaac Lab 의존 없음. NumPy + rby1-sdk)
    run_reach.py, run_dance.py     Reach, 댄스 실행
    tools/                         재생 번들 생성, 모션 충돌 확인, 실행 기록 분석
    bundles/                       내보낸 정책 번들
    targets/                       목표 시퀀스
    runs/                          실행 기록
docs/                              구현 정리 문서, 재생 영상
```

태스크 패밀리는 `tasks/<패밀리>/config/<로봇>/` 구조입니다. 로봇을 추가하려면 `config/rby1` 옆에 디렉터리를 만들고,
새 태스크는 `tasks/` 아래에 패밀리 디렉터리를 추가합니다.

## 로봇 에셋

USD는 [RainbowRobotics/rby1-sim-isaac](https://github.com/RainbowRobotics/rby1-sim-isaac)의 고정 커밋에서 받아
빌드 스크립트로 보정한 결과물입니다. 직접 수정하지 말고 스크립트를 고친 뒤 다시 빌드하세요.

```bash
uv run --extra isaacsim python tools/assets/build_rby1_usd.py           # 다시 빌드 (pxr만 쓰고 Isaac Sim은 띄우지 않음)
uv run --extra isaacsim python tools/assets/build_rby1_usd.py --check   # 쓰지 않고 출하 파일이 빌더 출력과 같은지만 확인
```

`--check`는 임시 디렉터리에 다시 빌드해 출하 파일과 비교하고, 다르거나 없는 파일이 있으면 종료 코드 1로 끝납니다.

벤더가 USD를 갱신하면 스크립트의 `VENDOR_COMMIT`과 SHA-256 값을 바꿔 다시 빌드합니다.
스크립트는 해시가 다르면 중단하고, 빌드 후 불변식(루트 위치, 축 토큰, 이름 중복, 질량 합 등)을 검사합니다.

벤더 USD에서 보정한 항목은 다음과 같습니다. 관절 프레임은 그대로 두며 rby1-sdk URDF v1.2와 일치합니다.
질량, 무게중심, 관성은 빌드가 기준 URDF(rby1-sdk 1ac54c7, 측정 질량)에서 가져와 기록합니다.

| 항목 | 벤더 USD의 상태 | 보정 |
|---|---|---|
| 어깨 관절 축 | `left_arm_0`, `right_arm_0`의 `physics:axis`가 빈 문자열 | `X`로 기록 (관절 프레임상 X가 URDF 축과 일치) |
| 아티큘레이션 루트 | 강체가 아닌 최상위 Xform에 있어 베이스 고정 불가 | `base` 링크로 이동 |
| 손목 충돌 캡슐 | 축 방향으로만 0.3배 스케일 (PhysX가 표현 불가) | 스케일을 캡슐 높이에 반영 |
| Model M 휠 이름 | 휠마다 `Hub`, `Roller_NN`, `RevoluteJoint`가 중복 | `wheel_fl_hub`, `wheel_fl_roller_00` 등으로 고유화 |
| Model M 휠 충돌 그룹 | `PhysicsCollisionGroup` 4개 (환경 복제 불가) | 같은 휠의 롤러 쌍에 `FilteredPairsAPI` 적용 |
| 잔여물 | `/Render`, 미참조 프로토타입, 절대경로 메타데이터 | 제거 |
| 링크 질량·무게중심·관성 | 이전 값 (기준 URDF 대비 Model M 10.2 kg 가벼움, Model A 2.5 kg 무거움) | 기준 URDF 값으로 기록. Model M 휠은 USD의 허브·롤러 분할 유지 |
| 관절 범위 | 일부가 로봇 코어보다 넓음 (`torso_2` −150..90°, Model A 머리) | 로봇이 허용하는 범위로 설정: 기준 URDF의 범위, 코어(rby1-sdk 300a585)가 더 좁은 관절은 코어의 범위. 벤더 파일이 더 넓으면 좁히고 더 좁으면 넓힘. Model A의 `left_arm_1`, `right_arm_1`, `left_arm_3`, `right_arm_3`은 더 좁은 벤더 범위 유지. 기준 URDF보다 좁은 코어 범위는 `urdf/core_joint_limits.json`에 기록 |

### 그리퍼

같은 저장소의 `assets/gripper/rb_gripper/rb_gripper_{left,right}.usd`를 rby1-sdk URDF v1.2와 대조했습니다.
세 바디(본체 0.60kg, 손가락 2개 각 0.04kg, 한쪽 합 0.68kg)의 질량·무게중심·관성은 빌드가 기준 URDF에서 가져와 기록합니다
(벤더 USD는 한쪽 합 0.534kg으로 0.146kg 가벼움. `PROVENANCE.md`의 `gripper/rb_gripper_*.usd` 항목).
손가락 직동 관절의 위치·축·한계, 장착 위치(손목에서 −z로 0.1261m)는 URDF와 일치합니다.
구조적 결함은 빌드 스크립트가 다음과 같이 보정합니다.

| 항목 | 벤더 USD의 상태 | 보정 |
|---|---|---|
| 아티큘레이션 루트 | 그리퍼 최상위 Xform에 별도 루트 (로봇에 붙이면 중첩 루트) | 제거 |
| 바디 위치 | Model M 영자세의 손목 월드 좌표에 고정 | `ee_*` 원점 기준으로 옮기고, 결합할 때 각 모델의 손목 링크 포즈에서 계산 |
| 두 번째 손가락 드라이브 | 속성은 있으나 `PhysicsDriveAPI`가 적용되지 않아 무시됨 | API 적용 |
| 잔여물 | 로봇 본체의 미참조 프로토타입 250여 개(파일 19MB의 대부분), `/Render` | 제거 (0.4MB) |

`rby1_{a,m}_gripper.usd`는 로봇 USD와 그리퍼 USD를 참조로 결합한 얇은 레이어입니다. 손목 링크와 `ee_*`를 URDF의
`tool_*`와 같은 고정 관절로 잇고, 손가락 관절은 닫힌 위치의 고정 관절로 잠급니다. 빌드 시 추가된 질량과 전체 질량을
URDF와 대조합니다. 그리퍼에는 충돌체가 없고(URDF도 같음) 손가락 간 연동이 없어, 파지용으로 쓰려면 추가 작업이 필요합니다.

**알아둘 점**

- rby1-sim-isaac에는 라이선스 파일이 없습니다. 이 저장소를 외부에 공개하기 전에 USD 재배포 가능 여부를 확인하세요.
- 관절 토크·속도 한계는 USD가 아니라 `rby1.py`에 있습니다(근거는 파일 상단 docstring). 팔의 토크 한계는 로봇의 스텝 응답에서
  잰 드라이버 포화값(arm_0–2, arm_3, arm_6)이고, 포화가 드러나지 않은 관절은 벤더 Model M USD의 값입니다. 기준 URDF의 effort는
  감속기 순간 정격이라 시뮬레이션 한계로 쓰지 않습니다. 속도 한계는 기준 URDF의 값과 같습니다(머리는 반올림 차이).
  댄스 설정은 구동기 전류 한계에서 제어기의 중력 보상 몫을 뺀 토크 한계를 따로 씁니다(`src/rby1_lab/assets/rby1_drive_data.py`,
  [docs/dance_pipeline.md](docs/dance_pipeline.md)의 "토크 한계 두 가지").
- 링크 `link_torso_3`, 머리 3개, `link_*_arm_6`에는 충돌체가 없고, 자체 충돌은 꺼져 있습니다.
  벤더 USD의 충돌체는 인접하지 않은 링크끼리 겹쳐 있어, 자체 충돌을 켜면 기본 자세에서도 시뮬레이션이 발산합니다.

## 로봇 설정

USD에는 자리표시 드라이브 게인만 있고 모터 모델이 없어서, 액추에이터 값은 모두
`src/rby1_lab/assets/robots/rby1.py`에 정의합니다. 근거는 파일 상단 docstring에 있습니다.

- **모터 모델**: 전기자 관성과 마찰은 벤더 시뮬레이터의 모터 프로파일 값입니다.
- **팔 강성 두 가지**
  - 기본(`RBY1_A_CFG`, `RBY1_M_CFG`): 관절 임피던스 제어에 쓰는 강성(어깨 900, 팔꿈치·손목 500, 손목 롤 1000 N·m/rad). 정책이 관절 목표를 직접 내는 학습에 적합합니다.
  - `HIGH_PD`(`RBY1_A_HIGH_PD_CFG`, `RBY1_M_HIGH_PD_CFG`): 벤더 시뮬레이터의 위치 게인(10~25배 강함). 작업공간 제어나 궤적 추종용입니다.
- **감쇠**: 벤더 값은 감쇠비가 0.1~0.5라서 위치 스텝에 25~70% 오버슈트합니다. 준비 자세 기준 임계 감쇠가 되도록 다시 계산했고, 벤더 값은 주석으로 남겼습니다.
- **자세**: 기본은 준비 자세(손이 골반 앞)이고, `RBY1_ARM_WORK_JOINT_POS`는 손이 가슴 앞에 오는 작업 자세입니다.

> 위 항목은 벤더 값에서 시작한 처음 설정입니다. 그 뒤 `rby1.py`의 팔 값은 Model A 실기 식별(2026-10-13/15)로 바뀌었습니다.
> `HIGH_PD` 강성은 로봇에서 식별한 위치 서보 게인(arm_0–5는 벤더 값의 약 2배), 기본 강성은 로봇이 위 명령 강성에 대해 실제로
> 내는 강성입니다. 팔의 회전자 관성과 마찰은 식별값(쿨롱 마찰은 식별값과 벤더 값의 평균)이고, 감쇠는 기록한 스텝 응답에
> 시뮬레이션 재현을 맞춘 값입니다. 근거와 지금 값은 `rby1.py` 상단 docstring에 있고, 댄스가 따로 쓰는 값은
> `src/rby1_lab/assets/rby1_drive_data.py`에 있습니다.

설정을 바꾼 뒤에는 동적 검증을 다시 돌리세요.

```bash
uv run --extra isaacsim python scripts/check_robot.py --model a
uv run --extra isaacsim python scripts/check_robot.py --model m --high_pd
uv run --extra isaacsim python scripts/check_robot.py --model m --high_pd --gripper --physics_dt 0.002
uv run --extra isaacsim python scripts/check_robot.py --model a --physics newton_mjwarp
```

Isaac Sim은 종료 시 프로세스 종료 코드를 덮어쓰므로, 통과 여부는 출력의 `[summary]` 줄로 확인합니다.

## Reach 태스크 설계

- **구조**: 한 팔 태스크는 `isaaclab_tasks.core.reach.reach_env_cfg.ReachEnvCfg`를 상속하고 Franka 설정과 같은 방식으로 로봇별 값만 채웁니다. 양팔 태스크는 같은 항을 좌우로 둔 자체 기본 설정을 씁니다.
- **명령**: 목표 포즈는 루트(`base`, 바닥에 원점) 프레임 기준입니다. 범위는 어깨 앞 15×25×25cm 상자이고 중심이 작업 자세의 손목 위치입니다. 자세는 공구 축을 아래에서 앞으로 0.2~0.8rad 기울인 범위로, 손목이 한계에서 멀어집니다. 범위 안 포즈는 토르소 준비 자세 기준의 URDF IK로 도달 가능함을 확인했습니다(시뮬레이션의 토르소는 0 rad라 손목 높이가 3.5mm 다릅니다).
- **액션**: 기본 관절 위치에 더하는 관절 위치 목표(스케일 0.5rad)입니다. 팔을 작업 자세에서 시작시켜 영 액션이 명령 영역의 중심이 되게 했습니다.
- **주기**: 물리 200Hz, 정책 50Hz.
- **실기 적용용 태스크**: `Rby1Lab-Deploy-Reach-RBY1-M`은 같은 Reach를 실기 제어기에 맞춰 다시 구성한 것입니다. [실기 적용](#실기-적용) 절을 보세요.
- **관측 정규화**: PPO 설정에서 관측 정규화를 켭니다. 명령 값이 베이스에서 약 1m 떨어진 곳을 중심으로 0.1m 정도만 변해서, 정규화 없이는 정책이 초반에 추종을 배웠다가 작업 자세 유지로 붕괴합니다.

## 댄스

`Rby1Lab-Dance-RBY1-M`은 Model M(그리퍼 장착)이 사람의 춤에서 만든 기준 모션을 따라 추는 태스크입니다. 토르소·양팔·머리 관절과
베이스를 함께 움직이고, 정책은 기준 모션에 더할 보정만 배웁니다(행동이 0이면 기준 모션 재생). 영상에서 기준 모션을 만드는 과정,
현재 상태와 토크 한계는 [docs/dance_pipeline.md](docs/dance_pipeline.md), 관측·행동·보상은 [docs/mdp.md](docs/mdp.md),
실기 실행 절차와 정지 조건은 [deploy/RUNBOOK.md](deploy/RUNBOOK.md)의 "댄스" 절에 있습니다.

```bash
# 기준 모션: 댄서 키포인트(GEM-X 출력, docs/dance_pipeline.md의 "단계와 명령") → 모션 npz
uv run --extra isaacsim python tools/dance/retarget_dance.py --keypoints <clip>.npz \
    --output src/rby1_lab/assets/data/motions/<clip>.npz

# 정책 없이 기준 모션을 재생해 평가
uv run --extra isaacsim python scripts/evaluate_dance.py --policy zero env.commands.motion.motion_file=<모션 npz의 절대 경로>

# 학습
uv run --extra isaacsim isaaclab train --task Rby1Lab-Dance-RBY1-M env.commands.motion.motion_file=<모션 npz의 절대 경로>

# 평가와 실기 번들 내보내기 (체크포인트가 학습한 모션과 설정으로)
uv run --extra isaacsim python scripts/evaluate_dance.py --checkpoint <model.pt>
uv run --extra isaacsim python scripts/export_dance_policy.py --checkpoint <model.pt>
```

- **기본 모션은 합성 테스트 모션입니다.** 모션을 지정하지 않으면 태스크는 `test_groove_stance.npz`(`tools/dance/make_test_motion.py`)를
  씁니다. 안무를 학습하려면 `env.commands.motion.motion_file=`로 모션을 지정하세요. 태스크는 시작할 때 기준 모션을 관절 명령 한계(관절 범위,
  속도, 가속)와 대조해 넘는 곳을 경고합니다. `env.actions.joints.reference_check=error`면 시작하지 않고, `off`면 검사하지 않습니다.
  합성 모션 생성기도 명령 한계를 넘으면 경고하고, `--strict`를 주면 종료 코드 1로 끝납니다.
- **평가와 내보내기는 체크포인트의 학습 설정을 따릅니다.** 모션을 지정하지 않으면 체크포인트의 run이 기록한 모션(`params/env.yaml`)을
  쓰고, `env.commands.motion.motion_file=`로 지정하면 그 모션과 내용(sha256)이 같아야 합니다. 제어·행동·관측 항 설정이 학습과 다르면
  다른 키를 나열하고 멈추며, `--allow-config-mismatch KEY,...`(또는 `all`)를 주면 그대로 진행합니다. 시뮬레이션(구동기, USD, 물리)과
  관측 파라미터의 차이는 출력하고 리포트와 번들의 `training` 블록에 남깁니다.
- **리타게터는 판정 결과와 상관없이 모션을 씁니다.** 관절 범위·속도·토크 판정(메타데이터 `feasibility.verdict`)과 경고를 출력하고
  종료 코드 0으로 끝나며, `--strict`를 주면 판정 실패나 경고에서 1로 끝납니다. 토크는 IK 뒤의 성형 단계(`--torque-shaping`, 기본 켬)가
  `--torque-margin`만큼 여유를 두도록 고칩니다. 두 가지 토크 기준과 검사 위치는 [docs/dance_pipeline.md](docs/dance_pipeline.md)의
  "토크 한계 두 가지"에 있습니다. 이미 만든 모션은 `tools/dance/motion_feasibility.py <모션 npz>`로 파일을 바꾸지 않고 다시 판정합니다.
- `tools/dance/render_motion.py`의 기본 MuJoCo 모델 경로는 개발 PC 기준입니다. 다른 곳에서는 `--model`로 rby1-sdk의
  `models/rby1m/mujoco/model_v1.2.xml`을 지정하세요.
- 실기에서는 `deploy/run_dance.py`가 정책 번들이나 재생 번들(`deploy/tools/make_playback_bundle.py`)을 단계별로 실행합니다.

## 실기 적용

`Rby1Lab-Deploy-Reach-RBY1-M`은 Model M(그리퍼 장착)의 오른팔 Reach 정책을 실제 로봇에 올리기 위한 태스크입니다.
rby1-sdk의 **관절 위치 명령 스트림**으로 구동하는 것을 전제로 시뮬레이션을 실기 제어기에 맞췄습니다.
실기 쪽 런타임과 단계별 절차는 [`deploy/`](deploy/)와 [`deploy/RUNBOOK.md`](deploy/RUNBOOK.md)에 있습니다.

> 2026-10-13에 실기(Model A v1.2)에서 실행했습니다. 학습 범위 전체를 쓰는 목표 20개 시퀀스를 두 번 완주했고,
> 목표별 오차가 시뮬레이션과 같았습니다([실기 결과](#실기-결과)). 벤더 MuJoCo 시뮬레이터, 로봇 UPC(Jetson Orin),
> Model M 실기에서는 아직 실행하지 않았습니다.

### 예제 태스크와 다른 점

| 항목 | 예제 태스크 | 실기 적용용 태스크 | 이유 |
|---|---|---|---|
| 로봇 | 그리퍼 없음, 임피던스 강성 | 그리퍼 장착, 위치 서보 강성(`HIGH_PD`) | 실기 구성과 관절 위치 모드 |
| 중력 | 켜짐 | 로봇에 대해 끔 | 실기 제어기가 항상 중력 보상 토크를 더함 |
| 액션 경로 | 관절 목표가 곧 PD 목표 | 속도·가속도 제한 궤적 + 1차 저역 필터를 거침 | 실기 제어기의 목표 생성 경로 (`ReferenceJointPositionAction`) |
| 관측 | 관절 위치·속도, 목표 포즈(`base` 기준), 직전 액션 | **목표 포즈만**, 팔이 달린 링크 `link_torso_5` 기준 | 아래 설명 |
| 결정 주기 | 50 Hz | 학습 10 Hz, 실기 스트림 100 Hz | 아래 설명 |
| 목표 범위 | 15×25×25 cm 상자 (9.4 L) | 도달 가능 포즈 뱅크 (122 L, 23,496 포즈) | 넓은 범위. 상자로는 10 L 남짓이 한계 |
| 보상 | 기본 Reach | 위치·자세 정밀 항, 관절 한계 근접 페널티 추가 | 마지막 수 cm·수 도의 기울기 확보 |
| 랜덤화 | 없음 | 관절 마찰, 서보 게인, 그리퍼 질량, 필터 차단 주파수 | 실기와의 차이 |

**정책은 목표 포즈를 관절 목표로 바꾸는 일만 합니다.** 관절 목표까지의 이동과 정지는 로봇 제어기가 합니다.
정책이 측정된 관절 상태에 반응하도록 만든 구성(절대 목표, 누적 목표, 측정 위치 기준 오프셋, 포즈 오차 피드백)은
모두 로봇 제어기 바깥에 두 번째 피드백 루프를 만들어, 팔이 목표 주변에서 계속 움직이거나 수 cm 떨어진 곳에서 멈췄습니다.
목표 포즈만 보는 정책은 목표가 그대로면 출력도 그대로라 도착 후 팔이 정지합니다.

**정책은 목표를 토르소 기준으로 봅니다.** 목표는 다른 Reach 태스크처럼 `base` 프레임으로 주어지고 보상도 거기서 계산하지만,
정책에 들어가는 값은 팔이 달린 링크 `link_torso_5` 기준으로 바꾼 것입니다(관측 항 `pose_command_in_body_frame`).
팔 관절이 같으면 이 링크 기준 공구 포즈는 토르소 자세와 로봇 모델(A, M)에 상관없이 같으므로, 정책이 토르소가 어디에 있든
어느 모델에서든 그대로 유효합니다. 학습에서는 토르소가 0 rad에 고정이라 `base` 기준 목표에서 (0, 0, 1.3059) m를 뺀 값입니다.

**학습은 10 Hz로 결정하고, 실기에서는 100 Hz로 스트림합니다.** 정책 출력이 목표 포즈에만 의존하므로 주기와 무관하게 같습니다.
학습 주기를 낮춘 이유는 탐색입니다. 제어기가 속도·가속도를 제한하므로 10 ms마다 바뀌는 탐색 노이즈는 팔을 거의 움직이지 못하고,
그 효과가 보상에 드러나지 않습니다.

### 도달 가능 포즈 뱅크

팔의 도달 영역은 어깨 중심의 껍질 모양이라 축 정렬 상자로는 10 L 남짓밖에 담지 못합니다. 대신
`tools/workspace/build_reach_bank.py`가 그리퍼 핑거 끝 중점의 도달 가능한 포즈 집합을 만들고, 명령 항(`PoseBankCommand`)이 여기서 목표를 뽑습니다.

```bash
uv run --extra isaacsim python tools/workspace/build_reach_bank.py --model m   # --tool fingertip (기본) | wrist
```

- 관절 공간에서 무작위로 뽑아 순기구학으로 포즈를 구하므로 모든 포즈가 도달 가능합니다.
- 관절은 환경의 소프트 한계 안, 그리고 작업 자세에서 1.0 rad 이내로만 뽑습니다. 팔꿈치나 손목을 뒤집어야 닿는 포즈는
  포즈→관절의 연속 사상으로 표현할 수 없어 제외합니다.
- 공구 축이 기준 방향에서 0.9 rad 이내이고, URDF의 충돌 캡슐(로봇 제어기가 쓰는 모델)로 링크 간 거리가 3 cm 이상인 것만 남깁니다.
  핑거 끝 뱅크는 그리퍼를 감싼 캡슐(손목 링크 −z 0.05~0.20 m, 반지름 6.5 cm)도 팔 링크처럼 검사합니다.
- 핑거 끝 영역은 base 기준 x 0.15~0.80, y −0.85~0.15, z 0.60~1.55 m입니다. 결과는 55,320 포즈, 288 L입니다
  (이전 손목 뱅크는 23,496 포즈, 122 L).
- 5 cm 격자별로 개수를 맞춰 공간적으로 고르게 합니다. 격자 점유표는 런타임이 "학습 범위 안의 목표인가"를 판정하는 데 씁니다.

### 학습, 평가, 내보내기

```bash
uv run --extra isaacsim isaaclab train --task Rby1Lab-Deploy-Reach-RBY1-M
uv run --extra isaacsim python scripts/evaluate_reach.py --task Rby1Lab-Deploy-Reach-RBY1-M
uv run --extra isaacsim python scripts/export_policy.py --task Rby1Lab-Deploy-Reach-RBY1-M
```

`export_policy.py`는 정책을 `deploy/bundles/<실행>_<체크포인트>/`에 번들로 내보냅니다. 번들은 관절 순서·액션 변환·제어 값을 담은
`contract.json`(계약 버전 5: 명령 점 `command.body_offset` 포함), 관측 정규화를 가중치에 접어 넣은 `policy.npz`(NumPy용)와 `policy.onnx`, 정책 프레임 기준의 학습 범위(`workspace.npz`),
시뮬레이션 기록(`trace.npz`)으로 이루어집니다. 내보낸 정책의 출력이 rsl_rl 추론과 1e-5 이내로 일치하지 않거나,
런타임이 기록된 상태에서 관측을 다시 만들지 못하면 번들을 만들지 않습니다.

### 평가 결과

`scripts/evaluate_reach.py`로 잰 값입니다(4096개 목표, 결정적 정책, 관측 노이즈 없음, 랜덤화는 켠 상태).
1000회 학습한 정책이며, 번들 `deploy/bundles/2026-10-13_12-43-57_release_torso_frame_model_999`에 들어 있습니다.
학습은 정책이 목표를 `base` 기준으로 보던 설정에서 했고, 토르소 기준으로 바꿀 때는 다시 학습하지 않고 체크포인트의 관측 정규화 평균만
옮겼습니다(같은 함수이며, 관절 목표 차이 최대 1.2e-6 rad). 표는 옮기기 전의 평가이고, 옮긴 뒤 새 환경에서는 위치 0.60 cm, 자세 2.42°가 나왔습니다.

| 항목 | 평균 | 중앙값 | 95% | 계획 기준 |
|---|---|---|---|---|
| 위치 오차 | 0.61 cm | 0.54 cm | 1.28 cm | 평균 1 cm (충족) |
| 자세 오차 | 2.46° | 2.03° | 5.57° | 평균 3° (충족) |
| 도착 후 손목 움직임 (마지막 1초 RMS) | 0.000 mm | — | 0.001 mm | 1 mm (충족) |

- 범위의 중심 쪽 절반은 위치 오차 평균 0.52 cm, 바깥쪽 절반은 0.69 cm입니다. 관절 속도 최댓값은 0.50 rad/s(명령에 실은 제한)입니다.
- 오차는 정책이 학습한 포즈→관절 사상의 오차입니다. 정책이 손목 포즈를 되먹임하지 않으므로 실행 중에 줄어들지 않습니다.
  자세 오차는 범위 가장자리의 큰 기울기에서 꼬리가 깁니다. 더 줄이려면 목표 범위를 좁히거나(뱅크의 `--region`, `--max_angle`,
  `--joint_range`) 더 오래 학습합니다.
- 학습은 RTX 5090, 4096 환경에서 반복당 약 6.5초, 1000회에 약 1시간 50분입니다(결정 10 Hz × 16 스텝, 물리 250 Hz).
  위치 오차는 약 500회에 1 cm 아래로 내려가고, 자세 오차는 끝까지 천천히 줄어듭니다.

### 목표 시퀀스 영상

같은 목표 목록을 시뮬레이션과 실기에 주면 동작을 그대로 비교할 수 있습니다. `tools/workspace/build_reach_sequence.py`가
뱅크 포즈 위를 무작위로 걸어 목록을 만들고, 명령 항의 `sequential` 옵션이 그 순서대로 목표를 냅니다.

```bash
# 학습 범위 전체를 쓰는 목표 20개 (걸음 평균 44 cm, 57°)
uv run --extra isaacsim python tools/workspace/build_reach_sequence.py --model m --radius 0.70 --max_tilt 1.0 \
    --min_step 0.25 --max_step 0.60 --min_turn 0.6 --max_turn 1.8 --output deploy/targets/reach_sequence_m_right_full.npz

# 시뮬레이션에서 4초 간격으로 재생 (80초, 50fps)
uv run --extra isaacsim --extra video isaaclab play --task Rby1Lab-Deploy-Reach-RBY1-M --checkpoint <model.pt> --num_envs 1 \
    --video --video_length 4000 env.decimation=5 env.episode_length_s=200 \
    env.commands.ee_pose.sequential=true env.commands.ee_pose.frame_body_name=link_torso_5 \
    env.commands.ee_pose.bank_path=$PWD/deploy/targets/reach_sequence_m_right_full.npz \
    "env.commands.ee_pose.resampling_time_range=[3.999,3.999]"
```

- 시퀀스 파일은 `link_torso_5` 기준으로 저장됩니다. 그래서 `frame_body_name`을 주고, 같은 파일이 Model A 실기에서도 같은 팔 동작을 냅니다.
- 에피소드(24초)가 끝나면 시퀀스가 처음부터 다시 시작하므로 에피소드 길이를 늘려 줍니다.
- 유지 시간을 `[4.0,4.0]`으로 주면 부동소수 오차로 목표가 한 스텝 늦게 바뀝니다. 3.999로 줍니다.
- 영상은 2000스텝마다 파일이 나뉩니다. 카메라는 `env.sim.default_visualizer_cfg.eye`와 `lookat`으로 옮깁니다.
- 결과물: `docs/reach_deploy_rby1_m.mp4`(무작위 목표), `docs/reach_deploy_sequence_rby1_m.mp4`(작은 걸음, 3초 간격),
  `docs/reach_deploy_sequence_full_rby1_m.mp4`(전체 범위, 4초 간격).

![전체 범위 시퀀스 재생 화면](docs/reach_deploy_sequence_full_rby1_m.png)

### 런타임 (`deploy/`)

Isaac Lab에 의존하지 않는 독립 프로젝트이고, 로봇 쪽에서는 NumPy와 `rby1_sdk`만 씁니다.

- 단계별 실행: `read-only`(읽기만) → `dry-run`(계산만) → `hold`(자세 유지 스트림) → `replay`(기록된 관절 목표 재생) → `control`(정책 적용)
- 안전 장치: 관절 한계, 측정 위치 대비 목표 선행 제한, 명령하는 팔과 다른 링크 사이의 거리(로봇의 충돌 모델), 추종 오차,
  상태·루프 지연, 제어 매니저 상태, 학습 범위 밖 목표 거부. 위반하면 스트림을 취소하고 종료합니다. 고장은 자동으로 리셋하지 않습니다.
- 프레임: 목표와 기록은 연결된 로봇의 `base` 기준입니다. 런타임이 정책에 넣기 직전에 `link_torso_5` 기준으로 바꾸고,
  학습 범위도 그 프레임에서 판정합니다. 목표 파일은 자기 프레임을 적어 두며, 시퀀스 파일은 `link_torso_5` 기준입니다.
- 다른 모델의 로봇: `--robot-model a`를 주면 Model M으로 학습한 정책을 Model A에서 돌립니다. 관절을 이름으로 다시 매핑하고,
  로봇 자신의 모델로 팔이 `link_torso_5` 기준으로 같은지 확인합니다. 베이스 높이 차이(16 mm)는 정책과 무관해 보정이 없습니다.
- 토르소 자세: `--hold-current-posture`를 주면 토르소를 지금 자세에 둔 채 실행합니다. 어떤 토르소 자세에서도 정책은 유효하지만,
  자체 충돌 여유는 자세에 따라 달라지고 이때 방어는 런타임의 링크 간 거리 감시뿐입니다.
- 목표: 현재 포즈, 중심, 오프셋, 사각형, 학습 범위 내 무작위, 지정 포즈, 파일의 시퀀스. 목표가 바뀌기 직전의 오차를 터미널에 출력합니다.
- `tools/benchmark_policy.py`: 대상 기계에서 추론 백엔드(NumPy, ONNX Runtime)와 기구학 계산의 지연을 잽니다.
- `tools/analyze_run.py`: 실행 기록을 학습 때 가정한 제어기 모델과 비교하고, 기록에 가장 잘 맞는 필터 차단 주파수와 지연을 찾습니다.

```bash
cd deploy
uv sync                 # 개발 PC용 환경 (rby1-sdk, pytest 포함)
uv run pytest           # 가짜 로봇으로 도는 테스트. bundles/ 의 최신 번들을 사용
```

### 임피던스 제어 경로 (`Rby1Lab-Deploy-Reach-RBY1-M-Impedance`)

실기의 관절 임피던스 제어기(`JointImpedanceControlCommand`)로 배포하기 위한 태스크입니다. 위치 배포 태스크와 관측·보상·명령은 같고,
제어기 모델만 다릅니다. 근거 자료는 `~/rb5090/rby1_sysid/robot/runs/sysid/EVALUATION_2026-10-14.md`(식별)입니다.

- 오른팔: `rby1_impedance_arm_actuators("right")`. 명령 강성 900/500/500/1000에 대해 로봇이 실제로 내는 강성(약 1.2~1.4배: 팔꿈치 1.18~1.26, 어깨 피치 1.36~1.44, 손목 1.20, 롤 1.03)을 쓰고,
  감쇠·마찰은 실기 임피던스 스텝 14개를 재생해 맞췄습니다(오른팔 오버슈트 1%p 이내, 상승 5~17% 빠름). 토르소·왼팔은 위치 서보.
- 참조 생성기: 로봇 제어기의 `TrapezoidalMotionGenerator`를 그대로 옮긴 `mdp/reference_generator.py`(관절 동기화 포함). 100 Hz로 보내는
  명령마다 4~14 ms 지연 뒤 재계획합니다. 위치모드와 달리 저역 필터가 없고, 생성된 속도를 속도 목표로 보내 D가 `D(v_ref - v)`로 작용합니다.
  다관절 실기 기록과 0.04° RMS로 일치합니다(관절별 근사식은 0.20°).
- 중력: 로봇 중력은 끄고(제어기가 보상), 모델 오차 `-δ·g(q)`(δ ~ U(0, 0.15))와 마찰 대역만큼의 상수 토크(±쿨롱)를 에피소드마다 더합니다.
- 토크 한계: 70/70/70/40/15/15/20 N·m. 손목은 URDF 값(10/8)이 드라이버 포화가 아니고, 롤은 마찰만 4 N·m라 8에서 포화되어 올렸습니다.
  시뮬 effort는 한계에서 뱅크 최대 중력을 뺀 값입니다. 평가(`evaluate_reach.py`)는 관절별 |참조 − q|와 |토크|/한계 p99.9를 함께 출력합니다.
- 내보내기: 계약에 `control.mode = "impedance"`, `cutoff_frequency = null`, `impedance` 블록(명령 강성·감쇠비·토크 한계와 학습값)이
  들어갑니다. 런타임은 schema 2(위치), 3(손목 기준)과 5(명령 점 오프셋 포함)를 읽습니다. 4는 댄스 번들의 계약입니다.
- 런타임: 명령하는 팔만 임피던스 명령, 토르소·다른 팔은 위치 명령. 임피던스 모드에서는 상태의 `target_position`이 측정 위치이므로 명령
  피드백의 `set_position`을 참조로 기록·감시합니다(스트림 첫 피드백의 초기화 안 된 참조는 무시). 추종 오차 0.03 rad, 토크 한계 5스텝 포화에서
  멈추고, 멈출 때 위치 명령으로 팔을 고정합니다. 벤더 코어 경유 리허설에서 코어 참조가 학습 생성기와 0.0003 rad 이내로 일치했습니다
  (평가서 7g; 벤더 시뮬은 `RBY1_SERVO_PROFILE=no_delay`로 돌려야 손목 롤이 발진하지 않음).
- 기존 위치모드 정책을 이 환경에서 평가해도 위치 0.63 cm, 자세 2.45°로 거의 같습니다(정책이 목표만 보고 관절 목표를 내는 구조라 도착 자세가
  제어기에 무관). 남은 차이는 과도 응답과 정지 오차(0.1~0.3°)입니다.

```bash
uv run --extra isaacsim isaaclab train --rl_library rsl_rl --task Rby1Lab-Deploy-Reach-RBY1-M-Impedance
uv run --extra isaacsim python scripts/evaluate_reach.py --task Rby1Lab-Deploy-Reach-RBY1-M-Impedance --checkpoint <model.pt>
uv run --extra isaacsim python scripts/export_policy.py --task Rby1Lab-Deploy-Reach-RBY1-M-Impedance --checkpoint <model.pt>
cd deploy && uv run pytest && RBY1_REACH_BUNDLE_MODE=impedance uv run pytest   # 두 제어 모드의 번들로 런타임 테스트
```

### 실기 결과

2026-10-13, Model A v1.2. 개발 PC에서 LAN으로 로봇에 붙여 실행했고, 토르소와 왼팔은 학습 때와 같은 0 rad 자세입니다.
전체 범위 시퀀스(목표 20개, 4초 간격)를 두 번 완주한 결과입니다. 기록은 `deploy/runs/20261013_164012_control`,
`deploy/runs/20261013_164607_control`에 있습니다.

| 항목 | 실기 | 시뮬레이션 (같은 시퀀스) |
|---|---|---|
| 위치 오차 평균 / 최대 | 0.65 cm / 1.64 cm | 0.65 cm / 1.63 cm |
| 자세 오차 평균 / 최대 | 2.77° / 7.58° | 2.78° / 7.56° |
| 이동 중 링크 간 최소 거리 | 4.6 cm | 4.6 cm (사전 계산) |
| 관절 속도 최댓값 | 0.63 rad/s | 0.50 rad/s |

- 목표별로 봐도 시뮬레이션과의 차이는 최대 0.03 cm, 0.07°입니다(표는 `docs/reach_implementation.md`). 손목 포즈는 로봇의 기구학 모델로 계산한 값이라, 로봇의 기구학 보정 오차는 들어 있지 않습니다.
- 관절 속도가 명령에 실은 제한(0.5 rad/s)을 넘는 원인은 아직 확인하지 않았습니다.
- 개발 PC에서 보내는 명령은 전송 시간이 중앙값 5.5 ms, 최대 0.3~1.0초여서 루프 지연 임계값을 0.2초로 올려 실행했습니다.
- 런북의 드라이런과 궤적 재생 단계는 건너뛰었습니다.
- 이 결과는 정책이 목표를 `base` 기준으로 보던 번들로 얻은 것입니다. 토르소 기준 번들은 같은 정책이고, 가짜 로봇에서 같은 시퀀스의
  목표별 오차가 이 기록과 0.01 cm, 0.02° 이내로 같습니다. 실기에서는 읽기 전용과 드라이런까지만 확인했고, 팔을 움직이는 실행은 아직 하지 않았습니다.

## 테스트

```bash
# 시뮬레이터 없이 도는 기본 테스트 (등록, 설정 로드, 에셋 불변식, 댄스 도구, 문서와 코드 대조)
uv run --extra isaacsim python -m pytest

# 리타게팅·토크 성형을 끝까지 돌리는 느린 테스트 (골든 모션 비교 포함, 시뮬레이터 없음)
uv run --extra isaacsim python -m pytest -m slow

# Isaac Sim에서 태스크를 구동하는 통합 테스트: 한 번에 파일 하나씩
uv run --extra isaacsim python -m pytest -m integration tests/test_env_smoke.py
uv run --extra isaacsim python -m pytest -m integration tests/test_gear_env.py
uv run --extra isaacsim python -m pytest -m integration tests/test_impedance_action.py
```

- 기본 실행은 `integration`과 `slow` 표시가 붙은 테스트를 뺍니다(`pyproject.toml`의 `addopts`). `-m`을 주면 그 식이 기본 식을 대신합니다.
- 통합 테스트는 기본 테스트와 따로, 파일마다 따로 실행합니다. Isaac Sim과 독립 USD 라이브러리가 한 프로세스에서 충돌하고,
  여러 파일을 함께 모으면 다른 테스트 파일이 SciPy·Pinocchio를 Kit보다 먼저 불러와 Kit이 시작하다 죽습니다.

실기 런타임은 별도 프로젝트라 테스트도 따로 돕니다. 번들 대조(관측·추론·관절 목표가 시뮬레이션 기록과 일치하는지,
로봇 SDK의 기구학·충돌 모델이 뱅크와 일치하는지)와 가짜 로봇에서의 단계별 실행을 검사합니다.

```bash
cd deploy && uv run pytest
```

## 후속 과제

- 실기 적용의 남은 단계: 로봇 UPC(Jetson Orin)에서의 실행과 벤치마크, 벤더 MuJoCo 시뮬레이터 예행, Model M 실기 (`deploy/RUNBOOK.md`)
- 실기 관절 속도가 명령 제한 0.5 rad/s를 넘어 0.63 rad/s까지 나오는 원인 확인
- 제어하지 않는 관절을 준비 자세에 두기: 지금은 0 rad이고 번들과 실기 실행이 여기에 맞춰져 있어, 바꾸면 뱅크를 다시 만들고 다시 학습해야 함
- 그리퍼 구동(손가락 연동, 충돌체)과 자체 충돌 필터 쌍(URDF의 `coltype`/`colaffinity`를 USD에 반영)
- 양팔·토르소를 쓰는 Reach류 실기 적용, 부유 루트로 바퀴를 시뮬레이션하는 이동 베이스 태스크
  (댄스는 토르소·양팔·머리를 쓰고 베이스를 평면 관절로 시뮬레이션합니다. [댄스](#댄스) 참고)
