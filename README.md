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
| `Rby1Lab-Dance-RBY1-M-v1.3` | 위 태스크의 Model M v1.3(그리퍼 내장 손목) 버전. 손목 구동기 값은 임시 값이고 시뮬레이션에서만 확인 ([댄스](#댄스) 참고) |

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

필요한 것: NVIDIA GPU(RTX 5090에서 검증), [uv](https://docs.astral.sh/uv/getting-started/installation/), Git LFS, 그리고 이 저장소 옆에 둔
Isaac Lab `release/3.0.0` 체크아웃입니다. 검증한 Isaac Lab 커밋은 `6cd920843`(2026-10-11)이며 수정 없이 씁니다.

```bash
git lfs install                                    # 한 번만. USD, 모션(npz), 정책(onnx)이 LFS에 있음
git clone -b release/3.0.0 https://github.com/isaac-sim/IsaacLab.git
git -C IsaacLab checkout 6cd920843                 # 검증한 커밋
git clone https://github.com/RainbowRobotics/rby1-lab.git   # IsaacLab과 같은 폴더 아래에 (비공개 저장소, 조직 계정 필요)
cd rby1-lab
uv sync --extra isaacsim                           # Isaac Sim을 포함한 환경(.venv) 생성
uv run --extra isaacsim python -m pytest           # 시뮬레이터 없이 도는 기본 테스트로 설치 확인
```

- `pyproject.toml`의 `[tool.uv.sources]`가 Isaac Lab을 상대 경로(`../IsaacLab`)로 참조합니다. 다른 곳에 두면 이 경로를 고쳐야 합니다.
- PhysX 백엔드는 Isaac Sim이 필요하므로 아래 명령은 모두 `--extra isaacsim`을 붙입니다. 이 옵션을 빼고 `uv run`을 실행하면 uv가 환경을
  다시 맞추면서 Isaac Sim을 제거합니다. `uv sync --extra isaacsim` 뒤의 `.venv/bin/python <스크립트>`는 환경을 다시 맞추지 않는 같은 형태입니다.
- Isaac Sim 첫 실행 때는 NVIDIA Omniverse EULA에 동의해야 합니다(비대화형 실행은 `OMNI_KIT_ACCEPT_EULA=YES`).
- 실기 런타임(`deploy/`)은 Isaac Lab 없이 도는 별도 프로젝트입니다. 로봇 PC에서는 `deploy/`만 있으면 됩니다([deploy/RUNBOOK.md](deploy/RUNBOOK.md)).

### 네트워크가 필요한 것

시뮬레이터 없이 도는 테스트(`pytest`, `deploy/`의 런타임 테스트)와 춤 도구(`tools/dance/`)는 설치 뒤에는 오프라인으로 돕니다.
아래 작업은 네트워크가 필요합니다.

| 작업 | 받는 곳 | 비고 |
|---|---|---|
| `uv sync` | PyPI, `pypi.nvidia.com`(Isaac Sim), `download.pytorch.org` | 설치할 때 한 번 |
| Reach·기어 조립 태스크를 시뮬레이터로 실행 (학습, 평가, 재생, 통합 테스트) | Isaac Sim 에셋 서버: 바닥 USD(`GroundPlaneCfg` 기본값), 기어 조립은 기어 3종과 받침 USD도 | 환경을 만들 때 읽음. 에셋 루트는 `ISAACSIM_ASSET_ROOT`로 바꿀 수 있음([기어 조립 문서의 '네트워크'](docs/gear_assembly_implementation.md#네트워크-기어-자산)). 오프라인 실행은 확인하지 못함. 춤 태스크는 바닥 에셋을 쓰지 않음 |
| 로봇 USD 다시 빌드 (`tools/assets/build_rby1_usd.py`) | GitHub `RainbowRobotics/rby1-sim-isaac`의 고정 커밋 | 받은 파일은 `~/.cache/rby1_lab/vendor`에 남음. 출하된 USD를 그대로 쓰면 필요 없음 |
| 영상 → 키포인트 (`tools/dance/gemx/setup_gemx.sh`) | GitHub, PyTorch, Hugging Face, OpenMMLab | 약 18 GB. 저장소의 키포인트로 리타게팅만 하면 필요 없음 |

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
tools/workspace/gear_workspace.py, gear_placement.py  기어 조립: 오른팔이 기어를 쥘 수 있는 범위 지도, 기어 베이스 위치와 무작위 범위 선택
tools/docs/annotate_mdp_figures.py docs/mdp.md의 그림 주석
tools/dance/                       댄스 기준 모션 도구 (Isaac Sim을 띄우지 않음)
    gemx/                          영상 → 댄서 키포인트 (GEM-X 설치·추론 스크립트, 지금 모션의 입력 키포인트. 자체 README)
    retarget_dance.py              댄서 키포인트 → 기준 모션 (IK, 토크 성형, 실현성 판정)
    torque_shaping.py              리타게터가 IK 뒤에 부르는 토크 성형 단계
    support_shaping.py             베이스 경로를 옮겨 ZMP 여유를 맞추는 단계 (모션 파일에 따로, 또는 리타게터 --support-shaping)
    motion_io.py, motion_dynamics.py, collision_model.py  모션 파일 입출력과 판정, 역동역학·ZMP, 충돌 캡슐 (도구 공용)
    motion_feasibility.py          기존 모션 파일을 지금의 한계표로 다시 판정 (파일은 바꾸지 않음)
    motion_torques.py              기준 모션·시뮬레이션 롤아웃·실기 기록의 링크 토크와 구동 토크 보고서
    write_limits_file.py           실기 기록 분석(deploy/tools/analyze_dance_run.py --limits-from)이 읽는 한계 파일 생성
    make_test_motion.py            합성 테스트 모션 (태스크의 기본 모션)
    render_motion.py               모션 파일을 MuJoCo로 영상화
scripts/check_robot.py             로봇 설정 동적 검증 (URDF FK 대조, 중력 유지, 스텝 응답)
scripts/list_envs.py               등록된 태스크 나열
scripts/evaluate_reach.py          학습된 Reach 정책의 정착 오차 평가
scripts/export_policy.py           학습된 정책을 실기 런타임용 번들로 내보내기
scripts/evaluate_gear.py           기어 조립 정책 평가 (삽입 성공, 에피소드 종료 사유)
scripts/check_gear_grasp.py        기어 조립의 리셋이 기어를 쥐고 유지하는지 확인 (정책 없이)
scripts/check_relative_action.py   기어 조립의 상대 관절 액션이 임피던스 제어기 모델에서 어떻게 움직이는지 측정
scripts/render_mdp_figures.py      docs/mdp.md의 그림 렌더링
scripts/evaluate_dance.py          댄스 정책 또는 기준 모션 재생을 모션 끝까지 평가
scripts/export_dance_policy.py     댄스 정책을 실기 런타임용 번들로 내보내기
scripts/record_dance_rollout.py    댄스 롤아웃 한 번을 모션 파일로 기록 (영상화, 비교)
src/rby1_lab/assets/robots/rby1.py 로봇 설정 (RBY1_A_CFG, RBY1_M_CFG, HIGH_PD·GRIPPER·PLANAR 변형, 댄스 설정, 작업 자세)
src/rby1_lab/assets/rby1_drive_data.py 댄스 구동기 값(로터 관성, 마찰, 전류 한계, 토크 한계)과 관절 명령 한계
src/rby1_lab/assets/data/robots/rby1/
    rby1_a.usd, rby1_m.usd         보정된 USD (Git LFS)
    gripper/                       보정된 RB 그리퍼 USD (좌, 우)
    rby1_{a,m}_gripper.usd         로봇 + 그리퍼를 참조로 결합한 USD (손가락 잠금)
    rby1_{a,m}_gripper_actuated.usd, rby1_a_gripper_actuated_right_arm.usd  오른손 그리퍼를 구동하는 변형 (기어 조립)
    rby1_{a,m}_planar.usd          그리퍼 결합 USD + 평면 베이스 관절 (댄스)
    urdf/                          기준 URDF (rby1-sdk 원본 사본, 메시 제외)와 코어 관절 범위(core_joint_limits.json)
    workspace/                     도달 가능 포즈 뱅크
    PROVENANCE.md                  출처, 해시, 적용한 보정 목록
src/rby1_lab/assets/data/motions/  댄스 기준 모션 (지금 쓰는 것과 테스트가 읽는 것. Git LFS)
src/rby1_lab/tasks/reach/          한 팔 Reach. Isaac Lab의 core reach 태스크를 상속
    mdp/                           실기 제어기의 목표 생성기를 모사한 액션 항, 포즈 뱅크 명령 항, 토르소 기준 목표 관측 항
    config/rby1/deploy_env_cfg.py  실기 적용용 태스크 설정
src/rby1_lab/tasks/reach_bimanual/ 양팔 Reach. 자체 기본 설정 + RB-Y1 설정
src/rby1_lab/tasks/gear_assembly/  기어 조립
src/rby1_lab/tasks/dance/          댄스. 기준 모션 명령, 제어기 모사 액션, 평면 베이스 액션, 캡슐 자체 충돌
    rollout.py                     평가·내보내기·기록 스크립트가 함께 쓰는 롤아웃 정의
tests/                             등록, 에셋 불변식, 댄스 도구, 문서와 코드 대조, 환경 스모크 테스트
    data/retarget_golden/          리타게터 회귀 골든 G1–G4 (pytest -m slow)
deploy/                            실기 런타임 (Isaac Lab 의존 없음. NumPy + rby1-sdk)
    run_reach.py, run_dance.py     Reach, 댄스 실행
    show_agent.py                  쇼: 로봇의 UPC에서 그 로봇의 댄스를 콘솔이 정한 시각에 시작하고 멈추는 에이전트
    show_console.py, show_ui/      쇼: 운영 PC의 콘솔과 웹 페이지 (음악 재생, Arm·GO·전체 정지. 표준 라이브러리만 사용)
    shows/                         쇼 프리셋 예제 (JSON. 로봇 한 대, v1.2 + v1.3 두 대)
    rby1_reach_runtime/            런타임 패키지. Reach, 댄스(dance_*.py), 쇼(show_*.py)가 함께 들어 있음
    tools/                         재생 번들 생성, 모션 충돌 확인, 가짜 로봇 리허설, 실행 기록 분석
    bundles/                       내보낸 번들 (지금 쓰는 것과 테스트가 읽는 것. 이전 번들은 커밋 2766e52)
    targets/                       목표 시퀀스
    runs/                          실행 기록 (Git이 추적하지 않음)
    RUNBOOK.md                     실기 절차
docs/                              구현 정리 문서, 재생 영상
    history/dance_log.md           댄스 개발 기록 (날짜순)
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
| 관절 범위 | 일부가 로봇 코어보다 넓음 (`torso_2` −150..90°, Model A 머리) | 로봇이 허용하는 범위로 설정: 기준 URDF의 범위, 코어가 더 좁은 관절은 코어의 범위. 벤더 파일이 더 넓으면 좁히고 더 좁으면 넓힘. 코어(`v0.12.0`, rby1-sdk `v0.10.2`)가 기준 URDF와 같은 범위를 쓰므로 지금은 좁혀지는 관절이 없음(`urdf/core_joint_limits.json`이 비어 있음). `v0.12.0` 이전 코어의 로봇은 `torso_5` ±135°, `left_arm_6`·`right_arm_6` ±155°, `head_0`·`head_1` ±90°까지만 허용 |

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
URDF와 대조합니다. 이 결합 USD의 그리퍼에는 충돌체가 없고(URDF도 같음) 손가락이 잠겨 있어 하중으로만 씁니다.

파지에는 `rby1_{a,m}_gripper_actuated.usd`를 씁니다(기어 조립 태스크, `RBY1_A_GRIPPER_ACTUATED_CFG`). 오른손 손가락 두 개를 직동
드라이브로 구동하고, 손바닥·손가락 패드·`link_right_arm_6` 플랜지·`link_right_arm_5` 하우징에 박스 충돌체를 더한 변형입니다
(`PROVENANCE.md`). 왼손 그리퍼는 잠근 채이고, 두 손가락의 기구적 연동은 모델에 없습니다(같은 명령을 각각 받음).

**알아둘 점**

- rby1-sim-isaac에는 라이선스 파일이 없습니다. 이 저장소를 외부에 공개하기 전에 USD 재배포 가능 여부를 확인하세요.
- 관절 토크·속도 한계는 USD가 아니라 `rby1.py`에 있습니다(근거는 파일 상단 docstring). 토크 한계는 공개된 RB-Y1
  시뮬레이터(rby1-sim-isaac 4bb8828)의 v1.2 USD 드라이브 한계와 같고, arm_6만 코어의 옛 토크 상수 단위로 적혀 있습니다.
  기준 URDF의 effort는 감속기 순간 정격이라 시뮬레이션 한계로 쓰지 않습니다. 속도 한계는 기준 URDF의 값과 같습니다(머리는 반올림 차이).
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

> 위 항목은 벤더 값에서 시작한 처음 설정입니다. 지금 `rby1.py`의 토르소·팔 값(`HIGH_PD` 강성, 회전자 관성, 마찰, 토크 한계)은
> 공개된 rby1-sim-isaac 4bb8828의 값과 같습니다(arm_6은 옛 단위). 기본 강성은 위 명령 강성에 대한 로봇 제어기의 실효 강성이고, 감쇠는
> Isaac Lab에서 맞춘 값입니다. 이 둘은 시뮬레이터에도 URDF에도 없습니다(`HIGH_PD`의 arm_4–5 감쇠 11.2만 시뮬레이터와 같음).
> 값의 출처는 `rby1.py` 상단 docstring에 있고, 댄스가 따로 쓰는 값은 `src/rby1_lab/assets/rby1_drive_data.py`에 있습니다.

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

## 기어 조립

`Rby1Lab-GearAssembly-RBY1-A`는 Isaac Lab의 기어 조립 예제(`IsaacContrib-Deploy-GearAssembly-UR10e-2F140-ROS-Inference`)를 RB-Y1 Model A의
오른팔로 옮긴 학습 환경입니다. 오른손 그리퍼가 쥔 기어를 받침의 축에 끼웁니다. 오른팔 7관절과 손가락 2개만 움직이고 나머지 관절은
고정 조인트로 잠급니다. 정책은 30 Hz로 관절 목표의 변화량(0.025 rad × 행동)을 내고, 오른팔은 실기의 관절 임피던스 제어기 모델로 구동합니다.
지금 코드의 값, 결과, 미결 사항은 [docs/gear_assembly_implementation.md](docs/gear_assembly_implementation.md)의 '현재 설정' 절에 있습니다.

```bash
# 학습. 옵션을 빼면 1024 환경 × 1500 iteration. 아래는 본 학습 2차의 설정(256 환경 × 500 iteration)
OMNI_KIT_ACCEPT_EULA=YES uv run --extra isaacsim isaaclab train --task Rby1Lab-GearAssembly-RBY1-A \
    --num_envs 256 --max_iterations 500 --seed 42 --run_name <이름>

# 평가: 삽입 성공률, 끝난 이유, 관절 한계 여유, 토크 비율 (기본 256 환경 × 2 에피소드)
OMNI_KIT_ACCEPT_EULA=YES uv run --extra isaacsim python scripts/evaluate_gear.py \
    --task Rby1Lab-GearAssembly-RBY1-A --checkpoint <model.pt> [--no_noise] [--out <결과.json>]

# 정책 없이 파지 점검: 리셋 IK 잔차, 정지 → 들기 → 원운동 중 이탈
OMNI_KIT_ACCEPT_EULA=YES uv run --extra isaacsim python scripts/check_gear_grasp.py --num_envs 128
```

- **상태 (시뮬레이션 검증):** 가장 최근 학습(2026-10-25, `model_499`)의 삽입 성공은 시드 42에서 27.3 %(작은/중간/큰 기어 0.6 / 14.5 / 69.5 %),
  시드 2에서 13.1 %입니다. 아직 쓸 수 있는 정책이 아니며, 다음 시도는 문서의 '미결 사항'에 있습니다.
- **실제 로봇 검증: 미실행.** 기어 조립 정책도, Isaac ROS 추론 노드도 실제 로봇에서 실행한 적이 없습니다.
- **체크포인트:** 저장소에 기어 조립 체크포인트는 없습니다(`logs/`는 git에 넣지 않음). 평가하려면 먼저 학습합니다.
- **네트워크:** 기어 3종, 받침, 바닥의 USD는 저장소에 없고 실행할 때 Isaac Sim 에셋 서버에서 읽습니다([네트워크가 필요한 것](#네트워크가-필요한-것)).
- `--headless` 옵션은 없습니다. 창 없이 도는 것이 기본이고 `--viz kit`이 창을 엽니다.

## 댄스

`Rby1Lab-Dance-RBY1-M`은 Model M(그리퍼 장착)이 사람의 춤에서 만든 기준 모션을 따라 추는 태스크입니다. 토르소·양팔·머리 관절과
베이스를 함께 움직이고, 정책은 기준 모션에 더할 보정만 배웁니다(행동이 0이면 기준 모션 재생).

| 문서 | 내용 |
|---|---|
| [docs/dance_pipeline.md](docs/dance_pipeline.md) | 단계와 명령, 설계, **현재 상태**(기본값, 기준 모션 판정, Isaac·실기 결과, 알려진 문제, 남은 결정) |
| [tools/dance/gemx/README.md](tools/dance/gemx/README.md) | 영상 → 키포인트 (GEM-X 설치와 실행) |
| [docs/mdp.md](docs/mdp.md) | 관측, 행동, 보상 |
| [deploy/RUNBOOK.md](deploy/RUNBOOK.md)의 "댄스" 절 | 실기 절차와 정지 조건, 음악에 맞춰 한 대나 여러 대를 함께 시작하는 쇼("쇼: 음악과 함께 시작") |
| [docs/history/dance_log.md](docs/history/dance_log.md) | 날짜별 개발 기록 |

지금 기준은 모션 `upload_63-77_crisp_v8_heading.npz`와 그 정책 번들 `deploy/bundles/dance_upload_63-77_crisp_v17`입니다.
Isaac 평가를 통과했고(시뮬레이션 검증), 로봇 1.30(Model M)에서 1배속 5회를 완주했습니다(실제 로봇 검증, 2026-12-11, 속도 정지선을
2.0으로 완화한 소유자 실행). 고객 절차의 범위와 알려진 문제는 위 문서에 있습니다.

### 빠른 시작

저장소에 든 키포인트에서 시작해 번들 리허설까지 가는 순서입니다. 1–2와 7은 시뮬레이터 없이 돕니다.

```bash
# 1. 리타게팅: 댄서 키포인트 → 기준 모션 (IK → 토크 성형 → 베이스 ZMP 성형 → 실현성 판정). 약 30초
uv run --extra isaacsim python tools/dance/retarget_dance.py \
    --keypoints tools/dance/gemx/keypoints/upload_T_F-B7fyTlc_63-75.npz \
    --output src/rby1_lab/assets/data/motions/my_dance.npz \
    --hip-roll-cost 20 --chest-roll-source pelvis --chest-roll-cost 5 --chest-roll-gain -2.0 \
    --arm-frame heading --max-twist 1.57 --support-shaping

# 2. 기준 모션 확인: 판정 다시 보기, 링크 간격
uv run --extra isaacsim python tools/dance/motion_feasibility.py src/rby1_lab/assets/data/motions/my_dance.npz
(cd deploy && uv run python tools/check_motion_clearance.py ../src/rby1_lab/assets/data/motions/my_dance.npz)

# 3. 정책 없이 기준 모션을 재생해 평가 (모션은 절대 경로)
uv run --extra isaacsim python scripts/evaluate_dance.py --policy zero \
    env.commands.motion.motion_file=$PWD/src/rby1_lab/assets/data/motions/my_dance.npz

# 4. 학습 (v17은 1000회. RTX 5090에서 두 개를 함께 돌려 약 4시간)
uv run --extra isaacsim isaaclab train --task Rby1Lab-Dance-RBY1-M agent.run_name=my_dance \
    env.commands.motion.motion_file=$PWD/src/rby1_lab/assets/data/motions/my_dance.npz

# 5. 평가 (체크포인트가 학습한 모션과 설정으로)
uv run --extra isaacsim python scripts/evaluate_dance.py --checkpoint <model.pt>

# 6. 실기 번들 내보내기 → deploy/bundles/
uv run --extra isaacsim python scripts/export_dance_policy.py --checkpoint <model.pt>

# 7. 로봇 없이 번들 리허설 (런타임 세션을 가짜 로봇으로 실행)
(cd deploy && uv run python tools/fake_rehearsal.py bundles/dance_upload_63-77_crisp_v17)

# 8. 실기: deploy/RUNBOOK.md의 "댄스" 절을 단계대로 (deploy/run_dance.py)
```

1의 인자는 지금 기준 모션(crisp_v8_heading)의 것입니다. 새 영상은 [tools/dance/gemx/README.md](tools/dance/gemx/README.md)로 키포인트를
먼저 만듭니다. 학습 없이 실기 절차만 확인하려면 7–8에 저장소의 번들을 그대로 씁니다.

### 알아둘 점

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
- **베이스 ZMP 성형은 기본이 꺼짐입니다.** `--support-shaping`을 주면 리타게터가 마지막에 베이스 경로를 옮겨 기준 모션의 ZMP 여유
  5 cm를 맞춥니다. 이미 만든 모션에는 `tools/dance/support_shaping.py <모션> <출력>`을 씁니다([docs/dance_pipeline.md](docs/dance_pipeline.md)의
  "베이스 ZMP 성형").
- **팔 관절 arm_3의 명령 가속은 60 rad/s²입니다**(나머지 팔과 머리 80, 토르소 20). 리타게터, 학습 환경, 번들 계약이 같은 표
  (`rby1_drive_data.ACCELERATION_LIMIT`)를 씁니다. 그 전의 정책(v15)을 평가·내보내려면
  `--allow-config-mismatch actions.joints.acceleration_limit`이 필요합니다.
- `tools/dance/render_motion.py`는 rby1-sdk 저장소의 MuJoCo 모델(`models/rby1m/mujoco/`)을 씁니다. 모델은 rby1-sdk 휠에 없으므로
  [rby1-sdk](https://github.com/RainbowRobotics/rby1-sdk)를 받아 `RBY1_SDK_DIR=<rby1-sdk 경로>`로 알려 주거나 `--model`로 파일을
  지정하세요. 모션에 기록된 하드웨어 버전(v1.2, v1.3)의 모델을 고릅니다.
- 실기에서는 `deploy/run_dance.py`가 정책 번들이나 재생 번들(`deploy/tools/make_playback_bundle.py`)을 단계별로 실행합니다.
- **음악에 맞춰 시작하려면 쇼 프로그램을 씁니다.** 로봇마다 UPC에서 `deploy/show_agent.py`를 띄우고(그 로봇의 `run_dance.py` 옵션을
  명령줄에 고정하고 `yes`를 입력), 운영 PC에서 `deploy/show_console.py`를 실행해 웹 페이지에서 점검 → 준비 → Arm → GO를 누릅니다.
  운영 PC가 음악을 재생하고, 한 대나 여러 대(v1.2와 v1.3 혼합 가능)가 같은 시각에 시작합니다. 운영 PC는 Python만 있으면 됩니다
  (표준 라이브러리만 사용). 프리셋 예제는 `deploy/shows/`에, 절차·안전 규칙·음향 지연 보정·프로토콜은 RUNBOOK의 "쇼: 음악과 함께
  시작"에 있습니다. 프리셋의 로봇 이름은 그 로봇 에이전트의 `--name`과 같아야 하고(다르면 그 로봇은 정지를 포함한 모든 요청을 거부),
  콘솔과 모든 에이전트는 같은 버전의 쇼 프로그램이어야 합니다(프로토콜 버전이 다르면 그 로봇은 명령을 받지 않고 카드에 그렇다고
  나옴. 정지는 버전이 달라도 따름). 쇼 네트워크는 로봇 전용 유선망으로 둡니다.
  가짜 로봇과 헤드리스 브라우저에서만 확인했고(시뮬레이션 검증), 실제 로봇·실제 스피커에서는 실행하지 않았습니다(미실행, 2026-12-29).
  페이지의 전체 정지는 비상정지가 아닙니다.

### Model M v1.3

`Rby1Lab-Dance-RBY1-M-v1.3`은 같은 태스크를 Model M v1.3 로봇으로 돌립니다. v1.3은 손목이 다릅니다(전완 +53.5 mm, `*_arm_5` ±50°,
`*_arm_6`이 x축 ±90°, 그리퍼 내장). 모션과 번들은 하드웨어 버전마다 따로 만듭니다.

```bash
V13_URDF=$PWD/src/rby1_lab/assets/data/robots/rby1/urdf/rby1_m_v1.3.urdf

# 리타게팅: 빠른 시작 1의 명령에 --urdf 를 더합니다. 관절 범위, 구동기 표, 손 캡슐이 v1.3 것이 되고 모션에 버전이 기록됩니다
uv run --extra isaacsim python tools/dance/retarget_dance.py --urdf $V13_URDF \
    --keypoints tools/dance/gemx/keypoints/upload_T_F-B7fyTlc_63-75.npz \
    --output src/rby1_lab/assets/data/motions/my_dance_m_v1.3.npz \
    --hip-roll-cost 20 --chest-roll-source pelvis --chest-roll-cost 5 --chest-roll-gain -2.0 \
    --arm-frame heading --max-twist 1.57 --support-shaping

# 학습, 평가, 내보내기: 태스크 이름만 다릅니다 (기록은 logs/rsl_rl/dance_rby1_m_v1.3/)
uv run --extra isaacsim isaaclab train --task Rby1Lab-Dance-RBY1-M-v1.3 agent.run_name=my_dance \
    env.commands.motion.motion_file=$PWD/src/rby1_lab/assets/data/motions/my_dance_m_v1.3.npz
uv run --extra isaacsim python scripts/evaluate_dance.py --task Rby1Lab-Dance-RBY1-M-v1.3 --checkpoint <model.pt>
uv run --extra isaacsim python scripts/export_dance_policy.py --task Rby1Lab-Dance-RBY1-M-v1.3 --checkpoint <model.pt>
```

- 태스크는 다른 버전용 모션을 받지 않고(버전 기록이 없는 기존 모션은 v1.2), 번들은 만든 버전의 로봇에서만 실행됩니다
  ([deploy/RUNBOOK.md](deploy/RUNBOOK.md)의 "하드웨어 버전 검사").
- **v1.3의 손목 구동기 값은 임시 값입니다.** v1.3 로봇에서 식별한 값이 없어 `*_arm_4`–`*_arm_6`에 v1.2 `*_arm_4`·`*_arm_5`의 값을
  씁니다. v1.3 결과는 시뮬레이션에서만 확인했고(시뮬레이션 검증), v1.3 로봇에서는 실행하지 않았습니다(미실행). 범위와 한계는
  [docs/dance_pipeline.md](docs/dance_pipeline.md)의 "Model M v1.3"에 있습니다.

## 실기 적용

`Rby1Lab-Deploy-Reach-RBY1-M`은 Model M(그리퍼 장착)의 오른팔 Reach 정책을 실제 로봇에 올리기 위한 태스크입니다.
rby1-sdk의 **관절 위치 명령 스트림**으로 구동하는 것을 전제로 시뮬레이션을 실기 제어기에 맞췄습니다.
실기 쪽 런타임과 단계별 절차는 [`deploy/`](deploy/)와 [`deploy/RUNBOOK.md`](deploy/RUNBOOK.md)에 있습니다.

> 2026-10-13에 실기(Model A v1.2)에서 실행했습니다. 학습 범위 전체를 쓰는 목표 20개 시퀀스를 두 번 완주했고,
> 목표별 오차가 시뮬레이션과 같았습니다([실기 결과](#실기-결과)). 벤더 MuJoCo 시뮬레이터, 로봇 UPC(Jetson Orin),
> Model M 실기에서는 아직 실행하지 않았습니다.
>
> 이 실행은 이전 번들 기준입니다(`2026-10-13_12-43-57_release_model_999`, 커밋 `2766e52`에 있음). 현재 번들(위치 제어
> `deploy/bundles/2026-11-20_06-41-48_tcp_continue_model_1498`, 관절 임피던스 `deploy/bundles/impedance_finetune_wrist_limits_model_1298`)로는
> 실기에서 실행하지 않았습니다(미실행). 현재 상태는 [docs/reach_implementation.md](docs/reach_implementation.md#현재-상태-2026-12-14)에 있습니다.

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
이 표는 이전 번들 기준입니다. 1000회 학습한 정책이고, 번들 `2026-10-13_12-43-57_release_torso_frame_model_999`에 들어 있었습니다
(지금 트리에 없음, 커밋 `2766e52`에 있음). 현재 위치 제어 번들은 `deploy/bundles/2026-11-20_06-41-48_tcp_continue_model_1498`
(계약 버전 5, 명령 점은 그리퍼 핑거 끝 중점)이고, 이 번들의 평가 수치는 저장소 문서에서 확인하지 못했습니다.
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
# 학습 범위 전체를 쓰는 목표 20개 (저장소의 파일은 걸음 평균 43 cm, 49°)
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
  `docs/reach_deploy_sequence_full_rby1_m.mp4`(전체 범위, 4초 간격). 영상과 아래 그림은 2026-10-13에 이전 번들과 당시의 손목 기준
  시퀀스로 만든 것이라(이전 번들 기준), 지금 `deploy/targets/`의 핑거 끝 기준 시퀀스의 동작과 다릅니다.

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
uv run pytest           # 가짜 로봇으로 도는 테스트. 기본은 위치 제어 번들(2026-11-20_06-41-48_tcp_continue_model_1498)
RBY1_REACH_BUNDLE_MODE=impedance uv run pytest   # 임피던스 번들(impedance_finetune_wrist_limits_model_1298)로 한 번 더
```

### 임피던스 제어 경로 (`Rby1Lab-Deploy-Reach-RBY1-M-Impedance`)

실기의 관절 임피던스 제어기(`JointImpedanceControlCommand`)로 배포하기 위한 태스크입니다. 위치 배포 태스크와 관측·보상·명령은 같고,
제어기 모델만 다릅니다.

- 오른팔: `rby1_impedance_arm_actuators("right")`. 명령 강성 900/500/500/1000에 대한 로봇 제어기의 실효 강성을 쓰고,
  감쇠·마찰은 임피던스 스텝 응답이 재현되도록 맞췄습니다. 토르소·왼팔은 위치 서보.
- 참조 생성기: 로봇 제어기의 `TrapezoidalMotionGenerator`를 그대로 옮긴 `mdp/reference_generator.py`(관절 동기화 포함). 100 Hz로 보내는
  명령마다 4~14 ms 지연 뒤 재계획합니다. 위치모드와 달리 저역 필터가 없고, 생성된 속도를 속도 목표로 보내 D가 `D(v_ref - v)`로 작용합니다.
  로봇이 보고하는 참조를 잘 따라갑니다(관절별 근사식은 그렇지 않음).
- 중력: 로봇 중력은 끄고(제어기가 보상), 모델 오차 `-δ·g(q)`(δ ~ U(0, 0.15))와 마찰 대역만큼의 상수 토크(±쿨롱)를 에피소드마다 더합니다.
- 토크 한계: 70/70/70/40/15/15/20 N·m. 손목은 URDF 값(10/8)이 드라이버 포화가 아니고, 롤은 마찰만 4 N·m라 8에서 포화되어 올렸습니다.
  시뮬 effort는 한계에서 뱅크 최대 중력을 뺀 값입니다. 평가(`evaluate_reach.py`)는 관절별 |참조 − q|와 |토크|/한계 p99.9를 함께 출력합니다.
- 내보내기: 계약에 `control.mode = "impedance"`, `cutoff_frequency = null`, `impedance` 블록(명령 강성·감쇠비·토크 한계와 학습값)이
  들어갑니다. 런타임은 schema 2(위치), 3(손목 기준)과 5(명령 점 오프셋 포함)를 읽습니다. 4는 댄스 번들의 계약입니다.
- 런타임: 명령하는 팔만 임피던스 명령, 토르소·다른 팔은 위치 명령. 임피던스 모드에서는 상태의 `target_position`이 측정 위치이므로 명령
  피드백의 `set_position`을 참조로 기록·감시합니다(스트림 첫 피드백의 초기화 안 된 참조는 무시). 추종 오차 0.03 rad, 토크 한계 5스텝 포화에서
  멈추고, 멈출 때 위치 명령으로 팔을 고정합니다. 벤더 코어 경유 리허설에서 코어 참조가 학습 생성기와 0.0003 rad 이내로 일치했습니다
  (벤더 시뮬은 `RBY1_SERVO_PROFILE=no_delay`로 돌려야 손목 롤이 발진하지 않음).
- 번들: `deploy/bundles/impedance_finetune_wrist_limits_model_1298`(계약 버전 3, 명령 점은 손목 `link_right_arm_6` 원점, 2026-10-15).
  저장소의 유일한 임피던스 번들이고 시뮬레이션 검증만 했습니다. `deploy/targets/`의 핑거 끝 시퀀스와는 쓸 수 없습니다. `right_arm_6` 토크 한계
  20은 코어 `4cea75c` 전후로 뜻이 다릅니다([RUNBOOK](deploy/RUNBOOK.md#임피던스-번들-controlmode--impedance-계약-schema-3)).
- 기존 위치모드 정책을 이 환경에서 평가해도 위치 0.63 cm, 자세 2.45°로 거의 같습니다(정책이 목표만 보고 관절 목표를 내는 구조라 도착 자세가
  제어기에 무관). 남은 차이는 과도 응답과 정지 오차입니다.

```bash
uv run --extra isaacsim isaaclab train --rl_library rsl_rl --task Rby1Lab-Deploy-Reach-RBY1-M-Impedance
uv run --extra isaacsim python scripts/evaluate_reach.py --task Rby1Lab-Deploy-Reach-RBY1-M-Impedance --checkpoint <model.pt>
uv run --extra isaacsim python scripts/export_policy.py --task Rby1Lab-Deploy-Reach-RBY1-M-Impedance --checkpoint <model.pt>
cd deploy && uv run pytest && RBY1_REACH_BUNDLE_MODE=impedance uv run pytest   # 두 제어 모드의 번들로 런타임 테스트
```

### 실기 결과

2026-10-13, Model A v1.2. 개발 PC에서 LAN으로 로봇에 붙여 실행했고, 토르소와 왼팔은 학습 때와 같은 0 rad 자세입니다.
전체 범위 시퀀스(목표 20개, 4초 간격)를 두 번 완주한 결과입니다. 기록은 `deploy/runs/20261013_164012_control`,
`deploy/runs/20261013_164607_control`에 있습니다(내부 기록, 저장소에 없음).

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
- 이 결과는 이전 번들 기준입니다: 정책이 목표를 `base` 기준으로 보던 `2026-10-13_12-43-57_release_model_999`(커밋 `2766e52`에 있음).
  같은 정책의 토르소 기준 번들 `2026-10-13_12-43-57_release_torso_frame_model_999`(커밋 `2766e52`에 있음)는 가짜 로봇에서 같은 시퀀스의
  목표별 오차가 이 기록과 0.01 cm, 0.02° 이내로 같았고, 실기에서는 읽기 전용과 드라이런까지만 확인했습니다. 현재 위치 제어 번들
  (`2026-11-20_06-41-48_tcp_continue_model_1498`)로는 실기에서 실행하지 않았습니다(미실행).

## 테스트

```bash
# 시뮬레이터 없이 도는 기본 테스트 (등록, 설정 로드, 에셋 불변식, 댄스 도구, 문서와 코드 대조)
uv run --extra isaacsim python -m pytest

# 리타게팅·토크 성형·ZMP 성형을 끝까지 돌리는 느린 테스트 (골든 모션 비교 포함, 시뮬레이터 없음, 약 3분)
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
cd deploy && uv run pytest                                   # 위치 제어 Reach 번들 + 댄스 + 쇼
cd deploy && RBY1_REACH_BUNDLE_MODE=impedance uv run pytest    # 임피던스 Reach 번들로 한 번 더
```

검사 대상 Reach 번들은 `bundles/`에서 계약의 `created`가 가장 늦은 것입니다(`RBY1_REACH_BUNDLE`로 지정 가능). 임피던스 모드에서는
위치 제어기 전용 테스트 7개가 건너뛰어집니다.

쇼 테스트(`tests/test_show_*.py`)는 로봇 없이 루프백(`127.0.0.1`의 빈 포트)에서만 돕니다. `tests/test_show_e2e.py`와
`tests/test_show_agent.py`는 실제 에이전트 프로세스를 가짜 로봇에 붙여 띄우며 Linux가 필요합니다. `tests/test_show_e2e.py`는
콘솔과 에이전트 사이에 요청을 붙잡거나 바꾸는 중간 기기도 세워, 늦게 넘겨진 준비, 다른 로봇에 보낸 요청, 바꿔치기한 시계 응답,
닿지 않는 정지를 확인합니다. `tests/test_show_ui.py`의 페이지 테스트는 Firefox와 geckodriver가 있으면 헤드리스로 돌고, 없으면
건너뜁니다(snap으로 설치한 Firefox는 `/tmp`를 쓰지 못하므로 임시 프로필을 홈 디렉터리에 만들었다가 지움. 위치는
`RBY1_WEBDRIVER_TMPDIR`로 바꿈). 그 가운데 음악을 쓰는 테스트는 Firefox가 소리 출력을 시작하지 못하는 PC(GitHub의 CI 러너가
그랬음)에서도 사유를 적고 건너뜁니다. `RBY1_WEBDRIVER_LOG`에 디렉터리를 주면 브라우저를 띄울 때마다 geckodriver의 로그가 그
디렉터리에 파일 하나씩 남습니다(브라우저가 응답하지 않게 된 테스트를 볼 때 씀).

GitHub Actions(`.github/workflows/ci.yml`)가 푸시마다 pre-commit 검사와 위 런타임 테스트 두 가지를 Python 3.10과 3.12에서
실행합니다. 쇼 테스트는 Reach 번들을 읽지 않으므로 CI의 임피던스 실행에서는 뺍니다(`--ignore-glob='tests/test_show_*.py'`. 개발 PC에서도
같은 옵션으로 두 번째 실행을 줄일 수 있음). Isaac Lab이 필요한 랩 테스트는 거기서 돌지 않으므로 개발 PC에서 실행합니다.

## 미결 사항

코드와 학습된 정책이 서로 묶여 있어 이번 정리에서 값을 바꾸지 않은 것들입니다. 각 항목은 소유자 결정이 필요합니다.

| 항목 | 지금 상태 | 영향 | 근거 |
|---|---|---|---|
| Reach·기어 조립의 구동기 값(effort, armature, 임피던스) | 측정 질량 URDF(2026-11-27) 전의 질량과 이전 arm_6 토크 상수 단위로 정한 값 | 지금 번들과 체크포인트가 이 값으로 학습됨. 바꾸면 재학습·재평가 | [docs/urdf_update_plan.md](docs/urdf_update_plan.md), [docs/dance_pipeline.md](docs/dance_pipeline.md) '남은 소유자 결정' 3 |
| 로봇 설정의 팔 토크 한계 (arm_0–2 136.5, arm_3 78, arm_6 44 N·m) | 공개된 rby1-sim-isaac 4bb8828의 USD 드라이브 한계와 같음(arm_6은 옛 단위, 실제 21.8 N·m). 감속기 순간 정격(110/54/31 N·m)보다 높음 | 시뮬레이션이 실기 감속기가 허용하는 것보다 큰 토크를 냄 | `src/rby1_lab/assets/robots/rby1.py` 설명문, '남은 소유자 결정' 2 |
| 로봇 설정의 몸통·손목·머리 토크 한계 (torso_0–2 841, torso_3–5 369, arm_4–5 70, 머리 70 N·m) | 벤더 USD 값 유지. rby1-sdk `v0.10.2` URDF의 effort(647 / 232.3 / 31 / 31 N·m, 감속기 순간 정격과 펌웨어 전류 한계 토크 중 작은 값)보다 높음. 댄스 설정(`DANCE_EFFORT_LIMIT`)은 펌웨어 전류 한계 기준이라 arm_0–2 133, arm_3 79 N·m로 URDF의 110 / 54보다 높음 | 시뮬레이션의 토크 클립이 URDF effort와 다름. 어느 값을 따를지(URDF effort 또는 펌웨어 전류 한계 토크) 결정 필요. 바꾸면 재학습·재평가 | `src/rby1_lab/assets/robots/rby1.py`, `src/rby1_lab/assets/rby1_drive_data.py` |
| 로봇의 코어 버전 | USD와 도구가 코어 `v0.12.0`(rby1-sdk `v0.10.2`)의 범위를 씀: `torso_5`·`left_arm_6`·`right_arm_6`·`head_0` ±170°, `head_1` ±120°. 각 로봇의 코어 버전은 확인하지 않았음 | `v0.12.0` 이전 코어의 로봇은 `torso_5` ±135°, `left_arm_6`·`right_arm_6` ±155°, `head_0`·`head_1` ±90°를 넘는 목표를 거부함. 넓어진 범위를 쓰는 새 모션은 대상 로봇의 코어 버전 확인 필요 | `tools/assets/build_rby1_usd.py`의 `CORE_URDF_COMMIT`, [docs/dance_pipeline.md](docs/dance_pipeline.md) '남은 한계' 8 |
| `link_left_arm_5`·`link_right_arm_5` 충돌 캡슐 | USD의 캡슐 길이 66 mm(벤더 USD의 축 방향 0.3배 스케일을 높이에 반영한 값). URDF는 221 mm | PhysX 접촉에서 손목 링크가 로봇 제어기의 충돌 모델보다 짧음. 댄스 자체 충돌과 포즈 뱅크는 URDF 캡슐을 쓰므로 해당 없음 | '로봇 에셋' 표의 '손목 충돌 캡슐', `tools/assets/build_rby1_usd.py` |
| 도달 가능 포즈 뱅크 `reach_bank_m_right.npz` | 이전 URDF 사본으로 생성(`urdf_sha256`이 지금 URDF와 다름) | 관절 범위가 바뀐 곳에서 뱅크와 지금 모델이 어긋날 수 있음. 다시 만들면 재학습 | `tools/workspace/build_reach_bank.py` |
| 기어 조립의 파지 기준 | `relative_anchor="measured"` 사용 중, 결정 미완 | 삽입 성공률과 실기 이식 | [docs/gear_assembly_implementation.md](docs/gear_assembly_implementation.md) |
| Reach 실기 | Model A 로봇에서만 실행. Model M 실기와 지금 위치 제어 번들의 실기는 미실행 | 실제 로봇 검증 범위 | [deploy/RUNBOOK.md](deploy/RUNBOOK.md) '검증 범위' |
| 댄스의 다음 기준 모션과 v18 | 시작 도입 구간, ZMP 성형 기본 전환, arm_3 속도 여유, 실측 피크 계수 | 1배속을 기본 속도 정지선에서 완주하려면 필요할 것으로 봄 | [docs/dance_pipeline.md](docs/dance_pipeline.md) '알려진 문제' 9–11, '남은 소유자 결정' 1 |
| 기본 학습 모션 `test_groove_stance.npz` | torso_2가 명령 가속 한계를 넘음(23.6 > 20 rad/s²) | 학습 시작 때 경고. xfail 테스트 1건 | `tests/test_dance_constants.py` |

문서가 인용하는 `logs/`, `deploy/runs/`, `~/` 아래 경로는 개발 PC의 내부 기록이며 저장소에 없습니다.

## 후속 과제

- 실기 적용의 남은 단계: 로봇 UPC(Jetson Orin)에서의 실행과 벤치마크, 벤더 MuJoCo 시뮬레이터 예행, Model M 실기 (`deploy/RUNBOOK.md`)
- 실기 관절 속도가 명령 제한 0.5 rad/s를 넘어 0.63 rad/s까지 나오는 원인 확인
- 제어하지 않는 관절을 준비 자세에 두기: 지금은 0 rad이고 번들과 실기 실행이 여기에 맞춰져 있어, 바꾸면 뱅크를 다시 만들고 다시 학습해야 함
- 그리퍼: 오른손은 구동 변형이 있음(기어 조립). 남은 것은 손가락 연동, 왼손 구동, 자체 충돌 필터 쌍(URDF의 `coltype`/`colaffinity`를 USD에 반영)
- 양팔·토르소를 쓰는 Reach류 실기 적용, 부유 루트로 바퀴를 시뮬레이션하는 이동 베이스 태스크
  (댄스는 토르소·양팔·머리를 쓰고 베이스를 평면 관절로 시뮬레이션합니다. [댄스](#댄스) 참고)
