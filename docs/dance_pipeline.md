# RB-Y1 댄스 파이프라인: 영상 → GEM-X → 리타게팅 → RL 추종 → 실기

목표는 RB-Y1 Model M v1.2(메카넘 베이스, 그리퍼 장착)가 홍보 영상용으로 안무를 추는 것입니다. 베이스는 댄서의
무대 동선을 따라갑니다. 지금 코드와 배포물의 사실은 '단계와 명령'·'설계 요약'과 '현재 상태' 절에만 적고, 기본값·측정 수치·배포물은
'현재 상태'에 모읍니다. 2026-11-03부터의 날짜별 기록(당시 값)은 [history/dance_log.md](history/dance_log.md)로 옮겼습니다.

## 라이선스 규칙 (상업용)

| 사용 | 금지 |
|---|---|
| NVIDIA GEM-X 코드(Apache 2.0)와 가중치(NVIDIA Open Model License, 상업 사용 명시) | SMPL, SMPL-X, MANO 모델 파일 (MPI 비상업 라이선스) |
| SOMA-X 자산 v0.3.3 (Apache 2.0) | GVHMR (비상업) |
| YOLOX HumanArt onnx (OpenMMLab), GEM-X 번들의 ViTPose | ViPE (UniDepth·UniK3D가 CC BY-NC), EgoHand-v1(승인제) |

GEM-X 단계는 `tools/dance/gemx/`에 있습니다(설치 `setup_gemx.sh`, 안내 `README.md`). 가중치와 자산은 저장소에 넣지 않고 설치할 때 받습니다. 음원과 안무의 사용 허락은 별도로 받아야 합니다.

## 촬영 규격

- 삼각대 고정, 정면 전신, 한 명, 단색 배경, 밝은 조명, 1080p.
- 음악을 틀고 촬영하고, 시작에 박수를 한 번 칩니다(음악 동기 기준).
- 바닥에 1 m 격자를 테이프로 표시합니다(단안 추정의 이동 거리 확인용).
- GEM-X는 한 번에 60초까지 처리합니다. 긴 곡은 구간으로 나눕니다.

## 단계와 명령

| 단계 | 명령 | 결과 |
|---|---|---|
| 1. 모션 추정 | `tools/dance/gemx/run_gemx.sh <영상> outputs/<clip>` (`gem-infer motion-video --task body --camera-mode static --postprocess`) | `motion.pt` (SOMA 파라미터, 30 fps) |
| 2. 키포인트 | `cd tools/dance/gemx && WARP_CACHE_PATH=.warp_cache .venv/bin/python export_keypoints.py --input outputs/<clip>/motion.pt --output keypoints/<clip>.npz` | 77관절 위치, Z-up |
| 3. 리타게팅 | `uv run --extra isaacsim python tools/dance/retarget_dance.py --keypoints ... --output src/rby1_lab/assets/data/motions/<clip>.npz` | 100 Hz 모션(IK 뒤 토크 성형 포함, '토크 한계 두 가지' 참고) + 실현성 판정(`feasibility.verdict`). 판정 실패·경고는 출력만 하고 종료 코드는 `--strict`일 때만 1 |
| 3b. 실현성 확인 | `.venv/bin/python tools/dance/motion_feasibility.py src/rby1_lab/assets/data/motions/<clip>.npz` | 기존 모션 파일을 지금 표로 다시 판정(파일은 안 바꿈). 종료 코드 0 = 통과(경고 허용), 1 = 실패(`--strict`면 경고도), 2 = 검사 불가. `--json`은 판정 전체 |
| 3c. 베이스 ZMP 성형 | `.venv/bin/python tools/dance/support_shaping.py <모션.npz> <출력.npz>` (또는 3에 `--support-shaping`) | 관절은 그대로, 베이스 경로만 옮겨 ZMP 여유 5 cm를 맞춘 모션('베이스 ZMP 성형'). 못 맞추면 `warning [support_shaping]` |
| 4. 충돌 확인 | `cd deploy && .venv/bin/python tools/check_motion_clearance.py ../src/rby1_lab/assets/data/motions/<clip>.npz` | 기준 모션의 최소 링크 거리(저장소 URDF 기준, 로봇에 올린 모델 아님). 종료 코드 0 = 모션 `--min-distance` − 2 mm(하한 3.8 cm) 이상, 1 = 미달, 2 = 검사 불가. 번들 디렉터리도 받음 |
| 5. 재생 번들 | `python3 tools/make_playback_bundle.py --motion ... --output bundles/<name>` | 정책 없는 번들. 저장소 안에서 실행하면 모션 판정 한 줄(`feasibility:`)을 출력. `--control-from <정책 번들>`은 그 정책의 제어 블록을 씀(RUNBOOK "재생 번들 만들기") |
| 6. 재생 평가 | `uv run --extra isaacsim python scripts/evaluate_dance.py --policy zero env.commands.motion.motion_file=<npz>` | 추종·토크·균형 지표 |
| 7. 학습 | `uv run --extra isaacsim isaaclab train --task Rby1Lab-Dance-RBY1-M agent.run_name=<name> env.commands.motion.motion_file=<npz>` | 체크포인트 |
| 8. 평가 | `uv run --extra isaacsim python scripts/evaluate_dance.py --checkpoint <model.pt>` | 재생 대비 개선 확인. 체크포인트가 학습한 모션(run의 `params/env.yaml`)으로 평가합니다. `env.commands.motion.motion_file=<npz>`로 모션을 지정하면 학습 모션과 내용(sha256)이 같아야 합니다. 제어·액션 설정, 기본 관절 자세, 관측 항 이름이 학습과 다르면 키를 나열하고 멈추며, `--allow-config-mismatch KEY,...`(또는 `all`)를 주면 그대로 평가합니다. 시뮬레이션(구동기, USD, 물리)과 관측 파라미터 차이는 출력하고 리포트의 `training` 블록에 남깁니다 |
| 9. 내보내기 | `uv run --extra isaacsim python scripts/export_dance_policy.py --checkpoint <model.pt>` | 계약 schema 4 번들, 패리티 검사. 8과 같은 학습 설정 검사를 하고 학습한 모션을 번들에 넣습니다. 평가 리포트와 번들은 `checkpoint_sha256`, `motion_sha256`(= 계약의 `sha256["motion.npz"]`), `assets.usd_sha256`이 모두 같을 때 같은 체크포인트·모션·로봇 자산입니다 |
| 9b. 가짜 로봇 리허설 | `cd deploy && .venv/bin/python tools/fake_rehearsal.py bundles/<name>` | 로봇 없이 번들을 런타임 세션으로 실행(드라이런, 제어, 재생). 종료 코드 0 = 모두 완주 |
| 10. 실기 | `deploy/run_dance.py` (RUNBOOK "댄스" 절) | 실행 기록 |

Model M v1.3 로봇용은 3에 `--urdf src/rby1_lab/assets/data/robots/rby1/urdf/rby1_m_v1.3.urdf`를, 6–9에
`--task Rby1Lab-Dance-RBY1-M-v1.3`을 준다. 3b·3c·4·5·9b는 모션이나 번들에 적힌 하드웨어 버전을 따른다('Model M v1.3').

## 설계 요약

- **베이스는 가상 평면 관절로 시뮬레이션합니다.** `rby1_m_planar.usd`는 그리퍼 자산을 참조하는 얇은 레이어입니다.
  바퀴·롤러 관절을 고정하고 충돌체를 끈 뒤, 고정 루트 `base_root`와 `base` 사이에 `base_x`·`base_y`(직동)와
  `base_yaw`(회전)를 둡니다. 실기 베이스 명령이 SE(2) 속도이므로 `Se2VelocityAction`이 코어의 SE(2) 램프를 모사해
  이 관절들에 속도 목표를 줍니다. 고정 루트라서 `root_*` 데이터는 움직이지 않습니다. 베이스 상태는 평면 관절에서 읽습니다.
- **상체 22관절은 기존 제어기 모사 액션을 씁니다.** 정확 생성기, 명령 지연, 필터를 그대로 쓰고, 한계를 관절별로
  줄 수 있게 확장했습니다. 목표는 참조 모션에 정책의 보정을 더한 값입니다. 행동 0이 곧 재생입니다.
- **정책은 측정 관절 상태를 보지 않습니다.** 위상, 앞으로 0~0.5초의 참조, 베이스 자세 오차와 속도(실기에서는 오도메트리)만
  봅니다. 비평가에는 관절 상태를 줍니다.
- **런타임은 몸·머리·모빌리티를 한 명령으로 보냅니다.** 스트림의 구성 요소는 첫 명령이 정하고, 모빌리티는 0.3초 hold
  후 멈추므로 매 틱 다시 보냅니다. 시작 때 오도메트리를 초기화합니다.

## 현재 상태 (2026-12-14 코드 기준)

지금 기본값·측정 수치·배포물은 이 절에 모으고, 지금 동작은 위 '단계와 명령'·'설계 요약'에도 적는다. `<!-- … -->` 표식 사이의
표는 `tests/test_docs.py`가 코드와 대조하고, 그 밖의 수치는 출처와 날짜를 단다. 날짜별 당시 값은 [개발 기록](history/dance_log.md)에 있다.
관측·행동·보상·종료는 [docs/mdp.md](mdp.md), 실기 절차·정지 코드·실행 기록은 [deploy/RUNBOOK.md](../deploy/RUNBOOK.md)의 '댄스' 절에 있다.

### 배포물과 기록

저장소에는 지금 쓰는 것과 테스트가 읽는 것만 있다. 2026-12-14에 그 전의 번들 21개와 모션 11개를 트리에서 뺐고, 커밋 `2766e52`에
남아 있다(`git checkout 2766e52 -- deploy/bundles/<이름>`으로 꺼낸다).

- **기준 모션 `upload_63-77_crisp_v8_heading.npz`(2026-12-10):** `upload_63-77_crisp_v7_heading.npz`(2026-12-09)에 베이스 ZMP 성형을
  적용한 파일이다. 관절은 crisp_v7_heading과 같고 베이스 경로만 최대 3.83 cm 다르다. crisp_v7_heading은 측정 질량 URDF, 토크 성형,
  관절별 명령 가속 한계(arm_3 60 rad/s²), crisp_v6의 인자(`--arm-frame heading`, 가슴 roll 인자)로 만들었다. 판정 통과(아래 '기준 모션
  실현성'). 만드는 명령은 '베이스 ZMP 성형'에 있다.
- **정책 v17 model_999, 번들 `dance_upload_63-77_crisp_v17`(2026-12-11):** crisp_v8_heading으로 학습했다. 학습 설정은 2026-12-02 코드의
  것(측정 질량, 결정 간 차분 베이스 속도 관측)에 arm_3 명령 가속 60 rad/s²를 더한 것이다. Isaac 평가와 실기 결과는 '정책 v16·v17 결과'.
- **재생 번들 `dance_upload_63-77_crisp_v8_playback`:** 같은 모션, 정책 없음. 실기에서 실행하지 않았다.
- **이전 기준 모션 `upload_63-77_crisp_v6.npz`(2026-11-19):** 측정 질량 URDF 적용(2026-11-27) 전의 URDF로, 토크 제한·성형 없이 만든
  파일이다. 팔 목표는 지금의 `--arm-frame heading`, 관절 범위 여유는 절대 0.05 rad(`--range-margin-fraction 0`)에 해당한다. 지금 표로
  다시 판정하면 구동 한계를 넘는다(아래 '기준 모션 실현성'). 지금 기본값으로 리타게팅하면 다른 모션이 나온다(재현 인자는 개발 기록의
  '2026-12 검토 수정').
- **이전 정책 v15 model_900, 번들 `dance_upload_63-77_crisp_v15`:** crisp_v6로 학습했다. 학습 때는 이전 질량, 이전 춤 구동기(arm_6 44 N·m,
  머리 70 N·m), 순간 베이스 속도 관측이었다. 계약에 `base_velocity_source`가 없어 런타임은 결정 간 자세 차분을 넣는다(2026-11-24 실기와
  같은 입력).
- **이전 재생 번들 `dance_upload_63-77_crisp_v6_playback`:** crisp_v6, 정책 없음.
- 저장소의 춤 번들은 모두 계약에 `control.urdf_velocity_limit`가 있어 2026-11-19 이후의 런타임이 필요하다. 그 전 런타임은 이 키를 읽지 않아 팔의
  속도 정지선이 URDF 속도의 1.28배(명령 한계 / 0.9 × 1.15, 2026-11-19 절)로 풀린다. 토르소·머리는 명령 한계가 URDF의 0.9배라 1.15배
  그대로다.
- **실기 기록:**
  - 로봇 1.30(Model M), 2026-12-11, 2026-12-02 런타임: v17 제어 0.5배 1회와 1배 5회를 모두 완주했다(`--joint-speed-factor 2.0`, 소유자
    실행). 수치는 '정책 v16·v17 결과'.
  - 로봇 1.60(Model M), 2026-11-23·24, 2026-11-23 런타임: 재생 0.25–1배와 v15 0.7·1배. 1배 완주는 `--joint-speed-factor`를 1.4–2.0으로
    완화한 소유자 실행이다(기본 1.15에서는 `[joint_speed]`로 정지).
  - 배속별 결과와 고객 절차의 범위(재생 0.9배까지)는 RUNBOOK '검증 범위'에 있다.
- **아직 없는 것:** 시작 도입 구간, arm_3 속도 여유, 실측 피크 계수를 반영한 다음 기준 모션과 그 정책(v18, '남은 소유자 결정' 1).
  팔 목표를 가슴 기준(`--arm-frame chest`, 리타게터 기본)으로 한 모션의 정책은 Isaac ZMP 기준에 못 미쳐 저장소에 넣지 않았다.
- **기본 학습 모션** `dance_env_cfg.MOTION_FILE`은 합성 모션 `test_groove_stance.npz`다(소유자 결정 대기). torso_2가
  23.6 rad/s²로 명령 한계 20을 넘어 학습 시작 때 경고가 나온다(`dance_env_cfg` 설명과 `tests/test_dance_constants.py`의 xfail 시험,
  2026-12-02). 안무는 `env.commands.motion.motion_file=<npz>`로 지정한다.

### 지금 기본값

아래 기록이 다르게 적은 값과 이번에 바뀐 기본값이다. 리타게터 값은 `retarget_dance.build_parser()`의 기본값이다.

<!-- dance-values:begin -->
| 값 | 코드 | 지금 | 기록에 남은 다른 값 |
|---|---|---|---|
| 리타게터 가속 한계 토르소·팔·머리 [rad/s²] | `retarget_dance.py --acceleration` | `20 80 80` | 20/40/40 (2026-11-03–11-12) |
| 리타게터 팔 속도 배율 (× URDF) | `retarget_dance.py --velocity-scale` | `1` | 0.85 (2026-11-19 전) |
| 리타게터 토르소 속도 배율 (× URDF) | `retarget_dance.py --torso-velocity-scale` | `0.85` | 0.5 (2026-11-03 제약 표) |
| 자기충돌 배리어 거리 [m] | `retarget_dance.py --min-distance` | `0.04` | 0.08 (2026-11-03 제약 표) |
| 베이스 방향 | `retarget_dance.py --base-yaw` | `fixed` | follow (2026-11-04 전) |
| 가슴 비틀기 최대 [rad] | `retarget_dance.py --max-twist` | `fixed 1.57, follow 0.8` | ±0.8 (2026-11-03 제약 표) |
| 팔 목표 기준 | `retarget_dance.py --arm-frame` | `chest` | heading (crisp_v6까지) |
| 관절 범위 여유, 절대 [rad] | `retarget_dance.py --limit-margin` | `0.05` | |
| 관절 범위 여유, 범위 비율 (둘 중 큰 쪽) | `retarget_dance.py --range-margin-fraction` | `0.025` | 없음 = 0 (2026-12-01 전) |
| 토크 성형 | `retarget_dance.py --torque-shaping` | `켬` | 없음 (2026-12-01 전) |
| IK 내부 토크 제한 | `retarget_dance.py --torque-limit` | `끔` | 켬 (2026-11-28–12-01) |
| 토크 여유 (성형·IK 제한) | `retarget_dance.py --torque-margin` | `0.15` | |
| 모션 판정의 토크 여유 | `motion_io.TORQUE_MARGIN` | `0.15` | |
| 무게중심 과제에 바퀴 포함 | `retarget_dance.py --com-wheels` | `끔` | |
| 베이스 ZMP 성형 (리타게터 마지막 단계) | `retarget_dance.py --support-shaping` | `끔` | 없음 (2026-12-14 전) |
| ZMP 성형이 지키는 여유 [m] | `retarget_dance.py --support-margin` | `0.05` | |
| ZMP 성형의 경로 복귀 시간 [s] | `retarget_dance.py --support-tau` | `0.6` | |
| ZMP 성형이 지키는 베이스 가속 한계 [m/s², m/s², rad/s²] | `motion_io.COMMAND_BASE_ACCELERATION` | `4 4 12` | |
| 경고·판정 실패를 종료 코드 1로 | `retarget_dance.py --strict` | `끔` | |
| 간격 경고와 D0 기준의 허용오차 [m] | `motion_io.CLEARANCE_TOLERANCE` | `0.002` | |
| D0 기준의 하한 [m] | `check_motion_clearance.MIN_REFERENCE_CLEARANCE` | `0.038` | 기준 0.04 고정 (2026-12-01 전) |
| 학습·재생 번들의 명령 가속 한계 [rad/s²] | `dance_env_cfg.ACCELERATION_LIMIT` | `torso_.* 20, .*_arm_[0-2] 80, .*_arm_3 60, .*_arm_[4-6] 80, head_.* 80` | 팔·머리 40 (2026-11-12 전), arm_3 80 (2026-12-09 전, v15·crisp_v6) |
| 캡슐 패널티 문턱 [m] | `dance_env_cfg.SELF_COLLISION_THRESHOLD` | `0.04` | 0.03 (2026-11-03) |
| 캡슐 거리 종료 [m] | `dance_env_cfg.SELF_COLLISION_TERMINATION` | `0.02` | 1 cm 겹침 (2026-11-03) |
| 기본 학습 모션 | `dance_env_cfg.MOTION_FILE` | `test_groove_stance.npz` | |
| 런타임 링크 거리 정지 [m] | `DanceSafetyConfig.min_link_distance` | `0.02` | |
| 런타임 관절 속도 정지 (× URDF) | `DanceSafetyConfig.joint_speed_factor` | `1.15` | 1.4, 1.8, 2.0 (1.60 소유자 실행의 옵션) |
| 런타임 제어기 기준 오차 정지 [rad] | `DanceSafetyConfig.max_tracking_error` | `0.15` | |
| 런타임 시작 자세 관문 [rad] | `DanceSafetyConfig.max_start_posture_error` | `0.05` | 없음 (2026-12-01 전) |
| 런타임 베이스 방향 정지 [rad] | `DanceSafetyConfig.max_base_yaw_error` | `0.8` | 없음 (2026-12-01 전) |
<!-- dance-values:end -->

리타게터의 관절별 가속 한계는 `--acceleration` 그룹 값과 명령 가속 한계(`dance_env_cfg.ACCELERATION_LIMIT`) 중 작은 쪽이다. 기본값으로
만든 모션은 arm_3가 60 rad/s²다. `--joint-acceleration PATTERN=VALUE`(기본 없음, 여러 번 가능)는 맞는 관절의 값을 그대로 정한다
(`.*_arm_3=80`이 crisp_v6까지의 값). 적용한 값은 메타데이터 `joint_acceleration_limit`에 남는다.

나머지 옵션의 기본값은 `retarget_dance.py --help`, 각 모션 메타데이터의 `args`, RUNBOOK의 '댄스 정지 코드' 표에 있다.

### 기준 모션 실현성

`.venv/bin/python tools/dance/motion_feasibility.py src/rby1_lab/assets/data/motions/upload_63-77_crisp_v6.npz`의 결과다(지금 표와 측정
질량 URDF로 한 모델 계산이며 실측이 아니다). 사후 검사·1스텝은 '토크 한계 두 가지'의 두 가속 추정이다. 파일에 저장된 판정은 토크를
판정하기 전 형식이라 `not checked`로 나온다.

<!-- feasibility:upload_63-77_crisp_v6:begin -->
| 항목 | 값 |
|---|---|
| 파일 | `upload_63-77_crisp_v6.npz`, sha256 `7f3a97a3b9d6`, 1311프레임, 100 Hz |
| 판정 | failed: torque_ratings; warnings: torque_margin, runtime_range |
| 구동 토크 / 구동기 전류 한계 토크, 사후 검사 | left_arm_0 1.202, right_arm_3 1.071, left_arm_3 1.03 |
| 구동 토크 / 구동기 전류 한계 토크, 1스텝 | left_arm_0 1.381, right_arm_3 1.096, left_arm_3 1.07 |
| 링크 토크 / 감속기 순간 정격 최대, 사후 검사 · 1스텝 | left_arm_0 1.005 · left_arm_0 1.127 |
| 감속기 반복 정격 위 시간 최대 [s] | left_arm_3 0.22 |
| ZMP 최소 여유 [cm] (시각), 지지면 밖 시간 | −3.31 (2.68 s), 0.18 s |
| 관절 범위 밖 | 없음 |
| 관절 최대 속도 / URDF 속도 한계 | 1 |
| 95 % 범위 밖 [rad] | right_arm_1 0.029, left_arm_1 0.0194, right_arm_3 0.0159 |
<!-- feasibility:upload_63-77_crisp_v6:end -->

지금 기준 모션 `upload_63-77_crisp_v8_heading.npz`의 같은 판정이다. 토크 성형이 구동·감속기 비율을 0.85 아래로, 베이스 ZMP 성형이 여유를
+5 cm로 맞췄다.

<!-- feasibility:upload_63-77_crisp_v8_heading:begin -->
| 항목 | 값 |
|---|---|
| 파일 | `upload_63-77_crisp_v8_heading.npz`, sha256 `614a5c26d288`, 1311프레임, 100 Hz |
| 판정 | passed |
| 구동 토크 / 구동기 전류 한계 토크, 사후 검사 | left_arm_0 0.841, right_arm_3 0.84, right_arm_2 0.84 |
| 구동 토크 / 구동기 전류 한계 토크, 1스텝 | left_arm_0 0.845, left_arm_2 0.841, right_arm_2 0.84 |
| 링크 토크 / 감속기 순간 정격 최대, 사후 검사 · 1스텝 | right_arm_3 0.788 · right_arm_3 0.806 |
| 감속기 반복 정격 위 시간 최대 [s] | right_arm_3 0.2 |
| ZMP 최소 여유 [cm] (시각), 지지면 밖 시간 | +5.09 (10.77 s), 0 s |
| 관절 범위 밖 | 없음 |
| 관절 최대 속도 / URDF 속도 한계 | 1 |
| 95 % 범위 밖 [rad] | 없음 |
<!-- feasibility:upload_63-77_crisp_v8_heading:end -->

### 도구가 지금 하는 일

- **리타게터 `tools/dance/retarget_dance.py`(메타데이터 `retarget_revision` 2):** IK 뒤 토크 성형이 기본이고 IK 내부 토크 제한은
  선택이다(아래 '토크 한계 두 가지'). 팔 목표는 댄서 가슴 기준(`--arm-frame chest`)이라 팔이 몸통 비틀기와 함께 돈다. 메타데이터
  `arm_frame`(없으면 heading)과 `arm_direction_error_deg`(전체, 최악 1초, 10° 넘게 비튼 프레임)가 남는다. 관절 범위 여유는
  max(`--limit-margin`, 범위 × `--range-margin-fraction`)다. IK가 막히면 토크 제한을 먼저 풀고 충돌 배리어는 마지막에 푼다.
  배리어 해제, `--min-distance` − 2 mm 미만의 간격, 토크 제한 완화, 가속 한계와 제동의 충돌, `--base-yaw follow`에서의 토크 제한,
  판정 실패·경고는 출력만 하고 종료 코드는 `--strict`일 때만 1이다. 팔에 충돌 캡슐이 없는 URDF는 거부한다(종료 코드 2). 캡슐이 없는
  링크(머리 등)는 실행마다 `note:` 한 줄과 메타데이터 `self_collision.moving_links_without_shape`에 남는다. Python에서는 `dancer_reference(args)`,
  `solve(args, reference)`, `motion_metadata(...)`로 단계별로 부른다(모듈 설명문의 예).
- **베이스 ZMP 성형 `tools/dance/support_shaping.py`:** 관절은 두고 베이스 x·y 경로만 옮겨 ZMP 여유를 맞춘다. 모션 파일에 따로 쓰거나
  리타게터의 `--support-shaping`으로 쓴다(기본 꺼짐). 아래 '베이스 ZMP 성형'.
- **영상 → 키포인트 `tools/dance/gemx/`:** GEM-X 설치(`setup_gemx.sh`), 추론(`run_gemx.sh`), 키포인트 내보내기(`export_keypoints.py`)와
  지금 모션의 입력 키포인트가 있다. 안내는 그 폴더의 `README.md`.
- **충돌 캡슐:** 17개, 92쌍이다(`src/rby1_lab/tasks/dance/mdp/capsules.py`. 리타게터·학습·런타임이 같은 규칙). `link_*_arm_5` 캡슐이
  arm_6, 툴 플랜지, 닫힌 그리퍼의 손끝까지 담는다. 머리, 베이스와 바퀴, `link_torso_3`, 열린 그리퍼의 손가락은 덮지 않는다.
- **모션 판정:** `motion_io.check_motion`이 메타데이터 `feasibility`에 `verdict {passed, failed, warnings, not_checked}`를 쓴다.
  실패는 관절 범위, URDF 속도, 토크 정격이고, 경고는 토크 여유, 지지(ZMP), 95 % 범위, 코어 범위 미등록이다. 기존 파일은
  '단계와 명령' 3b(`motion_feasibility.py`)로 다시 판정한다.
- **충돌 확인 `deploy/tools/check_motion_clearance.py`(RUNBOOK D0):** 런타임과 같은 링크 집합으로 기준 모션의 최소 링크 거리를 재고,
  모션의 `--min-distance` − 2 mm(하한 3.8 cm) 이상이면 통과한다. crisp_v6는 3.98 cm(2.0 s, `link_torso_5`–`link_right_arm_5`)로
  통과한다(2026-12-02 실행, 종료 코드 0).
- **재생 번들 `deploy/tools/make_playback_bundle.py`:** staging 디렉터리에서 만들어 런타임 로더로 검사한 뒤 바꿔 넣는다. `--overwrite`는
  정확한 재생 번들만 바꾼다.
- **가짜 로봇 리허설 `deploy/tools/fake_rehearsal.py`:** 로봇 없이 번들을 런타임 세션으로 돌린다(드라이런, 제어 0.5·1배 Model M과
  Model A 제자리, 재생 1배). 가짜 로봇은 명령을 그대로 따르므로 번들·계약·정책·명령 경로와 정지 조건만 확인한다. v17 번들은 6회 모두
  완주하고 1배 최소 링크 거리가 2.97 cm다(2026-12-14 실행).
- **실기 기록 분석 `deploy/tools/analyze_dance_run.py`:** `summary_version` 2. 그 실행의 정지선과 정지선까지의 비율(`closest_to_stop`),
  댄스 구간 온도, 측정 전류의 펌웨어 한계 대비를 낸다. rby1 코어 dev 4cea75c(2026-11-30) 이전 코어의 기록은 arm_6 토크를 ×0.4946으로
  고친다(`arm6_torque_scale`). `--limits-from`(`tools/dance/write_limits_file.py`로 만든 파일)을 주면 감속기·구동·전류 한계 대비도 낸다.
- **학습 과제 `Rby1Lab-Dance-RBY1-M`(다음 학습부터):** 시작 때 기준 모션을 명령 한계(95 % 범위, 속도, 가속)와 대조해 경고한다
  (`actions.joints.reference_check` warn/error/off, 기본 warn). 형식이 틀린 모션 파일은 거부한다. 베이스 속도 관측은 한 결정(0.1 s)
  동안의 자세 차분이다(런타임과 같은 정의. v15 방식은 `base_velocity` 항의 `source=instantaneous`). 오도메트리 잡음은 관측 항의
  잡음 모델이라 평가·내보내기·비평가에는 없다. 스트림 시계는 정수 물리 스텝이고, 명령은 공칭 전송 시각으로 계산한다. 에피소드는
  제어기 생성기가 관절 속도로 움직이는 상태에서 시작한다(`start_moving`). 춤 구동기는 아래 토크 표의 값이고 중력은 끈다.
  `tools/dance/make_test_motion.py`는 명령 한계를 넘으면 경고하고, `--strict`면 종료 코드 1이다.

### 평가와 내보내기

평가 리포트는 `report_version` 2(평가 지표 2판, S7 dcf2de9, 2026-12-02)다. 측정 상태와 같은 시각의 기준과 비교하고(1판은 한 결정
0.1 s 뒤의 기준), 끝 정지 구간까지 모션 전체를 시드를 고정하고 잡음 없이 돌리며, 최대 속도·제어기 오차·캡슐 거리·구동기 effort 포화를
물리 스텝(250 Hz)마다 잰다. 그 전 기록의 Isaac 평가 수치(1판)는 대체됐고 2판과 비교하지 않는다.

Isaac 평가, crisp_v6, 16 env, 시드 42(2026-12-02, '단계와 명령' 6·8의 명령에 `--output`). B1은 지표만 2판이고 시뮬레이션의
구동기·관측은 그 전이다(v15의 관측에 1 cm 오도메트리 드리프트가 남아 있음, 리포트 `observation_drift_std_m` 0.01. 영 정책은 관측을
쓰지 않음). B2는 지금 코드(다음 학습의 구동기·관측)다. v15는 B2의 구동기·관측으로 학습하지 않았다.

| 항목 | 영 정책 B1 | 영 정책 B2 | v15 B1 | v15 B2 |
|---|---|---|---|---|
| 완주 | 16/16 | 16/16 | 16/16 | 16/16 |
| 관절 오차 평균 / p95 [°] | 1.18 / 5.74 | 1.16 / 5.79 | 2.01 / 5.88 | 1.99 / 5.78 |
| 베이스 위치 오차 평균 / 최대 [cm] | 1.38 / 4.58 | 1.69 / 4.58 | 2.05 / 16.31 | 2.00 / 16.01 |
| 최소 ZMP 여유 [cm] (시각) | −12.25 (2.8 s) | −12.79 (2.8 s) | +1.89 (0.1 s) | +3.52 (10.9 s) |
| 지지면 밖 시간 [s] | 0.233 | 0.239 | 0 | 0 |
| 최소 캡슐 거리 [cm] (시각) | 2.76 (0.10 s) | 3.18 (0.07 s) | 2.67 (2.82 s) | 2.37 (2.83 s) |
| 가장 가까운 캡슐 쌍 | torso_4–right_arm_5 | torso_4–right_arm_5 | torso_5–right_arm_5 | torso_5–right_arm_5 |
| 링크 토크 / 감속기 순간 정격 최대 (right_arm_3) | 0.86 | 0.871 | 0.938 | 0.922 |
| 구동 토크 / 구동기 전류 한계 토크 최대 (right_arm_3) | 0.955 | 0.968 | 1.002 | 0.995 |
| 춤 시뮬레이션 effort의 0.99배 이상에 머문 시간, 한 env의 합 최대 [s] (left_arm_3) | 7.93 | 7.99 | 8.16 | 8.16 |
| 관절 최대 속도 / URDF | 1.001 | 1.001 | 1.001 | 1.002 |
| 제어기 기준 오차 최대 [rad] | 0.041 | 0.037 | 0.041 | 0.038 |

- 모든 실행에서 torso_0–5의 적용 effort가 춤 시뮬레이션 상한(torso_0–2 550, torso_3–5 222 N·m)에 닿는다. 13.1 s 모션에서 한 env가
  상한의 0.99배 이상에 머문 시간의 합은 최대 left_arm_3 7.9–8.2 s, right_arm_3 6.0–6.3 s, torso_2 5.6–6.0 s, right_arm_0 5.5–5.8 s다
  (리포트 `peak_applied_effort_over_sim_limit`, `applied_effort_at_sim_limit_s`). 적용 effort는 Isaac Lab의 근사 추정이고, 이 포화가
  시뮬레이션에서 구동기 전류 한계를 보여 주는 유일한 신호다(리포트 `effort_note`). 시뮬레이션은 실기의 arm_3 지연·넘침을 재현하지
  못한다('알려진 문제' 1).
- v15 B1의 right_arm_3 구동 토크는 전류 한계 토크를 넘는다(1.002, 리포트 `link_torque.over_ratings`).
- v15의 베이스 최대 오차는 끝 1초 정지 구간의 밀림이다(trace의 env 0: 12.0 s 0.9 cm → 13.1 s 16.1 cm, B2).

내보내기(`scripts/export_dance_policy.py`)는 번들을 쓰기 전에 다음을 검사하고, 하나라도 실패하면(NaN 포함) 쓰지 않는다.

- 체크포인트의 학습 설정(run의 `params/env.yaml`)과의 일치. 모션 오버라이드가 없으면 학습한 모션을 넣고, 있으면 sha256이 같아야 한다.
  제어·행동·관측 항 이름이 다르면 멈춘다(`--allow-config-mismatch`). 관측 파라미터·잡음·구동기 차이는 경고하고 계약의 `training`
  블록에 남긴다(평가도 같은 검사).
- 패리티: numpy·ONNX 행동, 런타임 관측 빌더의 항별 관측, 런타임 명령 법칙으로 다시 계산한 결정 목표·스트림 목표·베이스 명령(trace의
  `joint_target`, `joint_stream_target`, `se2_command`; 관절 범위 기준은 계약의 `parity.command_range`).
- 결정 10 Hz, 관절과 베이스의 스트림 rate가 같음, 행동 클리핑 없음.
- 출처: 계약의 `training`(체크포인트·설정 sha256, 학습한 `base_velocity_source`)과 `assets`(USD·URDF·PROVENANCE sha256), 프로젝트
  상대 경로. 평가 리포트와 번들은 '단계와 명령' 9의 세 sha256이 같을 때 짝이다.

### 토크 한계 두 가지

관절 토크는 두 가지를 따로 본다. 둘 다 Model M v1.2 모델(측정 질량 URDF, 아래 표)로 계산한 값이며 실측이 아니다.

- **링크 토크와 감속기 정격:** 감속기가 링크에 전달하는 토크. 중력과 베이스의 가속·회전을 넣은 강체 역동역학으로 구한다
  (`motion_io.link_torques`). 기준은 감속기 순간 정격(URDF effort)이고, 반복 정격 위에 머문 시간도 함께 보고한다.
- **구동 토크와 구동기 전류 한계:** 링크 토크에 로터 관성 × 가속과 마찰(쿨롱 `tanh(v / 0.02)`, 점성)을 더한 토크
  (`motion_io.drive_torque`, 리타게터·성형·판정이 같은 식을 쓴다). 기준은 펌웨어 전류 한계에서 나오는 토크
  (전류 × 코어 토크 상수 × 감속비, 감속기 효율 없음)다. 로봇 제어기의 중력 보상도 같은 전류에서 나간다.

가속은 두 가지로 추정하고, 판정은 둘 중 나쁜 쪽으로 한다(`motion_io.TORQUE_ESTIMATORS`).

- **사후 검사(post_check):** 중심 차분을 두 번 한 가속(`motion_io.joint_derivatives`, 끝 프레임은 이웃 값 유지).
  프레임 스텝의 가속을 [1, 2, 1]/4로 평균한 값이라 짧은 피크가 낮게 나온다.
- **1스텝(one_step):** `(q[t+1] − 2 q[t] + q[t−1]) / dt²`(`motion_io.one_step_accelerations`). IK가 제한하고 로봇이
  100 Hz로 받는 가속이다. 한쪽만 맞추면 다른 쪽이 넘는다(검토 시제품, mixkit51314: 사후 검사만 맞추면 0.842, 1스텝 1.027).

<!-- torque-table:begin -->
| 그룹 | 관절 | URDF effort = 감속기 순간 정격 [N·m] | 감속기 반복 정격 [N·m] | 전류 한계 [A] | 구동기 전류 한계 토크 [N·m] | 춤 시뮬레이션 effort [N·m] | 비고 |
|---|---|---|---|---|---|---|---|
| `torso_lower` | torso_0–2 | 647 | 333 | 46 | 697 | 550 | |
| `torso_upper` | torso_3–5 | 232.3 | 157 | 23 | 232.3 | 222 | URDF effort가 구동기 값과 같음 |
| `arm_shoulder` | arm_0–2 | 110 | 54 | 14 | 141.4 | 133 | |
| `arm_elbow` | arm_3 | 54 | 28 | 9 | 90.9 | 79 | 1.60 실기 1배속(11-24)에서 9 A에 닿음 |
| `arm_wrist` | arm_4–5 | 31 | 19 | 7 | 38.5 | 36.5 | |
| `arm_wrist_roll` | arm_6 | 31 | 19 | 4 | 33.1 | 33.1 | 새 토크 상수 0.0414 N·m/A 기준(로터·마찰·강성도 같은 단위, 2026-12-02부터). 반복 정격은 소유자 표 |
| `head` | head_0–1 | 31 | 19 | 7 | 38.5 | 38.5 | 전류 한계는 소유자 표 |
<!-- torque-table:end -->

- 춤 시뮬레이션 effort는 구동기 전류 한계 토크에서 제어기 중력 보상 몫을 뺀 값이다(`rby1_lab.assets.rby1_drive_data.DANCE_EFFORT_LIMIT`).
  춤 시뮬레이션은 중력을 끈 채로 돈다는 전제이며, `RBY1_M_PLANAR_DANCE_CFG` 자체도 중력을 끈다(2026-12-02).
  v15는 arm_6 44 N·m(예전 코어 단위), 머리 70 N·m으로 학습했으므로 지금 설정의 평가는 학습 때와 다른 구동기에서 돈다.
- 값의 출처는 `src/rby1_lab/assets/rby1_drive_data.py` 한 곳이다(런타임 `deploy/`는 리터럴을 따로 두고 테스트로 묶음).

어디서 무엇을 검사하는가:

| 어디서 | 무엇을 | 기준 | 결과 |
|---|---|---|---|
| 리타게터 성형 단계 `--torque-shaping`(기본 켬, `tools/dance/torque_shaping.py`) | 22관절의 링크·구동 토크, 두 추정 모두 | `1 − --torque-margin`. 선형화한 행은 그보다 0.01 낮게 둠 | IK 결과를 최소로 고침. 메타데이터 `torque_shaping`(`status` held/not_held). 못 맞추면 `warning [torque_shaping]` |
| 리타게터 IK 내부 `--torque-limit`(기본 끔) | 같은 두 토크. 관절마다 자기 가속만 넣은 근사 행, 베이스 회전 제외 | `1 − --torque-margin` | 메타데이터 `torque_limit`. 결과가 기준 안에 든다는 보장은 없음 |
| 모션 판정 `motion_io.check_motion`(리타게터가 메타데이터 `feasibility`에 기록) | 두 추정의 관절별 최대비 | 1 초과면 실패(`torque_ratings`), `1 − 0.15` + 0.005 초과면 경고(`torque_margin`). 모션을 만든 여유와 상관없이 0.15로 판정 | `feasibility.verdict`. 리타게터 종료 코드는 `--strict`일 때만 1 |
| `tools/dance/motion_feasibility.py` | 기존 모션 파일을 오늘 표로 다시 판정(파일은 안 바꿈) | 위와 같음(`--margin`) | 종료 코드 0 통과, 1 실패(`--strict`면 경고도), 2 검사 불가 |
| `tools/dance/motion_torques.py` | 시뮬레이션·실기 기록·기준 모션의 위치에서 계산한 토크(사후 검사 추정) | 같은 정격 | JSON 리포트. 실기 기록에서는 참고값(전류는 `analyze_dance_run`) |
| `scripts/evaluate_dance.py`의 `link_torque` | Isaac 롤아웃의 물리 스텝 위치(평활)를 `motion_torques.py`로 계산 | 같은 정격 | 평가 리포트 |
| 런타임 `deploy/run_dance.py` | 없음 | | 토크로는 멈추지 않는다. 실행 뒤 `deploy/tools/analyze_dance_run.py`가 측정 토크와 펌웨어 전류 한계 대비 전류를 보고 |

기본값: `--torque-shaping`(기본 켬), `--torque-limit`(기본 끔), 두 방식이 같이 쓰는 `--torque-margin 0.15`
(`motion_io.TORQUE_MARGIN`과 같음). 성형 설정(`torque_shaping.ShapingSettings`)은 행 활성 기준 `1 − margin − 0.10`,
선형화 행 `1 − margin − 0.01`, 반복마다 신뢰 구간 0.03 rad, 가중치 몸통 10·arm_0–3 1·arm_4–6 0.3, 최대 20회,
5 cm 안쪽 링크 쌍의 간격 행, IK 속도·가속 한계의 0.999배다. 머리·베이스와 첫·끝 프레임은 바꾸지 않는다.
성형이 켜져 있으면 `--torque-margin`은 [0, 0.99) 안이어야 한다(밖이면 IK 전에 사용법 오류).

반복은 신뢰 구간 순차 볼록 계획이다. 한 회차의 결과를 정확히 다시 계산해 IK 한계·간격을 지키고 두 추정의 최고비가 내려갈 때만
받는다. 아니면 그 전 모션에서 신뢰 구간을 반으로 줄이고, 거부된 결과가 활성 기준 위로 밀어 올린 (프레임, 관절)에도 행을 넣어
다시 푼다(행이 없는 프레임은 계획 안에서 공짜라, 검토에서 G2 마진 0.5의 torso_1이 한 회차에 210 → −1477 N·m가 됐다).
받은 뒤에는 신뢰 구간을 다시 두 배로(0.03 rad까지) 늘린다. 멈추는 조건은 목표 도달(`within_target`), 20회(`iteration_limit`),
3회 동안 최고비가 0.001 넘게 내려가지 않음(`stalled`)이다. `--torque-shaping-seconds`를 주면 그 시간이 다 됐을 때도 멈춘다
(`time_limit`, OSQP 시간 한계도 남은 예산).
못 맞추면 마지막으로 받은 모션(없으면 IK 출력 그대로)을 쓰고 `not_held`로 경고한다. 시작과 회차마다 진행 한 줄을 stderr에 찍는다.
시간 예산은 기본으로 없다. 시간 예산으로 끝나면 결과가 기계 속도와 부하에 따라 달라지기 때문이다(2026-12-28 전의 기본값 120 s는
25 s보다 긴 클립이나 부하가 큰 PC에서 목표에 닿기 전에 끝났다). 예산 없이는 회차 수(20회)와 OSQP 반복 한계가 실행을 묶는다.

`--no-torque-shaping --range-margin-fraction 0 --arm-frame heading`이면 성형 전의 IK 출력이다. crisp_v6 인자로 돌리면
11-28 시험의 제한 없는 모션 `torque_limit/off.npz`와 비트 단위로 같다(2026-12-01 확인).

측정 상태(2026-12-01, 모델 계산. Isaac 시뮬레이션 검증 미실행, 실기 검증 미실행):

- 출하된 `upload_63-77_crisp_v6.npz`(성형 전, 2026-11-19): 판정 실패. 수치는 위 '기준 모션 실현성'(테스트로 고정한 블록).
- 63-75 클립, crisp_v6 인자 + `--range-margin-fraction 0 --arm-frame heading`, 마진 0.15: 성형 전 1.201(사후 검사)·1.379(1스텝)
  → 두 추정 모두 구동·감속기 0.840. 2회, 성형 5.7 s(전체 16 s). 몸통 변화 최대 0.033°, 팔 최대 0.451°(right_arm_3)·rms 0.012°,
  팔꿈치·손목 위치 변화 0.42 cm, 팔 목표 오차 변화 0.04 cm 이하, 링크 간격 3.98 cm(성형 전과 같음), 1스텝 속도·가속 1.000배,
  ZMP −3.41 cm(같음), 1311프레임. 두 번 돌리면 비트 단위로 같다.
- 같은 인자, 마진 0.30: 0.690(사후 검사)·0.698(1스텝), 4회 66 s(첫 두 회차가 30 s·27 s). 몸통 0.10°, 팔 최대 1.39°,
  ZMP −3.65 cm(−0.24 cm).
- crisp_v6 인자, 나머지 오늘 기본값, 마진 0.5: 첫 회차 하나가 그때의 기본 시간 예산 120 s를 다 썼고 결과(1.22 → 2.96)는 거부됐다.
  `not_held`(`time_limit`), IK 출력을 그대로 씀, 전체 130 s. 마진 0.30과 0.5 사이는 재지 않았다.
- 정지 자세의 중력만으로 목표를 넘는 합성 30프레임(torso_1 정격 200 N·m, 마진 0.4): 6회 18 s에 `stalled`(재시도 규칙 전에는 11회 77 s).
- 오늘 기본값(crisp_v6 인자만): 성형 전 1.068·1.224 → 0.840, 1회 0.8 s. 몸통 0.031°, 팔 최대 0.47°, 판정 통과(경고 없음).
- mixkit51314(지금 트리에 없는 모션, 커밋 `2766e52`에 있음), 당시 기본값: 1.065·1.088 → 0.840(1스텝 감속기 0.841), 1회 1.4 s. 몸통 0.036°, 팔 최대 0.36°.
  이 클립은 ZMP가 −13 cm라 실기용이 아니다.
- 결과 파일의 위치는 아래 '내부 기록'에 있다.

남은 한계:

- 0.85는 모델에 대한 진술이다. 측정 질량 URDF, 로터·마찰 표, 감속기 효율을 뺀 구동기 값, 소유자 표의 head 값(7 A, 38.5 N·m)을
  쓴다. arm_3·arm_5의 실제 중력 토크는 모델보다 크다.
- 제어기 모델(`deploy/rby1_reach_runtime/reference_model.simulate_core_reference`, 개루프)로 보면 기준 모션을 성형해도 제어기가
  만드는 기준의 최고값은 내려가지 않는다(검토 측정, 다시 재지 않음: left_arm_3 성형 전 1.035, 성형 후 1.046). 이를 정하는 것은
  명령 가속 한계(팔 80 rad/s²)이며, v16 전에 소유자가 정한다. 11-24 실기의 9 A 포화가 이 변경만으로 없어질 것으로 보지 않는다.
- 첫·끝 프레임은 고정이라, 정지 자세의 중력 토크만으로 기준을 넘는 모션은 성형할 수 없다(`not_held`).
- 깊은 마진이나 목표에 못 닿는 계획은 OSQP가 느리다(합성 30프레임에도 회차당 1–5 s, 1311프레임에서 마진 0.30은 30 s,
  0.5는 90 s에서 120 s 넘게). 실행 시간은 `--torque-shaping-seconds`로 묶을 수 있다. 마진 0.5는 120 s 안에 한 회차도 받지 못했다.

### 베이스 ZMP 성형

관절 운동은 그대로 두고 베이스의 x·y 경로만 옮겨, 기준 모션의 ZMP가 지지 삼각형 안쪽으로 여유를 갖게 한다(yaw는 유지). 베이스의
수평 가속은 수직 반력을 바꾸지 않으므로 ZMP는 더한 가속 `a`에 선형이다: `dp = −(M c_z / F_z) Rᵀ a`. 모션 전체를 한 번의 QP(OSQP)로
푼다. 미지수는 원래 경로로부터의 변위 `d`(T×2)다.

```
min  |a|² + jerk_time² |da/dt|² + (4 / tau⁴) |d|² + ρ |s|²
s.t. 48 ms 창마다 ZMP의 변까지 거리 + s ≥ margin,  s ≥ 0
     옮긴 경로의 차체 기준 속도·가속·바퀴 림 속도 한계
     처음 3프레임과 끝 hold 초는 d = 0,  |d| ≤ max_shift
```

| 설정 | 기본 | 뜻 |
|---|---|---|
| `--margin` | 0.05 m | 지킬 ZMP 여유 |
| `--tau` | 0.6 s | 경로로 돌아오는 시간 상수. 짧으면 경로에 가깝고 가속이 커진다 |
| `--jerk-time` | 0.03 s | 더한 가속의 평활 |
| `--max-shift` | 0.5 m | 변위 상한 |
| `--hold` | 0.3 s | 끝에서 변위 0인 구간 |

- 한계는 춤 과제의 명령 한계다: 속도 `motion_io.REFERENCE_BASE_VELOCITY`(1.5 m/s), 가속 `COMMAND_BASE_ACCELERATION`(4 m/s²), 바퀴 림
  속도 `WHEEL_SPEED_LIMIT`. 원래 경로가 이미 넘은 곳은 그만큼만 허용한다.
- 풀 때마다 도구의 정확한 검사(`motion_io.support_zmp`, 과제가 보상하는 48 ms 창)로 다시 재고, 남은 차이로 한 번 더 선형화한다
  (최대 3회). 한계 때문에 여유를 못 맞추면 슬랙 `s`가 남고 `warning [support_shaping]`을 낸다(`--strict`면 종료 코드 1).
- 결과는 메타데이터 `support_shaping`에 남는다(설정, 풀이별 여유, 변위, 더한 가속).

```bash
# 모션 파일에 적용 (crisp_v8_heading을 만든 명령)
.venv/bin/python tools/dance/support_shaping.py \
    src/rby1_lab/assets/data/motions/upload_63-77_crisp_v7_heading.npz \
    src/rby1_lab/assets/data/motions/upload_63-77_crisp_v8_heading.npz

# 리타게팅과 한 번에 (crisp_v7_heading의 인자 + --support-shaping)
.venv/bin/python tools/dance/retarget_dance.py \
    --keypoints tools/dance/gemx/keypoints/upload_T_F-B7fyTlc_63-75.npz \
    --output src/rby1_lab/assets/data/motions/<이름>.npz \
    --joint-acceleration '.*_arm_3=60' --hip-roll-cost 20 --chest-roll-source pelvis --chest-roll-cost 5 \
    --chest-roll-gain -2.0 --arm-frame heading --max-twist 1.57 --support-shaping
```

- [시뮬] crisp_v7_heading → crisp_v8_heading: 기준 모션 ZMP 여유 −3.10 → +5.09 cm, 최대 변위 3.83 cm(10.76 s), 1 cm 넘는 시간 1.16 s,
  더한 가속 최대 1.63 m/s², 풀이 1회. 관절이 같으므로 토크 판정은 그대로다.
- [시뮬] 재현(2026-12-14): 첫 명령은 저장된 crisp_v8_heading과 관절·베이스가 완전히 같고, 둘째 명령은 관절이 완전히 같고 베이스가
  5e-7 m 이내로 같다(`tests/test_support_shaping.py`의 slow 시험이 첫 명령을 고정한다).
- 한계: 성형은 기준 모션의 역동역학만 본다. Isaac에서 정책 없이 재생하면 ZMP 최소가 −11.7 → −5.2 cm로 일부만 나아진다(16 환경,
  2026-12-09). 실행된 운동에는 기준 모션의 계산에 없는 처짐(1.7, 2.8, 4.1 s)이 더 있다. 나머지는 정책이 베이스로 메운다.
- 기본값이 꺼짐인 이유: 켜면 지금까지의 모션과 골든 G1–G4가 달라진다. 기본 전환은 소유자 결정이다('남은 소유자 결정' 1).

### 정책 v16·v17 결과

Isaac 평가는 `scripts/evaluate_dance.py`의 지표 2판, 16 환경이다. 항목의 정의는 '평가와 내보내기'의 표와 같다. 번들로 내보낸 것은 ZMP가
지지면 밖으로 나가지 않은(최소 여유 > 0) heading 쪽뿐이다.

| 정책 | 기준 모션 | ZMP 최소 여유 [cm] | 캡슐 최소 거리 [cm] | 베이스 오차 최대 [cm] | 비고 |
|---|---|---|---|---|---|
| v15 model_900 (평가 B2) | crisp_v6 | +3.52 | 2.37 | 16.0 | 번들 `crisp_v15` |
| v16 heading model_999 | crisp_v7_heading | +3.33 | 2.82 | 4.4 | 번들 없음 (v17로 대체) |
| **v17 heading model_999** | crisp_v8_heading | **+4.06** | 2.94 | 4.7 | 번들 `crisp_v17` |
| v16 chest model_900 | crisp_v7_chest | −0.83 | | | 지지면 밖 0.001 s |
| v17 chest model_999 | crisp_v8_chest | −0.14 | | | 지지면 밖으로 나감 |

- [시뮬] v16 heading: 지지면 밖 0 s, 관절 오차 평균 1.76°·최대 4.74°, 감속기 비율 0.79, 구동 비율 0.88(v15는 1.00)(2026-12-09).
- [시뮬] chest 변형의 최소는 0.7 s에 나온다. 기준 모션에는 없는, 실행된 운동의 처짐이다(2026-12-10). chest 모션과 그 정책은 저장소에
  넣지 않았다.
- [실제 로봇] v17, 로봇 1.30(Model M), 1배 5회, `--joint-speed-factor 2.0`, 2026-12-11(소유자 실행). 비교한 v15 값은 로봇 1.60의
  2026-11-24 1배 기록이다. 로봇이 달라 통제된 비교는 아니다.

| 항목 | v17 (1.30) | v15 (1.60) |
|---|---|---|
| 완주 | 5회 중 5회 | 속도 정지선 2.0에서 완주 |
| ZMP 최소 여유 (측정 운동으로 계산, 20 ms 평활) | +3.7–4.2 cm (0.04 s, 시작 과도), 0.3 s 뒤로는 +6.1–6.3 cm | +4.3 cm |
| 베이스 경로 오차 최대 | 12.1 s까지 2.0 cm, 끝 정지 구간 3.9 cm | 14.1 cm |
| 링크 최소 거리 (정지선 2 cm) | 2.65–2.70 cm (0.11 s) | 2.04 cm (2.84 s) |
| arm_3 속도 / URDF 속도 | `left_arm_3` 1.20 (보고값 1.27) | 1.2–1.4 |
| 제어기 기준 오차 최대 (정지선 0.15 rad) | 0.050 rad (`left_arm_3`) | 0.10–0.11 rad |
| arm_3 전류 8.5 A 넘는 시간 | 0.05–0.10 s | 0.19–0.25 s |
| `torso_1` 토크 최대 | 526–555 N·m (0.43 s) | 541–562 N·m |
| 배터리 최저 전압 | 50.5 V | |

- 평활하지 않은 ZMP 최소는 0.8–1.1 cm(0.04 s)다. 실기 기록과 분석은 내부 기록이다(`deploy/runs/upc_1.30/`,
  `logs/dance_videos/upload_63-77/real_1.30/analysis.txt`, 저장소에 없음).
- 실측 구동 토크의 피크는 측정 운동에 대한 모델 계산의 1.23–1.45배다(`left_arm_0` 1.45, `torso_1` 1.27, `left_arm_3` 1.25). rms는
  10–20 % 이내로 맞는다(2026-12-11 분석).

### Model M v1.3

`Rby1Lab-Dance-RBY1-M-v1.3`은 같은 태스크를 Model M v1.3 로봇으로 돌린다(2026-12-27 추가). v1.3은 v1.2와 손목만 다르다.

| 항목 | v1.2 | v1.3 |
|---|---|---|
| 전완 길이 (`*_arm_3` → `*_arm_4` 관절) | 25.6 cm | 30.95 cm (+53.5 mm) |
| `*_arm_5` 범위, URDF effort | −90°–110°, 31 N·m | ±50°, 10 N·m |
| `*_arm_6` 축, 범위, URDF effort | z축, ±170°, 31 N·m | x축, ±90°, 8 N·m |
| `*_arm_6` 감속비 | 200 | 100 |
| 그리퍼 | 따로 붙는 자산 | 내장(`link_*_arm_6` 아래 12.5 cm, 손가락은 직동 관절) |

하드웨어 버전마다 다른 값은 `src/rby1_lab/assets/rby1_models.py`의 등록부에 모은다: URDF 사본, 평면 베이스 USD, 구동기 표, 보강 캡슐.
리타게터와 도구는 `--urdf`의 파일 이름으로 항목을 고르고, 태스크는 `commands.motion.robot_model`로 고른다.

- **모션과 번들은 버전마다 따로 만든다.** 리타게터가 모션 메타데이터 `robot_model`에 모델 키와 URDF의 sha256을 적고, 태스크는
  다른 버전용 모션으로 시작하지 않는다(기록이 없는 기존 모션은 v1.2). 내보내기는 계약의 `robot.model_version`에 버전을 적고,
  런타임은 다른 버전의 로봇에 연결하지 않는다(RUNBOOK '하드웨어 버전 검사').
- **v1.3 손목 구동기 값은 임시 값이다.** v1.3 로봇에서 식별한 값이 없어 `*_arm_4`–`*_arm_6` 모두 v1.2 `arm_wrist`(`*_arm_4`·`*_arm_5`)
  값을 쓴다: 회전자 관성, 마찰, 서보 이득, 전류 한계 7 A(구동 토크 38.5 N·m). v1.3 `*_arm_6`은 감속비가 100이라 v1.2 `*_arm_6`의 값은
  맞지 않는다. 등록부는 이 그룹들을 `unidentified_groups`로 표시한다. 링크 쪽 토크는 리타게터가 URDF effort의 0.85배 안으로 지킨다.
- **v1.3 손목 감속기의 반복 피크 정격은 자료가 없다.** 표에는 `None`이고 토크 리포트는 `repeated_rating_unknown`에 관절을 나열한다.
  그 관절의 "반복 정격 초과 시간"은 계산하지 않는다. `tools/dance/write_limits_file.py --urdf <v1.3>`은 정격이 없어 파일을 쓰지 않는다
  (종료 코드 2). 그래서 `deploy/tools/analyze_dance_run.py`의 정격 대비 분석은 v1.3에서 쓸 수 없다.
- **손 캡슐을 더한다.** v1.3은 `*_arm_6`이 x축으로 돌면 손이 `link_*_arm_5` 캡슐 밖으로 나간다(30°에 약 6 cm, 90°에 12.5 cm). URDF에는
  `link_*_arm_6` 캡슐이 없으므로 등록부가 손 캡슐(반경 7 cm, `*_arm_6` 관절 아래 0.5–15.5 cm)을 더하고, 리타게터의 배리어와 태스크의
  자기 충돌 보상·종료, 평가의 캡슐 거리가 이를 쓴다. 손과 손가락 메시(열림·닫힘)의 모든 꼭짓점이 캡슐 안 6 mm 이상에 있다
  (`tests/test_assets.py`). SDK의 URDF 사본은 고치지 않는다.
- **USD는 rby1-sim-isaac의 v1.3 자산에서 만든다**(`tools/assets/build_rby1_usd.py`, 모델별 벤더 커밋, `PROVENANCE.md`). 내장 그리퍼의
  손가락 관절은 평면 베이스 레이어에서 잠근다. v1.2 자산은 바뀌지 않는다.
- **이미 만든 모션을 다시 읽는 도구는 모션의 버전을 따른다.** `motion_feasibility.py`, `support_shaping.py`,
  `deploy/tools/check_motion_clearance.py`, `make_playback_bundle.py`, `fake_rehearsal.py`는 `--urdf` 없이 모션(번들)에 적힌 버전의
  URDF를 쓴다.

확인한 범위(2026-12-27):

- [시뮬] 랩·런타임 테스트, v1.3 자산의 질량·관절 범위·손 캡슐 검사, 새 태스크의 Isaac 스모크 테스트, 가짜 로봇에서의 버전 검사.
- [시뮬] 25초 안무 한 구간으로 리타게팅 → 학습 1000회 → 평가 → 내보내기 → 가짜 리허설까지 한 번 돌렸다(모션과 번들은 저장소에
  없음). 기준 모션은 판정 통과(경고 `torque_margin`), 최소 링크 거리 4.32 cm. 정책 평가는 16/16 완주, 관절 오차 평균 1.96°, 베이스
  오차 최대 5.6 cm, ZMP 최소 여유 −1.8 cm, 최소 캡슐 거리 3.1 cm, 링크 토크는 순간 정격 안(`left_arm_3` 0.995, 손목 최대 0.78)이고
  여유 0.85는 넘는다. 정책 없는 재생은 16/16 완주지만 최소 캡슐 거리 1.6 cm(`link_right_arm_5`–왼손 캡슐), ZMP −16.8 cm였다.
  내보내기의 패리티 오차는 3e-6 이하, 가짜 리허설은 4회 모두 완주했다. 수치는 임시 손목 구동기 값으로 얻은 것이다.
- [미실행] v1.3 로봇에서의 모든 실행, 손목 구동기 식별, 벤더 시뮬레이터, v1.3 로봇의 SDK 모델이 v1.2와 같은 관절 목록을 주는지.
- 한계: 런타임의 링크 거리 검사는 로봇이 준 모델의 캡슐만 써서 손 캡슐이 없다. v1.3에는 Model A가 없어 가짜 리허설은 Model M만 돈다.
  Reach와 기어 조립 태스크는 v1.3을 지원하지 않는다.

### 검증 상태

- [시뮬] 랩·런타임 테스트 묶음, 리타게터 골든 G1–G4(`pytest -m slow`, 저장소의 키포인트와 `tests/data/retarget_golden/`), 런타임 명령
  법칙 골든, 가짜 로봇의 v15·v17 리허설, Isaac 통합 테스트(파일별로 실행), 평가 B1·B2, '토크 한계 두 가지'의 성형 수치, 베이스 ZMP
  성형의 재현, v16·v17의 Isaac 평가.
- [실제 로봇] 2026-12-02 런타임: 로봇 1.30에서 v17 제어 모드 0.5·1배(속도 정지선 2.0). 2026-11-23 런타임: 로봇 1.60에서 재생과 v15
  (RUNBOOK '검증 범위').
- [미실행] 2026-12-02 런타임의 재생 모드와 기본 속도 정지선(1.15)·1.4에서의 1배, crisp_v8 재생 번들, 실제 ssh 끊김 때의 신호 경로,
  시작 자세 관문, Jetson UPC의 스케줄 슬립, Reach의 신호 처리, arm_6 새 단위가 코어 4cea75c와 맞는지, 벤더 시뮬레이터에서의 실행,
  `tools/dance/gemx/setup_gemx.sh`의 전체 설치(명령과 주소만 확인). 로봇 1.30의 CAN 드라이버 패치 여부는 확인하지 못했다.

### 알려진 문제

1. 시뮬레이션이 arm_3의 지연·넘침을 재현하지 못한다. 1.60 1배속에서 arm_3는 속도가 URDF의 1.2–1.4배, 제어기 기준 오차 0.10–0.11 rad,
   9 A 포화였고(2026-11-24), B2 시뮬레이션은 속도 1.00배, 오차 0.04 rad 이하다. 명시적 서보 모델은 보류(소유자 결정).
2. 2.84 s의 오른 그리퍼–가슴 간격: 실기 v15 1배 2.04 cm(정지선 2 cm), B2 시뮬레이션 2.37 cm(2.83 s). 쌍은 `link_torso_5`–
   `link_right_arm_5`이고, `link_right_arm_5` 캡슐이 arm_6와 닫힌 그리퍼를 담는다.
3. 재생의 토르소 토크: 실측 torso_1 610–627 N·m 대 시뮬레이션 443 N·m(−28 %), torso_0 510–536 N·m의 저주파 요동은 모델에 없다.
   정책의 torso_1 최대는 실측 541–562 대 479 N·m(−13 %)로 재현된다(`docs/urdf_update_plan.md` 11절의 8단계 표, 2026-11-27, 평가 지표
   1판). 실기 torso_1은 감속기 반복 정격 333 N·m 위에 0.5–0.9 s 머물고 순간 정격 647 N·m에 가깝다(2026-11-24).
4. 끝 1초 정지 구간에서 베이스가 밀린다: 실기 v15 1배 14.1 cm(2026-11-24), B2 시뮬레이션 v15 최대 16.0 cm(런타임에 보정 감쇠 기능
   없음). v17은 실기 3.9 cm, Isaac 4.7 cm로 줄었다. v15와 v17 모두 1배는 속도 정지선 2.0배에서만 완주를 확인했다.
5. arm_3·arm_5의 실제 중력 토크가 모델보다 크다(원인 미상).
6. crisp_v6는 구동 한계를 넘는다('기준 모션 실현성'). 기준 모션 성형만으로 실기의 9 A 포화가 없어질 것으로 보지 않는다('토크 한계
   두 가지'의 남은 한계, 아래 결정 1).
7. 구현하지 않음: 손끝 대응, 손목 3축 방향, 머리 충돌 캡슐. GEM-X 이동 거리 스케일(바닥 격자)은 미검증.
8. 로봇 코어의 버전과 관절 범위는 로봇에서 읽어 확인하지 않았다. 도구는 `urdf/core_joint_limits.json`의 범위를 쓰는데, 2026-12-15부터 코어 `v0.12.0`(rby1-sdk `v0.10.2`) 기준이라 기준 URDF의 범위 그대로다. `v0.12.0` 이전 코어의 로봇은 `torso_5` ±135°, `left_arm_6`·`right_arm_6` ±155°, `head_0`·`head_1` ±90°를 넘는 목표를 거부하므로, 그런 로봇에 올릴 모션은 이 범위 안인지 따로 확인해야 한다.
9. 기준 모션이 0프레임부터 속도를 갖는다(crisp_v8_heading: `left_arm_0` 1.10, `right_arm_0` 0.99, `right_arm_2` −0.92, `right_arm_3`
   −0.88 rad/s). 로봇은 정지에서 출발하므로 실기 v17의 ZMP 최소(0.04 s), 링크 최소 거리(0.11 s), `torso_1` 피크(0.43 s)가 모두 시작
   과도에 모인다(2026-12-11). 리타게터에 시작 도입 구간이 없다.
10. arm_3 속도가 URDF의 1.20배까지 넘는다(v17 실기). 기준 모션은 URDF 속도의 1.0배까지 쓰고 서보가 넘친다. 기본 속도 정지선 1.15에서는
    1배가 멈출 것으로 본다(미실행).
11. 실측 구동 토크 피크가 모델의 1.23–1.45배라서('정책 v16·v17 결과'), 토크 성형의 목표 0.85가 실기 피크의 여유를 보장하지 않는다.
    `torso_1`은 v17에서도 526–555 N·m로 순간 정격 647 N·m의 0.81–0.86이다.
12. `deploy/tools/analyze_dance_run.py`의 감속기 정격 대비 비율은 전류로 환산한 토크를 써서 실제 링크 토크보다 크게 나온다(측정 운동의
    링크 토크로는 `left_arm_3` 41.6 N·m, `torso_1` 249 N·m, 2026-12-11 분석). 고치지 않았다.
13. Model M v1.3: 손목 구동기 값이 임시 값이고 반복 피크 정격이 없으며, 런타임의 링크 거리 검사에 손 캡슐이 없다('Model M v1.3').

### 남은 소유자 결정

지금은 아래 기본값으로 진행한다.

1. **다음 기준 모션과 v18:** (a) 리타게터의 시작 도입 구간(정지에서 출발), (b) 베이스 ZMP 성형을 기본으로 켤지, (c) arm_3 기준 속도를
   URDF의 0.9배 정도로 낮출지, (d) 토크 성형에 관절별 실측 피크 계수를 넣을지, (e) chest 변형을 버릴지. 정하면 재학습한다.
   팔 명령 가속 한계는 2026-12-09에 arm_3 60 rad/s²로 정했다(리타게터, `rby1_drive_data.ACCELERATION_LIMIT`, 계약에 함께 적용).
2. Reach `ARM_TORQUE_LIMITS`를 110/54/31로 내릴지(지금은 설명만 고침).
3. Reach/Gear의 effort·armature·임피던스 값(이전 질량, 이전 arm_6 토크 상수)을 다음 재학습·재평가까지 유지할지.
4. 기본값: `--com-wheels` 끔, 기본 학습 모션 `test_groove_stance`, 팔 시뮬레이션 속도 클램프 상향 안 함, 명시적 서보 모델
   보류, 중력 몫 규칙 유지.
5. 머리 장착물 크기(머리 충돌 캡슐을 넣으려면 필요).
6. 로봇 1.30의 다음 실기: crisp_v8 재생 번들 1배, v17의 속도 정지선 1.4 실행, 짧은 확인(D1 드라이런의 슬립, 시작 자세와 다른
   자세에서 `--no-move-to-start` hold, 0.25배 `--no-base` 재생을 Ctrl-C 두 번과 ssh 종료로 끊기). arm_3가 반복 정격 위에 0.2 s
   머무는 것을 받아들일지도 정한다.
7. RUNBOOK의 제안 기준('다음 배속 조건', `[self_collision]` 뒤 hold 복구 절차).
8. 이 문서의 내부 기록(로봇 주소, `logs/` 경로, artifact 링크)의 공개 범위.

### 내부 기록 (배포 현황, 결과 파일)

- 로봇 1.30(Model M, UPC 192.168.1.30): 2026-12-02 런타임, `dance_upload_63-77_crisp_v17`, `dance_upload_63-77_crisp_v8_playback`
  (2026-12-11 설치). 시스템 파이썬에 rby1-sdk가 없어 `~/miniforge3/envs/umi/bin/python`으로 실행한다.
- 로봇 1.60(Model M, UPC 192.168.1.60): 2026-11-23 런타임, `dance_upload_63-77_crisp_v15`, `dance_upload_63-77_crisp_v6_playback`.
- 로봇 1.80(Model M, UPC 192.168.1.80): 2026-11-13 런타임, `dance_upload_63-77_crisp_v14`, `dance_upload_63-77_crisp_v4_playback`(두 번들은
  커밋 `2766e52`에 있음).
  이 런타임은 `urdf_velocity_limit`를 읽지 않으므로 v15를 올리지 않는다. 이 로봇에는 그때 함께 올린 RUNBOOK이 맞다.
- 로봇 1.40(Model A, UPC 192.168.1.40): 2026-11-04에 그때 런타임으로 이전 기준 모션의 재생 번들과 정책 `best_v1`을 `--no-base`로
  실행했다(RUNBOOK '검증 범위'). 지금 설치된 런타임과 번들은 확인하지 않았다.
- 2026-12-02 런타임은 로봇 1.30에만 있다. 2026-12-09 이후의 변경(관절별 가속 한계의 재생 번들 도구, `fake_rehearsal.py` 정리본)은 어느
  UPC에도 올리지 않았다(업로드는 별도 승인).
- 결과 파일(저장소에 없음): 평가 B1·B2는 `logs/eval_baseline/`(`B1_zero`, `B1_v15`, `B2_zero`, `B2_v15`, `README.txt`), 토크 성형 수치는
  `logs/dance_videos/upload_63-77/torque_limit/`(`compare.py`, `compare_2026-12-01.txt`).

## 개발 기록

날짜별 기록(2026-11-03부터, 당시 값)은 [history/dance_log.md](history/dance_log.md)에 있다. 현재 값으로 쓰지 않는다.

- 기록은 덧붙이기만 한다. 틀린 내용은 원문을 고치지 않고 날짜를 붙인 정정 절을 덧붙인다. 예외는 오래된 서술이 지금 사실처럼 읽히는
  곳 바로 뒤에 다는 `> →` 인용 줄(`> → 현재 상태 '<절>' (날짜): …`처럼 지금 값이 있는 곳을 가리킴)뿐이다.
- **같이 고치기:** '현재 상태'나 그 위의 절(단계와 명령, 설계 요약)이 설명하는 동작을 바꾸는 코드 변경은 같은 단계(같은 커밋)에서
  그 절을 고치고, 기록 파일 끝에 날짜를 붙인 절 하나(무엇을, 왜, 수치와 그 명령, [시뮬]/[실기]/[미실행])를 덧붙인다.
  '현재 상태'의 수치는 `tests/test_docs.py`가 고정한 블록에서 오거나 출처와 날짜를 단다. 고정한 블록이 코드와 어긋나면 랩 테스트가
  실패하고, 테스트가 출력한 블록을 붙여 넣는다. 런타임을 UPC에 올릴 때는 `deploy/RUNBOOK.md`를 함께 올린다.
- 지표 2판(S7 dcf2de9, 2026-12-02) 전의 Isaac 평가 수치(관절·키포인트·베이스 오차, 최대 속도, 제어기 오차, 캡슐 거리, ZMP)는 평가
  지표 1판이다. 지표 2판(`report_version` 2)으로 대체됐고 서로 비교하지 않는다('현재 상태'의 '평가와 내보내기').
- `logs/`, `deploy/runs/`, `~/` 아래 경로는 내부 기록이다. 저장소에는 없다(`.gitignore`).
