# MDP

- 이 문서는 `rby1_lab` 강화학습 환경에서 정책이 무엇을 보고(관측), 무엇을 내보내며(행동), 무엇으로 평가받는지(보상)를 그림과 수식으로 설명합니다.
- 2026-12-02 코드 기준입니다. 이후 변경 사항은 반영되지 않았을 수 있습니다.
- 댄스의 베이스 속도 관측, 오도메트리 잡음, 에피소드 시작, 스트림 명령 시각은 2026-12-02에 바뀌었고 다음 학습부터 적용됩니다. v15까지의 댄스 정책은 바뀌기 전 정의로 학습했습니다.
- 그림의 좌표계, 점, 선은 시뮬레이션 장면의 실제 값을 화면에 투영해 그렸습니다. 만드는 방법은 [그림 다시 만들기](#그림-다시-만들기)에 있습니다.

| 과제 | 환경 ID (`Rby1Lab-` 생략) | 로봇 | 관측 | 행동 | 정책 주기 | 토크 모델 |
|---|---|---|---|---|---|---|
| [1. Reach](#1-reach) | `Reach-RBY1-A`, `Reach-RBY1-M` | Model A / M | 28 | 7 | 50 Hz | Isaac Lab 위치 PD |
| | `Reach-RBY1-A-Bi`, `Reach-RBY1-M-Bi` (양팔) | Model A / M | 56 | 14 | 50 Hz | Isaac Lab 위치 PD |
| [2. 배포형 Reach](#2-배포형-reach) | `Deploy-Reach-RBY1-M` | Model M + 그리퍼 | 7 | 7 | 10 Hz | 위치 서보 |
| | `Deploy-Reach-RBY1-M-Impedance` | Model M + 그리퍼 | 7 | 7 | 10 Hz | 임피던스 드라이브 |
| [3. 기어 조립](#3-기어-조립) | `GearAssembly-RBY1-A`, `-ROS-Inference` | Model A + 그리퍼 | 21 | 7 | 30 Hz | 임피던스 드라이브 |
| | `GearAssembly-RBY1-A-CoreLaw` | Model A + 그리퍼 | 21 | 7 | 30 Hz | 임피던스 코어 법칙 |
| [4. 댄스](#4-댄스) | `Dance-RBY1-M` | Model M + 그리퍼 | 110 | 25 | 10 Hz | 위치 서보 |

## 표기

| 기호 | 뜻 |
|---|---|
| $`q,\ \dot q`$ | 관절 위치 [rad], 관절 속도 [rad/s] |
| $`a_t`$ | 정책이 $`t`$번째 결정에서 내는 행동 |
| $`q^{*}`$ | 행동으로 만든 관절 목표 위치 |
| $`\{X\}`$ | 좌표계 X. $`p^{X}`$는 $`\{X\}`$에서 본 위치 |
| $`\{EE\}`$ | 엔드 이펙터. 그리퍼를 단 배포형 Reach는 핑거 끝 중점, 그 밖의 과제는 손목 link_right_arm_6의 원점입니다. 자세는 둘 다 손목의 자세입니다 ([아래](#엔드-이펙터ee의-위치)) |
| $`e_p,\ e_\theta`$ | $`\{EE\}`$와 목표 사이의 위치 오차 [m], 자세 오차 [rad] |

# 로봇

![RB-Y1 Model A의 관절](figures/mdp/rby1_joints.png)

- 빨간 막대는 각 관절의 회전축입니다.
- 몸통은 torso_0~5, 팔은 right_arm_0~6과 left_arm_0~6, 머리는 head_0~1입니다. Model M은 베이스(바퀴)만 다릅니다.
- 팔 하나를 쓰는 과제의 관절 벡터는 오른팔 7개입니다.
  - $`q = [q_{right\_arm\_0},\ q_{right\_arm\_1},\ \dots,\ q_{right\_arm\_6}] \in \mathbb{R}^{7}`$

# 공통: 행동이 로봇을 움직이는 과정

모든 과제에서 정책은 토크가 아니라 **관절 목표 위치**를 냅니다. 목표는 아래 세 단계를 거쳐 토크가 됩니다.

## 1단계: 행동 → 관절 목표
- $`q^{*} = \mathrm{clip}\left(q_{anchor} + s\,a_t,\ q_{min},\ q_{max}\right)`$
- 행동에 배율 $`s`$를 곱해 기준 위치 $`q_{anchor}`$에 더하고, 관절 한계 안으로 자릅니다.

| 과제 | $`q_{anchor}`$ | $`s`$ [rad] | 행동이 0이면 |
|---|---|---|---|
| Reach, 배포형 Reach | $`q_{default}`$ (작업 자세) | 0.5 | 작업 자세를 유지 |
| 기어 조립 | $`q_{measured}`$ (현재 관절 위치) | 0.025 | 지금 자세를 유지 |
| 댄스 | $`q_{ref}(t)`$ (기준 동작) | 0.25 | 기준 동작을 그대로 재생 |

## 2단계: 관절 목표 → 기준 궤적
- 실제 RB-Y1 제어기는 받은 목표로 곧장 가지 않습니다. 속도와 가속도 한계 안에서 부드러운 기준 위치 $`p`$를 만들어 따라갑니다.
- 실기에 올릴 과제(배포형 Reach, 기어 조립, 댄스)는 같은 생성기를 환경에 넣었습니다. Reach는 이 단계가 없습니다.
- $`\dot p \leftarrow \dot p + \mathrm{clip}\left(v_{want} - \dot p,\ \pm a_{max}\Delta t\right),\quad p \leftarrow p + \dot p\,\Delta t`$
  - $`v_{want} = \mathrm{sgn}(q^{*} - p)\,\min\left(\sqrt{2a_{max}\lvert q^{*} - p\rvert},\ \tfrac{2\lvert q^{*} - p\rvert}{T_{min}},\ v_{max}\right)`$
  - 남은 거리에서 멈출 수 있는 속도까지만 내고, 가속도는 $`a_{max}`$를 넘지 않습니다.
- 위치 모드는 저역통과 필터를 한 번 더 거칩니다.
  - $`y \leftarrow y + \alpha\,(p - y),\quad \alpha = \frac{2\pi f_c\Delta t}{1 + 2\pi f_c\Delta t}`$

## 3단계: 기준 궤적 → 토크

| 토크 모델 | 토크 | 무엇을 흉내 내는가 |
|---|---|---|
| Isaac Lab 위치 PD | $`\tau = K(q^{*} - q) - D\dot q`$ | 없음. 목표를 PhysX 관절 드라이브가 바로 추종 |
| 위치 서보 | $`\tau = k_p(y - q) - k_d\dot q`$ | 실기 위치 모드 (모터 드라이버의 위치 제어) |
| 임피던스 드라이브 | $`\tau = K_d(p - q) + D_d(\dot p - \dot q)`$ | 실기 임피던스 모드를 PhysX 관절 드라이브 하나로 근사 |
| 임피던스 코어 법칙 | $`\tau = K e + \zeta\left(\sqrt{M}\sqrt{K} + \sqrt{K}\sqrt{M}\right)\dot e + \tau_I`$ | 실기 제어기의 임피던스 계산을 그대로 재현 ($`e = p - q`$) |

- 모든 토크는 관절별 한계 $`\pm\tau_{max}`$로 자릅니다.
- 배포형 과제는 로봇의 중력을 끕니다. 실기 제어기가 중력 보상 토크를 항상 더하기 때문입니다.
- 임피던스 모드에는 실기와의 차이를 대신하는 외란을 더합니다: $`\tau \leftarrow \tau + b - \delta\,g(q)`$ (일정한 편향 $`b`$, 중력 보상 오차 $`\delta \le 15\,\%`$).

# 1. Reach

![Reach의 목표와 오차](figures/mdp/reach.png)

- 오른팔 손목 link_right_arm_6의 좌표계 $`\{EE\}`$를 목표 자세 $`\{Goal\}`$에 맞추는 과제입니다.
- 목표는 로봇 바닥의 $`\{Base\}`$ 좌표계에서 정한 상자(그림 (a)의 하늘색) 안에서 4초마다 새로 뽑습니다.
- 물리 200 Hz, 정책 50 Hz, 에피소드 12초. 베이스는 고정입니다.
- Isaac Lab 기본 Reach 예제에 RB-Y1을 넣은 것으로, 학습 과정을 확인하는 용도입니다. 자세한 내용은 [reach_implementation.md](reach_implementation.md)에 있습니다.

## Observation

### Joint position
- $`q - q_{default} \in \mathbb{R}^{7}`$
- 작업 자세에서 얼마나 벗어났는지 (잡음 ±0.01 rad)

### Joint velocity
- $`\dot q \in \mathbb{R}^{7}`$
- 관절 속도 (잡음 ±0.01 rad/s)

### Pose command
- $`c = [p_{goal}^{base},\ \mathbf{q}_{goal}^{base}] \in \mathbb{R}^{7}`$
- $`\{Base\}`$에서 본 목표 위치(3)와 자세 쿼터니언(4)
- 위치 범위: x 0.20~0.35 m, y −0.35~−0.10 m, z 1.00~1.25 m

### Last action
- $`a_{t-1} \in \mathbb{R}^{7}`$
- 직전에 낸 행동

## Action
- $`a_t \in \mathbb{R}^{7},\quad q^{*} = q_{default} + 0.5\,a_t`$
- 오른팔 7개 관절의 목표 위치. Isaac Lab 위치 PD가 바로 추종합니다.

## Reward function

### Position tracking
- $`R_{pos} = e_p = \lVert p_{EE} - p_{goal} \rVert`$
- 손목 $`\{EE\}`$와 목표 사이 거리 (그림 (b)의 노란 선)

### Position tracking (fine)
- $`R_{pos}^{fine} = 1 - \tanh\left(\frac{e_p}{0.1}\right)`$
- 거리가 0이면 1, 멀수록 0에 가까워짐. 목표 근처에서 더 가까이 가도록 끌어당깁니다.

### Orientation tracking
- $`R_{ori} = e_\theta = \angle\left(\mathbf{q}_{goal}\,\mathbf{q}_{EE}^{-1}\right)`$
- 손목 자세를 목표 자세로 돌리는 데 필요한 회전 각도 (그림 (b)의 $`e_\theta`$)

### Action rate
- $`R_A = \sum (a_t - a_{t-1})^2`$
- 행동이 급하게 바뀌는 것에 대한 벌점

### Action magnitude
- $`R_{\lvert A\rvert} = \sum a_t^2`$
- 작업 자세에서 멀리 벗어나는 것에 대한 벌점

### Joint velocity
- $`R_{\dot q} = \sum \dot q^2`$
- 관절이 빠르게 움직이는 것에 대한 벌점

### Sum of reach rewards
- $`R_{reach} = -0.2R_{pos} + 0.1R_{pos}^{fine} - 0.1R_{ori} - w_A R_A - 0.005R_{\lvert A\rvert} - w_{\dot q}R_{\dot q}`$
- $`w_A`$와 $`w_{\dot q}`$는 $`10^{-4}`$에서 시작해 학습 4500스텝 뒤 0.005와 0.001로 커집니다. 처음에는 자유롭게 움직이며 배우고, 나중에 부드럽게 다듬기 위해서입니다.
- 에피소드는 시간 초과로만 끝납니다. Isaac Lab 기본 예제의 성공 보너스와 성공 종료는 뺐습니다.

### 양팔 Reach (`-Bi`)
- 팔마다 위 관측, 행동, 보상을 하나씩 둡니다. 보상은 두 팔의 합입니다.

# 2. 배포형 Reach

![배포형 Reach의 목표와 관측](figures/mdp/deploy_reach.png)

- 같은 Reach 과제를 **실기에서 그대로 도는 정책**으로 학습하는 환경입니다. 실기 제어기의 궤적 생성기와 서보를 재현합니다.
- 목표는 상자가 아니라 도달 가능한 자세 뱅크(그림의 하늘색 점)에서 8초마다 뽑습니다.
- 물리 250 Hz, 정책 10 Hz, 에피소드 24초. Model M에 그리퍼를 달았습니다.
- $`\{EE\}`$는 그리퍼의 핑거 끝 중점입니다. 손목 link_right_arm_6에서 공구 축(−z)으로 26.16 cm 떨어진 점이고, 자세는 손목과 같습니다 (그림의 흰 점선).
- 자세 뱅크도 이 점 기준으로 만들고, 그리퍼를 감싼 캡슐까지 자기 충돌을 검사합니다.

## Observation

### Pose command (torso frame)
- $`c^{torso_5} = [p_{goal}^{torso_5},\ \mathbf{q}_{goal}^{torso_5}] \in \mathbb{R}^{7}`$
- 팔이 달린 링크 link_torso_5의 좌표계 $`\{torso_5\}`$에서 본 목표 위치와 자세 (그림의 하늘색 점선)
- 관측은 이것 하나입니다. 관절 위치, 관절 속도, 직전 행동은 보지 않습니다.
  - 관절 상태를 보는 정책은 실기 제어기 바깥에 피드백 루프를 하나 더 만듭니다. 그렇게 학습한 정책은 팔이 목표 주변을 맴돌거나 수 cm 떨어진 곳에 멈췄습니다.
  - 그래서 정책은 "목표가 어디인가"만 보고 관절 목표를 내고, 거기까지 가는 일은 제어기에 맡깁니다.

## Action
- $`a_t \in \mathbb{R}^{7},\quad q^{*} = q_{default} + 0.5\,a_t`$
- 그다음 과정은 모드에 따라 다릅니다.

| 환경 | 2단계: 기준 궤적 | 3단계: 토크 |
|---|---|---|
| `Deploy-Reach-RBY1-M` | 생성기 ($`v_{max}`$ 0.5 rad/s, $`a_{max}`$ 2 rad/s², $`T_{min}`$ 0.1 s) + 필터 ($`f_c`$ 5 Hz) | 위치 서보 |
| `Deploy-Reach-RBY1-M-Impedance` | 생성기, 100 Hz 명령, 전달 지연 4~14 ms | 임피던스 드라이브 (명령 강성 900 / 900 / 900 / 500 / 500 / 500 / 1000 N·m/rad) |

## Reward function

<img src="figures/mdp/deploy_reach_reward.png" width="900" alt="배포형 Reach의 추종 보상">

### Position tracking
- $`R_{pos} = e_p`$
- $`R_{pos}^{0.1} = 1 - \tanh\left(\frac{e_p}{0.1}\right),\quad R_{pos}^{0.02} = 1 - \tanh\left(\frac{e_p}{0.02}\right)`$
- 폭 10 cm 커널은 멀리서부터 끌어오고, 폭 2 cm 커널은 마지막 몇 cm에서만 커집니다(위 그림 왼쪽의 주황 선). 두 번째 커널이 없으면 목표 수 cm 앞에서 보상이 거의 평평해져 오차가 남습니다.

### Orientation tracking
- $`R_{ori} = e_\theta`$
- $`R_{ori}^{0.2} = 1 - \tanh\left(\frac{e_\theta}{0.2}\right),\quad R_{ori}^{0.05} = 1 - \tanh\left(\frac{e_\theta}{0.05}\right)`$
- 위치와 같은 구조입니다. 목표 근처에서 1 cm와 약 3°가 같은 값이 되도록 무게를 맞췄습니다.

### Joint limit proximity
- $`R_{lim} = \sum_i \max\left(0,\ 0.05 - d_i\right)^2,\quad d_i = \min\left(q_i - q_{i,min},\ q_{i,max} - q_i\right)`$
- $`d_i`$는 관절 $`i`$가 가까운 쪽 한계까지 남은 각도입니다. 0.05 rad 안으로 들어가면 벌점을 줍니다.
- 팔은 관절이 7개라 같은 자세를 여러 관절 조합으로 만들 수 있습니다. 그중 한계에서 먼 조합을 고르게 합니다.

### Sum of deploy reach rewards
- $`R_{deploy} = -1.0R_{pos} + 0.6R_{pos}^{0.1} + 0.6R_{pos}^{0.02} - 0.5R_{ori} + 0.4R_{ori}^{0.2} + 0.3R_{ori}^{0.05} - 5R_{lim} - w_A R_A - w_{\dot q}R_{\dot q}`$
- $`R_A`$와 $`R_{\dot q}`$는 Reach와 같은 항이고, 가중치는 3000스텝에 걸쳐 커집니다.
- 행동 크기 벌점 $`R_{\lvert A\rvert}`$는 뺐습니다. 뱅크의 목표는 작업 자세에서 멀어, 이 벌점이 있으면 목표에 덜 가는 쪽이 이득이 됩니다.

# 3. 기어 조립

![기어 조립 장면과 키포인트](figures/mdp/gear.png)

- 그리퍼로 쥔 기어를 받침의 축에 끼우는 과제입니다 (그림 (a)). Isaac Lab의 UR10e 기어 조립 예제를 RB-Y1 Model A로 옮겼습니다.
- 에피소드마다 기어 종류(3가지), 받침 위치, 쥔 위치가 바뀝니다. 기어는 쥔 채로 시작합니다.
- 물리 120 Hz(`-CoreLaw`는 240 Hz), 정책 30 Hz, 에피소드 6.66초. 자세한 내용은 [gear_assembly_implementation.md](gear_assembly_implementation.md)에 있습니다.

## Observation

### Joint position
- $`q \in \mathbb{R}^{7}`$
- 오른팔 관절 위치. 에피소드마다 ±0.2°의 일정한 오프셋을 더해, 실기의 엔코더 오차와 팔 처짐을 대신합니다.

### Joint velocity
- $`\dot q \in \mathbb{R}^{7}`$

### Shaft pose
- $`p_{shaft} \in \mathbb{R}^{3},\quad \mathbf{q}_{shaft} \in \mathbb{R}^{4}`$
- 기어를 끼울 축의 위치와 자세. 실기에서는 인식으로 얻는 값이라 ±5 mm, ±2°의 오차를 넣습니다.

### 비평자(critic)만 보는 것
- 그리퍼 손가락 관절, 기어의 실제 위치와 자세. 잡음 없이 32차원입니다.
- 정책은 실기에서 얻을 수 있는 값만 보고, 학습 중 가치 추정에만 정답에 가까운 정보를 씁니다.

## Action
- $`a_t \in \mathbb{R}^{7},\quad q^{*} = q_{measured} + 0.025\,a_t`$
- 현재 관절 위치에 작은 증분을 더하는 명령입니다 (행동 1이 약 1.4°). 접촉 중에 목표가 크게 튀지 않습니다.
- 이후 임피던스 모드의 생성기(100 Hz 명령, 지연 4~14 ms)와 토크 모델을 거칩니다. 임피던스 제어라 팔이 접촉 힘에 맞춰 물러납니다.

## Reward function

### Keypoint distance
- $`k_i = p + R\,(0.15\,o_i),\quad o_i \in \{0,\ \pm e_x,\ \pm e_y,\ \pm e_z\}`$
- $`d_{kp} = \frac{1}{7}\sum_{i=1}^{7}\lVert k_i^{gear} - k_i^{base} \rVert`$
- 기어와 받침의 좌표계에 각각 원점과, 축 방향으로 ±15 cm 떨어진 점 6개를 둡니다 (그림 (b)의 주황 점과 하늘색 점). $`d_{kp}`$는 짝끼리의 평균 거리입니다.
- 기어의 좌표계 원점은 끼워졌을 때 받침의 원점과 겹치도록 정해져 있습니다. 그래서 $`d_{kp} = 0`$이 조립 완료입니다.
- 점들이 원점에서 떨어져 있으므로, 위치가 맞아도 기어가 기울면 $`d_{kp}`$가 커집니다. 위치와 자세 오차를 한 숫자로 봅니다.

### Keypoint kernel
- $`\kappa_a(d) = \frac{1}{e^{a d} + b + e^{-a d}},\quad R_{kp}^{exp} = \kappa_{50}(d_{kp}) + \kappa_{300}(d_{kp}),\quad b = 10^{-4}`$
- 거리가 0일 때 가장 크고 멀어지면 0이 되는 종 모양 보상입니다. $`\kappa_{50}`$은 수 cm 범위에서, $`\kappa_{300}`$은 마지막 1 cm에서 작동합니다.

<img src="figures/mdp/gear_reward.png" width="560" alt="기어 조립의 키포인트 보상">

### Joint limit proximity
- $`R_{lim} = \sum_i \max\left(0,\ 0.15 - d_i\right)^2`$
- 배포형 Reach와 같은 항이고 여유만 0.15 rad로 넓습니다.

### Termination
- $`R_{term} = \mathbf{1}\left[\text{gear dropped} \lor \text{gear tilted}\right]`$
- 기어가 그리퍼에서 15 cm 넘게 떨어지거나 roll·pitch가 15°를 넘으면 에피소드가 끝나고, 그때 한 번 벌점을 받습니다.

### Sum of gear assembly rewards
- $`R_{gear} = -1.5\,d_{kp} + 1.5R_{kp}^{exp} - 5\times10^{-6}R_A - R_{lim} - 2R_{term}`$

# 4. 댄스

![댄스의 추종 오차와 균형](figures/mdp/dance.png)

- 사람의 춤을 로봇에 맞게 바꾼 기준 동작(상체 22관절 + 베이스 이동)을 넘어지지 않고 따라 하는 과제입니다.
- 행동이 0이면 로봇은 기준 동작을 그대로 재생합니다. 정책은 균형을 잡고 오차를 줄이는 **보정**만 배웁니다.
- 그림은 차이가 보이도록 일정한 행동을 일부러 준 상태입니다. (a)의 흰 점선이 기준 동작, 주황 선이 실제 자세입니다.
- 물리 250 Hz, 정책 10 Hz, 에피소드 10초. 자세한 내용은 [dance_pipeline.md](dance_pipeline.md)에 있습니다.
- 에피소드는 기준 동작의 임의 시각(끝까지 2초 이상 남은 곳)에서 그 시각의 기준 자세·속도로 시작합니다(관절 위치 잡음 ±0.05 rad).
  실기 로봇은 정지 상태에서 시작합니다.
- 기준 동작은 `env.commands.motion.motion_file`로 정합니다. 기본값 `test_groove_stance.npz`는 합성 테스트 동작입니다.
- 시작할 때 기준 동작을 관절 명령의 한계(목표를 자르는 범위인 관절 범위의 가운데 95 %, 속도 한계, 가속 한계)와 대조해 넘는 곳을 경고합니다
  (`reference_check`: `warn` 경고, `error` 시작 거부, `off` 검사 안 함). 기준 동작은 자르지 않으므로, 한계를 넘는 기준은 로봇이 낼 수 없는 동작을 보상합니다.

## Observation

### Motion phase
- $`[\phi,\ \sin 2\pi\phi,\ \cos 2\pi\phi],\quad \phi = t / T`$
- 동작의 어디쯤에 있는지 (0~1)

### Reference joint window
- $`q_{ref}(t + \Delta) - q_{default},\quad \Delta \in \{0,\ 0.1,\ 0.2,\ 0.5\}\ \mathrm{s}`$ (22 × 4 = 88)
- 지금과 0.5초 뒤까지의 기준 관절 위치. 앞으로 올 동작을 미리 보고 대비하게 합니다.

### Base pose error
- $`[\Delta x,\ \Delta y,\ \sin\Delta\psi,\ \cos\Delta\psi]`$
- 실제 베이스 $`\{Base\}`$에서 본 기준 베이스 $`\{Base_{ref}\}`$의 위치와 방향 (그림 (b)의 하늘색)
- 실기에서는 바퀴 오도메트리로 구하는 값이라, 정책 관측에만 측정 잡음(네 성분에 균등 ±0.01, 위치에 가우시안 1 cm)을 넣습니다.
  이 잡음은 관측 항의 잡음 모델이라 관측 잡음을 끄면(`enable_corruption=False`) 함께 꺼집니다. 비평자와 평가·내보내기·롤아웃 기록에는 없습니다.

### Base velocity
- $`v_b = \left[R(-\psi_t)\,\frac{p_t - p_{t-1}}{0.1},\ \frac{\mathrm{wrap}(\psi_t - \psi_{t-1})}{0.1}\right]`$ (3), 기준 속도 $`v_b^{ref}(t + \Delta)`$ (3 × 4 = 12)
  - $`p_t,\ \psi_t`$는 결정 $`t`$의 베이스 위치와 방향, $`p_{t-1},\ \psi_{t-1}`$은 한 결정(0.1초) 전의 값입니다. 위치 변화는 지금 방향의 $`\{Base\}`$로 돌립니다.
- 한 결정 동안의 베이스 자세 차분이고, 실기 런타임이 오도메트리로 계산하는 정의와 같습니다(잡음 균등 ±0.03).
  에피소드의 첫 관측은 시작 상태의 속도입니다(실기에서는 정지 상태라 0).
- v15까지는 시뮬레이터의 순간 속도로 학습했습니다(`source=instantaneous`). 번들 계약의 `base_velocity_source`가 정책이 받을 정의를 적습니다.
- 앞의 기준 속도는 베이스가 앞으로 어떻게 움직일지 미리 보게 합니다.

### 정책이 보지 않는 것
- 관절 위치, 관절 속도, 직전 행동은 비평자만 봅니다.
- 직전 행동을 넣으면 정책이 자기 출력만 되먹이는 루프가 생깁니다. 이전 버전에서는 이 때문에 torso_5의 목표가 결정마다 번갈아 튀었습니다.

## Action
- 관절: $`q^{*} = q_{ref}(t) + 0.25\,a_j,\quad a_j \in \mathbb{R}^{22}`$
- 베이스: $`v^{*} = v_b^{ref}(t) + (0.3,\ 0.3,\ 0.5) \circ a_b,\quad a_b \in \mathbb{R}^{3}`$ [m/s, m/s, rad/s]
- 관절 목표는 생성기($`f_c`$ 10 Hz 필터)와 위치 서보를 거칩니다. 베이스 속도는 가속 한계와 바퀴 속도 한계(180 rpm) 안으로 줄입니다.
- 위 두 식은 결정의 목표이고, 실기처럼 100 Hz로 보내는 명령은 결정 안에서 보간합니다. $`t`$는 결정의 명령 시각, $`k = 0, \dots, 9`$는 결정 안의 명령 순서입니다.
  - $`q^{*}_k = q_{ref}(t + 0.01k) + 0.25\left(a_{j,t-1} + \tfrac{k}{10}(a_{j,t} - a_{j,t-1})\right)`$: 관절 명령은 자기 전송 시각보다 한 결정 앞의 기준을 씁니다.
  - $`v^{*}_k = v_b^{ref}(t - 0.1 + 0.01k) + (0.3,\ 0.3,\ 0.5) \circ \left(a_{b,t-1} + \tfrac{k}{10}(a_{b,t} - a_{b,t-1})\right)`$: 베이스 명령은 자기 전송 시각의 기준 속도를 씁니다.
  - 각 명령은 공칭 전송 시각(10 ms 간격) 기준으로 계산하고, 그 시각 이후 첫 물리 스텝(4 ms 간격)에서 보냅니다. 런타임과 같은 값이 최대 한 물리 스텝 늦게 나가는 셈입니다. 관절 명령은 제어기에 닿기까지 에피소드마다 0~19 ms의 지연을 둡니다(베이스 명령은 지연 없음).
- 에피소드를 움직이는 기준 위에서 시작하므로, 제어기 생성기는 리셋 때 관절의 측정 속도로 한 결정 동안 미끄러지며 시작합니다(`start_moving`, 명령 속도 한계로 자름).
  첫 명령은 그 움직임에서 다시 계획합니다. 이 처리가 없으면 시작마다 생성기가 정지 상태에서 출발해 관절에 제동이 걸리는데, 정지 상태에서 시작하는 실기에는 없는 과도 현상입니다.

## Reward function

### Joint tracking
- $`R_q = \exp\left(-\frac{1}{22}\sum_j \frac{(q_j - q_{ref,j})^2}{0.15^2}\right),\quad R_{\dot q} = \exp\left(-\frac{1}{22}\sum_j \frac{(\dot q_j - \dot q_{ref,j})^2}{1.0^2}\right)`$
- 관절 위치와 속도가 기준 동작과 같으면 1, 벗어날수록 0에 가까워집니다.

### Keypoint tracking
- $`R_{kp} = \exp\left(-\frac{1}{6}\sum_k \frac{\lVert p_k - p_k^{ref} \rVert^2}{0.07^2}\right)`$
- 몸의 6개 점(link_torso_5, link_right_arm_3, link_right_arm_6, link_left_arm_3, link_left_arm_6, link_head_1)이 기준 위치에 있는지 봅니다 (그림 (a)의 주황 점과 흰 점).
- 관절 각도가 조금씩 틀리면 몸통에서 먼 손목·머리에서는 크게 벌어집니다. 이 항은 몸의 실제 위치가 맞는지를 직접 봅니다.

### Base tracking
- $`R_{base} = \exp\left(-\frac{\Delta x^2 + \Delta y^2}{0.15^2} - \frac{\Delta\psi^2}{0.2^2}\right),\quad R_v = \exp\left(-\frac{\lVert v_b - v_b^{ref} \rVert^2}{0.3^2}\right)`$
- 베이스의 위치, 방향, 속도가 기준 동작을 따라가는지 봅니다.

### Balance
- $`S_{ZMP} = 1 - \min\left(\frac{\max(0,\ 0.05 - d)^2}{0.10^2},\ 1\right)`$
- ZMP는 로봇의 무게와 움직임이 바닥을 누르는 힘의 중심점입니다. 이 점이 바퀴가 만드는 지지 영역 $`\mathcal{S}`$ 밖으로 나가면 로봇이 기울기 시작합니다.
- $`d`$는 ZMP에서 지지 영역의 가장 가까운 변까지의 거리입니다 (그림 (b)). 5 cm 이상 안쪽이면 1점이고, 모자란 만큼 제곱으로 줄어 경계 밖 5 cm에서 0점이 됩니다.
- 여러 변에 동시에 가까우면 모자란 거리의 제곱을 더하고, 최근 측정 구간 중 가장 나쁜 값을 씁니다.

<img src="figures/mdp/dance_balance.png" width="560" alt="댄스의 균형 점수">

### Penalties

| 항 | 수식 | 뜻 |
|---|---|---|
| Action rate | $`R_A = \sum (a_t - a_{t-1})^2`$ | 행동이 급하게 바뀜 |
| Action acceleration | $`R_{A2} = \sum (a_{j,t} - 2a_{j,t-1} + a_{j,t-2})^2`$ | 관절 행동의 변화율이 바뀜. 관절 목표 속도가 계단처럼 튀는 것을 막음 |
| Joint velocity limit | $`R_{vel} = \sum \max(0,\ \lvert\dot q\rvert - v_{lim})^2`$ | 관절 속도가 명령 속도 한계 $`v_{lim}`$(팔은 URDF 값, 토르소·머리는 그 약 0.9배)를 넘음. 팔은 시뮬레이터가 URDF 속도에서 자르므로 이 항이 0이고, 실기에서 본 right_arm_3·left_arm_3의 URDF 속도 넘침도 재현하지 않음 |
| Self collision | $`R_{col} = \sum \max(0,\ 0.04 - d_{cap})^2`$ | 로봇 링크끼리 4 cm 안으로 접근 ($`d_{cap}`$: 링크를 감싼 캡슐 사이 거리, 아래 표) |
| Base acceleration | $`R_{acc} = \sum \dot v_b^2`$ | 베이스가 급하게 가감속 |
| Controller tracking | $`R_{ctrl} = \sum \max(0,\ \lvert y - q\rvert - 0.1)^2`$ | 관절이 제어기 기준에서 0.1 rad 넘게 벗어남 (실기는 0.2 rad에서 정지) |

$`d_{cap}`$는 URDF의 충돌 캡슐(로봇 자신의 충돌 검사와 리타게터가 쓰는 모양) 사이의 거리입니다. 시뮬레이터의 자체 충돌은 꺼져 있습니다(에셋의 충돌 형상이 정지 자세에서도 겹침).

| 범위 | 링크 |
|---|---|
| 캡슐 17개 | link_torso_0, 1, 2, 4, 5, link_right_arm_0~5, link_left_arm_0~5 |
| 손목과 그리퍼 | link_*_arm_5 캡슐(반지름 7.5 cm)이 손목 link_*_arm_6, 공구 플랜지 ee_*, 닫힌 그리퍼의 핑거 끝까지 감쌈 |
| 덮지 않음 | 머리(link_head_*), 베이스와 바퀴, link_torso_3, 열린 그리퍼의 손가락 |

- 검사하는 쌍은 92개입니다. 같은 링크, 부모와 자식, 팔 링크가 없는 쌍, 한 팔의 링크끼리, link_*_arm_0·1과 link_torso_5(구조상 가슴 캡슐 안에 있음)의 쌍은 뺍니다.
- 머리나 베이스 가까이 간 손은 벌점도 종료도 받지 않습니다.

### Sum of dance rewards
- $`R_{dance} = 2.0R_q + 0.3R_{\dot q} + 1.5R_{kp} + 1.0R_{base} + 0.5R_v + 5S_{ZMP} - 0.1R_A - 0.6R_{A2} - R_{vel} - 1000R_{col} - 0.005R_{acc} - 50R_{ctrl}`$
- 균형 점수의 최댓값 5는 추종 보상의 합(5.3)과 비슷하게 맞췄습니다.

### Termination
- 시간 초과 또는 동작이 끝남
- 베이스 오차 0.5 m 또는 0.8 rad 초과, 관절 오차 0.8 rad 초과
- 제어기 추종 오차 0.2 rad 초과, 링크끼리 2 cm 안으로 접근

# 엔드 이펙터(EE)의 위치

| 과제 | EE | 손목 원점에서 (−z) |
|---|---|---|
| 배포형 Reach (`Deploy-Reach-RBY1-M`, `-Impedance`) | 그리퍼 핑거 끝 중점 | 26.16 cm |
| Reach, 양팔 Reach | 손목 `link_right_arm_6` (`link_left_arm_6`) 원점 | 0 |
| 기어 조립, 댄스 | EE를 보상에 쓰지 않음 | — |

손목 링크의 원점은 right_arm_6 관절 축 위에 있고, 그리퍼 쪽은 이 좌표계의 −z 방향입니다.

| 위치 | 손목 원점에서의 거리 (−z) | 출처 |
|---|---|---|
| link_right_arm_6 | 0 | |
| ee_right (그리퍼 장착면, SDK의 툴 프레임) | 12.61 cm | rby1-sdk URDF v1.2, 고정 관절 `tool_right` |
| ee_finger_r1, ee_finger_r2 원점 | 20.11 cm | 같은 URDF, `ee_right`에서 7.5 cm |
| 핑거 끝 중점 (닫힌 상태) | 26.16 cm | 핑거 메시 끝 (`ee_right`에서 13.55 cm), `RBY1_GRIPPER_TCP_OFFSET` |

- 배포형 Reach는 명령 항 `PoseBankCommand`의 `body_offset`으로 이 점을 지정합니다. 위치 보상과 오차 지표는 이 점으로, 자세 보상은 손목 자세로 계산합니다.
- 실기 런타임은 번들 계약 버전 5의 `command.body_offset`으로 같은 점을 계산합니다. 버전 2·3 번들(손목 기준)도 그대로 읽고, 목표 시퀀스 파일이 번들과 다른 점 기준이면 거부합니다.
- 기어 조립의 보상은 기어와 받침의 키포인트로 계산하므로 EE 위치와 무관합니다. EE는 쥐는 자세 계산과 놓침 판정에만 쓰고, 쥐는 위치 오프셋도 손목 기준으로 정해져 있습니다.
- 손목 기준으로 학습한 이전 정책의 실기 결과(평균 0.65 cm, 2.8°)는 손목 기준 값입니다. 핑거 끝에서는 자세 오차 2.8°가 26 cm 팔 길이로 최대 약 1.3 cm를 더할 수 있습니다 (계산값, 측정하지 않음).

# 그림 다시 만들기

```bash
for scene in joints reach deploy_reach gear dance; do
    uv run --extra isaacsim python scripts/render_mdp_figures.py --scene $scene
done
uv run --extra isaacsim python tools/docs/annotate_mdp_figures.py
```

- `scripts/render_mdp_figures.py`는 환경을 하나 만들어 장면을 렌더링하고, 좌표계·키포인트·관절이 이미지의 어디에 찍히는지를 JSON으로 `logs/mdp_figures/`에 저장합니다.
- `tools/docs/annotate_mdp_figures.py`는 그 좌표로 화살표와 라벨을 그리고 보상 곡선을 그려 `docs/figures/mdp/`에 씁니다. Isaac Sim 없이 돌아가므로 라벨만 고칠 때는 이것만 다시 실행하면 됩니다.
- **처음 받은 저장소에서는 렌더링부터 합니다.** `logs/`는 git에 없으므로(내부 기록, 저장소에 없음) 새로 받은 저장소에는 `logs/mdp_figures/`가 없습니다. 이 상태에서 주석 단계만 실행하면 장면 그림은 `skipped <장면> (not rendered)`로 건너뛰고 보상 곡선 그림 3개만 다시 그립니다. 위 `for` 루프의 `scripts/render_mdp_figures.py --scene <장면>`을 먼저 실행합니다(Isaac Sim 필요). 한 장면만 고칠 때는 그 장면만 렌더링하면 됩니다.

```bash
# 예: 배포형 Reach 장면 그림(deploy_reach.png)만 다시 만들기. 보상 곡선 그림은 --scene 없이 실행할 때만 그린다
uv run --extra isaacsim python scripts/render_mdp_figures.py --scene deploy_reach
uv run --extra isaacsim python tools/docs/annotate_mdp_figures.py --scene deploy_reach
```
