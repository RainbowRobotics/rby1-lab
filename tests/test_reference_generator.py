# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The batched torch generator of the training action term agrees with the runtime's NumPy port, and the action terms
stream their commands on the runtime's clock: on the physics step of each command's time, computed for that time. The
dance term starts the generator with the joints' velocity when an episode starts on a moving reference."""

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "deploy"))

from rby1_reach_runtime.dance_contract import DanceMotion as RuntimeMotion  # noqa: E402
from rby1_reach_runtime.dance_session import limit_wheel_speed  # noqa: E402
from rby1_reach_runtime.reference_model import TrapezoidalMotionGenerator  # noqa: E402

from rby1_lab.assets import RBY1_LAB_ASSETS_DIR  # noqa: E402
from rby1_lab.tasks.reach.mdp.reference_generator import (  # noqa: E402
    TrapezoidalGenerator,
    stream_fraction,
    stream_tick,
)


@pytest.mark.unit
@pytest.mark.parametrize("minimum_time", [0.01, 0.1])
def test_torch_generator_matches_numpy_port(minimum_time):
    rng = np.random.default_rng(0)
    cases, joints = 200, 7
    position = rng.uniform(-1.0, 1.0, (cases, joints))
    velocity = rng.uniform(-0.7, 0.7, (cases, joints))
    # mix of large moves, small moves and joints already at their target
    target = position + rng.choice([0.0, 0.002, 0.05, 0.6], (cases, joints)) * rng.choice([-1.0, 1.0], (cases, joints))
    velocity[rng.random((cases, joints)) < 0.3] = 0.0
    v_lim, a_lim = 0.5, 2.0

    generator = TrapezoidalGenerator(cases, joints, "cpu")
    generator.coeffs = generator.coeffs.double()
    generator.target = generator.target.double()
    generator.total_time = generator.total_time.double()
    as_t = lambda a: torch.as_tensor(a, dtype=torch.float64)  # noqa: E731
    generator.update(slice(None), as_t(position), as_t(velocity), as_t(target), v_lim, a_lim, minimum_time)

    for case in range(cases):
        port = TrapezoidalMotionGenerator()
        port.update(position[case], velocity[case], target[case], v_lim, a_lim, minimum_time)
        assert generator.total_time[case].item() == pytest.approx(port.total_time, abs=1e-9)
        for t in (0.002, 0.01, 0.05, 0.2, 0.5, port.total_time * 0.97, port.total_time + 0.01):
            p_ref, v_ref = port.at_time(t)
            p, v = generator.at_time(torch.full((cases,), t, dtype=torch.float64))
            # the controller's bisection stops within 1e-5 s of the total time; the torch generator
            # solves for the velocity it converges to. Over 2000 random cases the two differ by at most
            # 2.8e-6 rad and 5.6e-5 rad/s, far below the 0.02 deg agreement with the robot.
            np.testing.assert_allclose(p[case].numpy(), p_ref, atol=1e-5)
            np.testing.assert_allclose(v[case].numpy(), v_ref, atol=1e-4)


@pytest.mark.unit
def test_generator_synchronizes_joints_and_respects_limits():
    generator = TrapezoidalGenerator(1, 3, "cpu")
    start = torch.zeros(1, 3)
    target = torch.tensor([[0.5, 0.1, -0.02]])
    generator.update(slice(None), start, torch.zeros(1, 3), target, 0.5, 2.0, 0.1)
    total = generator.total_time.item()
    assert total == pytest.approx(0.5 / 0.5 + 0.5 / 2.0, rel=1e-6)  # slowest joint at the limits
    times = torch.linspace(0.0, total, 400)
    positions = torch.stack([generator.at_time(t.reshape(1))[0][0] for t in times])
    velocities = torch.stack([generator.at_time(t.reshape(1))[1][0] for t in times])
    assert velocities.abs().max() <= 0.5 + 1e-6
    # every joint arrives together and is monotonic on the way
    np.testing.assert_allclose(positions[-1].numpy(), target[0].numpy(), atol=1e-6)
    halfway = positions[200] / target[0]
    assert float(halfway.max() - halfway.min()) < 0.05


@pytest.mark.unit
def test_generator_accepts_per_joint_limits():
    """Per-joint velocity and acceleration limits, as the robot's commands carry them, match the NumPy port."""
    rng = np.random.default_rng(1)
    cases, joints = 50, 5
    position = rng.uniform(-1.0, 1.0, (cases, joints))
    velocity = rng.uniform(-0.5, 0.5, (cases, joints))
    target = position + rng.uniform(-0.8, 0.8, (cases, joints))
    v_lim = np.array([0.5, 1.0, 2.0, 3.0, 6.0])
    a_lim = np.array([2.0, 4.0, 5.0, 10.0, 10.0])

    generator = TrapezoidalGenerator(cases, joints, "cpu")
    for name in ("coeffs", "target", "total_time"):
        setattr(generator, name, getattr(generator, name).double())
    as_t = lambda a: torch.as_tensor(a, dtype=torch.float64)  # noqa: E731
    generator.update(slice(None), as_t(position), as_t(velocity), as_t(target), as_t(v_lim), as_t(a_lim), 0.05)

    for case in range(cases):
        port = TrapezoidalMotionGenerator()
        port.update(position[case], velocity[case], target[case], v_lim, a_lim, 0.05)
        assert generator.total_time[case].item() == pytest.approx(port.total_time, abs=1e-9)
        for t in (0.01, 0.1, 0.3, port.total_time * 0.9, port.total_time + 0.01):
            p_ref, v_ref = port.at_time(t)
            p, v = generator.at_time(torch.full((cases,), t, dtype=torch.float64))
            np.testing.assert_allclose(p[case].numpy(), p_ref, atol=1e-5)
            np.testing.assert_allclose(v[case].numpy(), v_ref, atol=1e-4)
    # every joint stays under its own velocity limit
    times = torch.linspace(0.0, float(generator.total_time.max()), 300, dtype=torch.float64)
    peak = torch.stack([generator.at_time(t.expand(cases))[1].abs().amax(dim=0) for t in times]).amax(dim=0)
    assert bool((peak <= as_t(v_lim) + 1e-6).all())


@pytest.mark.unit
def test_generator_synchronizes_each_group_separately():
    """Joints of one group share a total time; each group matches a NumPy generator of its own."""
    rng = np.random.default_rng(2)
    cases = 50
    groups = np.array([0, 0, 0, 1, 1, 2])
    position = rng.uniform(-1.0, 1.0, (cases, groups.size))
    velocity = rng.uniform(-0.5, 0.5, (cases, groups.size))
    target = position + rng.uniform(-0.8, 0.8, (cases, groups.size))
    v_lim = np.array([0.5, 1.0, 2.0, 3.0, 6.0, 2.0])
    a_lim = np.array([2.0, 4.0, 5.0, 10.0, 10.0, 5.0])

    generator = TrapezoidalGenerator(cases, groups.size, "cpu", groups=torch.as_tensor(groups))
    for name in ("coeffs", "target", "total_time"):
        setattr(generator, name, getattr(generator, name).double())
    as_t = lambda a: torch.as_tensor(a, dtype=torch.float64)  # noqa: E731
    generator.update(slice(None), as_t(position), as_t(velocity), as_t(target), as_t(v_lim), as_t(a_lim), 0.05)
    assert generator.total_time.shape == (cases, 3)

    for case in range(cases):
        for group in range(3):
            ids = np.flatnonzero(groups == group)
            port = TrapezoidalMotionGenerator()
            port.update(position[case, ids], velocity[case, ids], target[case, ids], v_lim[ids], a_lim[ids], 0.05)
            assert generator.total_time[case, group].item() == pytest.approx(port.total_time, abs=1e-9)
            for t in (0.01, 0.1, 0.3, port.total_time * 0.9, port.total_time + 0.01):
                p_ref, v_ref = port.at_time(t)
                p, v = generator.at_time(torch.full((cases,), t, dtype=torch.float64))
                np.testing.assert_allclose(p[case, ids].numpy(), p_ref, atol=1e-5)
                np.testing.assert_allclose(v[case, ids].numpy(), v_ref, atol=1e-4)


# -- the stream clock of the action terms: the runtime's 100 Hz stream on 250 Hz physics steps

PHYSICS_DT = 1.0 / 250.0
STREAM_RATE = 100.0
STEP_DT = 0.1
DECIMATION = 25
SENDS_PER_DECISION = 10
MOTION = RBY1_LAB_ASSETS_DIR / "motions" / "test_groove.npz"
BODIES = ["link_right_arm_6", "link_torso_5"]
DANCE_JOINTS = [
    *(f"torso_{i}" for i in range(6)),
    *(f"right_arm_{i}" for i in range(7)),
    *(f"left_arm_{i}" for i in range(7)),
    "head_0",
    "head_1",
]


def _first_step_of(ticks: np.ndarray, tick: int) -> int:
    return int(np.argmax(ticks >= tick))


@pytest.mark.unit
@pytest.mark.parametrize(("physics_dt", "sends_per_five_steps"), [(1.0 / 250.0, 2), (1.0 / 500.0, 1)])
def test_stream_tick_is_exact_for_long_episodes(physics_dt, sends_per_five_steps):
    steps = torch.arange(7501)
    ticks = stream_tick(steps, physics_dt, STREAM_RATE)
    assert ticks.dtype == torch.int64
    np.testing.assert_array_equal(ticks.numpy(), sends_per_five_steps * steps.numpy() // 5)
    # without a delay the arrival is the send, from the same product
    assert torch.equal(stream_tick(steps, physics_dt, STREAM_RATE, torch.zeros(len(steps))), ticks)


@pytest.mark.unit
def test_the_summed_float32_clock_sent_commands_a_physics_step_late():
    """Characterises the clock the terms summed in float32 before they counted steps: it sent 441 of the 1500 commands
    of 15 s one physics step after their time, the first at command 14, where :func:`stream_tick` sends every one on
    the step of its time. The summed clock is rebuilt here, so this records the finding; the terms themselves are
    checked by the exact-generator and dance tests below."""
    steps = 3750
    summed, clock = torch.zeros(1), []
    for _ in range(steps):
        clock.append(int(torch.floor(summed * STREAM_RATE + 1e-6).long()))
        summed += PHYSICS_DT
    clock = np.array(clock)
    exact = stream_tick(torch.arange(steps), PHYSICS_DT, STREAM_RATE).numpy()
    commands = range(int(exact.max()) + 1)
    # on time: the first physics step at or after command j's time j / 100 s
    assert [_first_step_of(exact, j) for j in commands] == [math.ceil(2.5 * j) for j in commands]
    late = [j for j in commands if _first_step_of(clock, j) != _first_step_of(exact, j)]
    assert len(late) == 441 and late[0] == 14
    assert all(_first_step_of(clock, j) == _first_step_of(exact, j) + 1 for j in late)


@pytest.mark.unit
def test_stream_tick_with_a_delay_is_the_newest_command_arrived():
    steps = torch.arange(3750)
    # float32 like the terms' per-episode delay: its rounding stays far below the tick guard
    delay = torch.full((len(steps),), 0.008, dtype=torch.float32)
    arrived = stream_tick(steps, PHYSICS_DT, STREAM_RATE, delay).numpy()
    assert arrived[0] == -1 and arrived[1] == -1
    commands = range(int(arrived.max()) + 1)
    # command j arrives 8 ms after j / 100 s: the first physics step at or after it
    assert [_first_step_of(arrived, j) for j in commands] == [math.ceil(2.5 * j + 2.0) for j in commands]


@pytest.mark.unit
def test_stream_fraction_is_the_runtimes():
    sends = torch.arange(13)
    decision = torch.full((13,), 40)
    fraction = stream_fraction(decision + sends, decision, STEP_DT, STREAM_RATE)
    assert fraction.dtype == torch.float32
    # dance_session.py: min(max((step - decision_step) / decision_every, 0.0), 1.0), ten steps per decision
    runtime = [min(max(step / 10, 0.0), 1.0) for step in range(13)]
    np.testing.assert_allclose(fraction.numpy(), runtime, rtol=0.0, atol=1e-7)
    # a decision that is not a whole number of stream periods (96 Hz: 9.6) divides by the fraction
    fraction = stream_fraction(decision + sends, decision, STEP_DT, 96.0)
    np.testing.assert_allclose(fraction.numpy(), np.minimum(np.arange(13) / 9.6, 1.0), rtol=0.0, atol=1e-7)
    assert stream_fraction(torch.tensor([39]), torch.tensor([40]), STEP_DT, STREAM_RATE).item() == 0.0


class _JointIds(list):
    """The joint indices Isaac Lab's ``find_joints(..., as_proxy=True)`` returns: a list with a tensor view."""

    @property
    def torch(self) -> torch.Tensor:
        return torch.tensor(self, dtype=torch.long)


class _Articulation:
    """What the action terms read from and write to an articulation, without a simulator.

    The joint state is set by the test, the targets the terms write are dropped: the terms' own state is checked.
    """

    def __init__(self, joint_names: list[str], num_envs: int, limits: torch.Tensor):
        import isaaclab.utils.string as string_utils

        self._resolve = string_utils.resolve_matching_names
        self.joint_names, self.num_joints = list(joint_names), len(joint_names)
        self.data = SimpleNamespace(
            joint_pos=SimpleNamespace(torch=torch.zeros(num_envs, self.num_joints)),
            joint_vel=SimpleNamespace(torch=torch.zeros(num_envs, self.num_joints)),
            soft_joint_pos_limits=SimpleNamespace(torch=limits.expand(num_envs, -1, -1).clone()),
        )
        dropped = lambda **kwargs: None  # noqa: E731
        target = SimpleNamespace(set_position_index=dropped, set_velocity_index=dropped, set_effort_index=dropped)
        self.actuators = SimpleNamespace(target_command=target)

    def find_joints(self, names, preserve_order: bool = False, as_proxy: bool = False):
        ids, found = self._resolve(names, self.joint_names, preserve_order)
        return (_JointIds(ids) if as_proxy else ids), found


@pytest.mark.unit
def test_exact_generator_sends_and_receives_each_command_on_the_physics_step_of_its_time():
    """The shared parent of the Reach, gear and dance joint terms, over 15 s with an 8 ms command delay."""
    from rby1_lab.tasks.reach.mdp.actions import ReferenceJointPositionAction
    from rby1_lab.tasks.reach.mdp.actions_cfg import ReferenceJointPositionActionCfg

    names = ["right_arm_0", "right_arm_1"]
    cfg = ReferenceJointPositionActionCfg(
        asset_name="robot",
        joint_names=names,
        scale=1.0,
        use_default_offset=False,
        velocity_limit=1.0,
        acceleration_limit=10.0,
        minimum_time=0.05,
        cutoff_frequency=10.0,
        generator="exact",
        stream_rate=STREAM_RATE,
        command_delay_range=(0.008, 0.008),
    )
    asset = _Articulation(names, 1, torch.tensor([[-1e4, 1e4]] * 2))
    term = ReferenceJointPositionAction(
        cfg, SimpleNamespace(num_envs=1, device="cpu", physics_dt=PHYSICS_DT, scene={"robot": asset})
    )
    term.reset()
    sent_on, arrived = [], []
    for step in range(3750):
        # the target names its physics step, so the streamed one tells which step sent it
        term.process_actions(torch.full((1, 2), float(step)))
        term.apply_actions()
        sent_on.append(int(term.streamed_target[0, 0]))
        arrived.append(int(term._arrived[0]))  # the command the generator last re-planned on
    # the target is the decision's (no lead limit): the streamed target is the one of the step that sent it
    commands = range(1500)
    assert sorted(set(sent_on)) == [math.ceil(2.5 * j) for j in commands]
    arrived = np.array(arrived)
    assert [_first_step_of(arrived, j) for j in range(1499)] == [math.ceil(2.5 * j + 2.0) for j in range(1499)]
    # the clock is the step count, not a running sum
    assert term._time.dtype == torch.float32 and term._time.item() == pytest.approx(3750 * PHYSICS_DT, abs=1e-6)


def dance_terms_without_physics(limits: torch.Tensor):
    """The dance task's joint and base terms on one environment of a robot without physics, and the motion command
    they read, at the motion's start. The test moves the joints (``asset.data.joint_pos``) and the command
    (:func:`begin_decision`). ``test_policy_export.py`` records the export's trace from it too."""
    from rby1_lab.tasks.dance.config.rby1.dance_env_cfg import RBY1MDanceEnvCfg
    from rby1_lab.tasks.dance.mdp.actions import ReferenceTrackingJointPositionAction, Se2VelocityAction
    from rby1_lab.tasks.dance.mdp.motion import DanceMotion

    cfg = RBY1MDanceEnvCfg()
    assert cfg.sim.dt == pytest.approx(PHYSICS_DT) and cfg.decimation == DECIMATION
    # the reference against the command limits is test_dance_motion.py's
    cfg.actions.joints.reference_check = "off"
    # the planar base joints first, unlimited; ``limits`` are the dance joints'
    base_limits = torch.tensor([[-1e4, 1e4]] * 3)
    asset = _Articulation(["base_x", "base_y", "base_yaw", *DANCE_JOINTS], 1, torch.cat((base_limits, limits)))
    motion = DanceMotion(MOTION, DANCE_JOINTS, BODIES, "cpu")
    command = SimpleNamespace(
        joint_names=DANCE_JOINTS,
        motion=motion,
        time=torch.zeros(1),
        ref_joint_pos=torch.zeros(1, len(DANCE_JOINTS)),
        ref_base_vel_b=torch.zeros(1, 3),
    )
    env = SimpleNamespace(
        num_envs=1,
        device="cpu",
        physics_dt=cfg.sim.dt,
        step_dt=cfg.sim.dt * cfg.decimation,
        scene={"robot": asset},
        command_manager=SimpleNamespace(get_term={"motion": command}.__getitem__),
    )
    joints = ReferenceTrackingJointPositionAction(cfg.actions.joints, env)
    base = Se2VelocityAction(cfg.actions.base, env)
    joints.reset()
    base.reset()
    return SimpleNamespace(joints=joints, base=base, command=command, asset=asset, cfg=cfg)


def begin_decision(command: SimpleNamespace, decision: int) -> None:
    """The motion command as the environment leaves it for ``decision``: its time is the decision's end."""
    command.time[:] = (decision + 1) * STEP_DT
    command.ref_joint_pos[:] = command.motion.sample(command.motion.joint_pos, command.time)
    command.ref_base_vel_b[:] = command.motion.sample(command.motion.base_vel_b, command.time)


@pytest.mark.unit
def test_dance_streams_each_command_for_its_send_time_as_the_runtime():
    """Every streamed joint target and base command is the runtime's control law at the command's nominal time.

    The runtime (``dance_session.py``, control, speed 1, no ramp) sends at step ``j`` of decision ``k``: the
    reference ``0.1 s`` ahead of ``j / 100 s`` plus the correction interpolated by ``(j - 10 k) / 10``, clipped to the
    joint range and to 0.5 rad around the joints measured then; the base gets the reference velocity of ``j / 100 s``
    plus its interpolated correction, clipped to the velocity and wheel limits. On 250 Hz physics every other command
    is sent 2 ms after its time; it is still computed for its time.
    """
    runtime = RuntimeMotion(MOTION, tuple(DANCE_JOINTS))
    n = len(DANCE_JOINTS)
    lower, upper = np.full(n, -10.0), np.full(n, 10.0)
    # right_arm_1's range ends half way through its swing of the first 0.6 s: the range clip acts
    swing = runtime.joint_pos[: int(0.6 * runtime.fps) + 1, 7]
    upper[7] = 0.5 * float(swing.min() + swing.max())
    limits = torch.tensor(np.stack((lower, upper), axis=-1), dtype=torch.float32)
    rig = dance_terms_without_physics(limits)
    joints, base, command, cfg = rig.joints, rig.base, rig.command, rig.cfg
    # the robot lags or leads the reference by 0.6 rad on every third joint: the lead clip acts there
    offset = np.where(np.arange(n) % 3 == 0, 0.6, 0.05) * np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
    rng = np.random.default_rng(0)
    actions = [np.zeros(n + 3), np.full(n + 3, 0.2), np.full(n + 3, -0.2), rng.normal(0.0, 0.3, n + 3)]
    joint_scale, base_scale = cfg.actions.joints.scale, np.asarray(cfg.actions.base.scale)
    lead = cfg.actions.joints.max_target_lead
    se2_settings = {
        "wheel_speed_limit": cfg.actions.base.wheel_speed_limit,
        "wheel_radius": cfg.actions.base.wheel_radius,
        "mecanum_lever": cfg.actions.base.mecanum_lever,
    }
    clipped = {"range": 0, "lead": 0}
    sends = 0
    for k, action in enumerate(actions):
        # the environment's order: the command time is the end of the decision, then the actions, then the physics
        begin_decision(command, k)
        as_row = torch.tensor(action, dtype=torch.float32).unsqueeze(0)
        joints.process_actions(as_row[:, :n])
        base.process_actions(as_row[:, n:])
        # the decision's target is unchanged: the reference at the command time plus the correction
        decision_target = np.clip(
            runtime.sample(runtime.joint_pos, (k + 1) * STEP_DT) + joint_scale * action[:n], lower, upper
        )
        np.testing.assert_allclose(joints.processed_actions[0].numpy(), decision_target, rtol=0.0, atol=1e-5)
        previous = actions[k - 1] if k > 0 else np.zeros(n + 3)
        for i in range(DECIMATION):
            step = k * DECIMATION + i
            q = runtime.sample(runtime.joint_pos, step * PHYSICS_DT) + offset
            rig.asset.data.joint_pos.torch[0, 3:] = torch.tensor(q, dtype=torch.float32)
            before = joints.streamed_target.clone()
            joints.apply_actions()
            base.apply_actions()
            j = 2 * step // 5
            if step > 0 and j == 2 * (step - 1) // 5:
                torch.testing.assert_close(joints.streamed_target, before, rtol=0.0, atol=0.0)
                continue
            sends += 1
            fraction = (j - SENDS_PER_DECISION * k) / SENDS_PER_DECISION
            t = j / STREAM_RATE
            correction = joint_scale * (previous[:n] + fraction * (action[:n] - previous[:n]))
            target = runtime.sample(runtime.joint_pos, t + STEP_DT) + correction
            in_range = np.clip(target, lower, upper)
            expected = np.clip(in_range, q - lead, q + lead)
            clipped["range"] += int((in_range != target).sum())
            clipped["lead"] += int((expected != in_range).sum())
            np.testing.assert_allclose(
                joints.streamed_target[0].numpy(), expected, rtol=0.0, atol=1e-5, err_msg=f"command {j}"
            )
            base_correction = base_scale * (previous[n:] + fraction * (action[n:] - previous[n:]))
            se2 = runtime.sample(runtime.base_vel_b, t) + base_correction
            se2 = limit_wheel_speed(
                np.clip(se2, -np.asarray(cfg.actions.base.velocity_limit), cfg.actions.base.velocity_limit),
                se2_settings,
            )
            np.testing.assert_allclose(
                base.processed_actions[0].numpy(), se2, rtol=0.0, atol=1e-5, err_msg=f"command {j}"
            )
        # the last command of the decision is 0.09 s into it, at 0.9 of the correction's step
        assert fraction == pytest.approx(0.9)
    assert sends == len(actions) * SENDS_PER_DECISION
    assert clipped["range"] > 0 and clipped["lead"] > 0


# -- the episode start: the dance term's generator coasts with the joints' velocity (start_moving)

COAST_POSITION = (0.3, -1.2, 0.05, 2.0)
COAST_VELOCITY = (0.5, -2.6, 3.1416, 0.0)


@pytest.mark.unit
def test_a_coasting_start_moves_exactly_at_the_joint_velocity():
    from rby1_lab.tasks.dance.mdp.actions import _start_coasting

    # one synchronized group; environment 1 holds a plan of its own, which the start of environment 0 leaves alone
    generator = TrapezoidalGenerator(2, 4, "cpu")
    generator.update([1], torch.zeros(1, 4), torch.zeros(1, 4), torch.full((1, 4), 0.4), 1.0, 10.0, 0.05)
    other = (generator.coeffs[1].clone(), generator.target[1].clone(), generator.total_time[1].clone())
    position, velocity = torch.tensor([COAST_POSITION]), torch.tensor([COAST_VELOCITY])
    _start_coasting(generator, torch.tensor([0]), position, velocity, STEP_DT)
    expected = lambda t: position.double() + velocity.double() * t  # noqa: E731
    for t in (0.0, 0.01, 0.019, 0.05):
        p, v = generator.at_time(torch.full((1,), t), torch.tensor([0]))
        np.testing.assert_allclose(p.numpy(), expected(t).numpy(), rtol=0.0, atol=1e-6)
        np.testing.assert_allclose(v.numpy(), velocity.numpy(), rtol=0.0, atol=1e-6)
    # the coast ends at rest one decision ahead
    p, v = generator.at_time(torch.full((1,), STEP_DT), torch.tensor([0]))
    np.testing.assert_allclose(p.numpy(), expected(STEP_DT).numpy(), rtol=0.0, atol=1e-6)
    assert not v.any()
    assert torch.equal(generator.coeffs[1], other[0]) and torch.equal(generator.target[1], other[1])
    assert torch.equal(generator.total_time[1], other[2])


@pytest.mark.unit
def test_a_coasting_start_at_rest_is_the_reset_bit_for_bit():
    from rby1_lab.tasks.dance.mdp.actions import _start_coasting

    groups = torch.tensor([0, 0, 1, 1])
    position = torch.tensor([COAST_POSITION, (0.1, 0.2, 0.3, 0.4)])
    held = TrapezoidalGenerator(2, 4, "cpu", groups=groups)
    held.reset(slice(None), position)
    coasting = TrapezoidalGenerator(2, 4, "cpu", groups=groups)
    _start_coasting(coasting, slice(None), position, torch.zeros_like(position), STEP_DT)
    assert torch.equal(coasting.coeffs, held.coeffs) and torch.equal(coasting.target, held.target)
    assert torch.equal(coasting.total_time, held.total_time)
    # one moving joint: the joints at rest keep the reset's plan and position; its group lasts the coast
    velocity = torch.zeros_like(position)
    velocity[0, 1] = 1.0
    _start_coasting(coasting, slice(None), position, velocity, STEP_DT)
    rest = velocity == 0.0
    assert torch.equal(coasting.coeffs[rest], held.coeffs[rest]) and torch.equal(coasting.target[rest], position[rest])
    assert coasting.total_time.tolist() == [[pytest.approx(STEP_DT), 0.0], [0.0, 0.0]]
    for t in (0.0, 0.05, STEP_DT, 0.2):
        p, v = coasting.at_time(torch.full((2,), t))
        assert torch.equal(p[rest], position[rest]) and not v[rest].any()


@pytest.mark.unit
def test_the_first_command_after_a_coasting_start_re_plans_from_the_coast():
    """The first command arrives 0-19 ms into the coast; it re-plans from the coast's state, as the controller does
    from any state (the NumPy port started there). Every joint is a group of its own, so no time axis is stretched."""
    from rby1_lab.tasks.dance.mdp.actions import _start_coasting

    generator = TrapezoidalGenerator(1, 4, "cpu", groups=torch.arange(4))
    generator.coeffs = generator.coeffs.double()
    generator.target = generator.target.double()
    generator.total_time = generator.total_time.double()
    position = torch.tensor([COAST_POSITION], dtype=torch.float64)
    velocity = torch.tensor([COAST_VELOCITY], dtype=torch.float64)
    _start_coasting(generator, slice(None), position, velocity, STEP_DT)
    arrival = 0.012
    p0, v0 = generator.at_time(torch.tensor([arrival], dtype=torch.float64))
    # the first joint's goal lies behind it, so its plan stops first; the other moving joints run toward theirs
    goal = position + torch.tensor([[-0.8, -0.9, 1.0, -0.7]], dtype=torch.float64)
    v_lim, a_lim, minimum_time = 3.5, 80.0, 0.05
    generator.update(slice(None), p0, v0, goal, v_lim, a_lim, minimum_time)
    p, v = generator.at_time(torch.zeros(1, dtype=torch.float64))
    np.testing.assert_allclose(p.numpy(), (position + velocity * arrival).numpy(), rtol=0.0, atol=1e-6)
    np.testing.assert_allclose(v.numpy(), velocity.numpy(), rtol=0.0, atol=1e-6)
    for joint in range(4):
        one = slice(joint, joint + 1)
        port = TrapezoidalMotionGenerator()
        port.update(p0[0, one], v0[0, one], goal[0, one], v_lim, a_lim, minimum_time)
        assert generator.total_time[0, joint].item() == pytest.approx(port.total_time, abs=1e-9)
        for t in (0.002, 0.01, 0.05, 0.2, port.total_time * 0.97, port.total_time + 0.01):
            p_ref, v_ref = port.at_time(t)
            p, v = generator.at_time(torch.full((1,), t, dtype=torch.float64))
            np.testing.assert_allclose(p[0, joint].item(), p_ref[0], atol=1e-5)
            np.testing.assert_allclose(v[0, joint].item(), v_ref[0], atol=1e-4)


def _set_joint_state(rig: SimpleNamespace, position: torch.Tensor, velocity: torch.Tensor) -> None:
    """The dance joints' measured state (the planar base joints come first in the rig's articulation)."""
    rig.asset.data.joint_pos.torch[0, 3:] = position
    rig.asset.data.joint_vel.torch[0, 3:] = velocity


def _term_state(joints) -> dict[str, torch.Tensor]:
    """Copies of what a reset sets in the joint term and its generator (both are written in place)."""
    names = ("_ref_pos", "_ref_vel", "_filtered", "_alpha", "_processed_actions", "_goals", "_delay")
    state = {name: getattr(joints, name).clone() for name in names}
    generator = joints._generator
    return state | {name: getattr(generator, name).clone() for name in ("coeffs", "target", "total_time")}


@pytest.mark.unit
def test_the_dance_episode_start_coasts_with_the_joint_velocity():
    n = len(DANCE_JOINTS)
    rig = dance_terms_without_physics(torch.tensor([[-3.0, 3.0]] * n))
    joints = rig.joints
    assert rig.cfg.actions.joints.start_moving
    rng = np.random.default_rng(1)
    position = torch.tensor(rng.uniform(-1.0, 1.0, n), dtype=torch.float32)
    velocity = torch.tensor(rng.uniform(-3.0, 3.0, n), dtype=torch.float32)
    # torso_0 starts 0.05 rad below its upper limit moving away from it; right_arm_1 there moving into it: its coast
    # would end outside the range and it is held, as right_arm_2, which is at rest. left_arm_6 moves faster than its
    # command limit (2.0944 rad/s) and coasts at the limit, as the other random velocities above their limits
    names = ("torso_0", "right_arm_1", "right_arm_2", "left_arm_6")
    torso_0, right_arm_1, right_arm_2, left_arm_6 = (DANCE_JOINTS.index(name) for name in names)
    position[[torso_0, right_arm_1]] = 2.95
    velocity[torso_0], velocity[right_arm_1], velocity[right_arm_2], velocity[left_arm_6] = -1.5, 1.0, 0.0, 3.0
    _set_joint_state(rig, position, velocity)
    joints.reset()
    held = torch.zeros(n, dtype=torch.bool)
    held[[right_arm_1, right_arm_2]] = True
    alpha = joints._alpha[0, 0].item()
    lag = PHYSICS_DT * (1.0 - alpha) / alpha
    # the filter's lag behind a ramp is 1 / (2 pi f_c), f_c the episode's cutoff (10 Hz scaled by 0.8-1.25)
    assert 1.0 / (2.0 * math.pi * 12.5) - 1e-9 <= lag <= 1.0 / (2.0 * math.pi * 8.0) + 1e-9
    limit = joints.velocity_limit
    coast = torch.where(held, torch.zeros_like(velocity), torch.clamp(velocity, -limit, limit))
    assert coast[left_arm_6].item() == pytest.approx(2.0944) and coast[torso_0].item() == pytest.approx(-1.5)
    start = torch.where(held, position, position + coast * lag)
    torch.testing.assert_close(joints._ref_pos[0], start, rtol=0.0, atol=1e-6)
    assert torch.equal(joints._ref_vel[0], coast)
    # the filtered reference, which the joints are sent, stays where the joints are
    assert torch.equal(joints.reference[0], position)
    for t in (0.0, 0.01, 0.05):
        p, v = joints._generator.at_time(torch.full((1,), t))
        torch.testing.assert_close(p[0], start + coast * t, rtol=0.0, atol=1e-6)
        torch.testing.assert_close(v[0], coast, rtol=0.0, atol=1e-6)


@pytest.mark.unit
def test_the_dance_episode_start_at_rest_is_unchanged():
    n = len(DANCE_JOINTS)
    rig = dance_terms_without_physics(torch.tensor([[-3.0, 3.0]] * n))
    joints = rig.joints
    position = torch.tensor(np.random.default_rng(2).uniform(-1.0, 1.0, n), dtype=torch.float32)
    _set_joint_state(rig, position, torch.zeros(n))
    states = {}
    for start_moving in (False, True):
        joints.cfg.start_moving = start_moving
        # the same per-episode cutoff and delay draws
        torch.manual_seed(0)
        joints.reset()
        states[start_moving] = _term_state(joints)
    for name, value in states[False].items():
        assert torch.equal(states[True][name], value), name


@pytest.mark.unit
def test_the_dance_episode_start_keeps_the_reference_on_the_moving_joints():
    """Without a simulator the joints follow the reference exactly, at zero actions, from starts on the fastest frame
    and on later ones. The controller's reference then stays closer to the joints over the first decision when the
    generator starts moving than when it starts at rest, and no farther than it is on its own after decision 5."""
    n = len(DANCE_JOINTS)
    rig = dance_terms_without_physics(torch.tensor([[-10.0, 10.0]] * n))
    joints, command, motion = rig.joints, rig.command, rig.command.motion
    speed = motion.joint_vel.abs().amax(dim=1)
    fastest = int(speed[: int((motion.duration - 2.5) / motion.dt)].argmax())

    def largest_errors(start: float, start_moving: bool, decisions: int = 21) -> np.ndarray:
        """Largest |controller reference - joint| of every decision."""
        joints.cfg.start_moving = start_moving
        at = lambda t: torch.tensor([t])  # noqa: E731
        _set_joint_state(
            rig, motion.sample(motion.joint_pos, at(start))[0], motion.sample(motion.joint_vel, at(start))[0]
        )
        torch.manual_seed(0)
        joints.reset()
        errors = np.zeros(decisions)
        for k in range(decisions):
            command.time[:] = start + (k + 1) * STEP_DT
            command.ref_joint_pos[:] = motion.sample(motion.joint_pos, command.time)
            joints.process_actions(torch.zeros(1, n))
            for i in range(DECIMATION):
                t = at(start + (k * DECIMATION + i) * PHYSICS_DT)
                _set_joint_state(rig, motion.sample(motion.joint_pos, t)[0], motion.sample(motion.joint_vel, t)[0])
                joints.apply_actions()
                error = (joints.reference[0] - rig.asset.data.joint_pos.torch[0, 3:]).abs().max().item()
                errors[k] = max(errors[k], error)
        return errors

    for frame in (fastest, 100, 500, 900):
        start = frame * motion.dt
        moving, at_rest = largest_errors(start, True), largest_errors(start, False)
        assert moving[0] < 0.6 * at_rest[0], frame
        assert moving[0] <= moving[5:].max(), frame
