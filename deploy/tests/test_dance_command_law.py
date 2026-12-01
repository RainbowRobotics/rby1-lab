# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The dance command law on its own: no session, no robot, no clock.

``test_dance_golden.py`` pins what the session streams; these tests drive :class:`DanceCommandLaw` and
:class:`JointTargetLimits` directly, as the policy export does with a trace's actions, and pin the parts of the law
one at a time: the interpolation between decisions, the ramp, hold, the head, the limits and the output buffers.
Options the golden runs leave at their defaults get one fake-robot run each, to show the session hands them on.
"""

import json
import math
import tracemalloc

import numpy as np
import pytest
from test_dance import make_rig, policy_bundle, streamed
from test_dance_golden import CASES, GOLDEN, TOLERANCE
from test_dance_stops import start_posture

from rby1_reach_runtime import dance_command_law, dance_session
from rby1_reach_runtime.dance_command_law import (
    DanceCommandLaw,
    JointTargetLimits,
    TrajectoryPolicy,
    limit_wheel_speed,
)
from rby1_reach_runtime.dance_contract import load_dance_contract
from rby1_reach_runtime.dance_io import DanceSnapshot
from rby1_reach_runtime.dance_session import DanceOptions, DanceSafetyConfig, DanceSafetyMonitor
from rby1_reach_runtime.safety import SafetyViolation


def control_contract(bundle, tmp_path, interpolation: str = "smooth", base_interpolation: str | None = None):
    """The golden runs' policy bundle, streaming joints with ``interpolation`` and the base with
    ``base_interpolation`` (default: the same)."""
    controlled, _ = policy_bundle(bundle, tmp_path)
    raw = json.loads((controlled / "contract.json").read_text())
    raw["control"]["target_interpolation"] = interpolation
    raw["control"]["se2"]["reference_interpolation"] = base_interpolation or interpolation
    (controlled / "contract.json").write_text(json.dumps(raw))
    return load_dance_contract(controlled)


def snapshot(position, odometry=None, received=0.0) -> DanceSnapshot:
    position = np.asarray(position, dtype=np.float64)
    return DanceSnapshot(
        position=position,
        velocity=np.zeros_like(position),
        reference=position.copy(),
        torque=None,
        odometry=odometry,
        received=received,
        count=0,
        manager_state="Enabled",
        control_state="Executing",
    )


def unlimited(contract) -> JointTargetLimits:
    """The lead clamp alone, in contract order: robot order is the contract's."""
    n = len(contract.joint_names)
    return JointTargetLimits(np.full(n, -np.inf), np.full(n, np.inf), np.arange(n), contract.max_target_lead)


def record(name: str) -> tuple[list[str], np.ndarray]:
    with np.load(GOLDEN) as data:
        return [str(column) for column in data["columns"]], data[name]


def columns_of(table: np.ndarray, columns: list[str], names) -> np.ndarray:
    return table[:, [columns.index(name) for name in names]]


@pytest.mark.parametrize("name", [name for name, case in CASES.items() if case["mode"] == "control"])
def test_law_alone_reproduces_the_golden_control_runs(name, dance_bundle, tmp_path):
    """The record's actions and measured joints in, its joint targets and base commands out: the law needs neither
    the session nor the robot (the export's command parity relies on this)."""
    case = CASES[name]
    contract = control_contract(dance_bundle, tmp_path, case["interpolation"])
    columns, table = record(name)
    names = contract.joint_names
    speed, use_base = case["speed_scale"], case.get("use_base", True)
    law = DanceCommandLaw(
        contract,
        contract.motion,
        "control",
        speed_scale=speed,
        use_base=use_base,
        policy_ramp_time=DanceOptions().policy_ramp_time,
    )
    limits = unlimited(contract)
    actions = columns_of(table, columns, [f"action_{i}" for i in range(len(names) + 3)])
    measured = columns_of(table, columns, [f"q_{joint}" for joint in names])
    targets = np.zeros((len(table), len(names)))
    se2 = np.zeros((len(table), 3))
    period = 1.0 / contract.rate
    for step in range(len(table)):
        t = step * period * speed
        if step % law.decision_every == 0:
            law.decide(step, t, actions[step])
        joint, base = law.command(step, t)
        targets[step] = limits.apply(joint, measured[step])
        se2[step] = base
    # the test motion stays inside 95 % of the fake robot's ranges: the session's range clamp was idle
    np.testing.assert_allclose(
        targets, columns_of(table, columns, [f"target_{joint}" for joint in names]), atol=TOLERANCE
    )
    np.testing.assert_allclose(se2, columns_of(table, columns, ["se2_vx", "se2_vy", "se2_wz"]), atol=TOLERANCE)
    assert np.abs(actions).max() > 0.05  # the corrections take part
    if not use_base:
        assert not se2.any()


@pytest.mark.parametrize("name", [name for name, case in CASES.items() if case["mode"] == "playback"])
def test_law_alone_reproduces_the_golden_playback_targets(name, dance_bundle):
    """Playback's joint targets need only the clock and the measured joints (its base command needs the odometry,
    which the record does not keep)."""
    case = CASES[name]
    contract = load_dance_contract(dance_bundle)
    columns, table = record(name)
    options = DanceOptions()
    trajectory = TrajectoryPolicy(contract.motion, contract, options.lead_time, options.base_feedback_gain)
    law = DanceCommandLaw(contract, contract.motion, "playback", speed_scale=case["speed_scale"], trajectory=trajectory)
    limits = unlimited(contract)
    measured = columns_of(table, columns, [f"q_{joint}" for joint in contract.joint_names])
    expected = columns_of(table, columns, [f"target_{joint}" for joint in contract.joint_names])
    period = 1.0 / contract.rate
    for step in range(len(table)):
        joint, _ = law.command(step, step * period * case["speed_scale"])
        np.testing.assert_allclose(limits.apply(joint, measured[step]), expected[step], atol=TOLERANCE)


def test_smooth_streams_from_the_correction_streamed_until_the_decision(dance_bundle, tmp_path):
    contract = control_contract(dance_bundle, tmp_path, "smooth")
    law = DanceCommandLaw(contract, contract.motion, "control")
    motion, n, scale = contract.motion, len(contract.joint_names), contract.policy.joint_scale
    first, second = np.full(n + 3, 0.4), np.linspace(-0.3, 0.3, n + 3)
    every, period = law.decision_every, 1.0 / contract.rate
    assert every == 10
    for step in range(2 * every):
        t = step * period
        if step % every == 0:
            law.decide(step, t, first if step == 0 else second)
        targets, _ = law.command(step, t)
        fraction = (step % every) / every
        previous, new = (0.0, scale * first[:n]) if step < every else (scale * first[:n], scale * second[:n])
        reference = motion.sample(motion.joint_pos, t + every * period)
        np.testing.assert_allclose(targets - reference, previous + fraction * (new - previous), atol=1e-12)
    # each decision's own target, the reference one decision ahead plus its full correction
    np.testing.assert_allclose(
        law.decision_targets, motion.sample(motion.joint_pos, 2 * every * period) + scale * second[:n], atol=1e-12
    )


def test_smooth_base_follows_the_steps_reference_and_hold_keeps_the_decisions(dance_bundle, tmp_path):
    contract = control_contract(dance_bundle, tmp_path, "hold", "smooth")
    motion, n = contract.motion, len(contract.joint_names)
    base_scale = contract.policy.base_scale
    action = np.concatenate([np.full(n, 0.2), [0.1, -0.1, 0.2]])
    law = DanceCommandLaw(contract, motion, "control", speed_scale=0.5)
    law.decide(0, 0.0, action)
    period, settings = 1.0 / contract.rate, contract.raw["control"]["se2"]
    for step in range(law.decision_every):
        t = step * period * 0.5
        targets, se2 = law.command(step, t)
        # hold: the decision's target, the reference one decision of motion time ahead plus its correction
        np.testing.assert_array_equal(targets, law.decision_targets)
        fraction = step / law.decision_every
        raw = 0.5 * (motion.sample(motion.base_vel_b, t) + fraction * base_scale * action[n:])
        limited = np.clip(raw, -contract.se2_velocity_limit, contract.se2_velocity_limit)
        np.testing.assert_allclose(se2, limit_wheel_speed(limited, settings), atol=1e-12)
    np.testing.assert_allclose(
        law.decision_targets,
        motion.sample(motion.joint_pos, law.decision_every * period * 0.5) + 0.5 * contract.policy.joint_scale * 0.2,
        atol=1e-12,
    )


def test_corrections_fade_in_over_the_ramp(dance_bundle, tmp_path):
    contract = control_contract(dance_bundle, tmp_path, "hold")
    motion, n = contract.motion, len(contract.joint_names)
    law = DanceCommandLaw(contract, motion, "control", speed_scale=0.5, policy_ramp_time=1.0)
    action = np.ones(n + 3)
    period = 1.0 / contract.rate
    for step in (0, 20, 100, 300):  # 0, 0.2, 1.0 and 3.0 s of wall time into the run
        t = step * period * 0.5
        law.decide(step, t, action)
        ramp = min(1.0, step * period / 1.0)
        reference = motion.sample(motion.joint_pos, t + law.decision_every * period * 0.5)
        np.testing.assert_allclose(law.decision_targets - reference, ramp * 0.5 * contract.policy.joint_scale)
    np.testing.assert_array_equal(law.last_action, np.ones(n + 3, dtype=np.float32))


def test_hold_freeze_head_and_still_base(dance_bundle):
    contract = load_dance_contract(dance_bundle)
    motion = contract.motion
    head = np.array([name.startswith("head_") for name in contract.joint_names])
    assert head.sum() == 2

    hold = DanceCommandLaw(contract, motion, "hold", start_time=3.0)
    targets, se2 = hold.command(50, 3.5)
    np.testing.assert_array_equal(targets, motion.sample(motion.joint_pos, 3.0))
    assert not se2.any()

    trajectory = TrajectoryPolicy(motion, contract, 0.1, 1.0)
    frozen = DanceCommandLaw(contract, motion, "playback", start_time=3.0, freeze_head=True, trajectory=trajectory)
    still = DanceCommandLaw(contract, motion, "playback", use_base=False, trajectory=trajectory)
    targets, _ = frozen.command(100, 4.0, np.zeros(3))
    np.testing.assert_array_equal(targets[head], frozen.start_position[head])
    np.testing.assert_array_equal(targets[~head], trajectory.joint_targets(4.0, 1.0)[~head])
    _, se2 = still.command(100, 4.0, np.zeros(3))
    assert np.abs(trajectory.base_velocity(4.0, 1.0, np.zeros(3))).max() > 0.01 and not se2.any()


def test_outputs_are_buffers_of_the_law(dance_bundle, tmp_path):
    contract = control_contract(dance_bundle, tmp_path, "smooth")
    n = len(contract.joint_names)
    law = DanceCommandLaw(contract, contract.motion, "control", policy=lambda observation: np.full(n + 3, 0.1))
    limits = unlimited(contract)
    state = snapshot(contract.default_joint_position, odometry=np.zeros(3))
    first = law.step(0, 0.0, state)
    robot = limits.apply(first[0], state.position)
    for step in range(1, 25):
        targets, se2 = law.step(step, step * 0.01, state)
        assert targets is first[0] and se2 is first[1]
        assert limits.apply(targets, state.position) is robot
    assert first[0] is law.targets and first[1] is law.se2 and robot is limits.robot_targets


def test_steps_keep_no_memory(dance_bundle, tmp_path):
    """200 control steps (20 decisions) keep no memory: nothing is appended or cached per step.

    Arrays made and freed within a step pass; ``test_outputs_are_buffers_of_the_law`` pins that the outputs are not.
    """
    contract = control_contract(dance_bundle, tmp_path, "smooth")
    n = len(contract.joint_names)
    action = np.full(n + 3, 0.1)
    law = DanceCommandLaw(contract, contract.motion, "control", policy=lambda observation: action)
    limits = unlimited(contract)
    state = snapshot(contract.default_joint_position, odometry=np.zeros(3))
    for step in range(20):  # first calls of each path
        limits.apply(law.step(step, step * 0.01, state)[0], state.position)
    tracemalloc.start()
    try:
        before = tracemalloc.get_traced_memory()[0]
        for step in range(20, 220):
            state.received = step * 0.01
            limits.apply(law.step(step, step * 0.01, state)[0], state.position)
        retained = tracemalloc.get_traced_memory()[0] - before
    finally:
        tracemalloc.stop()
    assert retained < 1024, f"{retained} bytes kept by 200 steps"


def test_control_step_needs_the_policy_and_a_finite_action(dance_bundle, tmp_path):
    contract = control_contract(dance_bundle, tmp_path, "smooth")
    n = len(contract.joint_names)
    state = snapshot(contract.default_joint_position, odometry=np.zeros(3))
    without = DanceCommandLaw(contract, contract.motion, "control")
    without.decide(0, 0.0, np.zeros(n + 3))  # the export's way: actions without a policy
    with pytest.raises(RuntimeError, match="need the policy"):
        without.step(10, 0.1, state)
    broken = DanceCommandLaw(contract, contract.motion, "control", policy=lambda observation: np.full(n + 3, np.nan))
    with pytest.raises(SafetyViolation, match=r"\[not_finite\] The policy returned"):
        broken.step(0, 0.0, state)
    assert not broken.last_action.any()


@pytest.mark.parametrize(("joints", "base"), [("hold", "hold"), ("smooth", "hold")])
def test_a_held_command_before_the_first_decision_is_refused(joints, base, dance_bundle, tmp_path):
    """A caller that streams before deciding sends NaN, which the session's command check stops, not 0 rad."""
    contract = control_contract(dance_bundle, tmp_path, joints, base)
    law = DanceCommandLaw(contract, contract.motion, "control")
    targets, se2 = law.command(0, 0.0)
    assert np.isnan(se2).all()
    assert np.isnan(targets).all() if joints == "hold" else np.isfinite(targets).all()
    monitor = DanceSafetyMonitor(DanceSafetyConfig(), contract, np.arange(len(contract.joint_names)), None, lambda: 0.0)
    robot_targets = unlimited(contract).apply(targets, contract.default_joint_position)
    with pytest.raises(SafetyViolation, match=r"\[not_finite\] A command to be sent"):
        monitor.check_command(robot_targets, se2)
    # from the first decision on, every command is finite
    law.decide(0, 0.0, np.zeros(len(contract.joint_names) + 3))
    targets, se2 = law.command(0, 0.0)
    monitor.check_command(unlimited(contract).apply(targets, contract.default_joint_position), se2)


@pytest.mark.parametrize("mode", ["playback", "control"])
def test_the_session_holds_the_head_with_freeze_head(mode, dance_bundle, dance_dynamics, tmp_path):
    """``DanceOptions.freeze_head`` reaches the law: the head streams the start posture while the rest dances."""
    bundle = policy_bundle(dance_bundle, tmp_path)[0] if mode == "control" else dance_bundle
    policy = (lambda observation: np.full(25, 0.1)) if mode == "control" else None
    rig = make_rig(bundle, dance_dynamics, tmp_path, policy=policy)
    options = DanceOptions(
        mode=mode, start_time=6.0, speed_scale=0.5, duration=2.0, posture_duration=2.0, freeze_head=True
    )
    result = rig.session.run(options)
    assert result.outcome == "completed", result.reason
    run = np.genfromtxt(result.log_directory / "steps.csv", delimiter=",", names=True)
    head = [rig.contract.joint_names.index(name) for name in ("head_0", "head_1")]
    start = start_posture(rig, 6.0)[head]
    sent = np.array([command["head_command"] for command in streamed(rig)[: len(run)]])
    np.testing.assert_allclose(sent, np.broadcast_to(start, sent.shape), rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(run["target_head_0"], start[0], rtol=0.0, atol=1e-6)
    np.testing.assert_allclose(run["target_head_1"], start[1], rtol=0.0, atol=1e-6)
    # without it the head would follow the motion (and in control the policy's correction): 0.6 rad of head_0
    motion = rig.session.motion
    assert np.ptp([motion.sample(motion.joint_pos, t)[head[0]] for t in run["motion_time"]]) > 0.3
    assert np.ptp(run["target_right_arm_0"]) > 0.05


def test_modes_and_their_needs(dance_bundle):
    contract = load_dance_contract(dance_bundle)
    with pytest.raises(ValueError, match="Unknown mode"):
        DanceCommandLaw(contract, contract.motion, "dance")
    for mode in ("playback", "dry-run"):
        with pytest.raises(ValueError, match="playback trajectory"):
            DanceCommandLaw(contract, contract.motion, mode)
    with pytest.raises(ValueError, match="bundle with a policy"):
        DanceCommandLaw(contract, contract.motion, "control")


def test_joint_target_limits_clamp_the_range_then_the_lead():
    # robot order: two wheels, then the contract's three joints in another order
    ids = np.array([3, 2, 4])
    lower = np.array([-np.inf, -np.inf, -0.2, -0.2, -1.0])
    upper = np.array([np.inf, np.inf, 0.2, 0.2, 1.0])
    limits = JointTargetLimits(lower, upper, ids, 0.5)
    position = np.array([7.0, -7.0, 0.0, 1.0, 0.1])
    out = limits.apply(np.array([1.0, 1.0, -3.0]), position)
    # the wheels keep the measured position; the range comes first and the lead last: a joint measured beyond the
    # range is pulled toward its range by at most the lead
    np.testing.assert_array_equal(out, [7.0, -7.0, 0.2, 0.5, -0.4])


def test_limit_wheel_speed_writes_into_out():
    settings = {"wheel_speed_limit": 10.0, "wheel_radius": 0.1, "mecanum_lever": 0.5}
    fast = np.array([1.0, -1.0, 2.0])  # 3 m/s at the rim, 1 m/s allowed
    expected = limit_wheel_speed(fast.copy(), settings)
    assert expected is not fast
    assert np.abs(expected[0]) + np.abs(expected[1]) + 0.5 * np.abs(expected[2]) == pytest.approx(1.0, abs=1e-15)
    in_place = fast.copy()
    assert limit_wheel_speed(in_place, settings, out=in_place) is in_place
    np.testing.assert_array_equal(in_place, expected)
    slow, out = np.array([0.1, 0.1, 0.1]), np.zeros(3)
    assert limit_wheel_speed(slow, settings) is slow
    assert limit_wheel_speed(slow, settings, out=out) is out
    np.testing.assert_array_equal(out, slow)
    assert limit_wheel_speed(slow, {}, out=out) is out
    broken = np.array([math.nan, 0.0, 0.0])
    assert np.isnan(limit_wheel_speed(broken, settings, out=broken)[0])


def test_session_keeps_the_law_names_it_exported():
    # run_dance, the policy export and the tests import these from the session module
    for name in (
        "DANCE_MODES",
        "RUNTIME_BASE_VELOCITY_SOURCE",
        "DanceObservationBuilder",
        "TrajectoryPolicy",
        "base_error_in_body",
        "limit_wheel_speed",
        "odometry_velocity_body",
    ):
        assert getattr(dance_session, name) is getattr(dance_command_law, name), name
