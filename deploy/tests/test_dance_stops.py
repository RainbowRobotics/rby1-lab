# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Fault injection against the fake robot: each way a dance stops, and what the stop leaves behind.

The fake robot follows its reference exactly, so blocked joints, fast joints, lost states and faults are
injected through its test hooks. These tests check the checks, not the robot's dynamics.
"""

import json
import signal

import numpy as np
import pytest
from fake_sdk import ControlManagerState, RobotCommandFeedback
from test_dance import make_rig, policy_bundle, streamed

from rby1_reach_runtime.dance_contract import load_dance_contract
from rby1_reach_runtime.dance_session import DanceOptions, DanceSafetyConfig
from rby1_reach_runtime.robot_io import CUTOFF_FREQUENCY_PARAMETER

RECORDS = ("steps.csv", "run.json", "state.npz")
"""Files every dance leaves in its record directory."""


@pytest.fixture()
def bundle(dance_bundle):
    return dance_bundle


@pytest.fixture()
def dynamics(dance_dynamics):
    return dance_dynamics


@pytest.fixture()
def signal_guard():
    """Record SIGTERM and SIGHUP instead of letting them end pytest; the previous handlers come back afterwards."""
    received = []
    previous = {number: signal.getsignal(number) for number in (signal.SIGTERM, signal.SIGHUP)}
    for number in previous:
        signal.signal(number, lambda signum, frame: received.append(signum))
    yield received
    for number, handler in previous.items():
        signal.signal(number, handler)


def after_stream(rig, seconds: float, action) -> list[float]:
    """Run ``action()`` once, ``seconds`` of fake time after the dance's command stream was opened.

    The move to the start posture takes at least ``posture_duration``, so a fault at an absolute time would land
    in it. Returns a list that receives the time the action ran.
    """
    original_step = rig.robot.step
    opened, fired = [], []

    def step():
        original_step()
        if fired or not rig.robot.streams:
            return
        if not opened:
            opened.append(rig.clock.time)
        elif rig.clock.time >= opened[0] + seconds:
            fired.append(rig.clock.time)
            action()

    # FakeClock.sleep looks robot.step up on every control period
    rig.robot.step = step
    return fired


def assert_stopped_cleanly(rig, result, code: str) -> None:
    """The dance stopped on ``code``, stopped the base, closed the stream, restored the robot and kept its records."""
    assert result.outcome == "stopped", result.reason
    assert f"[{code}]" in result.reason
    commands = streamed(rig)
    assert commands and np.allclose(commands[-1]["mobility_command"], 0.0)
    assert rig.robot.streams and all(stream.cancelled for stream in rig.robot.streams)
    assert rig.robot.parameters[CUTOFF_FREQUENCY_PARAMETER] == "3"
    for name in RECORDS:
        assert (result.log_directory / name).is_file(), name
    outcome = json.loads((result.log_directory / "run.json").read_text())["outcome"]
    assert outcome["result"] == "stopped" and outcome["reason"] == result.reason


def steps(result):
    return np.genfromtxt(result.log_directory / "steps.csv", delimiter=",", names=True)


def test_blocked_joint_stops_with_tracking(bundle, dynamics, tmp_path):
    rig = make_rig(bundle, dynamics, tmp_path)
    motion, names = rig.session.motion, rig.contract.joint_names
    # the joint that moves most in the second after the block: motion time 0.5 to 1.0 s at half speed
    window = np.stack([motion.sample(motion.joint_pos, t) for t in np.linspace(0.5, 1.0, 51)])
    joint = int(np.ptp(window, axis=0).argmax())

    def block():
        rig.robot.stuck_joints[rig.io.dance_ids[joint]] = True

    after_stream(rig, 1.0, block)
    result = rig.session.run(DanceOptions(mode="playback", speed_scale=0.5, duration=4.0, posture_duration=2.0))
    assert_stopped_cleanly(rig, result, "tracking")
    assert f"'{names[joint]}'" in result.reason


def test_joint_speed_stop_uses_the_urdf_limit(bundle, dynamics, tmp_path):
    def hold_while_torso_0_reports(multiple: float):
        rig = make_rig(bundle, dynamics, tmp_path / f"{multiple:g}")
        index = rig.contract.joint_names.index("torso_0")
        speed = multiple * rig.contract.urdf_velocity_limit[index]
        # a check against the command limit (0.9 of the URDF limit for the torso) would stop at 1.035
        assert speed > DanceSafetyConfig().joint_speed_factor * rig.contract.velocity_limit[index]
        rig.robot.reported_velocity_offset[rig.io.dance_ids[index]] = speed
        return rig, rig.session.run(DanceOptions(mode="hold", duration=1.0, posture_duration=2.0))

    _, result = hold_while_torso_0_reports(1.10)
    assert result.outcome == "completed", result.reason
    rig, result = hold_while_torso_0_reports(1.20)
    assert_stopped_cleanly(rig, result, "joint_speed")
    assert "'torso_0'" in result.reason and "1.20 of its URDF limit" in result.reason


def test_self_collision_stops_the_posture_move(bundle, dynamics, tmp_path):
    rig = make_rig(bundle, dynamics, tmp_path)
    motion = rig.session.motion
    start = rig.robot.position.copy()
    start[rig.io.dance_ids] = motion.sample(motion.joint_pos, 0.0)
    clearance, _, _ = rig.session.kinematics.nearest_links(start)
    handlers = []
    send_command = rig.robot.send_command

    def send_and_keep(builder, priority=1):
        handlers.append(send_command(builder, priority))
        return handlers[-1]

    rig.robot.send_command = send_and_keep
    safety = DanceSafetyConfig(min_link_distance=clearance + 0.01)
    result = rig.session.run(DanceOptions(mode="playback", duration=2.0, posture_duration=2.0, safety=safety))
    assert result.outcome == "stopped" and "[self_collision]" in result.reason
    # the posture move was the only command, and it was cancelled
    assert [handler.get().finish_code for handler in handlers] == [RobotCommandFeedback.FinishCode.Canceled]
    assert rig.robot.streams == []
    assert rig.robot.parameters[CUTOFF_FREQUENCY_PARAMETER] == "3"
    for name in RECORDS:
        assert (result.log_directory / name).is_file(), name


def test_self_collision_stops_the_dance(bundle, dynamics, tmp_path):
    options = {"mode": "playback", "duration": 3.0, "posture_duration": 2.0}
    free = make_rig(bundle, dynamics, tmp_path / "free").session.run(DanceOptions(**options))
    assert free.outcome == "completed", free.reason
    distance = steps(free)["link_distance"]
    # the motion brings links closer than the start posture does: a limit in between passes the posture move
    assert distance.min() < distance[0] - 1.0e-3
    safety = DanceSafetyConfig(min_link_distance=0.5 * (distance[0] + distance.min()))
    rig = make_rig(bundle, dynamics, tmp_path / "stopped")
    result = rig.session.run(DanceOptions(**options, safety=safety))
    assert_stopped_cleanly(rig, result, "self_collision")


def test_state_stream_stopping_stops_the_dance(bundle, dynamics, tmp_path):
    rig = make_rig(bundle, dynamics, tmp_path)

    def freeze():
        rig.robot.freeze_state_at = rig.clock.time

    after_stream(rig, 1.0, freeze)
    result = rig.session.run(DanceOptions(mode="playback", duration=4.0, posture_duration=2.0))
    assert_stopped_cleanly(rig, result, "stale_state")
    assert result.summary["duration_s"] < 1.2


def test_fault_stops_the_dance(bundle, dynamics, tmp_path):
    rig = make_rig(bundle, dynamics, tmp_path)

    def fault():
        rig.robot.fault()
        # the fault reaches the runtime before its next command, as a state does on the robot
        rig.robot.publish_state()

    after_stream(rig, 1.0, fault)
    result = rig.session.run(DanceOptions(mode="playback", duration=4.0, posture_duration=2.0))
    assert result.outcome == "stopped" and "[control_manager]" in result.reason
    # a faulted controller refuses the zero base velocity too; the stream is still cancelled
    assert any(line.startswith("warning: could not stop the base") for line in rig.lines)
    assert rig.robot.streams[0].cancelled
    assert rig.robot.parameters[CUTOFF_FREQUENCY_PARAMETER] == "3"
    assert rig.robot.manager_state == ControlManagerState.State.MajorFault  # never cleared by the runtime
    for name in RECORDS:
        assert (result.log_directory / name).is_file(), name


def test_policy_returning_nan_stops_the_dance(bundle, dynamics, tmp_path):
    controlled, _ = policy_bundle(bundle, tmp_path)
    calls = []

    def policy(observation):
        calls.append(observation.copy())
        return np.full(25, np.nan) if len(calls) == 3 else np.zeros(25)

    rig = make_rig(controlled, dynamics, tmp_path, policy=policy)
    result = rig.session.run(DanceOptions(mode="control", duration=2.0, posture_duration=2.0))
    assert_stopped_cleanly(rig, result, "not_finite")
    assert len(calls) == 3
    # steps 0 to 19 streamed, the third decision (step 20) nothing; then the command that stops the base
    assert len(streamed(rig)) == 21


def test_base_off_its_path_stops_the_dance(bundle, dynamics, tmp_path):
    rig = make_rig(bundle, dynamics, tmp_path)
    rig.robot.base_slip = 0.0  # the wheels spin, the base does not move
    result = rig.session.run(DanceOptions(mode="playback", duration=4.0, posture_duration=2.0))
    assert_stopped_cleanly(rig, result, "base_tracking")


def test_policy_corrections_fade_in(bundle, dynamics, tmp_path):
    controlled, _ = policy_bundle(bundle, tmp_path)
    rig = make_rig(controlled, dynamics, tmp_path, policy=lambda observation: np.full(25, 0.2))
    options = DanceOptions(mode="control", duration=1.6, posture_duration=2.0, policy_ramp_time=1.0)
    result = rig.session.run(options)
    assert result.outcome == "completed", result.reason
    run, motion = steps(result), rig.session.motion

    def correction(step: int) -> np.ndarray:
        # a decision's targets are the reference one decision (0.1 s) ahead plus the correction
        targets = np.array([run[f"target_{name}"][step] for name in rig.contract.joint_names])
        return targets - motion.sample(motion.joint_pos, run["motion_time"][step] + 0.1)

    np.testing.assert_allclose(correction(50), 0.5 * 0.25 * 0.2, atol=1e-6)
    for step in (100, 150):
        np.testing.assert_allclose(correction(step), 0.25 * 0.2, atol=1e-6)


def test_targets_stay_within_the_lead_of_the_measured_position(bundle, dynamics, tmp_path):
    controlled, _ = policy_bundle(bundle, tmp_path)
    action = np.zeros(25)
    action[load_dance_contract(controlled).joint_names.index("head_0")] = 4.0  # a 1 rad correction
    rig = make_rig(controlled, dynamics, tmp_path, policy=lambda observation: action)
    options = DanceOptions(mode="control", duration=0.3, posture_duration=2.0, policy_ramp_time=0.0)
    result = rig.session.run(options)
    assert result.outcome == "completed", result.reason
    run = steps(result)
    gap = np.abs(run["target_head_0"] - run["q_head_0"])
    lead = rig.contract.max_target_lead
    assert gap.max() <= lead + 1e-6
    assert gap.max() == pytest.approx(lead, abs=1e-6)


def test_targets_stay_within_the_joint_range(bundle, dynamics, tmp_path):
    controlled, _ = policy_bundle(bundle, tmp_path)
    names = load_dance_contract(controlled).joint_names
    action = np.zeros(25)
    action[names.index("right_arm_3")] = 4.0  # drives right_arm_3 past its upper limit (0.017 rad)
    rig = make_rig(controlled, dynamics, tmp_path, policy=lambda observation: action)
    options = DanceOptions(mode="control", duration=1.0, posture_duration=2.0, policy_ramp_time=0.0)
    result = rig.session.run(options)
    assert result.outcome == "completed", result.reason
    run = steps(result)
    lower, upper = (limit[rig.io.dance_ids] for limit in rig.session.kinematics.position_limits())
    middle, half = 0.5 * (lower + upper), 0.5 * 0.95 * (upper - lower)
    targets = np.stack([run[f"target_{name}"] for name in names], axis=1)
    assert np.all(targets >= middle - half - 1e-6) and np.all(targets <= middle + half + 1e-6)
    right_arm_3 = names.index("right_arm_3")
    assert targets[:, right_arm_3].max() == pytest.approx(middle[right_arm_3] + half[right_arm_3], abs=1e-6)
