# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Fault injection against the fake robot: each way a dance stops, and what the stop leaves behind.

The fake robot follows its reference exactly, so blocked joints, fast joints, lost states and faults are
injected through its test hooks. These tests check the checks, not the robot's dynamics.

Signals are raised in the test process itself (``signal.raise_signal``, delivered to the main thread before the call
returns); tests that raise SIGTERM or SIGHUP install ``signal_guard`` first, so a regression records the signal
instead of ending pytest, and tests that raise SIGINT install ``interrupt_guard``. During a run the runtime's own
handlers replace the guards, so ``raise_handled`` raises a signal only while a Python handler takes it.
"""

import dataclasses
import errno
import json
import math
import re
import signal
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fake_sdk import ControlManagerState, FakeClock, FakeRobot, FakeSdk, RobotCommandFeedback
from test_dance import make_rig, policy_bundle, streamed

import run_dance
from rby1_reach_runtime import dance_session
from rby1_reach_runtime.dance_contract import BASE_DOF_NAMES, load_dance_contract
from rby1_reach_runtime.dance_io import DanceRobotIO
from rby1_reach_runtime.dance_session import (
    DanceOptions,
    DanceSafetyConfig,
    DanceSafetyMonitor,
    base_error_in_body,
    rebase_motion,
)
from rby1_reach_runtime.robot_io import CUTOFF_FREQUENCY_PARAMETER, RobotError
from rby1_reach_runtime.safety import SafetyViolation
from rby1_reach_runtime.state_recorder import PHASES, StateRecorder
from rby1_reach_runtime.stop_signals import StopSignals

RECORDS = ("steps.csv", "run.json", "state.npz")
"""Files every dance leaves in its record directory."""
URDF_M = Path(__file__).resolve().parents[2] / "src/rby1_lab/assets/data/robots/rby1/urdf/rby1_m_v1.2.urdf"
POSE_ERROR = slice(3 + 88, 3 + 88 + 4)
"""The base pose error (dx, dy, sin, cos) in the observation of ``policy_bundle``."""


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


@pytest.fixture()
def interrupt_guard():
    """A SIGINT handler of the test's own that raises KeyboardInterrupt as Python's does; put back afterwards."""

    def guard(signum, frame):
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGINT, guard)
    yield guard
    signal.signal(signal.SIGINT, previous)


def raise_handled(number: int) -> None:
    """Raise ``number`` in this process, but only while a Python handler takes it: the default action ends pytest."""
    handler = signal.getsignal(number)
    if not callable(handler):
        raise AssertionError(f"{signal.Signals(number).name} has no Python handler: {handler!r}")
    signal.raise_signal(number)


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


# -- signals, errors and the shutdown (every way a run ends leaves a record)


def run_record(result) -> dict:
    return json.loads((result.log_directory / "run.json").read_text())


def handlers() -> dict:
    return {number: signal.getsignal(number) for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}


def test_stop_signals_raise_once_then_swallow(signal_guard):
    before = handlers()
    raised = 0
    with StopSignals() as signals:
        for _ in range(2):
            try:
                signal.raise_signal(signal.SIGTERM)
            except KeyboardInterrupt:
                raised += 1
        assert signals.stopping
    assert raised == 1
    assert handlers() == before
    assert signal_guard == []


def test_stop_signals_leave_an_inherited_ignore_alone(signal_guard):
    signal.signal(signal.SIGHUP, signal.SIG_IGN)  # as nohup starts the runtime
    with StopSignals() as signals:
        signal.raise_signal(signal.SIGHUP)
        assert not signals.stopping
    assert signal.getsignal(signal.SIGHUP) is signal.SIG_IGN


def test_stop_signals_do_nothing_off_the_main_thread(signal_guard):
    before = handlers()
    seen = []

    def enter():
        with StopSignals():
            seen.append(handlers())

    thread = threading.Thread(target=enter)
    thread.start()
    thread.join()
    assert seen == [before]


def test_sigterm_ends_the_dance_like_ctrl_c(bundle, dynamics, tmp_path, signal_guard):
    rig = make_rig(bundle, dynamics, tmp_path)
    before = handlers()
    after_stream(rig, 1.0, lambda: raise_handled(signal.SIGTERM))
    result = rig.session.run(DanceOptions(mode="playback", speed_scale=0.5, duration=4.0, posture_duration=2.0))
    assert result.outcome == "interrupted"
    assert result.summary["duration_s"] < 1.2
    assert np.allclose(streamed(rig)[-1]["mobility_command"], 0.0)
    assert rig.robot.streams[0].cancelled
    assert rig.robot.parameters[CUTOFF_FREQUENCY_PARAMETER] == "3"
    for name in RECORDS:
        assert (result.log_directory / name).is_file(), name
    assert run_record(result)["outcome"]["result"] == "interrupted"
    assert rig.io.recorder is None
    assert handlers() == before and signal_guard == []


def test_sighup_during_the_posture_move_cancels_it(bundle, dynamics, tmp_path, signal_guard):
    rig = make_rig(bundle, dynamics, tmp_path)
    original_step, started = rig.robot.step, []
    handles = []
    send_command = rig.robot.send_command

    def send_and_keep(builder, priority=1):
        handles.append(send_command(builder, priority))
        return handles[-1]

    def step():
        # the terminal closes half a second into the move to the start posture
        original_step()
        if not handles or len(started) == 2:
            return
        if not started:
            started.append(rig.clock.time)
        elif rig.clock.time >= started[0] + 0.5:
            started.append(rig.clock.time)
            raise_handled(signal.SIGHUP)

    rig.robot.send_command, rig.robot.step = send_and_keep, step
    result = rig.session.run(DanceOptions(mode="playback", duration=2.0, posture_duration=2.0))
    assert result.outcome == "interrupted"
    assert [handle.get().finish_code for handle in handles] == [RobotCommandFeedback.FinishCode.Canceled]
    assert rig.robot.control_state == ControlManagerState.ControlState.Idle
    assert rig.robot.streams == []
    assert rig.robot.parameters[CUTOFF_FREQUENCY_PARAMETER] == "3"
    assert run_record(result)["outcome"]["result"] == "interrupted"
    assert signal_guard == []


def test_second_ctrl_c_does_not_interrupt_the_shutdown(bundle, dynamics, tmp_path, interrupt_guard):
    rig = make_rig(bundle, dynamics, tmp_path)
    before = handlers()
    after_stream(rig, 1.0, lambda: raise_handled(signal.SIGINT))
    set_parameter, second = rig.robot.set_parameter, []

    def set_parameter_while_ctrl_c_is_pressed_again(name, value, write_db=True):
        if not second and rig.robot.streams and rig.robot.streams[0].cancelled:
            second.append(name)
            raise_handled(signal.SIGINT)
        return set_parameter(name, value, write_db)

    rig.robot.set_parameter = set_parameter_while_ctrl_c_is_pressed_again
    try:
        result = rig.session.run(DanceOptions(mode="playback", duration=4.0, posture_duration=2.0))
    except KeyboardInterrupt:
        pytest.fail("the second Ctrl-C cut the shutdown short")
    assert second == [CUTOFF_FREQUENCY_PARAMETER]
    assert result.outcome == "interrupted"
    assert result.cleanup_errors == []  # also: the second Ctrl-C found a Python handler
    assert rig.robot.parameters[CUTOFF_FREQUENCY_PARAMETER] == "3"
    assert run_record(result)["outcome"]["result"] == "interrupted"
    assert handlers() == before
    assert signal.getsignal(signal.SIGINT) is interrupt_guard


def test_ctrl_c_while_the_stop_is_reported_does_not_escape_the_run(bundle, dynamics, tmp_path, interrupt_guard):
    def report(line):
        # the operator presses Ctrl-C the moment the stop shows up on the terminal
        if line.startswith("stopped:"):
            raise_handled(signal.SIGINT)

    rig = make_rig(bundle, dynamics, tmp_path, report=report)
    safety = DanceSafetyConfig(stage_half_size=(0.2, 0.2))
    try:
        result = rig.session.run(DanceOptions(mode="playback", duration=10.0, posture_duration=2.0, safety=safety))
    except KeyboardInterrupt:
        pytest.fail("Ctrl-C while the stop was reported escaped the run")
    assert_stopped_cleanly(rig, result, "stage")
    assert any(line.startswith("stopped: ") for line in rig.lines)
    assert signal.getsignal(signal.SIGINT) is interrupt_guard


def test_a_hanging_shutdown_step_says_where_it_hangs(bundle, dynamics, tmp_path, monkeypatch):
    rig = make_rig(bundle, dynamics, tmp_path)
    calls = []

    def moment() -> tuple[bool, bool]:
        streams = rig.robot.streams
        return bool(streams and streams[0].cancelled), any(tmp_path.glob("*/run.json"))

    def watch(seconds, file=None):
        calls.append(("watch", seconds, *moment()))

    def cancel():
        calls.append(("cancel", None, *moment()))

    watcher = SimpleNamespace(dump_traceback_later=watch, cancel_dump_traceback_later=cancel)
    monkeypatch.setattr(dance_session, "faulthandler", watcher)
    result = rig.session.run(DanceOptions(mode="playback", duration=1.0, posture_duration=2.0))
    assert result.outcome == "completed", result.reason
    # each control step watches for 2 s; the shutdown watches for 5 s, from its start to the written record
    assert {call[1] for call in calls[:-3]} == {2.0}
    assert calls[-3:] == [
        ("watch", 5.0, False, False),  # before the stream is cancelled
        ("watch", 5.0, True, False),  # before the record is written
        ("cancel", None, True, True),
    ]


def test_unexpected_error_leaves_a_record_and_is_raised(bundle, dynamics, tmp_path):
    rig = make_rig(bundle, dynamics, tmp_path)

    def servo_off():
        rig.robot.servoed = False  # the next command is refused with the SDK's RuntimeError

    after_stream(rig, 1.0, servo_off)
    with pytest.raises(RuntimeError, match="does not accept commands") as raised:
        rig.session.run(DanceOptions(mode="playback", speed_scale=0.5, duration=4.0, posture_duration=2.0))
    assert type(raised.value) is RuntimeError
    result = rig.session.last_result
    assert result.outcome == "error" and result.reason.startswith("RuntimeError: ")
    run = run_record(result)
    assert run["outcome"]["result"] == "error"
    assert run["error"]["type"] == "RuntimeError" and "Traceback" in run["error"]["traceback"]
    assert 95 <= result.summary["steps"] <= 105
    assert (result.log_directory / "state.npz").is_file()
    assert rig.io.recorder is None
    assert rig.robot.streams[0].cancelled
    assert rig.robot.parameters[CUTOFF_FREQUENCY_PARAMETER] == "3"
    # the zero base velocity is refused too; the steps after it ran anyway
    assert [error.split(":")[0] for error in result.cleanup_errors] == ["stop the base"]
    assert run["cleanup_errors"] == result.cleanup_errors
    # the new keys come after the ones records had before; the error, with its traceback, last before the summary
    assert list(run)[-9:] == [
        "outcome",
        "state_record",
        "cleanup_errors",
        "disabled_checks",
        "base_origin",
        "start_posture_error_rad",
        "schedule_slip_limit_s",
        "error",
        "summary",
    ]
    # the caller reports the error it gets; the session names only the record
    assert rig.lines[-1] == f"record: {result.log_directory}"
    assert not any(line.startswith("error") for line in rig.lines)


def test_policy_exception_leaves_a_record(bundle, dynamics, tmp_path):
    controlled, _ = policy_bundle(bundle, tmp_path)
    calls = []

    def policy(observation):
        calls.append(None)
        if len(calls) == 21:
            raise RuntimeError("the policy failed")
        return np.zeros(25)

    rig = make_rig(controlled, dynamics, tmp_path, policy=policy)
    with pytest.raises(RuntimeError, match="the policy failed"):
        rig.session.run(DanceOptions(mode="control", duration=4.0, posture_duration=2.0))
    result = rig.session.last_result
    assert result.outcome == "error" and run_record(result)["outcome"]["result"] == "error"
    assert result.summary["steps"] == 200  # decisions every 10 steps: the 21st is at step 200
    assert rig.robot.streams[0].cancelled
    assert rig.robot.parameters[CUTOFF_FREQUENCY_PARAMETER] == "3"


def test_robot_not_ready_leaves_a_record(bundle, dynamics, tmp_path):
    rig = make_rig(bundle, dynamics, tmp_path)
    rig.robot.servoed = False
    with pytest.raises(RobotError, match="servo is off"):
        rig.session.run(DanceOptions(mode="hold", duration=1.0, posture_duration=2.0))
    result = rig.session.last_result
    assert run_record(result)["outcome"]["result"] == "error"
    assert result.summary == {"steps": 0}
    assert rig.robot.commands == []


def test_cleanup_goes_on_when_cancelling_the_stream_fails(bundle, dynamics, tmp_path):
    rig = make_rig(bundle, dynamics, tmp_path)

    def connection_lost():
        raise RuntimeError("connection lost")

    after_stream(rig, 0.5, lambda: setattr(rig.robot.streams[0], "cancel", connection_lost))
    result = rig.session.run(DanceOptions(mode="playback", duration=1.0, posture_duration=2.0))
    assert result.outcome == "completed", result.reason
    assert result.cleanup_errors == ["cancel the stream: RuntimeError: connection lost"]
    run = run_record(result)
    assert run["cleanup_errors"] == result.cleanup_errors
    assert run["controller_idle_after_cancel"] is False
    assert run["parameters_not_restored"] == []
    assert rig.robot.parameters[CUTOFF_FREQUENCY_PARAMETER] == "3"
    assert rig.io.recorder is None
    assert any(line.startswith("warning: could not cancel the stream") for line in rig.lines)


def test_parameters_that_could_not_be_restored_are_named(bundle, dynamics, tmp_path):
    def refused(rig):
        rig.robot.set_parameter = lambda name, value, write_db=True: False

    def lost(rig):
        def set_parameter(name, value, write_db=True):
            raise RuntimeError("connection lost")

        rig.robot.set_parameter = set_parameter

    for name, fault in (("refused", refused), ("lost", lost)):
        rig = make_rig(bundle, dynamics, tmp_path / name)
        after_stream(rig, 0.5, lambda rig=rig, fault=fault: fault(rig))
        result = rig.session.run(DanceOptions(mode="playback", duration=1.0, posture_duration=2.0))
        assert result.outcome == "completed", result.reason
        # a raising restore leaves unknown which parameters are back: all the run changed are named
        assert run_record(result)["parameters_not_restored"] == [CUTOFF_FREQUENCY_PARAMETER], name
        assert rig.robot.parameters[CUTOFF_FREQUENCY_PARAMETER] != "3"
        warnings = [line for line in rig.lines if line.startswith("warning: could not restore")]
        assert len(warnings) == 1, name
    assert result.cleanup_errors == ["restore the parameters: RuntimeError: connection lost"]


def test_closed_terminal_does_not_break_the_shutdown(bundle, dynamics, tmp_path):
    robots = []

    def report(line):
        # the ssh session drops once the dance streams: every print fails
        if robots and robots[0].streams:
            raise OSError(errno.EIO, "Input/output error")

    rig = make_rig(bundle, dynamics, tmp_path, report=report, before_open=lambda robot, sdk: robots.append(robot))
    safety = DanceSafetyConfig(stage_half_size=(0.2, 0.2))
    result = rig.session.run(DanceOptions(mode="playback", duration=10.0, posture_duration=2.0, safety=safety))
    assert_stopped_cleanly(rig, result, "stage")


def test_declined_start_records_the_restored_filter(bundle, dynamics, tmp_path):
    rig = make_rig(bundle, dynamics, tmp_path, confirm=lambda question: not question.startswith("Start"))
    result = rig.session.run(DanceOptions(mode="playback", posture_duration=2.0))
    assert result.outcome == "declined" and result.reason == "playback declined"
    # the record is written after the shutdown, so it says what the shutdown did
    run = run_record(result)
    assert run["parameters_not_restored"] == [] and run["controller_idle_after_cancel"] is True
    assert rig.robot.parameters[CUTOFF_FREQUENCY_PARAMETER] == "3"
    assert (result.log_directory / "state.npz").is_file()


def test_last_result_is_cleared_by_each_run(bundle, dynamics, tmp_path):
    rig = make_rig(bundle, dynamics, tmp_path)
    assert rig.session.run(DanceOptions(mode="dry-run", duration=0.5)).outcome == "completed"
    assert rig.session.last_result is not None
    with pytest.raises(ValueError, match="speed-scale"):
        rig.session.run(DanceOptions(mode="playback", speed_scale=2.0))
    assert rig.session.last_result is None


def test_run_dance_reports_a_connection_error_in_one_line(bundle, tmp_path, capsys):
    class UnreachableSdk:
        def create_robot(self, address, model_name):
            raise RuntimeError(f"failed to connect to {address}")

    arguments = ["--bundle", str(bundle), "--address", "fake:50051", "--log-dir", str(tmp_path)]
    assert run_dance.main(arguments, sdk=UnreachableSdk()) == 1
    out, err = capsys.readouterr()
    assert "error: RuntimeError: failed to connect to fake:50051" in out.splitlines()
    assert "Traceback" not in out and "Traceback" in err  # no record keeps it


def test_run_dance_reports_an_error_after_its_record_in_one_line(bundle, dynamics, tmp_path, capsys, monkeypatch):
    rig = make_rig(bundle, dynamics, tmp_path / "rig")
    rig.robot.servoed = False

    def io_on_the_fake_clock(sdk, address, contract, **robot):
        return DanceRobotIO(sdk, address, contract, now=rig.clock.now, sleep=rig.clock.sleep, **robot)

    monkeypatch.setattr(run_dance, "DanceRobotIO", io_on_the_fake_clock)
    arguments = ["--bundle", str(bundle), "--address", "fake:50051", "--log-dir", str(tmp_path / "runs")]
    arguments += ["--mode", "hold", "--enable-motion", "--no-state-record"]
    assert run_dance.main(arguments, sdk=rig.sdk) == 1
    out, err = capsys.readouterr()
    [record] = (tmp_path / "runs").glob("*_dance-hold")
    lines = out.splitlines()
    assert f"record: {record}" in lines
    # a known error prints as it did before the run left a record
    assert [line for line in lines if line.startswith("error")] == [
        "error: The robot is not ready: servo is off for joints matching '.*'"
    ]
    assert "Traceback" not in out + err


def test_run_dance_keeps_its_exit_code_when_disconnecting_fails(bundle, tmp_path, capsys):
    robot = FakeRobot(FakeClock(), None, np.zeros(24), model_name="A")  # the bundle is for Model M

    def disconnect():
        raise RuntimeError("the connection is gone")

    robot.disconnect = disconnect
    arguments = ["--bundle", str(bundle), "--address", "fake:50051", "--log-dir", str(tmp_path)]
    assert run_dance.main(arguments, sdk=FakeSdk(robot)) == 1
    out = capsys.readouterr().out
    assert "error: The robot at fake:50051 reports model 'A'" in out
    assert "warning: could not disconnect: RuntimeError: the connection is gone" in out


def test_question_at_the_end_of_input_counts_as_no(monkeypatch):
    def end_of_input(prompt):
        raise EOFError

    monkeypatch.setattr("builtins.input", end_of_input)
    assert run_dance.confirm("Start?") is False


# -- the state record keeps the dance and the stop; records never overwrite each other


def test_waiting_at_a_question_does_not_use_up_the_state_record(bundle, dynamics, tmp_path):
    clocks = []

    def answer(question):
        if question.startswith("Start"):
            clocks[0].sleep(60.0)  # the operator reads the question for a minute; the robot sends 12000 states
        return True

    rig = make_rig(
        bundle, dynamics, tmp_path, confirm=answer, before_open=lambda robot, sdk: clocks.append(robot.clock)
    )
    # room for (2 + 1 + 20) s at 500 states per second: 11500 states
    result = rig.session.run(DanceOptions(mode="playback", duration=1.0, posture_duration=2.0))
    assert result.outcome == "completed", result.reason
    state = np.load(result.log_directory / "state.npz")
    phases = [str(phase) for phase in state["phases"]]
    assert {"posture", "dance", "stop"} <= {phases[i] for i in np.unique(state["phase"])}
    assert abs((state["phase"] == phases.index("dance")).sum() - 200) < 10
    assert int(state["dropped"]) == 0
    # the wait shows as a gap in the arrival times, not as a phase of its own
    assert np.diff(state["received"]).max() > 59.0


def test_records_of_the_same_second_are_kept_apart(bundle, dynamics, tmp_path, monkeypatch):
    strftime, instant = time.strftime, time.localtime(1_800_000_000)
    monkeypatch.setattr(dance_session.time, "strftime", lambda form, t=None: strftime(form, instant))
    rig = make_rig(bundle, dynamics, tmp_path, confirm=False)
    first = rig.session.run(DanceOptions(mode="playback"))
    second = rig.session.run(DanceOptions(mode="playback"))
    assert first.outcome == second.outcome == "declined"
    assert second.log_directory == first.log_directory.with_name(first.log_directory.name + "_2")
    for result in (first, second):
        assert run_record(result)["outcome"]["result"] == "declined"


def test_state_record_resumes_in_the_phase_it_had():
    recorder = StateRecorder(("torso_0",), 4)
    state = SimpleNamespace(position=[0.1], velocity=[0.0])
    recorder.start("idle")
    recorder.set_phase("posture")
    recorder.stop()
    recorder.add(state, 1.0, None)
    assert recorder.count == 0 and recorder.dropped == 0
    recorder.resume()
    recorder.add(state, 2.0, None)
    assert recorder.count == 1
    assert PHASES[recorder.phase_code[0]] == "posture" and recorder.received[0] == 2.0


# -- start gates: the start posture, checks the robot cannot provide, commands that are not finite


def start_posture(rig, start_time: float = 0.0) -> np.ndarray:
    """Start posture of the motion in contract order, within 0.95 of each joint range as the runtime takes it."""
    motion = rig.session.motion
    lower, upper = (limit[rig.io.dance_ids] for limit in rig.session.kinematics.position_limits())
    middle, half = 0.5 * (lower + upper), 0.5 * 0.95 * (upper - lower)
    return np.clip(motion.sample(motion.joint_pos, start_time), middle - half, middle + half)


def offsets_to_the_start_posture(bundle, dynamics, tmp_path, extra: dict) -> dict:
    """``joint_offset`` of make_rig that puts the robot on the start posture, plus ``extra`` ({name: rad})."""
    probe = make_rig(bundle, dynamics, tmp_path / "probe")
    start, default = start_posture(probe), probe.contract.default_joint_position
    offsets = {name: float(start[i] - default[i]) for i, name in enumerate(probe.contract.joint_names)}
    for name, value in extra.items():
        offsets[name] += value
    return offsets


def keep_handles(rig) -> list:
    """The handles of the robot's blocking commands (the posture move), in the order they were sent."""
    handles, send_command = [], rig.robot.send_command

    def send_and_keep(builder, priority=1):
        handles.append(send_command(builder, priority))
        return handles[-1]

    rig.robot.send_command = send_and_keep
    return handles


def no_model(robot, sdk):
    robot.model_error = RuntimeError("no model")


def no_odometry(robot, sdk):
    robot.report_odometry = False


def records(directory: Path) -> list[Path]:
    return sorted(directory.glob("*_dance-*"))


@pytest.mark.parametrize("mode", ["hold", "playback"])
def test_no_move_to_start_far_from_the_start_posture_is_refused(mode, bundle, dynamics, tmp_path):
    rig = make_rig(bundle, dynamics, tmp_path, joint_offset={"right_arm_3": 0.3})
    expected = np.abs(rig.robot.position[rig.io.dance_ids] - start_posture(rig)).max()
    result = rig.session.run(DanceOptions(mode=mode, duration=1.0, move_to_start=False))
    assert result.outcome == "stopped" and "[posture]" in result.reason
    assert "'right_arm_3'" in result.reason and "--no-move-to-start" in result.reason
    # nothing was sent: no posture move, no stream
    assert rig.robot.streams == [] and rig.robot.commands == []
    assert rig.robot.parameters[CUTOFF_FREQUENCY_PARAMETER] == "3"
    for name in RECORDS:
        assert (result.log_directory / name).is_file(), name
    error = run_record(result)["start_posture_error_rad"]
    assert error == pytest.approx(expected, abs=1e-5) and error == pytest.approx(0.3, abs=0.06)


def test_no_move_to_start_near_the_start_posture_runs(bundle, dynamics, tmp_path):
    offsets = offsets_to_the_start_posture(bundle, dynamics, tmp_path, {"right_arm_3": -0.03})
    rig = make_rig(bundle, dynamics, tmp_path / "rig", joint_offset=offsets)
    result = rig.session.run(DanceOptions(mode="hold", duration=1.0, move_to_start=False))
    assert result.outcome == "completed", result.reason
    assert run_record(result)["start_posture_error_rad"] == pytest.approx(0.03, abs=1e-5)


def test_start_posture_is_checked_after_the_move(bundle, dynamics, tmp_path):
    questions = []

    def answer(question):
        questions.append(question)
        return not question.startswith("Start")

    rig = make_rig(bundle, dynamics, tmp_path, confirm=answer, joint_offset={"right_arm_3": 0.3})
    # a posture move that ends without having moved the robot
    rig.io.move_to_posture = lambda joint_position, duration, check=None: None
    result = rig.session.run(DanceOptions(mode="playback", duration=1.0, posture_duration=2.0))
    assert result.outcome == "stopped" and "[posture]" in result.reason
    assert "The posture move ended" in result.reason and "'right_arm_3'" in result.reason
    # stopped before the start question: without this check the run would end there, declined
    assert not any(question.startswith("Start") for question in questions)
    assert rig.robot.streams == [] and rig.robot.commands == []


def test_robot_moved_while_the_start_question_waits_is_refused(bundle, dynamics, tmp_path):
    def answer(question):
        if question.startswith("Start"):
            # pushed while the operator reads: the robot is idle after the posture move and keeps the new position
            rig.robot.position[rig.io.robot_joint_names.index("right_arm_3")] += 0.3
        return True

    rig = make_rig(bundle, dynamics, tmp_path, confirm=answer)
    result = rig.session.run(DanceOptions(mode="playback", duration=1.0, posture_duration=2.0))
    assert result.outcome == "stopped" and "[posture]" in result.reason
    assert "'right_arm_3'" in result.reason and "when the stream opens" in result.reason
    assert rig.robot.streams == []
    assert rig.robot.parameters[CUTOFF_FREQUENCY_PARAMETER] == "3"
    assert run_record(result)["start_posture_error_rad"] == pytest.approx(0.3, abs=1e-3)


def test_start_posture_after_a_normal_move_is_recorded(bundle, dynamics, tmp_path):
    rig = make_rig(bundle, dynamics, tmp_path, joint_offset={"right_arm_3": 0.3})
    result = rig.session.run(DanceOptions(mode="hold", duration=1.0, posture_duration=2.0))
    assert result.outcome == "completed", result.reason
    # the fake ends its posture move within 1e-4 rad
    assert run_record(result)["start_posture_error_rad"] < 1e-4


def test_dry_run_reports_the_start_posture_error(bundle, dynamics, tmp_path):
    rig = make_rig(bundle, dynamics, tmp_path, joint_offset={"right_arm_3": 0.3})
    result = rig.session.run(DanceOptions(mode="dry-run", duration=0.5))
    assert result.outcome == "completed", result.reason
    assert rig.robot.commands == [] and rig.robot.streams == []
    assert run_record(result)["start_posture_error_rad"] == pytest.approx(0.3, abs=0.06)
    assert any(line.startswith("note: joint 'right_arm_3'") and "[posture]" in line for line in rig.lines)


def test_missing_robot_model_refuses_sending_modes(bundle, dynamics, tmp_path):
    rig = make_rig(bundle, dynamics, tmp_path, before_open=no_model)
    assert rig.session.kinematics is None
    assert rig.session.kinematics_error == "RuntimeError: no model"
    assert any(line.startswith("warning") and "joint range" in line for line in rig.lines)
    for mode in ("hold", "playback"):
        with pytest.raises(RobotError, match="--allow-missing-checks"):
            rig.session.run(DanceOptions(mode=mode, duration=1.0, posture_duration=2.0))
        assert rig.session.last_result is None
    # refused before the run changed or recorded anything
    assert rig.robot.commands == [] and records(tmp_path) == []
    assert rig.robot.parameters[CUTOFF_FREQUENCY_PARAMETER] == "3" and rig.io.recorder is None
    result = rig.session.run(DanceOptions(mode="dry-run", duration=0.5))
    assert result.outcome == "completed", result.reason
    assert run_record(result)["disabled_checks"] == ["link_distance", "joint_range"]


def test_allow_missing_checks_runs_without_the_robot_model(bundle, dynamics, tmp_path):
    questions = []

    def answer(question):
        questions.append(question)
        return True

    rig = make_rig(bundle, dynamics, tmp_path, confirm=answer, before_open=no_model)
    options = DanceOptions(mode="hold", duration=1.0, posture_duration=2.0, allow_missing_checks=True)
    result = rig.session.run(options)
    assert result.outcome == "completed", result.reason
    run = run_record(result)
    assert run["disabled_checks"] == ["link_distance", "joint_range"]
    assert run["options"]["allow_missing_checks"] is True
    assert result.summary["min_link_distance_m"] is None
    # the operator is told what is not checked before anything moves
    assert questions[0].endswith(" Not checked: link distance, joint range.")


def test_kinematics_falls_back_to_the_robot_description(bundle, dynamics, tmp_path):
    rby1_sdk = pytest.importorskip("rby1_sdk")

    def description_only(robot, sdk):
        def no_dynamics(urdf_model=""):
            raise RuntimeError("the SDK could not build the model")

        robot.get_dynamics = no_dynamics
        robot.get_robot_model = URDF_M.read_text
        sdk.dynamics = rby1_sdk.dynamics

    rig = make_rig(bundle, dynamics, tmp_path, before_open=description_only)
    assert rig.session.kinematics is not None and rig.session.kinematics_error is None
    assert not any(line.startswith("warning") for line in rig.lines)
    # the same clearance as from the robot's own model
    direct = make_rig(bundle, dynamics, tmp_path / "direct").session.kinematics
    position = rig.robot.position.copy()
    assert rig.session.kinematics.nearest_links(position) == pytest.approx(direct.nearest_links(position))


def test_missing_odometry_refuses_driving_the_base(bundle, dynamics, tmp_path):
    rig = make_rig(bundle, dynamics, tmp_path / "playback", before_open=no_odometry)
    with pytest.raises(RobotError, match="odometry"):
        rig.session.run(DanceOptions(mode="playback", duration=1.0, posture_duration=2.0))
    assert rig.robot.commands == [] and records(tmp_path / "playback") == []
    options = DanceOptions(mode="playback", duration=1.0, posture_duration=2.0, allow_missing_checks=True)
    result = rig.session.run(options)
    assert result.outcome == "completed", result.reason
    assert result.summary["base_error_m"] is None
    assert run_record(result)["disabled_checks"] == ["stage", "base_tracking"]

    controlled, _ = policy_bundle(bundle, tmp_path)
    calls = []

    def policy(observation):
        calls.append(observation.copy())
        return np.zeros(25)

    rig = make_rig(controlled, dynamics, tmp_path / "control", policy=policy, before_open=no_odometry)
    for allow in (False, True):
        with pytest.raises(RobotError, match="--no-base"):
            rig.session.run(DanceOptions(mode="control", duration=1.0, allow_missing_checks=allow))
    assert rig.robot.commands == [] and records(tmp_path / "control") == []
    result = rig.session.run(DanceOptions(mode="control", use_base=False, duration=1.0, posture_duration=2.0))
    assert result.outcome == "completed", result.reason
    assert run_record(result)["disabled_checks"] == ["stage"]
    assert calls and all(np.allclose(call[POSE_ERROR], [0.0, 0.0, 0.0, 1.0], atol=1e-6) for call in calls)


def test_not_finite_odometry_is_never_streamed(bundle, dynamics, tmp_path):
    rig = make_rig(bundle, dynamics, tmp_path)

    def lose_the_odometry():
        rig.robot.base_pose[0] = np.nan

    after_stream(rig, 1.0, lose_the_odometry)
    result = rig.session.run(DanceOptions(mode="playback", duration=4.0, posture_duration=2.0))
    assert_stopped_cleanly(rig, result, "not_finite")
    assert all(np.isfinite(command["mobility_command"]).all() for command in streamed(rig))


def test_state_stream_stopping_during_the_posture_move_stops_it(bundle, dynamics, tmp_path):
    rig = make_rig(bundle, dynamics, tmp_path)
    handles = keep_handles(rig)
    rig.robot.freeze_state_at = rig.clock.time + 0.5
    result = rig.session.run(DanceOptions(mode="playback", duration=2.0, posture_duration=2.0))
    assert result.outcome == "stopped" and "[stale_state]" in result.reason
    assert [handle.get().finish_code for handle in handles] == [RobotCommandFeedback.FinishCode.Canceled]
    assert rig.robot.streams == []
    assert rig.robot.parameters[CUTOFF_FREQUENCY_PARAMETER] == "3"
    # stopped within a few state periods of the last state, not after the 3 s a lost state waits for
    assert rig.clock.time < 0.5 + 0.2 + 1.0


def test_control_manager_leaving_enabled_during_the_posture_move_stops_it(bundle, dynamics, tmp_path):
    rig = make_rig(bundle, dynamics, tmp_path)
    handles = keep_handles(rig)
    original_step, sent = rig.robot.step, []

    def step():
        original_step()
        if handles and not sent:
            sent.append(rig.clock.time)
        if sent and rig.clock.time >= sent[0] + 0.5:
            # reported in the states while the controller still runs the move (fault() would cancel it at once)
            rig.robot.manager_state = ControlManagerState.State.MinorFault

    rig.robot.step = step
    result = rig.session.run(DanceOptions(mode="playback", duration=2.0, posture_duration=2.0))
    assert result.outcome == "stopped" and "[control_manager]" in result.reason
    assert [handle.get().finish_code for handle in handles] == [RobotCommandFeedback.FinishCode.Canceled]
    assert rig.robot.streams == []
    assert rig.robot.parameters[CUTOFF_FREQUENCY_PARAMETER] == "3"


@pytest.mark.parametrize("mode", ["hold", "playback"])
def test_bring_up_runs_on_states_from_before_it(mode, bundle, dynamics, tmp_path):
    def idle(robot, sdk):
        robot.manager_state = ControlManagerState.State.Idle

    rig = make_rig(bundle, dynamics, tmp_path, before_open=idle)
    # the newest state says Idle until the next one arrives; --yes answers the posture question at once
    assert rig.io.snapshot().manager_state == "Idle"
    result = rig.session.run(DanceOptions(mode=mode, duration=1.0, posture_duration=2.0, bring_up=True))
    assert result.outcome == "completed", result.reason
    assert rig.robot.manager_state == ControlManagerState.State.Enabled


def test_not_finite_joint_state_is_never_streamed(bundle, dynamics, tmp_path):
    rig = make_rig(bundle, dynamics, tmp_path)

    def lose_a_joint():
        rig.robot.position[rig.io.robot_joint_names.index("right_arm_2")] = np.nan

    after_stream(rig, 0.5, lose_a_joint)
    result = rig.session.run(DanceOptions(mode="playback", duration=2.0, posture_duration=2.0))
    assert_stopped_cleanly(rig, result, "not_finite")
    # the stop too: it holds the joints at the last targets sent
    commands = streamed(rig)
    assert all(
        np.isfinite(value).all() for command in commands for key, value in command.items() if key.endswith("_command")
    )
    np.testing.assert_array_equal(commands[-1]["right_arm_command"], commands[-2]["right_arm_command"])


# -- the start time, option ranges and the base heading


def test_start_time_rebases_the_base_path(bundle, dynamics, tmp_path):
    rig = make_rig(bundle, dynamics, tmp_path)
    motion = rig.session.motion
    assert motion.sample(motion.base_pose, 12.0)[2] == pytest.approx(-0.6, abs=0.01)
    options = DanceOptions(mode="playback", start_time=12.0, speed_scale=0.5, duration=2.0, posture_duration=2.0)
    result = rig.session.run(options)
    assert result.outcome == "completed", result.reason
    # the robot faces the start of the path: the first command is the reference velocity, no correction
    first = streamed(rig)[0]["mobility_command"]
    np.testing.assert_allclose(first, 0.5 * motion.sample(motion.base_vel_b, 12.0), atol=0.02)
    run = steps(result)
    assert run["base_error"][0] < 1e-3
    assert run["reference_base_yaw"][0] == pytest.approx(0.0, abs=1e-6)
    rebased = rebase_motion(motion, 12.0)
    reference = np.array([run[f"reference_{name}"][-1] for name in BASE_DOF_NAMES])
    np.testing.assert_allclose(reference, rebased.sample(rebased.base_pose, run["motion_time"][-1]), atol=1e-5)
    assert np.hypot(run["odometry_x"][-1] - reference[0], run["odometry_y"][-1] - reference[1]) < 0.05
    assert run_record(result)["base_origin"] == pytest.approx(motion.sample(motion.base_pose, 12.0).tolist())


def test_start_time_far_from_the_motion_origin_is_not_a_path_stop(bundle, dynamics, tmp_path):
    rig = make_rig(bundle, dynamics, tmp_path)
    motion = rig.session.motion
    assert motion.sample(motion.base_pose, 6.0)[0] == pytest.approx(-0.8, abs=0.01)
    result = rig.session.run(DanceOptions(mode="playback", start_time=6.0, duration=2.0, posture_duration=2.0))
    assert result.outcome == "completed", result.reason
    assert result.summary["base_error_m"]["max"] < 0.2


def test_start_time_gives_the_policy_the_pose_error_of_the_start_frame(bundle, dynamics, tmp_path):
    controlled, _ = policy_bundle(bundle, tmp_path)
    calls = []

    def policy(observation):
        calls.append(observation.copy())
        return np.zeros(25)

    rig = make_rig(controlled, dynamics, tmp_path, policy=policy)
    result = rig.session.run(DanceOptions(mode="control", start_time=6.0, duration=1.0, posture_duration=2.0))
    assert result.outcome == "completed", result.reason
    run = steps(result)
    odometry = np.array([run["odometry_x"][0], run["odometry_y"][0], run["odometry_yaw"][0]])
    rebased = rebase_motion(rig.session.motion, 6.0)
    # the first decision looks one decision (0.1 s) ahead
    dx, dy, dyaw = base_error_in_body(rebased.sample(rebased.base_pose, 6.1), odometry)
    observed = calls[0][POSE_ERROR]
    np.testing.assert_allclose(observed, [dx, dy, math.sin(dyaw), math.cos(dyaw)], atol=1e-6)
    assert np.hypot(observed[0], observed[1]) < 0.1  # in the motion's frame it would be about 0.8 m
    # the phase stays in the motion's own time
    assert calls[0][0] == pytest.approx(6.1 / rig.session.motion.duration, abs=1e-6)


def test_start_time_zero_keeps_the_motion_path(bundle, dynamics, tmp_path):
    rig = make_rig(bundle, dynamics, tmp_path)
    result = rig.session.run(DanceOptions(mode="playback", duration=1.0, posture_duration=2.0))
    assert result.outcome == "completed", result.reason
    run, motion = steps(result), rig.session.motion
    period = 1.0 / rig.contract.rate
    times = [0.0 + step * period * 1.0 for step in range(len(run))]  # as the runtime computes them
    expected = np.array([motion.sample(motion.base_pose, t) for t in times])
    # steps.csv keeps 7 significant digits
    written = np.vectorize(lambda value: float(f"{value:.7g}"))(expected)
    for axis, name in enumerate(BASE_DOF_NAMES):
        np.testing.assert_array_equal(run[f"reference_{name}"], written[:, axis])
    assert run_record(result)["base_origin"] == [0.0, 0.0, 0.0]


@pytest.mark.parametrize(
    ("mode", "start_time", "duration", "flag"),
    [
        ("playback", -1.0, None, "--start-time"),
        ("playback", 24.0, None, "--start-time"),
        ("hold", 30.0, None, "--start-time"),
        ("playback", 0.0, 0.0, "--duration"),
        ("hold", 0.0, -1.0, "--duration"),
        ("dry-run", float("nan"), None, "--start-time"),
        # less than one control step (10 ms) left: a run of no steps after the posture move
        ("playback", 23.997, None, "--start-time"),
        ("playback", 0.0, 0.001, "--duration"),
        ("hold", 0.0, 0.001, "--duration"),
        ("hold", 0.0, math.inf, "--duration"),
    ],
)
def test_options_out_of_range_are_refused(mode, start_time, duration, flag, bundle, dynamics, tmp_path):
    rig = make_rig(bundle, dynamics, tmp_path)
    with pytest.raises(ValueError, match=flag):
        rig.session.run(DanceOptions(mode=mode, start_time=start_time, duration=duration, posture_duration=2.0))
    assert rig.robot.commands == [] and records(tmp_path) == []


def test_hold_of_duration_zero_holds_for_three_seconds(bundle, dynamics, tmp_path):
    rig = make_rig(bundle, dynamics, tmp_path)
    result = rig.session.run(DanceOptions(mode="hold", duration=0.0, posture_duration=2.0))
    assert result.outcome == "completed", result.reason
    assert result.summary["steps"] == round(3.0 * rig.contract.rate)


@pytest.mark.parametrize(
    ("threshold", "value", "message"),
    [
        ("max_start_posture_error", math.nan, "is not a number"),
        ("max_start_posture_error", math.inf, "must be more than 0 and finite"),
        ("max_base_yaw_error", 0.0, "must be more than 0 and finite"),
        ("max_base_yaw_error", math.inf, "must be more than 0 and finite"),
        ("max_tracking_error", math.nan, "is not a number"),
        ("stage_half_size", (2.0, math.nan), "is not a number"),
    ],
)
def test_thresholds_that_turn_a_check_off_are_refused(threshold, value, message, bundle, dynamics, tmp_path):
    rig = make_rig(bundle, dynamics, tmp_path)
    safety = DanceSafetyConfig(**{threshold: value})
    flag = "--" + threshold.replace("_", "-")
    with pytest.raises(ValueError, match=f"{flag} {message}"):
        rig.session.run(DanceOptions(mode="playback", duration=1.0, posture_duration=2.0, safety=safety))
    assert rig.robot.commands == [] and records(tmp_path) == []


POSTURE_DURATION = "--posture-duration must be more than 0 and finite."
LEAD_TIME = "--lead-time must be at least 0 and finite."
STAGE_HALF_SIZE = "--stage-half-size must be more than 0 in x and y."


@pytest.mark.parametrize(
    ("changed", "message"),
    [
        ({"posture_duration": 0.0}, POSTURE_DURATION),
        ({"posture_duration": -2.0}, POSTURE_DURATION),
        ({"posture_duration": math.nan}, POSTURE_DURATION),
        ({"posture_duration": math.inf}, POSTURE_DURATION),
        ({"posture_duration": math.nan, "move_to_start": False}, "--posture-duration must be at least 0 and finite."),
        ({"posture_duration": -2.0, "move_to_start": False}, "--posture-duration must be at least 0 and finite."),
        ({"posture_duration": math.inf, "move_to_start": False}, "--posture-duration must be at least 0 and finite."),
        ({"lead_time": math.nan}, LEAD_TIME),
        ({"lead_time": -0.1}, LEAD_TIME),
        ({"lead_time": math.inf}, LEAD_TIME),
        ({"stage_half_size": (2.0, 0.0)}, STAGE_HALF_SIZE),
        ({"stage_half_size": (-1.0, -1.0)}, STAGE_HALF_SIZE),
        ({"stage_half_size": (-0.5, math.inf)}, STAGE_HALF_SIZE),
        ({"max_loop_delay": 0.0}, "--max-loop-delay must be more than 0."),
        ({"max_loop_delay": -1.0}, "--max-loop-delay must be more than 0."),
        ({"max_state_age": 0.0}, "--max-state-age must be more than 0."),
        ({"max_state_age": -1.0}, "--max-state-age must be more than 0."),
    ],
)
@pytest.mark.parametrize("mode", ["dry-run", "playback"])
def test_options_with_which_no_run_can_succeed_are_refused(changed, message, mode, bundle, dynamics, tmp_path):
    """A posture move of no time or of none that ends, a target lead that is no time, a stage of no size, a loop
    or a state that is late by definition: each of them used to end the run after the robot was connected, some
    after it had moved. They are usage errors like a speed scale of 2, in every mode."""
    rig = make_rig(bundle, dynamics, tmp_path)
    fields = {field.name for field in dataclasses.fields(DanceSafetyConfig)}
    safety = DanceSafetyConfig(**{name: value for name, value in changed.items() if name in fields})
    options = {"posture_duration": 2.0, **{name: value for name, value in changed.items() if name not in fields}}
    with pytest.raises(ValueError, match=re.escape(message)):
        rig.session.run(DanceOptions(mode=mode, duration=1.0, safety=safety, **options))
    assert rig.robot.commands == [] and records(tmp_path) == []


@pytest.mark.parametrize(
    "changed",
    [
        {"posture_duration": 0.0, "move_to_start": False},
        {"posture_duration": 0.001},
        {"lead_time": 0.0},
        {"stage_half_size": (math.inf, math.inf)},
        {"stage_half_size": (0.001, 40.0)},
        {"max_loop_delay": math.inf},
        {"max_state_age": math.inf},
    ],
)
def test_options_at_the_edge_of_what_can_run_are_still_taken(changed, bundle, dynamics, tmp_path):
    rig = make_rig(bundle, dynamics, tmp_path)
    fields = {field.name for field in dataclasses.fields(DanceSafetyConfig)}
    safety = DanceSafetyConfig(**{name: value for name, value in changed.items() if name in fields})
    options = {name: value for name, value in changed.items() if name not in fields}
    for mode in ("dry-run", "playback", "hold"):
        rig.session.check_options(DanceOptions(mode=mode, duration=1.0, safety=safety, **options))


@pytest.mark.parametrize("rate", [0.0, -5.0, math.nan, math.inf])
def test_a_state_rate_no_robot_can_send_at_is_a_usage_error(rate, bundle, dynamics, tmp_path, capsys):
    """The rate is an option of ``run_dance.py``, not of a run, so the check is told it: 0 used to mean 200 Hz
    without a word, and with the others the robot was connected and no state ever arrived."""
    rig = make_rig(bundle, dynamics, tmp_path / "rig")
    with pytest.raises(ValueError, match=re.escape("--state-rate must be more than 0 and finite.")):
        rig.session.check_options(DanceOptions(), state_rate=rate)
    for taken in (None, 200.0, 500, 0.5):
        rig.session.check_options(DanceOptions(), state_rate=taken)
    rig.session.check_options(DanceOptions())

    sdk = FakeSdk(FakeRobot(FakeClock(), None, np.zeros(26)))
    arguments = ["--bundle", str(bundle), "--address", "fake:50051", "--log-dir", str(tmp_path / "runs")]
    assert run_dance.main([*arguments, "--state-rate", str(rate)], sdk=sdk) == 2
    assert sdk.requests == [] and "error: --state-rate must be more than 0 and finite." in capsys.readouterr().out


def test_run_dance_refuses_the_options_of_a_run_that_cannot_succeed_before_it_connects(bundle, tmp_path, capsys):
    sdk = FakeSdk(FakeRobot(FakeClock(), None, np.zeros(26)))
    arguments = ["--bundle", str(bundle), "--address", "fake:50051", "--log-dir", str(tmp_path)]
    for option, message in (
        (("--posture-duration", "0"), POSTURE_DURATION),
        (("--lead-time", "nan"), LEAD_TIME),
        (("--stage-half-size", "2", "0"), STAGE_HALF_SIZE),
        (("--max-loop-delay", "0"), "--max-loop-delay must be more than 0."),
        (("--max-state-age", "-1"), "--max-state-age must be more than 0."),
    ):
        assert run_dance.main([*arguments, *option], sdk=sdk) == 2
        assert f"error: {message}" in capsys.readouterr().out
    assert sdk.requests == [] and records(tmp_path) == []


def test_run_dance_refuses_a_start_time_outside_the_motion(bundle, tmp_path, capsys):
    sdk = FakeSdk(FakeRobot(FakeClock(), None, np.zeros(26)))
    arguments = ["--bundle", str(bundle), "--address", "fake:50051", "--log-dir", str(tmp_path)]
    assert run_dance.main([*arguments, "--start-time", "30"], sdk=sdk) == 2
    assert sdk.requests == []  # never connected
    assert "error: --start-time must be at least 0 and less than the motion's 24 s." in capsys.readouterr().out
    # the option errors of before are usage errors now too
    assert run_dance.main([*arguments, "--mode", "playback", "--enable-motion", "--speed-scale", "2"], sdk=sdk) == 2
    assert run_dance.main([*arguments, "--max-base-yaw-error", "nan"], sdk=sdk) == 2
    assert sdk.requests == []


def test_run_dance_passes_the_start_gate_options(bundle, dynamics, tmp_path, monkeypatch):
    rig = make_rig(bundle, dynamics, tmp_path / "rig", before_open=no_model)

    def io_on_the_fake_clock(sdk, address, contract, **robot):
        return DanceRobotIO(sdk, address, contract, now=rig.clock.now, sleep=rig.clock.sleep, **robot)

    def session_on_the_fake_clock(*args, **kwargs):
        # the session compares its own clock with the times the states arrived
        return dance_session.DanceSession(*args, now=rig.clock.now, sleep=rig.clock.sleep, **kwargs)

    monkeypatch.setattr(run_dance, "DanceRobotIO", io_on_the_fake_clock)
    monkeypatch.setattr(run_dance, "DanceSession", session_on_the_fake_clock)
    # a loopback address: --yes is for the simulator (the fake ignores the address)
    arguments = ["--bundle", str(bundle), "--address", "127.0.0.1:50051", "--log-dir", str(tmp_path / "runs")]
    arguments += ["--mode", "hold", "--enable-motion", "--duration", "0.5", "--no-state-record", "--yes"]
    arguments += ["--max-start-posture-error", "0.07", "--max-base-yaw-error", "0.6", "--allow-missing-checks"]
    assert run_dance.main(arguments, sdk=rig.sdk) == 0
    [record] = records(tmp_path / "runs")
    run = json.loads((record / "run.json").read_text())
    assert run["options"]["allow_missing_checks"] is True
    assert run["options"]["safety"]["max_start_posture_error"] == 0.07
    assert run["options"]["safety"]["max_base_yaw_error"] == 0.6
    assert run["disabled_checks"] == ["link_distance", "joint_range"]


def test_rebase_motion_keeps_the_error_in_the_base_frame(bundle):
    motion = load_dance_contract(bundle).load_motion()
    path = motion.base_pose.copy()
    rng = np.random.default_rng(0)
    for start in rng.uniform(0.0, motion.duration, 4):
        rebased = rebase_motion(motion, start)
        np.testing.assert_allclose(rebased.sample(rebased.base_pose, start), 0.0, atol=1e-12)
        assert rebased.base_vel_b is motion.base_vel_b and rebased.joint_pos is motion.joint_pos
        assert rebased.duration == motion.duration
        x0, y0, yaw0 = motion.sample(motion.base_pose, start)
        cos, sin = math.cos(yaw0), math.sin(yaw0)
        for t in rng.uniform(0.0, motion.duration, 4):
            # an odometry pose in the motion's frame and the same pose in the frame of the start
            pose = motion.sample(motion.base_pose, t) + rng.normal(0.0, [0.3, 0.3, 0.5])
            moved = np.array(
                [
                    cos * (pose[0] - x0) + sin * (pose[1] - y0),
                    -sin * (pose[0] - x0) + cos * (pose[1] - y0),
                    pose[2] - yaw0,
                ]
            )
            np.testing.assert_allclose(
                base_error_in_body(rebased.sample(rebased.base_pose, t), moved),
                base_error_in_body(motion.sample(motion.base_pose, t), pose),
                atol=1e-12,
            )
        # the world-frame velocity turns with the path; in the base frame it is the same
        yaw, vw = rebased.base_pose[:, 2], rebased.base_vel_w
        body = np.stack(
            (np.cos(yaw) * vw[:, 0] + np.sin(yaw) * vw[:, 1], -np.sin(yaw) * vw[:, 0] + np.cos(yaw) * vw[:, 1]), axis=1
        )
        np.testing.assert_allclose(body, motion.base_vel_b[:, :2], atol=1e-12)
    np.testing.assert_array_equal(motion.base_pose, path)  # the bundle's motion is left as it was


def test_heading_error_stops_the_dance(bundle, dynamics, tmp_path):
    controlled, _ = policy_bundle(bundle, tmp_path)
    rig = make_rig(controlled, dynamics, tmp_path, policy=lambda observation: np.zeros(25))

    def turn():
        rig.robot.base_pose[2] += 1.0  # the base is turned on the spot, e.g. by a wheel that slips

    after_stream(rig, 1.0, turn)
    result = rig.session.run(DanceOptions(mode="control", duration=4.0, posture_duration=2.0))
    assert_stopped_cleanly(rig, result, "base_tracking")
    assert "heading" in result.reason


def test_heading_check_wraps_the_angle(bundle, dynamics, tmp_path):
    rig = make_rig(bundle, dynamics, tmp_path)
    monitor = DanceSafetyMonitor(
        DanceSafetyConfig(), rig.contract, rig.io.dance_ids, rig.session.kinematics, rig.clock.now
    )
    assert monitor.check_base(np.array([0.0, 0.0, -3.1]), np.array([0.0, 0.0, 3.1])) == 0.0
    with pytest.raises(SafetyViolation, match=r"heading is 0\.88 rad"):
        monitor.check_base(np.array([0.0, 0.0, -2.7]), np.array([0.0, 0.0, 2.7]))


def test_base_kept_still_logs_no_base_error_and_keeps_the_stage_check(bundle, dynamics, tmp_path):
    rig = make_rig(bundle, dynamics, tmp_path / "still")
    result = rig.session.run(DanceOptions(mode="playback", use_base=False, duration=1.0, posture_duration=2.0))
    assert result.outcome == "completed", result.reason
    # not 0: the odometry compared with itself would read as perfect tracking
    assert np.isnan(steps(result)["base_error"]).all() and result.summary["base_error_m"] is None
    rig = make_rig(bundle, dynamics, tmp_path / "pushed")

    def push():
        rig.robot.base_pose[0] = 2.5  # pushed off the stage

    after_stream(rig, 0.5, push)
    result = rig.session.run(DanceOptions(mode="playback", use_base=False, duration=2.0, posture_duration=2.0))
    assert_stopped_cleanly(rig, result, "stage")


def test_start_question_says_where_the_base_goes_and_how_the_start_moves(bundle, dynamics, tmp_path):
    questions = []

    def answer(question):
        questions.append(question)
        return not question.startswith("Start")

    rig = make_rig(bundle, dynamics, tmp_path, confirm=answer)
    options = DanceOptions(mode="playback", start_time=12.0, speed_scale=0.5, duration=2.0, posture_duration=2.0)
    assert rig.session.run(options).outcome == "declined"
    question = questions[-1]
    assert question.startswith("Start the playback of 2.0 s at speed 0.5? It starts 12 s into the motion, from rest")
    # 2 s at half speed: motion time 12 to 13 s, frames 600 to 650 of the path from the start
    rebased = rebase_motion(rig.session.motion, 12.0)
    reach = np.hypot(*rebased.base_pose[600:651, :2].T).max()
    assert f"The base will drive up to {reach:.2f} m from here (farthest" in question
    rig = make_rig(bundle, dynamics, tmp_path / "still", confirm=answer)
    assert rig.session.run(DanceOptions(mode="playback", use_base=False, posture_duration=2.0)).outcome == "declined"
    assert questions[-1].endswith("? The base stays still.")


# -- --yes skips every question: only a simulator on a loopback address may skip them


@pytest.mark.parametrize("mode", ["hold", "playback", "control"])
def test_yes_is_refused_for_a_robot_address_in_sending_modes(mode, capsys, monkeypatch):
    # an SDK import or a bundle read before the refusal would fail differently: neither may happen
    monkeypatch.setitem(sys.modules, "rby1_sdk", None)
    arguments = ["--bundle", "x", "--address", "192.168.30.1:50051", "--mode", mode, "--enable-motion", "--yes"]
    assert run_dance.main(arguments) == 2
    out = capsys.readouterr().out
    assert "error: --yes skips every confirmation and is for the simulator only" in out
    assert "for the robot at 192.168.30.1:50051." in out


@pytest.mark.parametrize(
    ("address", "loopback"),
    [
        ("127.0.0.1:50063", True),
        ("127.0.0.1", True),
        ("localhost:50051", True),
        ("LocalHost:50051", True),
        ("[::1]:50051", True),
        ("::1", True),
        ("fake:50051", False),
        ("192.168.30.1:50051", False),
        ("[fe80::1]:50051", False),
        ("robot.local:50051", False),
        ("", False),
    ],
)
def test_loopback_addresses(address, loopback):
    assert run_dance.is_loopback(address) is loopback


def test_yes_is_accepted_in_dry_run_and_on_loopback(tmp_path, capsys):
    missing = str(tmp_path / "missing")
    # each run gets as far as the missing bundle (exit 1), not to the --yes refusal (exit 2)
    assert run_dance.main(["--bundle", missing, "--address", "192.168.30.1:50051", "--yes"], sdk=object()) == 1
    arguments = ["--bundle", missing, "--address", "127.0.0.1:50063", "--mode", "hold", "--enable-motion", "--yes"]
    assert run_dance.main(arguments, sdk=object()) == 1
    out = capsys.readouterr().out
    assert out.count("error: ") == 2 and "simulator" not in out
