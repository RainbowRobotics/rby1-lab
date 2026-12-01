# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The stages of a run against the fake robot: what is sent, when a run stops, and what is left behind."""

import dataclasses
import errno
import json
import os
import signal
from types import SimpleNamespace

import numpy as np
import pytest
from fake_sdk import ControlManagerState, FakeClock, FakeRobot, FakeSdk

import run_reach
from rby1_reach_runtime.contract import ContractError
from rby1_reach_runtime.geometry import pose_error
from rby1_reach_runtime.kinematics import RobotKinematics
from rby1_reach_runtime.robot_io import CUTOFF_FREQUENCY_PARAMETER, RobotError, RobotIO
from rby1_reach_runtime.run_log import RunLog
from rby1_reach_runtime.safety import SafetyViolation
from rby1_reach_runtime.session import ReachSession, RunOptions
from rby1_reach_runtime.targets import make_targets


def make_rig(contract, policy, workspace, dynamics, tmp_path, joint_position=None, confirm=True):
    clock = FakeClock()
    start = contract.default_joint_position if joint_position is None else joint_position
    robot = FakeRobot(clock, dynamics, start)
    sdk = FakeSdk(robot)
    io = RobotIO(sdk, "fake:50051", contract, now=clock.now, sleep=clock.sleep)
    lines, questions = [], []

    def ask(question):
        questions.append(question)
        return confirm

    session = ReachSession(
        io, contract, policy, workspace, tmp_path, now=clock.now, sleep=clock.sleep, report=lines.append, confirm=ask
    )
    return SimpleNamespace(clock=clock, robot=robot, sdk=sdk, io=io, session=session, lines=lines, questions=questions)


@pytest.fixture()
def rig(contract, policy, workspace, dynamics, tmp_path):
    rig = make_rig(contract, policy, workspace, dynamics, tmp_path)
    rig.session.open(200.0)
    return rig


def schedule_factory(workspace, kind="current", **options):
    def make(current_pose, center_pose, policy_frame_pose):
        return make_targets(
            kind,
            hold_time=8.0,
            current_pose=current_pose,
            center_pose=center_pose,
            policy_frame_pose=policy_frame_pose,
            workspace=workspace,
            **options,
        )

    return make


def streamed_arm_targets(rig):
    return np.stack([command["right_arm_command"] for command in rig.robot.commands if command["streamed"]])


def test_read_only_sends_nothing_and_changes_nothing(rig, contract):
    report = rig.session.read_only(1.0, 200.0)
    assert rig.sdk.requests == [("fake:50051", "m")]
    assert rig.robot.commands == [] and rig.robot.streams == []
    assert rig.robot.parameters == rig.robot.stored_parameters
    assert report["state_rate_hz"]["measured"] == pytest.approx(200.0, rel=0.02)
    assert report["parameters"][CUTOFF_FREQUENCY_PARAMETER] == "3"
    assert report["control_manager"]["state"] == "Enabled"
    assert max(report["posture_error_rad"].values()) < 1.0e-6
    json.dumps(report)


@pytest.mark.usefixtures("position_bundle")
def test_dry_run_computes_but_sends_nothing(rig, contract, workspace):
    rig.robot.servoed = False  # a dry run needs neither servo nor control manager
    result = rig.session.run(RunOptions(mode="dry-run", duration=2.0), schedule_factory(workspace))
    assert result.outcome == "completed"
    assert rig.robot.commands == [] and rig.robot.streams == []
    assert rig.robot.parameters[CUTOFF_FREQUENCY_PARAMETER] == "3"
    assert result.summary["steps"] == 200
    assert result.summary["step_period_ms"]["median"] == pytest.approx(10.0, abs=0.01)
    rows = np.loadtxt(result.log_directory / "steps.csv", delimiter=",", skiprows=1)
    header = (result.log_directory / "steps.csv").read_text().splitlines()[0].split(",")
    assert rows.shape == (200, len(header)) and np.all(np.isfinite(rows))
    run = json.loads((result.log_directory / "run.json").read_text())
    assert run["bundle"]["contract_sha256"] == contract.sha256 and run["outcome"]["result"] == "completed"


@pytest.mark.usefixtures("position_bundle")
def test_hold_streams_the_measured_posture(rig, contract, workspace):
    result = rig.session.run(RunOptions(mode="hold", duration=2.0), schedule_factory(workspace))
    assert result.outcome == "completed"
    targets = streamed_arm_targets(rig)
    assert len(targets) == 200
    assert np.abs(targets - contract.arm_default_position).max() < 1.0e-9
    for command in rig.robot.commands:
        assert command["minimum_time"] == pytest.approx(contract.minimum_time)
        assert np.allclose(command["torso_command"], contract.default_joint_position[4:10])
        assert np.allclose(command["left_arm_command"], contract.default_joint_position[17:24])
    # the stream is closed, the controller is idle, and the robot's filter setting is back
    assert rig.robot.streams[0].cancelled
    assert rig.robot.control_state == ControlManagerState.ControlState.Idle
    assert rig.robot.parameters[CUTOFF_FREQUENCY_PARAMETER] == "3"
    assert rig.robot.stored_parameters[CUTOFF_FREQUENCY_PARAMETER] == "3"
    assert np.abs(rig.robot.position - contract.default_joint_position).max() < 1.0e-6


@pytest.mark.usefixtures("position_bundle")
def test_command_filter_is_set_for_the_run(rig, contract, workspace):
    seen = []
    send = rig.io.send
    rig.io.send = lambda command: (seen.append(rig.robot.parameters[CUTOFF_FREQUENCY_PARAMETER]), send(command))[1]
    rig.session.run(RunOptions(mode="hold", duration=0.5), schedule_factory(workspace))
    assert set(seen) == {f"{contract.cutoff_frequency:g}"}


@pytest.mark.usefixtures("position_bundle")
def test_control_reaches_the_target_and_comes_to_rest(rig, contract, workspace, kinematics):
    options = RunOptions(mode="control", duration=8.0, settle_time=1.0)
    result = rig.session.run(options, schedule_factory(workspace, "offset", offset=(0.0, 0.03, 0.05)))
    assert result.outcome == "completed", result.reason
    assert "Start closed-loop control" in rig.questions[-1]
    targets = streamed_arm_targets(rig)
    assert len(targets) == 900
    assert np.all(targets >= contract.lower_limit - 1.0e-9) and np.all(targets <= contract.upper_limit + 1.0e-9)
    assert result.summary["peak_joint_speed_rad_s"] <= contract.velocity_limit * 1.05
    rows = np.loadtxt(result.log_directory / "steps.csv", delimiter=",", skiprows=1)
    header = (result.log_directory / "steps.csv").read_text().splitlines()[0].split(",")
    position_error = rows[:, header.index("position_error")]
    assert position_error[0] == pytest.approx(np.linalg.norm([0.03, 0.05]), abs=1.0e-3)
    assert position_error[700:800].mean() < 0.015, "the arm does not settle on the target"
    # while settling, one fixed posture is streamed and the arm ends at rest
    assert np.abs(targets[800:] - targets[800]).max() < 1.0e-12
    assert np.abs(rig.robot.velocity).max() < 0.02
    assert rig.robot.streams[0].cancelled


@pytest.mark.usefixtures("position_bundle")
def test_replay_follows_the_trained_controller_model(rig, contract, workspace, trace):
    from rby1_reach_runtime.reference_model import simulate_core_reference

    options = RunOptions(mode="replay", duration=6.0, replay_scale=0.5, settle_time=1.0)
    result = rig.session.run(options, schedule_factory(workspace))
    assert result.outcome == "completed", result.reason
    assert "Replay the recorded joint targets" in rig.questions[-1]
    rows = np.loadtxt(result.log_directory / "steps.csv", delimiter=",", skiprows=1)
    header = (result.log_directory / "steps.csv").read_text().splitlines()[0].split(",")
    targets = rows[:, [header.index(f"target_{name}") for name in contract.arm_joint_names]]
    measured = rows[:, [header.index(f"q_{name}") for name in contract.arm_joint_names]]
    assert len(rows) == 700
    assert np.abs(measured - measured[0]).max() > 0.05, "the replay did not move the arm"
    # the recorded targets are sent, limited to the allowed lead over the measured position
    posture = contract.arm_default_position
    recorded = trace["joint_target"][(np.arange(600) / contract.rate * contract.trace_rate).astype(int)]
    expected = posture + 0.5 * (recorded - posture)
    lead = contract.max_target_lead
    expected = np.clip(expected, measured[:600] - lead, measured[:600] + lead)
    assert np.abs(targets[:600] - expected).max() < 1.0e-6
    # The fake robot runs the core's synchronized generator, so the core model explains its motion.
    # A command sent on a step acts on the controller's next tick.
    _, reference, _ = simulate_core_reference(
        targets,
        np.arange(len(targets)) / contract.rate,
        measured[0],
        controller_period=contract.controller_period,
        velocity_limit=contract.velocity_limit,
        acceleration_limit=contract.acceleration_limit,
        minimum_time=contract.minimum_time,
        cutoff_frequency=contract.cutoff_frequency,
        delay=contract.controller_period,
        duration=len(targets) / contract.rate,
    )
    step = round(1.0 / (contract.rate * contract.controller_period))
    error = reference[::step][: len(measured)] - measured
    assert np.abs(error).max() < 1.0e-5
    assert np.abs(rig.robot.velocity).max() < 0.02


def test_error_is_reported_before_each_new_target(rig, workspace):
    options = RunOptions(mode="control", duration=40.0, settle_time=1.0)
    result = rig.session.run(options, schedule_factory(workspace, "square", size=0.03))
    assert result.outcome == "completed", result.reason
    reports = [line for line in rig.lines if line.startswith("target ")]
    assert [line.split(":")[0] for line in reports] == [f"target {i}/5" for i in range(1, 6)]
    # the printed error is the one of the last step before the target changed
    rows = np.loadtxt(result.log_directory / "steps.csv", delimiter=",", skiprows=1)
    header = (result.log_directory / "steps.csv").read_text().splitlines()[0].split(",")
    last_step = rows[799]
    expected = f"position error {last_step[header.index('position_error')] * 100.0:.2f} cm"
    assert expected in reports[0]
    assert "orientation error" in reports[0] and reports[0].endswith("deg")


def test_kill_request_ends_the_run_like_ctrl_c(rig, workspace):
    # the terminal is closed or the process is asked to stop while the arm is under control
    original_step = rig.robot.step
    sent = []

    def step():
        original_step()
        if not sent and rig.clock.time > 2.0 and rig.robot.streams:
            sent.append(True)
            os.kill(os.getpid(), signal.SIGTERM)

    rig.robot.step = step
    result = rig.session.run(RunOptions(mode="control", duration=20.0), schedule_factory(workspace, "center"))
    assert result.outcome == "interrupted"
    assert result.summary["duration_s"] < 3.0
    assert rig.robot.streams[0].cancelled
    assert (result.log_directory / "run.json").is_file() and (result.log_directory / "steps.csv").is_file()
    assert rig.robot.parameters[CUTOFF_FREQUENCY_PARAMETER] == "3"
    assert signal.getsignal(signal.SIGTERM) is signal.SIG_DFL


def signal_handlers() -> dict:
    return {number: signal.getsignal(number) for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}


class FailingPolicy:
    """The policy under test, raising on one call."""

    def __init__(self, policy, failing_call: int):
        self.policy, self.failing_call, self.calls = policy, failing_call, 0
        self.observation_dim, self.action_dim = policy.observation_dim, policy.action_dim

    def __call__(self, observation):
        self.calls += 1
        if self.calls == self.failing_call:
            raise RuntimeError("the policy failed")
        return self.policy(observation)


def test_reach_records_an_unexpected_error(contract, policy, workspace, dynamics, tmp_path):
    rig = make_rig(contract, FailingPolicy(policy, 5), workspace, dynamics, tmp_path)
    rig.session.open(200.0)
    before = signal_handlers()
    with pytest.raises(RuntimeError, match="the policy failed"):
        rig.session.run(RunOptions(mode="control", duration=2.0), schedule_factory(workspace, "center"))
    [record] = tmp_path.glob("*_control")
    run = json.loads((record / "run.json").read_text())
    assert run["outcome"]["result"] == "error" and run["error"]["type"] == "RuntimeError"
    assert "Traceback" in run["error"]["traceback"]
    # the new key comes after the ones records had before
    assert list(run)[-3:] == ["robot_reported_reference", "error", "summary"]
    assert rig.robot.streams[0].cancelled
    assert rig.robot.parameters[CUTOFF_FREQUENCY_PARAMETER] == "3"
    assert signal_handlers() == before


def test_reach_restores_signal_handlers_when_the_record_fails(rig, workspace, monkeypatch):
    def full_disk(self, metadata):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(RunLog, "write", full_disk)
    before = signal_handlers()
    with pytest.raises(OSError, match="No space left"):
        rig.session.run(RunOptions(mode="hold", duration=0.5), schedule_factory(workspace))
    assert signal_handlers() == before
    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler
    assert signal.getsignal(signal.SIGTERM) is signal.SIG_DFL
    assert rig.robot.streams[0].cancelled


def test_control_needs_confirmation(contract, policy, workspace, dynamics, tmp_path):
    rig = make_rig(contract, policy, workspace, dynamics, tmp_path, confirm=False)
    rig.session.open(200.0)
    with pytest.raises(RobotError, match="not confirmed"):
        rig.session.run(RunOptions(mode="control", duration=2.0), schedule_factory(workspace))
    assert rig.robot.commands == []
    assert rig.robot.parameters[CUTOFF_FREQUENCY_PARAMETER] == "3"


def test_fault_stops_the_run(rig, workspace):
    rig.robot.fault_at = rig.clock.time + 1.0
    result = rig.session.run(RunOptions(mode="hold", duration=5.0), schedule_factory(workspace))
    assert result.outcome == "stopped" and "control_manager" in result.reason
    assert result.summary["steps"] < 110
    assert rig.robot.streams[0].cancelled
    assert rig.robot.manager_state == ControlManagerState.State.MajorFault  # never cleared by itself
    assert rig.robot.parameters[CUTOFF_FREQUENCY_PARAMETER] == "3"


def test_missing_state_stops_the_run(rig, workspace):
    rig.robot.freeze_state_at = rig.clock.time + 1.0
    result = rig.session.run(RunOptions(mode="hold", duration=5.0), schedule_factory(workspace))
    assert result.outcome == "stopped" and "stale_state" in result.reason
    assert result.summary["duration_s"] < 1.2
    assert rig.robot.streams[0].cancelled


def test_wrong_posture_is_refused_before_anything_is_sent(contract, policy, workspace, dynamics, tmp_path):
    posture = contract.default_joint_position.copy()
    posture[18] += 0.3  # left arm
    rig = make_rig(contract, policy, workspace, dynamics, tmp_path, joint_position=posture)
    rig.session.open(200.0)
    with pytest.raises(SafetyViolation, match="posture"):
        rig.session.run(RunOptions(mode="hold", duration=2.0), schedule_factory(workspace))
    assert rig.robot.commands == []
    assert rig.robot.parameters[CUTOFF_FREQUENCY_PARAMETER] == "3"


def test_posture_motion_brings_the_robot_to_the_trained_posture(contract, policy, workspace, dynamics, tmp_path):
    posture = contract.default_joint_position.copy()
    posture[10:17] += [0.2, -0.2, 0.1, 0.3, 0.0, -0.2, 0.1]
    posture[18] += 0.3
    rig = make_rig(contract, policy, workspace, dynamics, tmp_path, joint_position=posture)
    rig.session.open(200.0)
    options = RunOptions(mode="hold", duration=1.0, move_to_posture=True, posture_duration=4.0)
    result = rig.session.run(options, schedule_factory(workspace))
    assert result.outcome == "completed"
    assert not rig.robot.commands[0]["streamed"] and rig.robot.commands[0]["minimum_time"] == 4.0
    assert "Move torso and both arms" in rig.questions[0]
    assert np.abs(rig.robot.position - contract.default_joint_position).max() < 1.0e-3


def test_only_the_arm_moves_when_the_current_posture_is_held(contract, policy, workspace, dynamics, tmp_path):
    # the torso leans forward and is twisted, the left arm is somewhere else
    kinematics = RobotKinematics(
        dynamics,
        contract.joint_names,
        contract.command_frame,
        contract.command_body,
        contract.policy_frame,
        body_offset=contract.command_body_offset,
    )
    posture = contract.default_joint_position.copy()
    names = contract.joint_names
    for name, value in (("torso_1", 0.3), ("torso_2", -0.6), ("torso_3", 0.5), ("torso_5", 0.4), ("left_arm_3", -1.0)):
        posture[names.index(name)] += value
    rig = make_rig(contract, policy, workspace, dynamics, tmp_path, joint_position=posture)
    rig.session.open(200.0)
    options = RunOptions(mode="control", duration=8.0, hold_current_posture=True)
    result = rig.session.run(options, schedule_factory(rig.session.workspace, "center"))
    assert result.outcome == "completed", result.reason
    assert "held where they are" in "\n".join(rig.lines)
    held = rig.io.held_ids
    for command in rig.robot.commands:
        assert np.allclose(command["torso_command"], posture[4:10])
        assert np.allclose(command["left_arm_command"], posture[17:24])
    assert np.abs(rig.robot.position[held] - posture[held]).max() < 1.0e-6
    # The target is the wrist pose of the work posture on the torso as it stands now. Relative to
    # the torso it is the trained center, so the arm ends where it does with the trained torso posture.
    assert result.summary["final_position_error_m"] < 0.02
    center = kinematics.pose_in_policy_frame(contract.default_joint_position)
    expected = contract.arm_default_position + contract.action_scale * policy(center.astype(np.float32))
    assert np.abs(rig.robot.position[contract.arm_ids] - expected).max() < 0.01


def test_target_in_the_command_frame_stays_where_it_is_when_the_torso_stands_elsewhere(
    contract, policy, workspace, dynamics, kinematics, tmp_path
):
    """A target is a pose in the command frame. With the torso lower, the arm reaches up to the same pose."""
    target = kinematics.pose(contract.default_joint_position)
    posture = contract.default_joint_position.copy()
    for name, value in (("torso_1", 0.3), ("torso_2", -0.6), ("torso_3", 0.3)):
        posture[contract.joint_names.index(name)] += value
    assert kinematics.pose(posture)[2] < target[2] - 0.02
    rig = make_rig(contract, policy, workspace, dynamics, tmp_path, joint_position=posture)
    rig.session.open(200.0)
    options = RunOptions(mode="control", duration=8.0, hold_current_posture=True)
    result = rig.session.run(options, schedule_factory(workspace, "pose", pose=target))
    assert result.outcome == "completed", result.reason
    distance, angle = pose_error(kinematics.pose(rig.robot.position), target)
    assert distance < 0.02 and angle < 0.1


def test_robot_that_is_not_ready_is_refused_unless_brought_up(rig, workspace):
    rig.robot.servoed = False
    with pytest.raises(RobotError, match="servo is off"):
        rig.session.run(RunOptions(mode="hold", duration=1.0), schedule_factory(workspace))
    assert rig.robot.commands == []
    result = rig.session.run(RunOptions(mode="hold", duration=1.0, bring_up=True), schedule_factory(workspace))
    assert result.outcome == "completed" and rig.robot.servoed


def test_fault_is_not_cleared_without_being_asked(rig, workspace):
    rig.robot.fault()
    with pytest.raises(RobotError, match="MajorFault"):
        rig.session.run(RunOptions(mode="hold", duration=1.0, bring_up=True), schedule_factory(workspace))
    assert rig.robot.manager_state == ControlManagerState.State.MajorFault
    options = RunOptions(mode="hold", duration=1.0, bring_up=True, reset_fault=True)
    assert rig.session.run(options, schedule_factory(workspace)).outcome == "completed"


def test_robot_with_other_joints_is_refused(contract, policy, workspace, dynamics, tmp_path):
    rig = make_rig(contract, policy, workspace, dynamics, tmp_path)
    rig.robot.model_instance.robot_joint_names = list(reversed(rig.robot.model_instance.robot_joint_names))
    with pytest.raises(ContractError, match="not one arm"):
        rig.session.open(200.0)


def test_robot_of_another_model_than_asked_for_is_refused(contract, policy, workspace, dynamics, tmp_path):
    rig = make_rig(contract, policy, workspace, dynamics, tmp_path)
    rig.io._robot_model = "a"
    with pytest.raises(ContractError, match="reports model 'M'"):
        rig.session.open(200.0)
    assert rig.robot.commands == []


def test_robot_with_other_kinematics_is_refused(contract, policy, workspace, dynamics, tmp_path):
    joint_position, pose = contract.kinematics_check[0]
    moved = pose.copy()
    moved[2] += 0.02
    other = dataclasses.replace(contract, kinematics_check=((joint_position, moved),))
    rig = make_rig(other, policy, workspace, dynamics, tmp_path)
    with pytest.raises(ContractError, match="kinematic model"):
        rig.session.open(200.0)


def test_motion_modes_need_the_enable_flag(bundle_dir, capsys):
    arguments = ["--bundle", str(bundle_dir), "--address", "fake:50051", "--mode", "control"]
    assert run_reach.main(arguments, sdk=object()) == 2
    assert "--enable-motion" in capsys.readouterr().out
    assert run_reach.main([*arguments, "--enable-motion", "--duration", "100000"], sdk=object()) == 2
