# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Target shaping, stop conditions, targets and the trained range."""

from pathlib import Path

import numpy as np
import pytest

from rby1_reach_runtime.geometry import (
    canonical_quaternion,
    pose_error,
    pose_error_vector,
    pose_from_frame,
    pose_in_frame,
    quaternion_from_matrix,
    rotation_angle,
)
from rby1_reach_runtime.safety import SafetyConfig, SafetyMonitor, SafetyViolation
from rby1_reach_runtime.targets import load_sequence, make_targets


@pytest.fixture()
def monitor(contract, kinematics):
    return SafetyMonitor(contract, SafetyConfig(), kinematics)


def test_zero_action_is_the_trained_posture(contract, monitor):
    assert np.allclose(monitor.nominal_target(np.zeros(7, dtype=np.float32)), contract.arm_default_position)
    target = monitor.target_from_action(np.zeros(7, dtype=np.float32), contract.arm_default_position)
    assert np.allclose(target, contract.arm_default_position)


def test_sent_target_stays_near_the_measured_position(contract, monitor):
    position = contract.arm_default_position
    target = monitor.target_from_action(np.full(7, 50.0, dtype=np.float32), position)
    assert monitor.max_target_lead == contract.max_target_lead
    assert np.all(np.abs(target - position) <= contract.max_target_lead + 1.0e-9)
    # a target close to the arm is sent as it is
    nominal = monitor.nominal_target(np.full(7, 0.05, dtype=np.float32)).copy()
    assert np.allclose(monitor.target_from_action(np.full(7, 0.05, dtype=np.float32), position), nominal)


def test_lead_can_be_reduced_but_not_raised(contract, kinematics):
    assert SafetyMonitor(contract, SafetyConfig(max_target_lead=0.05), kinematics).max_target_lead == 0.05
    raised = SafetyMonitor(contract, SafetyConfig(max_target_lead=5.0), kinematics)
    assert raised.max_target_lead == contract.max_target_lead


def test_target_stays_inside_trained_and_robot_limits(contract, monitor, kinematics):
    lower, upper = kinematics.position_limits()
    assert np.all(monitor.lower_limit >= lower[contract.arm_ids])
    assert np.all(monitor.upper_limit <= upper[contract.arm_ids])
    for sign in (-1.0, 1.0):
        nominal = monitor.nominal_target(np.full(7, sign * 50.0, dtype=np.float32))
        assert np.allclose(nominal, contract.lower_limit if sign < 0 else contract.upper_limit)
        position = contract.arm_default_position.copy()
        for _ in range(400):  # the arm follows the sent target as far as it goes
            position = monitor.target_from_action(np.full(7, sign * 50.0, dtype=np.float32), position).copy()
        assert np.allclose(position, contract.lower_limit if sign < 0 else contract.upper_limit)


def test_action_that_is_not_finite_stops(contract, monitor):
    action = np.zeros(7, dtype=np.float32)
    action[3] = np.nan
    with pytest.raises(SafetyViolation, match="not_finite"):
        monitor.target_from_action(action, contract.arm_default_position)


def test_state_checks(contract, monitor):
    position = contract.default_joint_position
    velocity = np.zeros_like(position)
    monitor.check_state(position, velocity, position, state_age=0.005)
    with pytest.raises(SafetyViolation, match="stale_state"):
        monitor.check_state(position, velocity, position, state_age=0.5)
    fast = velocity.copy()
    fast[contract.arm_ids[2]] = 2.0
    with pytest.raises(SafetyViolation, match="joint_speed"):
        monitor.check_state(position, fast, position, state_age=0.005)
    reference = position.copy()
    reference[contract.arm_ids[0]] += 0.5
    with pytest.raises(SafetyViolation, match="tracking"):
        monitor.check_state(position, velocity, reference, state_age=0.005)
    with pytest.raises(SafetyViolation, match="loop_delay"):
        monitor.check_loop(0.2)


def test_posture_check(contract, monitor):
    held = np.array([i for i, name in enumerate(contract.joint_names) if name.startswith(("torso", "left_arm"))])
    monitor.check_posture(contract.default_joint_position, held)
    position = contract.default_joint_position.copy()
    position[held[1]] += 0.2
    with pytest.raises(SafetyViolation, match="posture"):
        monitor.check_posture(position, held)
    # the commanded arm may be anywhere
    position = contract.default_joint_position.copy()
    position[contract.arm_ids[3]] += 0.5
    monitor.check_posture(position, held)


def test_clearance_check(contract, monitor):
    assert monitor.check_clearance(contract.default_joint_position) > 0.03
    folded = contract.default_joint_position.copy()
    folded[contract.arm_ids] = [0.0, -0.05, 1.5, -2.5, 0.0, 0.0, 0.0]  # forearm across the chest
    with pytest.raises(SafetyViolation, match="self_collision"):
        monitor.check_clearance(folded)


def test_quaternions():
    assert canonical_quaternion([0.0, 0.0, 0.0, -2.0]).tolist() == [0.0, 0.0, 0.0, 1.0]
    rotation = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    quaternion = quaternion_from_matrix(rotation)
    assert np.allclose(quaternion, [0.0, 0.0, np.sqrt(0.5), np.sqrt(0.5)])
    assert rotation_angle(quaternion, np.array([0.0, 0.0, 0.0, 1.0])) == pytest.approx(np.pi / 2)
    with pytest.raises(ValueError):
        canonical_quaternion([0.0, 0.0, 0.0, 0.0])
    # a body at the identity and a command turned a quarter about z and moved along x
    body = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
    command = np.array([0.1, 0.0, 0.0, *quaternion])
    assert np.allclose(pose_error_vector(body, command), [0.1, 0.0, 0.0, 0.0, 0.0, np.pi / 2])
    assert np.allclose(pose_error_vector(command, command), 0.0)
    assert np.allclose(pose_error_vector(command, body), [-0.1, 0.0, 0.0, 0.0, 0.0, -np.pi / 2])


def test_workspace_and_targets(contract, workspace, kinematics):
    center = kinematics.pose(contract.default_joint_position)
    frame = kinematics.policy_frame_pose(contract.default_joint_position)
    # the trained range is known in the policy frame
    assert workspace.check(center) != ""
    assert workspace.check(pose_in_frame(center, frame)) == ""
    assert np.allclose(pose_from_frame(pose_in_frame(center, frame), frame), center)
    far = pose_in_frame(center, frame)
    far[:3] += [1.0, 0.0, 0.0]
    assert "outside" in workspace.check(far)
    turned = pose_in_frame(center, frame)
    turned[3:] = [1.0, 0.0, 0.0, 0.0]
    assert workspace.check(turned) != ""

    options = dict(hold_time=4.0, current_pose=center, center_pose=center, policy_frame_pose=frame, workspace=workspace)
    square = make_targets("square", size=0.03, **options)
    assert len(square.poses) == 5 and square.index_at(0.0) == 0 and square.index_at(4.1) == 1
    assert square.index_at(1000.0) == 4 and np.allclose(square.pose_at(1000.0), center)
    random = make_targets("random", radius=0.1, max_tilt=0.3, count=6, seed=1, **options)
    assert np.all(np.linalg.norm(random.poses[:, :3] - center[:3], axis=1) <= 0.1 + 1.0e-9)
    assert np.all(random.poses[:, 6] > 0.0)
    with pytest.raises(ValueError, match="outside the trained range"):
        make_targets("offset", offset=(1.0, 0.0, 0.0), **options)
    with pytest.raises(ValueError):
        make_targets("pose", **options)


def test_sequence_file_is_played_in_order(contract, workspace, kinematics):
    path = Path(__file__).resolve().parents[1] / "targets" / "reach_sequence_m_right.npz"
    if not path.is_file():
        pytest.skip(f"no target sequence: {path}")
    center = kinematics.pose(contract.default_joint_position)
    frame = kinematics.policy_frame_pose(contract.default_joint_position)
    options = dict(hold_time=3.0, current_pose=center, center_pose=center, policy_frame_pose=frame, workspace=workspace)
    point = dict(body=contract.command_body, body_offset=contract.command_body_offset)
    try:
        poses = load_sequence(path, contract.command_frame, contract.policy_frame, frame, **point)
    except ValueError as error:
        pytest.skip(f"the repository's sequence is for another commanded point than the bundle under test: {error}")
    schedule = make_targets("sequence", sequence=poses, **options)
    assert len(schedule.poses) == len(poses) == 20 and schedule.duration == 60.0
    assert np.allclose(schedule.pose_at(3.5)[:3], poses[1, :3])
    # The file holds poses in the policy frame. Where the policy frame stands lower in the command
    # frame, e.g. on another robot model, the same targets are lower in the command frame.
    lower = frame.copy()
    lower[2] -= 0.016
    shifted = load_sequence(path, contract.command_frame, contract.policy_frame, lower, **point)
    assert np.allclose(shifted[:, :3] - poses[:, :3], [0.0, 0.0, -0.016]) and np.allclose(shifted[:, 3:], poses[:, 3:])
    with pytest.raises(ValueError, match="--target-file"):
        make_targets("sequence", **options)


def test_frame_conversion_agrees_with_the_robot_model(contract, kinematics):
    """A pose moved into the policy frame is the pose the robot's model computes in that frame directly."""
    rng = np.random.default_rng(0)
    names = contract.joint_names
    torso = [i for i, name in enumerate(names) if name.startswith("torso")]
    for _ in range(20):
        joint_position = contract.default_joint_position.copy()
        joint_position[torso] += rng.uniform(-0.5, 0.5, len(torso))
        joint_position[contract.arm_ids] += rng.uniform(-0.3, 0.3, len(contract.arm_ids))
        pose, frame = kinematics.pose(joint_position), kinematics.policy_frame_pose(joint_position)
        in_frame = pose_in_frame(pose, frame)
        distance, angle = pose_error(in_frame, kinematics.pose_in_policy_frame(joint_position))
        assert distance < 1.0e-9 and angle < 1.0e-6
        distance, angle = pose_error(pose_from_frame(in_frame, frame), pose)
        assert distance < 1.0e-9 and angle < 1.0e-6
        assert in_frame[6] >= 0.0
