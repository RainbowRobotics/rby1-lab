# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Running a policy on another robot model than it was trained on.

Model A and Model M have the same torso and arms on different mobile bases. The bundle under test
is trained on one of them; the other one's description is used as "the robot".
"""

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from rby1_reach_runtime.contract import ContractError
from rby1_reach_runtime.geometry import pose_error
from rby1_reach_runtime.kinematics import RobotKinematics
from rby1_reach_runtime.observation import ObservationBuilder
from rby1_reach_runtime.session import ReachSession
from rby1_reach_runtime.targets import make_targets
from rby1_reach_runtime.workspace import Workspace

URDF_DIR = Path(__file__).resolve().parents[2] / "src/rby1_lab/assets/data/robots/rby1/urdf"


@pytest.fixture()
def other(contract, policy, tmp_path):
    """The contract re-indexed for the other robot model, and a session with that model's kinematics."""
    rby1_sdk = pytest.importorskip("rby1_sdk")
    model = "A" if contract.robot_model == "M" else "M"
    urdf = URDF_DIR / f"rby1_{model.lower()}_v1.2.urdf"
    if not urdf.is_file():
        pytest.skip(f"robot description not found: {urdf}")
    joint_names = list(getattr(rby1_sdk, f"Model_{model}")().robot_joint_names)
    dynamics = getattr(rby1_sdk.dynamics, f"Robot_{len(joint_names)}")(
        rby1_sdk.dynamics.load_robot_from_urdf(str(urdf), contract.command_frame)
    )
    reindexed = contract.for_robot(model, joint_names)
    lines = []
    session = ReachSession(
        None, contract, policy, Workspace(contract.path(contract.workspace_file)), tmp_path, report=lines.append
    )
    session.kinematics = RobotKinematics(
        dynamics,
        joint_names,
        contract.command_frame,
        contract.command_body,
        contract.policy_frame,
        body_offset=contract.command_body_offset,
    )
    return reindexed, session, lines


def test_joint_arrays_follow_the_other_model(contract, other):
    reindexed, _, _ = other
    assert reindexed.robot_model != contract.robot_model
    assert [reindexed.joint_names[i] for i in reindexed.arm_ids] == list(contract.arm_joint_names)
    for name in ("torso_1", "left_arm_3", "right_arm_5"):
        ours = contract.default_joint_position[contract.joint_names.index(name)]
        assert reindexed.default_joint_position[reindexed.joint_names.index(name)] == ours
    assert np.allclose(reindexed.arm_default_position, contract.arm_default_position)


def test_arm_is_the_same_relative_to_the_policy_frame(contract, kinematics, other):
    reindexed, session, _ = other
    session._check_arm_kinematics(reindexed)
    # the bases of the two models differ in height by 16 mm and in nothing else the arm depends on
    ours = kinematics.policy_frame_pose(contract.default_joint_position)
    theirs = session.kinematics.policy_frame_pose(reindexed.default_joint_position)
    assert np.allclose(np.abs(theirs - ours), [0.0, 0.0, 0.016, 0.0, 0.0, 0.0, 0.0], atol=2.0e-4)


def test_policy_sees_the_same_target_for_the_same_arm_posture(other):
    """A target at the wrist pose of a joint configuration is the pose simulation recorded for it."""
    reindexed, session, _ = other
    builder = ObservationBuilder(reindexed)
    zeros = np.zeros(len(reindexed.joint_names))
    for joint_position, expected in reindexed.kinematics_check:
        target = session.kinematics.pose(joint_position)  # in the command frame of the other model
        frame = session.kinematics.policy_frame_pose(joint_position)
        observation = builder.build(zeros, zeros, target, np.zeros(7), target, reindexed.arm_default_position, frame)
        distance, angle = pose_error(observation[builder._slices["pose_command"]].astype(np.float64), expected)
        assert distance < 1.0e-3 and angle < 2.0e-3


def test_targets_are_checked_in_the_policy_frame(contract, workspace, other):
    """The trained range is known relative to the arm's mount, so it holds on the other model as it is."""
    reindexed, session, _ = other
    center = session.kinematics.pose(reindexed.default_joint_position)
    frame = session.kinematics.policy_frame_pose(reindexed.default_joint_position)
    options = dict(hold_time=4.0, current_pose=center, center_pose=center, policy_frame_pose=frame, workspace=workspace)
    assert len(make_targets("square", size=0.03, **options).poses) == 5
    with pytest.raises(ValueError, match="outside the trained range"):
        make_targets("offset", offset=(1.0, 0.0, 0.0), **options)


def test_model_with_another_arm_is_refused(contract, other):
    reindexed, session, _ = other
    joint_position, pose = reindexed.kinematics_check[0]
    moved = pose.copy()
    moved[1] += 0.05  # as if the arm were mounted elsewhere for this configuration only
    broken = dataclasses.replace(reindexed, kinematics_check=((joint_position, moved), *reindexed.kinematics_check[1:]))
    with pytest.raises(ContractError, match="differ from the trained robot"):
        session._check_arm_kinematics(broken)
