# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The bundle against the simulation it was exported from: layout, inference and kinematics."""

import json
import shutil

import numpy as np
import pytest

from rby1_reach_runtime.contract import SUPPORTED_SCHEMA_VERSIONS, ContractError, load_contract
from rby1_reach_runtime.geometry import pose_error, pose_from_frame
from rby1_reach_runtime.observation import ObservationBuilder
from rby1_reach_runtime.policy import load_policy
from rby1_reach_runtime.safety import SafetyConfig, SafetyMonitor


def test_contract_matches_runtime(contract):
    assert contract.robot_model == "M"
    assert contract.observation_size == contract.raw["observation"]["size"] > 0
    assert contract.arm_joint_names == tuple(f"right_arm_{i}" for i in range(7))
    assert np.all(contract.lower_limit < contract.arm_default_position)
    assert np.all(contract.arm_default_position < contract.upper_limit)
    assert contract.rate >= contract.trace_rate > 0
    assert contract.minimum_time >= 1.0 / contract.rate


def test_changed_file_is_rejected(bundle_dir, tmp_path):
    copy = tmp_path / "bundle"
    shutil.copytree(bundle_dir, copy)
    with open(copy / "policy.npz", "ab") as file:
        file.write(b"\0")
    with pytest.raises(ContractError, match="checksum"):
        load_contract(copy)


def test_other_contract_version_is_rejected(bundle_dir, tmp_path):
    copy = tmp_path / "bundle"
    shutil.copytree(bundle_dir, copy)
    raw = json.loads((copy / "contract.json").read_text())
    raw["schema_version"] = max(SUPPORTED_SCHEMA_VERSIONS) + 1
    (copy / "contract.json").write_text(json.dumps(raw))
    with pytest.raises(ContractError, match="version"):
        load_contract(copy)


@pytest.mark.parametrize("backend", ["numpy", "onnxruntime"])
def test_policy_reproduces_training_actions(contract, trace, backend):
    if backend == "onnxruntime":
        pytest.importorskip("onnxruntime")
    policy = load_policy(contract.directory, backend, contract.policy_files)
    actions = np.stack([policy(observation).copy() for observation in trace["observation"]])
    assert np.abs(actions - trace["action"]).max() < 1.0e-5


def test_observation_reproduces_training_observations(contract, trace):
    builder = ObservationBuilder(contract)
    last_action = np.zeros(len(contract.arm_ids), dtype=np.float32)
    for step in range(len(trace["observation"])):
        if trace["first_step"][step]:
            last_action[:] = 0.0
            last_target = trace["joint_position"][step][contract.arm_ids]
        observation = builder.build(
            trace["joint_position"][step],
            trace["joint_velocity"][step],
            trace["command"][step],
            last_action,
            trace["ee_pose"][step],
            last_target,
            trace["policy_frame_pose"][step],
        )
        assert np.abs(observation - trace["observation"][step]).max() < 1.0e-4, f"step {step}"
        last_action[:] = trace["action"][step]
        last_target = trace["joint_target"][step]


def test_observation_from_robot_kinematics_is_close_to_training(contract, trace, kinematics):
    """On the robot body and policy frame pose come from the robot's kinematic model instead of the simulator."""
    builder = ObservationBuilder(contract)
    for step in range(1, len(trace["observation"]), 25):
        if trace["first_step"][step]:
            continue
        joint_position = trace["joint_position"][step]
        observation = builder.build(
            joint_position,
            trace["joint_velocity"][step],
            trace["command"][step],
            trace["action"][step - 1],
            kinematics.pose(joint_position),
            trace["joint_target"][step - 1],
            kinematics.policy_frame_pose(joint_position),
        )
        assert np.abs(observation - trace["observation"][step]).max() < 2.0e-3, f"step {step}"


def test_targets_reproduce_training_targets(contract, trace):
    monitor = SafetyMonitor(contract, SafetyConfig(), None)
    for step in range(len(trace["action"])):
        target = monitor.nominal_target(trace["action"][step])
        assert np.abs(target - trace["joint_target"][step]).max() < 2.0e-5, f"step {step}"


def test_kinematics_reproduce_simulation(contract, trace, kinematics):
    for step in range(0, len(trace["joint_position"]), 20):
        distance, angle = pose_error(kinematics.pose(trace["joint_position"][step]), trace["ee_pose"][step])
        assert distance < 1.0e-3 and angle < 5.0e-3, f"step {step}: {distance * 1000:.2f} mm, {angle:.4f} rad"
        distance, angle = pose_error(
            kinematics.policy_frame_pose(trace["joint_position"][step]), trace["policy_frame_pose"][step]
        )
        assert distance < 1.0e-3 and angle < 5.0e-3, f"policy frame at step {step}: {distance * 1000:.2f} mm"
    for joint_position, expected in contract.kinematics_check:
        distance, angle = pose_error(kinematics.pose_in_policy_frame(joint_position), expected)
        assert distance < 1.0e-3 and angle < 5.0e-3


def test_bank_poses_are_reachable_and_clear(contract, workspace, kinematics):
    """The bank was built with other code than the robot uses: both must agree on pose and clearance."""
    with np.load(contract.path(contract.workspace_file)) as bank:
        witnesses = bank["joint_position"]
        fixed = json.loads(str(bank["metadata"]))["fixed_joint_positions"]
    # The posture of torso and other arm the bank was computed for. The bank holds poses in the
    # root frame for that posture; the bundle moved them to the policy frame as it stood in training.
    joint_position = np.zeros(len(contract.joint_names))
    for name, value in fixed.items():
        joint_position[contract.joint_names.index(name)] = value
    frame_in_training = np.array(contract.raw["command"]["policy_frame_pose_in_training"])
    rng = np.random.default_rng(0)
    smallest = np.inf
    for index in rng.choice(len(witnesses), size=500, replace=False):
        joint_position[contract.arm_ids] = witnesses[index]
        pose = pose_from_frame(
            np.concatenate([workspace.positions[index], workspace.quaternions[index]]), frame_in_training
        )
        distance, angle = pose_error(kinematics.pose(joint_position), pose)
        assert distance < 1.0e-3 and angle < 5.0e-3
        assert np.all(witnesses[index] > contract.lower_limit - 1.0e-6)
        assert np.all(witnesses[index] < contract.upper_limit + 1.0e-6)
        smallest = min(smallest, kinematics.nearest_links(joint_position)[0])
    assert smallest > 0.025, f"smallest link distance over the sampled bank poses: {smallest:.4f} m"


def test_bank_posture_is_close_to_the_trained_posture(contract, kinematics):
    """The bank's joint configurations reach its poses only if it was built for about the posture held in training."""
    with np.load(contract.path(contract.workspace_file)) as bank:
        fixed = json.loads(str(bank["metadata"]))["fixed_joint_positions"]
    bank_posture = contract.default_joint_position.copy()
    for name, value in fixed.items():
        if name.startswith("torso"):
            bank_posture[contract.joint_names.index(name)] = value
    distance, angle = pose_error(kinematics.pose(bank_posture), kinematics.pose(contract.default_joint_position))
    assert distance < 0.01 and angle < 0.005, f"bank and training differ by {distance * 1000:.1f} mm"
