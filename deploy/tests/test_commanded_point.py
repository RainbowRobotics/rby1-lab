# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The commanded point: a fixed offset from the commanded body, e.g. the tool centre point of a gripper."""

import json
import shutil

import numpy as np
import pytest

from rby1_reach_runtime.contract import ContractError, load_contract
from rby1_reach_runtime.geometry import pose_from_frame
from rby1_reach_runtime.kinematics import RobotKinematics
from rby1_reach_runtime.targets import load_sequence

FINGERTIPS = (0.0, 0.0, -0.2616)
"""Tool centre point of the RB gripper in the wrist link frame [m] (rby1_lab ``RBY1_GRIPPER_TCP_OFFSET``)."""


def test_offset_moves_the_pose_along_the_body_axes(contract, dynamics):
    """The commanded point's pose is the body pose moved by the offset in the body frame, orientation unchanged."""
    names = (contract.joint_names, contract.command_frame, contract.command_body, contract.policy_frame)
    origin = RobotKinematics(dynamics, *names, body_offset=(0.0, 0.0, 0.0))
    tool = RobotKinematics(dynamics, *names, body_offset=FINGERTIPS)
    rng = np.random.default_rng(0)
    for _ in range(5):
        posture = contract.default_joint_position.copy()
        posture[contract.arm_ids] += rng.uniform(-0.3, 0.3, len(contract.arm_ids))
        for get in ("pose", "pose_in_policy_frame"):
            body, point = getattr(origin, get)(posture), getattr(tool, get)(posture)
            # the offset as a pose in the body frame, moved into the frame the body pose is in
            expected = pose_from_frame(np.array([*FINGERTIPS, 0.0, 0.0, 0.0, 1.0]), body)[:3]
            assert np.allclose(point[:3], expected, atol=1.0e-9)
            assert np.allclose(point[3:], body[3:], atol=1.0e-12)
            assert np.linalg.norm(point[:3] - body[:3]) == pytest.approx(0.2616, abs=1.0e-9)


def test_version_5_contract_names_its_commanded_point(bundle_dir, tmp_path):
    copy = tmp_path / "bundle"
    shutil.copytree(bundle_dir, copy)
    raw = json.loads((copy / "contract.json").read_text())
    raw["schema_version"] = 5
    raw["command"].pop("body_offset", None)
    (copy / "contract.json").write_text(json.dumps(raw))
    with pytest.raises(ContractError, match="body_offset"):
        load_contract(copy)
    raw["command"]["body_offset"] = list(FINGERTIPS)
    (copy / "contract.json").write_text(json.dumps(raw))
    assert np.allclose(load_contract(copy).command_body_offset, FINGERTIPS)


def test_older_contracts_command_the_body_origin(bundle_dir, tmp_path):
    copy = tmp_path / "bundle"
    shutil.copytree(bundle_dir, copy)
    raw = json.loads((copy / "contract.json").read_text())
    raw["schema_version"] = 3
    raw["command"].pop("body_offset", None)
    (copy / "contract.json").write_text(json.dumps(raw))
    assert np.allclose(load_contract(copy).command_body_offset, 0.0)


def _sequence(path, metadata):
    np.savez(
        path,
        position=np.array([[0.3, -0.2, 1.0]], dtype=np.float32),
        quaternion_xyzw=np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32),
        metadata=json.dumps({"frame": "base", **metadata}),
    )
    return path


@pytest.mark.parametrize(
    ("file_metadata", "bundle_offset", "accepted"),
    [
        ({"ee_link": "link_right_arm_6", "tool_offset": list(FINGERTIPS)}, FINGERTIPS, True),
        ({"ee_link": "link_right_arm_6", "tool_offset": list(FINGERTIPS)}, (0.0, 0.0, 0.0), False),
        ({"ee_link": "link_right_arm_6"}, (0.0, 0.0, 0.0), True),  # written before the tool offset existed
        ({"ee_link": "link_right_arm_6"}, FINGERTIPS, False),
        ({"ee_link": "link_left_arm_6", "tool_offset": list(FINGERTIPS)}, FINGERTIPS, False),
    ],
)
def test_sequence_must_be_for_the_bundles_commanded_point(tmp_path, file_metadata, bundle_offset, accepted):
    path = _sequence(tmp_path / "sequence.npz", file_metadata)
    identity = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
    point = dict(body="link_right_arm_6", body_offset=np.array(bundle_offset))
    if accepted:
        assert load_sequence(path, "base", "link_torso_5", identity, **point).shape == (1, 7)
    else:
        with pytest.raises(ValueError, match="point"):
            load_sequence(path, "base", "link_torso_5", identity, **point)
