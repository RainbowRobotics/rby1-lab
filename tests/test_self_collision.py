# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The dance task's capsule self-collision distances against the retargeting tool's Coal model, and what the
capsules cover."""

import sys
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pytest
import torch

from rby1_lab.tasks.dance.mdp.capsules import (
    DEFAULT_URDF,
    MOVING_PREFIXES,
    CapsuleSet,
    capsule_pairs,
    load_capsules,
    segment_distance,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "dance"))


@pytest.mark.unit
def test_segment_distance_cases():
    p = lambda *v: torch.tensor(v, dtype=torch.float64)  # noqa: E731
    # crossing, parallel with overlap, parallel apart along the axis, end to end, a point
    cases = [
        ((0, 0, 0), (1, 0, 0), (0.5, -1, 1), (0.5, 1, 1), 1.0),
        ((0, 0, 0), (1, 0, 0), (0.5, 0.3, 0), (2, 0.3, 0), 0.3),
        ((0, 0, 0), (1, 0, 0), (2, 0, 0), (3, 0, 0), 1.0),
        ((0, 0, 0), (1, 0, 0), (1, 1, 0), (1, 2, 0), 1.0),
        ((0, 0, 0), (0, 0, 0), (1, 0, 0), (1, 1, 0), 1.0),
    ]
    for a, b, c, d, expected in cases:
        assert float(segment_distance(p(*a), p(*b), p(*c), p(*d))) == pytest.approx(expected, abs=1e-9)


@pytest.mark.unit
def test_capsules_match_coal_model():
    pin = pytest.importorskip("pinocchio")
    from collision_model import build_collision_model
    from motion_io import JOINT_NAMES
    from retarget_dance import reduced_model

    capsules = load_capsules()
    pairs = capsule_pairs(capsules)
    _, model = reduced_model(DEFAULT_URDF)
    data = model.createData()
    geometry, coal_pairs = build_collision_model(model, DEFAULT_URDF)
    assert [c.link for c in capsules] == [g.name.rsplit("_", 1)[0] for g in geometry.geometryObjects]
    assert [f"{capsules[i].link}-{capsules[j].link}" for i, j in pairs] == coal_pairs

    gdata = pin.GeometryData(geometry)
    capsule_set = CapsuleSet(list(range(len(capsules))), capsules, pairs, "cpu")
    rng = np.random.default_rng(0)
    ids = [model.joints[model.getJointId(n)].idx_q for n in JOINT_NAMES]
    for _ in range(20):
        q = pin.neutral(model)
        q[ids] = rng.uniform(model.lowerPositionLimit[ids], model.upperPositionLimit[ids])
        pin.computeDistances(model, data, geometry, gdata, q)
        pin.updateFramePlacements(model, data)
        # one link pose per capsule, as the environment gathers them from the body poses
        poses = [data.oMf[model.getFrameId(c.link)] for c in capsules]
        position = torch.tensor(np.array([p.translation for p in poses]), dtype=torch.float32)[None]
        rotation = torch.tensor(np.array([p.rotation for p in poses]), dtype=torch.float32)[None]
        ours = capsule_set.distances(position, rotation)[0].numpy()
        expected = np.array([r.min_distance for r in gdata.distanceResults])
        np.testing.assert_allclose(ours, expected, atol=2e-4)


COVERED_LINKS = [
    *(f"link_torso_{i}" for i in (0, 1, 2, 4, 5)),
    *(f"link_{side}_arm_{i}" for side in ("right", "left") for i in range(6)),
]
"""The links with a capsule, as the capsules module documents them."""


@pytest.mark.unit
@pytest.mark.parametrize("urdf", [DEFAULT_URDF, DEFAULT_URDF.with_name("rby1_a_v1.2.urdf")], ids=lambda p: p.stem)
def test_capsule_coverage_is_the_documented_set(urdf):
    capsules = load_capsules(urdf)
    pairs = capsule_pairs(capsules, urdf)
    links = [capsule.link for capsule in capsules]
    assert sorted(links) == sorted(COVERED_LINKS)
    assert len(capsules) == 17 and len(pairs) == 92
    # the uncovered links the module names exist: they are left out, not missing from the URDF
    urdf_links = {link.get("name") for link in ElementTree.parse(urdf).getroot().findall("link")}
    uncovered = {"link_head_0", "link_head_1", "link_head_2", "base", "link_torso_3", "link_right_arm_6", "ee_right"}
    assert uncovered <= urdf_links
    assert any(name.startswith("wheel_") for name in urdf_links)
    # no pair reaches an uncovered link, checked by name and not through COVERED_LINKS
    paired = {capsules[k].link for pair in pairs for k in pair}
    uncovered_prefixes = ("link_head_", "base", "wheel_", "link_torso_3", "link_right_arm_6", "link_left_arm_6")
    assert not [link for link in paired if link.startswith(uncovered_prefixes)]
    # the head prefix is checked but finds no capsule: the head is not covered
    assert "link_head_" in MOVING_PREFIXES and not any(link.startswith("link_head_") for link in links)


def _origin(joint: ElementTree.Element) -> tuple[np.ndarray, np.ndarray]:
    """Rotation and translation of a URDF joint's origin (child frame in the parent frame)."""
    from scipy.spatial.transform import Rotation

    origin = joint.find("origin")
    xyz = np.array([float(v) for v in origin.get("xyz", "0 0 0").split()])
    rpy = [float(v) for v in origin.get("rpy", "0 0 0").split()]
    return Rotation.from_euler("xyz", rpy).as_matrix(), xyz


@pytest.mark.unit
@pytest.mark.parametrize("side", ["right", "left"])
def test_forearm_capsule_contains_the_tool_flange_and_closed_fingertips(side):
    from rby1_lab.assets.robots.rby1 import RBY1_GRIPPER_TCP_OFFSET

    capsule = next(c for c in load_capsules() if c.link == f"link_{side}_arm_5")
    axis = capsule.rotation[:, 2]
    start = capsule.position - capsule.half_length * axis
    end = capsule.position + capsule.half_length * axis
    # the figures of the capsules module: radius 0.075 m, axis from +0.025 to -0.196 m
    assert capsule.radius == pytest.approx(0.075)
    np.testing.assert_allclose(axis, [0.0, 0.0, 1.0], atol=1e-12)
    assert (end[2], start[2]) == (pytest.approx(0.025, abs=5e-4), pytest.approx(-0.196, abs=5e-4))
    joints = {joint.get("name"): joint for joint in ElementTree.parse(DEFAULT_URDF).getroot().findall("joint")}
    wrist_rotation, wrist_origin = _origin(joints[f"{side}_arm_6"])
    _, flange = _origin(joints[f"tool_{side}"])
    # points of the link_*_arm_6 frame: its origin, the gripper mount (ee_*) and the closed fingertips
    for point in (np.zeros(3), flange, np.array(RBY1_GRIPPER_TCP_OFFSET)):
        in_arm_5 = wrist_rotation @ point + wrist_origin
        along = np.clip(np.dot(in_arm_5 - start, end - start) / np.dot(end - start, end - start), 0.0, 1.0)
        distance = np.linalg.norm(in_arm_5 - (start + along * (end - start)))
        assert distance < capsule.radius, point
    assert flange[2] == pytest.approx(-0.1261) and RBY1_GRIPPER_TCP_OFFSET[2] == pytest.approx(-0.2616)
