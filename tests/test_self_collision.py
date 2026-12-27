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

M_V13_URDF = DEFAULT_URDF.with_name("rby1_m_v1.3.urdf")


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
@pytest.mark.parametrize("urdf", [DEFAULT_URDF, M_V13_URDF], ids=lambda p: p.stem)
def test_capsules_match_coal_model(urdf):
    pin = pytest.importorskip("pinocchio")
    from collision_model import build_collision_model
    from motion_io import JOINT_NAMES
    from retarget_dance import reduced_model

    capsules = load_capsules(urdf)
    pairs = capsule_pairs(capsules, urdf)
    _, model = reduced_model(urdf)
    data = model.createData()
    geometry, coal_pairs = build_collision_model(model, urdf)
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


@pytest.mark.unit
def test_v13_adds_a_hand_capsule_on_each_roll_link():
    from collision_model import links_without_capsule

    from rby1_lab.assets import rby1_models

    capsules = load_capsules(M_V13_URDF)
    pairs = capsule_pairs(capsules, M_V13_URDF)
    links = [capsule.link for capsule in capsules]
    hands = ["link_right_arm_6", "link_left_arm_6"]
    # the URDF's 17 capsules as on v1.2, then the hands'
    assert links[:17] == [capsule.link for capsule in load_capsules()] and links[17:] == hands
    assert [capsule.link for capsule in rby1_models.M_V13.extra_capsules] == hands
    assert rby1_models.M_V12.extra_capsules == () and rby1_models.extra_capsules(DEFAULT_URDF) == ()
    names = {f"{capsules[i].link}-{capsules[j].link}" for i, j in pairs}
    # each hand is kept off the torso and the other arm, the other hand included; not off its own arm
    for hand, other in (("right", "left"), ("left", "right")):
        own = {name for name in names if f"link_{hand}_arm_6" in name.split("-")}
        partners = {link for name in own for link in name.split("-")} - {f"link_{hand}_arm_6"}
        assert partners == {
            *(f"link_torso_{i}" for i in (0, 1, 2, 4, 5)),
            *(f"link_{other}_arm_{i}" for i in range(7)),
        }
    assert "link_right_arm_6-link_left_arm_6" in names
    # 92 pairs of the URDF's capsules, 5 torso and 6 arm links for each hand, and the two hands
    assert len(pairs) == 92 + 2 * (5 + 6) + 1
    # with their capsule the roll links are no longer unprotected; on v1.2 they hang inside the forearm capsule
    assert not set(hands) & set(links_without_capsule(M_V13_URDF))
    assert set(hands) <= set(links_without_capsule(DEFAULT_URDF))


M_V13_HAND_EXTREMES = [
    # the roll housing's upper corner and top
    (0.0530, 0.0037, 0.0293),
    (0.0400, 0.0, 0.0325),
    # the gripper body where it is widest
    (-0.0167, -0.0598, -0.1170),
    (-0.0167, 0.0598, -0.1170),
    # the fingers at the open end of their travel: widest, tip corners, lowest
    (-0.0065, 0.0630, -0.1235),
    (0.0065, -0.0630, -0.1235),
    (0.0082, -0.0560, -0.1835),
    (-0.0082, 0.0560, -0.1835),
    (-0.0082, 0.0500, -0.1855),
    # the closed fingers' tips
    (0.0089, -0.0040, -0.1854),
    (0.0082, 0.0030, -0.1855),
]
"""Vertices of the v1.3 hand's meshes that come closest to the hand capsule's surface, in the frame of
``link_*_arm_6`` [m] (rby1-sdk v0.10.2: ``LINK_13_WR``, ``EE_GR_TF``, ``EE_FINGER`` at either end of the fingers'
travel; both hands, which mirror each other within 0.2 mm)."""


def _depth(capsule, point: np.ndarray) -> float:
    """How far a point in the capsule's link frame lies inside the capsule's surface [m]; negative outside."""
    local = point - capsule.position
    axis = capsule.rotation[:, 2]
    along = np.clip(local @ axis, -capsule.half_length, capsule.half_length)
    return capsule.radius - float(np.linalg.norm(local - along * axis))


@pytest.mark.unit
@pytest.mark.parametrize("side", ["right", "left"])
def test_v13_hand_capsule_holds_the_hand_which_the_forearm_capsule_does_not(side):
    capsules = load_capsules(M_V13_URDF)
    hand = next(c for c in capsules if c.link == f"link_{side}_arm_6")
    forearm = next(c for c in capsules if c.link == f"link_{side}_arm_5")
    assert (hand.radius, hand.half_length) == (pytest.approx(0.07), pytest.approx(0.075))
    np.testing.assert_allclose(hand.position, [0.0, 0.0, -0.08], atol=1e-12)
    # the capsule turns with the hand, so the hand is inside at every roll: 5 mm or more at its extremes
    points = np.array(M_V13_HAND_EXTREMES)
    assert min(_depth(hand, point) for point in points) > 0.005
    # the roll link turns about x at the forearm link's origin (the URDF gives the joint no offset): seen from the
    # forearm, whose capsule holds a v1.2 hand, the hand swings out as it rolls
    joints = {joint.get("name"): joint for joint in ElementTree.parse(M_V13_URDF).getroot().findall("joint")}
    roll_joint = joints[f"{side}_arm_6"]
    assert roll_joint.find("axis").get("xyz") == "1 0 0"
    rotation, origin = _origin(roll_joint)
    np.testing.assert_allclose(rotation, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(origin, 0.0, atol=1e-12)

    def outside_forearm(roll_deg: float) -> float:
        angle = np.radians(roll_deg)
        about_x = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(angle), -np.sin(angle)], [0.0, np.sin(angle), np.cos(angle)]])
        return -min(_depth(forearm, about_x @ point) for point in points)

    assert outside_forearm(0.0) < 0.0
    assert outside_forearm(45.0) > 0.03 and outside_forearm(-45.0) > 0.03
    assert outside_forearm(90.0) > 0.09 and outside_forearm(-90.0) > 0.09
