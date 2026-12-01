# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the shipped RB-Y1 USD assets.

The assets are checked against the reference URDF files without starting a simulator. Kinematic
equivalence in simulation is covered by ``scripts/check_robot.py``.
"""

import importlib.util
import json
import math
import sys
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pytest

from rby1_lab.assets import RBY1_LAB_ASSETS_DIR

RBY1_DIR = RBY1_LAB_ASSETS_DIR / "robots" / "rby1"
MODELS = {
    "a": {"usd": "rby1_a.usd", "urdf": "urdf/rby1_a_v1.2.urdf", "num_bodies": 26, "num_joints": 25},
    "m": {"usd": "rby1_m.usd", "urdf": "urdf/rby1_m_v1.2.urdf", "num_bodies": 60, "num_joints": 59},
    "a_gripper": {"usd": "rby1_a_gripper.usd", "urdf": "urdf/rby1_a_v1.2.urdf", "num_bodies": 32, "num_joints": 31},
    "m_gripper": {"usd": "rby1_m_gripper.usd", "urdf": "urdf/rby1_m_v1.2.urdf", "num_bodies": 66, "num_joints": 65},
    "a_gripper_actuated": {
        "usd": "rby1_a_gripper_actuated.usd",
        "urdf": "urdf/rby1_a_v1.2.urdf",
        "num_bodies": 32,
        "num_joints": 31,
    },
    "a_gripper_actuated_right_arm": {
        "usd": "rby1_a_gripper_actuated_right_arm.usd",
        "urdf": "urdf/rby1_a_v1.2.urdf",
        "num_bodies": 32,
        "num_joints": 31,
        "num_upper_body_revolute": 7,
    },
    "m_gripper_actuated": {
        "usd": "rby1_m_gripper_actuated.usd",
        "urdf": "urdf/rby1_m_v1.2.urdf",
        "num_bodies": 66,
        "num_joints": 65,
    },
    "a_planar": {
        "usd": "rby1_a_planar.usd",
        "urdf": "urdf/rby1_a_v1.2.urdf",
        "num_bodies": 35,
        "num_joints": 34,
        "root": "base_root",
    },
    "m_planar": {
        "usd": "rby1_m_planar.usd",
        "urdf": "urdf/rby1_m_v1.2.urdf",
        "num_bodies": 69,
        "num_joints": 68,
        "root": "base_root",
    },
}
PLANAR_JOINTS = {"base_x": ("prismatic", "X"), "base_y": ("prismatic", "Y"), "base_yaw": ("revolute", "Z")}
"""Planar base joints of the ``*_planar`` assets: kind and axis in the base frame."""
PLANAR_CHAIN = (
    ("base_x", "base_root", "base_dummy_x"),
    ("base_y", "base_dummy_x", "base_dummy_y"),
    ("base_yaw", "base_dummy_y", "base"),
)
"""Parent and child body of each planar joint."""
ACTUATED_FINGERS = {"gripper_finger_r1": (-0.05, 0.0), "gripper_finger_r2": (0.0, 0.05)}
"""Actuated right finger joints and their URDF limits [m]."""
ACTUATED_COLLIDER_BODIES = {"ee_right", "ee_finger_r1", "ee_finger_r2", "link_right_arm_6"}
"""Bodies that get box colliders in the actuated-gripper assets."""
UPPER_BODY_PREFIXES = ("torso_", "left_arm_", "right_arm_", "head_")
# The vendor Model A USD stops these joints at 0 deg; the URDF allows 1 deg past it.
KNOWN_LIMIT_DIFFERENCES = {"left_arm_1", "right_arm_1", "left_arm_3", "right_arm_3"}


def _build_script():
    """The asset build script as a module; its URDF and USD helpers define how inertials map onto the bodies."""
    path = Path(__file__).resolve().parents[1] / "tools" / "assets" / "build_rby1_usd.py"
    if "build_rby1_usd" in sys.modules:
        return sys.modules["build_rby1_usd"]
    spec = importlib.util.spec_from_file_location("build_rby1_usd", path)
    module = importlib.util.module_from_spec(spec)
    # dataclasses look their module up while the module runs
    sys.modules["build_rby1_usd"] = module
    spec.loader.exec_module(module)
    return module


def _core_limits(urdf_file: str) -> dict[str, tuple[float, float]]:
    """Ranges the robot's core enforces where they are narrower than the URDF copy's [rad]."""
    document = json.loads((RBY1_DIR / "urdf" / "core_joint_limits.json").read_text())
    return {name: tuple(limits) for name, limits in document["limits"].get(Path(urdf_file).name, {}).items()}


def _usd_modules():
    """Import the USD modules on first use.

    Importing ``pxr`` at module level would load the standalone USD libraries during test
    collection, which breaks Isaac Sim when the simulator tests run in the same process.
    """
    from pxr import Usd, UsdGeom, UsdPhysics

    return Usd, UsdGeom, UsdPhysics


@pytest.fixture(scope="module", params=sorted(MODELS))
def model(request):
    """Open one model's USD stage and parse its reference URDF."""
    Usd, _, _ = _usd_modules()
    spec = MODELS[request.param]
    stage = Usd.Stage.Open(str(RBY1_DIR / spec["usd"]))
    urdf = ElementTree.parse(RBY1_DIR / spec["urdf"]).getroot()
    return request.param, spec, stage, urdf


@pytest.mark.unit
def test_stage_units(model):
    """The stage uses meters, kilograms and a Z-up axis."""
    _, _, stage, _ = model
    _, UsdGeom, UsdPhysics = _usd_modules()
    assert UsdGeom.GetStageUpAxis(stage) == "Z"
    assert UsdGeom.GetStageMetersPerUnit(stage) == pytest.approx(1.0)
    assert UsdPhysics.GetStageKilogramsPerUnit(stage) == pytest.approx(1.0)


@pytest.mark.unit
def test_articulation_root_is_base_link(model):
    """The only articulation root is the ``base`` rigid body (``base_root`` on the planar variants), so Isaac Lab can fix it."""
    _, spec, stage, _ = model
    _, UsdGeom, UsdPhysics = _usd_modules()
    roots = [prim for prim in stage.Traverse() if prim.HasAPI(UsdPhysics.ArticulationRootAPI)]
    assert [prim.GetName() for prim in roots] == [spec.get("root", "base")]
    assert roots[0].HasAPI(UsdPhysics.RigidBodyAPI)


@pytest.mark.unit
def test_body_and_joint_names_are_unique(model):
    """Bodies and joints can be addressed by name."""
    _, spec, stage, _ = model
    _, UsdGeom, UsdPhysics = _usd_modules()
    bodies = [prim.GetName() for prim in stage.Traverse() if prim.HasAPI(UsdPhysics.RigidBodyAPI)]
    joints = [prim.GetName() for prim in stage.Traverse() if prim.IsA(UsdPhysics.Joint)]
    assert len(bodies) == len(set(bodies)) == spec["num_bodies"]
    assert len(joints) == len(set(joints)) == spec["num_joints"]


@pytest.mark.unit
def test_joints_are_well_formed(model):
    """Every joint connects rigid bodies and every revolute joint has a valid axis."""
    _, _, stage, _ = model
    _, UsdGeom, UsdPhysics = _usd_modules()
    for prim in stage.Traverse():
        if not prim.IsA(UsdPhysics.Joint):
            continue
        joint = UsdPhysics.Joint(prim)
        for rel in (joint.GetBody0Rel(), joint.GetBody1Rel()):
            for target in rel.GetTargets():
                assert stage.GetPrimAtPath(target).HasAPI(UsdPhysics.RigidBodyAPI), prim.GetPath()
        if prim.IsA(UsdPhysics.RevoluteJoint):
            assert UsdPhysics.RevoluteJoint(prim).GetAxisAttr().Get() in ("X", "Y", "Z"), prim.GetPath()


@pytest.mark.unit
def test_no_collision_groups(model):
    """Collision groups cannot be cloned across environments and must not be present."""
    _, _, stage, _ = model
    _, UsdGeom, UsdPhysics = _usd_modules()
    assert not [prim.GetPath() for prim in stage.Traverse() if prim.GetTypeName() == "PhysicsCollisionGroup"]


@pytest.mark.unit
def test_link_masses_match_urdf(model):
    """Upper-body link masses equal the reference URDF values."""
    _, _, stage, urdf = model
    _, UsdGeom, UsdPhysics = _usd_modules()
    urdf_mass = {
        link.get("name"): float(link.find("inertial/mass").get("value"))
        for link in urdf.findall("link")
        if link.find("inertial/mass") is not None
    }
    checked = 0
    for prim in stage.Traverse():
        name = prim.GetName()
        if prim.HasAPI(UsdPhysics.RigidBodyAPI) and name in urdf_mass:
            assert UsdPhysics.MassAPI(prim).GetMassAttr().Get() == pytest.approx(urdf_mass[name], rel=1e-5), name
            checked += 1
    assert checked >= 23


@pytest.mark.unit
def test_link_inertials_match_urdf(model):
    """Centers of mass and inertia tensors of the URDF links, in the USD body frames, equal the URDF's."""
    _, _, stage, urdf = model
    build = _build_script()
    link_poses, inertials = build.urdf_link_poses(urdf), build.urdf_inertials(urdf)
    checked = 0
    for name, (prim, body_pose) in build.usd_body_poses(stage, "base").items():
        if name not in inertials:
            continue
        mass, com, tensor = build.urdf_inertia_in_body(link_poses[name], inertials[name], body_pose)
        usd_mass, usd_com, usd_tensor = build.usd_inertia(prim)
        assert usd_mass == pytest.approx(mass, rel=1e-6), name
        np.testing.assert_allclose(usd_com, com, atol=1e-6, err_msg=name)
        # float32 storage: about 1e-7 of the largest moment
        np.testing.assert_allclose(usd_tensor, tensor, rtol=1e-5, atol=1e-6, err_msg=name)
        checked += 1
    assert checked >= 23


@pytest.mark.unit
def test_total_mass_matches_urdf(model):
    """The robot weighs what the URDF says; only Model M's wheels are split into hub and rollers in the USD."""
    key, spec, stage, urdf = model
    _, _, UsdPhysics = _usd_modules()
    planar_chain = {"base_root", "base_dummy_x", "base_dummy_y"}
    usd_mass = sum(
        UsdPhysics.MassAPI(prim).GetMassAttr().Get() or 0.0
        for prim in stage.Traverse()
        if prim.HasAPI(UsdPhysics.RigidBodyAPI) and prim.GetName() not in planar_chain
    )
    links = {link.get("name"): link for link in urdf.findall("link")}
    urdf_mass = sum(
        float(link.find("inertial/mass").get("value"))
        for name, link in links.items()
        if link.find("inertial/mass") is not None
        # the bare robot assets carry no gripper
        and (key in ("a", "m") and not name.startswith("ee_") or key not in ("a", "m"))
    )
    assert usd_mass == pytest.approx(urdf_mass, abs=0.02)


@pytest.mark.unit
def test_joint_limits_match_urdf(model):
    """Upper-body joint position limits equal the reference URDF values, narrowed to the robot core's ranges."""
    key, spec, stage, urdf = model
    _, UsdGeom, UsdPhysics = _usd_modules()
    urdf_limits = {
        joint.get("name"): (float(joint.find("limit").get("lower")), float(joint.find("limit").get("upper")))
        for joint in urdf.findall("joint")
        if joint.get("type") == "revolute"
    }
    urdf_limits.update(_core_limits(spec["urdf"]))
    checked = 0
    for prim in stage.Traverse():
        name = prim.GetName()
        if not prim.IsA(UsdPhysics.RevoluteJoint) or not name.startswith(UPPER_BODY_PREFIXES):
            continue
        joint = UsdPhysics.RevoluteJoint(prim)
        lower, upper = joint.GetLowerLimitAttr().Get(), joint.GetUpperLimitAttr().Get()
        tolerance = 1.01 if key.startswith("a") and name in KNOWN_LIMIT_DIFFERENCES else 0.06
        assert lower == pytest.approx(math.degrees(urdf_limits[name][0]), abs=tolerance), name
        assert upper == pytest.approx(math.degrees(urdf_limits[name][1]), abs=tolerance), name
        checked += 1
    assert checked == spec.get("num_upper_body_revolute", 22)


@pytest.mark.unit
def test_gripper_assets_add_the_urdf_gripper_links(model):
    """Assets with grippers contain every URDF gripper link, fixed to the robot."""
    key, _, stage, urdf = model
    _, _, UsdPhysics = _usd_modules()
    gripper_links = {link.get("name") for link in urdf.findall("link") if link.get("name").startswith("ee_")}
    bodies = {prim.GetName() for prim in stage.Traverse() if prim.HasAPI(UsdPhysics.RigidBodyAPI)}
    if "_gripper" not in key and "_planar" not in key:
        assert not gripper_links & bodies
        return
    assert gripper_links <= bodies
    actuated = "_actuated" in key
    # the fingers are locked, so no joint may be driven or prismatic, except the right fingers of the
    # actuated variant
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.Joint) and prim.GetName().startswith(("tool_", "gripper_finger_")):
            if actuated and prim.GetName() in ACTUATED_FINGERS:
                continue
            assert prim.IsA(UsdPhysics.FixedJoint), prim.GetPath()


@pytest.mark.unit
def test_actuated_gripper_assets_have_driven_fingers_and_colliders(model):
    """The actuated variants keep the right fingers prismatic within the URDF limits and give the gripper colliders."""
    key, _, stage, _ = model
    Usd, UsdGeom, UsdPhysics = _usd_modules()
    if "_actuated" not in key:
        return
    prismatic = {prim.GetName(): prim for prim in stage.Traverse() if prim.IsA(UsdPhysics.PrismaticJoint)}
    assert set(prismatic) == set(ACTUATED_FINGERS)
    for name, (lower, upper) in ACTUATED_FINGERS.items():
        joint = UsdPhysics.PrismaticJoint(prismatic[name])
        assert joint.GetLowerLimitAttr().Get() == pytest.approx(lower)
        assert joint.GetUpperLimitAttr().Get() == pytest.approx(upper)
        assert prismatic[name].HasAPI(UsdPhysics.DriveAPI, "linear")
    colliding = set()
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            parent = prim.GetParent()
            while parent and not parent.HasAPI(UsdPhysics.RigidBodyAPI):
                parent = parent.GetParent()
            if parent:
                colliding.add(parent.GetName())
    assert colliding >= ACTUATED_COLLIDER_BODIES
    assert not {"ee_left", "ee_finger_l1", "ee_finger_l2"} & colliding
    # the vendor wrist capsule wraps the whole gripper and is replaced by a housing box
    wrist = [prim for prim in stage.Traverse() if prim.GetName() == "link_right_arm_5"][0]
    enabled = {
        prim.GetName(): UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
        for prim in Usd.PrimRange(wrist)
        if prim.HasAPI(UsdPhysics.CollisionAPI)
    }
    assert enabled == {"capsule": False, "housing": True}


@pytest.mark.unit
def test_right_arm_asset_locks_every_other_joint_at_zero():
    """Only the right arm and its fingers stay free; the other joints are fixed with their revolute frames."""
    Usd, _, UsdPhysics = _usd_modules()
    locked_stage = Usd.Stage.Open(str(RBY1_DIR / "rby1_a_gripper_actuated_right_arm.usd"))
    free_stage = Usd.Stage.Open(str(RBY1_DIR / "rby1_a_gripper_actuated.usd"))
    revolute = {prim.GetName() for prim in locked_stage.Traverse() if prim.IsA(UsdPhysics.RevoluteJoint)}
    assert revolute == {f"right_arm_{i}" for i in range(7)}
    source = {prim.GetName(): prim for prim in free_stage.Traverse() if prim.IsA(UsdPhysics.RevoluteJoint)}
    locked = {
        prim.GetName(): prim
        for prim in locked_stage.Traverse()
        if prim.IsA(UsdPhysics.FixedJoint) and prim.GetParent().GetName() == "joints_locked"
    }
    assert set(locked) == set(source) - revolute
    for name, prim in locked.items():
        fixed, original = UsdPhysics.Joint(prim), UsdPhysics.Joint(source[name])
        for get in ("GetBody0Rel", "GetBody1Rel"):
            assert getattr(fixed, get)().GetTargets() == getattr(original, get)().GetTargets(), name
        for get in ("GetLocalPos0Attr", "GetLocalRot0Attr", "GetLocalPos1Attr", "GetLocalRot1Attr"):
            assert getattr(fixed, get)().Get() == getattr(original, get)().Get(), name


@pytest.mark.unit
def test_planar_assets_hang_the_base_from_a_fixed_root(model):
    """The planar variants add the x/y/yaw chain with velocity drives above ``base`` and lock the wheels."""
    key, _, stage, urdf = model
    _, _, UsdPhysics = _usd_modules()
    if "_planar" not in key:
        return
    joints = {prim.GetName(): prim for prim in stage.Traverse() if prim.IsA(UsdPhysics.Joint)}
    for name, (kind, axis) in PLANAR_JOINTS.items():
        prim = joints[name]
        joint_class = UsdPhysics.PrismaticJoint if kind == "prismatic" else UsdPhysics.RevoluteJoint
        assert prim.IsA(joint_class), name
        assert joint_class(prim).GetAxisAttr().Get() == axis, name
        token = "linear" if kind == "prismatic" else "angular"
        assert prim.HasAPI(UsdPhysics.DriveAPI, token), name
        drive = UsdPhysics.DriveAPI(prim, token)
        assert drive.GetStiffnessAttr().Get() == 0.0 and drive.GetDampingAttr().Get() > 0.0, name
    for name, parent, child in PLANAR_CHAIN:
        joint = UsdPhysics.Joint(joints[name])
        assert [target.name for target in joint.GetBody0Rel().GetTargets()] == [parent], name
        assert [target.name for target in joint.GetBody1Rel().GetTargets()] == [child], name
    bodies = {prim.GetName(): prim for prim in stage.Traverse() if prim.HasAPI(UsdPhysics.RigidBodyAPI)}
    for name in ("base_root", "base_dummy_x", "base_dummy_y"):
        assert UsdPhysics.MassAPI(bodies[name]).GetMassAttr().Get() == pytest.approx(1.0), name
    # the wheel joints are no longer simulated; fixed joints of the same names hold the wheels
    wheel_joints = {joint.get("name") for joint in urdf.findall("joint") if joint.get("type") == "continuous"}
    free = {name for name, prim in joints.items() if not prim.IsA(UsdPhysics.FixedJoint)}
    assert wheel_joints and not wheel_joints & free
    locked = {
        prim.GetName()
        for prim in stage.Traverse()
        if prim.IsA(UsdPhysics.FixedJoint) and prim.GetParent().GetName() == "joints_locked"
    }
    assert wheel_joints <= locked
    # no collider is left active on the wheels
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.CollisionAPI) and "wheel" in str(prim.GetPath()).lower():
            assert UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False, prim.GetPath()
    # what is simulated: the 22 upper-body joints and the planar chain
    assert len(free) == 25 and set(PLANAR_JOINTS) <= free
