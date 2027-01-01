# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the shipped RB-Y1 USD assets.

The assets are checked against the reference URDF files without starting a simulator. Kinematic
equivalence in simulation is covered by ``scripts/check_robot.py``.
"""

import hashlib
import importlib.util
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pytest

from rby1_lab.assets import RBY1_LAB_ASSETS_DIR

RBY1_DIR = RBY1_LAB_ASSETS_DIR / "robots" / "rby1"
BUILDER = Path(__file__).resolve().parents[1] / "tools" / "assets" / "build_rby1_usd.py"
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
    # Model M v1.3 carries its gripper in the robot file: the bodies and joints of a v1.2 robot with RB grippers
    "m_v1.3": {
        "usd": "rby1_m_v1.3.usd",
        "urdf": "urdf/rby1_m_v1.3.urdf",
        "num_bodies": 66,
        "num_joints": 65,
        "builtin_gripper": True,
    },
    "m_v1.3_planar": {
        "usd": "rby1_m_v1.3_planar.usd",
        "urdf": "urdf/rby1_m_v1.3.urdf",
        "num_bodies": 69,
        "num_joints": 68,
        "root": "base_root",
        "builtin_gripper": True,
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
ACTUATED_RIGHT_HAND_BOXES = {
    "link_right_arm_5": ((0.0125, 0.0085, -0.0245), (0.113, 0.107, 0.113)),
    "link_right_arm_6": ((0.0, 0.0, -0.103), (0.090, 0.096, 0.046)),
    "ee_right": ((0.0, 0.0, -0.0365), (0.126, 0.065, 0.073)),
    "ee_finger_r1": ((0.005, 0.0, -0.0295), (0.016, 0.032, 0.062)),
    "ee_finger_r2": ((0.005, 0.0, -0.0295), (0.016, 0.032, 0.062)),
}
"""Center and size [m], in the body frame, of the one box collider of each body of the actuated right hand.

The gear policies were trained with these contacts. The values are written out here, not read from the build script,
so that a change of them has to be made twice."""
COLLIDERS = {
    # asset: (colliders that touch, colliders switched off)
    "a": (38, 0),
    "m": (228, 0),
    "a_gripper": (44, 0),
    "m_gripper": (234, 0),
    "a_gripper_actuated": (42, 0),
    "a_gripper_actuated_right_arm": (42, 0),
    "m_gripper_actuated": (232, 0),
    "a_planar": (42, 2),
    "m_planar": (38, 196),
    "m_v1.3": (230, 0),
    "m_v1.3_planar": (34, 196),
}
"""Colliders of each asset. The planar variants switch those of the wheels off."""
VENDOR_COLLIDERS = {
    "a": {"base": 4, "link_torso_1": 1, "link_torso_2": 1, "wheel_l": 1, "wheel_r": 1},
    "m": {"base": 1, "link_torso_1": 1, "link_torso_2": 1},
}
"""Colliders of the vendor files that stay, by model and body; on Model M also those of the wheels."""
WHEEL_RADIUS = 0.076
"""Radius of the mecanum wheels of Model M [m]."""
UPPER_BODY_PREFIXES = ("torso_", "left_arm_", "right_arm_", "head_")


def _build_script():
    """The asset build script as a module, for testing its functions; the inertial checks decode without it."""
    if "build_rby1_usd" in sys.modules:
        return sys.modules["build_rby1_usd"]
    spec = importlib.util.spec_from_file_location("build_rby1_usd", BUILDER)
    module = importlib.util.module_from_spec(spec)
    # dataclasses look their module up while the module runs
    sys.modules["build_rby1_usd"] = module
    spec.loader.exec_module(module)
    return module


def _file_hashes(root: Path) -> dict[str, str]:
    """SHA-256 of every file below a directory, by relative path."""
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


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


# The inertial checks decode the USD and the URDF with the helpers below instead of the build script's, so that a
# convention error shared by the script's writer and reader cannot pass.


def _rotation_from_quaternion(real: float, imaginary) -> np.ndarray:
    """Rotation matrix (3, 3) of the quaternion ``real + imaginary``, normalised (textbook formula)."""
    w, x, y, z = real, *imaginary
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / norm, x / norm, y / norm, z / norm
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def _urdf_transform(origin) -> np.ndarray:
    """Pose (4, 4) of a URDF ``<origin>``; rpy are fixed-axis roll, pitch, yaw, i.e. extrinsic x-y-z."""
    from scipy.spatial.transform import Rotation

    transform = np.eye(4)
    if origin is not None:
        transform[:3, :3] = Rotation.from_euler(
            "xyz", [float(v) for v in origin.get("rpy", "0 0 0").split()]
        ).as_matrix()
        transform[:3, 3] = [float(v) for v in origin.get("xyz", "0 0 0").split()]
    return transform


def _urdf_zero_pose(urdf) -> dict[str, np.ndarray]:
    """Pose (4, 4) of every URDF link in its root link's frame with all joints at zero, walked from the root."""
    children: dict[str, list] = {}
    for joint in urdf.findall("joint"):
        parent, child = joint.find("parent").get("link"), joint.find("child").get("link")
        children.setdefault(parent, []).append((child, _urdf_transform(joint.find("origin"))))
    child_links = {child for links in children.values() for child, _ in links}
    poses = {link.get("name"): np.eye(4) for link in urdf.findall("link") if link.get("name") not in child_links}
    pending = list(poses)
    while pending:
        parent = pending.pop()
        for child, origin in children.get(parent, []):
            poses[child] = poses[parent] @ origin
            pending.append(child)
    return poses


def _urdf_link_inertials(urdf) -> dict[str, tuple[float, np.ndarray, np.ndarray]]:
    """Mass, inertial frame (4, 4) in the link frame and tensor (3, 3) of every URDF link with an inertial."""
    inertials = {}
    for link in urdf.findall("link"):
        inertial = link.find("inertial")
        if inertial is None:
            continue
        i = {key: float(value) for key, value in inertial.find("inertia").attrib.items()}
        tensor = np.array(
            [[i["ixx"], i["ixy"], i["ixz"]], [i["ixy"], i["iyy"], i["iyz"]], [i["ixz"], i["iyz"], i["izz"]]]
        )
        inertials[link.get("name")] = (
            float(inertial.find("mass").get("value")),
            _urdf_transform(inertial.find("origin")),
            tensor,
        )
    return inertials


def _usd_body_poses(stage, root_body: str) -> dict:
    """Rigid body prims by name with their pose (4, 4) in the frame of ``root_body``."""
    _, UsdGeom, UsdPhysics = _usd_modules()
    cache = UsdGeom.XformCache()
    # Gf matrices act on row vectors (p' = p M): the transpose is the pose acting on column vectors
    world = {
        prim.GetName(): (prim, np.array(cache.GetLocalToWorldTransform(prim), dtype=float).T)
        for prim in stage.Traverse()
        if prim.HasAPI(UsdPhysics.RigidBodyAPI)
    }
    to_root = np.linalg.inv(world[root_body][1])
    return {name: (prim, to_root @ pose) for name, (prim, pose) in world.items()}


def _usd_mass_properties(prim) -> tuple[float, np.ndarray, np.ndarray]:
    """Mass, center of mass and inertia tensor authored on a body, in its frame; ``principalAxes`` turns the
    principal frame into the body frame."""
    _, _, UsdPhysics = _usd_modules()
    api = UsdPhysics.MassAPI(prim)
    quat = api.GetPrincipalAxesAttr().Get()
    axes = _rotation_from_quaternion(quat.GetReal(), quat.GetImaginary())
    tensor = axes @ np.diag(np.array(api.GetDiagonalInertiaAttr().Get(), dtype=float)) @ axes.T
    return float(api.GetMassAttr().Get()), np.array(api.GetCenterOfMassAttr().Get(), dtype=float), tensor


def _assert_mass_properties(name: str, actual, expected, tolerance: float = 1e-5) -> None:
    """Mass relative 1e-6, center of mass 1e-6 m, tensor ``tolerance`` of the largest principal moment."""
    (mass, com, tensor), (expected_mass, expected_com, expected_tensor) = actual, expected
    assert mass == pytest.approx(expected_mass, rel=1e-6), name
    np.testing.assert_allclose(com, expected_com, rtol=0.0, atol=1e-6, err_msg=name)
    largest = np.linalg.eigvalsh(expected_tensor).max()
    assert np.abs(tensor - expected_tensor).max() <= tolerance * largest, name


def _body_colliders(stage) -> dict[str, list]:
    """Collider prims by the body they belong to, those inside instances included."""
    Usd, _, UsdPhysics = _usd_modules()
    colliders: dict[str, list] = {}
    for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        body = prim
        while not body.HasAPI(UsdPhysics.RigidBodyAPI):
            body = body.GetParent()
        colliders.setdefault(body.GetName(), []).append(prim)
    return colliders


def _is_switched_off(prim) -> bool:
    _, _, UsdPhysics = _usd_modules()
    return UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False


def _box_corners(center, size, orientation=(1.0, 0.0, 0.0, 0.0)) -> np.ndarray:
    """Corners (8, 3) of a box turned by a quaternion (w, x, y, z), in the order of the signs of its axes."""
    signs = np.array([(x, y, z) for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)])
    return np.array(center) + signs * np.array(size) @ _rotation_from_quaternion(orientation[0], orientation[1:]).T


def _collider_in_body(prim) -> tuple[str, np.ndarray, float]:
    """A box or capsule collider as its type, its corners (8, 3) or axis ends (2, 3) in the body frame and its radius
    (0 for a box) [m]."""
    _, UsdGeom, UsdPhysics = _usd_modules()
    body = prim
    while not body.HasAPI(UsdPhysics.RigidBodyAPI):
        body = body.GetParent()
    cache = UsdGeom.XformCache()
    # Gf matrices act on row vectors: p' = p M
    to_body = np.array(cache.GetLocalToWorldTransform(prim) * cache.GetLocalToWorldTransform(body).GetInverse())
    if prim.IsA(UsdGeom.Cube):
        points, radius = _box_corners((0.0, 0.0, 0.0), np.full(3, prim.GetAttribute("size").Get())), 0.0
    else:
        assert prim.IsA(UsdGeom.Capsule), prim.GetPath()
        # a scaled capsule would not have the radius it names
        np.testing.assert_allclose(to_body[:3, :3] @ to_body[:3, :3].T, np.eye(3), atol=1e-9)
        half = 0.5 * prim.GetAttribute("height").Get() * np.eye(3)["XYZ".index(prim.GetAttribute("axis").Get())]
        points, radius = np.array([-half, half]), prim.GetAttribute("radius").Get()
    return prim.GetTypeName(), points @ to_body[:3, :3] + to_body[3, :3], radius


def _table_shape_in_body(shape: dict) -> tuple[str, np.ndarray, float]:
    """A shape of the shape table in the form of :func:`_collider_in_body`."""
    if shape["type"] == "box":
        turned = (shape["orientation"],) if "orientation" in shape else ()
        return "Cube", _box_corners(shape["center"], shape["size"], *turned), 0.0
    half = 0.5 * shape["height"] * np.eye(3)["XYZ".index(shape["axis"])]
    return "Capsule", np.array(shape["center"]) + np.array([-half, half]), shape["radius"]


@pytest.fixture(scope="module")
def shape_table() -> dict:
    """The shape table of the simulator repository, from the copy next to the assets.

    The copy has to be the pinned file, so that an edit of it here cannot make wrong assets pass."""
    build = _build_script()
    table = (RBY1_DIR / build.COLLISION_SHAPES_COPY).read_bytes()
    assert hashlib.sha256(table).hexdigest() == build.COLLISION_SHAPES_SHA256
    return json.loads(table)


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
    """The only articulation root is the ``base`` rigid body (``base_root`` on the planar variants), so Isaac Lab can
    fix it."""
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
    """Masses, centers of mass and inertia tensors of the URDF links, in the USD body frames, equal the URDF's.

    Decoded without the build script; float32 storage leaves about 1e-7 of the largest moment.
    """
    _, _, stage, urdf = model
    link_poses, inertials = _urdf_zero_pose(urdf), _urdf_link_inertials(urdf)
    checked = 0
    for name, (prim, body_pose) in _usd_body_poses(stage, "base").items():
        if name not in inertials:
            continue
        mass, frame, tensor = inertials[name]
        in_body = np.linalg.inv(body_pose) @ link_poses[name] @ frame
        rotation = in_body[:3, :3]
        expected = (mass, in_body[:3, 3], rotation @ tensor @ rotation.T)
        _assert_mass_properties(name, _usd_mass_properties(prim), expected)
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
        assert lower == pytest.approx(math.degrees(urdf_limits[name][0]), abs=0.06), name
        assert upper == pytest.approx(math.degrees(urdf_limits[name][1]), abs=0.06), name
        checked += 1
    assert checked == spec.get("num_upper_body_revolute", 22)


@pytest.mark.unit
def test_gripper_assets_add_the_urdf_gripper_links(model):
    """Assets with grippers contain every URDF gripper link, fixed to the robot."""
    key, spec, stage, urdf = model
    _, _, UsdPhysics = _usd_modules()
    gripper_links = {link.get("name") for link in urdf.findall("link") if link.get("name").startswith("ee_")}
    bodies = {prim.GetName() for prim in stage.Traverse() if prim.HasAPI(UsdPhysics.RigidBodyAPI)}
    builtin = spec.get("builtin_gripper", False)
    if "_gripper" not in key and "_planar" not in key and not builtin:
        assert not gripper_links & bodies
        return
    assert gripper_links <= bodies
    actuated = "_actuated" in key
    # a robot file with a built-in gripper keeps the vendor's free fingers; its planar variant locks them
    free_fingers = builtin and "_planar" not in key
    # the fingers are locked, so no joint may be driven or prismatic, except the right fingers of the
    # actuated variant
    fingers = 0
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.Joint) and prim.GetName().startswith(("tool_", "END_", "gripper_finger_")):
            if actuated and prim.GetName() in ACTUATED_FINGERS:
                continue
            if free_fingers and prim.GetName().startswith("gripper_finger_"):
                assert prim.IsA(UsdPhysics.PrismaticJoint), prim.GetPath()
                continue
            assert prim.IsA(UsdPhysics.FixedJoint), prim.GetPath()
            fingers += prim.GetName().startswith("gripper_finger_")
    if builtin and not free_fingers:
        assert fingers == 4


@pytest.mark.unit
def test_actuated_gripper_assets_have_driven_fingers(model):
    """The actuated variants keep the right fingers prismatic within the URDF limits, with a drive."""
    key, _, stage, _ = model
    _, _, UsdPhysics = _usd_modules()
    if "_actuated" not in key:
        return
    prismatic = {prim.GetName(): prim for prim in stage.Traverse() if prim.IsA(UsdPhysics.PrismaticJoint)}
    assert set(prismatic) == set(ACTUATED_FINGERS)
    for name, (lower, upper) in ACTUATED_FINGERS.items():
        joint = UsdPhysics.PrismaticJoint(prismatic[name])
        assert joint.GetLowerLimitAttr().Get() == pytest.approx(lower)
        assert joint.GetUpperLimitAttr().Get() == pytest.approx(upper)
        assert prismatic[name].HasAPI(UsdPhysics.DriveAPI, "linear")


@pytest.mark.unit
def test_actuated_right_hand_keeps_the_boxes_of_the_gear_policies(model):
    """From the wrist housing to the fingertips the actuated right hand collides with the boxes the gear policies were
    trained with and with nothing else, whatever the shape table says."""
    key, _, stage, _ = model
    if "_actuated" not in key:
        return
    colliders = _body_colliders(stage)
    for body, (center, size) in ACTUATED_RIGHT_HAND_BOXES.items():
        touching = [prim for prim in colliders[body] if not _is_switched_off(prim)]
        assert len(touching) == 1, body
        kind, corners, _ = _collider_in_body(touching[0])
        assert kind == "Cube", body
        np.testing.assert_allclose(corners, _box_corners(center, size), rtol=0.0, atol=1e-8, err_msg=body)


@pytest.mark.unit
def test_number_of_colliders(model):
    """Every asset has the colliders it is described with; only the planar variants switch some off, the wheels'."""
    key, _, stage, _ = model
    off = [_is_switched_off(prim) for prims in _body_colliders(stage).values() for prim in prims]
    assert (off.count(False), off.count(True)) == COLLIDERS[key]


@pytest.mark.unit
def test_colliders_are_those_of_the_shape_table(model, shape_table):
    """Each body of the composed asset has the shapes of the simulator's table, at their size and pose, and no vendor
    collider but those the table keeps and those of bodies it does not list."""
    key, spec, stage, _ = model
    builtin = spec.get("builtin_gripper", False)
    robot = "m_1.3" if builtin else {"a": "a_1.2", "m": "m_1.2"}[key[0]]
    shape_sets = list(shape_table["robots"][robot]["shape_sets"])
    if not builtin and key not in ("a", "m"):
        shape_sets += shape_table["grippers"]["rb_gripper"].values()
    expected = {
        body: shapes for name in shape_sets for body, shapes in shape_table["shape_sets"][name]["bodies"].items()
    }
    if "_actuated" in key:
        expected = {body: shapes for body, shapes in expected.items() if body not in ACTUATED_RIGHT_HAND_BOXES}

    vendor: dict[str, int] = {}
    for body, prims in _body_colliders(stage).items():
        if "_actuated" in key and body in ACTUATED_RIGHT_HAND_BOXES:
            continue
        shapes = {prim.GetName(): prim for prim in prims if prim.GetParent().GetName() == "collision_shapes"}
        assert shapes.keys() == {shape["name"] for shape in expected.get(body, [])}, body
        for shape in expected.pop(body, []):
            prim = shapes[shape["name"]]
            # nothing but a collider: a mass or a material on it would change the robot
            assert prim.GetAppliedSchemas() == ["PhysicsCollisionAPI"], prim.GetPath()
            kind, points, radius = _collider_in_body(prim)
            expected_kind, expected_points, expected_radius = _table_shape_in_body(shape)
            assert (kind, radius) == (expected_kind, pytest.approx(expected_radius, abs=1e-9)), prim.GetPath()
            np.testing.assert_allclose(points, expected_points, rtol=0.0, atol=1e-7, err_msg=str(prim.GetPath()))
        if len(prims) > len(shapes):
            vendor[body] = len(prims) - len(shapes)
    assert not expected, f"bodies without their shapes: {sorted(expected)}"
    rolling = {name for name in vendor if name.startswith("wheel_") and key[0] == "m"}
    assert {name: count for name, count in vendor.items() if name not in rolling} == VENDOR_COLLIDERS[key[0]]
    assert sum(vendor[name] for name in rolling) == (196 if key[0] == "m" else 0)


@pytest.mark.unit
def test_mecanum_wheels_roll_on_one_radius(model):
    """The distance of a wheel's axis from the ground, set by the lowest roller sphere, stays within 0.2 mm over a turn
    and does not exceed the wheel's radius. With the vendor's radii it changed by 2.3 mm."""
    key, _, stage, _ = model
    _, UsdGeom, _ = _usd_modules()
    wheels = [prim for prim in stage.GetDefaultPrim().GetChildren() if prim.GetName().startswith("wheel_")]
    if key[0] == "a":
        return
    assert len(wheels) == 4
    angles = np.linspace(0.0, 2.0 * np.pi, 7200, endpoint=False)
    downwards = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    cache = UsdGeom.XformCache()
    for wheel in wheels:
        to_wheel = cache.GetLocalToWorldTransform(wheel).GetInverse()
        spheres = [
            sphere
            for roller in wheel.GetChildren()
            if "_roller_" in roller.GetName()
            for sphere in roller.GetChildren()
            if sphere.IsA(UsdGeom.Sphere)
        ]
        assert len(spheres) == 48, wheel.GetName()
        centers = np.array([(cache.GetLocalToWorldTransform(s) * to_wheel).ExtractTranslation() for s in spheres])
        radii = np.array([UsdGeom.Sphere(sphere).GetRadiusAttr().Get() for sphere in spheres])
        # the wheel turns about the z axis of its link
        height = (downwards @ centers[:, :2].T + radii).max(axis=1)
        assert height.max() == pytest.approx(WHEEL_RADIUS, abs=2e-6), wheel.GetName()
        assert np.ptp(height) <= 0.2e-3, wheel.GetName()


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


@pytest.mark.unit
def test_compare_with_shipped_reports_each_kind_of_difference(tmp_path):
    """Each kind of difference between a fresh build and the shipped directory gets its own verdict."""
    Usd, UsdGeom, UsdPhysics = _usd_modules()
    build = _build_script()
    built, shipped = tmp_path / "built", tmp_path / "shipped"
    for directory in (built, shipped):
        (directory / "urdf").mkdir(parents=True)
        (directory / "gripper").mkdir()
    stage = Usd.Stage.CreateInMemory()
    mass = UsdPhysics.MassAPI.Apply(UsdGeom.Xform.Define(stage, "/robot").GetPrim()).CreateMassAttr()
    mass.Set(1.0)
    layer = stage.GetRootLayer()
    for directory in (built, shipped):
        layer.Export(str(directory / "identical.usd"))
    layer.Export(str(built / "text.usd"))
    layer.Export(str(shipped / "text.usd"), args={"format": "usda"})
    layer.Export(str(built / "changed.usd"))
    layer.Export(str(built / "missing.usd"))
    mass.Set(2.0)
    layer.Export(str(shipped / "changed.usd"))
    layer.Export(str(shipped / "gripper" / "not_built.usd"))
    # a truncated crate file does not open as a layer
    layer.Export(str(built / "truncated.usd"))
    (shipped / "truncated.usd").write_bytes((built / "truncated.usd").read_bytes()[:64])
    # each record holds the hash of its own text.usd, which another USD version writes as other bytes
    for directory in (built, shipped):
        text_sha256 = hashlib.sha256((directory / "text.usd").read_bytes()).hexdigest()
        (directory / "PROVENANCE.md").write_text(f"# assets\n## `text.usd` (text)\n- Output sha256: `{text_sha256}`\n")
    (built / "urdf" / "core_joint_limits.json").write_text('{"limits": {}}\n')
    (shipped / "urdf" / "core_joint_limits.json").write_text('{"limits": {"torso_5": [0, 1]}}\n')
    for directory in (built, shipped):
        (directory / "urdf" / "pinned.urdf").write_text("<robot/>\n")
        (directory / "urdf" / "off_pin.urdf").write_text("<robot/>\n")
    # not a build output: never compared
    (shipped / "workspace").mkdir()
    (shipped / "workspace" / "reach_bank.npz").write_bytes(b"bank")
    pin = hashlib.sha256(b"<robot/>\n").hexdigest()

    verdicts = build.compare_with_shipped(built, shipped, pins={"urdf/pinned.urdf": pin, "urdf/off_pin.urdf": "0" * 64})

    assert verdicts == {
        "PROVENANCE.md": "same content",
        "changed.usd": "different",
        "gripper/not_built.usd": "not built",
        "identical.usd": "identical",
        "missing.usd": "missing",
        "text.usd": "same content",
        "truncated.usd": "different",
        "urdf/core_joint_limits.json": "different",
        "urdf/off_pin.urdf": "different",
        "urdf/pinned.urdf": "pinned",
    }
    # a record whose output hash is not the shipped file's vouches for a file that is not there
    (shipped / "PROVENANCE.md").write_text(f"# assets\n## `text.usd` (text)\n- Output sha256: `{'0' * 64}`\n")
    assert build.compare_with_shipped(built, shipped)["PROVENANCE.md"] == "different"
    # the copy of the shape table is held to its pin too, not only to the build's
    for directory in (built, shipped):
        (directory / build.COLLISION_SHAPES_COPY).write_text("{}\n")
    assert build.compare_with_shipped(built, shipped)[build.COLLISION_SHAPES_COPY] == "different"


@pytest.mark.unit
def test_check_rejects_partial_builds(monkeypatch):
    """``--check`` compares the whole directory, so it refuses a model subset and the planar-only mode."""
    build = _build_script()
    for argv in (["--check", "--models", "m"], ["--check", "--planar_only"]):
        with pytest.raises(SystemExit) as exit_info:
            build.main(argv)
        assert exit_info.value.code == 2, argv

    class Reached(Exception):
        pass

    def reach(*args, **kwargs):
        raise Reached

    monkeypatch.setattr(build, "build_all", reach)
    with pytest.raises(Reached):
        build.main(["--check", "--models", *build.MODELS])


@pytest.mark.unit
def test_check_builds_into_a_temporary_directory(monkeypatch, tmp_path, capsys):
    """``--check`` builds outside ``--output_dir``, leaves it untouched and fails on a difference."""
    build = _build_script()
    shipped = tmp_path / "shipped"
    (shipped / "workspace").mkdir(parents=True)
    (shipped / "PROVENANCE.md").write_text("# assets\n")
    (shipped / "workspace" / "reach_bank.npz").write_bytes(b"bank")
    build_dirs = []

    def fake_build_all(models, output_dir, cache_dir, source_dir):
        assert sorted(models) == sorted(build.MODELS)
        build_dirs.append(output_dir)
        (output_dir / "PROVENANCE.md").write_text("# assets\n")
        return []

    monkeypatch.setattr(build, "build_all", fake_build_all)
    before = _file_hashes(shipped)
    assert build.main(["--check", "--output_dir", str(shipped)]) == 0
    assert _file_hashes(shipped) == before
    output = capsys.readouterr().out
    assert "identical     PROVENANCE.md" in output and "PASS" in output
    assert "reach_bank" not in output

    (shipped / "PROVENANCE.md").write_text("# edited by hand\n")
    before = _file_hashes(shipped)
    assert build.main(["--check", "--output_dir", str(shipped)]) == 1
    assert "different     PROVENANCE.md" in capsys.readouterr().out
    assert _file_hashes(shipped) == before
    assert all(shipped not in [path, *path.parents] and not path.exists() for path in build_dirs)


@pytest.mark.skipif(
    os.environ.get("RBY1_LAB_REBUILD_TEST") != "1",
    reason="opt-in: set RBY1_LAB_REBUILD_TEST=1 to rebuild every asset from the cached vendor files",
)
def test_shipped_assets_are_the_build_script_output():
    """A rebuild from the pinned vendor files reproduces every shipped asset, and the shipped files stay untouched."""
    build = _build_script()
    vendor_files = [
        *((spec.source_file, spec.vendor_commit) for spec in build.MODELS.values()),
        *((gripper.source_file, build.VENDOR_COMMIT) for gripper in build.GRIPPERS.values()),
        (build.COLLISION_SHAPES_FILE, build.COLLISION_SHAPES_COMMIT),
    ]
    cached = [
        *(build.vendor_cache_path(name, build.DEFAULT_CACHE_DIR, commit) for name, commit in vendor_files),
        *(
            build.DEFAULT_CACHE_DIR / "core_urdf" / build.CORE_URDF_COMMIT / spec.urdf_source
            for spec in build.MODELS.values()
        ),
    ]
    missing = [str(path) for path in cached if not path.is_file()]
    if missing:
        pytest.skip(f"pinned vendor files are not cached (a build would download them): {missing}")
    before = _file_hashes(RBY1_DIR)
    # a separate process: build_model edits the vendor layers in this process's Sdf layer registry
    result = subprocess.run(
        [sys.executable, str(BUILDER), "--check", "--output_dir", str(RBY1_DIR)],
        capture_output=True,
        text=True,
        check=False,
        timeout=900,
    )
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]
    assert not [line for line in result.stdout.splitlines() if line.startswith(build.CHECK_FAILURES)]
    assert _file_hashes(RBY1_DIR) == before


def _inertial_urdf(ixx: float, iyy: float, izz: float, products: tuple[float, float, float] = (0.0, 0.0, 0.0)):
    """A two-link URDF whose joint origin and inertial origin are both rotated (rpy != 0)."""
    ixy, ixz, iyz = products
    return ElementTree.fromstring(
        f"""<robot name="rotated">
          <link name="base"/>
          <link name="link_1">
            <inertial>
              <origin xyz="0.012 -0.034 0.056" rpy="0.3 -0.2 0.5"/>
              <mass value="1.5"/>
              <inertia ixx="{ixx}" ixy="{ixy}" ixz="{ixz}" iyy="{iyy}" iyz="{iyz}" izz="{izz}"/>
            </inertial>
          </link>
          <joint name="joint_1" type="revolute">
            <parent link="base"/>
            <child link="link_1"/>
            <origin xyz="0.1 0.2 0.3" rpy="0.4 0.1 -0.6"/>
            <axis xyz="0 0 1"/>
            <limit lower="-1" upper="1" effort="10" velocity="1"/>
          </joint>
        </robot>"""
    )


def _inertial_stage(urdf, link_1_turn_deg: float = 0.0):
    """In-memory stage with the bodies ``base`` and ``link_1`` at their URDF zero pose, ``link_1`` optionally turned
    about its z axis, both carrying placeholder mass properties as a vendor file does."""
    from pxr import Gf
    from scipy.spatial.transform import Rotation

    Usd, UsdGeom, UsdPhysics = _usd_modules()
    stage = Usd.Stage.CreateInMemory()
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/robot").GetPrim())
    poses = _urdf_zero_pose(urdf)
    for name in ("base", "link_1"):
        pose = poses[name].copy()
        if name == "link_1":
            pose[:3, :3] = pose[:3, :3] @ Rotation.from_euler("z", link_1_turn_deg, degrees=True).as_matrix()
        xform = UsdGeom.Xform.Define(stage, f"/robot/{name}")
        # Gf matrices act on row vectors: author the transpose of the column-vector pose
        xform.AddTransformOp().Set(Gf.Matrix4d(*pose.T.flatten().tolist()))
        UsdPhysics.RigidBodyAPI.Apply(xform.GetPrim())
        mass = UsdPhysics.MassAPI.Apply(xform.GetPrim())
        mass.CreateMassAttr().Set(1.0)
        mass.CreateCenterOfMassAttr().Set(Gf.Vec3f(0.0))
        mass.CreateDiagonalInertiaAttr().Set(Gf.Vec3f(1.0))
        mass.CreatePrincipalAxesAttr().Set(Gf.Quatf(1.0))
    return stage


@pytest.mark.unit
def test_inertia_read_back_detects_small_errors():
    """A 5 % error on a finger tensor passes the old absolute tolerance but not the relative one; float32 rounding
    passes."""
    build = _build_script()
    urdf = ElementTree.parse(RBY1_DIR / MODELS["m"]["urdf"]).getroot()
    mass, frame, tensor = _urdf_link_inertials(urdf)["ee_finger_r1"]
    expected = (mass, frame[:3, 3], tensor)
    assert 2e-6 < np.linalg.eigvalsh(tensor).min() < 3e-6 < np.linalg.eigvalsh(tensor).max() < 2e-5
    scaled = tensor * 1.05
    assert np.allclose(scaled, tensor, rtol=1e-5, atol=1e-6)  # the rule this replaces accepted it
    errors = build.inertia_errors("ee_finger_r1", expected, (mass, frame[:3, 3], scaled))
    assert len(errors) == 1 and "inertia tensor" in errors[0]
    float32 = (np.float32(mass), frame[:3, 3].astype(np.float32), tensor.astype(np.float32))
    assert build.inertia_errors("ee_finger_r1", expected, float32) == []
    assert len(build.inertia_errors("ee_finger_r1", expected, (mass * 1.01, frame[:3, 3], tensor))) == 1
    assert len(build.inertia_errors("ee_finger_r1", expected, (mass, frame[:3, 3] + 1e-5, tensor))) == 1


@pytest.mark.unit
def test_urdf_inertial_with_rotated_origin_is_written_in_the_body_frame():
    """A rotated inertial origin on a rotated link reaches the body as R I R^T at the origin's position."""
    from scipy.spatial.transform import Rotation

    build = _build_script()
    urdf = _inertial_urdf(0.03, 0.021, 0.025, products=(0.0012, -0.0008, 0.0015))
    stage = _inertial_stage(urdf)

    changed, mass_change = build.apply_urdf_inertials(stage, urdf, "base")

    assert changed == ["link_1"] and mass_change == pytest.approx(0.5)
    _, _, tensor = _urdf_link_inertials(urdf)["link_1"]
    assert len(set(np.round(np.linalg.eigvalsh(tensor), 6))) == 3
    rotation = Rotation.from_euler("xyz", [0.3, -0.2, 0.5]).as_matrix()
    expected = (1.5, np.array([0.012, -0.034, 0.056]), rotation @ tensor @ rotation.T)
    prim = stage.GetPrimAtPath("/robot/link_1")
    _assert_mass_properties("link_1", _usd_mass_properties(prim), expected, tolerance=build.INERTIA_TOLERANCE)


@pytest.mark.unit
def test_body_off_its_link_frame_is_refused():
    """A body turned 1 deg away from its URDF link frame would get a misplaced inertia, so the build stops."""
    build = _build_script()
    urdf = _inertial_urdf(0.03, 0.021, 0.025, products=(0.0012, -0.0008, 0.0015))
    with pytest.raises(RuntimeError, match="off its URDF link frame"):
        build.apply_urdf_inertials(_inertial_stage(urdf, link_1_turn_deg=1.0), urdf, "base")


@pytest.mark.unit
@pytest.mark.parametrize(
    ("ixx", "iyy", "izz", "physical"),
    [
        (-1e-4, 0.021, 0.025, False),  # a negative moment
        (0.01, 0.02, 1.01 * 0.03, False),  # triangle inequality missed by 1 %
        (0.01, 0.02, 1.0005 * 0.03, True),  # within the slack for rounded URDF values
    ],
)
def test_unphysical_urdf_inertial_is_refused(ixx, iyy, izz, physical):
    """URDF inertials with a non-positive moment or moments that violate the triangle inequality stop the build."""
    build = _build_script()
    urdf = _inertial_urdf(ixx, iyy, izz)
    stage = _inertial_stage(urdf)
    if physical:
        assert build.apply_urdf_inertials(stage, urdf, "base")[0] == ["link_1"]
        return
    with pytest.raises(RuntimeError, match="'link_1': the URDF inertial is not physical"):
        build.apply_urdf_inertials(stage, urdf, "base")


def _remove_link(urdf, name: str) -> None:
    """Remove a link and the joint that has it as child."""
    urdf.remove(urdf.find(f"link[@name='{name}']"))
    urdf.remove(next(joint for joint in urdf.findall("joint") if joint.find("child").get("link") == name))


@pytest.mark.unit
@pytest.mark.parametrize(
    ("change", "message"),
    [
        (
            lambda urdf: urdf.find("link[@name='ee_finger_r1']/inertial/mass").set("value", "0.05"),
            "link 'ee_finger_r1': mass",
        ),
        (
            lambda urdf: urdf.find("link[@name='ee_right']/inertial/origin").set("xyz", "0 0 -0.05"),
            "link 'ee_right': inertial origin",
        ),
        (
            lambda urdf: urdf.find("joint[@name='gripper_finger_r1']/origin").set("xyz", "0 0.01 0"),
            "joint 'gripper_finger_r1': origin",
        ),
        (
            lambda urdf: urdf.find("joint[@name='gripper_finger_r1']/limit").set("upper", "0.01"),
            "joint 'gripper_finger_r1': limit",
        ),
        (lambda urdf: _remove_link(urdf, "ee_finger_l2"), "link 'ee_finger_l2' is in urdf/rby1_m"),
        (
            lambda urdf: (link := urdf.find("link[@name='ee_finger_r1']")).remove(link.find("inertial")),
            "link 'ee_finger_r1': mass",
        ),
    ],
)
def test_shared_gripper_links_must_agree(change, message):
    """The shared gripper files follow both models only while both URDFs describe the same gripper."""
    build = _build_script()
    urdfs = {MODELS[key]["urdf"]: ElementTree.parse(RBY1_DIR / MODELS[key]["urdf"]).getroot() for key in ("m", "a")}
    build.check_shared_gripper_links(urdfs)  # the shipped URDFs agree
    change(urdfs[MODELS["a"]["urdf"]])
    with pytest.raises(RuntimeError, match=message.replace("(", r"\(")) as error:
        build.check_shared_gripper_links(urdfs)
    assert "urdf/rby1_a_v1.2.urdf" in str(error.value)


def _revolute_stage(limits_deg: dict[str, tuple[float, float]]):
    """In-memory stage with one revolute joint per entry, at the given range [deg]."""
    Usd, _, UsdPhysics = _usd_modules()
    stage = Usd.Stage.CreateInMemory()
    for name, (lower, upper) in limits_deg.items():
        joint = UsdPhysics.RevoluteJoint.Define(stage, f"/robot/joints/{name}")
        joint.CreateAxisAttr().Set("Z")
        joint.CreateLowerLimitAttr().Set(lower)
        joint.CreateUpperLimitAttr().Set(upper)
    return stage


def _revolute_urdf(limits_deg: dict[str, tuple[float, float]]):
    """A URDF with one revolute joint per entry, at the given range [deg]."""
    joints = "".join(
        f'<joint name="{name}" type="revolute"><limit lower="{math.radians(lower)!r}" upper="{math.radians(upper)!r}"/>'
        "</joint>"
        for name, (lower, upper) in limits_deg.items()
    )
    return ElementTree.fromstring(f'<robot name="limits">{joints}</robot>')


def _stage_limits(stage, name: str) -> tuple[float, float]:
    """Range [deg] of a revolute joint of a :func:`_revolute_stage`."""
    _, _, UsdPhysics = _usd_modules()
    joint = UsdPhysics.RevoluteJoint(stage.GetPrimAtPath(f"/robot/joints/{name}"))
    return joint.GetLowerLimitAttr().Get(), joint.GetUpperLimitAttr().Get()


@pytest.mark.unit
def test_vendor_range_narrower_than_allowed_is_widened():
    """A vendor range narrower than the robot allows is widened, so the asset follows a core that moves on."""
    build = _build_script()
    stage = _revolute_stage({"torso_5": (-135.0, 135.0)})
    narrowed, widened = build.apply_core_joint_limits(stage, _revolute_urdf({"torso_5": (-170.0, 170.0)}), {})
    assert (narrowed, widened) == ([], ["torso_5 [-170.0, 170.0] deg"])
    assert _stage_limits(stage, "torso_5") == pytest.approx((-170.0, 170.0), abs=1e-4)


@pytest.mark.unit
def test_kept_joint_is_not_widened():
    """A joint in the keep list keeps its narrower vendor range (Model A left_arm_1 stops at 0 deg)."""
    build = _build_script()
    stage = _revolute_stage({"left_arm_1": (0.0, 180.0)})
    urdf = _revolute_urdf({"left_arm_1": (-1.0, 180.0)})
    assert build.apply_core_joint_limits(stage, urdf, {}, keep_narrower=("left_arm_1",)) == ([], [])
    assert _stage_limits(stage, "left_arm_1") == pytest.approx((0.0, 180.0), abs=1e-4)


@pytest.mark.unit
def test_no_model_keeps_a_vendor_range():
    """Every shipped range is the reference URDF's: no model keeps a narrower vendor range."""
    build = _build_script()
    assert all(spec.keep_vendor_limits == () for spec in build.MODELS.values())


@pytest.mark.unit
def test_shipped_core_ranges_narrow_nothing():
    """The core (v0.12.0) is built with the reference URDF's rby1-sdk release, so no range is narrower."""
    document = json.loads((RBY1_DIR / "urdf" / "core_joint_limits.json").read_text())
    assert document["limits"] == {"rby1_a_v1.2.urdf": {}, "rby1_m_v1.2.urdf": {}, "rby1_m_v1.3.urdf": {}}


@pytest.mark.unit
def test_joint_speed_limits_match_urdf(model):
    """Upper-body and wheel speed limits of the robot assets equal the reference URDF values."""
    _, spec, stage, urdf = model
    _, _, UsdPhysics = _usd_modules()
    speeds = {
        joint.get("name"): math.degrees(float(joint.find("limit").get("velocity")))
        for joint in urdf.findall("joint")
        if joint.get("type") in ("revolute", "continuous") and joint.find("limit") is not None
    }
    checked = 0
    for prim in stage.Traverse():
        attribute = prim.GetAttribute("physxJoint:maxJointVelocity")
        if prim.IsA(UsdPhysics.RevoluteJoint) and prim.GetName() in speeds and attribute.HasAuthoredValue():
            assert attribute.Get() == pytest.approx(speeds[prim.GetName()], rel=1e-3), prim.GetName()
            checked += 1
    # the wheels are counted too where they are revolute joints of the asset
    assert checked >= spec.get("num_upper_body_revolute", 22)


@pytest.mark.unit
def test_wider_vendor_range_is_narrowed():
    """A vendor range wider than the robot allows is narrowed to it, reported as before."""
    build = _build_script()
    stage = _revolute_stage({"torso_2": (-150.0, 90.0)})
    narrowed, widened = build.apply_core_joint_limits(stage, _revolute_urdf({"torso_2": (-140.0, 80.0)}), {})
    assert (narrowed, widened) == (["torso_2 [-140.0, 80.0] deg"], [])
    assert _stage_limits(stage, "torso_2") == pytest.approx((-140.0, 80.0), abs=1e-4)


@pytest.mark.unit
def test_core_limit_for_a_missing_joint_is_refused():
    """A core range for a joint the stage does not have is an error, not a silent skip."""
    build = _build_script()
    stage = _revolute_stage({"torso_2": (-140.0, 80.0)})
    urdf = _revolute_urdf({"torso_2": (-140.0, 80.0)})
    with pytest.raises(RuntimeError, match="torso_5"):
        build.apply_core_joint_limits(stage, urdf, {"torso_5": (-2.356, 2.356)})


@pytest.mark.unit
def test_empty_allowed_range_is_refused():
    """An empty range allowed by the URDF and the core is an error."""
    build = _build_script()
    stage = _revolute_stage({"torso_2": (-140.0, 80.0)})
    urdf = _revolute_urdf({"torso_2": (-140.0, 80.0)})
    with pytest.raises(RuntimeError, match="Empty joint ranges.*torso_2"):
        build.apply_core_joint_limits(stage, urdf, {"torso_2": (0.5, 0.5)})


def _articulation_stage(violation=None):
    """In-memory robot: two bodies joined by a revolute joint, the root on ``base``, a capsule collider on
    ``link_1``; ``violation`` edits it afterwards."""
    Usd, UsdGeom, UsdPhysics = _usd_modules()
    stage = Usd.Stage.CreateInMemory()
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/robot").GetPrim())
    for name in ("base", "link_1"):
        UsdPhysics.RigidBodyAPI.Apply(UsdGeom.Xform.Define(stage, f"/robot/{name}").GetPrim())
    UsdPhysics.ArticulationRootAPI.Apply(stage.GetPrimAtPath("/robot/base"))
    joint = UsdPhysics.RevoluteJoint.Define(stage, "/robot/joints/joint_1")
    joint.CreateAxisAttr().Set("Z")
    joint.CreateBody0Rel().SetTargets(["/robot/base"])
    joint.CreateBody1Rel().SetTargets(["/robot/link_1"])
    capsule = UsdGeom.Capsule.Define(stage, "/robot/link_1/collisions/capsule")
    capsule.CreateAxisAttr().Set("Z")
    UsdPhysics.CollisionAPI.Apply(capsule.GetPrim())
    if violation is not None:
        violation(stage)
    return stage


def _add_rigid_body(stage, path: str) -> None:
    _, UsdGeom, UsdPhysics = _usd_modules()
    UsdPhysics.RigidBodyAPI.Apply(UsdGeom.Xform.Define(stage, path).GetPrim())


def _second_root(stage) -> None:
    _, _, UsdPhysics = _usd_modules()
    UsdPhysics.ArticulationRootAPI.Apply(stage.GetPrimAtPath("/robot/link_1"))


def _scale_capsule_along_its_axis(stage) -> None:
    _, UsdGeom, _ = _usd_modules()
    UsdGeom.Xformable(stage.GetPrimAtPath("/robot/link_1/collisions/capsule")).AddScaleOp().Set((1.0, 1.0, 0.3))


@pytest.mark.unit
@pytest.mark.parametrize(
    ("violation", "message"),
    [
        (_second_root, "articulation roots are ['/robot/base', '/robot/link_1']"),
        (lambda stage: _add_rigid_body(stage, "/robot/other/link_1"), "duplicate body names: ['link_1']"),
        (
            lambda stage: (
                stage.GetPrimAtPath("/robot/joints/joint_1")
                .GetRelationship("physics:body1")
                .SetTargets(["/robot/joints"])
            ),
            "targets non-rigid prim '/robot/joints'",
        ),
        (lambda stage: stage.GetPrimAtPath("/robot/joints/joint_1").GetAttribute("physics:axis").Set(""), "axis token"),
        (
            lambda stage: stage.DefinePrim("/robot/group", "PhysicsCollisionGroup"),
            "collision group left at '/robot/group'",
        ),
        (_scale_capsule_along_its_axis, "has non-uniform scale"),
    ],
)
def test_articulation_errors_lists_each_violation(violation, message):
    """The shared articulation check reports each violated invariant once."""
    build = _build_script()
    assert build._articulation_errors(_articulation_stage(), "base") == []
    errors = build._articulation_errors(_articulation_stage(violation), "base")
    assert len(errors) == 1 and message in errors[0], errors


@pytest.mark.unit
def test_shape_table_of_another_schema_is_refused(tmp_path):
    """A table of another schema version may mean something else by the same keys, so the build stops."""
    build = _build_script()
    path = tmp_path / "collision_shapes.json"
    path.write_text('{"schema_version": "1.0", "robots": {}}')
    assert build.read_shape_table(path)["robots"] == {}
    for text in ('{"schema_version": "2.0", "robots": {}}', '{"robots": {}}'):
        path.write_text(text)
        with pytest.raises(RuntimeError, match="schema_version"):
            build.read_shape_table(path)


@pytest.mark.unit
def test_replaced_colliders_are_removed_and_kept_ones_stay():
    """The shapes of the table take the place of the vendor's colliders, or stand next to them on a kept body."""
    build = _build_script()
    box = {"name": "box_0", "type": "box", "center": [0.1, 0.0, 0.0], "size": [0.2, 0.4, 0.6]}
    capsule = {"name": "capsule_0", "type": "capsule", "center": [0, 0, 0], "axis": "X", "radius": 0.1, "height": 0.3}

    stage = _articulation_stage()
    description, change = build.replace_colliders(stage, {"link_1": [box, capsule], "base": [box]})
    assert change == 2 and "replace the 1 vendor colliders of link_1" in description
    assert not stage.GetPrimAtPath("/robot/link_1/collisions")
    names = {body: [prim.GetName() for prim in prims] for body, prims in _body_colliders(stage).items()}
    assert names == {"base": ["box_0"], "link_1": ["box_0", "capsule_0"]}
    assert build._articulation_errors(stage, "base") == []

    stage = _articulation_stage()
    description, change = build.replace_colliders(stage, {"link_1": [box]}, keep=("link_1",))
    assert change == 1 and "vendor colliders of link_1 stay" in description
    assert stage.GetPrimAtPath("/robot/link_1/collisions/capsule")

    with pytest.raises(RuntimeError, match="'link_2', which is not a rigid body"):
        build.replace_colliders(_articulation_stage(), {"link_2": [box]})


@pytest.mark.unit
@pytest.mark.parametrize(
    ("center_radius", "sphere", "message"),
    [
        (0.06, "Sphere_0", None),
        (0.061, "Sphere_0", "misses the wheel's circle"),  # the roller sits further out
        (0.06, "Sphere_9", r"has the spheres \['Sphere_9'\]"),
    ],
)
def test_roller_radii_must_fit_the_rollers(center_radius, sphere, message):
    """The radii of the table are written only to rollers of the geometry they were computed for."""
    from pxr import Gf

    Usd, UsdGeom, _ = _usd_modules()
    build = _build_script()
    offset = 0.02
    touching = 0.076 - math.sqrt(0.06**2 + 0.5 * offset**2)
    rollers = {"wheel_radius": 0.076, "radii": {"Sphere_0": touching}}
    stage = Usd.Stage.CreateInMemory()
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/robot").GetPrim())
    UsdGeom.Xform.Define(stage, "/robot/wheel_fl_link")
    roller = UsdGeom.Xform.Define(stage, "/robot/wheel_fl_link/Roller_00")
    roller.AddTranslateOp().Set(Gf.Vec3d(center_radius, 0.0, 0.0))
    roller.AddRotateXOp().Set(45.0)
    prim = UsdGeom.Sphere.Define(stage, f"/robot/wheel_fl_link/Roller_00/{sphere}")
    prim.AddTranslateOp().Set(Gf.Vec3d(0.0, offset, 0.0))
    prim.CreateRadiusAttr().Set(0.007)
    if message is None:
        assert build.set_roller_radii(stage, rollers) == 1
        assert prim.GetRadiusAttr().Get() == pytest.approx(touching)
        return
    with pytest.raises(RuntimeError, match=message):
        build.set_roller_radii(stage, rollers)


@pytest.mark.unit
def test_collider_change_must_be_the_expected_one():
    """The build stops when the number of colliders is not the vendor file's plus the change made on purpose."""
    build = _build_script()
    before = {"bodies": 2, "joints": 1, "colliders": 23, "mass": 1.0}
    after = {**before, "colliders": 38}
    assert build._summary_errors(before, after, 0.0, 15) == []
    assert build._summary_errors(before, after, 0.0, 14) == ["colliders changed from 23 to 38, expected 37"]
    assert build._summary_errors(before, {**after, "bodies": 3}, 0.0, 15) == ["bodies changed from 2 to 3, expected 2"]


@pytest.mark.unit
def test_shipped_assets_pass_the_articulation_check(model):
    """Every shipped asset, composed ones included, passes the check their build now runs."""
    _, spec, stage, _ = model
    assert _build_script()._articulation_errors(stage, spec.get("root", "base")) == []


@pytest.mark.unit
def test_model_with_a_builtin_gripper_is_built_without_the_rb_grippers(tmp_path):
    """Model M v1.3: its vendor file comes from its own commit and carries the gripper, so the planar variant
    references the robot asset and the other models' files and labels stay as they were."""
    Usd, _, UsdPhysics = _usd_modules()
    build = _build_script()
    v12, v13 = build.MODELS["m"], build.MODELS["m_v1.3"]
    assert [spec.label for spec in build.MODELS.values()] == ["Model A v1.2", "Model M v1.2", "Model M v1.3"]
    assert v12.vendor_commit == build.MODELS["a"].vendor_commit == build.VENDOR_COMMIT != v13.vendor_commit
    assert v12.builtin_finger_joints == () and len(v13.builtin_finger_joints) == 4
    # a file of another commit has its own place in the cache, also next to a local checkout of the pinned commit
    cached = tmp_path / "cache" / "commits" / v13.vendor_commit / "file.usd"
    cached.parent.mkdir(parents=True)
    cached.write_bytes(b"v1.3")
    pinned = tmp_path / "checkout" / "file.usd"
    pinned.parent.mkdir()
    pinned.write_bytes(b"v1.2")
    sha = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in (cached, pinned)}
    cache, checkout = tmp_path / "cache", tmp_path / "checkout"
    assert build.fetch_vendor_file("file.usd", sha[pinned], cache, checkout) == pinned
    assert build.fetch_vendor_file("file.usd", sha[cached], cache, checkout, v13.vendor_commit) == cached
    assert build.fetch_vendor_file("file.usd", sha[cached], cache, None, v13.vendor_commit) == cached
    # the shipped planar variant: a layer over the robot asset, 22 upper-body joints and the planar chain free
    stage = Usd.Stage.Open(str(RBY1_DIR / "rby1_m_v1.3_planar.usd"))
    assert stage.GetRootLayer().GetCompositionAssetDependencies() == ["./rby1_m_v1.3.usd"]
    free = sorted(
        prim.GetName()
        for prim in stage.Traverse()
        if prim.IsA(UsdPhysics.Joint) and not prim.IsA(UsdPhysics.FixedJoint)
    )
    assert len(free) == 22 + len(PLANAR_JOINTS) and set(PLANAR_JOINTS) <= set(free)
    assert not [name for name in free if name.startswith(("gripper_finger_", "wheel_"))]
    provenance = (RBY1_DIR / "PROVENANCE.md").read_text()
    assert provenance.count("- Vendor commit of this file:") == 1
    assert f"- Vendor commit of this file: `{v13.vendor_commit}`" in provenance


@pytest.mark.unit
@pytest.mark.parametrize("side", ["right", "left"])
def test_v13_hand_meshes_lie_inside_the_hand_capsule(side):
    """Every mesh point of the v1.3 hand is inside the capsule the registry adds on ``link_*_arm_6``, with the
    fingers closed as shipped and moved to the open end of their travel."""
    Usd, UsdGeom, UsdPhysics = _usd_modules()
    from rby1_lab.assets import rby1_models

    capsule = next(c for c in rby1_models.M_V13.extra_capsules if c.link == f"link_{side}_arm_6")
    assert capsule.rpy == (0.0, 0.0, 0.0)
    center, half_length = np.array(capsule.xyz), 0.5 * capsule.length
    stage = Usd.Stage.Open(str(RBY1_DIR / "rby1_m_v1.3.usd"))
    bodies = {prim.GetName(): prim for prim in stage.Traverse() if prim.HasAPI(UsdPhysics.RigidBodyAPI)}
    letter = side[0]
    hand = [f"link_{side}_arm_6", f"ee_{side}", f"ee_finger_{letter}1", f"ee_finger_{letter}2"]
    to_wrist = UsdGeom.Xformable(bodies[hand[0]]).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).GetInverse()
    travel = {}
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.PrismaticJoint) and prim.GetName() in (
            f"gripper_finger_{letter}1",
            f"gripper_finger_{letter}2",
        ):
            joint = UsdPhysics.PrismaticJoint(prim)
            limits = (joint.GetLowerLimitAttr().Get(), joint.GetUpperLimitAttr().Get())
            axis = np.eye(3)["XYZ".index(joint.GetAxisAttr().Get())]
            rotation = np.array(Gf_matrix(joint.GetLocalRot0Attr().Get()))
            # the open end of the travel along the joint axis, in the frame of the gripper body (body 0)
            travel[joint.GetBody1Rel().GetTargets()[0].name] = (rotation @ axis) * max(limits, key=abs)
    assert set(travel) == set(hand[2:])

    def depth(points: np.ndarray) -> float:
        local = points - center
        along = np.clip(local[:, 2], -half_length, half_length)
        local[:, 2] -= along
        return float((capsule.radius - np.linalg.norm(local, axis=1)).min())

    gripper_rotation = np.array(
        (
            UsdGeom.Xformable(bodies[hand[1]]).ComputeLocalToWorldTransform(Usd.TimeCode.Default()) * to_wrist
        ).ExtractRotationMatrix()
    ).T
    total = 0
    for name in hand:
        points = []
        for prim in Usd.PrimRange(bodies[name], Usd.TraverseInstanceProxies()):
            if prim.IsA(UsdGeom.Mesh):
                matrix = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()) * to_wrist
                local = np.array(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=np.float64)
                points.append(local @ np.array(matrix)[:3, :3] + np.array(matrix)[3, :3])
        assert points, name
        points = np.concatenate(points)
        total += len(points)
        assert depth(points.copy()) > 0.005, name
        if name in travel:
            assert depth(points + gripper_rotation @ travel[name]) > 0.005, f"{name} open"
    assert total > 1000


def Gf_matrix(quaternion) -> list[list[float]]:
    """Rotation matrix (column vectors) of a USD quaternion."""
    w, (x, y, z) = quaternion.GetReal(), quaternion.GetImaginary()
    return [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]
