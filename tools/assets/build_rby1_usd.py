# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Build the project-owned RB-Y1 USD assets from the vendor release.

The vendor USD files in ``RainbowRobotics/rby1-sim-isaac`` are fetched at a pinned commit,
checked against a pinned SHA-256 and patched into the assets shipped under
``src/rby1_lab/assets/data/robots/rby1``. The vendor files are never edited in place, so the
assets can be rebuilt after the vendor updates them by bumping the pins below.

Patches applied (see :func:`build_model`):

1. Invalid revolute ``physics:axis`` tokens on the shoulder joints are set to ``X``.
2. The articulation root is moved from the top-level Xform onto the ``base`` rigid body.
3. Model M only: duplicated wheel body/joint names are made unique and the per-wheel
   ``PhysicsCollisionGroup`` prims are replaced by ``PhysicsFilteredPairsAPI`` pairs.
4. Non-uniform scale on capsule and cylinder colliders is baked into their height.
5. Leftover authoring prims and metadata (``/Render``, unreferenced flattened prototypes,
   absolute paths in the layer documentation) are removed.
6. The mass, center of mass and inertia of every body that the reference URDF describes are
   taken from the URDF (:func:`apply_urdf_inertials`); the vendor files carry an older set.
7. Joint ranges wider than what the robot's core enforces are narrowed to it
   (:func:`apply_core_joint_limits`); the narrowed ranges are also written to
   ``urdf/core_joint_limits.json`` for the tools that load the URDF.

The vendor RB gripper files are cleaned the same way (see :func:`build_gripper`) and composed
with each robot into ``rby1_<model>_gripper.usd`` (see :func:`compose_robot_with_grippers`).
In the composed assets the gripper bodies are fixed to the wrists and the fingers are locked,
which is how the robot's own dynamics model treats them.

``rby1_<model>_planar.usd`` (see :func:`compose_planar_base`) hangs the gripper asset from a fixed
root through three driven planar joints (``base_x``, ``base_y``, ``base_yaw``) and locks the wheels.
Tasks that move the base through SE(2) velocity commands, as the robot's mobility command does, drive
those joints instead of simulating the wheels.

The script only needs ``pxr`` and ``numpy`` and runs without Isaac Sim:

.. code-block:: bash

    uv run python tools/assets/build_rby1_usd.py
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import re
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

VENDOR_REPO = "RainbowRobotics/rby1-sim-isaac"
"""GitHub repository that publishes the vendor USD files."""

VENDOR_COMMIT = "2417a2b2c83bc80b3ad605ab14f4d508d90089a9"
"""Pinned vendor commit the assets are built from."""

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "src" / "rby1_lab" / "assets" / "data" / "robots" / "rby1"
DEFAULT_CACHE_DIR = Path.home() / ".cache" / "rby1_lab" / "vendor" / VENDOR_COMMIT

ROOT_LINK_NAME = "base"
"""Name of the rigid body that carries the articulation root after patching."""

SHOULDER_TILT = math.radians(20.0)
EXPECTED_SHOULDER_AXES = {
    "left_arm_0": (0.0, math.cos(SHOULDER_TILT), math.sin(SHOULDER_TILT)),
    "right_arm_0": (0.0, math.cos(SHOULDER_TILT), -math.sin(SHOULDER_TILT)),
}
"""Shoulder joint axes in the parent (``link_torso_5``) frame, from the rby1-sdk URDF v1.2."""

VALID_AXIS_TOKENS = ("X", "Y", "Z")
PROTOTYPE_PREFIX = "Flattened_Prototype"

URDF_REPO = "RainbowRobotics/rby1-sdk"
"""GitHub repository (Apache-2.0) that publishes the reference URDF files."""

URDF_COMMIT = "1ac54c70b6f87668281770295dccab9ad3063614"
"""Pinned rby1-sdk commit the reference URDF files are copied from (dev, measured link masses, 2026-11-27)."""

CORE_URDF_COMMIT = "300a585c297d1bdf8554312c3a1659610a9823f5"
"""rby1-sdk commit the robot's core is built with (v0.10.1). Its URDF ranges are what the robot enforces; where
they are narrower than the reference URDF's, the assets and tools use them until the core moves to a newer
rby1-sdk (the reference URDF widens torso_5, arm_6 and the head without a matching core release)."""

CORE_LIMITS_FILE = "urdf/core_joint_limits.json"
"""Joint ranges of the robot's core that are narrower than the reference URDF copies, relative to the output
directory. Written by :func:`write_core_joint_limits`, read by the tools that load the URDF."""

FRAME_TOLERANCE = (0.5e-3, math.radians(0.05))
"""Largest position [m] and rotation [rad] difference between a USD body frame and its URDF link frame at the zero
pose. The URDF inertials are written into the USD body frames, so the two frames must agree."""


@dataclass(frozen=True)
class ModelSpec:
    """Source and output description of one robot model."""

    key: str
    """Short model key used on the command line."""
    source_file: str
    """File name in the vendor repository's ``assets`` directory."""
    source_sha256: str
    """Expected SHA-256 of the vendor file at :data:`VENDOR_COMMIT`."""
    output_file: str
    """File name of the patched asset."""
    urdf_source: str
    """Path of the matching URDF in the rby1-sdk repository."""
    urdf_sha256: str
    """Expected SHA-256 of the URDF at :data:`URDF_COMMIT`."""
    urdf_output: str
    """File name of the reference URDF copy, relative to the output directory."""
    core_urdf_sha256: str
    """Expected SHA-256 of the URDF at :data:`CORE_URDF_COMMIT`."""
    wheels: tuple[str, ...] = ()
    """Wheel prefixes whose hub/roller prims need unique names (mecanum base only)."""
    wheel_links: tuple[str, ...] = ()
    """Wheel link prims whose colliders are switched off in the planar-base variant."""
    wheel_joints: tuple[str, ...] = ()
    """Name patterns (full match) of the wheel and roller joints locked in the planar-base variant."""


MODELS = {
    "a": ModelSpec(
        key="a",
        source_file="model_v_1_2_a.usd",
        source_sha256="44596dc52c0f897b11ff27aa0f162d9168239c82e5891e16b67c13a80af00962",
        output_file="rby1_a.usd",
        urdf_source="models/rby1a/urdf/model_v1.2.urdf",
        urdf_sha256="de986c29f5614b5ace6cf8da4463afa5de793d588ec206e2cb728c960e46722c",
        urdf_output="urdf/rby1_a_v1.2.urdf",
        core_urdf_sha256="3e0df2e108a26b2c9170bd2f55f577fe8de5d744814b3a492b57a88fc86ba967",
        wheel_links=("wheel_r", "wheel_l"),
        wheel_joints=(r"(left|right)_wheel",),
    ),
    "m": ModelSpec(
        key="m",
        source_file="model_v_1_2_m.usd",
        source_sha256="ab0890c4b0bbe0086c331fe1f8da79c9f3c31dea54b7f0c2c95c756bd65b2b85",
        output_file="rby1_m.usd",
        urdf_source="models/rby1m/urdf/model_v1.2.urdf",
        urdf_sha256="96323144f5bf93681249a959227531d199719c5b021cbacdac666dd6405ac848",
        urdf_output="urdf/rby1_m_v1.2.urdf",
        core_urdf_sha256="2948b03f9e521532f567c77841a0c82f5fa473dc8f5878693db011becbf962d7",
        wheels=("wheel_fl", "wheel_fr", "wheel_rl", "wheel_rr"),
        wheel_links=("wheel_fl_link", "wheel_fr_link", "wheel_rl_link", "wheel_rr_link"),
        wheel_joints=(r"wheel_[fr][lr]", r"wheel_[fr][lr]_roller_[0-9]+_joint"),
    ),
}


@dataclass(frozen=True)
class GripperSpec:
    """Source and mounting description of one RB gripper."""

    side: str
    """Robot side the gripper belongs to."""
    source_file: str
    """Path in the vendor repository's ``assets`` directory."""
    source_sha256: str
    """Expected SHA-256 of the vendor file at :data:`VENDOR_COMMIT`."""
    output_file: str
    """Path of the cleaned gripper asset, relative to the output directory."""
    wrist_link: str
    """Robot link the gripper is mounted on."""
    base_link: str
    """Gripper body that is fixed to the wrist."""
    tool_joint: str
    """Name of the fixed joint between the wrist and the gripper, as in the URDF."""
    finger_joints: tuple[str, ...]
    """Finger joints, locked in the composed robot assets."""


GRIPPERS = {
    "left": GripperSpec(
        side="left",
        source_file="gripper/rb_gripper/rb_gripper_left.usd",
        source_sha256="cf244f81ba5d3609e7477698a22933aa9d9d6d226c0d0bc7c7755162f58479c6",
        output_file="gripper/rb_gripper_left.usd",
        wrist_link="link_left_arm_6",
        base_link="ee_left",
        tool_joint="tool_left",
        finger_joints=("gripper_finger_l1", "gripper_finger_l2"),
    ),
    "right": GripperSpec(
        side="right",
        source_file="gripper/rb_gripper/rb_gripper_right.usd",
        source_sha256="579777b147d340c5a6cc48ed2f54ea87d38618b2c44960b950dc5a4c9dd87e99",
        output_file="gripper/rb_gripper_right.usd",
        wrist_link="link_right_arm_6",
        base_link="ee_right",
        tool_joint="tool_right",
        finger_joints=("gripper_finger_r1", "gripper_finger_r2"),
    ),
}

GRIPPER_MOUNT_OFFSET = (0.0, 0.0, -0.1261)
"""Position of the gripper base in the wrist link frame [m], from the URDF ``tool_*`` joints."""

ACTUATED_FINGER_DRIVE = {"stiffness": 2000.0, "damping": 50.0, "max_force": 40.0}
"""Placeholder linear drive of the actuated fingers [N/m, N*s/m, N]. Isaac Lab actuator configs override it."""

ACTUATED_GRIPPER_COLLIDERS = {
    # body: (collider name, centre, size) in the body frame [m], boxes around the visual meshes
    "base": ("palm", (0.0, 0.0, -0.0365), (0.126, 0.065, 0.073)),
    "finger": ("pad", (0.005, 0.0, -0.0295), (0.016, 0.032, 0.062)),
    "wrist": ("flange", (0.0, 0.0, -0.103), (0.090, 0.096, 0.046)),
    "wrist_housing": ("housing", (0.0125, 0.0085, -0.0245), (0.113, 0.107, 0.113)),
}
"""Box colliders added on the actuated side, in the frame of the body they belong to.

The finger box is in the finger body frame; both fingers share it because the second finger frame is turned
180 deg about z. Its inner face (x = -0.003) is where the closed fingers meet. The wrist box covers the flange of
the wrist link below its joint, the housing box the motor housing of the link before it (``link_*_arm_5``),
whose vendor capsule is disabled on the actuated side: that capsule reaches 0.27 m below the wrist around the
whole gripper and would hit the gear base before a held gear is seated."""


@dataclass
class BuildReport:
    """What was changed while building one asset."""

    model: str
    source_sha256: str
    output_sha256: str = ""
    patches: list[str] = field(default_factory=list)
    output_file: str = ""
    source_file: str = ""


GEAR_LOCKED_JOINTS = (r"torso_[0-5]", r"head_[0-1]", r"left_arm_[0-6]", r"(left|right)_wheel")
"""Revolute joints locked at zero in the right-arm-only asset of the gear task: everything but the right arm."""

PLANAR_ROOT_LINK = "base_root"
"""Fixed root body of the planar-base variants; ``base`` hangs from it through the planar joints."""

PLANAR_DUMMY_BODIES = ("base_dummy_x", "base_dummy_y")
"""Intermediate bodies of the planar chain. They have no geometry and a small mass."""

PLANAR_JOINTS = (
    ("base_x", "prismatic", "X", PLANAR_ROOT_LINK, PLANAR_DUMMY_BODIES[0]),
    ("base_y", "prismatic", "Y", PLANAR_DUMMY_BODIES[0], PLANAR_DUMMY_BODIES[1]),
    ("base_yaw", "revolute", "Z", PLANAR_DUMMY_BODIES[1], ROOT_LINK_NAME),
)
"""Planar joints ``(name, kind, axis, parent body, child body)`` from the fixed root down to ``base``.

The axes are those of the ``base`` frame (x forward, y left, z up), so the joint positions are the SE(2) pose
of the base in the frame where it was spawned and the joint velocities are its world-frame velocity.
"""

PLANAR_DUMMY_MASS = 1.0
"""Mass of the fixed root and the dummy bodies [kg]; small against the 160 kg robot, large enough for the solver."""

PLANAR_DUMMY_INERTIA = 0.05
"""Diagonal inertia of the fixed root and the dummy bodies [kg*m^2]."""

PLANAR_LIMITS = {"prismatic": 10.0, "revolute": math.degrees(100.0)}
"""Joint limits of the planar joints: +-10 m of travel and +-100 rad of yaw [m, deg]; practically unlimited."""

PLANAR_DRIVE = {
    "prismatic": {"stiffness": 0.0, "damping": 1.0e4, "max_force": 3000.0},
    "revolute": {"stiffness": 0.0, "damping": 1.0e4, "max_force": 1500.0},
}
"""Placeholder velocity drives of the planar joints. Isaac Lab actuator configs override them."""


def sha256_of(path: Path) -> str:
    """Return the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_vendor_file(source_file: str, sha256: str, cache_dir: Path, source_dir: Path | None) -> Path:
    """Locate a vendor asset file, downloading it into the cache if needed.

    Args:
        source_file: Path of the file below the vendor repository's ``assets`` directory.
        sha256: Expected SHA-256 of the file at :data:`VENDOR_COMMIT`.
        cache_dir: Directory that caches downloaded vendor files.
        source_dir: Optional local ``assets`` directory of a vendor checkout. When given, no
            download happens.

    Returns:
        Path to a vendor file whose SHA-256 matches the pin.

    Raises:
        RuntimeError: If the file hash differs from the pinned hash.
    """
    if source_dir is not None:
        path = source_dir / source_file
    else:
        path = cache_dir / source_file
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            url = f"https://raw.githubusercontent.com/{VENDOR_REPO}/{VENDOR_COMMIT}/assets/{source_file}"
            print(f"downloading {url}")
            urllib.request.urlretrieve(url, path)
    actual = sha256_of(path)
    if actual != sha256:
        raise RuntimeError(
            f"SHA-256 mismatch for '{path}': expected {sha256}, got {actual}."
            " Update the pins in this script if the vendor asset changed on purpose."
        )
    return path


def fetch_reference_urdf(spec: ModelSpec, output_dir: Path) -> Path:
    """Copy the reference URDF for a model next to the built asset.

    The URDF is the kinematic and inertial reference the USD is validated against. Mesh files
    are not copied, so it is only suitable for kinematics and dynamics libraries.

    Returns:
        Path of the copied URDF.

    Raises:
        RuntimeError: If the downloaded file hash differs from the pinned hash.
    """
    output = output_dir / spec.urdf_output
    if not output.exists() or sha256_of(output) != spec.urdf_sha256:
        output.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://raw.githubusercontent.com/{URDF_REPO}/{URDF_COMMIT}/{spec.urdf_source}"
        print(f"[{spec.key}] downloading {url}")
        urllib.request.urlretrieve(url, output)
    actual = sha256_of(output)
    if actual != spec.urdf_sha256:
        raise RuntimeError(f"SHA-256 mismatch for '{output}': expected {spec.urdf_sha256}, got {actual}.")
    return output


def fetch_core_urdf(spec: ModelSpec, cache_dir: Path) -> Path:
    """Locate the URDF of the robot's core (:data:`CORE_URDF_COMMIT`) in the cache, downloading it if needed.

    Raises:
        RuntimeError: If the file hash differs from the pinned hash.
    """
    path = cache_dir / "core_urdf" / CORE_URDF_COMMIT / spec.urdf_source
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://raw.githubusercontent.com/{URDF_REPO}/{CORE_URDF_COMMIT}/{spec.urdf_source}"
        print(f"[{spec.key}] downloading {url}")
        urllib.request.urlretrieve(url, path)
    actual = sha256_of(path)
    if actual != spec.core_urdf_sha256:
        raise RuntimeError(f"SHA-256 mismatch for '{path}': expected {spec.core_urdf_sha256}, got {actual}.")
    return path


def _urdf_origin(element: ElementTree.Element | None) -> np.ndarray:
    """Homogeneous transform (4, 4) of a URDF ``<origin>`` element (fixed-axis roll, pitch, yaw)."""
    transform = np.eye(4)
    if element is None:
        return transform
    roll, pitch, yaw = (float(v) for v in element.get("rpy", "0 0 0").split())
    cr, sr, cp, sp, cy, sy = (
        math.cos(roll),
        math.sin(roll),
        math.cos(pitch),
        math.sin(pitch),
        math.cos(yaw),
        math.sin(yaw),
    )
    transform[:3, :3] = [
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ]
    transform[:3, 3] = [float(v) for v in element.get("xyz", "0 0 0").split()]
    return transform


def urdf_link_poses(urdf: ElementTree.Element) -> dict[str, np.ndarray]:
    """Pose (4, 4) of every URDF link in the frame of the tree's root link, with all joints at zero."""
    parents = {
        joint.find("child").get("link"): (joint.find("parent").get("link"), _urdf_origin(joint.find("origin")))
        for joint in urdf.findall("joint")
    }
    poses: dict[str, np.ndarray] = {}

    def pose(link: str) -> np.ndarray:
        if link not in poses:
            parent, origin = parents.get(link, (None, None))
            poses[link] = np.eye(4) if parent is None else pose(parent) @ origin
        return poses[link]

    for link in urdf.findall("link"):
        pose(link.get("name"))
    return poses


def urdf_inertials(urdf: ElementTree.Element) -> dict[str, tuple[float, np.ndarray, np.ndarray]]:
    """Mass [kg], inertial frame in the link frame (4, 4) and inertia tensor (3, 3) [kg*m^2] of each URDF link."""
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
            _urdf_origin(inertial.find("origin")),
            tensor,
        )
    return inertials


def usd_body_poses(stage: Usd.Stage, root_body: str) -> dict[str, tuple[Usd.Prim, np.ndarray]]:
    """Rigid bodies by name with their pose (4, 4) in the frame of ``root_body``, as authored."""
    cache = UsdGeom.XformCache()
    # Gf matrices act on row vectors: transpose to the column-vector convention of the URDF helpers
    world = {
        prim.GetName(): (prim, np.array(cache.GetLocalToWorldTransform(prim)).T)
        for prim in stage.Traverse()
        if prim.HasAPI(UsdPhysics.RigidBodyAPI)
    }
    to_root = np.linalg.inv(world[root_body][1])
    return {name: (prim, to_root @ transform) for name, (prim, transform) in world.items()}


def usd_inertia(prim: Usd.Prim) -> tuple[float, np.ndarray, np.ndarray]:
    """Mass [kg], center of mass (3,) [m] and inertia tensor (3, 3) [kg*m^2] authored on a body, in its frame."""
    api = UsdPhysics.MassAPI(prim)
    quat = api.GetPrincipalAxesAttr().Get()
    axes = np.eye(3)
    if quat is not None:
        rotation = Gf.Rotation(Gf.Quatd(quat.GetReal(), Gf.Vec3d(quat.GetImaginary())))
        axes = np.array(Gf.Matrix3d(rotation.GetQuat())).T
    tensor = axes @ np.diag(np.array(api.GetDiagonalInertiaAttr().Get(), dtype=float)) @ axes.T
    return float(api.GetMassAttr().Get()), np.array(api.GetCenterOfMassAttr().Get(), dtype=float), tensor


def urdf_inertia_in_body(
    urdf_pose: np.ndarray, inertial: tuple[float, np.ndarray, np.ndarray], body_pose: np.ndarray
) -> tuple[float, np.ndarray, np.ndarray]:
    """A URDF link's mass, center of mass and inertia tensor expressed in a USD body frame.

    Args:
        urdf_pose: Pose (4, 4) of the URDF link in the root frame.
        inertial: The link's mass, inertial frame in the link frame and tensor (:func:`urdf_inertials`).
        body_pose: Pose (4, 4) of the USD body in the same root frame.
    """
    mass, frame, tensor = inertial
    in_body = np.linalg.inv(body_pose) @ urdf_pose @ frame
    rotation = in_body[:3, :3]
    return mass, in_body[:3, 3], rotation @ tensor @ rotation.T


def apply_urdf_inertials(stage: Usd.Stage, urdf: ElementTree.Element, root_body: str) -> tuple[list[str], float]:
    """Author the URDF's mass, center of mass and inertia on the USD bodies of the same name.

    Bodies the URDF does not describe (the mecanum wheel hubs and rollers of Model M) keep their values. The body
    frames must coincide with the URDF link frames at the zero pose (:data:`FRAME_TOLERANCE`); the vendor files
    are built that way, and a vendor change that breaks it would otherwise move masses silently.

    Args:
        stage: Stage to edit.
        urdf: Parsed reference URDF.
        root_body: Body whose frame is the URDF tree's root frame (``base``, or the gripper's mounting link).

    Returns:
        The bodies whose values changed, and the change of the total mass [kg].

    Raises:
        RuntimeError: If a body frame does not match its link frame.
    """
    link_poses, inertials = urdf_link_poses(urdf), urdf_inertials(urdf)
    to_root = np.linalg.inv(link_poses[root_body])
    changed, mass_change, errors = [], 0.0, []
    for name, (prim, body_pose) in usd_body_poses(stage, root_body).items():
        if name not in inertials:
            continue
        link_pose = to_root @ link_poses[name]
        offset = np.linalg.norm(link_pose[:3, 3] - body_pose[:3, 3])
        angle = math.acos(np.clip((np.trace(link_pose[:3, :3].T @ body_pose[:3, :3]) - 1.0) / 2.0, -1.0, 1.0))
        if offset > FRAME_TOLERANCE[0] or angle > FRAME_TOLERANCE[1]:
            errors.append(f"'{name}' is {offset * 1e3:.2f} mm / {math.degrees(angle):.3f} deg off its URDF link frame")
            continue
        mass, com, tensor = urdf_inertia_in_body(link_pose, inertials[name], body_pose)
        old_mass, old_com, old_tensor = usd_inertia(prim)
        if (
            abs(mass - old_mass) <= 1e-9 * max(mass, 1.0)
            and np.allclose(com, old_com, atol=1e-7)
            and np.allclose(tensor, old_tensor, atol=1e-9)
        ):
            continue
        moments, axes = np.linalg.eigh(tensor)
        if np.linalg.det(axes) < 0.0:  # a rotation, not a reflection
            axes[:, 0] = -axes[:, 0]
        api = UsdPhysics.MassAPI.Apply(prim)
        api.CreateMassAttr().Set(mass)
        api.CreateCenterOfMassAttr().Set(Gf.Vec3f(*com.tolist()))
        api.CreateDiagonalInertiaAttr().Set(Gf.Vec3f(*moments.tolist()))
        api.CreatePrincipalAxesAttr().Set(Gf.Quatf(Gf.Matrix3d(*axes.T.flatten().tolist()).ExtractRotation().GetQuat()))
        # the values as stored (float32) must still be the URDF's
        _, stored_com, stored_tensor = usd_inertia(prim)
        if not np.allclose(stored_com, com, atol=1e-6) or not np.allclose(stored_tensor, tensor, atol=1e-6):
            errors.append(f"'{name}': the authored inertia does not read back as the URDF's")
        changed.append(name)
        mass_change += mass - old_mass
    if errors:
        raise RuntimeError("URDF inertials not applied:\n  - " + "\n  - ".join(errors))
    return sorted(changed), mass_change


def revolute_limits(urdf: ElementTree.Element) -> dict[str, tuple[float, float]]:
    """Lower and upper limit [rad] of every revolute joint of a URDF."""
    return {
        joint.get("name"): (float(joint.find("limit").get("lower")), float(joint.find("limit").get("upper")))
        for joint in urdf.findall("joint")
        if joint.get("type") == "revolute"
    }


def core_joint_limits(urdf: ElementTree.Element, core_urdf: ElementTree.Element) -> dict[str, tuple[float, float]]:
    """Ranges [rad] of the joints where the core's URDF is narrower than the reference URDF: the intersection."""
    reference, core = revolute_limits(urdf), revolute_limits(core_urdf)
    limits = {}
    for name, (lower, upper) in reference.items():
        if name not in core:
            continue
        narrowed = (max(lower, core[name][0]), min(upper, core[name][1]))
        if narrowed != (lower, upper):
            limits[name] = narrowed
    return limits


def apply_core_joint_limits(
    stage: Usd.Stage, urdf: ElementTree.Element, core: dict[str, tuple[float, float]]
) -> list[str]:
    """Narrow USD joint ranges that are wider than the robot allows (reference URDF range within ``core``).

    Ranges are only ever narrowed: the vendor Model A file stops arm_1 and arm_3 at 0 deg where the URDF allows
    1 deg more, and that stays.

    Returns:
        ``"<joint> [lower, upper] deg"`` for each joint that changed.
    """
    allowed = {**revolute_limits(urdf), **core}
    changed = []
    for prim in stage.Traverse():
        if not prim.IsA(UsdPhysics.RevoluteJoint) or prim.GetName() not in allowed:
            continue
        joint = UsdPhysics.RevoluteJoint(prim)
        lower, upper = joint.GetLowerLimitAttr().Get(), joint.GetUpperLimitAttr().Get()
        new_lower = max(lower, math.degrees(allowed[prim.GetName()][0]))
        new_upper = min(upper, math.degrees(allowed[prim.GetName()][1]))
        if new_lower - lower > 1e-4 or upper - new_upper > 1e-4:
            joint.GetLowerLimitAttr().Set(new_lower)
            joint.GetUpperLimitAttr().Set(new_upper)
            changed.append(f"{prim.GetName()} [{new_lower:.1f}, {new_upper:.1f}] deg")
    return changed


def write_core_joint_limits(limits: dict[str, dict[str, tuple[float, float]]], output_dir: Path) -> Path:
    """Write the core's narrower ranges of each reference URDF copy (keyed by its file name) as JSON."""
    output = output_dir / CORE_LIMITS_FILE
    output.parent.mkdir(parents=True, exist_ok=True)
    document = {
        "description": (
            "Joint ranges [rad] the robot's core enforces where they are narrower than the reference URDF next to"
            " this file. Use them with the URDF until the core moves to the reference URDF's rby1-sdk commit."
        ),
        "core_urdf": f"https://github.com/{URDF_REPO}/tree/{CORE_URDF_COMMIT}",
        "reference_urdf": f"https://github.com/{URDF_REPO}/tree/{URDF_COMMIT}",
        "limits": {
            name: {joint: [round(lower, 10), round(upper, 10)] for joint, (lower, upper) in sorted(joints.items())}
            for name, joints in sorted(limits.items())
        },
    }
    output.write_text(json.dumps(document, indent=1) + "\n")
    return output


def fix_revolute_axis_tokens(stage: Usd.Stage) -> list[str]:
    """Replace invalid revolute axis tokens with ``X`` after checking the joint frame.

    The vendor converter rotated the joint frame of the tilted shoulder joints so that its local
    X axis is the rotation axis, but authored an empty ``physics:axis`` token.

    Returns:
        Names of the joints that were fixed.

    Raises:
        RuntimeError: If an invalid token is found on an unexpected joint, or the joint frame's X
            axis does not match the URDF axis.
    """
    fixed = []
    for prim in stage.Traverse():
        if not prim.IsA(UsdPhysics.RevoluteJoint):
            continue
        joint = UsdPhysics.RevoluteJoint(prim)
        if joint.GetAxisAttr().Get() in VALID_AXIS_TOKENS:
            continue
        name = prim.GetName()
        if name not in EXPECTED_SHOULDER_AXES:
            raise RuntimeError(f"Joint '{prim.GetPath()}' has an invalid axis token and no known correction.")
        local_rot = joint.GetLocalRot0Attr().Get()
        rotation = Gf.Rotation(Gf.Quatd(local_rot.GetReal(), Gf.Vec3d(*local_rot.GetImaginary())))
        axis_in_parent = rotation.TransformDir(Gf.Vec3d(1.0, 0.0, 0.0))
        expected = Gf.Vec3d(*EXPECTED_SHOULDER_AXES[name])
        if Gf.Dot(axis_in_parent, expected) < 1.0 - 1e-5:
            raise RuntimeError(
                f"Joint '{name}': local X axis {tuple(axis_in_parent)} does not match the URDF axis {tuple(expected)}."
            )
        joint.GetAxisAttr().Set("X")
        fixed.append(name)
    return fixed


def move_articulation_root(stage: Usd.Stage, root_link_name: str, source: Usd.Prim | None = None) -> str:
    """Move the articulation root API from ``source`` (default: the default prim) onto a rigid-body link.

    With the root on the base link, PhysX uses that link as the articulation root body and Isaac
    Lab can fix the base through ``UsdFileCfg.fix_root_link``. When ``source`` is a referenced prim,
    its root API is removed by a ``delete`` entry in this layer; its ``physxArticulation:*`` attributes
    are copied to the new root and stay on the source, where they are inert without the API.

    Returns:
        Path of the new articulation root prim.
    """
    default_prim = stage.GetDefaultPrim()
    source = default_prim if source is None else source
    link = default_prim.GetChild(root_link_name)
    if not link or not link.HasAPI(UsdPhysics.RigidBodyAPI):
        raise RuntimeError(f"'{default_prim.GetPath()}/{root_link_name}' is not a rigid body.")
    if not source.HasAPI(UsdPhysics.ArticulationRootAPI):
        raise RuntimeError(f"'{source.GetPath()}' does not carry the articulation root API.")

    UsdPhysics.ArticulationRootAPI.Apply(link)
    link.AddAppliedSchema("PhysxArticulationAPI")
    for attr in source.GetAttributes():
        if attr.GetName().startswith("physxArticulation:") and attr.HasAuthoredValue():
            link.CreateAttribute(attr.GetName(), attr.GetTypeName()).Set(attr.Get())
            source.RemoveProperty(attr.GetName())
    source.RemoveAPI(UsdPhysics.ArticulationRootAPI)
    return str(link.GetPath())


def _rename_prim(stage: Usd.Stage, prim: Usd.Prim, new_name: str) -> None:
    """Rename a prim and fix up every relationship that targets it."""
    editor = Usd.NamespaceEditor(stage)
    editor.RenamePrim(prim, new_name)
    if not editor.CanApplyEdits():
        raise RuntimeError(f"Cannot rename '{prim.GetPath()}' to '{new_name}'.")
    editor.ApplyEdits()


def make_wheel_names_unique(stage: Usd.Stage, wheels: tuple[str, ...]) -> int:
    """Give the hub, roller bodies and roller joints of each mecanum wheel unique names.

    The vendor asset names them ``Hub``, ``Roller_NN`` and ``RevoluteJoint`` under every wheel,
    which makes name-based joint and body lookups ambiguous.

    Returns:
        Number of renamed prims.
    """
    default_prim = stage.GetDefaultPrim()
    renamed = 0
    for wheel in wheels:
        wheel_path = default_prim.GetPath().AppendChild(f"{wheel}_link")
        for child_name in [child.GetName() for child in stage.GetPrimAtPath(wheel_path).GetChildren()]:
            if child_name == "Hub":
                new_name = f"{wheel}_hub"
            elif child_name.startswith("Roller_"):
                new_name = f"{wheel}_roller_{child_name.removeprefix('Roller_')}"
            else:
                continue
            _rename_prim(stage, stage.GetPrimAtPath(wheel_path.AppendChild(child_name)), new_name)
            renamed += 1
            joint = stage.GetPrimAtPath(wheel_path.AppendChild(new_name).AppendChild("RevoluteJoint"))
            if joint:
                _rename_prim(stage, joint, f"{new_name}_joint")
                renamed += 1
    return renamed


def replace_wheel_collision_groups(stage: Usd.Stage, wheels: tuple[str, ...]) -> tuple[int, int]:
    """Replace per-wheel collision groups with filtered pairs between rollers of the same wheel.

    Isaac Lab's cloner cannot replicate ``PhysicsCollisionGroup`` prims across environments.
    Hub-roller pairs need no filter because they are connected by a joint.

    Returns:
        Number of removed collision groups and number of filtered body pairs.
    """
    default_prim = stage.GetDefaultPrim()
    removed = 0
    pairs = 0
    for wheel in wheels:
        wheel_prim = default_prim.GetChild(f"{wheel}_link")
        for child in list(wheel_prim.GetChildren()):
            if child.GetTypeName() == "PhysicsCollisionGroup":
                stage.RemovePrim(child.GetPath())
                removed += 1
        rollers = [child for child in wheel_prim.GetChildren() if "_roller_" in child.GetName()]
        for index, roller in enumerate(rollers):
            others = [other.GetPath() for other in rollers[index + 1 :]]
            if not others:
                continue
            filtered = UsdPhysics.FilteredPairsAPI.Apply(roller)
            filtered.CreateFilteredPairsRel().SetTargets(others)
            pairs += len(others)
    return removed, pairs


def _world_scale(prim: Usd.Prim) -> tuple[float, float, float]:
    """Return the accumulated scale of a prim along its local axes."""
    matrix = UsdGeom.XformCache().GetLocalToWorldTransform(prim)
    return tuple(round(matrix.GetRow3(axis).GetLength(), 6) for axis in range(3))


def bake_collider_scale(stage: Usd.Stage) -> list[str]:
    """Bake scale along the axis of capsule and cylinder colliders into their height.

    PhysX cannot represent a capsule that is scaled along its axis only and warns about a
    non-matching collision shape. The vendor asset shortens the wrist capsules this way.

    Returns:
        Paths of the colliders that were changed.

    Raises:
        RuntimeError: If a collider is scaled in a way that cannot be baked into its height.
    """
    baked = []
    for prim in stage.Traverse():
        if prim.GetTypeName() not in ("Capsule", "Cylinder") or not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        scale = _world_scale(prim)
        if max(scale) - min(scale) < 1e-6:
            continue
        axis = "XYZ".index(prim.GetAttribute("axis").Get())
        radial = [value for index, value in enumerate(scale) if index != axis]
        parent = prim.GetParent()
        scale_attr = parent.GetAttribute("xformOp:scale")
        if any(abs(value - 1.0) > 1e-6 for value in radial) or not scale_attr or len(parent.GetChildren()) != 1:
            raise RuntimeError(f"Cannot bake scale {scale} of collider '{prim.GetPath()}' into its height.")
        height_attr = prim.GetAttribute("height")
        height_attr.Set(height_attr.Get() * scale[axis])
        scale_attr.Set(Gf.Vec3d(1.0, 1.0, 1.0))
        baked.append(str(prim.GetPath()))
    return baked


def _internal_reference_roots(layer: Sdf.Layer, start: Sdf.Path) -> set[str]:
    """Collect names of root prims reached through internal arcs below a prim spec."""
    targets: set[str] = set()

    def visit(path: Sdf.Path) -> None:
        spec = layer.GetPrimAtPath(path)
        if spec is None:
            return
        arcs = itertools.chain(
            spec.referenceList.GetAddedOrExplicitItems(),
            spec.payloadList.GetAddedOrExplicitItems(),
        )
        for arc in arcs:
            if not arc.assetPath and arc.primPath:
                targets.add(arc.primPath.GetPrefixes()[0].name)
        for path_list in (spec.inheritPathList, spec.specializesList):
            for target in path_list.GetAddedOrExplicitItems():
                targets.add(target.GetPrefixes()[0].name)
        for child in spec.nameChildren:
            visit(child.path)
        for variant_set in spec.variantSets:
            for variant in variant_set.variants:
                visit(variant.primSpec.path)

    visit(start)
    return targets


def prune_leftovers(stage: Usd.Stage) -> dict[str, int]:
    """Remove authoring leftovers that are not part of the robot.

    Returns:
        Counts of removed prims per category.
    """
    layer = stage.GetRootLayer()
    default_name = layer.defaultPrim
    # transitive closure of the root prims the robot composes from
    keep = {default_name}
    frontier = [default_name]
    while frontier:
        name = frontier.pop()
        for target in _internal_reference_roots(layer, Sdf.Path.absoluteRootPath.AppendChild(name)):
            if target not in keep:
                keep.add(target)
                frontier.append(target)

    removed = {"render": 0, "unreferenced_prototypes": 0}
    for root_spec in list(layer.rootPrims):
        if root_spec.name in keep:
            continue
        if root_spec.name == "Render":
            removed["render"] += 1
        elif root_spec.name.startswith(PROTOTYPE_PREFIX):
            removed["unreferenced_prototypes"] += 1
        else:
            raise RuntimeError(f"Unexpected root prim '/{root_spec.name}'; refusing to drop it silently.")
        del layer.rootPrims[root_spec.name]
    return removed


def write_layer_metadata(stage: Usd.Stage, description: str, source_file: str, source_sha256: str) -> None:
    """Replace vendor authoring metadata with a provenance note."""
    layer = stage.GetRootLayer()
    layer.documentation = (
        f"{description} for Isaac Lab. Built by rby1_lab tools/assets/build_rby1_usd.py"
        f" from {VENDOR_REPO}@{VENDOR_COMMIT} assets/{source_file} (sha256 {source_sha256})."
    )
    layer.customLayerData = {
        "rby1_lab": {
            "vendor_repo": VENDOR_REPO,
            "vendor_commit": VENDOR_COMMIT,
            "vendor_file": source_file,
            "vendor_sha256": source_sha256,
        }
    }


def summarize(stage: Usd.Stage) -> dict[str, float | int]:
    """Return physical quantities that patching must not change."""
    bodies = [prim for prim in stage.Traverse() if prim.HasAPI(UsdPhysics.RigidBodyAPI)]
    joints = [prim for prim in stage.Traverse() if prim.IsA(UsdPhysics.Joint)]
    colliders = [
        prim
        for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies())
        if prim.HasAPI(UsdPhysics.CollisionAPI)
    ]
    return {
        "bodies": len(bodies),
        "joints": len(joints),
        "colliders": len(colliders),
        "mass": round(sum(UsdPhysics.MassAPI(prim).GetMassAttr().Get() or 0.0 for prim in bodies), 6),
    }


def validate(stage: Usd.Stage, before: dict[str, float | int], mass_change: float = 0.0) -> None:
    """Check the invariants the project relies on.

    Args:
        stage: The written asset.
        before: :func:`summarize` of the vendor file.
        mass_change: Change of the total mass made on purpose (:func:`apply_urdf_inertials`) [kg].

    Raises:
        RuntimeError: If any invariant is violated.
    """
    errors = []
    default_prim = stage.GetDefaultPrim()
    roots = [str(prim.GetPath()) for prim in stage.Traverse() if prim.HasAPI(UsdPhysics.ArticulationRootAPI)]
    expected_root = str(default_prim.GetPath().AppendChild(ROOT_LINK_NAME))
    if roots != [expected_root]:
        errors.append(f"articulation roots are {roots}, expected ['{expected_root}']")

    body_names: dict[str, int] = {}
    joint_names: dict[str, int] = {}
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            body_names[prim.GetName()] = body_names.get(prim.GetName(), 0) + 1
        if prim.GetTypeName() == "PhysicsCollisionGroup":
            errors.append(f"collision group left at '{prim.GetPath()}'")
        if not prim.IsA(UsdPhysics.Joint):
            continue
        joint_names[prim.GetName()] = joint_names.get(prim.GetName(), 0) + 1
        joint = UsdPhysics.Joint(prim)
        for rel in (joint.GetBody0Rel(), joint.GetBody1Rel()):
            for target in rel.GetTargets():
                if not stage.GetPrimAtPath(target).HasAPI(UsdPhysics.RigidBodyAPI):
                    errors.append(f"joint '{prim.GetPath()}' targets non-rigid prim '{target}'")
        if (
            prim.IsA(UsdPhysics.RevoluteJoint)
            and UsdPhysics.RevoluteJoint(prim).GetAxisAttr().Get() not in VALID_AXIS_TOKENS
        ):
            errors.append(f"joint '{prim.GetPath()}' has an invalid axis token")
    for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
        if prim.GetTypeName() in ("Capsule", "Cylinder", "Sphere") and prim.HasAPI(UsdPhysics.CollisionAPI):
            scale = _world_scale(prim)
            if max(scale) - min(scale) > 1e-6:
                errors.append(f"collider '{prim.GetPath()}' has non-uniform scale {scale}")
    for kind, names in (("body", body_names), ("joint", joint_names)):
        duplicates = sorted(name for name, count in names.items() if count > 1)
        if duplicates:
            errors.append(f"duplicate {kind} names: {duplicates}")

    errors += _summary_errors(before, summarize(stage), mass_change)
    if errors:
        raise RuntimeError("Asset validation failed:\n  - " + "\n  - ".join(errors))


def _summary_errors(before: dict[str, float | int], after: dict[str, float | int], mass_change: float) -> list[str]:
    """Differences between two :func:`summarize` results other than the expected mass change."""
    errors = [
        f"{key} changed from {before[key]} to {after[key]}"
        for key in before
        if key != "mass" and after[key] != before[key]
    ]
    if abs(after["mass"] - before["mass"] - mass_change) > 1e-5:
        errors.append(
            f"mass changed from {before['mass']} to {after['mass']} kg, expected a change of {mass_change:.6f}"
        )
    return errors


def build_model(
    spec: ModelSpec, source: Path, output_dir: Path, urdf: Path, core_limits: dict[str, tuple[float, float]]
) -> BuildReport:
    """Patch one vendor USD file and export the project asset.

    Args:
        spec: The model to build.
        source: Verified vendor USD file.
        output_dir: Directory the patched asset is written to.
        urdf: Reference URDF whose inertials and ranges the asset takes.
        core_limits: Ranges of the robot's core that are narrower than the URDF's (:func:`core_joint_limits`).

    Returns:
        A report of the applied patches.
    """
    report = BuildReport(
        model=f"Model {spec.key.upper()} v1.2",
        source_sha256=spec.source_sha256,
        output_file=spec.output_file,
        source_file=spec.source_file,
    )
    stage = Usd.Stage.Open(str(source))
    before = summarize(stage)

    fixed = fix_revolute_axis_tokens(stage)
    report.patches.append(f"Set `physics:axis = X` on {len(fixed)} joints: {', '.join(sorted(fixed))}.")

    root_path = move_articulation_root(stage, ROOT_LINK_NAME)
    report.patches.append(f"Moved the articulation root to `{root_path}`.")

    if spec.wheels:
        renamed = make_wheel_names_unique(stage, spec.wheels)
        report.patches.append(
            f"Renamed {renamed} wheel hub/roller prims to unique names (`<wheel>_hub`, `<wheel>_roller_NN`)."
        )
        groups, pairs = replace_wheel_collision_groups(stage, spec.wheels)
        report.patches.append(
            f"Removed {groups} `PhysicsCollisionGroup` prims and filtered {pairs} same-wheel roller pairs instead."
        )

    baked = bake_collider_scale(stage)
    report.patches.append(f"Baked non-uniform scale into the height of {len(baked)} capsule/cylinder colliders.")

    urdf_root = ElementTree.parse(urdf).getroot()
    changed, mass_change = apply_urdf_inertials(stage, urdf_root, ROOT_LINK_NAME)
    report.patches.append(
        f"Took mass, center of mass and inertia of {len(changed)} bodies from the reference URDF"
        f" (total mass {mass_change:+.3f} kg): {', '.join(changed)}."
    )
    narrowed = apply_core_joint_limits(stage, urdf_root, core_limits)
    report.patches.append(
        f"Narrowed {len(narrowed)} joint ranges to what the robot's core allows: {', '.join(narrowed) or 'none'}."
    )

    removed = prune_leftovers(stage)
    report.patches.append(
        f"Removed {removed['render']} `/Render` prim and {removed['unreferenced_prototypes']} unreferenced"
        f" `{PROTOTYPE_PREFIX}_*` prims."
    )
    write_layer_metadata(stage, f"RB-Y1 Model {spec.key.upper()} v1.2", spec.source_file, spec.source_sha256)
    report.patches.append("Replaced the layer documentation and custom layer data with provenance metadata.")

    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / spec.output_file
    stage.GetRootLayer().Export(str(output))

    # validate what was actually written
    validate(Usd.Stage.Open(str(output)), before, mass_change)
    report.output_sha256 = sha256_of(output)
    print(f"[{spec.key}] wrote {output} ({output.stat().st_size / 1e6:.1f} MB) {before}")
    return report


def build_gripper(spec: GripperSpec, source: Path, output_dir: Path, urdf: Path) -> BuildReport:
    """Clean one vendor gripper USD file so it can be composed into a robot.

    The gripper keeps its three bodies, their mass properties and the two finger joints. It is
    re-centered on its base body, so the default prim frame is the mounting frame.

    Args:
        spec: The gripper to build.
        source: Verified vendor USD file.
        output_dir: Directory the cleaned asset is written below.
        urdf: Reference URDF whose gripper link inertials the asset takes.

    Returns:
        A report of the applied patches.

    Raises:
        RuntimeError: If the vendor file does not have the expected structure.
    """
    report = BuildReport(
        model=f"RB gripper ({spec.side})",
        source_sha256=spec.source_sha256,
        output_file=spec.output_file,
        source_file=spec.source_file,
    )
    stage = Usd.Stage.Open(str(source))
    root = stage.GetDefaultPrim()
    before = summarize(stage)

    # a gripper mounted on the robot must not start a second articulation
    if root.HasAPI(UsdPhysics.ArticulationRootAPI):
        root.RemoveAPI(UsdPhysics.ArticulationRootAPI)
        for attr in root.GetAttributes():
            if attr.GetName().startswith("physxArticulation:"):
                root.RemoveProperty(attr.GetName())
        report.patches.append("Removed the nested articulation root from the gripper's default prim.")

    # the vendor authored drive attributes on the second finger without applying the drive schema
    applied = []
    for prim in stage.Traverse():
        has_drive_attrs = prim.GetAttribute("drive:linear:physics:stiffness").HasAuthoredValue()
        if prim.IsA(UsdPhysics.PrismaticJoint) and has_drive_attrs and not prim.HasAPI(UsdPhysics.DriveAPI, "linear"):
            UsdPhysics.DriveAPI.Apply(prim, "linear")
            applied.append(prim.GetName())
    report.patches.append(
        f"Applied the missing `PhysicsDriveAPI:linear` on {len(applied)} joint(s): {', '.join(applied)}."
    )

    # the vendor file places the bodies where a Model M wrist is at the zero pose
    base = root.GetChild(spec.base_link)
    if not base or not base.HasAPI(UsdPhysics.RigidBodyAPI):
        raise RuntimeError(f"'{root.GetPath()}/{spec.base_link}' is not a rigid body.")
    base_transform = UsdGeom.Xformable(base).GetLocalTransformation()
    if not Gf.IsClose(base_transform.ExtractRotationQuat().GetReal(), 1.0, 1e-6):
        raise RuntimeError(f"Gripper base '{base.GetPath()}' is rotated; re-centering assumes it is not.")
    offset = base_transform.ExtractTranslation()
    for body in root.GetChildren():
        if body.HasAPI(UsdPhysics.RigidBodyAPI):
            translate = body.GetAttribute("xformOp:translate")
            translate.Set(translate.Get() - offset)
    report.patches.append(
        f"Re-centered the bodies on `{spec.base_link}` (moved by {tuple(round(-value, 4) for value in offset)} m)."
    )

    changed, mass_change = apply_urdf_inertials(stage, ElementTree.parse(urdf).getroot(), spec.base_link)
    report.patches.append(
        f"Took mass, center of mass and inertia of {len(changed)} bodies from the reference URDF"
        f" (total mass {mass_change:+.3f} kg): {', '.join(changed)}."
    )

    removed = prune_leftovers(stage)
    report.patches.append(
        f"Removed {removed['render']} `/Render` prim and {removed['unreferenced_prototypes']} unreferenced"
        f" `{PROTOTYPE_PREFIX}_*` prims left over from the robot body."
    )
    write_layer_metadata(stage, f"RB gripper ({spec.side})", spec.source_file, spec.source_sha256)
    report.patches.append("Replaced the layer documentation and custom layer data with provenance metadata.")

    output = output_dir / spec.output_file
    output.parent.mkdir(parents=True, exist_ok=True)
    stage.GetRootLayer().Export(str(output))

    written = Usd.Stage.Open(str(output))
    errors = _summary_errors(before, summarize(written), mass_change)
    if [prim for prim in written.Traverse() if prim.HasAPI(UsdPhysics.ArticulationRootAPI)]:
        errors.append("an articulation root is left")
    if errors:
        raise RuntimeError(f"Gripper validation failed for '{output}':\n  - " + "\n  - ".join(errors))
    report.output_sha256 = sha256_of(output)
    print(f"[gripper {spec.side}] wrote {output} ({output.stat().st_size / 1e6:.2f} MB) {before}")
    return report


def _local_frame(joint: UsdPhysics.Joint) -> dict:
    """Return the local joint frames of a joint."""
    return {
        "pos0": joint.GetLocalPos0Attr().Get(),
        "rot0": joint.GetLocalRot0Attr().Get(),
        "pos1": joint.GetLocalPos1Attr().Get(),
        "rot1": joint.GetLocalRot1Attr().Get(),
    }


def _define_fixed_joint(stage: Usd.Stage, path: Sdf.Path, body0: Sdf.Path, body1: Sdf.Path, frame: dict) -> None:
    """Define a fixed joint between two bodies with the given local frames."""
    joint = UsdPhysics.FixedJoint.Define(stage, path)
    joint.CreateBody0Rel().SetTargets([body0])
    joint.CreateBody1Rel().SetTargets([body1])
    joint.CreateLocalPos0Attr().Set(frame["pos0"])
    joint.CreateLocalRot0Attr().Set(frame["rot0"])
    joint.CreateLocalPos1Attr().Set(frame["pos1"])
    joint.CreateLocalRot1Attr().Set(frame["rot1"])


def _add_box_collider(stage: Usd.Stage, body: Sdf.Path, name: str, center, size) -> None:
    """Add a box collider below a rigid body, in the body frame."""
    cube = UsdGeom.Cube.Define(stage, body.AppendChild("collisions_actuated").AppendChild(name))
    cube.CreateSizeAttr().Set(1.0)
    cube.AddTranslateOp().Set(Gf.Vec3d(*center))
    cube.AddScaleOp().Set(Gf.Vec3f(*size))
    cube.CreatePurposeAttr().Set(UsdGeom.Tokens.guide)
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())


def _define_prismatic_finger(stage: Usd.Stage, path: Sdf.Path, body0: Sdf.Path, body1: Sdf.Path, source) -> None:
    """Define a driven prismatic finger joint with the frames, axis and limits of a vendor finger joint."""
    vendor = UsdPhysics.PrismaticJoint(source)
    joint = UsdPhysics.PrismaticJoint.Define(stage, path)
    joint.CreateBody0Rel().SetTargets([body0])
    joint.CreateBody1Rel().SetTargets([body1])
    for key, value in _local_frame(vendor).items():
        getattr(joint, f"CreateLocal{key[:3].capitalize()}{key[3:]}Attr")().Set(value)
    joint.CreateAxisAttr().Set(vendor.GetAxisAttr().Get())
    joint.CreateLowerLimitAttr().Set(vendor.GetLowerLimitAttr().Get())
    joint.CreateUpperLimitAttr().Set(vendor.GetUpperLimitAttr().Get())
    drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "linear")
    drive.CreateTypeAttr().Set("force")
    drive.CreateStiffnessAttr().Set(ACTUATED_FINGER_DRIVE["stiffness"])
    drive.CreateDampingAttr().Set(ACTUATED_FINGER_DRIVE["damping"])
    drive.CreateMaxForceAttr().Set(ACTUATED_FINGER_DRIVE["max_force"])
    drive.CreateTargetPositionAttr().Set(0.0)


def _joint_pattern(patterns: tuple[str, ...]) -> re.Pattern[str]:
    """Return one regular expression that full-matches any of the joint name patterns."""
    return re.compile("|".join(f"(?:{name})" for name in patterns))


def lock_revolute_joints(stage: Usd.Stage, locked_path: Sdf.Path, patterns: tuple[str, ...]) -> list[str]:
    """Deactivate the revolute joints whose names match and replace each by a fixed joint of the same bodies.

    The fixed joint keeps the local frames of the revolute joint, so it holds the two bodies where the
    revolute joint is at zero. Simulating fewer joints is cheaper than holding them with position servos.

    Returns:
        Names of the locked joints.
    """
    pattern = _joint_pattern(patterns)
    locked = []
    for prim in list(stage.Traverse()):
        if not (prim.IsA(UsdPhysics.RevoluteJoint) and pattern.fullmatch(prim.GetName())):
            continue
        joint = UsdPhysics.Joint(prim)
        body0, body1 = joint.GetBody0Rel().GetTargets()[0], joint.GetBody1Rel().GetTargets()[0]
        frame = _local_frame(joint)
        prim.SetActive(False)
        _define_fixed_joint(stage, locked_path.AppendChild(prim.GetName()), body0, body1, frame)
        locked.append(prim.GetName())
    return locked


def _define_dummy_body(stage: Usd.Stage, path: Sdf.Path, transform: Gf.Matrix4d) -> None:
    """Define a small rigid body without geometry at a world pose: a link of the planar base chain."""
    xform = UsdGeom.Xform.Define(stage, path)
    xform.AddTranslateOp().Set(transform.ExtractTranslation())
    xform.AddOrientOp().Set(Gf.Quatf(transform.ExtractRotationQuat()))
    prim = xform.GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(prim)
    mass = UsdPhysics.MassAPI.Apply(prim)
    mass.CreateMassAttr().Set(PLANAR_DUMMY_MASS)
    mass.CreateDiagonalInertiaAttr().Set(Gf.Vec3f(PLANAR_DUMMY_INERTIA))


def _define_planar_joint(stage: Usd.Stage, path: Sdf.Path, body0: Sdf.Path, body1: Sdf.Path, kind: str, axis: str):
    """Define a driven prismatic or revolute joint between two coincident bodies, along ``axis`` of their frame."""
    joint_class = UsdPhysics.PrismaticJoint if kind == "prismatic" else UsdPhysics.RevoluteJoint
    joint = joint_class.Define(stage, path)
    joint.CreateBody0Rel().SetTargets([body0])
    joint.CreateBody1Rel().SetTargets([body1])
    joint.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0))
    joint.CreateLocalRot0Attr().Set(Gf.Quatf(1.0))
    joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0))
    joint.CreateLocalRot1Attr().Set(Gf.Quatf(1.0))
    joint.CreateAxisAttr().Set(axis)
    joint.CreateLowerLimitAttr().Set(-PLANAR_LIMITS[kind])
    joint.CreateUpperLimitAttr().Set(PLANAR_LIMITS[kind])
    drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "linear" if kind == "prismatic" else "angular")
    drive.CreateTypeAttr().Set("force")
    drive.CreateStiffnessAttr().Set(PLANAR_DRIVE[kind]["stiffness"])
    drive.CreateDampingAttr().Set(PLANAR_DRIVE[kind]["damping"])
    drive.CreateMaxForceAttr().Set(PLANAR_DRIVE[kind]["max_force"])
    drive.CreateTargetVelocityAttr().Set(0.0)


def compose_robot_with_grippers(
    spec: ModelSpec,
    output_dir: Path,
    urdf: Path,
    actuated_side: str | None = None,
    locked_joints: tuple[str, ...] | None = None,
) -> BuildReport:
    """Compose a built robot asset with both cleaned grippers.

    The composed file is a thin layer: it references the robot asset, references each gripper body
    directly below the robot's default prim, fixes the gripper base to the wrist with the URDF
    ``tool_*`` joint and locks the fingers at the closed position. Body poses are computed from the
    wrist link pose of the model, not taken from the vendor gripper file.

    With ``actuated_side`` the fingers of that gripper stay prismatic joints with a linear drive, and
    box colliders are added to its palm, its finger pads and the wrist flange
    (:data:`ACTUATED_GRIPPER_COLLIDERS`), so the gripper can grasp. The result is written to
    ``rby1_<model>_gripper_actuated.usd``; the other gripper stays locked and collider-free.

    With ``locked_joints`` the robot's revolute joints whose names match one of the patterns are
    deactivated and replaced by fixed joints with the same bodies and local frames, which hold the
    two bodies where the revolute joint is at zero. The result, ``rby1_<model>_gripper_actuated_right_arm.usd``
    for the gear task, simulates only the joints left free, which is cheaper than holding the others
    with position servos.

    Args:
        spec: The robot model. Its asset and both gripper assets must already be built.
        output_dir: Directory holding the built assets; the composed asset is written there.
        urdf: Reference URDF of the model, used to check the total mass.
        actuated_side: Gripper side whose fingers are actuated, or None to lock both.
        locked_joints: Name patterns (full match) of revolute joints to lock at zero, or None.

    Returns:
        A report describing the composition.

    Raises:
        RuntimeError: If the composed asset violates an invariant.
    """
    suffix = "_gripper_actuated.usd" if actuated_side else "_gripper.usd"
    if locked_joints:
        suffix = suffix.replace(".usd", "_right_arm.usd")
    output_file = spec.output_file.replace(".usd", suffix)
    output = output_dir / output_file
    robot_stage = Usd.Stage.Open(str(output_dir / spec.output_file))
    robot_root = robot_stage.GetDefaultPrim()

    layer = Sdf.Layer.CreateNew(str(output))
    stage = Usd.Stage.Open(layer)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.GetStageUpAxis(robot_stage))
    UsdGeom.SetStageMetersPerUnit(stage, UsdGeom.GetStageMetersPerUnit(robot_stage))
    UsdPhysics.SetStageKilogramsPerUnit(stage, UsdPhysics.GetStageKilogramsPerUnit(robot_stage))
    root = stage.DefinePrim(robot_root.GetPath(), robot_root.GetTypeName())
    root.GetReferences().AddReference(f"./{spec.output_file}")
    stage.SetDefaultPrim(root)
    joints_path = root.GetPath().AppendChild("joints")

    mount = Gf.Matrix4d().SetTranslate(Gf.Vec3d(*GRIPPER_MOUNT_OFFSET))
    report = BuildReport(
        model=f"Model {spec.key.upper()} v1.2 with RB grippers"
        + (f", {actuated_side} gripper actuated" if actuated_side else "")
        + (", only the right arm free" if locked_joints else ""),
        source_sha256="",
        output_file=output_file,
        source_file=f"{spec.output_file} + {', '.join(gripper.output_file for gripper in GRIPPERS.values())}",
    )
    for gripper in GRIPPERS.values():
        gripper_stage = Usd.Stage.Open(str(output_dir / gripper.output_file))
        gripper_root = gripper_stage.GetDefaultPrim()
        wrist = robot_root.GetChild(gripper.wrist_link)
        wrist_transform = UsdGeom.Xformable(wrist).ComputeLocalToWorldTransform(Usd.TimeCode.Default())

        for body in gripper_root.GetChildren():
            if not body.HasAPI(UsdPhysics.RigidBodyAPI):
                continue
            prim = stage.DefinePrim(root.GetPath().AppendChild(body.GetName()), body.GetTypeName())
            prim.GetReferences().AddReference(f"./{gripper.output_file}", body.GetPath())
            # body pose in the gripper file is relative to the mounting frame
            pose = UsdGeom.Xformable(body).GetLocalTransformation() * mount * wrist_transform
            prim.GetAttribute("xformOp:translate").Set(pose.ExtractTranslation())
            prim.GetAttribute("xformOp:orient").Set(pose.ExtractRotationQuat())

        tool_frame = {
            "pos0": Gf.Vec3f(*GRIPPER_MOUNT_OFFSET),
            "rot0": Gf.Quatf(1.0),
            "pos1": Gf.Vec3f(0.0),
            "rot1": Gf.Quatf(1.0),
        }
        _define_fixed_joint(
            stage,
            joints_path.AppendChild(gripper.tool_joint),
            root.GetPath().AppendChild(gripper.wrist_link),
            root.GetPath().AppendChild(gripper.base_link),
            tool_frame,
        )
        actuated = gripper.side == actuated_side
        for name in gripper.finger_joints:
            source = gripper_stage.GetPrimAtPath(gripper_root.GetPath().AppendPath(f"joints/{name}"))
            finger_joint = UsdPhysics.Joint(source)
            body0 = root.GetPath().AppendChild(finger_joint.GetBody0Rel().GetTargets()[0].name)
            body1 = root.GetPath().AppendChild(finger_joint.GetBody1Rel().GetTargets()[0].name)
            if actuated:
                _define_prismatic_finger(stage, joints_path.AppendChild(name), body0, body1, source)
                _add_box_collider(stage, body1, *ACTUATED_GRIPPER_COLLIDERS["finger"])
            else:
                _define_fixed_joint(stage, joints_path.AppendChild(name), body0, body1, _local_frame(finger_joint))
        fingers = ", ".join(f"`{name}`" for name in gripper.finger_joints)
        if actuated:
            housing_link = gripper.wrist_link.replace("_arm_6", "_arm_5")
            disabled = []
            for prim in Usd.PrimRange(stage.GetPrimAtPath(root.GetPath().AppendChild(housing_link))):
                if prim.HasAPI(UsdPhysics.CollisionAPI):
                    UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr().Set(False)
                    disabled.append(prim.GetName())
            if not disabled:
                raise RuntimeError(f"no collider found on '{housing_link}' to replace")
            _add_box_collider(
                stage, root.GetPath().AppendChild(housing_link), *ACTUATED_GRIPPER_COLLIDERS["wrist_housing"]
            )
            _add_box_collider(stage, root.GetPath().AppendChild(gripper.base_link), *ACTUATED_GRIPPER_COLLIDERS["base"])
            _add_box_collider(
                stage, root.GetPath().AppendChild(gripper.wrist_link), *ACTUATED_GRIPPER_COLLIDERS["wrist"]
            )
            report.patches.append(
                f"Referenced `{gripper.output_file}` bodies, fixed `{gripper.base_link}` to `{gripper.wrist_link}`"
                f" with `{gripper.tool_joint}` at {GRIPPER_MOUNT_OFFSET} m, kept {fingers} prismatic with a"
                f" linear drive {ACTUATED_FINGER_DRIVE}, added box colliders to the palm, both finger pads, the"
                f" `{gripper.wrist_link}` flange and the `{housing_link}` housing, and disabled the vendor"
                f" `{housing_link}` capsule that wraps the gripper."
            )
        else:
            report.patches.append(
                f"Referenced `{gripper.output_file}` bodies, fixed `{gripper.base_link}` to `{gripper.wrist_link}`"
                f" with `{gripper.tool_joint}` at {GRIPPER_MOUNT_OFFSET} m and locked {fingers} at the closed"
                " position."
            )
    locked = []
    if locked_joints:
        locked = lock_revolute_joints(stage, root.GetPath().AppendChild("joints_locked"), locked_joints)
        report.patches.append(
            f"Locked {len(locked)} revolute joints at zero with fixed joints of the same bodies and frames: "
            + ", ".join(f"`{name}`" for name in sorted(locked))
            + "."
        )
    layer.documentation = (
        f"RB-Y1 Model {spec.key.upper()} v1.2 with RB grippers"
        + (f" ({actuated_side} fingers actuated, with colliders)" if actuated_side else "")
        + (f", {len(locked)} joints locked at zero" if locked else "")
        + f" for Isaac Lab. Composed by rby1_lab tools/assets/build_rby1_usd.py from {report.source_file}."
    )
    layer.Save()

    # validate what was actually written
    written = Usd.Stage.Open(str(output))
    errors = []
    roots = [str(prim.GetPath()) for prim in written.Traverse() if prim.HasAPI(UsdPhysics.ArticulationRootAPI)]
    expected_root = str(written.GetDefaultPrim().GetPath().AppendChild(ROOT_LINK_NAME))
    if roots != [expected_root]:
        errors.append(f"articulation roots are {roots}, expected ['{expected_root}']")
    names: dict[str, int] = {}
    for prim in written.Traverse():
        if prim.HasAPI(UsdPhysics.RigidBodyAPI) or prim.IsA(UsdPhysics.Joint):
            key = ("joint " if prim.IsA(UsdPhysics.Joint) else "body ") + prim.GetName()
            names[key] = names.get(key, 0) + 1
        if prim.IsA(UsdPhysics.Joint):
            joint = UsdPhysics.Joint(prim)
            for rel in (joint.GetBody0Rel(), joint.GetBody1Rel()):
                for target in rel.GetTargets():
                    if not written.GetPrimAtPath(target).HasAPI(UsdPhysics.RigidBodyAPI):
                        errors.append(f"joint '{prim.GetPath()}' targets non-rigid prim '{target}'")
    duplicates = sorted(name for name, count in names.items() if count > 1)
    if duplicates:
        errors.append(f"duplicate names: {duplicates}")
    prismatic = sorted(prim.GetName() for prim in written.Traverse() if prim.IsA(UsdPhysics.PrismaticJoint))
    expected_prismatic = sorted(GRIPPERS[actuated_side].finger_joints) if actuated_side else []
    if prismatic != expected_prismatic:
        errors.append(f"prismatic joints are {prismatic}, expected {expected_prismatic}")
    if locked_joints:
        pattern = _joint_pattern(locked_joints)
        revolute = [prim.GetName() for prim in written.Traverse() if prim.IsA(UsdPhysics.RevoluteJoint)]
        still_free = [name for name in revolute if pattern.fullmatch(name)]
        if still_free or not locked:
            errors.append(f"joints {still_free} are still revolute, {len(locked)} locked")
    summary = summarize(written)
    # the grippers must add exactly their own mass ...
    gripper_mass = sum(
        summarize(Usd.Stage.Open(str(output_dir / gripper.output_file)))["mass"] for gripper in GRIPPERS.values()
    )
    added_mass = summary["mass"] - summarize(robot_stage)["mass"]
    if abs(added_mass - gripper_mass) > 1e-5:
        errors.append(f"grippers add {added_mass:.6f} kg, expected {gripper_mass:.6f} kg")
    # ... and the total must match the URDF. The vendor Model M wheels (hub plus rollers) are 3 g
    # lighter than the URDF wheel links, hence the tolerance.
    urdf_mass = sum(float(mass.get("value")) for mass in ElementTree.parse(urdf).getroot().iter("mass"))
    if abs(summary["mass"] - urdf_mass) > 0.02:
        errors.append(f"total mass {summary['mass']} kg differs from the URDF total {urdf_mass:.6f} kg")
    if errors:
        raise RuntimeError(f"Composed asset validation failed for '{output}':\n  - " + "\n  - ".join(errors))
    report.output_sha256 = sha256_of(output)
    print(f"[{spec.key}+gripper] wrote {output} ({output.stat().st_size / 1e3:.1f} kB) {summary}")
    return report


def compose_planar_base(spec: ModelSpec, output_dir: Path, urdf: Path) -> BuildReport:
    """Compose the gripper asset into a variant whose base moves on three driven planar joints.

    The composed file is a thin layer that references ``rby1_<model>_gripper.usd`` and

    * locks the wheel (and, on Model M, roller) joints with fixed joints and switches the wheel
      colliders off: nothing rolls, so the wheels must not touch the ground;
    * adds a fixed root body :data:`PLANAR_ROOT_LINK` and two dummy bodies at the pose of ``base``,
      joined by :data:`PLANAR_JOINTS` (x and y prismatic, yaw revolute) with velocity drives;
    * moves the articulation root onto the new root, which Isaac Lab then fixes to the world
      (``fix_root_link``).

    The robot's mobility command is an SE(2) velocity that the controller turns into wheel speeds;
    a task drives the planar joints with that velocity instead of simulating the wheels. The grippers
    stay mounted (and locked) because the robot carries them.

    Args:
        spec: The robot model. Its gripper asset must already be composed.
        output_dir: Directory holding the built assets; the variant is written there.
        urdf: Reference URDF of the model, used to check the total mass.

    Returns:
        A report describing the composition.

    Raises:
        RuntimeError: If the composed asset violates an invariant.
    """
    source_file = spec.output_file.replace(".usd", "_gripper.usd")
    output_file = spec.output_file.replace(".usd", "_planar.usd")
    output = output_dir / output_file
    robot_stage = Usd.Stage.Open(str(output_dir / source_file))
    robot_root = robot_stage.GetDefaultPrim()

    layer = Sdf.Layer.CreateNew(str(output))
    stage = Usd.Stage.Open(layer)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.GetStageUpAxis(robot_stage))
    UsdGeom.SetStageMetersPerUnit(stage, UsdGeom.GetStageMetersPerUnit(robot_stage))
    UsdPhysics.SetStageKilogramsPerUnit(stage, UsdPhysics.GetStageKilogramsPerUnit(robot_stage))
    root = stage.DefinePrim(robot_root.GetPath(), robot_root.GetTypeName())
    root.GetReferences().AddReference(f"./{source_file}")
    stage.SetDefaultPrim(root)
    joints_path = root.GetPath().AppendChild("joints")
    report = BuildReport(
        model=f"Model {spec.key.upper()} v1.2 with RB grippers on a planar base",
        source_sha256="",
        output_file=output_file,
        source_file=source_file,
    )

    # the wheels: locked joints, no colliders
    locked = lock_revolute_joints(stage, root.GetPath().AppendChild("joints_locked"), spec.wheel_joints)
    if not locked:
        raise RuntimeError(f"no revolute joint matches the wheel joint patterns {spec.wheel_joints}")
    disabled = 0
    for link in spec.wheel_links:
        wheel = stage.GetPrimAtPath(root.GetPath().AppendChild(link))
        if not wheel:
            raise RuntimeError(f"wheel link '{link}' not found below '{root.GetPath()}'")
        for prim in Usd.PrimRange(wheel):
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr().Set(False)
                disabled += 1
    report.patches.append(
        f"Locked {len(locked)} wheel and roller joints at zero with fixed joints of the same bodies and frames,"
        f" and disabled {disabled} colliders below {', '.join(f'`{link}`' for link in spec.wheel_links)}."
    )

    # the planar chain: fixed root and dummy bodies at the pose of the base, joined by driven joints
    base = stage.GetPrimAtPath(root.GetPath().AppendChild(ROOT_LINK_NAME))
    base_transform = UsdGeom.Xformable(base).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    for name in (PLANAR_ROOT_LINK, *PLANAR_DUMMY_BODIES):
        _define_dummy_body(stage, root.GetPath().AppendChild(name), base_transform)
    for name, kind, axis, parent, child in PLANAR_JOINTS:
        _define_planar_joint(
            stage,
            joints_path.AppendChild(name),
            root.GetPath().AppendChild(parent),
            root.GetPath().AppendChild(child),
            kind,
            axis,
        )
    root_path = move_articulation_root(stage, PLANAR_ROOT_LINK, source=base)
    chain = " -> ".join([PLANAR_ROOT_LINK, *(f"`{name}` ({kind} {axis})" for name, kind, axis, _, _ in PLANAR_JOINTS)])
    report.patches.append(
        f"Added the bodies `{PLANAR_ROOT_LINK}`, {', '.join(f'`{name}`' for name in PLANAR_DUMMY_BODIES)}"
        f" ({PLANAR_DUMMY_MASS} kg each) at the pose of `{ROOT_LINK_NAME}`, joined by the chain {chain} ->"
        f" `{ROOT_LINK_NAME}` with velocity drives {PLANAR_DRIVE}, and moved the articulation root to `{root_path}`."
    )
    layer.documentation = (
        f"RB-Y1 Model {spec.key.upper()} v1.2 with RB grippers on a planar base (fixed root, joints base_x, base_y,"
        f" base_yaw; wheels locked) for Isaac Lab. Composed by rby1_lab tools/assets/build_rby1_usd.py from"
        f" {source_file}."
    )
    layer.Save()

    # validate what was actually written
    written = Usd.Stage.Open(str(output))
    errors = []
    roots = [str(prim.GetPath()) for prim in written.Traverse() if prim.HasAPI(UsdPhysics.ArticulationRootAPI)]
    expected_root = str(written.GetDefaultPrim().GetPath().AppendChild(PLANAR_ROOT_LINK))
    if roots != [expected_root]:
        errors.append(f"articulation roots are {roots}, expected ['{expected_root}']")
    names: dict[str, int] = {}
    bodies = 0
    for prim in written.Traverse():
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            bodies += 1
        if prim.HasAPI(UsdPhysics.RigidBodyAPI) or prim.IsA(UsdPhysics.Joint):
            key = ("joint " if prim.IsA(UsdPhysics.Joint) else "body ") + prim.GetName()
            names[key] = names.get(key, 0) + 1
        if prim.IsA(UsdPhysics.Joint):
            joint = UsdPhysics.Joint(prim)
            for rel in (joint.GetBody0Rel(), joint.GetBody1Rel()):
                for target in rel.GetTargets():
                    if not written.GetPrimAtPath(target).HasAPI(UsdPhysics.RigidBodyAPI):
                        errors.append(f"joint '{prim.GetPath()}' targets non-rigid prim '{target}'")
    duplicates = sorted(name for name, count in names.items() if count > 1)
    if duplicates:
        errors.append(f"duplicate names: {duplicates}")
    free = sorted(
        prim.GetName()
        for prim in written.Traverse()
        if prim.IsA(UsdPhysics.Joint) and not prim.IsA(UsdPhysics.FixedJoint)
    )
    planar_names = [name for name, _, _, _, _ in PLANAR_JOINTS]
    if any(name not in free for name in planar_names):
        errors.append(f"planar joints {planar_names} are not all free joints: {free}")
    wheel_pattern = _joint_pattern(spec.wheel_joints)
    still_free = [name for name in free if wheel_pattern.fullmatch(name)]
    if still_free:
        errors.append(f"wheel joints {still_free} are still free")
    expected_free = 22 + len(PLANAR_JOINTS)  # torso 6, arms 14, head 2 and the planar joints
    if len(free) != expected_free:
        errors.append(f"{len(free)} free joints, expected {expected_free}: {free}")
    robot_bodies = sum(1 for prim in robot_stage.Traverse() if prim.HasAPI(UsdPhysics.RigidBodyAPI))
    if bodies != robot_bodies + 1 + len(PLANAR_DUMMY_BODIES):
        errors.append(f"{bodies} rigid bodies, expected {robot_bodies + 1 + len(PLANAR_DUMMY_BODIES)}")
    summary = summarize(written)
    added_mass = summary["mass"] - summarize(robot_stage)["mass"]
    expected_mass = (1 + len(PLANAR_DUMMY_BODIES)) * PLANAR_DUMMY_MASS
    if abs(added_mass - expected_mass) > 1e-5:
        errors.append(f"the planar chain adds {added_mass:.6f} kg, expected {expected_mass:.6f} kg")
    urdf_mass = sum(float(mass.get("value")) for mass in ElementTree.parse(urdf).getroot().iter("mass"))
    if abs(summary["mass"] - expected_mass - urdf_mass) > 0.02:
        errors.append(f"total mass {summary['mass']} kg minus the chain differs from the URDF total {urdf_mass:.6f} kg")
    if errors:
        raise RuntimeError(f"Composed asset validation failed for '{output}':\n  - " + "\n  - ".join(errors))
    report.output_sha256 = sha256_of(output)
    print(f"[{spec.key}+planar] wrote {output} ({output.stat().st_size / 1e3:.1f} kB) {summary}")
    return report


def write_provenance(reports: list[BuildReport], output_dir: Path) -> None:
    """Write the provenance record next to the built assets."""
    lines = [
        "# RB-Y1 asset provenance",
        "",
        "These files are generated by `tools/assets/build_rby1_usd.py`. Do not edit them by hand;",
        "change the script and rebuild instead.",
        "",
        f"- Vendor repository: https://github.com/{VENDOR_REPO}",
        f"- Vendor commit: `{VENDOR_COMMIT}`",
        "- The vendor repository carries no license file. The USD geometry and physical properties",
        "  are Rainbow Robotics' work; only the patches listed below were added by this project.",
        f"- Reference URDF files under `urdf/` are unmodified copies from https://github.com/{URDF_REPO}",
        f"  (Apache-2.0) at commit `{URDF_COMMIT}`. Mesh files are not included. The USD bodies carry their",
        "  masses, centers of mass and inertias.",
        f"- `{CORE_LIMITS_FILE}` lists the joint ranges the robot's core (rby1-sdk `{CORE_URDF_COMMIT}`)",
        "  enforces where they are narrower than the reference URDF's; the USD joints use them as well.",
        "- `rby1_<model>_gripper.usd` and `rby1_<model>_planar.usd` reference the robot and gripper files",
        "  next to them; keep the directory layout intact when copying the assets.",
        "",
    ]
    for report in reports:
        lines += [f"## `{report.output_file}` ({report.model})", ""]
        if report.source_sha256:
            lines.append(f"- Source: `assets/{report.source_file}`, sha256 `{report.source_sha256}`")
        else:
            lines.append(f"- Composed from: {report.source_file}")
        lines += [
            f"- Output sha256: `{report.output_sha256}`",
            "- Patches:",
            *[f"  - {patch}" for patch in report.patches],
            "",
        ]
    lines += ["## Reference URDF files", ""]
    for spec in MODELS.values():
        lines.append(f"- `{spec.urdf_output}` from `{spec.urdf_source}`, sha256 `{spec.urdf_sha256}`")
    lines.append("")
    (output_dir / "PROVENANCE.md").write_text("\n".join(lines))


def main() -> None:
    """Build the requested models."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", nargs="+", choices=sorted(MODELS), default=sorted(MODELS), help="Models to build.")
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Directory for the built assets.")
    parser.add_argument("--cache_dir", type=Path, default=DEFAULT_CACHE_DIR, help="Download cache for vendor files.")
    parser.add_argument(
        "--source_dir",
        type=Path,
        default=None,
        help="Local 'assets' directory of a vendor checkout at the pinned commit. Skips the download.",
    )
    parser.add_argument(
        "--planar_only",
        action="store_true",
        help="Only compose the planar-base variants from assets built earlier. PROVENANCE.md is not rewritten.",
    )
    args = parser.parse_args()

    if args.planar_only:
        for key in args.models:
            spec = MODELS[key]
            compose_planar_base(spec, args.output_dir, fetch_reference_urdf(spec, args.output_dir))
        print("PROVENANCE.md not rewritten: run a full build to record the planar variants.")
        return

    reports = []
    urdfs = {key: fetch_reference_urdf(MODELS[key], args.output_dir) for key in MODELS}
    core_limits = {
        MODELS[key].urdf_output.rsplit("/", 1)[-1]: core_joint_limits(
            ElementTree.parse(urdfs[key]).getroot(),
            ElementTree.parse(fetch_core_urdf(MODELS[key], args.cache_dir)).getroot(),
        )
        for key in MODELS
    }
    for key in args.models:
        spec = MODELS[key]
        source = fetch_vendor_file(spec.source_file, spec.source_sha256, args.cache_dir, args.source_dir)
        reports.append(
            build_model(spec, source, args.output_dir, urdfs[key], core_limits[spec.urdf_output.rsplit("/", 1)[-1]])
        )
    # the grippers are shared by both models; their links are the same in both URDFs
    gripper_links = [
        {name: urdf_inertials(ElementTree.parse(urdfs[key]).getroot())[name] for name in ("ee_right", "ee_left")}
        for key in MODELS
    ]
    if any(
        not np.allclose(gripper_links[0][name][2], other[name][2]) or gripper_links[0][name][0] != other[name][0]
        for other in gripper_links[1:]
        for name in gripper_links[0]
    ):
        raise RuntimeError(
            "The gripper links differ between the reference URDFs; the shared gripper files cannot follow both."
        )
    for gripper in GRIPPERS.values():
        source = fetch_vendor_file(gripper.source_file, gripper.source_sha256, args.cache_dir, args.source_dir)
        reports.append(build_gripper(gripper, source, args.output_dir, urdfs["m"]))
    write_core_joint_limits(core_limits, args.output_dir)
    for key in args.models:
        spec = MODELS[key]
        urdf = urdfs[key]
        reports.append(compose_robot_with_grippers(spec, args.output_dir, urdf))
        reports.append(compose_robot_with_grippers(spec, args.output_dir, urdf, actuated_side="right"))
        if key == "a":
            reports.append(
                compose_robot_with_grippers(
                    spec, args.output_dir, urdf, actuated_side="right", locked_joints=GEAR_LOCKED_JOINTS
                )
            )
        reports.append(compose_planar_base(spec, args.output_dir, urdf))
    if sorted(args.models) == sorted(MODELS):
        write_provenance(reports, args.output_dir)
    else:
        print("PROVENANCE.md not rewritten because only a subset of the models was built.")


if __name__ == "__main__":
    main()
