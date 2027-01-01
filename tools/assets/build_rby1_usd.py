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

1. The colliders of the links are replaced by shapes that fit their meshes, and the rollers of the mecanum wheels get
   the radii with which a wheel rolls on one radius (:func:`apply_collision_shapes`). Both come from the table of the
   simulator's own assets (:data:`COLLISION_SHAPES_FILE`), so that a robot collides the same way in both. A copy of it
   is shipped next to the assets (:data:`COLLISION_SHAPES_COPY`).
2. Invalid revolute ``physics:axis`` tokens on the shoulder joints are set to ``X``.
3. The articulation root is moved from the top-level Xform onto the ``base`` rigid body.
4. Model M only: duplicated wheel body/joint names are made unique and the per-wheel
   ``PhysicsCollisionGroup`` prims are replaced by ``PhysicsFilteredPairsAPI`` pairs.
5. Non-uniform scale on capsule and cylinder colliders is baked into their height. The pinned files have it on the
   wrist capsules only, which patch 1 removes.
6. Leftover authoring prims and metadata (``/Render``, unreferenced flattened prototypes,
   absolute paths in the layer documentation) are removed.
7. The mass, center of mass and inertia of every body that the reference URDF describes are
   taken from the URDF (:func:`apply_urdf_inertials`); the vendor files carry an older set.
8. Joint ranges are set to what the robot allows, the reference URDF range within the core's
   (:func:`apply_core_joint_limits`). The core's narrower ranges are also written to
   ``urdf/core_joint_limits.json`` for the tools that load the URDF.
9. Joint speed limits are set to the reference URDF's (:func:`apply_urdf_velocity_limits`); the vendor Model A file
   has 360 deg/s on left_arm_6 and right_arm_6 and 1000 deg/s on the wheels.

The vendor RB gripper files, which have no colliders, are cleaned the same way and get the table's gripper
shapes (see :func:`build_gripper`). They are composed with each robot into ``rby1_<model>_gripper.usd``
(see :func:`compose_robot_with_grippers`). In the composed assets the gripper bodies are fixed to the
wrists and the fingers are locked, which is how the robot's own dynamics model treats them.

``rby1_<model>_planar.usd`` (see :func:`compose_planar_base`) hangs the gripper asset from a fixed
root through three driven planar joints (``base_x``, ``base_y``, ``base_yaw``) and locks the wheels.
Tasks that move the base through SE(2) velocity commands, as the robot's mobility command does, drive
those joints instead of simulating the wheels.

Model M v1.3 carries its gripper in the robot file, which the vendor added at a later commit than the v1.2 files
(:attr:`ModelSpec.vendor_commit`): its robot asset ``rby1_m_v1.3.usd`` is patched like the others, no RB gripper is
composed onto it, and ``rby1_m_v1.3_planar.usd`` references the robot asset itself with the built-in fingers locked.

The script only needs ``pxr`` and ``numpy`` and runs without starting Isaac Sim. ``--check`` rebuilds every model
into a temporary directory and compares it with the shipped files without writing below ``--output_dir``; it exits
with 1 when a file differs, is missing or was not built:

.. code-block:: bash

    uv run --extra isaacsim python tools/assets/build_rby1_usd.py [--check]

``.venv/bin/python tools/assets/build_rby1_usd.py`` is equivalent and does not re-sync the environment (``uv run``
without ``--extra isaacsim`` removes Isaac Sim).
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import re
import shutil
import tempfile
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

COLLISION_SHAPES_FILE = "robots/collision_shapes.json"
"""Collision shape table below the vendor repository's ``assets`` directory: the single source of the collision shapes
of this project's assets and of the simulator's. Its format and meaning are documented there, in
``tools/collision_shapes.py`` and ``tools/build_collision_layer.py``."""

COLLISION_SHAPES_COMMIT = "337dd67d37e8ca6582962300321ef0d31519ef4e"
"""Pinned vendor commit of the shape table. It is newer than the commits of the USD files; the table fits them because
the body frames and the meshes did not change in between."""

COLLISION_SHAPES_SHA256 = "692555e680d2c9daaffc21dfa0200d5bd7e708f579137a34e11a97db16aab20e"
"""Expected SHA-256 of the shape table at :data:`COLLISION_SHAPES_COMMIT`."""

COLLISION_SHAPES_COPY = "collision_shapes.json"
"""Unmodified copy of the shape table, relative to the output directory. The tests compare the assets with it, so they
need neither the network nor an earlier build. The build itself reads the file of the pinned commit."""

COLLISION_SHAPES_SCHEMA = "1.0"
"""``schema_version`` of the shape table this script reads."""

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

VENDOR_COLLIDERS_SCOPE = "collisions"
"""Scope below a body that holds the colliders of a vendor file."""

COLLISION_SHAPES_SCOPE = "collision_shapes"
"""Scope below a body that holds its shapes of the shape table, named as in the simulator's assets."""

ROLLER_TOLERANCE = 1e-6
"""Largest distance [m] between the circle of a mecanum wheel and the outermost point of a roller sphere. The shape
table rounds the radii to 1e-6 m."""

URDF_REPO = "RainbowRobotics/rby1-sdk"
"""GitHub repository (Apache-2.0) that publishes the reference URDF files."""

URDF_COMMIT = "1ac54c70b6f87668281770295dccab9ad3063614"
"""Pinned rby1-sdk commit the reference URDF files are copied from (dev, measured link masses, 2026-11-27)."""

CORE_URDF_COMMIT = "dc2b2c35cfc41f9dc0a2793540e94ec25566e8a1"
"""rby1-sdk commit the robot's core is built with (v0.10.2, pinned by core v0.12.0). Its URDF ranges are what the
robot enforces; where they are narrower than the reference URDF's, the assets and tools use them. At this commit the
two URDFs are the same file, so nothing is narrowed; a robot on a core before v0.12.0 still enforces the narrower
torso_5, arm_6 and head ranges of rby1-sdk 300a585."""

CORE_LIMITS_FILE = "urdf/core_joint_limits.json"
"""Joint ranges of the robot's core that are narrower than the reference URDF copies, relative to the output
directory. Written by :func:`write_core_joint_limits`, read by the tools that load the URDF."""

FRAME_TOLERANCE = (0.5e-3, math.radians(0.05))
"""Largest position [m] and rotation [rad] difference between a USD body frame and its URDF link frame at the zero
pose. The URDF inertials are written into the USD body frames, so the two frames must agree."""

INERTIA_TOLERANCE = 1e-5
"""Largest error of an authored inertia tensor as read back, relative to the body's largest principal moment.

float32 storage gives about 1.4e-7. The bound is relative because the moments span four decades: an absolute
1e-6 kg*m^2 would accept a 39 % error on the smallest finger moment, 2.5e-6 kg*m^2."""

TRIANGLE_INEQUALITY_SLACK = 1e-3
"""Relative slack of the triangle inequality between principal moments (smallest two >= largest): URDF values
rounded to a few digits may miss it slightly. The smallest margin in the reference URDFs is 3.3 % (``ee_finger_*``)."""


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
    shape_table_key: str
    """Key of the model in the ``robots`` of the shape table."""
    wheels: tuple[str, ...] = ()
    """Wheel prefixes whose hub/roller prims need unique names (mecanum base only)."""
    wheel_links: tuple[str, ...] = ()
    """Wheel link prims whose colliders are switched off in the planar-base variant."""
    wheel_joints: tuple[str, ...] = ()
    """Name patterns (full match) of the wheel and roller joints locked in the planar-base variant."""
    keep_vendor_limits: tuple[str, ...] = ()
    """Joints whose vendor range stays where it is narrower than the robot allows (:func:`apply_core_joint_limits`)."""
    version: str = "v1.2"
    """Hardware version of the model, for the descriptions of its assets."""
    vendor_commit: str = VENDOR_COMMIT
    """Vendor commit of :attr:`source_file`. A model the vendor added later has its own, so that the files of the
    other models stay the ones their assets were built from."""
    builtin_finger_joints: tuple[str, ...] = ()
    """Finger joints of a gripper built into the robot file, locked in the planar-base variant. A model that names
    them gets no RB gripper composed onto it."""

    @property
    def label(self) -> str:
        """Name of the model in the asset descriptions, e.g. ``Model M v1.2``."""
        return f"Model {self.key.split('_', 1)[0].upper()} {self.version}"


MODELS = {
    "a": ModelSpec(
        key="a",
        source_file="model_v_1_2_a.usd",
        source_sha256="44596dc52c0f897b11ff27aa0f162d9168239c82e5891e16b67c13a80af00962",
        output_file="rby1_a.usd",
        urdf_source="models/rby1a/urdf/model_v1.2.urdf",
        urdf_sha256="de986c29f5614b5ace6cf8da4463afa5de793d588ec206e2cb728c960e46722c",
        urdf_output="urdf/rby1_a_v1.2.urdf",
        core_urdf_sha256="de986c29f5614b5ace6cf8da4463afa5de793d588ec206e2cb728c960e46722c",
        shape_table_key="a_1.2",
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
        core_urdf_sha256="96323144f5bf93681249a959227531d199719c5b021cbacdac666dd6405ac848",
        shape_table_key="m_1.2",
        wheels=("wheel_fl", "wheel_fr", "wheel_rl", "wheel_rr"),
        wheel_links=("wheel_fl_link", "wheel_fr_link", "wheel_rl_link", "wheel_rr_link"),
        wheel_joints=(r"wheel_[fr][lr]", r"wheel_[fr][lr]_roller_[0-9]+_joint"),
    ),
    "m_v1.3": ModelSpec(
        key="m_v1.3",
        source_file="model_v_1_3_m.usd",
        source_sha256="226f5966da4123e73ea5d5a5f4b317e280427a5ea7bdd513100d2cbbc247f9c9",
        output_file="rby1_m_v1.3.usd",
        urdf_source="models/rby1m/urdf/model_v1.3.urdf",
        urdf_sha256="dd86e3548ef4e2e2c57d86f67a3189b69bcef01ce8aa0eab275f9058e4954636",
        urdf_output="urdf/rby1_m_v1.3.urdf",
        core_urdf_sha256="dd86e3548ef4e2e2c57d86f67a3189b69bcef01ce8aa0eab275f9058e4954636",
        shape_table_key="m_1.3",
        wheels=("wheel_fl", "wheel_fr", "wheel_rl", "wheel_rr"),
        wheel_links=("wheel_fl_link", "wheel_fr_link", "wheel_rl_link", "wheel_rr_link"),
        wheel_joints=(r"wheel_[fr][lr]", r"wheel_[fr][lr]_roller_[0-9]+_joint"),
        version="v1.3",
        vendor_commit="4bb8828370bf3be8ef714099dd6f1acecaef0c21",
        builtin_finger_joints=("gripper_finger_l1", "gripper_finger_l2", "gripper_finger_r1", "gripper_finger_r2"),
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

GRIPPER_SHAPE_TABLE_KEY = "rb_gripper"
"""Key of the RB gripper in the ``grippers`` of the shape table."""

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
"""Box colliders of the actuated side, in the frame of the body they belong to. They are all its colliders from
``link_*_arm_5`` to the fingertips: the shapes of the shape table are switched off on these bodies, because the policies
of the gear task were trained with the contacts of these boxes.

The finger box is in the finger body frame; both fingers share it because the second finger frame is turned
180 deg about z. Its inner face (x = -0.003) is where the closed fingers meet. The wrist box covers the flange of
the wrist link below its joint, the housing box the motor housing of the link before it (``link_*_arm_5``)."""


@dataclass
class BuildReport:
    """What was changed while building one asset."""

    model: str
    source_sha256: str
    output_sha256: str = ""
    patches: list[str] = field(default_factory=list)
    output_file: str = ""
    source_file: str = ""
    source_commit: str = VENDOR_COMMIT
    """Vendor commit of the source file (:attr:`ModelSpec.vendor_commit`)."""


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
"""Mass of the fixed root and the dummy bodies [kg]; small against the 130-173 kg robot, large enough for the solver."""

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


def vendor_cache_path(source_file: str, cache_dir: Path, commit: str = VENDOR_COMMIT) -> Path:
    """Where a vendor asset file is cached: the files of another commit than :data:`VENDOR_COMMIT` have their own
    directory."""
    return (cache_dir if commit == VENDOR_COMMIT else cache_dir / "commits" / commit) / source_file


def fetch_vendor_file(
    source_file: str, sha256: str, cache_dir: Path, source_dir: Path | None, commit: str = VENDOR_COMMIT
) -> Path:
    """Locate a vendor asset file, downloading it into the cache if needed.

    Args:
        source_file: Path of the file below the vendor repository's ``assets`` directory.
        sha256: Expected SHA-256 of the file at ``commit``.
        cache_dir: Directory that caches downloaded vendor files (:func:`vendor_cache_path`).
        source_dir: Optional local ``assets`` directory of a vendor checkout at :data:`VENDOR_COMMIT`. When given,
            its files are not downloaded; a file of another commit is taken from the cache or downloaded as without
            it, because that checkout does not hold it.
        commit: Vendor commit the file is taken from.

    Returns:
        Path to a vendor file whose SHA-256 matches the pin.

    Raises:
        RuntimeError: If the file hash differs from the pinned hash.
    """
    if source_dir is not None and commit == VENDOR_COMMIT:
        path = source_dir / source_file
    else:
        path = vendor_cache_path(source_file, cache_dir, commit)
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            url = f"https://raw.githubusercontent.com/{VENDOR_REPO}/{commit}/assets/{source_file}"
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


def inertia_errors(
    name: str, expected: tuple[float, np.ndarray, np.ndarray], stored: tuple[float, np.ndarray, np.ndarray]
) -> list[str]:
    """Differences between the mass properties a body should carry and the ones it carries.

    Args:
        name: Body name used in the messages.
        expected: Mass [kg], center of mass (3,) [m] and inertia tensor (3, 3) [kg*m^2] in the body frame.
        stored: The same, as read from the stage (:func:`usd_inertia`).

    Returns:
        One message per quantity outside its tolerance: mass relative 1e-6, center of mass 1e-6 m, tensor
        :data:`INERTIA_TOLERANCE` of the largest principal moment.
    """
    (mass, com, tensor), (stored_mass, stored_com, stored_tensor) = expected, stored
    errors = []
    # written as "not <=" so that a NaN fails
    if not abs(stored_mass - mass) <= 1e-6 * abs(mass):
        errors.append(f"'{name}': the mass reads back as {stored_mass} kg, expected {mass} kg")
    com_error = float(np.max(np.abs(np.asarray(stored_com, dtype=float) - com)))
    if not com_error <= 1e-6:
        errors.append(f"'{name}': the center of mass reads back {com_error:.3g} m off")
    largest = float(np.max(np.linalg.eigvalsh(tensor)))
    tensor_error = float(np.max(np.abs(np.asarray(stored_tensor, dtype=float) - tensor)))
    if not tensor_error <= INERTIA_TOLERANCE * largest:
        errors.append(
            f"'{name}': the inertia tensor reads back {tensor_error:.3g} kg*m^2 off, more than {INERTIA_TOLERANCE:g}"
            f" of its largest principal moment {largest:.3g} kg*m^2"
        )
    return errors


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
        RuntimeError: If a body frame does not match its link frame, a URDF inertial is not physical (mass or a
            principal moment not positive, or the moments violate the triangle inequality) or the authored values
            do not read back as the URDF's (:func:`inertia_errors`).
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
        smallest, middle, largest = np.linalg.eigvalsh(tensor)
        if not (mass > 0.0 and smallest > 0.0 and smallest + middle >= largest * (1.0 - TRIANGLE_INEQUALITY_SLACK)):
            errors.append(
                f"'{name}': the URDF inertial is not physical (mass {mass} kg, principal moments"
                f" {smallest:.4g}, {middle:.4g}, {largest:.4g} kg*m^2)"
            )
            continue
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
        errors += inertia_errors(name, (mass, com, tensor), usd_inertia(prim))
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
    stage: Usd.Stage,
    urdf: ElementTree.Element,
    core: dict[str, tuple[float, float]],
    keep_narrower: tuple[str, ...] = (),
) -> tuple[list[str], list[str]]:
    """Set the USD joint ranges to what the robot allows: the reference URDF range within ``core``.

    A side wider than allowed is narrowed. A side narrower than allowed is widened, so that the assets follow the
    core when it moves to the reference URDF, except on the joints in ``keep_narrower``. Sides within 1e-4 deg of
    the allowed value are left as authored. The function of the same name in ``rby1_lab.assets.core_joint_limits``,
    which the tools apply to the URDF's Pinocchio model, only narrows.

    Args:
        stage: Stage to edit.
        urdf: Parsed reference URDF.
        core: Ranges [rad] of the robot's core that are narrower than the URDF's (:func:`core_joint_limits`).
        keep_narrower: Joints whose vendor range stays where it is narrower than allowed.

    Returns:
        ``"<joint> [lower, upper] deg"`` for each joint that was narrowed, and for each joint that was widened.

    Raises:
        RuntimeError: If an allowed joint is not a revolute joint of the stage, or a range would be empty.
    """
    allowed = {**revolute_limits(urdf), **core}
    revolute = [prim for prim in stage.Traverse() if prim.IsA(UsdPhysics.RevoluteJoint)]
    missing = sorted(allowed.keys() - {prim.GetName() for prim in revolute})
    if missing:
        raise RuntimeError(f"Joints {missing} of the URDF or the core's ranges are not revolute joints of the stage.")
    narrowed, widened, errors = [], [], []
    for prim in revolute:
        name = prim.GetName()
        if name not in allowed:
            continue
        joint = UsdPhysics.RevoluteJoint(prim)
        lower, upper = joint.GetLowerLimitAttr().Get(), joint.GetUpperLimitAttr().Get()
        allowed_lower, allowed_upper = (math.degrees(value) for value in allowed[name])
        new_lower, new_upper = max(lower, allowed_lower), min(upper, allowed_upper)
        if name not in keep_narrower:
            new_lower = allowed_lower if lower - allowed_lower > 1e-4 else new_lower
            new_upper = allowed_upper if allowed_upper - upper > 1e-4 else new_upper
        if not new_lower < new_upper:
            errors.append(f"{name} [{new_lower:.4f}, {new_upper:.4f}] deg")
            continue
        was_narrowed = new_lower - lower > 1e-4 or upper - new_upper > 1e-4
        was_widened = lower - new_lower > 1e-4 or new_upper - upper > 1e-4
        if was_narrowed or was_widened:
            joint.GetLowerLimitAttr().Set(new_lower)
            joint.GetUpperLimitAttr().Set(new_upper)
        entry = f"{name} [{new_lower:.1f}, {new_upper:.1f}] deg"
        if was_narrowed:
            narrowed.append(entry)
        if was_widened:
            widened.append(entry)
    if errors:
        raise RuntimeError(f"Empty joint ranges allowed by the URDF and the core: {', '.join(errors)}.")
    return narrowed, widened


def apply_urdf_velocity_limits(stage: Usd.Stage, urdf: ElementTree.Element) -> list[str]:
    """Set ``physxJoint:maxJointVelocity`` of the revolute joints to the reference URDF's speed limit.

    Isaac Lab actuator configs override the attribute; it is set so that the asset alone, opened without them, has
    the robot's limits. Joints the URDF gives no speed for and values within 0.1 % are left as authored.

    Args:
        stage: Stage to edit.
        urdf: Parsed reference URDF.

    Returns:
        ``"<joint> <speed> deg/s"`` for each joint that was changed.
    """
    speeds = {
        joint.get("name"): math.degrees(float(joint.find("limit").get("velocity")))
        for joint in urdf.findall("joint")
        if joint.get("type") in ("revolute", "continuous")
        and joint.find("limit") is not None
        and joint.find("limit").get("velocity")
    }
    changed = []
    for prim in stage.Traverse():
        attribute = prim.GetAttribute("physxJoint:maxJointVelocity")
        speed = speeds.get(prim.GetName())
        if speed is None or not prim.IsA(UsdPhysics.RevoluteJoint) or not attribute.HasAuthoredValue():
            continue
        if not math.isclose(attribute.Get(), speed, rel_tol=1e-3):
            attribute.Set(speed)
            changed.append(f"{prim.GetName()} {speed:.1f} deg/s")
    return sorted(changed)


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


def read_shape_table(path: Path) -> dict:
    """Read the collision shape table.

    Only its version is checked here: the simulator repository validates the content, and the pinned SHA-256 says that
    this is the validated file.

    Raises:
        RuntimeError: If the table has another ``schema_version`` than :data:`COLLISION_SHAPES_SCHEMA`.
    """
    table = json.loads(path.read_text(encoding="utf-8"))
    version = table.get("schema_version")
    if version != COLLISION_SHAPES_SCHEMA:
        raise RuntimeError(f"'{path}' has schema_version {version!r}, this script reads {COLLISION_SHAPES_SCHEMA!r}.")
    return table


def table_body_shapes(table: dict, shape_sets: list[str]) -> dict[str, list[dict]]:
    """Shapes by body of some ``shape_sets`` of the shape table."""
    return {body: shapes for name in shape_sets for body, shapes in table["shape_sets"][name]["bodies"].items()}


def _colliders(root: Usd.Prim) -> list[Usd.Prim]:
    """Colliders at and below a prim, those inside instances included."""
    return [prim for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()) if prim.HasAPI(UsdPhysics.CollisionAPI)]


def _define_box_collider(
    stage: Usd.Stage, path: Sdf.Path, center, size, orientation: tuple[float, ...] | None = None
) -> UsdGeom.Cube:
    """Define a box collider, a scaled unit cube invisible in a render, at a pose in its parent's frame.

    Args:
        stage: Stage to edit.
        path: Path of the new prim.
        center: Center of the box [m].
        size: Edge lengths of the box [m].
        orientation: Unit quaternion (w, x, y, z), or None for a box along the axes of its parent.
    """
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr().Set(1.0)
    cube.AddTranslateOp().Set(Gf.Vec3d(*center))
    if orientation is not None:
        cube.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(orientation[0], Gf.Vec3d(*orientation[1:])))
    cube.AddScaleOp().Set(Gf.Vec3f(*size))
    cube.CreatePurposeAttr().Set(UsdGeom.Tokens.guide)
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    return cube


def _define_capsule_collider(
    stage: Usd.Stage, path: Sdf.Path, center, axis: str, radius: float, height: float
) -> UsdGeom.Capsule:
    """Define a capsule collider, invisible in a render, along an axis of its parent's frame.

    ``height`` is the length of the cylinder without the caps [m].
    """
    capsule = UsdGeom.Capsule.Define(stage, path)
    capsule.CreateAxisAttr().Set(axis)
    capsule.CreateRadiusAttr().Set(radius)
    capsule.CreateHeightAttr().Set(height)
    capsule.AddTranslateOp().Set(Gf.Vec3d(*center))
    capsule.CreatePurposeAttr().Set(UsdGeom.Tokens.guide)
    UsdPhysics.CollisionAPI.Apply(capsule.GetPrim())
    return capsule


def _define_table_shape(stage: Usd.Stage, scope: Sdf.Path, shape: dict) -> None:
    """Define one shape of the shape table below ``scope``."""
    path = scope.AppendChild(shape["name"])
    if shape["type"] == "box":
        collider = _define_box_collider(stage, path, shape["center"], shape["size"], shape.get("orientation"))
    elif shape["type"] == "capsule":
        collider = _define_capsule_collider(
            stage, path, shape["center"], shape["axis"], shape["radius"], shape["height"]
        )
    else:
        raise RuntimeError(f"Shape '{path}' has the unknown type {shape['type']!r}.")
    # without it USD reports the extent of the default size
    collider.CreateExtentAttr().Set(UsdGeom.Boundable.ComputeExtentFromPlugins(collider, Usd.TimeCode.Default()))


def replace_colliders(stage: Usd.Stage, bodies: dict[str, list[dict]], keep: tuple[str, ...] = ()) -> tuple[str, int]:
    """Give bodies the shapes of the shape table in place of the vendor's colliders.

    The vendor's colliders are removed, not deactivated, so that :func:`prune_leftovers` also drops the prototypes they
    were instances of. Bodies the table does not list keep theirs.

    Args:
        stage: Stage to edit.
        bodies: Shapes by body (:func:`table_body_shapes`).
        keep: Bodies that keep the vendor's colliders next to their shapes.

    Returns:
        A description of the patch, and the change of the number of colliders.

    Raises:
        RuntimeError: If a body is not a rigid body below the default prim.
    """
    removed, added, replaced = 0, 0, []
    for name, shapes in bodies.items():
        body = stage.GetDefaultPrim().GetChild(name)
        if not body or not body.HasAPI(UsdPhysics.RigidBodyAPI):
            raise RuntimeError(f"The shape table has shapes for '{name}', which is not a rigid body of the asset.")
        vendor = body.GetChild(VENDOR_COLLIDERS_SCOPE)
        colliders = _colliders(vendor) if vendor else []
        if colliders and name not in keep:
            stage.RemovePrim(vendor.GetPath())
            removed += len(colliders)
            replaced.append(name)
        scope = body.GetPath().AppendChild(COLLISION_SHAPES_SCOPE)
        UsdGeom.Xform.Define(stage, scope)
        for shape in shapes:
            _define_table_shape(stage, scope, shape)
        added += len(shapes)
    description = f"Gave {len(bodies)} bodies {added} collision shapes of the shape table: {', '.join(sorted(bodies))}."
    if replaced:
        description += f" They replace the {removed} vendor colliders of {', '.join(sorted(replaced))}."
    if kept := sorted(set(keep) & bodies.keys()):
        description += f" The vendor colliders of {', '.join(kept)} stay next to them."
    return description, added - removed


def set_roller_radii(stage: Usd.Stage, rollers: dict) -> int:
    """Set the radii of the collision spheres of the mecanum rollers to those of the shape table.

    A roller is a barrel, which the vendor file approximates by spheres that get too small towards its ends, so the
    distance of the wheel's axis from the ground changes as the wheel turns. With the table's radii every sphere
    touches the wheel's circle from inside. Only the radii change: the places of the spheres, the joints and the
    masses stay.

    The table's radii are ``wheel_radius - sqrt(roller_center_radius^2 + y^2 / 2)`` for a sphere at ``y`` on a roller
    axis at 45 deg to the wheel's axis (z of the wheel link). Whether the vendor file has that geometry is checked by
    the result: each of its spheres must touch the circle with the table's radius.

    Returns:
        Number of spheres.

    Raises:
        RuntimeError: If a roller has other spheres than the table, if a sphere does not touch the wheel's circle, or if
            there are no rollers.
    """
    count, errors = 0, []
    for wheel in stage.GetDefaultPrim().GetChildren():
        for roller in wheel.GetChildren():
            spheres = {
                prim.GetName(): UsdGeom.Sphere(prim) for prim in roller.GetChildren() if prim.IsA(UsdGeom.Sphere)
            }
            if not spheres:
                continue
            if spheres.keys() != rollers["radii"].keys():
                errors.append(f"'{roller.GetPath()}' has the spheres {sorted(spheres)}")
                continue
            to_wheel = UsdGeom.Xformable(roller).GetLocalTransformation()
            for name, sphere in spheres.items():
                radius = rollers["radii"][name]
                x, y, _ = (sphere.GetLocalTransformation() * to_wheel).ExtractTranslation()
                gap = rollers["wheel_radius"] - math.hypot(x, y) - radius
                if abs(gap) > ROLLER_TOLERANCE:
                    errors.append(f"'{sphere.GetPath()}' misses the wheel's circle by {gap * 1e3:.3f} mm")
                sphere.GetRadiusAttr().Set(radius)
                count += 1
    if errors:
        raise RuntimeError("The roller radii of the shape table do not fit the rollers:\n  - " + "\n  - ".join(errors))
    if not count:
        raise RuntimeError("The shape table has roller radii for an asset without roller spheres.")
    return count


def apply_collision_shapes(stage: Usd.Stage, table: dict, robot: str) -> tuple[list[str], int]:
    """Give a robot the collision shapes and the roller radii of the shape table.

    Run it before the wheel prims are renamed: the table names prims as the vendor files do.

    Args:
        stage: Stage of a vendor robot file.
        table: The shape table (:func:`read_shape_table`).
        robot: Key of the model in the table's ``robots``.

    Returns:
        Descriptions of the patches, and the change of the number of colliders.
    """
    entry = table["robots"][robot]
    description, change = replace_colliders(
        stage, table_body_shapes(table, entry["shape_sets"]), tuple(entry["keep_base_colliders"])
    )
    descriptions = [description]
    if entry["roller_set"] is not None:
        rollers = table["roller_sets"][entry["roller_set"]]
        count = set_roller_radii(stage, rollers)
        radii = ", ".join(f"{radius * 1e3:.3f}" for radius in sorted(set(rollers["radii"].values())))
        descriptions.append(f"Set the radii of {count} roller collision spheres to the shape table's: {radii} mm.")
    return descriptions, change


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


def write_layer_metadata(
    stage: Usd.Stage, description: str, source_file: str, source_sha256: str, commit: str = VENDOR_COMMIT
) -> None:
    """Replace vendor authoring metadata with a provenance note naming the vendor file and its commit.

    The shape table is named by its hash alone, so that a new pin of an unchanged table does not change the assets.
    """
    layer = stage.GetRootLayer()
    layer.documentation = (
        f"{description} for Isaac Lab. Built by rby1_lab tools/assets/build_rby1_usd.py"
        f" from {VENDOR_REPO}@{commit} assets/{source_file} (sha256 {source_sha256})."
    )
    layer.customLayerData = {
        "rby1_lab": {
            "vendor_repo": VENDOR_REPO,
            "vendor_commit": commit,
            "vendor_file": source_file,
            "vendor_sha256": source_sha256,
            "collision_shapes_sha256": COLLISION_SHAPES_SHA256,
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


def _articulation_errors(stage: Usd.Stage, expected_root: str) -> list[str]:
    """Violations of the invariants every robot asset relies on, robot files and composed files alike.

    * one articulation root, on the body ``expected_root`` below the default prim;
    * no ``PhysicsCollisionGroup`` prim (Isaac Lab's cloner cannot replicate it);
    * joints target rigid bodies, revolute joints have a valid axis token;
    * no capsule, cylinder or sphere collider with non-uniform scale (PhysX cannot represent it);
    * unique body and joint names (Isaac Lab addresses them by name).

    The gripper files are not robot assets: they carry no articulation root and are checked by :func:`build_gripper`.
    """
    errors = []
    roots = [str(prim.GetPath()) for prim in stage.Traverse() if prim.HasAPI(UsdPhysics.ArticulationRootAPI)]
    expected_path = str(stage.GetDefaultPrim().GetPath().AppendChild(expected_root))
    if roots != [expected_path]:
        errors.append(f"articulation roots are {roots}, expected ['{expected_path}']")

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
    return errors


def validate(
    stage: Usd.Stage, before: dict[str, float | int], mass_change: float = 0.0, collider_change: int = 0
) -> None:
    """Check the invariants the project relies on.

    Args:
        stage: The written asset.
        before: :func:`summarize` of the vendor file.
        mass_change: Change of the total mass made on purpose (:func:`apply_urdf_inertials`) [kg].
        collider_change: Change of the number of colliders made on purpose (:func:`apply_collision_shapes`).

    Raises:
        RuntimeError: If any invariant is violated.
    """
    errors = _articulation_errors(stage, ROOT_LINK_NAME)
    errors += _summary_errors(before, summarize(stage), mass_change, collider_change)
    if errors:
        raise RuntimeError("Asset validation failed:\n  - " + "\n  - ".join(errors))


def _summary_errors(
    before: dict[str, float | int], after: dict[str, float | int], mass_change: float, collider_change: int
) -> list[str]:
    """Differences between two :func:`summarize` results other than the expected mass and collider changes."""
    expected = {**before, "colliders": before["colliders"] + collider_change}
    errors = [
        f"{key} changed from {before[key]} to {after[key]}, expected {expected[key]}"
        for key in before
        if key != "mass" and after[key] != expected[key]
    ]
    if abs(after["mass"] - before["mass"] - mass_change) > 1e-5:
        errors.append(
            f"mass changed from {before['mass']} to {after['mass']} kg, expected a change of {mass_change:.6f}"
        )
    return errors


def build_model(
    spec: ModelSpec,
    source: Path,
    output_dir: Path,
    urdf: Path,
    core_limits: dict[str, tuple[float, float]],
    shape_table: dict,
) -> BuildReport:
    """Patch one vendor USD file and export the project asset.

    Args:
        spec: The model to build.
        source: Verified vendor USD file.
        output_dir: Directory the patched asset is written to.
        urdf: Reference URDF whose inertials and ranges the asset takes.
        core_limits: Ranges of the robot's core that are narrower than the URDF's (:func:`core_joint_limits`).
        shape_table: The collision shape table (:func:`read_shape_table`).

    Returns:
        A report of the applied patches.
    """
    report = BuildReport(
        model=spec.label,
        source_sha256=spec.source_sha256,
        output_file=spec.output_file,
        source_file=spec.source_file,
        source_commit=spec.vendor_commit,
    )
    stage = Usd.Stage.Open(str(source))
    before = summarize(stage)

    descriptions, collider_change = apply_collision_shapes(stage, shape_table, spec.shape_table_key)
    report.patches += descriptions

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
    # only when it happens: the pinned files have such a scale on the wrist capsules alone, which are replaced above
    if baked:
        report.patches.append(f"Baked non-uniform scale into the height of {len(baked)} capsule/cylinder colliders.")

    urdf_root = ElementTree.parse(urdf).getroot()
    changed, mass_change = apply_urdf_inertials(stage, urdf_root, ROOT_LINK_NAME)
    report.patches.append(
        f"Took mass, center of mass and inertia of {len(changed)} bodies from the reference URDF"
        f" (total mass {mass_change:+.3f} kg): {', '.join(changed)}."
    )
    narrowed, widened = apply_core_joint_limits(stage, urdf_root, core_limits, spec.keep_vendor_limits)
    report.patches.append(
        f"Narrowed {len(narrowed)} joint ranges to what the robot's core allows: {', '.join(narrowed) or 'none'}."
    )
    # only when it happens, so that PROVENANCE.md of a build that widens nothing keeps its text
    if widened:
        report.patches.append(
            f"Widened {len(widened)} joint ranges the vendor file had narrower than the robot allows:"
            f" {', '.join(widened)}."
        )

    speeds = apply_urdf_velocity_limits(stage, urdf_root)
    # only when it happens, as above
    if speeds:
        report.patches.append(f"Set {len(speeds)} joint speed limits to the reference URDF's: {', '.join(speeds)}.")

    removed = prune_leftovers(stage)
    report.patches.append(
        f"Removed {removed['render']} `/Render` prim and {removed['unreferenced_prototypes']} unreferenced"
        f" `{PROTOTYPE_PREFIX}_*` prims."
    )
    write_layer_metadata(stage, f"RB-Y1 {spec.label}", spec.source_file, spec.source_sha256, spec.vendor_commit)
    report.patches.append("Replaced the layer documentation and custom layer data with provenance metadata.")

    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / spec.output_file
    stage.GetRootLayer().Export(str(output))

    # validate what was actually written
    written = Usd.Stage.Open(str(output))
    validate(written, before, mass_change, collider_change)
    report.output_sha256 = sha256_of(output)
    print(f"[{spec.key}] wrote {output} ({output.stat().st_size / 1e6:.1f} MB) {summarize(written)}")
    return report


GRIPPER_LINK_PREFIX = "ee_"
"""Prefix of the URDF links that make up the RB grippers (``ee_left``, ``ee_finger_l1``, ...)."""


def _gripper_fields(urdf: ElementTree.Element) -> dict[str, dict[str, object]]:
    """The gripper links (mass, inertial origin, inertia) and the joints whose child is one of them (type, parent,
    child, origin, axis, limit attributes) of a URDF, keyed by ``"link '<name>'"`` or ``"joint '<name>'"``."""
    inertials = urdf_inertials(urdf)
    fields: dict[str, dict[str, object]] = {}
    for link in urdf.findall("link"):
        name = link.get("name")
        if name.startswith(GRIPPER_LINK_PREFIX):
            mass, origin, tensor = inertials.get(name, (None, None, None))
            fields[f"link '{name}'"] = {"mass": mass, "inertial origin": origin, "inertia": tensor}
    for joint in urdf.findall("joint"):
        child = joint.find("child").get("link")
        if not child.startswith(GRIPPER_LINK_PREFIX):
            continue
        axis, limit = joint.find("axis"), joint.find("limit")
        fields[f"joint '{joint.get('name')}'"] = {
            "type": joint.get("type"),
            "parent": joint.find("parent").get("link"),
            "child": child,
            "origin": _urdf_origin(joint.find("origin")),
            # a URDF joint without <axis> turns about x
            "axis": np.array((axis.get("xyz") if axis is not None else "1 0 0").split(), dtype=float),
            "limit": None if limit is None else {key: float(value) for key, value in limit.attrib.items()},
        }
    return fields


def _same_field(first: object, second: object) -> bool:
    """Whether two values of :func:`_gripper_fields` agree (numbers to rtol 1e-9, atol 1e-12)."""
    # an array compared with None would give an array, not a verdict (a link with <inertial> in one URDF only)
    if first is None or second is None:
        return first is None and second is None
    if isinstance(first, str):
        return first == second
    if isinstance(first, dict):
        return first.keys() == second.keys() and all(_same_field(first[key], second[key]) for key in first)
    return bool(np.allclose(first, second, rtol=1e-9, atol=1e-12))


def check_shared_gripper_links(urdfs: dict[str, ElementTree.Element]) -> None:
    """Require every reference URDF to describe the same RB grippers.

    The gripper assets are built once, from one model's URDF, and composed with both robots; a gripper inertial or
    joint that differed between the URDFs would put one model's values into the other model's assets.

    Args:
        urdfs: Parsed reference URDFs by a name used in the messages.

    Raises:
        RuntimeError: Naming each gripper link or joint, and its field, that differs from the first URDF's.
    """
    (first_name, first), *others = ((name, _gripper_fields(urdf)) for name, urdf in urdfs.items())
    errors = []
    for name, fields in others:
        for part in sorted(first.keys() - fields.keys()):
            errors.append(f"{part} is in {first_name}, not in {name}")
        for part in sorted(fields.keys() - first.keys()):
            errors.append(f"{part} is in {name}, not in {first_name}")
        for part in sorted(first.keys() & fields.keys()):
            errors += [
                f"{part}: {field} differs between {first_name} and {name}"
                for field, value in first[part].items()
                if not _same_field(value, fields[part][field])
            ]
    if errors:
        raise RuntimeError(
            "The gripper links differ between the reference URDFs; the shared gripper files cannot follow both:\n  - "
            + "\n  - ".join(errors)
        )


def build_gripper(spec: GripperSpec, source: Path, output_dir: Path, urdf: Path, shape_table: dict) -> BuildReport:
    """Clean one vendor gripper USD file so it can be composed into a robot.

    The gripper keeps its three bodies, their mass properties and the two finger joints, and gets the collision shapes
    of the shape table. It is re-centered on its base body, so the default prim frame is the mounting frame.

    Args:
        spec: The gripper to build.
        source: Verified vendor USD file.
        output_dir: Directory the cleaned asset is written below.
        urdf: Reference URDF whose gripper link inertials the asset takes.
        shape_table: The collision shape table (:func:`read_shape_table`).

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

    shape_set = shape_table["grippers"][GRIPPER_SHAPE_TABLE_KEY][spec.side]
    description, collider_change = replace_colliders(stage, table_body_shapes(shape_table, [shape_set]))
    report.patches.append(description)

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
    summary = summarize(written)
    errors = _summary_errors(before, summary, mass_change, collider_change)
    if [prim for prim in written.Traverse() if prim.HasAPI(UsdPhysics.ArticulationRootAPI)]:
        errors.append("an articulation root is left")
    if errors:
        raise RuntimeError(f"Gripper validation failed for '{output}':\n  - " + "\n  - ".join(errors))
    report.output_sha256 = sha256_of(output)
    print(f"[gripper {spec.side}] wrote {output} ({output.stat().st_size / 1e6:.2f} MB) {summary}")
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


def _actuated_side_colliders(gripper: GripperSpec, finger_links: list[str]) -> dict[str, tuple]:
    """The boxes of :data:`ACTUATED_GRIPPER_COLLIDERS` by the body they belong to on one side."""
    return {
        gripper.wrist_link.replace("_arm_6", "_arm_5"): ACTUATED_GRIPPER_COLLIDERS["wrist_housing"],
        gripper.wrist_link: ACTUATED_GRIPPER_COLLIDERS["wrist"],
        gripper.base_link: ACTUATED_GRIPPER_COLLIDERS["base"],
        **{link: ACTUATED_GRIPPER_COLLIDERS["finger"] for link in finger_links},
    }


def use_actuated_side_colliders(stage: Usd.Stage, boxes: dict[str, tuple]) -> None:
    """Switch the shapes of the shape table off on some bodies of a composed asset and give each its box instead.

    The shapes come through a reference, so they cannot be removed in the composed layer, only deactivated.

    Args:
        stage: Stage of the composed asset.
        boxes: Name, center and size of the box by body (:func:`_actuated_side_colliders`).

    Raises:
        RuntimeError: If a body has no shapes of the shape table, or a collider other than its box is left.
    """
    for link, (name, center, size) in boxes.items():
        body = stage.GetDefaultPrim().GetChild(link)
        shapes = body.GetChild(COLLISION_SHAPES_SCOPE)
        if not shapes:
            raise RuntimeError(f"'{body.GetPath()}' has no '{COLLISION_SHAPES_SCOPE}' to switch off.")
        shapes.SetActive(False)
        box = body.GetPath().AppendChild("collisions_actuated").AppendChild(name)
        _define_box_collider(stage, box, center, size)
        left = [str(prim.GetPath()) for prim in _colliders(body) if prim.GetPath() != box]
        if left:
            raise RuntimeError(f"'{link}' has the colliders {left} next to its box '{name}'.")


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
    return _lock_joints(stage, locked_path, patterns, UsdPhysics.RevoluteJoint)


def lock_prismatic_joints(stage: Usd.Stage, locked_path: Sdf.Path, patterns: tuple[str, ...]) -> list[str]:
    """Deactivate the prismatic joints whose names match and replace each by a fixed joint of the same bodies, as
    :func:`lock_revolute_joints` does for revolute joints: the bodies are held where the joint is at zero.

    Returns:
        Names of the locked joints.
    """
    return _lock_joints(stage, locked_path, patterns, UsdPhysics.PrismaticJoint)


def _lock_joints(stage: Usd.Stage, locked_path: Sdf.Path, patterns: tuple[str, ...], joint_class) -> list[str]:
    """Replace the joints of ``joint_class`` whose names match by fixed joints of the same bodies and frames."""
    pattern = _joint_pattern(patterns)
    locked = []
    for prim in list(stage.Traverse()):
        if not (prim.IsA(joint_class) and pattern.fullmatch(prim.GetName())):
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

    The bodies bring their collision shapes along. With ``actuated_side`` the fingers of that gripper stay
    prismatic joints with a linear drive, so the gripper can grasp, and its palm, its finger pads, the wrist flange and
    the wrist housing collide with the boxes of :data:`ACTUATED_GRIPPER_COLLIDERS` in place of the shapes of the shape
    table (:func:`use_actuated_side_colliders`). The result is written to ``rby1_<model>_gripper_actuated.usd``; the
    other gripper stays locked.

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
        finger_links = []
        for name in gripper.finger_joints:
            source = gripper_stage.GetPrimAtPath(gripper_root.GetPath().AppendPath(f"joints/{name}"))
            finger_joint = UsdPhysics.Joint(source)
            body0 = root.GetPath().AppendChild(finger_joint.GetBody0Rel().GetTargets()[0].name)
            body1 = root.GetPath().AppendChild(finger_joint.GetBody1Rel().GetTargets()[0].name)
            finger_links.append(body1.name)
            if actuated:
                _define_prismatic_finger(stage, joints_path.AppendChild(name), body0, body1, source)
            else:
                _define_fixed_joint(stage, joints_path.AppendChild(name), body0, body1, _local_frame(finger_joint))
        fingers = ", ".join(f"`{name}`" for name in gripper.finger_joints)
        if actuated:
            boxes = _actuated_side_colliders(gripper, finger_links)
            use_actuated_side_colliders(stage, boxes)
            report.patches.append(
                f"Referenced `{gripper.output_file}` bodies, fixed `{gripper.base_link}` to `{gripper.wrist_link}`"
                f" with `{gripper.tool_joint}` at {GRIPPER_MOUNT_OFFSET} m, kept {fingers} prismatic with a"
                f" linear drive {ACTUATED_FINGER_DRIVE}, and switched the collision shapes of"
                f" {', '.join(f'`{link}`' for link in boxes)} off in favour of one box each (wrist housing, flange,"
                " palm and finger pads)."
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
        + (f" ({actuated_side} fingers actuated, with their own box colliders)" if actuated_side else "")
        + (f", {len(locked)} joints locked at zero" if locked else "")
        + f" for Isaac Lab. Composed by rby1_lab tools/assets/build_rby1_usd.py from {report.source_file}."
    )
    layer.Save()

    # validate what was actually written
    written = Usd.Stage.Open(str(output))
    errors = _articulation_errors(written, ROOT_LINK_NAME)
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
    # ... and the total must match the URDF. The vendor Model M wheels (hub plus rollers) are about
    # 3 g per wheel lighter than the URDF wheel links, 13 g in total, of the 20 g tolerance.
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

    The composed file is a thin layer that references ``rby1_<model>_gripper.usd`` (the robot asset itself for a
    model with a built-in gripper, whose fingers it locks at the closed position) and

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
    builtin_gripper = bool(spec.builtin_finger_joints)
    source_file = spec.output_file if builtin_gripper else spec.output_file.replace(".usd", "_gripper.usd")
    output_file = spec.output_file.replace(".usd", "_planar.usd")
    carried = "its built-in grippers" if builtin_gripper else "RB grippers"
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
        model=f"{spec.label} with {carried} on a planar base",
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

    if builtin_gripper:
        # the RB grippers are locked when they are composed onto a robot; a built-in gripper is locked here
        fingers = lock_prismatic_joints(stage, root.GetPath().AppendChild("joints_locked"), spec.builtin_finger_joints)
        if sorted(fingers) != sorted(spec.builtin_finger_joints):
            raise RuntimeError(f"locked the finger joints {fingers}, expected {spec.builtin_finger_joints}")
        report.patches.append(
            f"Locked the built-in gripper's finger joints {', '.join(f'`{name}`' for name in sorted(fingers))} at the"
            " closed position with fixed joints of the same bodies and frames."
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
        f"RB-Y1 {spec.label} with {carried} on a planar base (fixed root, joints base_x, base_y,"
        f" base_yaw; wheels locked) for Isaac Lab. Composed by rby1_lab tools/assets/build_rby1_usd.py from"
        f" {source_file}."
    )
    layer.Save()

    # validate what was actually written
    written = Usd.Stage.Open(str(output))
    errors = _articulation_errors(written, PLANAR_ROOT_LINK)
    bodies = sum(1 for prim in written.Traverse() if prim.HasAPI(UsdPhysics.RigidBodyAPI))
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
        f"- Shape table of the collision shapes below: `assets/{COLLISION_SHAPES_FILE}` of the vendor repository at",
        f"  commit `{COLLISION_SHAPES_COMMIT}`, sha256 `{COLLISION_SHAPES_SHA256}`.",
        f"  `{COLLISION_SHAPES_COPY}` is an unmodified copy of it.",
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
            # only for a file of another commit, so that the record of the other files keeps its text
            if report.source_commit != VENDOR_COMMIT:
                lines.append(f"- Vendor commit of this file: `{report.source_commit}`")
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


def build_all(models: list[str], output_dir: Path, cache_dir: Path, source_dir: Path | None) -> list[BuildReport]:
    """Build the robot, gripper and composed assets of ``models`` into ``output_dir``.

    PROVENANCE.md is written only when every model is built, because it describes the whole directory.

    Args:
        models: Keys of :data:`MODELS` to build.
        output_dir: Directory for the built assets. Reference URDF copies already there are reused when they
            match their pin (:func:`fetch_reference_urdf`).
        cache_dir: Download cache for vendor files.
        source_dir: Optional local ``assets`` directory of a vendor checkout at the pinned commit.

    Returns:
        The reports of every written asset, in build order.
    """
    reports = []
    urdfs = {key: fetch_reference_urdf(MODELS[key], output_dir) for key in MODELS}
    # the grippers are shared by both models and built from Model M's URDF; checked before any asset is written, so a
    # mismatch leaves the shipped set consistent
    check_shared_gripper_links(
        {
            MODELS[key].urdf_output: ElementTree.parse(urdfs[key]).getroot()
            for key in MODELS
            if not MODELS[key].builtin_finger_joints
        }
    )
    core_limits = {
        MODELS[key].urdf_output.rsplit("/", 1)[-1]: core_joint_limits(
            ElementTree.parse(urdfs[key]).getroot(),
            ElementTree.parse(fetch_core_urdf(MODELS[key], cache_dir)).getroot(),
        )
        for key in MODELS
    }
    shape_table_file = fetch_vendor_file(
        COLLISION_SHAPES_FILE, COLLISION_SHAPES_SHA256, cache_dir, source_dir, COLLISION_SHAPES_COMMIT
    )
    shape_table = read_shape_table(shape_table_file)
    for key in models:
        spec = MODELS[key]
        source = fetch_vendor_file(spec.source_file, spec.source_sha256, cache_dir, source_dir, spec.vendor_commit)
        limits = core_limits[spec.urdf_output.rsplit("/", 1)[-1]]
        reports.append(build_model(spec, source, output_dir, urdfs[key], limits, shape_table))
    for gripper in GRIPPERS.values():
        source = fetch_vendor_file(gripper.source_file, gripper.source_sha256, cache_dir, source_dir)
        reports.append(build_gripper(gripper, source, output_dir, urdfs["m"], shape_table))
    write_core_joint_limits(core_limits, output_dir)
    shutil.copyfile(shape_table_file, output_dir / COLLISION_SHAPES_COPY)
    for key in models:
        spec = MODELS[key]
        urdf = urdfs[key]
        if spec.builtin_finger_joints:
            # the robot file carries its gripper: there is nothing to compose onto it
            reports.append(compose_planar_base(spec, output_dir, urdf))
            continue
        reports.append(compose_robot_with_grippers(spec, output_dir, urdf))
        reports.append(compose_robot_with_grippers(spec, output_dir, urdf, actuated_side="right"))
        if key == "a":
            reports.append(
                compose_robot_with_grippers(
                    spec, output_dir, urdf, actuated_side="right", locked_joints=GEAR_LOCKED_JOINTS
                )
            )
        reports.append(compose_planar_base(spec, output_dir, urdf))
    if sorted(models) == sorted(MODELS):
        write_provenance(reports, output_dir)
    else:
        print("PROVENANCE.md not rewritten because only a subset of the models was built.")
    return reports


CHECK_FAILURES = ("different", "missing", "not built")
"""Verdicts of :func:`compare_with_shipped` that make ``--check`` fail."""

PROVENANCE_OUTPUT_LINE = "- Output sha256:"
"""Lines of PROVENANCE.md that hold output hashes; a USD written by another USD version changes only these."""


def _is_build_output(relative: str) -> bool:
    """Whether a file below the asset directory is one :func:`build_all` writes (the reach bank, for one, is not)."""
    return (
        relative.endswith(".usd")
        or relative in ("PROVENANCE.md", COLLISION_SHAPES_COPY)
        or relative.startswith("urdf/")
    )


def _provenance_hashes_match(provenance: Path) -> bool:
    """Whether every output hash of a PROVENANCE.md is the SHA-256 of the file next to it that its section names."""
    named = None
    for line in provenance.read_text().splitlines():
        if heading := re.match(r"## `([^`]+)`", line):
            named = provenance.parent / heading.group(1)
        elif line.startswith(PROVENANCE_OUTPUT_LINE) and (
            named is None or not named.is_file() or line != f"{PROVENANCE_OUTPUT_LINE} `{sha256_of(named)}`"
        ):
            return False
    return True


def _file_verdict(built: Path, shipped: Path, pin: str | None) -> str:
    """Verdict of one file that exists in both directories (see :func:`compare_with_shipped`)."""
    built_sha256, shipped_sha256 = sha256_of(built), sha256_of(shipped)
    if pin is not None:
        return "pinned" if built_sha256 == shipped_sha256 == pin else "different"
    if built_sha256 == shipped_sha256:
        return "identical"
    if built.suffix == ".usd":
        # another USD version may write other crate bytes for the same layer; the text form is canonical. A file
        # that does not open (None) is different.
        built_layer, shipped_layer = (Sdf.Layer.OpenAsAnonymous(str(path)) for path in (built, shipped))
        same = bool(built_layer and shipped_layer) and built_layer.ExportToString() == shipped_layer.ExportToString()
        return "same content" if same else "different"
    if built.name == "PROVENANCE.md":
        # its output hashes follow the USD bytes, so they may differ from the build's; they must still be those of the
        # shipped files, or the record would vouch for files that are not there
        built_lines, shipped_lines = (
            [line for line in path.read_text().splitlines() if not line.startswith(PROVENANCE_OUTPUT_LINE)]
            for path in (built, shipped)
        )
        same = built_lines == shipped_lines and _provenance_hashes_match(shipped)
        return "same content" if same else "different"
    return "different"


def compare_with_shipped(built_dir: Path, shipped_dir: Path, pins: dict[str, str] | None = None) -> dict[str, str]:
    """Compare a fresh build with the shipped asset directory, file by file.

    Verdicts:

    * ``identical``: same SHA-256;
    * ``same content``: a USD layer with the same text form, or PROVENANCE.md equal but for its output hashes, which
      are those of the shipped files;
    * ``pinned``: a copy of a reference URDF or of the shape table whose SHA-256 is its pin in both directories;
    * ``different``;
    * ``missing``: built, but not in the shipped directory;
    * ``not built``: a shipped build output (:func:`_is_build_output`) the build did not write.

    Args:
        built_dir: Directory of the fresh build.
        shipped_dir: Directory of the shipped assets.
        pins: Expected SHA-256 of the copied files by relative path; default: those of the reference URDFs
            (:data:`MODELS`) and of the shape table.

    Returns:
        One verdict per relative file path, sorted by path.
    """
    if pins is None:
        pins = {spec.urdf_output: spec.urdf_sha256 for spec in MODELS.values()}
        pins[COLLISION_SHAPES_COPY] = COLLISION_SHAPES_SHA256

    def relative_files(root: Path) -> set[str]:
        return {path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()}

    built = relative_files(built_dir)
    shipped = {name for name in relative_files(shipped_dir) if _is_build_output(name)}
    verdicts = {}
    for name in sorted(built | shipped):
        if name not in shipped:
            verdicts[name] = "missing"
        elif name not in built:
            verdicts[name] = "not built"
        else:
            verdicts[name] = _file_verdict(built_dir / name, shipped_dir / name, pins.get(name))
    return verdicts


def check_shipped(output_dir: Path, cache_dir: Path, source_dir: Path | None) -> int:
    """Rebuild every model into a temporary directory and compare the result with ``output_dir``.

    Nothing is written below ``output_dir``. The temporary directory is seeded with the reference URDF copies of
    ``output_dir`` that match their pins, so they are not downloaded again. The shape table comes from the cache or the
    pinned commit like the vendor files: with an empty cache the check also shows that the commit can be downloaded.

    Returns:
        0 when every file is identical, has the same content or is pinned, else 1.
    """
    with tempfile.TemporaryDirectory(prefix="rby1_usd_check_") as temporary:
        build_dir = Path(temporary)
        for spec in MODELS.values():
            shipped_urdf = output_dir / spec.urdf_output
            if shipped_urdf.is_file() and sha256_of(shipped_urdf) == spec.urdf_sha256:
                (build_dir / spec.urdf_output).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(shipped_urdf, build_dir / spec.urdf_output)
        build_all(sorted(MODELS), build_dir, cache_dir, source_dir)
        verdicts = compare_with_shipped(build_dir, output_dir)
    print(f"\ncompared with {output_dir} (USD {'.'.join(str(part) for part in Usd.GetVersion())}):")
    for name, verdict in verdicts.items():
        print(f"{verdict:<12}  {name}")
    failed = [name for name, verdict in verdicts.items() if verdict in CHECK_FAILURES]
    if failed:
        print(f"FAIL: {len(failed)} of {len(verdicts)} files are not the build script's output.")
        return 1
    print(f"PASS: the {len(verdicts)} files are the build script's output.")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Build the requested models, or check the shipped assets with ``--check``."""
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
    parser.add_argument(
        "--check",
        action="store_true",
        help=(
            "Rebuild every model into a temporary directory and compare it with --output_dir instead of writing"
            " there. Exits with 1 when a file differs, is missing or was not built."
        ),
    )
    args = parser.parse_args(argv)

    if args.check:
        if args.planar_only or set(args.models) != set(MODELS):
            parser.error("--check rebuilds every model")
        return check_shipped(args.output_dir, args.cache_dir, args.source_dir)

    if args.planar_only:
        for key in args.models:
            spec = MODELS[key]
            compose_planar_base(spec, args.output_dir, fetch_reference_urdf(spec, args.output_dir))
        print("PROVENANCE.md not rewritten: run a full build to record the planar variants.")
        return 0

    build_all(args.models, args.output_dir, args.cache_dir, args.source_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
