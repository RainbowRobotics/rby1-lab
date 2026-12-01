# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Write and check reference dance motions for the RB-Y1.

A motion file is an ``.npz`` in the format of Isaac Lab's ``MotionLoader`` with the planar base as three
extra degrees of freedom (``base_x``, ``base_y``, ``base_yaw``) and a JSON ``metadata`` entry. Body
positions and rotations come from the robot's URDF through Pinocchio, in the frame the motion is
expressed in (the base's spawn frame). Used by the retargeting tool and the synthetic test motion.

:func:`write_motion` stores the motion's check (:func:`check_motion`) in the metadata as ``feasibility``, with a
verdict (:func:`feasibility_verdict`): hard checks that fail, warnings, and checks an older file has no figures for.
``tools/dance/motion_feasibility.py`` checks an existing file again with today's tables.

Model M only for now: Pinocchio 3.9 cannot load ``rby1_a_v1.2.urdf`` (a joint limit without effort).
"""

from __future__ import annotations

import functools
import json
import sys
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pinocchio as pin
from scipy.spatial.transform import Rotation

# The installed rby1_lab wins over this tree's src: a copy of tools/ that shares the venv reads the installed
# checkout's drive data unless PYTHONPATH=<copy>/src is set.
try:
    from rby1_lab.assets import rby1_drive_data
except ModuleNotFoundError:
    # a checkout without the package installed: the drive data is a standard-library file in its source tree
    sys.path.append(str(Path(__file__).resolve().parents[2] / "src"))
    from rby1_lab.assets import rby1_drive_data

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_URDF = PROJECT_ROOT / "src/rby1_lab/assets/data/robots/rby1/urdf/rby1_m_v1.2.urdf"
"""URDF used for the forward kinematics of the keypoints."""

JOINT_NAMES = (
    *(f"torso_{i}" for i in range(6)),
    *(f"right_arm_{i}" for i in range(7)),
    *(f"left_arm_{i}" for i in range(7)),
    "head_0",
    "head_1",
)
"""Upper-body joints of a motion, in the robot's order."""

BASE_DOF_NAMES = ("base_x", "base_y", "base_yaw")

MECANUM_LX_LY = 0.49
MECANUM_RADIUS = 0.076
"""Model M mecanum base: Lx + Ly [m] and wheel radius [m] (URDF ``<mobile>``)."""

WHEEL_SPEED_LIMIT = 180.0 * 2.0 * np.pi / 60.0
"""Wheel speed limit of the dance [rad/s]: 180 rpm (user choice 2026-11-03; the manual's motor maximum is 150 rpm)."""

SUPPORT_POLYGON = ((0.243, -0.245), (0.243, 0.245), (-0.247, 0.0))
"""Support polygon of Model M in the base frame [m], counterclockwise: the two front wheel contacts and the
middle of the rear axle. The same triangle as the dance task's ``SUPPORT_POLYGON`` (a test keeps them equal)."""

SUPPORT_MARGIN = 0.05
"""Distance from the polygon's edges below which the dance task penalizes the zero-moment point [m]."""

COM_TARGET_X = 0.06
"""Where a dance holds the whole robot's center of mass, ahead of the base origin [m]. The point of the support
triangle that is equally far from its edges (:func:`support_incenter`) is at 0.092, but the upper body is half of
the robot's mass and torso_1 alone carries it forward: 1.6 N*m per millimeter, 189 of 270 N*m standing still at
0.092, and 113 % of the limit in the 'Catch Catch' clip. At 0.06 that clip reaches 97 % and its reference still leaves
the triangle for a quarter of a second; the policy removes that with the base (user choice 2026-11-10)."""

REFERENCE_MARGIN_TOLERANCE = -0.08
"""Lowest margin of a reference motion's zero-moment point that is left to the policy [m]: a reference may leave
the support triangle by this much, the policy moves the base to stay inside."""

REFERENCE_OUTSIDE_TOLERANCE = 0.5
"""Longest time a reference motion's zero-moment point may spend outside the support triangle [s]."""

ZMP_WINDOW = 0.048
"""Moving average of the support reaction before the zero-moment point is taken [s], as in the dance task."""

BODY_NAMES = (
    "base",
    "link_torso_5",
    "link_right_arm_3",
    "link_right_arm_6",
    "link_left_arm_3",
    "link_left_arm_6",
    "link_head_1",
)
"""Bodies stored in a motion: the base and the keypoints the task tracks."""

GRAVITY = 9.81
"""Gravitational acceleration [m/s^2]: Pinocchio's default and the dance task's support reaction
(``rby1_lab.tasks.dance.mdp.support_reaction.GRAVITY``; a test keeps them equal). The retargeter's torque limit tilts it
against the base's acceleration."""

READY = {
    "torso_1": 0.1,
    "torso_2": -0.2,
    "torso_3": 0.1,
    "right_arm_0": 0.2,
    "right_arm_1": -0.2,
    "right_arm_3": -1.0,
    "right_arm_5": 0.7,
    "left_arm_0": 0.2,
    "left_arm_1": 0.2,
    "left_arm_3": -1.0,
    "left_arm_5": 0.7,
}
"""Ready pose of the robot asset [rad] (``rby1_lab.assets.robots.rby1``, a test keeps them equal); joints not listed
are at zero."""

DANCE_STANCE = {**READY, "torso_1": 0.69, "torso_2": -0.62, "torso_3": -0.07}
"""Base posture of a dance [rad]: the ready arms with the chest upright, 25 cm ahead of and 8 cm below its ready
position. The support is the triangle of the front wheel contacts and the middle of the rear axle
(:data:`SUPPORT_POLYGON`), whose rear narrows to a point. The base carries half of the robot's 163 kg 5.4 cm
behind the origin, so in the ready pose the whole center of mass sits 2.7 cm behind it, 10 cm from the triangle's
slanted edges. Here it is 6.0 cm ahead (:data:`COM_TARGET_X`) and 3 cm lower, 13 cm from those edges and
18 cm from the front one. Standing still it withstands 3.9 m/s^2 braking, 6.5 forward, 3.2 sideways and 2.9 in the
worst direction (forward and sideways at once); the ready pose 2.0. Gravity holds torso_1 at 141 N*m of 270; every
further centimeter toward the triangle's center (9.2 cm ahead) costs 16 N*m (2026-11-10)."""

REFERENCE_BASE_VELOCITY = (1.5, 1.5, 6.0)
"""Body-frame velocity a reference motion's base path keeps to [m/s, m/s, rad/s] (:func:`limit_base_path`): the dance
task's command limit (``dance_env_cfg.BASE_VELOCITY_LIMIT``, a test keeps them equal). A tuple, so the retargeter's
metadata ``args`` stay what they were."""

REFERENCE_BASE_ACCELERATION = (3.0, 3.0, 12.0)
"""Body-frame acceleration a reference motion's base path keeps to [m/s^2, m/s^2, rad/s^2] (:func:`limit_base_path`).
Not the dance task's command limit (``dance_env_cfg.BASE_ACCELERATION_LIMIT``, 4, 4, 12), which bounds what the
policy commands; the reference keeps within it (a test checks that)."""

JOINT_RANGE_MARGIN_FRACTION = 0.025
"""Fraction of each joint's range a reference motion keeps from both of its ends [-]. The dance task and the runtime
clamp joint targets to the middle 95 % of the range (``soft_joint_pos_limit_factor`` 0.95,
``DanceSafetyConfig.joint_limit_factor`` 0.95; a test keeps them at 1 - 2 x this): a reference outside it is cut
there, in training and on the robot alike (REVIEW 2026-11-29, crisp_v6 right_arm_1 by 0.029 rad). A reference made
with it may touch that soft limit: the float32 motion file (1.1e-7 rad) and the USD's float ranges (2.7e-7 rad
narrower than the URDF's) put it a few 1e-7 rad past, so a check against the soft limit needs a tolerance of about
1e-6 rad."""

CLEARANCE_TOLERANCE = 0.002
"""How far below its ``--min-distance`` a retargeted motion's link clearance may come before the retargeter warns [m].
The collision barrier is soft: links approach the distance at a finite gain and a step can cross it a little (crisp_v6
keeps 3.98 cm for 4 cm). ``deploy/tools/check_motion_clearance.BARRIER_TOLERANCE`` gates references with the same
value (a test keeps them equal; deploy keeps its own literal because it is installed alone on a UPC)."""

##
# Feasibility verdict of a motion (check_motion, feasibility_verdict)
##

TORQUE_MARGIN = 0.15
"""Fraction of the torque ratings a motion keeps free for the robot controller's corrections [-]: the check warns
above ``1 - TORQUE_MARGIN`` of a rating, and the retargeter's ``--torque-margin`` keeps this by default (a test keeps
them equal). A motion is judged with this fixed value whatever margin it was made with (metadata
``args.torque_margin``): the retargeter's margin is a knob, this one is the acceptance criterion."""

MARGIN_TOLERANCE = 0.005
"""How far above ``1 - margin`` a torque ratio may peak before the check warns [-]: a limiter that holds a joint at its
target lands a little above it in this check (float32 positions, the check's own differences)."""

SPEED_TOLERANCE = 1.001
"""Peak joint speed over the URDF limit that still passes [-]: a retargeted reference reaches its limits exactly, and
the central differences of its float32 positions read up to 1.0000042 of them (crisp_v6)."""

JOINT_LIMIT_FACTOR = 1.0 - 2.0 * JOINT_RANGE_MARGIN_FRACTION
"""Middle fraction of each joint's range that the dance task and the runtime clamp joint targets to (0.95): a motion
outside it is followed only up to there, in training and on the robot alike."""

RANGE_TOLERANCE = 1e-6
"""How far past the clamped range of :data:`JOINT_LIMIT_FACTOR` a motion may reach before the check warns [rad]: a
reference made to touch it lands a few 1e-7 rad past (:data:`JOINT_RANGE_MARGIN_FRACTION`)."""

HARD_CHECKS = ("joint_limits", "joint_speed", "torque_ratings")
"""Checks a motion fails (:func:`feasibility_verdict`): a joint outside its range (``limit_violations``), a joint
faster than its URDF limit (``speed``), a torque above the gear's momentary rating or the drive's current-limit torque
under either acceleration estimate (``torque.within_ratings``)."""

WARNING_CHECKS = ("torque_margin", "support", "runtime_range", "core_limits")
"""Checks a motion only warns about: torque inside the margin of a rating (``torque.over_margin``), a zero-moment
point beyond what the policy is expected to recover (``support``), joints outside the clamped range
(``limits.outside_runtime_range_rad``), joint ranges checked without the core's (``limits.core_limits_applied``)."""


def joint_range_margins(lower: np.ndarray, upper: np.ndarray, margin: float, fraction: float) -> np.ndarray:
    """Distance [rad] a motion keeps from each end of the joint ranges ``lower`` .. ``upper``: ``margin`` [rad] or
    ``fraction`` of the range, whichever is larger. ``fraction`` 0 gives ``margin`` on every joint, negative too
    (the margin before ``fraction`` existed); an unbounded range keeps ``margin``."""
    span = np.asarray(upper, dtype=float) - np.asarray(lower, dtype=float)
    if fraction == 0.0:
        return np.full(span.shape, float(margin))
    # an infinite span would give an infinite margin and NaN limits
    return np.where(np.isfinite(span), np.maximum(margin, fraction * span), margin)


def limit_base_path(
    path: np.ndarray,
    dt: float,
    velocity: np.ndarray,
    acceleration: np.ndarray,
    gain: float = 4.0,
    wheel_speed: float | None = None,
    lever: float = MECANUM_LX_LY,
):
    """Follow a base path ``(T, 3)`` (world x, y, yaw) with bounded body-frame velocity and acceleration.

    A proportional tracker with feedforward of the path velocity, saturated per body axis; what it
    produces is a path the mobility controller can drive. Where the path is too fast the tracker falls
    behind and catches up afterwards. With ``wheel_speed`` (rim speed [m/s]) the wanted velocity is scaled as
    a whole so that the fastest mecanum wheel, ``|vx| + |vy| + lever |wz|``, stays below it: direction and
    curvature are kept. Returns the followed path.
    """
    reference_velocity = np.gradient(path, dt, axis=0)
    pose = path[0].copy()
    body_velocity = np.zeros(3)
    out = np.zeros_like(path)
    for k in range(len(path)):
        world = reference_velocity[k] + gain * (path[k] - pose)
        c, s_ = np.cos(pose[2]), np.sin(pose[2])
        wanted = np.array([c * world[0] + s_ * world[1], -s_ * world[0] + c * world[1], world[2]])
        wanted = np.clip(wanted, -velocity, velocity)
        if wheel_speed is not None:
            # mecanum: the fastest wheel rim moves at |vx| + |vy| + (Lx + Ly)|wz|; scale the whole command down
            rim = abs(wanted[0]) + abs(wanted[1]) + lever * abs(wanted[2])
            if rim > wheel_speed:
                wanted *= wheel_speed / rim
        body_velocity += np.clip(wanted - body_velocity, -acceleration * dt, acceleration * dt)
        if wheel_speed is not None:
            # the per-axis ramp can leave the wheel limit on its way to an allowed command
            rim = abs(body_velocity[0]) + abs(body_velocity[1]) + lever * abs(body_velocity[2])
            if rim > wheel_speed:
                body_velocity *= wheel_speed / rim
        pose += dt * np.array(
            [
                c * body_velocity[0] - s_ * body_velocity[1],
                s_ * body_velocity[0] + c * body_velocity[1],
                body_velocity[2],
            ]
        )
        out[k] = pose
    return out


CORE_LIMITS_FILE = "core_joint_limits.json"
"""File next to the URDF copies with the ranges the robot's core enforces where they are narrower than the copies'
(written by ``tools/assets/build_rby1_usd.py``)."""


def core_joint_limits(urdf: Path = DEFAULT_URDF) -> dict[str, tuple[float, float]]:
    """Ranges [rad] the robot's core enforces where they are narrower than the URDF's (empty if none are listed).

    A URDF that :data:`CORE_LIMITS_FILE` does not list warns once (:func:`core_limits_listed`). The dict is cached
    per URDF file and shared by every caller: copy it before a change.
    """
    return _listed_core_joint_limits(Path(urdf).resolve()) or {}


def core_limits_listed(urdf: Path = DEFAULT_URDF) -> bool:
    """Whether :data:`CORE_LIMITS_FILE` next to the URDF lists it, so :func:`load_model` keeps to the core's ranges."""
    return _listed_core_joint_limits(Path(urdf).resolve()) is not None


@functools.cache
def _listed_core_joint_limits(urdf: Path) -> dict[str, tuple[float, float]] | None:
    """Core ranges of a resolved URDF path; None if the file next to it does not list it."""
    path = urdf.parent / CORE_LIMITS_FILE
    listed = json.loads(path.read_text())["limits"] if path.exists() else {}
    if urdf.name not in listed:
        # Warned inside the cache: once per URDF, whatever the warnings filter. The callers that reach here differ
        # (load_model, check_motion, ...), so no stack level points at the user's call: the message names the file.
        warnings.warn(
            f"no core joint ranges listed for {urdf} in {CORE_LIMITS_FILE}: the URDF's ranges are used, which can be"
            " wider than what the robot's core accepts",
            stacklevel=1,
        )
        return None
    return {name: (float(lower), float(upper)) for name, (lower, upper) in listed[urdf.name].items()}


def load_model(urdf: Path = DEFAULT_URDF) -> pin.Model:
    """Fixed-base Pinocchio model of the robot (wheels included as joints), with the ranges the robot enforces.

    The reference URDF can be newer than the robot's core: where the core's ranges are narrower, motions must keep
    to them (:func:`core_joint_limits`).
    """
    model = pin.buildModelFromUrdf(str(urdf))
    for name, (lower, upper) in core_joint_limits(Path(urdf)).items():
        index = model.joints[model.getJointId(name)].idx_q
        model.lowerPositionLimit[index] = max(model.lowerPositionLimit[index], lower)
        model.upperPositionLimit[index] = min(model.upperPositionLimit[index], upper)
    return model


def base_inertial(urdf: Path = DEFAULT_URDF) -> tuple[float, np.ndarray]:
    """Mass [kg] and center of mass (3,) [m, base frame] of the URDF's ``base`` link (the wheels not included)."""
    from xml.etree import ElementTree

    inertial = ElementTree.parse(urdf).getroot().find("link[@name='base']/inertial")
    origin = inertial.find("origin")
    com = np.array([float(v) for v in (origin.get("xyz") if origin is not None else "0 0 0").split()])
    return float(inertial.find("mass").get("value")), com


def fixed_part_inertial(model: pin.Model) -> tuple[float, np.ndarray]:
    """Mass [kg] and center of mass (3,) [m, base frame] of what a fixed-base model holds rigidly at its root.

    Pinocchio keeps the root link's inertia, and that of every link fixed to it, in ``model.inertias[0]`` and leaves it
    out of ``computeTotalMass`` and ``centerOfMass``. In the retargeter's reduced model (the wheels locked) that is the
    ``base`` link and the four wheels, 99.8 kg; in :func:`load_model`'s model the base link alone
    (:func:`base_inertial`).
    """
    inertia = model.inertias[0]
    return float(inertia.mass), np.array(inertia.lever)


def joint_limits(model: pin.Model, names=JOINT_NAMES) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lower and upper position limits [rad] and velocity limits [rad/s] of the named joints."""
    ids = [model.getJointId(name) for name in names]
    q_index = [model.joints[i].idx_q for i in ids]
    v_index = [model.joints[i].idx_v for i in ids]
    return model.lowerPositionLimit[q_index], model.upperPositionLimit[q_index], model.velocityLimit[v_index]


def forward_kinematics(model: pin.Model, joint_pos: np.ndarray, base_pose: np.ndarray, bodies=BODY_NAMES):
    """Positions (T, B, 3) and rotations (T, B, 3, 3) of bodies in the motion frame."""
    data = model.createData()
    frame_ids = [model.getFrameId(name) for name in bodies]
    q_index = [model.joints[model.getJointId(name)].idx_q for name in JOINT_NAMES]
    q = pin.neutral(model)
    positions = np.zeros((len(joint_pos), len(bodies), 3))
    rotations = np.zeros((len(joint_pos), len(bodies), 3, 3))
    for t in range(len(joint_pos)):
        q[q_index] = joint_pos[t]
        pin.framesForwardKinematics(model, data, q)
        x, y, yaw = base_pose[t]
        base = pin.SE3(Rotation.from_euler("z", yaw).as_matrix(), np.array([x, y, 0.0]))
        for b, frame in enumerate(frame_ids):
            pose = base * data.oMf[frame]
            positions[t, b] = pose.translation
            rotations[t, b] = pose.rotation
    return positions, rotations


def write_motion(
    path: Path,
    fps: float,
    joint_pos: np.ndarray,
    base_pose: np.ndarray,
    metadata: dict,
    model: pin.Model | None = None,
    urdf: Path = DEFAULT_URDF,
    margin: float = TORQUE_MARGIN,
) -> dict:
    """Write a motion file and return its feasibility report (also stored in the metadata).

    Args:
        path: Output ``.npz``.
        fps: Frame rate [Hz].
        joint_pos: Joint positions (T, 22) in :data:`JOINT_NAMES` order [rad].
        base_pose: Base pose (T, 3): x, y [m] and yaw [rad, unwrapped] in the motion frame.
        metadata: Free-form description (source, song, segment, sync offset).
        model: Pinocchio model; loaded from ``urdf`` if None. Its joint limits and body poses must be those of
            ``load_model(urdf)``.
        urdf: URDF of the robot, for the free-base model of the support check.
        margin: Fraction of the torque ratings the report warns about (:func:`check_motion`).

    Raises:
        ValueError: ``model`` has other joint limits or body poses than ``urdf``; nothing is written.
    """
    if model is None:
        model = load_model(urdf)
    else:
        _require_model_of(model, urdf)
    dt = 1.0 / fps
    dof_positions = np.concatenate([base_pose, joint_pos], axis=1)
    dof_velocities = np.gradient(dof_positions, dt, axis=0)
    positions, rotations = forward_kinematics(model, joint_pos, base_pose)
    linear = np.gradient(positions, dt, axis=0)
    rotvec = np.zeros_like(positions)
    for b in range(positions.shape[1]):
        # angular velocity from consecutive rotations, central difference
        relative = Rotation.from_matrix(rotations[2:, b]) * Rotation.from_matrix(rotations[:-2, b]).inv()
        rotvec[1:-1, b] = relative.as_rotvec() / (2.0 * dt)
    quat_xyzw = Rotation.from_matrix(rotations.reshape(-1, 3, 3)).as_quat().reshape(*rotations.shape[:2], 4)
    report = check_motion(model, fps, joint_pos, base_pose, urdf, margin)
    np.savez(
        path,
        fps=np.float32(fps),
        dof_names=np.array([*BASE_DOF_NAMES, *JOINT_NAMES]),
        dof_positions=dof_positions.astype(np.float32),
        dof_velocities=dof_velocities.astype(np.float32),
        body_names=np.array(BODY_NAMES),
        body_positions=positions.astype(np.float32),
        body_rotations=quat_xyzw[..., [3, 0, 1, 2]].astype(np.float32),
        body_linear_velocities=linear.astype(np.float32),
        body_angular_velocities=rotvec.astype(np.float32),
        metadata=json.dumps({**metadata, "feasibility": report}),
    )
    return report


def _require_model_of(model: pin.Model, urdf: Path) -> None:
    """Refuse a model whose joint limits or body poses are not those of :func:`load_model` for ``urdf``.

    :func:`write_motion` takes the limit margins and the stored bodies from the model and the torques and the support
    from the URDF: a model of another robot or URDF would mix two robots in one file.
    """
    advice = "pass model=None or load_model(urdf)"
    missing = [name for name in JOINT_NAMES if not model.existJointName(name)]
    missing += [name for name in BODY_NAMES if not model.existFrame(name)]
    if missing:
        raise ValueError(f"The model lacks the joints or bodies {missing} of {Path(urdf).name}: {advice}.")
    expected = load_model(urdf)
    given_limits, expected_limits = np.stack(joint_limits(model)), np.stack(joint_limits(expected))
    differs = ~np.isclose(given_limits, expected_limits, rtol=0.0, atol=1e-9).all(axis=0)
    if differs.any():
        names = [name for name, other in zip(JOINT_NAMES, differs, strict=True) if other]
        raise ValueError(
            f"The model's joint limits (lower, upper, velocity) differ from those of {Path(urdf).name} on {names}:"
            f" {advice}."
        )
    # Every joint turned off zero as well: zero alone would miss a joint axis that differs.
    lower, upper, _ = joint_limits(expected)
    joint_pos = np.stack([np.zeros_like(lower), lower + 0.3 * (upper - lower)])

    def body_poses(of: pin.Model) -> np.ndarray:
        positions, rotations = forward_kinematics(of, joint_pos, np.zeros((len(joint_pos), 3)))
        return np.concatenate([positions, rotations.reshape(*positions.shape[:2], 9)], axis=2)

    moved = ~np.isclose(body_poses(model), body_poses(expected), rtol=0.0, atol=1e-9).all(axis=(0, 2))
    if moved.any():
        names = [name for name, other in zip(BODY_NAMES, moved, strict=True) if other]
        raise ValueError(f"The model's bodies {names} are not where those of {Path(urdf).name} are: {advice}.")


def read_motion(path: Path) -> tuple[float, np.ndarray, np.ndarray, dict]:
    """Frame rate [Hz], joint positions (T, 22) in :data:`JOINT_NAMES` order [rad], base pose (T, 3) and metadata of a
    motion file, for :func:`check_motion`.

    Any file with ``fps``, ``dof_names`` and ``dof_positions`` that holds the base and the upper-body joints is read,
    in any degree-of-freedom order; the metadata is empty when the file has none (or none that is a JSON object):
    the positions are checked all the same, only the check stored in the metadata is lost.

    Raises:
        OSError: The file cannot be opened.
        ValueError: It is no such motion: not an ``.npz`` archive, an entry or a degree of freedom missing, fewer than
            two frames, an fps that is not one finite positive number, or positions that are not finite.
    """
    try:
        loaded = np.load(path, allow_pickle=False)
        # an .npy file loads as one array, which has no entries
        if not isinstance(loaded, np.lib.npyio.NpzFile):
            raise ValueError("not an .npz archive")
        with loaded as data:
            fps = np.asarray(data["fps"], dtype=float)
            names = [str(name) for name in data["dof_names"]]
            positions = np.asarray(data["dof_positions"], dtype=float)
            text = str(data["metadata"]) if "metadata" in data.files else "{}"
    except (KeyError, ValueError, EOFError, zipfile.BadZipFile) as error:
        # np.load opens any file: a text or empty file fails on opening, an archive without an entry on access
        raise ValueError(f"The motion '{path}' cannot be read: {type(error).__name__}: {error}") from error
    try:
        metadata = json.loads(text)
    except json.JSONDecodeError:
        metadata = {}
    if fps.size != 1 or not np.isfinite(fps).all() or float(fps.reshape(())) <= 0.0:
        raise ValueError(f"The motion '{path}' needs one finite fps > 0, not {fps.tolist()}.")
    if positions.ndim != 2 or positions.shape[1] != len(names):
        raise ValueError(
            f"The motion '{path}' has dof_positions of shape {positions.shape} for {len(names)} dof_names."
        )
    missing = [name for name in (*BASE_DOF_NAMES, *JOINT_NAMES) if name not in names]
    if missing:
        raise ValueError(f"The motion '{path}' lacks the degrees of freedom {missing}.")
    if len(positions) < 2:
        raise ValueError(f"The motion '{path}' has {len(positions)} frame(s); its derivatives need at least 2.")
    if not np.isfinite(positions).all():
        raise ValueError(f"The motion '{path}' has positions that are not finite.")
    joint_pos = positions[:, [names.index(name) for name in JOINT_NAMES]]
    base_pose = positions[:, [names.index(name) for name in BASE_DOF_NAMES]]
    return float(fps.reshape(())), joint_pos, base_pose, metadata if isinstance(metadata, dict) else {}


def _by_joint_pattern(table: dict) -> dict:
    """A group-keyed table of ``rby1_drive_data`` re-keyed by each group's joint pattern, for :func:`joint_value`."""
    return {rby1_drive_data.DRIVE_GROUPS[group]: value for group, value in table.items()}


REPEATED_PEAK_TORQUE = _by_joint_pattern(rby1_drive_data.REPEATED_PEAK_TORQUE)
"""Repeated peak torque rating of each joint's gear [N*m] (``rby1_lab.assets.rby1_drive_data``). The URDF effort is
the momentary peak rating (:func:`torque_limit`): a dance may reach it for an instant, but the time spent above the
repeated peak is what wears the gear, so the checks report it."""

DRIVE_PEAK_TORQUE = _by_joint_pattern(rby1_drive_data.DRIVE_PEAK_TORQUE)
"""Joint torque each drive delivers at its firmware current limit [N*m] (``rby1_lab.assets.rby1_drive_data``). It
covers gravity (the controller compensates it with the same current), the links, the rotor and friction."""

DRIVE_ROTOR_INERTIA = _by_joint_pattern(rby1_drive_data.ROTOR_INERTIA)
"""Rotor inertia seen at the joint [kg*m^2] (``rby1_lab.assets.rby1_drive_data``)."""

DRIVE_FRICTION = {
    rby1_drive_data.DRIVE_GROUPS[group]: (coulomb, rby1_drive_data.VISCOUS_FRICTION[group])
    for group, coulomb in rby1_drive_data.COULOMB_FRICTION.items()
}
"""Coulomb [N*m] and viscous [N*m*s/rad] friction of the drives (``rby1_lab.assets.rby1_drive_data``)."""

COULOMB_VELOCITY = 0.02
"""Joint speed over which the drives' Coulomb friction turns from one sign to the other [rad/s]: the friction is
``coulomb * tanh(velocity / COULOMB_VELOCITY)``, a smooth sign, so a torque constraint linearised in the velocity
(the torque shaping stage, ``tools/dance/torque_shaping.py``) has a derivative at rest."""


def joint_value(table: dict, name: str):
    """The value of a joint in a table keyed by name patterns (first pattern that matches).

    Raises:
        KeyError: No pattern of the table matches the joint.
    """
    import re

    for pattern, value in table.items():
        if re.search(pattern, name):
            return value
    raise KeyError(f"No entry for joint '{name}' in a table of the patterns {list(table)}.")


def drive_parameters(names=JOINT_NAMES) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rotor inertia [kg*m^2], Coulomb [N*m] and viscous [N*m*s/rad] friction of the named joints' drives, for
    :func:`drive_torque` (:data:`DRIVE_ROTOR_INERTIA`, :data:`DRIVE_FRICTION`)."""
    rotor = np.array([joint_value(DRIVE_ROTOR_INERTIA, name) for name in names])
    coulomb, viscous = np.array([joint_value(DRIVE_FRICTION, name) for name in names]).T
    return rotor, coulomb, viscous


def drive_torque(
    link: np.ndarray,
    velocity: np.ndarray,
    acceleration: np.ndarray,
    rotor: np.ndarray,
    coulomb: np.ndarray,
    viscous: np.ndarray,
) -> np.ndarray:
    """Torque the drives deliver [N*m]: the link torque the gear passes on, plus what turns the rotor and overcomes
    the friction (:func:`drive_parameters`).

    The one copy of the formula: the retargeter's torque constraint and the motion checks must count the same
    torque. Arrays (..., J) broadcast with parameters (J,).
    """
    return link + rotor * acceleration + viscous * velocity + coulomb * np.tanh(velocity / COULOMB_VELOCITY)


def drive_torques(link_torque: np.ndarray, fps: float, joint_pos: np.ndarray) -> np.ndarray:
    """Torques (T, 22) the drives deliver for a motion: the links' (:func:`link_torques`), the rotors' and friction.

    The joint velocities and accelerations are those of :func:`link_torques` (:func:`joint_derivatives`).
    """
    velocity, acceleration = joint_derivatives(joint_pos, fps)
    return drive_torque(link_torque, velocity, acceleration, *drive_parameters())


def effort_limits(urdf: Path = DEFAULT_URDF) -> dict[str, float]:
    """URDF ``effort`` of every joint [N*m]: the gear's momentary peak torque rating (rby1-sdk, measured-mass URDF).

    The dict is cached per URDF file and shared by every caller: copy it before a change.
    """
    return _effort_limits(Path(urdf).resolve())


@functools.cache
def _effort_limits(urdf: Path) -> dict[str, float]:
    from xml.etree import ElementTree

    return {
        joint.get("name"): float(joint.find("limit").get("effort"))
        for joint in ElementTree.parse(urdf).getroot().findall("joint")
        if joint.find("limit") is not None and joint.find("limit").get("effort") is not None
    }


def torque_limit(name: str, urdf: Path = DEFAULT_URDF) -> float:
    """Momentary peak torque of a joint [N*m]: its URDF effort."""
    return effort_limits(urdf)[name]


def repeated_peak_torque(name: str) -> float:
    """Repeated peak torque rating of a joint's gear [N*m] (:data:`REPEATED_PEAK_TORQUE`)."""
    return joint_value(REPEATED_PEAK_TORQUE, name)


def drive_peak_torque(name: str) -> float:
    """Torque a joint's drive delivers at its current limit [N*m] (:data:`DRIVE_PEAK_TORQUE`)."""
    return joint_value(DRIVE_PEAK_TORQUE, name)


def support_incenter(polygon=SUPPORT_POLYGON) -> np.ndarray:
    """Point of a support triangle that is equally far from its three edges [m]."""
    vertices = np.asarray(polygon, dtype=float)
    if len(vertices) != 3:
        raise ValueError(f"The incenter is defined for a triangle, got {len(vertices)} vertices.")
    # each vertex weighs with the length of the edge opposite to it
    opposite = np.linalg.norm(np.roll(vertices, -1, axis=0) - np.roll(vertices, -2, axis=0), axis=1)
    return opposite @ vertices / opposite.sum()


def support_edge_distances(points: np.ndarray, polygon=SUPPORT_POLYGON) -> np.ndarray:
    """Signed distances (..., E) of points (..., 2) from the edges of a counterclockwise polygon; inside is positive."""
    vertices = np.asarray(polygon, dtype=float)
    edges = np.roll(vertices, -1, axis=0) - vertices
    normals = np.stack([-edges[:, 1], edges[:, 0]], axis=1) / np.linalg.norm(edges, axis=1, keepdims=True)
    return np.einsum("...ed,ed->...e", np.asarray(points)[..., None, :] - vertices, normals)


def load_floating_model(urdf: Path = DEFAULT_URDF) -> pin.Model:
    """Pinocchio model of the robot on a free base, which counts the ``base`` link's mass and motion.

    The model is cached per URDF file and shared by every caller (the torque and support checks among them): copy it
    with ``pin.Model(model)`` before a change, as the retargeter's torque limit does.
    """
    return _load_floating_model(Path(urdf).resolve())


@functools.cache
def _load_floating_model(urdf: Path) -> pin.Model:
    return pin.buildModelFromUrdf(str(urdf), pin.JointModelFreeFlyer())


def support_reaction(
    model: pin.Model, fps: float, joint_pos: np.ndarray, base_pose: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Force and moment the floor puts on the robot to make it move as the motion says, and its center of mass.

    Args:
        model: Free-base model (:func:`load_floating_model`).
        fps: Frame rate [Hz].
        joint_pos: Joint positions (T, 22) in :data:`JOINT_NAMES` order [rad].
        base_pose: Base pose (T, 3): x, y [m] and yaw [rad].

    Returns:
        Force (T, 3) [N] and moment about the base origin, which is on the floor, (T, 3) [N*m], and the center
        of mass (T, 3) [m], all in the base frame.
    """
    data = model.createData()
    q, velocity, acceleration = _floating_motion(model, fps, joint_pos, base_pose)
    num_frames = len(q)
    force, moment, com = np.zeros((num_frames, 3)), np.zeros((num_frames, 3)), np.zeros((num_frames, 3))
    q_base = q.copy()
    q_base[:, :7] = pin.neutral(model)[:7]
    for t in range(num_frames):
        # the generalized force of the free base is the wrench that has to act on it, in its own frame
        wrench = pin.rnea(model, data, q[t], velocity[t], acceleration[t])[:6]
        force[t], moment[t] = wrench[:3], wrench[3:]
        com[t] = pin.centerOfMass(model, data, q_base[t])
    return force, moment, com


def _floating_motion(
    model: pin.Model, fps: float, joint_pos: np.ndarray, base_pose: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Configurations (T, nq), velocities and accelerations (T, nv) of a free-base model following a motion."""
    q_index = [model.joints[model.getJointId(name)].idx_q for name in JOINT_NAMES]
    num_frames, dt = len(joint_pos), 1.0 / fps
    q = np.tile(pin.neutral(model), (num_frames, 1))
    q[:, :2] = base_pose[:, :2]
    yaw = np.asarray(base_pose[:, 2], dtype=float)
    q[:, 3:7] = Rotation.from_rotvec(np.stack([0.0 * yaw, 0.0 * yaw, yaw], axis=1)).as_quat()
    q[:, q_index] = joint_pos

    def steps(start: np.ndarray, end: np.ndarray) -> np.ndarray:
        # on the configuration manifold: the base's rotation is a quaternion
        return np.array([pin.difference(model, q[i], q[j]) for i, j in zip(start, end, strict=True)])

    velocity, acceleration = _derivatives(num_frames, model.nv, dt, steps)
    return q, velocity, acceleration


def _derivatives(num_frames: int, size: int, dt: float, steps) -> tuple[np.ndarray, np.ndarray]:
    """Velocities and accelerations (T, size) of a motion from ``steps(start, end)``, the steps (K, size) from the
    frames ``start`` to the frames ``end`` (index arrays (K,)).

    Central differences inside the motion. At the two ends the velocity is the three-point one-sided difference and
    the acceleration is held from the neighbouring frame: both stay exact for a constant acceleration, where a
    one-sided difference of one-sided velocities counts only 0.5 and 0.75 of it in the first and last two frames. Two
    frames have the velocity of their one step and no acceleration, a single frame neither.
    """
    velocity = np.zeros((num_frames, size))
    acceleration = np.zeros((num_frames, size))
    if num_frames == 2:
        velocity[:] = steps(np.array([0]), np.array([1]))[0] / dt
    if num_frames < 3:
        return velocity, acceleration
    last = num_frames - 1
    inside = np.arange(1, last)
    velocity[1:last] = steps(inside - 1, inside + 1) / (2 * dt)
    first_1, first_2, last_1, last_2 = steps(np.array([0, 0, last, last]), np.array([1, 2, last - 1, last - 2]))
    velocity[0] = (4.0 * first_1 - first_2) / (2.0 * dt)
    velocity[last] = -(4.0 * last_1 - last_2) / (2.0 * dt)
    acceleration = np.gradient(velocity, dt, axis=0)
    acceleration[0], acceleration[last] = acceleration[1], acceleration[last - 1]
    return velocity, acceleration


def joint_derivatives(joint_pos: np.ndarray, fps: float) -> tuple[np.ndarray, np.ndarray]:
    """Joint velocities [rad/s] and accelerations [rad/s^2] (T, J) of a motion: the post-check estimate.

    The derivatives :func:`link_torques` and :func:`check_motion` count (:func:`_derivatives`); the torque shaping
    stage imports them so its check is this one. The speed check of :func:`check_motion` keeps ``np.gradient``, which
    is what :func:`write_motion` stores.
    """
    q = np.asarray(joint_pos, dtype=float)
    return _derivatives(len(q), q.shape[1], 1.0 / fps, lambda i, j: q[j] - q[i])


def one_step_accelerations(joint_pos: np.ndarray, fps: float) -> np.ndarray:
    """Joint accelerations (T, J) of the motion's frame steps, ``(q[t+1] - 2 q[t] + q[t-1]) / dt^2`` [rad/s^2].

    The acceleration of each frame step: what the retargeter's IK limits and what the robot is commanded. The
    post-check estimate (:func:`joint_derivatives`) is its [1, 2, 1] / 4 average inside the motion and lower at a
    short peak. Zero at the first and the last frame.
    """
    q = np.asarray(joint_pos, dtype=float)
    dt = 1.0 / fps
    acceleration = np.zeros_like(q)
    acceleration[1:-1] = (q[2:] - 2.0 * q[1:-1] + q[:-2]) / dt**2
    return acceleration


def link_torques(
    model: pin.Model,
    fps: float,
    joint_pos: np.ndarray,
    base_pose: np.ndarray,
    joint_acceleration: np.ndarray | None = None,
) -> np.ndarray:
    """Joint torques (T, 22) that move the links as the motion says, with gravity and the base's motion [N*m].

    This is what each gear passes on to the links. The rotor inertia and the friction of the drives act before
    the gear and are left out, so the values compare with the gear ratings (:func:`torque_limit`,
    :func:`repeated_peak_torque`) of simulated and recorded motions alike.

    Args:
        model: Free-base model (:func:`load_floating_model`).
        fps: Frame rate [Hz].
        joint_pos: Joint positions (T, 22) in :data:`JOINT_NAMES` order [rad].
        base_pose: Base pose (T, 3): x, y [m] and yaw [rad].
        joint_acceleration: Joint accelerations (T, 22) [rad/s^2] in place of the motion's, e.g.
            :func:`one_step_accelerations`; the base's motion and the velocities stay the motion's.
    """
    data = model.createData()
    v_index = [model.joints[model.getJointId(name)].idx_v for name in JOINT_NAMES]
    q, velocity, acceleration = floating_motion(model, fps, joint_pos, base_pose, joint_acceleration)
    return np.stack([pin.rnea(model, data, q[t], velocity[t], acceleration[t])[v_index] for t in range(len(q))])


def floating_motion(
    model: pin.Model,
    fps: float,
    joint_pos: np.ndarray,
    base_pose: np.ndarray,
    joint_acceleration: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Configurations (T, nq), velocities and accelerations (T, nv) of a free-base model following a motion: the
    states :func:`link_torques` takes the inverse dynamics at, with ``joint_acceleration`` (T, 22) in place of the
    motion's joint accelerations as there. The torque shaping stage linearises the torques at these states."""
    q, velocity, acceleration = _floating_motion(model, fps, joint_pos, base_pose)
    if joint_acceleration is not None:
        v_index = [model.joints[model.getJointId(name)].idx_v for name in JOINT_NAMES]
        acceleration[:, v_index] = joint_acceleration
    return q, velocity, acceleration


TORQUE_ESTIMATORS = ("post_check", "one_step")
"""Joint accelerations :func:`torque_ratios` can take: the motion's (:func:`joint_derivatives`) or its frame steps'
(:func:`one_step_accelerations`). :func:`check_motion` judges the torques under both."""


def torque_ratios(
    fps: float,
    joint_pos: np.ndarray,
    base_pose: np.ndarray,
    urdf: Path = DEFAULT_URDF,
    estimator: str = "post_check",
) -> tuple[np.ndarray, np.ndarray]:
    """Gear and drive torque of every frame over its rating (T, 22) in :data:`JOINT_NAMES` order.

    The gear ratio is the link torque (:func:`link_torques`) over the URDF effort, the momentary peak rating; the
    drive ratio is the drive torque (:func:`drive_torque`) over the torque at the current limit
    (:func:`drive_peak_torque`). Both are magnitudes. The velocities and the base's motion are the same for both
    estimators; only the joint accelerations differ (:data:`TORQUE_ESTIMATORS`).
    """
    link, drive = _estimated_torques(load_floating_model(urdf), fps, joint_pos, base_pose, estimator)
    return np.abs(link) / _gear_ratings(urdf), np.abs(drive) / _drive_ratings()


def _estimated_torques(
    model: pin.Model, fps: float, joint_pos: np.ndarray, base_pose: np.ndarray, estimator: str
) -> tuple[np.ndarray, np.ndarray]:
    """Link and drive torques (T, 22) [N*m] of a motion under one of the :data:`TORQUE_ESTIMATORS`."""
    if estimator not in TORQUE_ESTIMATORS:
        raise ValueError(f"Unknown torque estimator '{estimator}'; known: {list(TORQUE_ESTIMATORS)}.")
    velocity, acceleration = joint_derivatives(joint_pos, fps)
    step = one_step_accelerations(joint_pos, fps) if estimator == "one_step" else None
    link = link_torques(model, fps, joint_pos, base_pose, joint_acceleration=step)
    return link, drive_torque(link, velocity, acceleration if step is None else step, *drive_parameters())


def _gear_ratings(urdf: Path = DEFAULT_URDF) -> np.ndarray:
    """Momentary peak ratings (22,) of the gears [N*m] (:func:`torque_limit`)."""
    return np.array([torque_limit(name, urdf) for name in JOINT_NAMES])


def _drive_ratings() -> np.ndarray:
    """Current-limit torques (22,) of the drives [N*m] (:func:`drive_peak_torque`)."""
    return np.array([drive_peak_torque(name) for name in JOINT_NAMES])


def torque_report(
    torque: np.ndarray,
    fps: float,
    urdf: Path = DEFAULT_URDF,
    top: int = 6,
    drive_torque: np.ndarray | None = None,
    margin: float = TORQUE_MARGIN,
) -> dict:
    """Peak torque against the momentary peak rating and the time above the repeated peak rating, worst joints first.

    With ``drive_torque`` it also gives the drive torque's peaks against the current-limit torque
    (``drive_peak_over_current_limit``, ``drive_peak_n_m``, ``time_above_current_limit_s``) and judges both peaks
    (:func:`torque_judgement`); without it, only the gear figures.

    Args:
        torque: Joint torques (T, 22) in :data:`JOINT_NAMES` order [N*m] (:func:`link_torques`).
        fps: Frame rate of ``torque`` [Hz].
        urdf: URDF whose efforts are the momentary peak ratings.
        top: Number of joints listed.
        drive_torque: Drive torques (T, 22) of the same motion [N*m] (:func:`drive_torques`).
        margin: Fraction of the ratings the judgement keeps free.
    """
    peak = np.abs(torque).max(axis=0)
    momentary = _gear_ratings(urdf)
    repeated = np.array([repeated_peak_torque(name) for name in JOINT_NAMES])
    above = (np.abs(torque) > repeated).sum(axis=0) / fps
    worst = np.argsort(-peak / momentary)[:top]
    report = {
        "peak_over_momentary_rating": {JOINT_NAMES[i]: round(float(peak[i] / momentary[i]), 3) for i in worst},
        "peak_n_m": {JOINT_NAMES[i]: round(float(peak[i]), 1) for i in worst},
        "time_above_repeated_rating_s": {
            JOINT_NAMES[i]: round(float(above[i]), 3) for i in np.argsort(-above)[:top] if above[i] > 0.0
        },
    }
    # drive_torque here is the caller's array, shadowing the formula function: a public keyword (motion_torques.py)
    if drive_torque is None:
        return report
    drive_peak = np.abs(drive_torque).max(axis=0)
    return {
        **report,
        **_drive_figures(drive_torque, fps, top),
        **torque_judgement(peak / momentary, drive_peak / _drive_ratings(), margin),
    }


def _drive_figures(drive_torque: np.ndarray, fps: float, top: int = 6) -> dict:
    """Peak drive torque against the current-limit torque and the time above it, worst joints first."""
    rating = _drive_ratings()
    peak = np.abs(drive_torque).max(axis=0)
    above = (np.abs(drive_torque) > rating).sum(axis=0) / fps
    worst = np.argsort(-peak / rating)[:top]
    return {
        "drive_peak_over_current_limit": {JOINT_NAMES[i]: round(float(peak[i] / rating[i]), 3) for i in worst},
        "drive_peak_n_m": {JOINT_NAMES[i]: round(float(peak[i]), 1) for i in worst},
        "time_above_current_limit_s": {
            JOINT_NAMES[i]: round(float(above[i]), 3) for i in np.argsort(-above)[:top] if above[i] > 0.0
        },
    }


def torque_judgement(gear: np.ndarray, drive: np.ndarray, margin: float = TORQUE_MARGIN) -> dict:
    """Judge peak torque ratios (22,) of the gears (link torque over the momentary rating) and the drives (drive torque
    over the current-limit torque).

    ``within_ratings``: no ratio above 1. ``within_margin``: none above ``1 - margin`` (plus
    :data:`MARGIN_TOLERANCE`). ``over_ratings`` names the joints above 1 with their ratios above it (``gear``,
    ``drive``); ``over_margin`` the other joints above ``1 - margin``. Both list the worst joint first; the booleans
    come from the unrounded ratios.
    """
    gear, drive = np.asarray(gear, dtype=float), np.asarray(drive, dtype=float)
    bound = 1.0 - margin + MARGIN_TOLERANCE
    worst = np.maximum(gear, drive)
    order = np.argsort(-worst, kind="stable")
    return {
        "margin": margin,
        # NaN fails both: a comparison with it is false
        "within_ratings": bool(np.all(worst <= 1.0)),
        "within_margin": bool(np.all(worst <= bound)),
        "over_ratings": {
            JOINT_NAMES[i]: {
                kind: round(float(r[i]), 3) for kind, r in (("gear", gear), ("drive", drive)) if r[i] > 1.0
            }
            for i in order
            if worst[i] > 1.0
        },
        "over_margin": [JOINT_NAMES[i] for i in order if bound < worst[i] <= 1.0],
    }


def _estimate_summary(gear: np.ndarray, drive: np.ndarray, drive_torque: np.ndarray, fps: float, margin: float) -> dict:
    """One acceleration estimate's largest gear and drive ratios with their joints, its drive figures
    (:func:`_drive_figures` of ``drive_torque``) and its judgement (:func:`torque_judgement` of the peak ratios
    ``gear`` and ``drive``)."""
    judgement = torque_judgement(gear, drive, margin)
    del judgement["margin"]
    return {
        "max_gear_ratio": round(float(gear.max()), 3),
        "max_gear_joint": JOINT_NAMES[int(np.argmax(gear))],
        "max_drive_ratio": round(float(drive.max()), 3),
        "max_drive_joint": JOINT_NAMES[int(np.argmax(drive))],
        **_drive_figures(drive_torque, fps),
        **judgement,
    }


def _worse_estimate_judgement(peaks: dict[str, tuple[np.ndarray, np.ndarray]], margin: float) -> dict:
    """:func:`torque_judgement` of the worse of the acceleration estimates, joint by joint.

    ``peaks`` maps each estimate to its peak gear and drive ratios (22,). Each joint is judged on the estimate that
    gives its largest ratio, so ``within_ratings`` and ``within_margin`` hold for every estimate. An ``over_ratings``
    entry lists that estimate's ratios and names it under ``estimate``: the figures of a joint come from one estimate,
    never a mix of two (the others' are in their own blocks).
    """
    names = list(peaks)
    gear = np.stack([gear for gear, _ in peaks.values()])
    drive = np.stack([drive for _, drive in peaks.values()])
    # the first estimate on a tie: the post-check one, whose figures the legacy keys hold
    setter = np.maximum(gear, drive).argmax(axis=0)
    joints = np.arange(len(JOINT_NAMES))
    judgement = torque_judgement(gear[setter, joints], drive[setter, joints], margin)
    for joint, ratios in judgement["over_ratings"].items():
        ratios["estimate"] = names[setter[JOINT_NAMES.index(joint)]]
    return judgement


def support_zmp(
    model: pin.Model, fps: float, joint_pos: np.ndarray, base_pose: np.ndarray, window: float = ZMP_WINDOW
) -> np.ndarray:
    """Zero-moment point of a motion on the floor in the base frame, from the links' motion.

    The support reaction is averaged over ``window`` seconds first, like the dance task averages the reaction it
    measures at the base. Row ``i`` belongs to the window that ends at frame ``i + n - 1``, with ``n`` the frames
    of a window.

    Returns:
        Zero-moment points (T - n + 1, 2) [m].
    """
    force, moment, _ = support_reaction(model, fps, joint_pos, base_pose)
    frames = min(max(int(round(window * fps)), 1), len(force))
    kernel = np.ones(frames) / frames
    force = np.stack([np.convolve(force[:, i], kernel, mode="valid") for i in range(3)], axis=1)
    moment = np.stack([np.convolve(moment[:, i], kernel, mode="valid") for i in range(3)], axis=1)
    return np.stack([-moment[:, 1], moment[:, 0]], axis=1) / force[:, 2:3]


def check_support(
    fps: float, joint_pos: np.ndarray, base_pose: np.ndarray, urdf: Path = DEFAULT_URDF, polygon=SUPPORT_POLYGON
) -> dict:
    """Margin of the motion's zero-moment point and of its center of mass inside the support polygon."""
    model = load_floating_model(urdf)
    zmp = support_zmp(model, fps, joint_pos, base_pose)
    margin = support_edge_distances(zmp, polygon).min(axis=-1)
    com = support_reaction(model, fps, joint_pos, base_pose)[2]
    worst = int(margin.argmin())
    outside = float((margin < 0.0).sum() / fps)
    return {
        "within_tolerance": bool(
            margin[worst] >= REFERENCE_MARGIN_TOLERANCE and outside <= REFERENCE_OUTSIDE_TOLERANCE
        ),
        "min_support_margin_cm": round(float(100.0 * margin[worst]), 2),
        "min_support_margin_at_s": round(float((worst + len(joint_pos) - len(margin)) / fps), 2),
        "outside_support_s": round(outside, 3),
        "within_margin_s": round(float((margin < SUPPORT_MARGIN).sum() / fps), 3),
        "static_com_margin_cm": round(float(100.0 * support_edge_distances(com[:, :2], polygon).min()), 2),
        "com_x_m": {
            "mean": round(float(com[:, 0].mean()), 4),
            "min": round(float(com[:, 0].min()), 4),
            "max": round(float(com[:, 0].max()), 4),
        },
    }


def check_motion(
    model: pin.Model,
    fps: float,
    joint_pos: np.ndarray,
    base_pose: np.ndarray,
    urdf: Path = DEFAULT_URDF,
    margin: float = TORQUE_MARGIN,
) -> dict:
    """Joint-limit margins, peak joint speeds against the URDF limits, joint torques by inverse dynamics (with the
    base's motion) against the gear ratings and the drives' current limits, peak base velocity/acceleration and the
    margin of the zero-moment point inside the support triangle, with their verdict (``verdict``,
    :func:`feasibility_verdict`). ``limits.core_limits_applied`` says whether the core's joint ranges are listed for
    the URDF (:func:`core_limits_listed`): without them the margins are those of the URDF's wider ranges.

    ``torque`` holds the gear figures of the post-check acceleration estimate (:func:`torque_report` without the drive
    torque, the block's keys before the drives were judged), the judgement of the worse estimate joint by joint
    (:func:`_worse_estimate_judgement`: ``margin``, ``within_ratings``, ``within_margin``, ``over_ratings`` with the
    ``estimate`` of each entry, ``over_margin``) and one block per estimate (``post_check``, ``one_step``:
    :data:`TORQUE_ESTIMATORS`) with its largest ratios, its drive figures (``drive_peak_over_current_limit``,
    ``drive_peak_n_m``, ``time_above_current_limit_s``) and its own judgement. ``torque_ratio_p999`` is the legacy
    99.9th percentile of the gear ratios and ``drive_torque_over_current_limit`` the post-check drive peaks, both kept
    for old readers; neither is judged."""
    dt = 1.0 / fps
    lower, upper, velocity_limit = joint_limits(model)
    # the speeds of the stored dof_velocities (write_motion); the accelerations of the torques
    velocity = np.gradient(joint_pos, dt, axis=0)
    acceleration = joint_derivatives(joint_pos, fps)[1]
    floating = load_floating_model(urdf)
    estimates = {name: _estimated_torques(floating, fps, joint_pos, base_pose, name) for name in TORQUE_ESTIMATORS}
    torque, post_drive = estimates["post_check"]
    gear_rating, drive_rating = _gear_ratings(urdf), _drive_ratings()
    peaks = {
        name: (np.abs(link).max(axis=0) / gear_rating, np.abs(drive).max(axis=0) / drive_rating)
        for name, (link, drive) in estimates.items()
    }
    drive = np.abs(post_drive) / drive_rating
    torque_ratio = np.percentile(np.abs(torque), 99.9, axis=0) / gear_rating
    limit_margin = np.minimum(joint_pos - lower, upper - joint_pos).min(axis=0)
    speed = np.abs(velocity).max(axis=0)
    # the band the dance task and the runtime clamp joint targets to (dance_session.py _limits)
    middle, half = 0.5 * (lower + upper), 0.5 * JOINT_LIMIT_FACTOR * (upper - lower)
    outside = np.maximum(joint_pos - (middle + half), (middle - half) - joint_pos).max(axis=0)
    base_velocity_w = np.gradient(base_pose, dt, axis=0)
    yaw = base_pose[:, 2]
    vx = np.cos(yaw) * base_velocity_w[:, 0] + np.sin(yaw) * base_velocity_w[:, 1]
    vy = -np.sin(yaw) * base_velocity_w[:, 0] + np.cos(yaw) * base_velocity_w[:, 1]
    base_acceleration = np.gradient(base_velocity_w, dt, axis=0)
    # mecanum inverse kinematics (rby1-sdk): the fastest wheel turns at (|vx| + |vy| + (Lx + Ly)|wz|) / r
    wheel = (np.abs(vx) + np.abs(vy) + MECANUM_LX_LY * np.abs(base_velocity_w[:, 2])) / MECANUM_RADIUS
    report = {
        "duration_s": round(float(dt * (len(joint_pos) - 1)), 3),
        "min_limit_margin_rad": {name: round(float(m), 4) for name, m in zip(JOINT_NAMES, limit_margin, strict=False)},
        "limit_violations": [name for name, m in zip(JOINT_NAMES, limit_margin, strict=False) if m < 0.0],
        "peak_speed_ratio": {
            name: round(float(s / v), 3) for name, s, v in zip(JOINT_NAMES, speed, velocity_limit, strict=False)
        },
        "torque_ratio_p999": dict(
            sorted(
                ((n, round(float(r), 3)) for n, r in zip(JOINT_NAMES, torque_ratio, strict=False)),
                key=lambda kv: -kv[1],
            )[:6]
        ),
        "torque": {
            # the gear figures of the post-check estimate, the keys of the block before the drives were judged
            **torque_report(torque, fps, urdf),
            **_worse_estimate_judgement(peaks, margin),
            **{
                name: _estimate_summary(gear, drive, estimates[name][1], fps, margin)
                for name, (gear, drive) in peaks.items()
            },
        },
        "drive_torque_over_current_limit": dict(
            sorted(
                ((n, round(float(r), 3)) for n, r in zip(JOINT_NAMES, drive.max(axis=0), strict=True)),
                key=lambda kv: -kv[1],
            )[:6]
        ),
        "peak_joint_acceleration_rad_s2": round(float(np.abs(acceleration).max()), 2),
        "peak_base_velocity": {
            "vx": round(float(np.abs(vx).max()), 3),
            "vy": round(float(np.abs(vy).max()), 3),
            "wz": round(float(np.abs(base_velocity_w[:, 2]).max()), 3),
        },
        "peak_wheel_speed_rad_s": round(float(wheel.max()), 2),
        "peak_base_acceleration": {
            "linear": round(float(np.linalg.norm(base_acceleration[:, :2], axis=1).max()), 3),
            "angular": round(float(np.abs(base_acceleration[:, 2]).max()), 3),
        },
        "support": check_support(fps, joint_pos, base_pose, urdf),
        "limits": {
            "core_limits_applied": core_limits_listed(urdf),
            "runtime_factor": JOINT_LIMIT_FACTOR,
            "outside_runtime_range_rad": {
                JOINT_NAMES[i]: round(float(outside[i]), 4)
                for i in np.argsort(-outside, kind="stable")
                if outside[i] > RANGE_TOLERANCE
            },
        },
        "speed": {
            # unrounded: peak_speed_ratio is rounded to 1e-3, the size of the tolerance
            "within": bool(np.all(speed / velocity_limit <= SPEED_TOLERANCE)),
            "tolerance": SPEED_TOLERANCE,
        },
    }
    report["verdict"] = feasibility_verdict(report)
    return report


def _check_results(block: dict) -> dict[str, bool | None]:
    """Whether each check of :data:`HARD_CHECKS` and :data:`WARNING_CHECKS` passes in a stored ``feasibility`` block;
    None where the block has no figures for it (written before the check existed)."""
    torque = block.get("torque") if isinstance(block.get("torque"), dict) else {}
    limits = block.get("limits") if isinstance(block.get("limits"), dict) else {}
    support = block.get("support") if isinstance(block.get("support"), dict) else {}
    speed = block.get("speed") if isinstance(block.get("speed"), dict) else {}
    results: dict[str, bool | None] = dict.fromkeys((*HARD_CHECKS, *WARNING_CHECKS))
    if "limit_violations" in block:
        results["joint_limits"] = not block["limit_violations"]
    if "within" in speed:
        results["joint_speed"] = bool(speed["within"])
    elif isinstance(block.get("peak_speed_ratio"), dict):
        # a block written before 'speed': its ratios are rounded to 1e-3
        results["joint_speed"] = all(ratio <= SPEED_TOLERANCE for ratio in block["peak_speed_ratio"].values())
    if "within_ratings" in torque:
        results["torque_ratings"] = bool(torque["within_ratings"])
    if "within_margin" in torque:
        # a joint over its ratings fails torque_ratings; the warning is for the joints inside the margin only
        results["torque_margin"] = bool(torque["within_margin"]) or not torque.get("over_margin")
    if "within_tolerance" in support:
        results["support"] = bool(support["within_tolerance"])
    if "outside_runtime_range_rad" in limits:
        results["runtime_range"] = not limits["outside_runtime_range_rad"]
    if "core_limits_applied" in limits:
        results["core_limits"] = bool(limits["core_limits_applied"])
    return results


def feasibility_verdict(block: dict) -> dict:
    """Verdict of a motion's ``feasibility`` block (:func:`check_motion`, or one stored in an older file).

    ``failed`` lists the :data:`HARD_CHECKS` the motion fails, ``warnings`` the :data:`WARNING_CHECKS` it warns
    about, ``not_checked`` the hard checks and ``support`` that the block has no figures for; a warning check without
    figures is left out. ``passed``: nothing failed and nothing left unchecked. Warnings never change it.
    """
    results = _check_results(block)
    failed = [name for name in HARD_CHECKS if results[name] is False]
    # support is only a warning, but a block without it predates the check and passes nothing unseen
    not_checked = [name for name in (*HARD_CHECKS, "support") if results[name] is None]
    return {
        "passed": not failed and not not_checked,
        "failed": failed,
        "warnings": [name for name in WARNING_CHECKS if results[name] is False],
        "not_checked": not_checked,
    }


def verdict_exit_status(verdict: dict, strict: bool = False) -> int:
    """Exit status of a check by its verdict (:func:`feasibility_verdict`): 1 when a hard check failed, with ``strict``
    also when a check warned or was not made; else 0."""
    if verdict["failed"] or (strict and (verdict["warnings"] or verdict["not_checked"])):
        return 1
    return 0


def verdict_summary(verdict: dict) -> str:
    """One line of a verdict: ``passed``, ``failed: torque_ratings; warnings: torque_margin, runtime_range``, ..."""
    parts = ["passed"] if verdict["passed"] else []
    parts += [
        f"{label.replace('_', ' ')}: {', '.join(verdict[label])}"
        for label in ("failed", "not_checked", "warnings")
        if verdict[label]
    ]
    return "; ".join(parts)


def _over_one(ratio: float) -> str:
    """A ratio of an ``over_ratings`` entry: above 1 unrounded, so one that rounds to 1 still reads as above it."""
    return f"{ratio:g}" if ratio > 1.0 else "just above 1"


def _excess_rad(excess: float) -> str:
    """An excess [rad] of a block, rounded to 1e-4 there: one that rounds to zero is still an excess."""
    return f"{excess:g} rad" if excess > 0.0 else "less than 0.0001 rad"


def _ratio_list(over: dict) -> str:
    """``left_arm_0 drive 1.202 gear 1.005, right_arm_3 drive 1.071`` of an ``over_ratings`` dict; an entry of the
    worse-estimate judgement also names its estimate (``(one-step)``)."""
    entries = []
    for joint, ratios in over.items():
        figures = sorted(((kind, r) for kind, r in ratios.items() if kind != "estimate"), key=lambda kv: -kv[1])
        estimate = f" ({ratios['estimate'].replace('_', '-')})" if "estimate" in ratios else ""
        entries.append(f"{joint} " + " ".join(f"{kind} {_over_one(r)}" for kind, r in figures) + estimate)
    return ", ".join(entries)


def _check_message(name: str, block: dict) -> str:
    """What a failed or warned check of a ``feasibility`` block found, in one sentence."""
    torque, limits, support = block.get("torque", {}), block.get("limits", {}), block.get("support", {})
    estimates = [estimator for estimator in TORQUE_ESTIMATORS if isinstance(torque.get(estimator), dict)]
    if name == "joint_limits":
        margins = block.get("min_limit_margin_rad", {})
        joints = ", ".join(f"{joint} by {_excess_rad(-margins.get(joint, 0.0))}" for joint in block["limit_violations"])
        return f"the motion leaves the joint ranges of the model (the core's where they are narrower): {joints}."
    if name == "joint_speed":
        ratios = block.get("peak_speed_ratio", {})
        over = {joint: f"{ratio:g}" for joint, ratio in ratios.items() if ratio > SPEED_TOLERANCE} or {
            # judged unrounded: the rounded ratios do not show an excess smaller than their rounding
            joint: f"just above {SPEED_TOLERANCE:g}"
            for joint, _ in sorted(ratios.items(), key=lambda kv: -kv[1])[:1]
        }
        joints = ", ".join(f"{joint} {ratio}" for joint, ratio in over.items())
        return f"joint speed above the URDF limit (x {SPEED_TOLERANCE:g} allowed): {joints} of the limit."
    if name == "torque_ratings":
        found = "; ".join(
            f"{_ratio_list(torque[estimator]['over_ratings'])} ({estimator.replace('_', '-')} estimate)"
            for estimator in estimates
            if torque[estimator].get("over_ratings")
        )
        return (
            "torque above the gear's momentary rating (gear) or the drive's current-limit torque (drive): "
            f"{found or _ratio_list(torque.get('over_ratings', {}))}."
        )
    if name == "torque_margin":
        bound = 1.0 - torque.get("margin", TORQUE_MARGIN)
        warned = torque.get("over_margin", [])
        # an estimate's over_margin can name a joint that the other estimate puts over a rating: that one fails
        lists = {
            estimator: [joint for joint in torque[estimator].get("over_margin", []) if joint in warned]
            for estimator in estimates
        }
        found = "; ".join(
            f"{', '.join(joints)} ({estimator.replace('_', '-')} estimate)"
            for estimator, joints in lists.items()
            if joints
        )
        return (
            f"torque above {bound:.2f} (+{MARGIN_TOLERANCE:g}) of a rating, inside the margin kept for the controller's"
            f" corrections: {found or ', '.join(warned)}."
        )
    if name == "support":
        # word for word the sentence retargeter users know from its support warning
        return (
            "the reference leaves the support triangle by more than the policy is expected to recover"
            f" ({support.get('min_support_margin_cm')} cm, {support.get('outside_support_s')} s outside)."
        )
    if name == "runtime_range":
        joints = ", ".join(
            f"{joint} by {_excess_rad(excess)}" for joint, excess in limits.get("outside_runtime_range_rad", {}).items()
        )
        return (
            f"the motion leaves the middle {limits.get('runtime_factor', JOINT_LIMIT_FACTOR):.0%} of the joint ranges,"
            f" where the dance task and the runtime clamp the targets: {joints}."
        )
    if name == "core_limits":
        return (
            f"no core joint ranges are listed for the URDF ({CORE_LIMITS_FILE}): the ranges checked are the URDF's,"
            " which can be wider than what the robot's core accepts."
        )
    raise ValueError(f"Unknown check '{name}'; known: {[*HARD_CHECKS, *WARNING_CHECKS]}.")


def verdict_messages(block: dict) -> list[str]:
    """One line per failed, warned and unchecked check of a ``feasibility`` block (:func:`feasibility_verdict`),
    ``failed [check]: ...``, ``warning [check]: ...``, ``not checked [check]: ...``."""
    verdict = feasibility_verdict(block)
    lines = [f"failed [{name}]: {_check_message(name, block)}" for name in verdict["failed"]]
    lines += [f"warning [{name}]: {_check_message(name, block)}" for name in verdict["warnings"]]
    lines += [
        f"not checked [{name}]: the motion's stored check predates it; check the file with"
        " tools/dance/motion_feasibility.py."
        for name in verdict["not_checked"]
    ]
    return lines
