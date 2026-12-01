# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Write and check reference dance motions for the RB-Y1.

A motion file is an ``.npz`` in the format of Isaac Lab's ``MotionLoader`` with the planar base as three
extra degrees of freedom (``base_x``, ``base_y``, ``base_yaw``) and a JSON ``metadata`` entry. Body
positions and rotations come from the robot's URDF through Pinocchio, in the frame the motion is
expressed in (the base's spawn frame). Used by the retargeting tool and the synthetic test motion.

Model M only for now: Pinocchio 3.9 cannot load ``rby1_a_v1.2.urdf`` (a joint limit without effort).
"""

from __future__ import annotations

import functools
import json
import sys
import warnings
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
    report = check_motion(model, fps, joint_pos, base_pose, urdf)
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
(the planned torque shaping stage) has a derivative at rest."""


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
    q, velocity, acceleration = _floating_motion(model, fps, joint_pos, base_pose)
    if joint_acceleration is not None:
        acceleration[:, v_index] = joint_acceleration
    return np.stack([pin.rnea(model, data, q[t], velocity[t], acceleration[t])[v_index] for t in range(len(q))])


TORQUE_ESTIMATORS = ("post_check", "one_step")
"""Joint accelerations :func:`torque_ratios` can take: the motion's (:func:`joint_derivatives`, as
:func:`check_motion`) or its frame steps' (:func:`one_step_accelerations`)."""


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
    if estimator not in TORQUE_ESTIMATORS:
        raise ValueError(f"Unknown torque estimator '{estimator}'; known: {list(TORQUE_ESTIMATORS)}.")
    velocity, acceleration = joint_derivatives(joint_pos, fps)
    step = one_step_accelerations(joint_pos, fps) if estimator == "one_step" else None
    link = link_torques(load_floating_model(urdf), fps, joint_pos, base_pose, joint_acceleration=step)
    drive = drive_torque(link, velocity, acceleration if step is None else step, *drive_parameters())
    gear_rating = np.array([torque_limit(name, urdf) for name in JOINT_NAMES])
    drive_rating = np.array([drive_peak_torque(name) for name in JOINT_NAMES])
    return np.abs(link) / gear_rating, np.abs(drive) / drive_rating


def torque_report(torque: np.ndarray, fps: float, urdf: Path = DEFAULT_URDF, top: int = 6) -> dict:
    """Peak torque against the momentary peak rating and the time above the repeated peak rating, worst joints first.

    Args:
        torque: Joint torques (T, 22) in :data:`JOINT_NAMES` order [N*m] (:func:`link_torques`).
        fps: Frame rate of ``torque`` [Hz].
        urdf: URDF whose efforts are the momentary peak ratings.
        top: Number of joints listed.
    """
    peak = np.abs(torque).max(axis=0)
    momentary = np.array([torque_limit(name, urdf) for name in JOINT_NAMES])
    repeated = np.array([repeated_peak_torque(name) for name in JOINT_NAMES])
    above = (np.abs(torque) > repeated).sum(axis=0) / fps
    worst = np.argsort(-peak / momentary)[:top]
    return {
        "peak_over_momentary_rating": {JOINT_NAMES[i]: round(float(peak[i] / momentary[i]), 3) for i in worst},
        "peak_n_m": {JOINT_NAMES[i]: round(float(peak[i]), 1) for i in worst},
        "time_above_repeated_rating_s": {
            JOINT_NAMES[i]: round(float(above[i]), 3) for i in np.argsort(-above)[:top] if above[i] > 0.0
        },
    }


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
    model: pin.Model, fps: float, joint_pos: np.ndarray, base_pose: np.ndarray, urdf: Path = DEFAULT_URDF
) -> dict:
    """Joint-limit margins, peak joint speeds against the URDF limits, joint torques by inverse dynamics (with the
    base's motion) against the gear ratings, peak base velocity/acceleration and the margin of the zero-moment point
    inside the support triangle. ``limits.core_limits_applied`` says whether the core's joint ranges are listed for
    the URDF (:func:`core_limits_listed`): without them the margins are those of the URDF's wider ranges."""
    dt = 1.0 / fps
    lower, upper, velocity_limit = joint_limits(model)
    # the speeds of the stored dof_velocities (write_motion); the accelerations of the torques
    velocity = np.gradient(joint_pos, dt, axis=0)
    acceleration = joint_derivatives(joint_pos, fps)[1]
    torque = link_torques(load_floating_model(urdf), fps, joint_pos, base_pose)
    drive = np.abs(drive_torques(torque, fps, joint_pos)) / np.array([drive_peak_torque(n) for n in JOINT_NAMES])
    torque_ratio = np.percentile(np.abs(torque), 99.9, axis=0) / np.array([torque_limit(n, urdf) for n in JOINT_NAMES])
    margin = np.minimum(joint_pos - lower, upper - joint_pos).min(axis=0)
    speed = np.abs(velocity).max(axis=0)
    base_velocity_w = np.gradient(base_pose, dt, axis=0)
    yaw = base_pose[:, 2]
    vx = np.cos(yaw) * base_velocity_w[:, 0] + np.sin(yaw) * base_velocity_w[:, 1]
    vy = -np.sin(yaw) * base_velocity_w[:, 0] + np.cos(yaw) * base_velocity_w[:, 1]
    base_acceleration = np.gradient(base_velocity_w, dt, axis=0)
    # mecanum inverse kinematics (rby1-sdk): the fastest wheel turns at (|vx| + |vy| + (Lx + Ly)|wz|) / r
    wheel = (np.abs(vx) + np.abs(vy) + MECANUM_LX_LY * np.abs(base_velocity_w[:, 2])) / MECANUM_RADIUS
    return {
        "duration_s": round(float(dt * (len(joint_pos) - 1)), 3),
        "min_limit_margin_rad": {name: round(float(m), 4) for name, m in zip(JOINT_NAMES, margin, strict=False)},
        "limit_violations": [name for name, m in zip(JOINT_NAMES, margin, strict=False) if m < 0.0],
        "peak_speed_ratio": {
            name: round(float(s / v), 3) for name, s, v in zip(JOINT_NAMES, speed, velocity_limit, strict=False)
        },
        "torque_ratio_p999": dict(
            sorted(
                ((n, round(float(r), 3)) for n, r in zip(JOINT_NAMES, torque_ratio, strict=False)),
                key=lambda kv: -kv[1],
            )[:6]
        ),
        "torque": torque_report(torque, fps, urdf),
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
        "limits": {"core_limits_applied": core_limits_listed(urdf)},
    }
