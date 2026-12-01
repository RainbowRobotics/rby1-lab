# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Write and check reference dance motions for the RB-Y1.

A motion file is an ``.npz`` in the format of Isaac Lab's ``MotionLoader`` with the planar base as three
extra degrees of freedom (``base_x``, ``base_y``, ``base_yaw``) and a JSON ``metadata`` entry. Body
positions and rotations come from the robot's URDF through Pinocchio, in the frame the motion is
expressed in (the base's spawn frame). Used by the retargeting tool and the synthetic test motion.
"""

from __future__ import annotations

import functools
import json
from pathlib import Path

import numpy as np
import pinocchio as pin
from scipy.spatial.transform import Rotation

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


CORE_LIMITS_FILE = "core_joint_limits.json"
"""File next to the URDF copies with the ranges the robot's core enforces where they are narrower than the copies'
(written by ``tools/assets/build_rby1_usd.py``)."""


@functools.cache
def core_joint_limits(urdf: Path = DEFAULT_URDF) -> dict[str, tuple[float, float]]:
    """Ranges [rad] the robot's core enforces where they are narrower than the URDF's (empty if none are listed)."""
    path = Path(urdf).parent / CORE_LIMITS_FILE
    if not path.exists():
        return {}
    limits = json.loads(path.read_text())["limits"].get(Path(urdf).name, {})
    return {name: (float(lower), float(upper)) for name, (lower, upper) in limits.items()}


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
        model: Pinocchio model; loaded from ``urdf`` if None.
        urdf: URDF of the robot, for the free-base model of the support check.
    """
    model = load_model(urdf) if model is None else model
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


REPEATED_PEAK_TORQUE = {
    "torso_[0-2]": 333.0,
    "torso_[3-5]": 157.0,
    "arm_[0-2]": 54.0,
    "arm_3": 28.0,
    "arm_[4-6]": 19.0,
    "head": 19.0,
}
"""Repeated peak torque rating of each joint's gear [N*m] (KSF-32/25/17/14-100 and KCD-14-100, Model v1.2). The URDF
effort is the momentary peak rating (:func:`torque_limit`): a dance may reach it for an instant, but the time spent
above the repeated peak is what wears the gear, so the checks report it."""


DRIVE_PEAK_TORQUE = {
    "torso_[0-2]": 697.0,
    "torso_[3-5]": 232.3,
    "arm_[0-2]": 141.4,
    "arm_3": 90.9,
    "arm_[4-5]": 38.5,
    "arm_6": 33.1,
    "head": 38.5,
}
"""Joint torque each drive delivers at its firmware current limit (46/23/14/9/7/4 A) [N*m]: current times the core's
torque constant times the gear ratio, without the gear's efficiency. It covers gravity (the controller compensates it
with the same current), the links, the rotor and friction."""

DRIVE_ROTOR_INERTIA = {
    "torso_[0-2]": 11.5,
    "torso_[3-5]": 2.5,
    "arm_[0-2]": 1.00397,
    "arm_3": 0.50,
    "arm_[4-5]": 0.118914,
    "arm_6": 0.303734,
    "head": 0.10867,
}
"""Rotor inertia seen at the joint [kg*m^2]: the dance actuators' armature (``rby1_lab.assets.robots.rby1``,
``_DANCE_ACTUATORS``; a test keeps the two equal)."""

DRIVE_FRICTION = {
    "torso_[0-2]": (19.0, 40.0),
    "torso_[3-5]": (7.97434, 25.0),
    "arm_[0-2]": (3.33369, 6.92762),
    "arm_3": (2.1804, 4.65157),
    "arm_[4-5]": (1.63119, 3.46067),
    "arm_6": (4.03049, 3.13564),
    "head": (1.61256, 9.1138),
}
"""Coulomb [N*m] and viscous [N*m*s/rad] friction of the drives, as the dance actuators have them."""


def joint_value(table: dict, name: str):
    """The value of a joint in a table keyed by name patterns (first pattern that matches)."""
    import re

    return next(v for k, v in table.items() if re.search(k, name))


def drive_torques(link_torque: np.ndarray, fps: float, joint_pos: np.ndarray) -> np.ndarray:
    """Torques (T, 22) the drives deliver for a motion: the links' (:func:`link_torques`), the rotors' and friction."""
    velocity = np.gradient(joint_pos, 1.0 / fps, axis=0)
    acceleration = np.gradient(velocity, 1.0 / fps, axis=0)
    rotor = np.array([joint_value(DRIVE_ROTOR_INERTIA, n) for n in JOINT_NAMES])
    coulomb, viscous = np.array([joint_value(DRIVE_FRICTION, n) for n in JOINT_NAMES]).T
    return link_torque + rotor * acceleration + viscous * velocity + coulomb * np.tanh(velocity / 0.02)


@functools.cache
def effort_limits(urdf: Path = DEFAULT_URDF) -> dict[str, float]:
    """URDF ``effort`` of every joint [N*m]: the gear's momentary peak torque rating (rby1-sdk, measured-mass URDF)."""
    from xml.etree import ElementTree

    return {
        joint.get("name"): float(joint.find("limit").get("effort"))
        for joint in ElementTree.parse(urdf).getroot().findall("joint")
        if joint.find("limit") is not None and joint.find("limit").get("effort") is not None
    }


def torque_limit(name: str, urdf: Path = DEFAULT_URDF) -> float:
    """Momentary peak torque of a joint [N*m]: its URDF effort."""
    return effort_limits(Path(urdf))[name]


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


@functools.cache
def load_floating_model(urdf: Path = DEFAULT_URDF) -> pin.Model:
    """Pinocchio model of the robot on a free base, which counts the ``base`` link's mass and motion."""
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
    velocity = np.zeros((num_frames, model.nv))
    for t in range(num_frames):
        before, after = max(t - 1, 0), min(t + 1, num_frames - 1)
        if after > before:
            velocity[t] = pin.difference(model, q[before], q[after]) / ((after - before) * dt)
    acceleration = np.gradient(velocity, dt, axis=0) if num_frames > 1 else np.zeros_like(velocity)
    return q, velocity, acceleration


def link_torques(model: pin.Model, fps: float, joint_pos: np.ndarray, base_pose: np.ndarray) -> np.ndarray:
    """Joint torques (T, 22) that move the links as the motion says, with gravity and the base's motion [N*m].

    This is what each gear passes on to the links. The rotor inertia and the friction of the drives act before
    the gear and are left out, so the values compare with the gear ratings (:func:`torque_limit`,
    :func:`repeated_peak_torque`) of simulated and recorded motions alike.

    Args:
        model: Free-base model (:func:`load_floating_model`).
        fps: Frame rate [Hz].
        joint_pos: Joint positions (T, 22) in :data:`JOINT_NAMES` order [rad].
        base_pose: Base pose (T, 3): x, y [m] and yaw [rad].
    """
    data = model.createData()
    v_index = [model.joints[model.getJointId(name)].idx_v for name in JOINT_NAMES]
    q, velocity, acceleration = _floating_motion(model, fps, joint_pos, base_pose)
    return np.stack([pin.rnea(model, data, q[t], velocity[t], acceleration[t])[v_index] for t in range(len(q))])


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
    inside the support triangle."""
    dt = 1.0 / fps
    lower, upper, velocity_limit = joint_limits(model)
    velocity = np.gradient(joint_pos, dt, axis=0)
    acceleration = np.gradient(velocity, dt, axis=0)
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
    }
