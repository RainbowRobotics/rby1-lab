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

The dynamics the checks use (derivatives, inverse dynamics, support reaction, zero-moment point, the drive torque
formula) are in ``tools/dance/motion_dynamics.py``, the core's joint ranges in ``rby1_lab.assets.core_joint_limits``;
every name of the dynamics module and the core-range functions stay importable from here.

Model M only for now: Pinocchio 3.9 cannot load ``rby1_a_v1.2.urdf`` (a joint limit without effort).
"""

from __future__ import annotations

import functools
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pinocchio as pin
from scipy.spatial.transform import Rotation

# The installed rby1_lab wins over this tree's src: a copy of tools/ that shares the venv reads the installed
# checkout's drive data and core ranges unless PYTHONPATH=<copy>/src is set.
try:
    from rby1_lab.assets import core_joint_limits as core_ranges
    from rby1_lab.assets import rby1_drive_data, rby1_models
except ModuleNotFoundError:
    # a checkout without the package installed: all three are standard-library files in its source tree
    sys.path.append(str(Path(__file__).resolve().parents[2] / "src"))
    from rby1_lab.assets import core_joint_limits as core_ranges
    from rby1_lab.assets import rby1_drive_data, rby1_models

# A sibling module, on the path with this one. The names this module does not use are imported for the callers that
# import them from motion_io (retargeter, torque shaping, tests).
from motion_dynamics import (  # noqa: F401
    COULOMB_VELOCITY,
    JOINT_NAMES,
    SUPPORT_POLYGON,
    ZMP_WINDOW,
    _derivatives,
    _floating_motion,
    drive_torque,
    floating_motion,
    joint_derivatives,
    link_torques,
    one_step_accelerations,
    support_edge_distances,
    support_incenter,
    support_reaction,
    support_zmp,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_URDF = PROJECT_ROOT / "src/rby1_lab/assets/data/robots/rby1/urdf/rby1_m_v1.2.urdf"
"""URDF used for the forward kinematics of the keypoints."""

BASE_DOF_NAMES = ("base_x", "base_y", "base_yaw")

MECANUM_LX_LY = 0.49
MECANUM_RADIUS = 0.076
"""Model M mecanum base: Lx + Ly [m] and wheel radius [m] (URDF ``<mobile>``)."""

WHEEL_SPEED_LIMIT = 180.0 * 2.0 * np.pi / 60.0
"""Wheel speed limit of the dance [rad/s]: 180 rpm (user choice 2026-11-03; the manual's motor maximum is 150 rpm)."""

SUPPORT_MARGIN = 0.05
"""Distance from the polygon's edges below which the dance task penalizes the zero-moment point [m]."""

COM_TARGET_X = 0.06
"""Where a dance holds the center of mass, ahead of the base origin [m]: the retargeter's ``--com-target-x``, which
counts the upper body and the base link and leaves out the wheels unless ``--com-wheels``; without it the whole robot's
center of mass sits about 3.7 mm behind the target. The point of the support triangle that is equally far from its edges
(:func:`support_incenter`) is at 0.092, but the upper body is 73 of the robot's 173 kg and torso_1 alone carries it
forward: on the measured-mass URDF 1.7 N*m per millimeter of the whole robot's center of mass (1.6 per millimeter of
the target without ``--com-wheels``), 150 N*m at the dance stance and 205 N*m with the whole center of mass at 0.092,
against its momentary rating of 647 N*m (repeated 333; :data:`DANCE_STANCE`).

The value was chosen on 2026-11-10 (user choice) against the URDF of that time, whose torso_1 effort was 270 N*m:
189 N*m standing still at 0.092 and 113 % of that limit in the 'Catch Catch' clip; at 0.06 that clip reached 97 % and
its reference still left the triangle for a quarter of a second, which the policy removes with the base."""

REFERENCE_MARGIN_TOLERANCE = -0.08
"""Lowest margin of a reference motion's zero-moment point that is left to the policy [m]: a reference may leave
the support triangle by this much, the policy moves the base to stay inside."""

REFERENCE_OUTSIDE_TOLERANCE = 0.5
"""Longest time a reference motion's zero-moment point may spend outside the support triangle [s]."""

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
(:data:`SUPPORT_POLYGON`), whose rear narrows to a point. Of the robot's 173 kg the base link carries 90 kg 5.4 cm
behind the origin and the four wheels 10 kg at it, so in the ready pose the whole center of mass sits 2.7 cm behind
it, 9.5 cm from the triangle's slanted edges. Here it is 5.9 cm ahead (about :data:`COM_TARGET_X`) and 3 cm lower,
13.4 cm from those edges and 18.4 cm from the front one. Standing still it withstands 4.0 m/s^2 braking, 6.5
forward, 3.2 sideways and 2.9 in the worst direction (forward and sideways at once); the ready pose 1.9. Gravity holds
torso_1 at 150 N*m of its momentary rating of 647 (repeated 333); every further centimeter toward the triangle's
center (9.2 cm ahead) costs 17 N*m.

These are the statics of the measured-mass URDF (assets of 2026-11-27; a test pins the mass, torso_1, the center of
mass and the cost). The stance was chosen on 2026-11-10 on the URDF of that time (rby1-sdk 610870a): a 163 kg robot,
torso_1 at 141 of 270 N*m, 16 N*m per centimeter."""

REFERENCE_BASE_VELOCITY = (1.5, 1.5, 6.0)
"""Body-frame velocity a reference motion's base path keeps to [m/s, m/s, rad/s] (:func:`limit_base_path`): the dance
task's command limit (``dance_env_cfg.BASE_VELOCITY_LIMIT``, a test keeps them equal). A tuple, so the retargeter's
metadata ``args`` stay what they were."""

REFERENCE_BASE_ACCELERATION = (3.0, 3.0, 12.0)
"""Body-frame acceleration a reference motion's base path keeps to [m/s^2, m/s^2, rad/s^2] (:func:`limit_base_path`).
Not the dance task's command limit (``dance_env_cfg.BASE_ACCELERATION_LIMIT``, 4, 4, 12), which bounds what the
policy commands; the reference keeps within it (a test checks that)."""

COMMAND_BASE_ACCELERATION = (4.0, 4.0, 12.0)
"""Body-frame acceleration the base is commanded within [m/s^2, m/s^2, rad/s^2]: the dance task's
``dance_env_cfg.BASE_ACCELERATION_LIMIT`` (a test keeps them equal). The support shaping stage
(``support_shaping.py``) may use what :data:`REFERENCE_BASE_ACCELERATION` leaves of it."""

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


CORE_LIMITS_FILE = core_ranges.CORE_LIMITS_FILE
"""File next to the URDF copies with the ranges the robot's core enforces where they are narrower than the copies'
(``rby1_lab.assets.core_joint_limits``)."""


def core_joint_limits(urdf: Path = DEFAULT_URDF) -> dict[str, tuple[float, float]]:
    """Ranges [rad] the robot's core enforces where they are narrower than the URDF's (empty if none are listed).

    The reader every tool shares (``rby1_lab.assets.core_joint_limits``), with this module's URDF as the default. A
    URDF that :data:`CORE_LIMITS_FILE` does not list warns once (:func:`core_limits_listed`). The dict is cached per
    URDF file and shared by every caller: copy it before a change.
    """
    return core_ranges.core_joint_limits(urdf)


def core_limits_listed(urdf: Path = DEFAULT_URDF) -> bool:
    """Whether :data:`CORE_LIMITS_FILE` next to the URDF lists it, so :func:`load_model` keeps to the core's ranges."""
    return core_ranges.core_limits_listed(urdf)


def load_model(urdf: Path = DEFAULT_URDF) -> pin.Model:
    """Fixed-base Pinocchio model of the robot (wheels included as joints), with the ranges the robot enforces.

    The reference URDF can be newer than the robot's core: where the core's ranges are narrower, motions must keep
    to them (:func:`core_joint_limits`, narrowed as every tool that loads the URDF does).
    """
    return core_ranges.apply_core_joint_limits(pin.buildModelFromUrdf(str(urdf)), urdf)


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
        metadata: Free-form description (source, song, segment, sync offset). The entries ``robot_model`` (the
            hardware version of ``urdf``, ``rby1_models.motion_model_record``: the dance task refuses a motion of
            another version) and ``feasibility`` are set here.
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
        metadata=json.dumps(
            {
                **metadata,
                rby1_models.MOTION_MODEL_ENTRY: rby1_models.motion_model_record(urdf),
                "feasibility": report,
            }
        ),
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


def motion_urdf(metadata: dict, urdf: str | Path | None = None) -> Path:
    """The robot description a tool reads a motion file with: ``urdf`` if one is given, else the copy of the hardware
    version the motion was made for (its metadata ``robot_model``; Model M v1.2 for a motion that names none).

    A tool that defaulted to one version would check a motion of another against the wrong joint ranges and ratings,
    and one that writes the motion again would record it as that version's.

    Raises:
        ValueError: The motion names a model the registry does not have.
    """
    return Path(urdf) if urdf is not None else rby1_models.motion_model(metadata).urdf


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
repeated peak is what wears the gear, so the checks report it.

This table and the three below are Model M v1.2's, the model of :data:`DEFAULT_URDF`. The functions of this module
take the tables of the URDF they are given (:func:`drive_tables`)."""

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


def drive_tables(urdf: Path = DEFAULT_URDF) -> rby1_models.DriveTables:
    """Drive tables of the hardware version a URDF is of, by its file name (``rby1_lab.assets.rby1_models``).

    A URDF that is no registered model's copy takes Model M v1.2's with a warning, the tables every URDF took before
    the versions were told apart.
    """
    return rby1_models.model_for_urdf(urdf).drive


def _group_value(table, name: str):
    """The value of a joint in a table keyed by drive group (:class:`rby1_models.DriveTables`).

    Raises:
        KeyError: The joint has no drive group (a wheel, a finger).
    """
    return table[rby1_drive_data.drive_group(name)]


COMMAND_ACCELERATION_LIMIT = rby1_drive_data.ACCELERATION_LIMIT
"""Acceleration limit the robot is commanded with, by joint pattern [rad/s^2] (``rby1_lab.assets.rby1_drive_data``)."""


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


def drive_parameters(names=JOINT_NAMES, *, urdf: Path = DEFAULT_URDF) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rotor inertia [kg*m^2], Coulomb [N*m] and viscous [N*m*s/rad] friction of the named joints' drives, for
    :func:`drive_torque`, from the tables of the URDF's hardware version (:func:`drive_tables`)."""
    tables = drive_tables(urdf)
    rotor = np.array([_group_value(tables.rotor_inertia, name) for name in names])
    coulomb = np.array([_group_value(tables.coulomb_friction, name) for name in names])
    viscous = np.array([_group_value(tables.viscous_friction, name) for name in names])
    return rotor, coulomb, viscous


def drive_torques(link_torque: np.ndarray, fps: float, joint_pos: np.ndarray, urdf: Path = DEFAULT_URDF) -> np.ndarray:
    """Torques (T, 22) the drives deliver for a motion: the links' (:func:`link_torques`), the rotors' and friction.

    The joint velocities and accelerations are those of :func:`link_torques` (:func:`joint_derivatives`); the drives
    are those of the URDF's hardware version (:func:`drive_parameters`).
    """
    velocity, acceleration = joint_derivatives(joint_pos, fps)
    return drive_torque(link_torque, velocity, acceleration, *drive_parameters(urdf=urdf))


def effort_limits(urdf: Path = DEFAULT_URDF) -> dict[str, float]:
    """URDF ``effort`` of every joint [N*m]: the gear's momentary peak torque rating (rby1-sdk, measured-mass URDF).

    On torso_3-5 the URDF's 232.3 equals the drive's current-limit torque (:data:`DRIVE_PEAK_TORQUE`), so there the
    gear and the drive checks share one limit. The dict is cached per URDF file and shared by every caller: copy it
    before a change.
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


def repeated_peak_torque(name: str, urdf: Path = DEFAULT_URDF) -> float | None:
    """Repeated peak torque rating of a joint's gear [N*m] in the tables of the URDF's hardware version
    (:func:`drive_tables`); None where no rating is known (the wrist of Model M v1.3)."""
    return _group_value(drive_tables(urdf).repeated_peak_torque, name)


def drive_peak_torque(name: str, urdf: Path = DEFAULT_URDF) -> float:
    """Torque a joint's drive delivers at its current limit [N*m] in the tables of the URDF's hardware version
    (:func:`drive_tables`)."""
    return _group_value(drive_tables(urdf).drive_peak_torque, name)


def load_floating_model(urdf: Path = DEFAULT_URDF) -> pin.Model:
    """Pinocchio model of the robot on a free base, which counts the ``base`` link's mass and motion.

    The model is cached per URDF file and shared by every caller (the torque and support checks among them): copy it
    with ``pin.Model(model)`` before a change, as the retargeter's torque limit does.
    """
    return _load_floating_model(Path(urdf).resolve())


@functools.cache
def _load_floating_model(urdf: Path) -> pin.Model:
    return pin.buildModelFromUrdf(str(urdf), pin.JointModelFreeFlyer())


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
    link, drive = _estimated_torques(load_floating_model(urdf), fps, joint_pos, base_pose, estimator, urdf)
    return np.abs(link) / _gear_ratings(urdf), np.abs(drive) / _drive_ratings(urdf)


def _estimated_torques(
    model: pin.Model,
    fps: float,
    joint_pos: np.ndarray,
    base_pose: np.ndarray,
    estimator: str,
    urdf: Path = DEFAULT_URDF,
) -> tuple[np.ndarray, np.ndarray]:
    """Link and drive torques (T, 22) [N*m] of a motion under one of the :data:`TORQUE_ESTIMATORS`, with the drives
    of the hardware version of ``urdf``, the file ``model`` was built from."""
    if estimator not in TORQUE_ESTIMATORS:
        raise ValueError(f"Unknown torque estimator '{estimator}'; known: {list(TORQUE_ESTIMATORS)}.")
    velocity, acceleration = joint_derivatives(joint_pos, fps)
    step = one_step_accelerations(joint_pos, fps) if estimator == "one_step" else None
    link = link_torques(model, fps, joint_pos, base_pose, joint_acceleration=step)
    drives = drive_parameters(urdf=urdf)
    return link, drive_torque(link, velocity, acceleration if step is None else step, *drives)


def _gear_ratings(urdf: Path = DEFAULT_URDF) -> np.ndarray:
    """Momentary peak ratings (22,) of the gears [N*m] (:func:`torque_limit`)."""
    return np.array([torque_limit(name, urdf) for name in JOINT_NAMES])


def _drive_ratings(urdf: Path = DEFAULT_URDF) -> np.ndarray:
    """Current-limit torques (22,) of the drives [N*m] (:func:`drive_peak_torque`)."""
    return np.array([drive_peak_torque(name, urdf) for name in JOINT_NAMES])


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
    (:func:`torque_judgement`); without it, only the gear figures. Joints whose gear has no known repeated rating
    (:func:`repeated_peak_torque`) are named under ``repeated_rating_unknown`` and have no time above it; the key is
    absent when every joint has one.

    Args:
        torque: Joint torques (T, 22) in :data:`JOINT_NAMES` order [N*m] (:func:`link_torques`).
        fps: Frame rate of ``torque`` [Hz].
        urdf: URDF whose efforts are the momentary peak ratings and whose hardware version gives the other ratings.
        top: Number of joints listed.
        drive_torque: Drive torques (T, 22) of the same motion [N*m] (:func:`drive_torques`).
        margin: Fraction of the ratings the judgement keeps free.
    """
    peak = np.abs(torque).max(axis=0)
    momentary = _gear_ratings(urdf)
    ratings = [repeated_peak_torque(name, urdf) for name in JOINT_NAMES]
    # a joint without a rating is never above it: inf keeps it out of the times, and it is named below instead
    repeated = np.array([np.inf if rating is None else rating for rating in ratings])
    above = (np.abs(torque) > repeated).sum(axis=0) / fps
    worst = np.argsort(-peak / momentary)[:top]
    report = {
        "peak_over_momentary_rating": {JOINT_NAMES[i]: round(float(peak[i] / momentary[i]), 3) for i in worst},
        "peak_n_m": {JOINT_NAMES[i]: round(float(peak[i]), 1) for i in worst},
        "time_above_repeated_rating_s": {
            JOINT_NAMES[i]: round(float(above[i]), 3) for i in np.argsort(-above)[:top] if above[i] > 0.0
        },
    }
    unrated = [name for name, rating in zip(JOINT_NAMES, ratings, strict=True) if rating is None]
    if unrated:
        report["repeated_rating_unknown"] = unrated
    # drive_torque here is the caller's array, shadowing the formula function: a public keyword (motion_torques.py)
    if drive_torque is None:
        return report
    drive_peak = np.abs(drive_torque).max(axis=0)
    return {
        **report,
        **_drive_figures(drive_torque, fps, top, urdf),
        **torque_judgement(peak / momentary, drive_peak / _drive_ratings(urdf), margin),
    }


def _drive_figures(drive_torque: np.ndarray, fps: float, top: int = 6, urdf: Path = DEFAULT_URDF) -> dict:
    """Peak drive torque against the current-limit torque and the time above it, worst joints first."""
    rating = _drive_ratings(urdf)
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


def _estimate_summary(
    gear: np.ndarray, drive: np.ndarray, drive_torque: np.ndarray, fps: float, margin: float, urdf: Path = DEFAULT_URDF
) -> dict:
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
        **_drive_figures(drive_torque, fps, urdf=urdf),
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
    for old readers; neither is judged.

    The statistics: joint-limit margins, speeds and accelerations are extremes over every frame; the ``support``
    margins of the zero-moment point are taken over its :data:`ZMP_WINDOW` averages (:func:`check_support`,
    :func:`support_zmp`), the static center-of-mass margin over every frame. ``peak_speed_ratio`` takes the
    speeds ``write_motion`` stores (``np.gradient``); ``peak_joint_acceleration_rad_s2`` and the post-check torques the
    post-check derivatives (:func:`joint_derivatives`, the end frames' acceleration held from their neighbours); the
    one-step torques the frame steps (:func:`one_step_accelerations`). The per-joint dicts of torque ratios, N*m and
    seconds list at most six joints, worst first; ``over_ratings`` and ``over_margin`` list every joint they name."""
    dt = 1.0 / fps
    lower, upper, velocity_limit = joint_limits(model)
    # the speeds of the stored dof_velocities (write_motion); the accelerations of the torques
    velocity = np.gradient(joint_pos, dt, axis=0)
    acceleration = joint_derivatives(joint_pos, fps)[1]
    floating = load_floating_model(urdf)
    estimates = {
        name: _estimated_torques(floating, fps, joint_pos, base_pose, name, urdf) for name in TORQUE_ESTIMATORS
    }
    torque, post_drive = estimates["post_check"]
    gear_rating, drive_rating = _gear_ratings(urdf), _drive_ratings(urdf)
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
                name: _estimate_summary(gear, drive, estimates[name][1], fps, margin, urdf)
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
