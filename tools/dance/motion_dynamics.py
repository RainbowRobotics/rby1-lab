# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Dynamics of reference dance motions for the RB-Y1: derivatives, inverse dynamics, support reaction, drive torque.

The functions take a motion as arrays (joint positions (T, 22) in :data:`JOINT_NAMES` order, base pose (T, 3)) and a
Pinocchio model where they need one; they read no file, hold no drive table and judge nothing. The free-base model
(``motion_io.load_floating_model``), the drive parameters (``motion_io.drive_parameters``), the ratings and the checks
of a motion (``motion_io.check_motion``) are in ``tools/dance/motion_io.py``. It imports every name of this module, so
callers import them from either.

The constants the functions read (the joint order of their arrays, the support triangle, the zero-moment point's
window, the friction's sign speed) are defined here: this module imports nothing of ``motion_io``, which imports it.
"""

from __future__ import annotations

import numpy as np
import pinocchio as pin
from scipy.spatial.transform import Rotation

JOINT_NAMES = (
    *(f"torso_{i}" for i in range(6)),
    *(f"right_arm_{i}" for i in range(7)),
    *(f"left_arm_{i}" for i in range(7)),
    "head_0",
    "head_1",
)
"""Upper-body joints of a motion, in the robot's order."""

SUPPORT_POLYGON = ((0.243, -0.245), (0.243, 0.245), (-0.247, 0.0))
"""Support polygon of Model M in the base frame [m], counterclockwise: the two front wheel contacts and the
middle of the rear axle. The same triangle as the dance task's ``SUPPORT_POLYGON`` (a test keeps them equal)."""

ZMP_WINDOW = 0.048
"""Moving average of the support reaction before the zero-moment point is taken [s], as in the dance task."""

COULOMB_VELOCITY = 0.02
"""Joint speed over which the drives' Coulomb friction turns from one sign to the other [rad/s]: the friction is
``coulomb * tanh(velocity / COULOMB_VELOCITY)``, a smooth sign, so a torque constraint linearised in the velocity
(the torque shaping stage, ``tools/dance/torque_shaping.py``) has a derivative at rest."""


def drive_torque(
    link: np.ndarray,
    velocity: np.ndarray,
    acceleration: np.ndarray,
    rotor: np.ndarray,
    coulomb: np.ndarray,
    viscous: np.ndarray,
) -> np.ndarray:
    """Torque the drives deliver [N*m]: the link torque the gear passes on, plus what turns the rotor and overcomes
    the friction (:func:`motion_io.drive_parameters`).

    The one copy of the formula: the retargeter's torque constraint and the motion checks must count the same
    torque. Arrays (..., J) broadcast with parameters (J,).
    """
    return link + rotor * acceleration + viscous * velocity + coulomb * np.tanh(velocity / COULOMB_VELOCITY)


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


def support_reaction(
    model: pin.Model, fps: float, joint_pos: np.ndarray, base_pose: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Force and moment the floor puts on the robot to make it move as the motion says, and its center of mass.

    Args:
        model: Free-base model (:func:`motion_io.load_floating_model`).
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

    The derivatives :func:`link_torques` and :func:`motion_io.check_motion` count (:func:`_derivatives`); the torque
    shaping stage imports them so its check is this one. The speed check of :func:`motion_io.check_motion` keeps
    ``np.gradient``, which is what :func:`motion_io.write_motion` stores.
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
    the gear and are left out, so the values compare with the gear ratings (:func:`motion_io.torque_limit`,
    :func:`motion_io.repeated_peak_torque`) of simulated and recorded motions alike.

    Args:
        model: Free-base model (:func:`motion_io.load_floating_model`).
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
