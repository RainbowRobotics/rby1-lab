# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Rotation helpers. Quaternions are ``(x, y, z, w)``, as in the training environment."""

from __future__ import annotations

import math

import numpy as np


def canonical_quaternion(quaternion: np.ndarray) -> np.ndarray:
    """Return the unit quaternion with a non-negative w that represents the same rotation.

    The policy was trained on pose commands with a positive w. A quaternion and its negative are
    the same rotation but different network inputs, so every pose passes through here first.
    """
    quaternion = np.asarray(quaternion, dtype=np.float64)
    norm = float(np.linalg.norm(quaternion))
    if not math.isfinite(norm) or norm < 1.0e-9:
        raise ValueError(f"Not a rotation: quaternion {quaternion.tolist()}.")
    quaternion = quaternion / norm
    return -quaternion if quaternion[3] < 0.0 else quaternion


def quaternion_from_matrix(matrix: np.ndarray) -> np.ndarray:
    """Return the canonical quaternion of a 3x3 rotation matrix."""
    m = np.asarray(matrix, dtype=np.float64)
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0.0:
        s = 2.0 * math.sqrt(trace + 1.0)
        quaternion = [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, 0.25 * s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        quaternion = [0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s]
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        quaternion = [(m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s]
    else:
        s = 2.0 * math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        quaternion = [(m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s, (m[1, 0] - m[0, 1]) / s]
    return canonical_quaternion(np.array(quaternion))


def pose_from_matrix(transform: np.ndarray) -> np.ndarray:
    """Return ``(x, y, z, qx, qy, qz, qw)`` of a 4x4 homogeneous transform."""
    transform = np.asarray(transform, dtype=np.float64)
    return np.concatenate([transform[:3, 3], quaternion_from_matrix(transform[:3, :3])])


def rotation_angle(quaternion_a: np.ndarray, quaternion_b: np.ndarray) -> float:
    """Return the angle of the rotation between two unit quaternions [rad]."""
    dot = abs(float(np.dot(quaternion_a, quaternion_b)))
    return 2.0 * math.acos(min(1.0, dot))


def pose_error_vector(body_pose: np.ndarray, command_pose: np.ndarray) -> np.ndarray:
    """Return the error between a pose command and a body pose as the policy observes it.

    The first three entries are the commanded position minus the body position [m]. The last three
    are the rotation from the body orientation to the commanded orientation as an axis-angle
    vector [rad], expressed in the frame of the poses. This is ``compute_pose_error`` of Isaac Lab.
    """
    bx, by, bz, bw = -body_pose[3], -body_pose[4], -body_pose[5], body_pose[6]  # inverse of the body rotation
    cx, cy, cz, cw = command_pose[3:]
    # rotation error = command * inverse(body)
    x = cw * bx + cx * bw + cy * bz - cz * by
    y = cw * by - cx * bz + cy * bw + cz * bx
    z = cw * bz + cx * by - cy * bx + cz * bw
    w = cw * bw - cx * bx - cy * by - cz * bz
    if w < 0.0:
        x, y, z, w = -x, -y, -z, -w
    half_angle = math.atan2(math.sqrt(x * x + y * y + z * z), w)
    angle = 2.0 * half_angle
    scale = math.sin(half_angle) / angle if abs(angle) > 1.0e-6 else 0.5 - angle * angle / 48.0
    error = np.empty(6)
    error[:3] = command_pose[:3] - body_pose[:3]
    error[3:] = (x / scale, y / scale, z / scale)
    return error


def _quaternion_product(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Return the quaternion of rotation ``b`` followed by rotation ``a``."""
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ]
    )


def _rotate(quaternion: np.ndarray, vector: np.ndarray) -> np.ndarray:
    """Return a vector rotated by a unit quaternion."""
    axis, w = quaternion[:3], quaternion[3]
    cross = np.cross(axis, vector)
    return vector + 2.0 * (w * cross + np.cross(axis, cross))


def pose_in_frame(pose: np.ndarray, frame_pose: np.ndarray) -> np.ndarray:
    """Return a pose expressed in another frame.

    Args:
        pose: Pose ``(x, y, z, qx, qy, qz, qw)`` in a reference frame.
        frame_pose: Pose of the other frame in the same reference frame.
    """
    inverse = np.array([-frame_pose[3], -frame_pose[4], -frame_pose[5], frame_pose[6]])
    position = _rotate(inverse, pose[:3] - frame_pose[:3])
    return np.concatenate([position, canonical_quaternion(_quaternion_product(inverse, pose[3:]))])


def pose_from_frame(pose: np.ndarray, frame_pose: np.ndarray) -> np.ndarray:
    """Return a pose that is given in a frame, expressed in the reference frame of that frame.

    The inverse of :func:`pose_in_frame`.

    Args:
        pose: Pose ``(x, y, z, qx, qy, qz, qw)`` in the frame.
        frame_pose: Pose of the frame in the reference frame.
    """
    position = frame_pose[:3] + _rotate(frame_pose[3:], pose[:3])
    return np.concatenate([position, canonical_quaternion(_quaternion_product(frame_pose[3:], pose[3:]))])


def pose_error(pose_a: np.ndarray, pose_b: np.ndarray) -> tuple[float, float]:
    """Return the distance [m] and the rotation angle [rad] between two poses."""
    return float(np.linalg.norm(pose_a[:3] - pose_b[:3])), rotation_angle(pose_a[3:], pose_b[3:])
