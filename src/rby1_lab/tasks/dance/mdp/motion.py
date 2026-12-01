# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Reference motion of a dance: joint trajectories, base path and keypoints, sampled per environment.

The file format is the one of Isaac Lab's ``MotionLoader`` (``isaaclab_tasks.contrib.humanoid_amp``):
``fps``, ``dof_names``, ``dof_positions``, ``dof_velocities``, ``body_names``, ``body_positions``,
``body_rotations`` (w, x, y, z), ``body_linear_velocities`` and ``body_angular_velocities``, so its
viewer can play the files. The degrees of freedom are the robot's joints plus the planar base
(:data:`BASE_DOF_NAMES`): the pose of ``base`` in the frame the motion is expressed in. This loader
keeps everything on the device, takes per-environment times and uses floor-based interpolation. It refuses
files whose arrays cannot make a motion; :func:`reference_limit_report` compares a motion with what the joint
commands allow.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

BASE_DOF_NAMES = ("base_x", "base_y", "base_yaw")
"""Names of the planar base degrees of freedom in a motion file: x [m], y [m] and yaw [rad]."""


def _rotate_to_body(vectors: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    """Rotate world-frame planar vectors ``(..., 3)`` into the frame of a body with the given yaw ``(...)``."""
    cos, sin = torch.cos(yaw), torch.sin(yaw)
    x = cos * vectors[..., 0] + sin * vectors[..., 1]
    y = -sin * vectors[..., 0] + cos * vectors[..., 1]
    return torch.stack((x, y, vectors[..., 2]), dim=-1)


def pose_difference_velocity_body(pose: torch.Tensor, previous_pose: torch.Tensor, dt: float) -> torch.Tensor:
    """Planar velocity ``(vx, vy, wz)`` in the frame of ``pose`` from the change of a pose ``(x, y, yaw)`` over ``dt``.

    The runtime observes the base velocity this way (``odometry_velocity_body`` in
    ``deploy/rby1_reach_runtime/dance_command_law.py``), from two odometry poses one decision apart: the yaw change is
    wrapped into ``[-pi, pi]`` and the position change is rotated by the newer yaw, in that order and with the division
    first, so that both sides round alike.

    Args:
        pose: The newer pose, shape ``(..., 3)`` [m, m, rad].
        previous_pose: The older pose, same shape.
        dt: Time between the two poses [s].

    Returns:
        The average velocity over ``dt``, shape ``(..., 3)`` [m/s, m/s, rad/s].
    """
    delta = pose - previous_pose
    yaw_change = torch.atan2(torch.sin(delta[..., 2]), torch.cos(delta[..., 2]))
    rate = torch.cat((delta[..., :2], yaw_change.unsqueeze(-1)), dim=-1) / dt
    return _rotate_to_body(rate, pose[..., 2])


class DanceMotion:
    """One reference motion, resampled at arbitrary times for a batch of environments.

    Args:
        path: Motion file (``.npz``).
        joint_names: Names of the robot joints the motion is tracked on, in the order they are used.
        body_names: Bodies whose positions are tracked as keypoints, in the order they are used. They
            must be in the file.
        base_body_name: Body of the file whose pose is the base pose, used to express the keypoints
            in the base frame.
        device: Device the buffers are created on.
    """

    def __init__(
        self,
        path: str | Path,
        joint_names: Sequence[str],
        body_names: Sequence[str],
        device: torch.device | str,
        base_body_name: str = "base",
    ):
        self.path = Path(path)
        self.device = device
        with np.load(self.path, allow_pickle=False) as data:
            self.fps = float(data["fps"])
            dof_names = [str(name) for name in data["dof_names"]]
            file_body_names = [str(name) for name in data["body_names"]]
            dof_positions = data["dof_positions"].astype(np.float32)
            dof_velocities = data["dof_velocities"].astype(np.float32)
            body_positions = data["body_positions"].astype(np.float32)
            self.metadata = json.loads(str(data["metadata"])) if "metadata" in data.files else {}
        self._check_arrays(dof_names, file_body_names, dof_positions, dof_velocities, body_positions)
        missing = [name for name in (*joint_names, *BASE_DOF_NAMES) if name not in dof_names]
        if missing:
            raise ValueError(f"The motion '{self.path}' lacks the degrees of freedom {missing}.")
        missing = [name for name in (*body_names, base_body_name) if name not in file_body_names]
        if missing:
            raise ValueError(f"The motion '{self.path}' lacks the bodies {missing}.")
        joint_index = [dof_names.index(name) for name in joint_names]
        base_index = [dof_names.index(name) for name in BASE_DOF_NAMES]
        body_index = [file_body_names.index(name) for name in body_names]
        base_body = file_body_names.index(base_body_name)

        as_tensor = lambda array: torch.as_tensor(array, dtype=torch.float32, device=device)  # noqa: E731
        self.joint_names = list(joint_names)
        self.body_names = list(body_names)
        self.dt = 1.0 / self.fps
        self.num_frames = dof_positions.shape[0]
        self.duration = self.dt * (self.num_frames - 1)
        self.joint_pos = as_tensor(dof_positions[:, joint_index])
        """Joint positions (num_frames, num_joints) [rad]."""
        self.joint_vel = as_tensor(dof_velocities[:, joint_index])
        """Joint velocities (num_frames, num_joints) [rad/s]."""
        self.base_pose = as_tensor(dof_positions[:, base_index])
        """Base pose (num_frames, 3): x, y [m] and yaw [rad] in the motion frame. The yaw is not wrapped."""
        self.base_vel_w = as_tensor(dof_velocities[:, base_index])
        """Base velocity (num_frames, 3) in the motion frame [m/s, m/s, rad/s]."""
        self.base_vel_b = _rotate_to_body(self.base_vel_w, self.base_pose[:, 2])
        """Base velocity (num_frames, 3) in the base frame: what the robot's SE(2) command is [m/s, m/s, rad/s]."""
        offsets = as_tensor(body_positions[:, body_index] - body_positions[:, base_body : base_body + 1])
        self.keypoints_b = _rotate_to_body(offsets, self.base_pose[:, 2:3])
        """Keypoint positions (num_frames, num_bodies, 3) in the base frame [m]."""

    def __str__(self) -> str:
        return (
            f"DanceMotion('{self.path.name}': {self.duration:.2f} s at {self.fps:g} fps,"
            f" {len(self.joint_names)} joints,"
            f" keypoints {self.body_names})"
        )

    def _check_arrays(
        self,
        dof_names: list[str],
        body_names: list[str],
        dof_positions: np.ndarray,
        dof_velocities: np.ndarray,
        body_positions: np.ndarray,
    ) -> None:
        """Refuse arrays that cannot make a motion, naming the file and the key.

        Such a file would otherwise fail far from its cause (one frame: an index error on the first sample) or train
        on NaN without an error.
        """

        def refused(key: str, problem: str) -> ValueError:
            return ValueError(f"The motion '{self.path}': '{key}' {problem}.")

        if not (np.isfinite(self.fps) and self.fps > 0.0):
            raise refused("fps", f"is {self.fps:g}; it must be a positive frame rate [Hz]")
        if dof_positions.ndim != 2 or dof_positions.shape[1] != len(dof_names):
            raise refused(
                "dof_positions",
                f"has the shape {dof_positions.shape}; its 'dof_names' need (frames, {len(dof_names)})",
            )
        num_frames = dof_positions.shape[0]
        if num_frames < 2:
            raise refused("dof_positions", f"has {num_frames} frame(s); interpolating between frames needs 2")
        if dof_velocities.shape != dof_positions.shape:
            raise refused(
                "dof_velocities", f"has the shape {dof_velocities.shape}; 'dof_positions' has {dof_positions.shape}"
            )
        if body_positions.shape != (num_frames, len(body_names), 3):
            raise refused(
                "body_positions",
                f"has the shape {body_positions.shape}; {num_frames} frames of its {len(body_names)} 'body_names'"
                f" need ({num_frames}, {len(body_names)}, 3)",
            )
        for key, array in (
            ("dof_positions", dof_positions),
            ("dof_velocities", dof_velocities),
            ("body_positions", body_positions),
        ):
            finite = np.isfinite(array)
            if not finite.all():
                first = int(np.argwhere(~finite)[0][0])
                raise refused(key, f"has {int((~finite).sum())} values that are not finite, the first at frame {first}")

    def _blend(self, times: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Frame below each time, the frame above it and the blend factor toward it. Times are clipped."""
        scaled = torch.clamp(times / self.dt, min=0.0, max=float(self.num_frames - 1))
        lower = torch.clamp(scaled.floor().long(), max=self.num_frames - 2)
        blend = (scaled - lower.float()).clamp_(0.0, 1.0)
        return lower, lower + 1, blend

    def sample(self, buffer: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
        """Linearly interpolate a per-frame buffer ``(num_frames, ...)`` at ``times`` of any shape."""
        lower, upper, blend = self._blend(times)
        shape = blend.shape + (1,) * (buffer.ndim - 1)
        blend = blend.reshape(shape)
        return buffer[lower] * (1.0 - blend) + buffer[upper] * blend

    def window(self, buffer: torch.Tensor, times: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
        """Sample a buffer at ``times (N,)`` plus each of ``offsets (O,)``; the result is ``(N, O, ...)``."""
        return self.sample(buffer, times.unsqueeze(1) + offsets.unsqueeze(0))


def reference_limit_report(
    joint_names: Sequence[str],
    joint_pos: np.ndarray,
    dt: float,
    lower: np.ndarray,
    upper: np.ndarray,
    velocity_limit: np.ndarray,
    acceleration_limit: np.ndarray,
    relative_tolerance: float = 0.01,
    position_tolerance: float = 1e-6,
) -> list[str]:
    """What a reference motion asks of its joints beyond what their commands allow, one line per joint and limit.

    The joint action clips its targets to ``[lower, upper]``, and the robot's controller follows them with at most the
    velocity and acceleration limits sent with every command. Beyond them the reference is not what the robot does,
    and the tracking terms reward a motion it cannot make. Speed and acceleration are those of the frame steps (first
    and one-step second differences of the positions), the steps the runtime streams.

    The tolerances absorb float32 storage: a frame at a range limit can sit about 1e-7 rad past the limit as the
    asset stores it, and a second difference at 100 fps gains up to about 3e-3 rad/s^2 (crisp_v6 peaks at 20.0033 and
    80.0014 rad/s^2 against 20 and 80), hence an absolute position tolerance and a relative one for the rates.

    Args:
        joint_names: Joint names, in the column order of ``joint_pos``.
        joint_pos: Reference joint positions (frames, joints) [rad].
        dt: Time between frames [s].
        lower: Lower end of the range the targets are clipped to (joints,) [rad].
        upper: Upper end of that range (joints,) [rad].
        velocity_limit: Velocity limit sent with the joint commands (joints,) [rad/s].
        acceleration_limit: Acceleration limit sent with the joint commands (joints,) [rad/s^2].
        relative_tolerance: Fraction by which speed and acceleration may exceed their limits unreported.
        position_tolerance: Distance by which a position may leave the range unreported [rad].

    Returns:
        Lines such as ``"right_arm_1: 0.029 rad outside the range targets are clipped to, for 0.77 s"``, in joint
        order; empty when the motion keeps to every limit.

    Raises:
        ValueError: ``joint_names`` does not name every column of ``joint_pos``.
    """
    q = np.asarray(joint_pos, dtype=np.float64)
    num_joints = q.shape[1]
    if len(joint_names) != num_joints:
        raise ValueError(f"{len(joint_names)} joint names for {num_joints} columns of joint positions.")

    def per_joint(values) -> np.ndarray:
        return np.broadcast_to(np.asarray(values, dtype=np.float64), (num_joints,))

    lower, upper = per_joint(lower), per_joint(upper)
    velocity_limit, acceleration_limit = per_joint(velocity_limit), per_joint(acceleration_limit)
    outside = np.maximum(q - upper, lower - q)
    # initial=0: a two-frame motion has no second difference
    speed = np.abs(np.diff(q, axis=0)).max(axis=0, initial=0.0) / dt
    acceleration = np.abs(np.diff(q, n=2, axis=0)).max(axis=0, initial=0.0) / dt**2
    lines = []
    for j, name in enumerate(joint_names):
        frames_outside = int((outside[:, j] > position_tolerance).sum())
        if frames_outside:
            lines.append(
                f"{name}: {outside[:, j].max():.3f} rad outside the range targets are clipped to,"
                f" for {frames_outside * dt:.2f} s"
            )
        if speed[j] > (1.0 + relative_tolerance) * velocity_limit[j]:
            lines.append(
                f"{name}: speed {speed[j]:.2f} rad/s, {speed[j] / velocity_limit[j]:.2f} times the commanded"
                f" {velocity_limit[j]:g} rad/s"
            )
        if acceleration[j] > (1.0 + relative_tolerance) * acceleration_limit[j]:
            lines.append(
                f"{name}: acceleration {acceleration[j]:.2f} rad/s^2, {acceleration[j] / acceleration_limit[j]:.2f}"
                f" times the commanded {acceleration_limit[j]:g} rad/s^2"
            )
    return lines
