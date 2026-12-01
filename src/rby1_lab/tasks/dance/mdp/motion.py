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
keeps everything on the device, takes per-environment times and uses floor-based interpolation.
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
