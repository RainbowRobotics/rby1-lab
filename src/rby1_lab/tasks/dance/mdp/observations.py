# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Observation terms of the dance tasks. Reference terms read a :class:`~.commands.MotionPhaseCommand`."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

    from .commands import MotionPhaseCommand


def _command(env: ManagerBasedRLEnv, command_name: str) -> MotionPhaseCommand:
    return env.command_manager.get_term(command_name)


def motion_phase(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Command time as a fraction of the motion: ``(phase, sin 2 pi phase, cos 2 pi phase)``. Shape (N, 3)."""
    phase = _command(env, command_name).phase
    angle = 2.0 * torch.pi * phase
    return torch.stack((phase, torch.sin(angle), torch.cos(angle)), dim=-1)


def reference_joint_window(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Reference joint positions at the command time and the offsets ahead, relative to the default pose.

    Shape is (N, num_offsets * num_joints) [rad].
    """
    command = _command(env, command_name)
    default = command.robot.data.default_joint_pos.torch[:, command.joint_ids]
    return (command.ref_joint_window - default.unsqueeze(1)).flatten(1)


def reference_base_pose_error(env: ManagerBasedRLEnv, command_name: str, drift_std: float = 0.0) -> torch.Tensor:
    """Reference base pose relative to the measured one, in the measured base frame: ``(dx, dy, sin, cos)``.

    On the robot the measured pose is the wheel odometry. ``drift_std`` [m] adds Gaussian noise to the
    measured position as a stand-in for odometry drift. Shape is (N, 4).
    """
    command = _command(env, command_name)
    pose = command.base_pose
    if drift_std > 0.0:
        pose = pose.clone()
        pose[:, :2] += drift_std * torch.randn_like(pose[:, :2])
    delta = command.ref_base_pose - pose
    cos, sin = torch.cos(pose[:, 2]), torch.sin(pose[:, 2])
    dx = cos * delta[:, 0] + sin * delta[:, 1]
    dy = -sin * delta[:, 0] + cos * delta[:, 1]
    return torch.stack((dx, dy, torch.sin(delta[:, 2]), torch.cos(delta[:, 2])), dim=-1)


def base_velocity_body(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Measured base velocity ``(vx, vy, wz)`` in the base frame. Shape is (N, 3)."""
    return _command(env, command_name).base_vel_b


def reference_base_velocity_window(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Reference body-frame base velocity at the command time and the offsets ahead. Shape is (N, num_offsets * 3)."""
    return _command(env, command_name).ref_base_vel_window.flatten(1)
