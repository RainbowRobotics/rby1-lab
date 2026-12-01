# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Observation terms of the dance tasks. Reference terms read a :class:`~.commands.MotionPhaseCommand`."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import torch

from isaaclab.utils.noise import uniform_noise

from .commands import motion_command

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

    from .noise_cfg import OdometryErrorNoiseCfg

_command = motion_command
"""Former private name of :func:`~.commands.motion_command`, kept for code that imports it."""


def motion_phase(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Command time as a fraction of the motion: ``(phase, sin 2 pi phase, cos 2 pi phase)``. Shape (N, 3)."""
    phase = motion_command(env, command_name).phase
    angle = 2.0 * torch.pi * phase
    return torch.stack((phase, torch.sin(angle), torch.cos(angle)), dim=-1)


def reference_joint_window(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Reference joint positions at the command time and the offsets ahead, relative to the default pose.

    Shape is (N, num_offsets * num_joints) [rad].
    """
    command = motion_command(env, command_name)
    default = command.robot.data.default_joint_pos.torch[:, command.joint_ids]
    return (command.ref_joint_window - default.unsqueeze(1)).flatten(1)


def reference_base_pose_error(env: ManagerBasedRLEnv, command_name: str, drift_std: float = 0.0) -> torch.Tensor:
    """Reference base pose relative to the measured one, in the measured base frame: ``(dx, dy, sin, cos)``.

    On the robot the measured pose is the wheel odometry; its measurement noise belongs in the term's noise,
    :class:`~.noise_cfg.OdometryErrorNoiseCfg`, which the group's ``enable_corruption`` switches off. ``drift_std``
    [m] adds Gaussian noise of that standard deviation to the measured position, drawn anew at every call (white
    noise, not drift) and whatever ``enable_corruption`` says; it stays for configurations that set it. Shape is (N, 4).
    """
    command = motion_command(env, command_name)
    pose = command.base_pose
    if drift_std > 0.0:
        pose = pose.clone()
        pose[:, :2] += drift_std * torch.randn_like(pose[:, :2])
    delta = command.ref_base_pose - pose
    cos, sin = torch.cos(pose[:, 2]), torch.sin(pose[:, 2])
    dx = cos * delta[:, 0] + sin * delta[:, 1]
    dy = -sin * delta[:, 0] + cos * delta[:, 1]
    return torch.stack((dx, dy, torch.sin(delta[:, 2]), torch.cos(delta[:, 2])), dim=-1)


def odometry_error_noise(data: torch.Tensor, cfg: OdometryErrorNoiseCfg) -> torch.Tensor:
    """Odometry measurement noise of :func:`reference_base_pose_error`, see :class:`~.noise_cfg.OdometryErrorNoiseCfg`.

    Args:
        data: The term's ``(dx, dy, sin, cos)``, shape (N, 4). Left unchanged.
        cfg: The noise configuration.

    Returns:
        A new tensor: ``data`` with the uniform noise on every component and the Gaussian on ``dx`` and ``dy``.
    """
    noisy = uniform_noise(data, cfg)
    # out of place even when the uniform part is zero and returns data itself: a noise must not change its input
    position = noisy[:, :2] + cfg.position_std * torch.randn_like(data[:, :2])
    return torch.cat((position, noisy[:, 2:]), dim=-1)


BASE_VELOCITY_SOURCES = ("instantaneous", "pose_difference")
"""How :func:`base_velocity_body` measures the base velocity; a bundle contract records it as
``policy.observation.base_velocity_source``."""


def base_velocity_body(
    env: ManagerBasedRLEnv,
    command_name: str,
    source: Literal["instantaneous", "pose_difference"] = "instantaneous",
) -> torch.Tensor:
    """Measured base velocity ``(vx, vy, wz)`` in the base frame. Shape is (N, 3).

    Args:
        env: The environment.
        command_name: Name of the :class:`~.commands.MotionPhaseCommand`.
        source: ``"pose_difference"`` is what the runtime feeds the policy: the base pose difference over the last
            decision (:attr:`~.commands.MotionPhaseCommand.base_vel_difference_b`), from the wheel odometry on the
            robot. ``"instantaneous"`` is the simulator's velocity of the planar base joints, the input of the
            policies trained before 2026-12 (v15). The default stays ``"instantaneous"`` for configurations that do
            not name a source; the dance task names ``"pose_difference"``.

    Raises:
        ValueError: ``source`` is none of :data:`BASE_VELOCITY_SOURCES`.
    """
    command = motion_command(env, command_name)
    if source == "pose_difference":
        return command.base_vel_difference_b
    if source == "instantaneous":
        return command.base_vel_b
    raise ValueError(f"Unknown base velocity source {source!r}; use one of {BASE_VELOCITY_SOURCES}.")


def reference_base_velocity_window(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Reference body-frame base velocity at the command time and the offsets ahead. Shape is (N, num_offsets * 3)."""
    return motion_command(env, command_name).ref_base_vel_window.flatten(1)
