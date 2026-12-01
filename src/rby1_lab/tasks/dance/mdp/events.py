# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Event terms of the dance tasks."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from .commands import motion_command

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

_command = motion_command
"""Former private name of :func:`~.commands.motion_command`, kept for code that imports it."""


def reset_to_reference(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
    command_name: str,
    random_start: bool = True,
    min_remaining_time: float = 2.0,
    joint_position_noise: float = 0.0,
    joint_velocity_scale_range: tuple[float, float] = (1.0, 1.0),
) -> None:
    """Start an episode on the reference motion (reference-state initialization).

    The start time is drawn uniformly from the motion, leaving at least ``min_remaining_time`` [s], or
    zero without ``random_start``. Joints and the planar base are set to the reference state at that
    time; joint positions get uniform noise of ``joint_position_noise`` [rad] and the reference
    velocities a random scale. Must run in ``reset`` mode; the motion command then starts from that time.
    """
    command = motion_command(env, command_name)
    robot = command.robot
    if env_ids is None or isinstance(env_ids, slice):
        env_ids = torch.arange(env.num_envs, device=env.device)[env_ids if isinstance(env_ids, slice) else slice(None)]
    count = len(env_ids)
    if random_start:
        latest = max(command.motion.duration - min_remaining_time, 0.0)
        start = torch.rand(count, device=env.device) * latest
    else:
        start = torch.zeros(count, device=env.device)
    command.set_start_time(env_ids, start)
    reference = command.reference_at(start)
    joint_pos = reference["joint_pos"]
    if joint_position_noise > 0.0:
        joint_pos = joint_pos + (2.0 * torch.rand_like(joint_pos) - 1.0) * joint_position_noise
    limits = robot.data.soft_joint_pos_limits.torch[env_ids][:, command.joint_ids]
    joint_pos = torch.clamp(joint_pos, limits[..., 0], limits[..., 1])
    scale = torch.empty(count, 1, device=env.device).uniform_(*joint_velocity_scale_range)
    joint_ids = list(command.joint_ids) + list(command.base_ids)
    position = torch.cat((joint_pos, reference["base_pose"]), dim=1)
    velocity = torch.cat((reference["joint_vel"] * scale, reference["base_vel_w"] * scale), dim=1)
    robot.write_joint_position_to_sim_index(position=position, joint_ids=joint_ids, env_ids=env_ids)
    robot.write_joint_velocity_to_sim_index(velocity=velocity, joint_ids=joint_ids, env_ids=env_ids)
