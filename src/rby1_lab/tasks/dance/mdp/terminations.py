# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Termination terms of the dance tasks."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg

from .commands import motion_command, wrap_angle
from .rewards import capsule_distances

if TYPE_CHECKING:
    from pathlib import Path

    from isaaclab.envs import ManagerBasedRLEnv


def motion_finished(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """The command time has reached the end of the motion."""
    return motion_command(env, command_name).finished


def base_pose_error_exceeded(
    env: ManagerBasedRLEnv, command_name: str, max_position_error: float, max_yaw_error: float
) -> torch.Tensor:
    """The base is farther than ``max_position_error`` [m] or ``max_yaw_error`` [rad] from its reference."""
    command = motion_command(env, command_name)
    error = command.ref_base_pose - command.base_pose
    return (torch.linalg.norm(error[:, :2], dim=1) > max_position_error) | (
        wrap_angle(error[:, 2]).abs() > max_yaw_error
    )


def joint_tracking_error_exceeded(env: ManagerBasedRLEnv, command_name: str, max_error: float) -> torch.Tensor:
    """A tracked joint is farther than ``max_error`` [rad] from its reference."""
    command = motion_command(env, command_name)
    error = command.robot.data.joint_pos.torch[:, command.joint_ids] - command.ref_joint_pos
    return error.abs().amax(dim=1) > max_error


def controller_tracking_error_exceeded(env: ManagerBasedRLEnv, action_name: str, max_error: float) -> torch.Tensor:
    """A joint is farther than ``max_error`` [rad] from the controller's reference: the robot would fault."""
    term = env.action_manager.get_term(action_name)
    error = (term.reference - term.measured_joint_pos).abs()
    return error.amax(dim=1) > max_error


def self_collision(
    env: ManagerBasedRLEnv,
    min_distance: float,
    asset_cfg: SceneEntityCfg | None = None,
    urdf: str | Path | None = None,
) -> torch.Tensor:
    """Two of the robot's self-collision capsules of ``urdf`` came closer than ``min_distance`` [m].

    See :func:`~.rewards.capsule_distances` for ``asset_cfg`` and ``urdf``.
    """
    return capsule_distances(env, asset_cfg, urdf).amin(dim=1) < min_distance
