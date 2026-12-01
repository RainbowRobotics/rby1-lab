# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.envs.mdp.rewards import orientation_command_error
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import combine_frame_transforms

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def point_position_command_error(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Penalize the distance [m] between the commanded position and the command's point.

    As :func:`~isaaclab.envs.mdp.position_command_error`, but for the point a
    :class:`~rby1_lab.tasks.reach.mdp.PoseBankCommand` commands (its body origin moved by ``body_offset``, e.g.
    the tool centre point of a gripper) instead of the body origin.
    """
    command = env.command_manager.get_term(command_name)
    asset = command.robot
    des_pos_w, _ = combine_frame_transforms(
        asset.data.root_pos_w.torch, asset.data.root_quat_w.torch, command.command[:, :3]
    )
    return torch.linalg.norm(command.point_pose_w[0] - des_pos_w, dim=1)


def point_position_command_error_tanh(env: ManagerBasedRLEnv, std: float, command_name: str) -> torch.Tensor:
    """Reward tracking of :func:`point_position_command_error` with a tanh kernel of width ``std`` [m]."""
    return 1 - torch.tanh(point_position_command_error(env, command_name) / std)


def orientation_command_error_tanh(
    env: ManagerBasedRLEnv, std: float, command_name: str, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
    """Reward tracking of the orientation error using the tanh kernel.

    The orientation error [rad] is computed as in :func:`~isaaclab.envs.mdp.orientation_command_error`
    and mapped through a tanh kernel with standard deviation ``std`` [rad], yielding a bounded
    reward in ``[0, 1)``.
    """
    return 1 - torch.tanh(orientation_command_error(env, command_name, asset_cfg) / std)


def joint_limit_proximity_l2(
    env: ManagerBasedRLEnv, action_name: str, margin: float | Sequence[float], normalize: bool = False
) -> torch.Tensor:
    """Penalize joints that are closer than a margin to the position limits of an action term.

    The penalty is the squared depth [rad] by which each joint of the action term is inside the
    margin of its nearest limit, summed over the joints. The limits are the ones the action term
    clips its commands to.

    Args:
        margin: Margin [rad], one for all joints or one per joint of the action term.
        normalize: Divide each depth by its joint's margin, so that a joint at its limit costs 1
            whatever the margin; otherwise the depth in radians is squared.
    """
    term = env.action_manager.get_term(action_name)
    joint_pos = term._asset.data.joint_pos.torch[:, term._joint_ids]
    distance = torch.minimum(joint_pos - term._limits[..., 0], term._limits[..., 1] - joint_pos)
    margins = torch.as_tensor(margin, dtype=distance.dtype, device=distance.device)
    if margins.ndim > 0 and margins.shape != distance.shape[1:]:
        raise ValueError(f"Expected one margin or {distance.shape[1]} margins, got {margins.shape[0]}.")
    depth = torch.clamp(margins - distance, min=0.0)
    if normalize:
        depth = depth / margins
    return torch.sum(torch.square(depth), dim=1)
