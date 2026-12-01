# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_unique, subtract_frame_transforms

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedEnv


def body_pose_in_root_frame(asset: Articulation, body_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return position [m] and orientation ``(x, y, z, w)`` of a body in the root frame of its asset."""
    data = asset.data
    return subtract_frame_transforms(
        data.root_pos_w.torch,
        data.root_quat_w.torch,
        data.body_pos_w.torch[:, body_id],
        data.body_quat_w.torch[:, body_id],
    )


def pose_command_in_body_frame(env: ManagerBasedEnv, command_name: str, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """The pose command of a command term, expressed in the frame of a body instead of the root frame.

    Pose commands are generated in the root frame of the asset. An arm reaches a pose with joint
    positions that depend only on the pose relative to the link the arm is mounted on. Observing
    the command in that link's frame makes a policy independent of the joints between root and
    arm, and of where the root frame of a robot model is.

    The result is ``(x, y, z, qx, qy, qz, qw)`` with a non-negative ``qw``.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    body_pos_b, body_quat_b = body_pose_in_root_frame(asset, asset_cfg.body_ids[0])
    position, quaternion = subtract_frame_transforms(body_pos_b, body_quat_b, command[:, :3], command[:, 3:7])
    return torch.cat([position, quat_unique(quaternion)], dim=-1)
