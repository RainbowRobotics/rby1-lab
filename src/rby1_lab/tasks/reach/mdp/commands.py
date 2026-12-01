# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import torch

from isaaclab.envs.mdp.commands.pose_command import UniformPoseCommand
from isaaclab.utils.math import combine_frame_transforms, compute_pose_error, quat_apply, quat_unique

from .observations import body_pose_in_root_frame

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

    from .commands_cfg import PoseBankCommandCfg


class PoseBankCommand(UniformPoseCommand):
    """Command generator that draws pose commands from a bank of reachable poses.

    The reachable set of an arm is not a box, so a uniform box either stays small or contains
    poses the arm cannot reach. This generator samples from a precomputed bank of poses that are
    reachable and free of self-collision, spread evenly over the workspace. Commands, metrics and
    visualization are otherwise those of :class:`~isaaclab.envs.mdp.UniformPoseCommand`: a pose
    ``(x, y, z, qx, qy, qz, qw)`` in the robot's root frame of the commanded point, the body origin moved by
    :attr:`PoseBankCommandCfg.body_offset` (e.g. the tool centre point of a gripper).
    """

    cfg: PoseBankCommandCfg
    """Configuration for the command generator."""

    def __init__(self, cfg: PoseBankCommandCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        with np.load(cfg.bank_path) as bank:
            poses = np.concatenate([bank["position"], bank["quaternion_xyzw"]], axis=1)
        self._bank = torch.as_tensor(poses, dtype=torch.float32, device=self.device)
        self._frame_body_id = None
        if cfg.frame_body_name is not None:
            self._frame_body_id = self.robot.find_bodies(cfg.frame_body_name)[0][0]
        self._body_offset = torch.tensor(cfg.body_offset, dtype=torch.float32, device=self.device).repeat(
            self.num_envs, 1
        )

    @property
    def point_pose_w(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Position and orientation ``(x, y, z, w)`` of the commanded point in the world frame."""
        body_pos_w = self.robot.data.body_pos_w.torch[:, self.body_idx]
        body_quat_w = self.robot.data.body_quat_w.torch[:, self.body_idx]
        return body_pos_w + quat_apply(body_quat_w, self._body_offset), body_quat_w

    def __str__(self) -> str:
        msg = "PoseBankCommand:\n"
        msg += f"\tCommand dimension: {tuple(self.command.shape[1:])}\n"
        msg += f"\tResampling time range: {self.cfg.resampling_time_range}\n"
        msg += f"\tNumber of poses in the bank: {self._bank.shape[0]}\n"
        return msg

    def _resample_command(self, env_ids: Sequence[int]):
        if self.cfg.sequential:
            # the counter holds the number of commands an environment has had since its reset
            index = self.command_counter[env_ids] % self._bank.shape[0]
        else:
            num_envs = len(range(self.num_envs)[env_ids]) if isinstance(env_ids, slice) else len(env_ids)
            index = torch.randint(self._bank.shape[0], (num_envs,), device=self.device)
        poses = self._bank[index]
        if self._frame_body_id is not None:
            frame_pos_b, frame_quat_b = body_pose_in_root_frame(self.robot, self._frame_body_id)
            position, quaternion = combine_frame_transforms(
                frame_pos_b[env_ids], frame_quat_b[env_ids], poses[:, :3], poses[:, 3:7]
            )
            poses = torch.cat([position, quat_unique(quaternion)], dim=-1)
        self.pose_command_b[env_ids] = poses

    def _compute_error(self) -> tuple[torch.Tensor, torch.Tensor]:
        # as UniformPoseCommand, for the commanded point instead of the body origin
        self.pose_command_w[:, :3], self.pose_command_w[:, 3:] = combine_frame_transforms(
            self.robot.data.root_pos_w.torch,
            self.robot.data.root_quat_w.torch,
            self.pose_command_b[:, :3],
            self.pose_command_b[:, 3:],
        )
        point_pos_w, point_quat_w = self.point_pose_w
        pos_error, rot_error = compute_pose_error(
            self.pose_command_w[:, :3], self.pose_command_w[:, 3:], point_pos_w, point_quat_w
        )
        return torch.linalg.norm(pos_error, dim=-1), torch.linalg.norm(rot_error, dim=-1)

    def _debug_vis_callback(self, event):
        if not self.robot.is_initialized:
            return
        environment_ids = self._env.scene._ALL_INDICES
        self.goal_pose_visualizer.visualize(
            self.pose_command_w[:, :3], self.pose_command_w[:, 3:], environment_ids=environment_ids
        )
        point_pos_w, point_quat_w = self.point_pose_w
        self.current_pose_visualizer.visualize(point_pos_w, point_quat_w, environment_ids=environment_ids)
