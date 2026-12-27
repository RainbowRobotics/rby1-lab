# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation
from isaaclab.managers import CommandTerm

from rby1_lab.assets import rby1_models

from .motion import BASE_DOF_NAMES, DanceMotion, pose_difference_velocity_body

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

    from .commands_cfg import MotionPhaseCommandCfg


def motion_command(env: ManagerBasedRLEnv, command_name: str) -> MotionPhaseCommand:
    """The environment's :class:`MotionPhaseCommand` named ``command_name``."""
    return env.command_manager.get_term(command_name)


def wrap_angle(angle: torch.Tensor) -> torch.Tensor:
    """Angles [rad] wrapped into ``[-pi, pi]``."""
    return torch.atan2(torch.sin(angle), torch.cos(angle))


def require_motion_of_model(motion_file: str, metadata: dict, robot_model: str) -> None:
    """Refuse a motion that was made for another hardware version than the task's robot.

    Args:
        motion_file: Motion file, for the message.
        metadata: Metadata of the motion; one without a ``robot_model`` entry is Model M v1.2's.
        robot_model: Key of the task's robot in ``rby1_lab.assets.rby1_models.MODELS``.

    Raises:
        ValueError: The motion's model is another one, or one the registry does not know.
    """
    made_for = rby1_models.motion_model(metadata)
    if made_for.key != robot_model:
        raise ValueError(
            f"The motion '{motion_file}' was made for the robot model {made_for.key}, the task's robot is"
            f" {robot_model}: its joint ranges, link lengths and ratings differ. Retarget the dance with the"
            f" URDF copy of {robot_model} (tools/dance/retarget_dance.py --urdf) or use that model's task."
        )


class MotionPhaseCommand(CommandTerm):
    """Plays a reference motion against the episode clock and exposes what the robot should do next.

    The command time of an environment is its start time plus the time of its *next* decision,
    ``(episode_length + 1) * step_dt``: rewards computed after a step compare the robot with the
    reference at that step's end, and the policy observes the reference it is about to be rewarded
    on. The start time is zero unless the reset event :func:`~.events.reset_to_reference` draws one.

    The command tensor is the reference joint position at the command time. The other references
    (velocities, windows ahead, base pose and velocity, keypoints) are attributes read by the
    observation, reward and termination terms of the task.
    """

    cfg: MotionPhaseCommandCfg
    """Configuration of the command term."""

    def __init__(self, cfg: MotionPhaseCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.robot: Articulation = env.scene[cfg.asset_name]
        self.joint_ids, self.joint_names = self.robot.find_joints(cfg.joint_names)
        self.base_ids, base_names = self.robot.find_joints(list(BASE_DOF_NAMES), preserve_order=True)
        if tuple(base_names) != BASE_DOF_NAMES:
            raise ValueError(f"The robot needs the planar base joints {BASE_DOF_NAMES}, found {base_names}.")
        self.motion = DanceMotion(cfg.motion_file, self.joint_names, cfg.body_names, self.device)
        require_motion_of_model(cfg.motion_file, self.motion.metadata, cfg.robot_model)
        self.body_ids, _ = self.robot.find_bodies(cfg.body_names, preserve_order=True)
        self.base_body_id = self.robot.find_bodies("base")[0][0]
        self.offsets = torch.tensor(cfg.reference_offsets, dtype=torch.float32, device=self.device)
        num_joints, num_offsets, num_bodies = len(self.joint_ids), len(cfg.reference_offsets), len(self.body_ids)
        self.start_time = torch.zeros(self.num_envs, device=self.device)
        """Time in the motion at which each environment's episode started [s]."""
        self.time = torch.zeros(self.num_envs, device=self.device)
        """Command time of each environment in the motion [s]."""
        self.ref_joint_pos = torch.zeros(self.num_envs, num_joints, device=self.device)
        self.ref_joint_vel = torch.zeros(self.num_envs, num_joints, device=self.device)
        self.ref_joint_window = torch.zeros(self.num_envs, num_offsets, num_joints, device=self.device)
        self.ref_base_pose = torch.zeros(self.num_envs, 3, device=self.device)
        self.ref_base_vel_b = torch.zeros(self.num_envs, 3, device=self.device)
        self.ref_base_vel_window = torch.zeros(self.num_envs, num_offsets, 3, device=self.device)
        self.ref_keypoints_b = torch.zeros(self.num_envs, num_bodies, 3, device=self.device)
        self.previous_base_vel_w = torch.zeros(self.num_envs, 3, device=self.device)
        """Measured base velocity at the previous command update; with the current one it gives the acceleration."""
        self.previous_base_pose = torch.zeros(self.num_envs, 3, device=self.device)
        """Measured base pose at the previous decision, the start of :attr:`base_vel_difference_b`'s interval."""
        self.base_vel_difference_b = torch.zeros(self.num_envs, 3, device=self.device)
        """Base velocity in the base frame from the pose difference over the last decision, as the runtime measures it
        from the odometry (:func:`~.motion.pose_difference_velocity_body`). Shape is (num_envs, 3).

        At an episode's start no decision has passed: it is then the instantaneous :attr:`base_vel_b`. On the robot the
        first decision observes zero, the velocity of a robot that starts at rest."""
        self.metrics["joint_error"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["base_position_error"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["base_yaw_error"] = torch.zeros(self.num_envs, device=self.device)

    def __str__(self) -> str:
        msg = "MotionPhaseCommand:\n"
        msg += f"\tMotion: {self.motion}\n"
        msg += f"\tTracked joints: {len(self.joint_ids)}, reference offsets: {self.cfg.reference_offsets} s\n"
        return msg

    """
    Properties.
    """

    @property
    def command(self) -> torch.Tensor:
        """Reference joint positions at the command time. Shape is (num_envs, num_joints)."""
        return self.ref_joint_pos

    @property
    def phase(self) -> torch.Tensor:
        """Command time as a fraction of the motion duration. Shape is (num_envs,)."""
        return torch.clamp(self.time / self.motion.duration, 0.0, 1.0)

    @property
    def finished(self) -> torch.Tensor:
        """Whether the command time has reached the end of the motion. Shape is (num_envs,)."""
        return self.time >= self.motion.duration

    @property
    def state_time(self) -> torch.Tensor:
        """Time in the motion of the measured state between steps [s]: one decision before the command time.

        The command updates after the step's reward and termination terms, which therefore see the state's time as
        the command time; a script that reads the state after ``env.step`` (or after a reset, where the state is
        the start state) compares it with the reference at this time. Shape is (num_envs,).
        """
        return self.time - self._env.step_dt

    @property
    def base_pose(self) -> torch.Tensor:
        """Measured base pose ``(x, y, yaw)`` from the planar joints. Shape is (num_envs, 3)."""
        return self.robot.data.joint_pos.torch[:, self.base_ids]

    @property
    def base_vel_w(self) -> torch.Tensor:
        """Measured base velocity in the spawn frame from the planar joints. Shape is (num_envs, 3)."""
        return self.robot.data.joint_vel.torch[:, self.base_ids]

    @property
    def base_vel_b(self) -> torch.Tensor:
        """Measured base velocity in the base frame. Shape is (num_envs, 3)."""
        velocity, yaw = self.base_vel_w, self.base_pose[:, 2]
        cos, sin = torch.cos(yaw), torch.sin(yaw)
        return torch.stack(
            (
                cos * velocity[:, 0] + sin * velocity[:, 1],
                -sin * velocity[:, 0] + cos * velocity[:, 1],
                velocity[:, 2],
            ),
            dim=-1,
        )

    @property
    def keypoints_b(self) -> torch.Tensor:
        """Measured keypoint positions in the base frame. Shape is (num_envs, num_bodies, 3)."""
        positions = self.robot.data.body_pos_w.torch
        offsets = positions[:, self.body_ids] - positions[:, self.base_body_id : self.base_body_id + 1]
        yaw = self.base_pose[:, 2:3]
        cos, sin = torch.cos(yaw), torch.sin(yaw)
        x = cos * offsets[..., 0] + sin * offsets[..., 1]
        y = -sin * offsets[..., 0] + cos * offsets[..., 1]
        return torch.stack((x, y, offsets[..., 2]), dim=-1)

    """
    Operations.
    """

    def set_start_time(self, env_ids: Sequence[int] | torch.Tensor, start_time: torch.Tensor) -> None:
        """Set where in the motion the next episode of these environments starts [s]."""
        self.start_time[env_ids] = start_time

    def reference_at(self, times: torch.Tensor) -> dict[str, torch.Tensor]:
        """Reference at ``times`` of any shape ``S``.

        Keys: ``joint_pos`` and ``joint_vel`` (S, J), ``base_pose`` and ``base_vel_w`` (spawn frame) (S, 3), and
        ``keypoints_b`` (base frame) (S, B, 3).
        """
        motion = self.motion
        return {
            "joint_pos": motion.sample(motion.joint_pos, times),
            "joint_vel": motion.sample(motion.joint_vel, times),
            "base_pose": motion.sample(motion.base_pose, times),
            "base_vel_w": motion.sample(motion.base_vel_w, times),
            "keypoints_b": motion.sample(motion.keypoints_b, times),
        }

    """
    Implementation specific functions.
    """

    def _update_metrics(self):
        self.metrics["joint_error"] = (
            (self.robot.data.joint_pos.torch[:, self.joint_ids] - self.ref_joint_pos).abs().mean(dim=1)
        )
        error = self.ref_base_pose - self.base_pose
        self.metrics["base_position_error"] = torch.linalg.norm(error[:, :2], dim=1)
        self.metrics["base_yaw_error"] = torch.atan2(torch.sin(error[:, 2]), torch.cos(error[:, 2])).abs()

    def _resample_command(self, env_ids: Sequence[int] | slice):
        # the episode clock of these environments is about to be zeroed: the first command time is one step in
        self.time[env_ids] = self.start_time[env_ids] + self._env.step_dt
        self._compute_references(env_ids)
        self.previous_base_vel_w[env_ids] = self.base_vel_w[env_ids]
        # env.reset() observes right after this without an update: the start state's own velocity stands in
        self.previous_base_pose[env_ids] = self.base_pose[env_ids]
        self.base_vel_difference_b[env_ids] = self.base_vel_b[env_ids]

    def _update_command(self):
        self.time[:] = self.start_time + (self._env.episode_length_buf.float() + 1.0) * self._env.step_dt
        self._compute_references(slice(None))
        self.previous_base_vel_w[:] = self.base_vel_w
        pose = self.base_pose
        difference = pose_difference_velocity_body(pose, self.previous_base_pose, self._env.step_dt)
        # environments reset inside this step keep the velocity _resample_command took: their previous pose is the
        # start pose, no decision has passed
        started = (self._env.episode_length_buf == 0).unsqueeze(-1)
        self.base_vel_difference_b[:] = torch.where(started, self.base_vel_difference_b, difference)
        self.previous_base_pose[:] = pose

    def _compute_references(self, env_ids: Sequence[int] | slice):
        motion, times = self.motion, self.time[env_ids]
        self.ref_joint_pos[env_ids] = motion.sample(motion.joint_pos, times)
        self.ref_joint_vel[env_ids] = motion.sample(motion.joint_vel, times)
        self.ref_joint_window[env_ids] = motion.window(motion.joint_pos, times, self.offsets)
        self.ref_base_pose[env_ids] = motion.sample(motion.base_pose, times)
        self.ref_base_vel_b[env_ids] = motion.sample(motion.base_vel_b, times)
        self.ref_base_vel_window[env_ids] = motion.window(motion.base_vel_b, times, self.offsets)
        self.ref_keypoints_b[env_ids] = motion.sample(motion.keypoints_b, times)
