# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ActionTerm

from rby1_lab.tasks.reach.mdp.actions import ReferenceJointPositionAction

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv

    from .actions_cfg import ReferenceTrackingJointPositionActionCfg, Se2VelocityActionCfg
    from .commands import MotionPhaseCommand


class ReferenceTrackingJointPositionAction(ReferenceJointPositionAction):
    """Joint position targets as offsets from the reference motion, through the robot's reference generator.

    The target of a decision is ``q_ref(t) + scale * action``, with ``t`` the command time of the
    motion command. A zero action therefore replays the reference, which is what the runtime streams
    in its playback stage; the policy learns the corrections that make the robot follow it better.
    """

    cfg: ReferenceTrackingJointPositionActionCfg

    def __init__(self, cfg: ReferenceTrackingJointPositionActionCfg, env: ManagerBasedRLEnv):
        if cfg.use_default_offset:
            raise ValueError("The targets are offsets from the reference motion: set use_default_offset=False.")
        super().__init__(cfg, env)
        self._command: MotionPhaseCommand = env.command_manager.get_term(cfg.command_name)
        if list(self._command.joint_names) != list(self._joint_names):
            raise ValueError(
                f"The action joints {self._joint_names} differ from the motion command joints"
                f" {self._command.joint_names}."
            )

        if cfg.smooth_targets:
            if cfg.generator != "exact":
                raise ValueError("smooth_targets needs the exact generator (it streams at the stream rate).")
            self._correction = torch.zeros_like(self._ref_pos)
            self._previous_correction = torch.zeros_like(self._ref_pos)
            self._decision_time = torch.zeros(self.num_envs, device=self.device)

    def process_actions(self, actions: torch.Tensor):
        self._raw_actions[:] = actions
        if self.cfg.smooth_targets:
            # the correction streamed at the end of the last decision, from where this one is interpolated
            self._previous_correction[:] = self._interpolated_correction()
            self._correction[:] = self._raw_actions * self._scale
            self._decision_time[:] = self._time
        target = self._raw_actions * self._scale + self._command.ref_joint_pos
        if self.cfg.clip is not None:
            target = torch.clamp(target, min=self._clip[:, :, 0], max=self._clip[:, :, 1])
        self._processed_actions = torch.clamp(target, self._limits[..., 0], self._limits[..., 1])

    def _interpolated_correction(self) -> torch.Tensor:
        step_dt = self._env.step_dt
        fraction = torch.clamp((self._time - self._decision_time) / step_dt, 0.0, 1.0).unsqueeze(-1)
        return self._previous_correction + fraction * (self._correction - self._previous_correction)

    def _lead_limited_goal(self) -> torch.Tensor:
        if not self.cfg.smooth_targets:
            return super()._lead_limited_goal()
        # the command time is the end of this decision; the stream runs one decision ahead of the motion time
        motion = self._command.motion
        elapsed = torch.clamp(self._time - self._decision_time, 0.0, self._env.step_dt)
        target = motion.sample(motion.joint_pos, self._command.time + elapsed) + self._interpolated_correction()
        if self.cfg.clip is not None:
            target = torch.clamp(target, min=self._clip[:, :, 0], max=self._clip[:, :, 1])
        target = torch.clamp(target, self._limits[..., 0], self._limits[..., 1])
        if self.cfg.max_target_lead is not None:
            joint_pos = self._asset.data.joint_pos.torch[:, self._joint_ids]
            target = torch.clamp(target, joint_pos - self.cfg.max_target_lead, joint_pos + self.cfg.max_target_lead)
        return target

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        super().reset(env_ids)
        if self.cfg.smooth_targets:
            ids = slice(None) if env_ids is None else env_ids
            self._correction[ids] = 0.0
            self._previous_correction[ids] = 0.0
            self._decision_time[ids] = self._time[ids]


class Se2VelocityAction(ActionTerm):
    """Moves the planar base joints with an SE(2) velocity command, as the robot's mobility command does.

    The action is scaled to a body-frame velocity ``(vx, vy, wz)``, optionally added to the reference
    base velocity of a motion command, and clipped to the velocity limits. The controller ramps its
    velocity toward each streamed command over ``max(minimum_time, |dv| / a)`` per axis; this term
    re-plans that ramp at the stream rate and advances it every physics step. The realized body-frame
    velocity, scaled by a per-episode tracking gain, is rotated by the current yaw into velocity
    targets of the ``base_x``, ``base_y`` and ``base_yaw`` joints.

    With ``smooth_reference`` every streamed command takes the reference velocity at the motion time of
    that command and a correction interpolated from the last decision's to this one's, as the joint
    targets do. Without it one command per decision is held, which turns a changing reference velocity
    into steps the ramp chases at the acceleration limit.
    """

    cfg: Se2VelocityActionCfg
    _asset: Articulation

    def __init__(self, cfg: Se2VelocityActionCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        joint_ids, joint_names = self._asset.find_joints(list(cfg.joint_names), preserve_order=True)
        if list(joint_names) != list(cfg.joint_names):
            raise ValueError(f"Expected the planar joints {cfg.joint_names}, found {joint_names}.")
        self._joint_ids = joint_ids
        self._command: MotionPhaseCommand | None = (
            env.command_manager.get_term(cfg.command_name) if cfg.command_name is not None else None
        )
        self._dt = env.physics_dt
        as_row = lambda value: torch.tensor(value, dtype=torch.float32, device=self.device).unsqueeze(0)  # noqa: E731
        self._scale = as_row(cfg.scale)
        self._velocity_limit = as_row(cfg.velocity_limit)
        self._acceleration_limit = as_row(cfg.acceleration_limit)
        self._raw_actions = torch.zeros(self.num_envs, 3, device=self.device)
        self._processed_actions = torch.zeros(self.num_envs, 3, device=self.device)
        self._velocity_b = torch.zeros(self.num_envs, 3, device=self.device)
        self._rate = torch.zeros(self.num_envs, 3, device=self.device)
        self._time = torch.zeros(self.num_envs, device=self.device)
        self._sent = torch.full((self.num_envs,), -1, dtype=torch.long, device=self.device)
        self._gain = torch.ones(self.num_envs, 1, device=self.device)
        self._joint_velocity = torch.zeros(self.num_envs, 3, device=self.device)
        if cfg.smooth_reference:
            if self._command is None:
                raise ValueError("smooth_reference needs a motion command: set command_name.")
            self._correction = torch.zeros(self.num_envs, 3, device=self.device)
            self._previous_correction = torch.zeros(self.num_envs, 3, device=self.device)
            self._decision_time = torch.zeros(self.num_envs, device=self.device)

    """
    Properties.
    """

    @property
    def action_dim(self) -> int:
        return 3

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw_actions

    @property
    def processed_actions(self) -> torch.Tensor:
        """Body-frame velocity ``(vx, vy, wz)`` of the last streamed command. Shape is (num_envs, 3)."""
        return self._processed_actions

    @property
    def velocity_b(self) -> torch.Tensor:
        """Body-frame velocity the controller currently generates. Shape is (num_envs, 3)."""
        return self._velocity_b

    """
    Operations.
    """

    def process_actions(self, actions: torch.Tensor):
        self._raw_actions[:] = actions
        if self.cfg.smooth_reference:
            # the correction streamed at the end of the last decision, from where this one is interpolated
            self._previous_correction[:] = self._interpolated_correction()
            self._correction[:] = self._raw_actions * self._scale
            self._decision_time[:] = self._time
            return
        command = self._raw_actions * self._scale
        if self._command is not None:
            command = command + self._command.ref_base_vel_b
        self._processed_actions = self._limited(command)

    def _limited(self, command: torch.Tensor) -> torch.Tensor:
        command = torch.clamp(command, -self._velocity_limit, self._velocity_limit)
        if self.cfg.wheel_speed_limit is not None:
            # the fastest mecanum wheel; scale the whole command so it stays at the limit
            command = command * self._wheel_scale(command).unsqueeze(-1)
        return command

    def _interpolated_correction(self) -> torch.Tensor:
        step_dt = self._env.step_dt
        fraction = torch.clamp((self._time - self._decision_time) / step_dt, 0.0, 1.0).unsqueeze(-1)
        return self._previous_correction + fraction * (self._correction - self._previous_correction)

    def apply_actions(self):
        # every streamed command re-plans the ramp from the velocity generated so far
        send = torch.floor(self._time * self.cfg.stream_rate + 1e-6).long()
        sending = send > self._sent
        if self.cfg.smooth_reference and bool(sending.any()):
            # the command time is the end of this decision: the motion time now is one decision before it
            motion = self._command.motion
            elapsed = torch.clamp(self._time - self._decision_time, 0.0, self._env.step_dt)
            times = self._command.time - self._env.step_dt + elapsed
            command = self._limited(motion.sample(motion.base_vel_b, times) + self._interpolated_correction())
            self._processed_actions = torch.where(sending.unsqueeze(-1), command, self._processed_actions)
        if bool(sending.any()):
            delta = (self._processed_actions - self._velocity_b)[sending].abs()
            self._rate[sending] = torch.minimum(
                self._acceleration_limit.expand_as(delta), delta / self.cfg.minimum_time
            )
            self._sent[sending] = send[sending]
        step = self._rate * self._dt
        self._velocity_b += torch.clamp(self._processed_actions - self._velocity_b, -step, step)
        if self.cfg.wheel_speed_limit is not None:
            # the per-axis ramp can leave the wheel limit on its way to an allowed command (the robot's controller
            # ramps all axes together and stays inside); keep the realized velocity inside too
            self._velocity_b *= self._wheel_scale(self._velocity_b).unsqueeze(-1)
        self._time += self._dt
        # body-frame velocity to world-frame joint velocities
        velocity = self._velocity_b * self._gain
        yaw = self._asset.data.joint_pos.torch[:, self._joint_ids[2]]
        cos, sin = torch.cos(yaw), torch.sin(yaw)
        self._joint_velocity[:, 0] = cos * velocity[:, 0] - sin * velocity[:, 1]
        self._joint_velocity[:, 1] = sin * velocity[:, 0] + cos * velocity[:, 1]
        self._joint_velocity[:, 2] = velocity[:, 2]
        self._asset.actuators.target_command.set_velocity_index(value=self._joint_velocity, joint_ids=self._joint_ids)

    def _wheel_scale(self, velocity: torch.Tensor) -> torch.Tensor:
        """Factor <= 1 that brings the fastest mecanum wheel of body-frame velocities (N, 3) to the limit."""
        rim = velocity[:, 0].abs() + velocity[:, 1].abs() + self.cfg.mecanum_lever * velocity[:, 2].abs()
        allowed = self.cfg.wheel_speed_limit * self.cfg.wheel_radius
        return torch.clamp(allowed / rim.clamp(min=1e-9), max=1.0)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        if env_ids is None:
            env_ids = slice(None)
        self._raw_actions[env_ids] = 0.0
        # the controller starts from the velocity the base has (the reset state may be moving)
        velocity_w = self._asset.data.joint_vel.torch[env_ids][:, self._joint_ids]
        yaw = self._asset.data.joint_pos.torch[env_ids][:, self._joint_ids[2]]
        cos, sin = torch.cos(yaw), torch.sin(yaw)
        velocity_b = torch.stack(
            (
                cos * velocity_w[:, 0] + sin * velocity_w[:, 1],
                -sin * velocity_w[:, 0] + cos * velocity_w[:, 1],
                velocity_w[:, 2],
            ),
            dim=-1,
        )
        self._velocity_b[env_ids] = velocity_b
        self._processed_actions[env_ids] = velocity_b
        self._rate[env_ids] = 0.0
        self._time[env_ids] = 0.0
        self._sent[env_ids] = -1
        if self.cfg.smooth_reference:
            self._correction[env_ids] = 0.0
            self._previous_correction[env_ids] = 0.0
            self._decision_time[env_ids] = 0.0
        if self.cfg.tracking_gain_range is not None:
            self._gain[env_ids] = torch.empty_like(self._gain[env_ids]).uniform_(*self.cfg.tracking_gain_range)
