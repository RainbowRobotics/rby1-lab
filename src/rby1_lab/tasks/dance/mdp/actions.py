# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ActionTerm

from rby1_lab.tasks.reach.mdp.actions import ReferenceJointPositionAction
from rby1_lab.tasks.reach.mdp.reference_generator import _END, _V0, stream_fraction, stream_tick

from .motion import reference_limit_report

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv

    from rby1_lab.tasks.reach.mdp.reference_generator import TrapezoidalGenerator

    from .actions_cfg import ReferenceTrackingJointPositionActionCfg, Se2VelocityActionCfg
    from .commands import MotionPhaseCommand

logger = logging.getLogger(__name__)


def _start_coasting(
    generator: TrapezoidalGenerator,
    env_ids: Sequence[int] | torch.Tensor | slice,
    position: torch.Tensor,
    velocity: torch.Tensor,
    coast_time: float,
) -> None:
    """Reset a generator to a plan that coasts: ``position + velocity * t`` until ``coast_time``, then at rest there.

    :meth:`~rby1_lab.tasks.reach.mdp.reference_generator.TrapezoidalGenerator.reset` holds still. Here segment 0 of
    every moving joint starts at ``position`` with ``velocity`` and no acceleration, and all its segments end at
    ``coast_time`` (the segment layout of ``reference_generator._plan``), so ``at_time`` gives ``position + velocity *
    t`` with the velocity ``velocity`` (no stretch) and the next ``update`` re-plans from that motion, as from any
    plan. A joint with zero velocity keeps the plan of ``reset`` and a group without a moving joint its zero total
    time: a start at rest is ``reset`` bit for bit.

    Args:
        generator: The generator.
        env_ids: Environments to reset.
        position: Position at time 0 [rad]. Shape is (len(env_ids), num_joints).
        velocity: Velocity of the coast [rad/s], shaped like ``position``.
        coast_time: Time at which the coast ends [s].
    """
    generator.reset(env_ids, position)
    end = (velocity != 0.0).to(position.dtype) * coast_time
    generator.coeffs[env_ids, :, :, _END] = end.unsqueeze(-1)
    generator.coeffs[env_ids, :, 0, _V0] = velocity
    generator.target[env_ids] = position + velocity * coast_time
    # a group lasts as long as its slowest joint, as in update()
    total = torch.zeros(end.shape[0], generator.num_groups, dtype=end.dtype, device=end.device)
    generator.total_time[env_ids] = total.scatter_reduce(
        1, generator.groups.expand_as(end), end, reduce="amax", include_self=True
    )


class ReferenceTrackingJointPositionAction(ReferenceJointPositionAction):
    """Joint position targets as offsets from the reference motion, through the robot's reference generator.

    The target of a decision is ``q_ref(t) + scale * action``, with ``t`` the command time of the
    motion command. A zero action therefore replays the reference, which is what the runtime streams
    in its playback stage; the policy learns the corrections that make the robot follow it better.

    With :attr:`~.actions_cfg.ReferenceTrackingJointPositionActionCfg.smooth_targets` every streamed command is the
    reference one decision ahead of its own send time plus the correction interpolated from the last decision's to
    this one's, both taken at the command's nominal send time as the runtime's control mode computes them
    (``DanceCommandLaw`` in ``deploy/rby1_reach_runtime/dance_command_law.py``), whichever physics step sends it.
    :attr:`processed_actions` stays the target of the decision; :attr:`streamed_target` is the command last sent.

    At start the term compares the reference with the range its targets are clipped to and with the limits of its
    commands, and warns or refuses as :attr:`~.actions_cfg.ReferenceTrackingJointPositionActionCfg.reference_check`
    says.

    With :attr:`~.actions_cfg.ReferenceTrackingJointPositionActionCfg.start_moving` a reset starts the generator at the
    joints' measured velocity instead of at rest (:meth:`_start_moving`).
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
        self._check_reference()

        if cfg.smooth_targets:
            if cfg.generator != "exact":
                raise ValueError("smooth_targets needs the exact generator (it streams at the stream rate).")
            self._correction = torch.zeros_like(self._ref_pos)
            self._previous_correction = torch.zeros_like(self._ref_pos)
            # stream index of the decision's first command: the runtime interpolates in stream periods since it
            self._decision_send = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

    def _check_reference(self) -> None:
        """Warn about, or refuse, a reference motion that asks for more than this term's commands allow."""
        if self.cfg.reference_check not in ("warn", "error", "off"):
            raise ValueError(f"reference_check must be 'warn', 'error' or 'off', got {self.cfg.reference_check!r}.")
        if self.cfg.reference_check == "off":
            return
        # the tightest range over the environments: one reference serves them all
        lower = self.position_limits[..., 0].amax(dim=0)
        upper = self.position_limits[..., 1].amin(dim=0)
        if self.cfg.clip is not None:
            lower = torch.maximum(lower, self._clip[..., 0].amax(dim=0))
            upper = torch.minimum(upper, self._clip[..., 1].amin(dim=0))
        motion = self._command.motion
        lines = reference_limit_report(
            self.joint_names,
            motion.joint_pos.cpu().numpy(),
            motion.dt,
            lower.cpu().numpy(),
            upper.cpu().numpy(),
            self.velocity_limit.cpu().numpy(),
            self.acceleration_limit.cpu().numpy(),
        )
        if not lines:
            return
        message = (
            f"The reference motion '{motion.path}' asks for more than the joint commands allow: {'; '.join(lines)}."
        )
        if self.cfg.reference_check == "error":
            raise ValueError(f"{message} Set reference_check='warn' to start with it anyway.")
        logger.warning(message)

    def process_actions(self, actions: torch.Tensor):
        self._raw_actions[:] = actions
        if self.cfg.smooth_targets:
            # the correction streamed at the end of the last decision, from where this one is interpolated
            send = stream_tick(self._step, self._dt, self.cfg.stream_rate)
            self._previous_correction[:] = self._interpolated_correction(self._stream_fraction(send))
            self._correction[:] = self._raw_actions * self._scale
            self._decision_send[:] = send
        target = self._raw_actions * self._scale + self._command.ref_joint_pos
        if self.cfg.clip is not None:
            target = torch.clamp(target, min=self._clip[:, :, 0], max=self._clip[:, :, 1])
        self._processed_actions = torch.clamp(target, self._limits[..., 0], self._limits[..., 1])

    def _stream_fraction(self, send: torch.Tensor) -> torch.Tensor:
        """Fraction of the decision at the command ``send`` (:func:`stream_fraction`)."""
        return stream_fraction(send, self._decision_send, self._env.step_dt, self.cfg.stream_rate)

    def _interpolated_correction(self, fraction: torch.Tensor) -> torch.Tensor:
        fraction = fraction.unsqueeze(-1)
        return self._previous_correction + fraction * (self._correction - self._previous_correction)

    def _lead_limited_goal(self) -> torch.Tensor:
        if not self.cfg.smooth_targets:
            return super()._lead_limited_goal()
        # the command time is the end of this decision; the stream runs one decision ahead of the motion time. The
        # command of this physics step is computed for its nominal send time, as the runtime computes every command:
        # the 4 ms physics step lands on every other 10 ms send 2 ms late
        motion = self._command.motion
        fraction = self._stream_fraction(self._send_now)
        target = motion.sample(motion.joint_pos, self._command.time + fraction * self._env.step_dt)
        target = target + self._interpolated_correction(fraction)
        if self.cfg.clip is not None:
            target = torch.clamp(target, min=self._clip[:, :, 0], max=self._clip[:, :, 1])
        target = torch.clamp(target, self._limits[..., 0], self._limits[..., 1])
        if self.cfg.max_target_lead is not None:
            joint_pos = self._asset.data.joint_pos.torch[:, self._joint_ids]
            target = torch.clamp(target, joint_pos - self.cfg.max_target_lead, joint_pos + self.cfg.max_target_lead)
        return target

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        if self.cfg.start_moving:
            self._start_moving(ids)
        if self.cfg.smooth_targets:
            self._correction[ids] = 0.0
            self._previous_correction[ids] = 0.0
            self._decision_send[ids] = 0

    def _start_moving(self, env_ids: Sequence[int] | torch.Tensor | slice) -> None:
        """Let the generator move on with the joints' measured velocity ``v`` after the parent's reset held it still.

        The filtered reference stays on the measured joints ``q``, and the generator starts ``v tau`` ahead of them,
        ``tau = dt (1 - alpha) / alpha`` being the low-pass filter's lag behind a ramp (no lag without a filter).
        ``q`` is that ramp's steady-state filter output one physics step later, so the first target leads ``q`` by
        ``v dt (1 - alpha)``, a lead that shrinks by ``1 - alpha`` every step. The generator coasts for one decision,
        to one decision ahead, and the first command re-plans from that motion as from any plan, as the base term
        continues its ramp. A joint faster than the command velocity limit coasts at the limit, the fastest state the
        robot's generator has. A joint whose coast would start or end outside the soft limits is held as before: its
        start keeps the braking.
        """
        joint_pos = self.measured_joint_pos[env_ids]
        velocity = torch.clamp(self.measured_joint_vel[env_ids], -self._velocity_limit, self._velocity_limit)
        alpha = self._alpha[env_ids]
        position = joint_pos + velocity * (self._dt * (1.0 - alpha) / alpha)
        coast_time = self._env.step_dt
        goal = position + velocity * coast_time
        lower, upper = self._limits[env_ids].unbind(-1)
        inside = (position >= lower) & (position <= upper) & (goal >= lower) & (goal <= upper)
        velocity = torch.where(inside, velocity, torch.zeros_like(velocity))
        position = torch.where(inside, position, joint_pos)
        if self.cfg.generator == "exact":
            _start_coasting(self._generator, env_ids, position, velocity, coast_time)
        # the approximate generator's state is this pair
        self._ref_pos[env_ids] = position
        self._ref_vel[env_ids] = velocity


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
    targets do, both at the command's nominal send time as the runtime computes them. Without it one command per
    decision is held, which turns a changing reference velocity into steps the ramp chases at the acceleration limit.
    Commands fall on the physics steps of their send times as the joint stream's do
    (:func:`~rby1_lab.tasks.reach.mdp.reference_generator.stream_tick`).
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
        # the clock is the integer physics step, as the joint stream's: a float32 sum of steps sends commands late
        self._step = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._sent = torch.full((self.num_envs,), -1, dtype=torch.long, device=self.device)
        self._gain = torch.ones(self.num_envs, 1, device=self.device)
        self._joint_velocity = torch.zeros(self.num_envs, 3, device=self.device)
        if cfg.smooth_reference:
            if self._command is None:
                raise ValueError("smooth_reference needs a motion command: set command_name.")
            self._correction = torch.zeros(self.num_envs, 3, device=self.device)
            self._previous_correction = torch.zeros(self.num_envs, 3, device=self.device)
            self._decision_send = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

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
            send = stream_tick(self._step, self._dt, self.cfg.stream_rate)
            self._previous_correction[:] = self._interpolated_correction(self._stream_fraction(send))
            self._correction[:] = self._raw_actions * self._scale
            self._decision_send[:] = send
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

    def _stream_fraction(self, send: torch.Tensor) -> torch.Tensor:
        """Fraction of the decision at the command ``send``, as the joint term's (:func:`stream_fraction`)."""
        return stream_fraction(send, self._decision_send, self._env.step_dt, self.cfg.stream_rate)

    def _interpolated_correction(self, fraction: torch.Tensor) -> torch.Tensor:
        fraction = fraction.unsqueeze(-1)
        return self._previous_correction + fraction * (self._correction - self._previous_correction)

    def apply_actions(self):
        # every streamed command re-plans the ramp from the velocity generated so far
        send = stream_tick(self._step, self._dt, self.cfg.stream_rate)
        sending = send > self._sent
        if self.cfg.smooth_reference and bool(sending.any()):
            # the command time is the end of this decision: the motion time of the command is one decision before it
            # plus its nominal send time into the decision, as the runtime computes it whichever physics step sends it
            motion = self._command.motion
            step_dt = self._env.step_dt
            fraction = self._stream_fraction(send)
            times = self._command.time - step_dt + fraction * step_dt
            command = self._limited(motion.sample(motion.base_vel_b, times) + self._interpolated_correction(fraction))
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
        self._step += 1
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
        self._step[env_ids] = 0
        self._sent[env_ids] = -1
        if self.cfg.smooth_reference:
            self._correction[env_ids] = 0.0
            self._previous_correction[env_ids] = 0.0
            self._decision_send[env_ids] = 0
        if self.cfg.tracking_gain_range is not None:
            self._gain[env_ids] = torch.empty_like(self._gain[env_ids]).uniform_(*self.cfg.tracking_gain_range)
