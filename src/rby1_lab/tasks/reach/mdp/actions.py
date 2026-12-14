# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

import isaaclab.utils.string as string_utils
from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction

from .core_impedance import ARM_TORQUE_DELAY, CoreImpedanceLaw
from .reference_generator import TrapezoidalGenerator, stream_tick

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

    from .actions_cfg import ReferenceJointPositionActionCfg


class ReferenceJointPositionAction(JointPositionAction):
    r"""Joint position action whose targets pass through the robot's reference generator.

    The RB-Y1 controller does not apply a streamed joint position command directly. It plans a
    velocity- and acceleration-limited trajectory toward the latest command; in joint position mode
    it also low-pass filters that trajectory before the joint servo tracks it, in joint impedance
    mode the trajectory is the reference of the impedance law. This term reproduces that path at the
    physics rate, so a policy trained with it sees the same lag between its action and the joint
    reference as on the robot.

    Two generator models are available (:attr:`~ReferenceJointPositionActionCfg.generator`):

    * ``"approximate"`` (release policy): every physics step the trajectory state :math:`(p, v)` moves
      toward the commanded position :math:`g` with the per-joint time-optimal law

      .. math::

         v^* = \operatorname{sign}(g - p) \min\left(v_{max}, \sqrt{2 a_{max} |g - p|},
         \frac{2 |g - p|}{T_{min}}\right), \qquad
         v \leftarrow v + \operatorname{clip}(v^* - v, \pm a_{max} \Delta t), \qquad
         p \leftarrow p + v \Delta t

    * ``"exact"``: the controller's synchronized trapezoidal generator
      (:class:`~.reference_generator.TrapezoidalGenerator`), one per
      :attr:`~ReferenceJointPositionActionCfg.synchronization_groups`. The runtime streams a command every
      ``1 / stream_rate`` seconds; each command reaches the controller after a per-episode delay
      and re-plans the generator from the position and velocity it generated last. A command is computed on the
      first physics step at or after its nominal send time (:func:`~.reference_generator.stream_tick`); the
      last one sent is :attr:`streamed_target`.

    In joint position mode the trajectory is then filtered with a first-order low-pass filter,

    .. math::

       y \leftarrow y + \alpha (p - y), \qquad \alpha = \frac{2 \pi f_c \Delta t}{1 + 2 \pi f_c \Delta t},

    and :math:`y` is sent to the joints as the position target. In joint impedance mode :math:`p`
    and its velocity are sent as position and velocity targets, so the simulated joint drive acts
    as the impedance law :math:`K (p - q) + D (\dot p - \dot q)`. Optionally a torque
    :math:`-\delta\, g(q)` adds a gravity-model error (the robot compensates gravity with its model)
    and a per-episode constant torque the friction band of the robot's joints.

    The commanded position is clipped to the soft joint limits, as the controller rejects targets
    outside its limits. It is also clipped to
    :attr:`~ReferenceJointPositionActionCfg.max_target_lead` around the measured joint position, as
    the deployment runtime does before it sends a command. On reset the generator starts at rest at
    the measured joint positions.
    """

    cfg: ReferenceJointPositionActionCfg
    """The configuration of the action term."""

    _SEND_SLOTS = 3
    """Commands in flight between sending and arrival; the delay is below two stream periods."""

    def __init__(self, cfg: ReferenceJointPositionActionCfg, env: ManagerBasedEnv):
        cfg.validate_controller()
        super().__init__(cfg, env)
        self._dt = env.physics_dt
        self._limits = self._asset.data.soft_joint_pos_limits.torch[:, self._joint_ids].clone()
        self._joint_index = None if isinstance(self._joint_ids, slice) else self._joint_ids
        num_joints = self._limits.shape[1]
        self._velocity_limit = self._limit_tensor(cfg.velocity_limit, num_joints, "velocity_limit")
        self._acceleration_limit = self._limit_tensor(cfg.acceleration_limit, num_joints, "acceleration_limit")
        # trajectory state and filtered reference
        joint_pos = self._asset.data.joint_pos.torch[:, self._joint_ids].clone()
        self._ref_pos = joint_pos.clone()
        self._ref_vel = torch.zeros_like(self._ref_pos)
        self._filtered = self._ref_pos.clone()
        self._alpha = torch.full(
            (self.num_envs, 1),
            self._filter_gain(cfg.cutoff_frequency) if cfg.cutoff_frequency else 1.0,
            device=self.device,
        )
        # the commanded position starts where the joints are
        self._processed_actions = self._ref_pos.clone()
        self._feedforward_velocity = (
            cfg.feedforward_velocity if cfg.feedforward_velocity is not None else cfg.controller == "impedance"
        )
        # exact generator: per-environment clock, command stream and plan origin
        if cfg.generator == "exact":
            if self._dt >= 1.0 / cfg.stream_rate:
                raise ValueError("The exact generator needs a physics step shorter than the stream period.")
            num_joints = self._ref_pos.shape[1]
            self._generator = TrapezoidalGenerator(
                self.num_envs, num_joints, self.device, groups=self._synchronization_groups(num_joints)
            )
            self._generator.reset(slice(None), joint_pos)
            # the clock is the integer physics step: a float32 sum of steps drifts and sends a command a step late
            self._step = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
            self._time = torch.zeros(self.num_envs, device=self.device)
            """Time since the reset at the current physics step [s], ``_step * physics_dt`` (not a running sum)."""
            self._origin = torch.zeros(self.num_envs, device=self.device)
            self._delay = torch.zeros(self.num_envs, device=self.device)
            self._sent = torch.full((self.num_envs,), -1, dtype=torch.long, device=self.device)
            self._send_now = torch.full((self.num_envs,), -1, dtype=torch.long, device=self.device)
            """Stream index of the current physics step, for subclasses that compute a command for its send time."""
            self._arrived = torch.full((self.num_envs,), -1, dtype=torch.long, device=self.device)
            self._goals = joint_pos.unsqueeze(1).repeat(1, self._SEND_SLOTS, 1)
            self._env_index = torch.arange(self.num_envs, device=self.device)
        # gravity-model error and friction-band bias
        self._gravity_error = torch.zeros(self.num_envs, 1, device=self.device)
        self._bias = torch.zeros_like(self._ref_pos)
        if cfg.bias_torque_limits is not None:
            if len(cfg.bias_torque_limits) != self._ref_pos.shape[1]:
                raise ValueError("bias_torque_limits needs one bound per commanded joint.")
            self._bias_limits = torch.tensor(cfg.bias_torque_limits, device=self.device)
        # explicit core impedance law
        self._core_law = None
        if cfg.impedance_law == "core":
            num_joints = self._ref_pos.shape[1]
            self._mass_ids = (
                list(range(self._asset.num_joints)) if isinstance(self._joint_ids, slice) else list(self._joint_ids)
            )
            drive_gains = torch.cat(
                (
                    self._asset.data.joint_stiffness.torch[:, self._joint_ids],
                    self._asset.data.joint_damping.torch[:, self._joint_ids],
                ),
                dim=1,
            )
            if bool((drive_gains.abs() > 1e-6).any()):
                raise ValueError("impedance_law='core' applies the law as effort: the joint drives need zero gains.")
            delay = cfg.core_torque_delay if cfg.core_torque_delay is not None else ARM_TORQUE_DELAY[:num_joints]
            self._core_law = CoreImpedanceLaw(
                self.num_envs,
                cfg.command_stiffness,
                cfg.command_damping_ratio,
                cfg.command_torque_limit,
                self._dt,
                torque_delay=delay,
                integral_gain=cfg.core_integral_gain,
                integral_limit=cfg.core_integral_limit,
                integral_deadband=cfg.core_integral_deadband,
                integral_error_max=cfg.core_integral_error_max,
                device=self.device,
            )
            self._core_law.reset(slice(None), joint_pos)

    """
    Properties.
    """

    @property
    def reference(self) -> torch.Tensor:
        """The joint position reference sent to the joints. Shape is (num_envs, action_dim)."""
        return self._filtered

    @property
    def reference_velocity(self) -> torch.Tensor:
        """The velocity of the generated trajectory. Shape is (num_envs, action_dim)."""
        return self._ref_vel

    @property
    def streamed_target(self) -> torch.Tensor:
        """The joint position target of the last command streamed to the controller [rad].

        What the runtime sends: the commanded position clipped to the soft limits and to
        :attr:`~ReferenceJointPositionActionCfg.max_target_lead` around the joints measured at the send. A subclass that
        computes every command for its own send time streams something else than :attr:`processed_actions`, the
        target of the decision. The approximate generator has no stream and returns the target it follows now. Shape
        is (num_envs, action_dim); a new tensor.
        """
        if self.cfg.generator != "exact":
            # without a lead limit the goal is the term's own processed actions
            return self._lead_limited_goal().clone()
        # the goals ring keeps every command in flight; before the first send all its slots hold the reset posture
        return self._goals[self._env_index, self._sent.clamp(min=0) % self._SEND_SLOTS]

    @property
    def joint_names(self) -> list[str]:
        """Names of the commanded joints, in action order."""
        return list(self._joint_names)

    @property
    def joint_ids(self) -> torch.Tensor | slice:
        """Indices of the commanded joints in the articulation, in action order.

        ``slice(None)`` when the term commands every joint of the articulation in its order; either form indexes
        the articulation's joint tensors. The term's own index tensor: do not modify it.
        """
        return self._joint_ids

    @property
    def velocity_limit(self) -> torch.Tensor:
        """Velocity limit of the generator per commanded joint [rad/s]. Shape is (action_dim,).

        A view of the term's own tensor (one value may serve all joints), not a copy, since terms read it on every
        step: do not modify it.
        """
        return self._velocity_limit.expand(self.action_dim)

    @property
    def acceleration_limit(self) -> torch.Tensor:
        """Acceleration limit of the generator per commanded joint [rad/s^2]. Shape is (action_dim,).

        A view of the term's own tensor (one value may serve all joints), not a copy, since terms read it on every
        step: do not modify it.
        """
        return self._acceleration_limit.expand(self.action_dim)

    @property
    def position_limits(self) -> torch.Tensor:
        """Soft joint limits ``(lower, upper)`` the commanded positions are clipped to [rad].

        Shape is (num_envs, action_dim, 2). The term's own tensor: do not modify it.
        """
        return self._limits

    @property
    def measured_joint_pos(self) -> torch.Tensor:
        """Measured positions of the commanded joints [rad]. Shape is (num_envs, action_dim)."""
        return self._asset.data.joint_pos.torch[:, self._joint_ids]

    @property
    def measured_joint_vel(self) -> torch.Tensor:
        """Measured velocities of the commanded joints [rad/s]. Shape is (num_envs, action_dim)."""
        return self._asset.data.joint_vel.torch[:, self._joint_ids]

    """
    Operations.
    """

    def process_actions(self, actions: torch.Tensor):
        previous_target = self._processed_actions.clone()
        super().process_actions(actions)
        if self.cfg.relative_anchor == "measured":
            self._processed_actions = self._processed_actions + self._asset.data.joint_pos.torch[:, self._joint_ids]
        elif self.cfg.relative_anchor == "target":
            self._processed_actions = self._processed_actions + previous_target
        self._processed_actions = torch.clamp(self._processed_actions, self._limits[..., 0], self._limits[..., 1])

    def apply_actions(self):
        if self.cfg.generator == "exact":
            self._advance_exact()
        else:
            self._advance_approximate()
        targets = self._asset.actuators.target_command
        targets.set_position_index(value=self._filtered, joint_ids=self._joint_index)
        if self._feedforward_velocity:
            targets.set_velocity_index(value=self._ref_vel, joint_ids=self._joint_index)
        effort = None
        if self._core_law is not None:
            mass = self._asset.data.mass_matrix.torch
            if not self.cfg.core_mass_with_armature:
                mass = mass - torch.diag_embed(self._asset.data.joint_armature.torch)
            effort = self._core_law.compute(
                self._asset.data.joint_pos.torch[:, self._joint_ids],
                self._ref_pos,
                self._ref_vel,
                mass,
                mass_ids=self._mass_ids,
            )
        if self.cfg.gravity_error_scale_range is not None or self.cfg.bias_torque_limits is not None:
            effort = self._bias if effort is None else effort + self._bias
            if self.cfg.gravity_error_scale_range is not None:
                gravity = self._asset.data.gravity_compensation_forces.torch[:, self._joint_ids]
                effort = effort - self._gravity_error * gravity
        if effort is not None:
            targets.set_effort_index(value=effort, joint_ids=self._joint_index)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        super().reset(env_ids)
        if env_ids is None:
            env_ids = slice(None)
        joint_pos = self._asset.data.joint_pos.torch[:, self._joint_ids][env_ids]
        self._ref_pos[env_ids] = joint_pos
        self._ref_vel[env_ids] = 0.0
        self._filtered[env_ids] = joint_pos
        self._processed_actions[env_ids] = joint_pos
        if self.cfg.cutoff_frequency_scale_range is not None:
            scale = torch.empty_like(self._alpha[env_ids]).uniform_(*self.cfg.cutoff_frequency_scale_range)
            cutoff = self.cfg.cutoff_frequency * scale
            omega = 2.0 * math.pi * cutoff * self._dt
            self._alpha[env_ids] = omega / (1.0 + omega)
        if self.cfg.generator == "exact":
            self._generator.reset(env_ids, joint_pos)
            self._step[env_ids] = 0
            self._time[env_ids] = 0.0
            self._origin[env_ids] = 0.0
            self._sent[env_ids] = -1
            self._send_now[env_ids] = -1
            self._arrived[env_ids] = -1
            self._goals[env_ids] = joint_pos.unsqueeze(1)
            if self.cfg.command_delay_range is not None:
                self._delay[env_ids] = torch.empty_like(self._delay[env_ids]).uniform_(*self.cfg.command_delay_range)
        if self.cfg.gravity_error_scale_range is not None:
            self._gravity_error[env_ids] = torch.empty_like(self._gravity_error[env_ids]).uniform_(
                *self.cfg.gravity_error_scale_range
            )
        if self.cfg.bias_torque_limits is not None:
            unit = torch.empty_like(self._bias[env_ids]).uniform_(-1.0, 1.0)
            self._bias[env_ids] = unit * self._bias_limits
        if self._core_law is not None:
            self._core_law.reset(env_ids, joint_pos)
            for scale, scale_range in (
                (self._core_law.stiffness_scale, self.cfg.core_stiffness_scale_range),
                (self._core_law.damping_scale, self.cfg.core_damping_scale_range),
            ):
                if scale_range is not None:
                    scale[env_ids] = torch.empty_like(scale[env_ids]).uniform_(*scale_range)

    """
    Helper functions.
    """

    def _limit_tensor(
        self, value: float | Sequence[float] | dict[str, float], num_joints: int, name: str
    ) -> torch.Tensor:
        """Return a limit as a tensor of shape (1,) or (num_joints,); both broadcast over the environments.

        A dictionary maps joint name patterns to values and must cover every commanded joint.
        """
        if isinstance(value, dict):
            ids, _, values = string_utils.resolve_matching_names_values(value, self._joint_names)
            if len(ids) != num_joints:
                raise ValueError(f"{name} must give a value for every commanded joint: {self._joint_names}.")
            value = [values[ids.index(i)] for i in range(num_joints)]
        tensor = torch.as_tensor(value, dtype=torch.float32, device=self.device).reshape(-1)
        if tensor.numel() not in (1, num_joints):
            raise ValueError(f"{name} needs one value or one per commanded joint ({num_joints}), got {tensor.numel()}.")
        if bool((tensor <= 0.0).any()):
            raise ValueError(f"{name} must be positive.")
        return tensor

    def _synchronization_groups(self, num_joints: int) -> torch.Tensor | None:
        """Return the synchronization group of every commanded joint, or None for one group."""
        patterns = self.cfg.synchronization_groups
        if patterns is None:
            return None
        groups = torch.full((num_joints,), -1, dtype=torch.long)
        for group, pattern in enumerate(patterns):
            ids, _ = string_utils.resolve_matching_names([pattern], self._joint_names)
            if bool((groups[ids] >= 0).any()):
                raise ValueError(f"synchronization_groups: a joint matches more than one pattern ({pattern}).")
            groups[ids] = group
        if bool((groups < 0).any()):
            missing = [name for name, group in zip(self._joint_names, groups.tolist(), strict=True) if group < 0]
            raise ValueError(f"synchronization_groups must cover every commanded joint; missing: {missing}.")
        return groups

    def _lead_limited_goal(self) -> torch.Tensor:
        goal = self._processed_actions
        if self.cfg.max_target_lead is not None:
            joint_pos = self._asset.data.joint_pos.torch[:, self._joint_ids]
            goal = torch.clamp(goal, joint_pos - self.cfg.max_target_lead, joint_pos + self.cfg.max_target_lead)
        return goal

    def _advance_approximate(self) -> None:
        goal = self._lead_limited_goal()
        error = goal - self._ref_pos
        distance = error.abs()
        speed = torch.minimum(
            torch.sqrt(2.0 * self._acceleration_limit * distance), 2.0 * distance / self.cfg.minimum_time
        ).minimum(self._velocity_limit)
        max_step = self._acceleration_limit * self._dt
        self._ref_vel += torch.clamp(torch.sign(error) * speed - self._ref_vel, -max_step, max_step)
        self._ref_pos += self._ref_vel * self._dt
        self._filtered += self._alpha * (self._ref_pos - self._filtered)

    def _advance_exact(self) -> None:
        cfg = self.cfg
        rate = cfg.stream_rate
        now = self._time
        # the runtime sends a command every stream period with the target it computed then
        send = stream_tick(self._step, self._dt, rate)
        self._send_now[:] = send
        sending = send > self._sent
        if bool(sending.any()):
            ids = sending.nonzero(as_tuple=False).squeeze(-1)
            slots = send[ids] % self._SEND_SLOTS
            self._goals[ids, slots] = self._lead_limited_goal()[ids]
            self._sent[ids] = send[ids]
        # a command re-plans the generator when it reaches the controller
        arrive = stream_tick(self._step, self._dt, rate, self._delay)
        arriving = (arrive > self._arrived) & (arrive >= 0)
        if bool(arriving.any()):
            ids = arriving.nonzero(as_tuple=False).squeeze(-1)
            arrival = arrive[ids].float() / rate + self._delay[ids]
            # the generator starts from what it generated on the controller tick before the arrival
            last_tick = torch.clamp(arrival - cfg.controller_period - self._origin[ids], min=0.0)
            position, velocity = self._generator.at_time(last_tick, ids)
            goal = self._goals[ids, arrive[ids] % self._SEND_SLOTS]
            self._generator.update(
                ids, position, velocity, goal, self._velocity_limit, self._acceleration_limit, cfg.minimum_time
            )
            self._origin[ids] = arrival - cfg.controller_period
            self._arrived[ids] = arrive[ids]
        position, velocity = self._generator.at_time(torch.clamp(now - self._origin, min=0.0))
        self._ref_pos[:] = position
        self._ref_vel[:] = velocity
        if cfg.cutoff_frequency is None:
            self._filtered[:] = position
        else:
            self._filtered += self._alpha * (position - self._filtered)
        self._step += 1
        self._time.copy_(self._step.double() * self._dt)

    def _filter_gain(self, cutoff_frequency: float) -> float:
        omega = 2.0 * math.pi * cutoff_frequency * self._dt
        return omega / (1.0 + omega)
