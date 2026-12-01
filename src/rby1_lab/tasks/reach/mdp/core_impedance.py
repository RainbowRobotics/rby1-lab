# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The RB-Y1 controller's joint impedance law, computed explicitly as on the robot.

``core/control/impl/joint_impedance_control.h`` of the RB-Y1 core computes, every 2 ms control period,

.. math::

   \\tau = K e + \\zeta \\left(\\sqrt{M} \\sqrt{K} + \\sqrt{K} \\sqrt{M}\\right) \\dot e
   + C(q, \\dot q) \\dot q, \\qquad e = p - q, \\quad \\dot e = v - \\hat{\\dot q}

with the commanded stiffness :math:`K` (diagonal), the commanded damping ratio :math:`\\zeta`, the
model's joint-space mass matrix :math:`M(q)` and the generated reference :math:`(p, v)`, and clips
:math:`\\tau` to the commanded torque limit. The velocity :math:`\\hat{\\dot q}` is the robot state's,
which ``VelocityFilterEstimator`` estimates as the mean of the last five position differences
(``kVelocityEstimationAvgCount = 5`` in ``robots/rby1a/robot_hardware.h``), a 10 ms backward
difference. The drives apply the torque after a delay per joint group (fitted in the vendor
simulator with the core in the loop, rby1-sim-isaac ``FEEDFORWARD_DELAY_TICKS``).

:class:`CoreImpedanceLaw` reproduces that at any physics step: it keeps the joint positions and the
torques of the last steps, estimates the velocity over the same 10 ms window and returns the torque
computed the delay earlier, interpolating between physics steps. The Coriolis term is left out
(below 1 % of the stiffness torque at the arm speeds of the tasks). The torque is applied as joint
effort with the joint drive's stiffness and damping at zero.

The integral term of the ``feature/impedance-integral`` core (0524b7d, ``UpdateIntegralTorque``) is optional:
:math:`\\dot\\tau_I = g K e`, bounded by a limit per joint, held for 0.2 s after the command starts, while
:math:`|e|` is below a deadband or above ``error_max``, and toward a torque limit the unclipped torque already
reaches; it is added before the clip.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch

CONTROLLER_PERIOD = 0.002
"""Control period of the RB-Y1 core [s]."""

VELOCITY_AVG_COUNT = 5
"""Position differences the core averages into the joint velocity (``kVelocityEstimationAvgCount``)."""

INTEGRAL_HOLD_TIME = 0.2
"""Time after the command starts during which the core does not accumulate the integral [s] (kIntegralHoldTime)."""

ARM_TORQUE_DELAY = (0.0045, 0.0045, 0.0045, 0.012, 0.007, 0.007, 0.006)
"""Delay between the core's torque and the drive per arm joint [s].

Fitted with this law at 1/240 s physics against the robot's impedance steps (rby1_sysid replay_isaac --law core):

* shoulder 4.5 ms: overshoot of joints 0-2 10.7 / 10.0 / 29 % against the robot's 7.8-10.4 / 10.6-11.0 / 29.9-30.5 % at
  the stiffness 900 (2026-10-22), and 8.8-12.9 % against 10.3-14.1 % on joint 0 at the 3 Hz stiffness 791 (2026-10-23);
* elbow 12 ms: 9.7-10.1 % on the robot at the 3 Hz stiffness 196 with the integral term (error_max 0.035), between the
  10 ms (7.6-8.0 %) and 14 ms (11.0-11.3 %) replays; at the stiffness 500 the 10 ms of the vendor simulator gave 15 %
  against 12.9-16.9 %. Without the integral the robot's elbow sticks 11.6 mrad short of the target (K e = Coulomb
  friction), which PhysX joint friction does not reproduce (its static friction acts only at zero velocity);
* wrist 7 ms: 25-27 % against 19.8-35.6 % at the stiffness 500 (wrist 6 / 8 / 10 ms gave 21 / 31 / 41 %);
* roll 6 ms (vendor simulator, 3 ticks): 30 % against 24.9-29.8 % at the stiffness 1000.

The damping uses the mass matrix with the rotor inertia (PhysX's): with the link inertias alone, as the core's model,
joint 0 overshoots 30-37 % against the robot's 10-14 % at the 3 Hz stiffness (2026-10-23).
"""


class CoreImpedanceLaw:
    """Explicit joint impedance law of the RB-Y1 core with its velocity estimate and torque delay.

    Args:
        num_envs: Number of environments.
        stiffness: Commanded stiffness per joint [N*m/rad], shape (num_joints,).
        damping_ratio: Commanded damping ratio [-].
        torque_limit: Commanded torque limit per joint [N*m], shape (num_joints,).
        physics_dt: Physics step at which :meth:`compute` is called [s].
        torque_delay: Delay of the applied torque per joint [s], or None for no delay.
        velocity_window: Span of the backward difference that estimates the velocity [s].
        integral_gain: Integral gain [1/s]; 0 disables the integral term.
        integral_limit: Bound of the integral torque per joint [N*m].
        integral_deadband: No accumulation while the position error is below it [rad].
        integral_error_max: No accumulation while the position error is above it [rad].
        device: Torch device.
    """

    def __init__(
        self,
        num_envs: int,
        stiffness: Sequence[float] | torch.Tensor,
        damping_ratio: float,
        torque_limit: Sequence[float] | torch.Tensor,
        physics_dt: float,
        torque_delay: Sequence[float] | None = None,
        velocity_window: float = VELOCITY_AVG_COUNT * CONTROLLER_PERIOD,
        integral_gain: float = 0.0,
        integral_limit: Sequence[float] | None = None,
        integral_deadband: float = 0.0,
        integral_error_max: float = 0.0,
        device: str | torch.device = "cpu",
    ):
        self.device = device
        self.dt = physics_dt
        self.stiffness = torch.as_tensor(stiffness, dtype=torch.float32, device=device).flatten()
        self.num_joints = self.stiffness.numel()
        self.stiffness_sqrt = self.stiffness.clamp(min=0.0).sqrt()
        self.damping_ratio = float(damping_ratio)
        self.torque_limit = torch.as_tensor(torque_limit, dtype=torch.float32, device=device).flatten()
        delay = [0.0] * self.num_joints if torque_delay is None else list(torque_delay)
        if len(delay) != self.num_joints or len(self.torque_limit) != self.num_joints:
            raise ValueError("stiffness, torque_limit and torque_delay need one value per joint.")
        self.velocity_window = float(velocity_window)
        # history in physics steps, newest first; long enough for the velocity window and the largest delay
        self._lag_steps = self.velocity_window / physics_dt
        self._delay_steps = torch.tensor(delay, dtype=torch.float32, device=device) / physics_dt
        length = int(math.ceil(max(self._lag_steps, float(self._delay_steps.max()))) + 2)
        self._positions = torch.zeros(length, num_envs, self.num_joints, device=device)
        self._torques = torch.zeros_like(self._positions)
        # interpolation weights of the delayed torque, per joint
        lower = self._delay_steps.floor().long()
        self._delay_lower = lower
        self._delay_frac = self._delay_steps - lower.float()
        self.velocity_estimate = torch.zeros(num_envs, self.num_joints, device=device)
        # integral term
        self.integral_gain = float(integral_gain)
        self.integral_limit = torch.as_tensor(
            integral_limit if integral_limit is not None else [0.0] * self.num_joints,
            dtype=torch.float32,
            device=device,
        ).flatten()
        self.integral_deadband = float(integral_deadband)
        self.integral_error_max = float(integral_error_max)
        self.integral_torque = torch.zeros(num_envs, self.num_joints, device=device)
        self._time = torch.zeros(num_envs, 1, device=device)
        # per-environment scales of the stiffness and the damping (plant randomization)
        self.stiffness_scale = torch.ones(num_envs, 1, device=device)
        self.damping_scale = torch.ones(num_envs, 1, device=device)

    def reset(self, env_ids: Sequence[int] | slice | torch.Tensor, joint_pos: torch.Tensor) -> None:
        """Restart the history of some environments at rest at ``joint_pos`` with zero torque."""
        self._positions[:, env_ids] = joint_pos.unsqueeze(0)
        self._torques[:, env_ids] = 0.0
        self.velocity_estimate[env_ids] = 0.0
        self.integral_torque[env_ids] = 0.0
        self._time[env_ids] = 0.0

    def compute(
        self,
        joint_pos: torch.Tensor,
        ref_pos: torch.Tensor,
        ref_vel: torch.Tensor,
        mass_matrix: torch.Tensor,
        mass_ids: Sequence[int] | torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Advance one physics step and return the torque the drives apply now.

        Args:
            joint_pos: Measured joint positions, shape (num_envs, num_joints).
            ref_pos: Generated reference position, shape (num_envs, num_joints).
            ref_vel: Generated reference velocity, shape (num_envs, num_joints).
            mass_matrix: Joint-space mass matrix, shape (num_envs, m, m). Its square root is taken
                before the joints' block is extracted, as the core does with the whole robot's matrix.
            mass_ids: Indices of the joints in ``mass_matrix``; None if it holds exactly the joints.
        """
        self._positions = torch.roll(self._positions, 1, dims=0)
        self._positions[0] = joint_pos
        # backward difference over the velocity window, interpolated between stored steps
        lag = self._lag_steps
        lower = int(math.floor(lag))
        frac = lag - lower
        upper = min(lower + 1, len(self._positions) - 1)
        lagged = self._positions[lower] * (1.0 - frac) + self._positions[upper] * frac
        self.velocity_estimate = (joint_pos - lagged) / self.velocity_window
        # damping from the square root of the mass matrix
        eigenvalues, eigenvectors = torch.linalg.eigh(mass_matrix)
        root = eigenvectors @ torch.diag_embed(eigenvalues.clamp(min=1e-8).sqrt()) @ eigenvectors.transpose(-1, -2)
        if mass_ids is not None:
            ids = torch.as_tensor(mass_ids, device=root.device)
            root = root[:, ids][:, :, ids]
        error_rate = ref_vel - self.velocity_estimate
        sk = self.stiffness_sqrt * self.stiffness_scale.sqrt()
        damping_torque = torch.einsum("eij,ej->ei", root, sk * error_rate) + sk * torch.einsum(
            "eij,ej->ei", root, error_rate
        )
        error = ref_pos - joint_pos
        stiffness = self.stiffness * self.stiffness_scale
        torque = stiffness * error + self.damping_ratio * self.damping_scale * damping_torque
        if self.integral_gain > 0.0:
            torque = torque + self._update_integral(error, torque, stiffness)
        torque = torch.maximum(torch.minimum(torque, self.torque_limit), -self.torque_limit)
        self._time += self.dt
        self._torques = torch.roll(self._torques, 1, dims=0)
        self._torques[0] = torque
        # torque computed the delay earlier, per joint
        joints = torch.arange(self.num_joints, device=torque.device)
        upper = (self._delay_lower + 1).clamp(max=len(self._torques) - 1)
        return (
            self._torques[self._delay_lower, :, joints].T * (1.0 - self._delay_frac)
            + self._torques[upper, :, joints].T * self._delay_frac
        )

    def _update_integral(self, error: torch.Tensor, torque: torch.Tensor, stiffness: torch.Tensor) -> torch.Tensor:
        """Advance the integral torque by one physics step as ``UpdateIntegralTorque`` does and return it."""
        magnitude = error.abs()
        unclipped = torque + self.integral_torque
        saturated = ((error > 0.0) & (unclipped >= self.torque_limit)) | (
            (error < 0.0) & (unclipped <= -self.torque_limit)
        )
        accumulate = (
            (self._time >= INTEGRAL_HOLD_TIME)
            & (magnitude >= self.integral_deadband)
            & (magnitude <= self.integral_error_max)
            & ~saturated
        )
        step = self.integral_gain * stiffness * error * self.dt
        integral = torch.where(accumulate, self.integral_torque + step, self.integral_torque)
        integral = torch.maximum(torch.minimum(integral, self.integral_limit), -self.integral_limit)
        self.integral_torque = torch.where(stiffness > 0.0, integral, torch.zeros_like(integral))
        return self.integral_torque
