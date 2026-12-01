# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Batched torch port of the RB-Y1 controller's trapezoidal motion generator.

The robot controller (joint position and joint impedance commands alike) re-plans
``rb::TrapezoidalMotionGenerator`` (rby1-sdk ``math/trapezoidal_motion_generator.h``) every time a
command arrives, from the position and velocity it generated last:

* each joint gets four segments: stop (or rewind to a virtual standstill), accelerate, cruise and
  decelerate, with the command's velocity and acceleration limits;
* all joints of one joint command are synchronized to one total time, the longer of the slowest joint at
  its velocity limit and the command's minimum time. A component-based command carries one joint command
  per component (torso, right arm, left arm, head), each with its own generator, so only the joints of a
  component are synchronized (:attr:`TrapezoidalGenerator.groups`). A faster joint gets a lower cruise velocity,
  found by bisection; the residual difference, and every triangular profile a lower velocity cannot
  lengthen, is removed by stretching that joint's time axis.

Compared with the robot's reported reference over a recorded 7-joint reach run, this model is
within 0.03 deg RMS, against 0.2 deg for a per-joint time-optimal law (rby1_sysid
``tools/check_impedance_generator.py``, 2026-10-15). The NumPy port with the same behavior is
``deploy/rby1_reach_runtime/reference_model.py:TrapezoidalMotionGenerator``.

The runtime streams a command every ``1 / stream_rate`` seconds; the action terms place those commands on the physics
steps with :func:`stream_tick` and interpolate between decisions with :func:`stream_fraction`, as the runtime does.
"""

from __future__ import annotations

import torch

# segment fields
_START, _END, _P0, _V0, _A = range(5)

_TICK_GUARD = 1e-6
"""Fraction of a stream period added before the floor of :func:`stream_tick`: a product that rounding leaves just
below a whole number of periods still counts as that period. The double-precision product is off by far less."""


def stream_tick(
    step: torch.Tensor, physics_dt: float, stream_rate: float, delay: torch.Tensor | None = None
) -> torch.Tensor:
    """Index of the newest stream period that has begun at physics step ``step``: the runtime's last command.

    The product is taken in double precision from the integer step count, so that a command falls on the physics step
    of its nominal time however long the episode runs. A float32 clock summed step by step at 250 Hz falls 3.6e-4 s
    behind in 15 s (1.0e-3 s in 24 s) and put 441 of 1500 commands one physics step late.

    Args:
        step: Physics steps since the stream started, any shape, integer.
        physics_dt: Physics step [s].
        stream_rate: Commands per second [Hz].
        delay: Time a command takes to reach the controller [s], shaped like ``step``. With a delay the result is the
            newest command that has arrived; None gives the newest command sent. The delay is applied in the same
            double-precision product, so a zero delay gives the send index exactly.

    Returns:
        The stream index, shaped like ``step``, int64; -1 before the first command arrives.
    """
    ticks = step.double() * (physics_dt * stream_rate)
    if delay is not None:
        ticks = ticks - delay.double() * stream_rate
    return torch.floor(ticks + _TICK_GUARD).long()


def stream_fraction(
    send: torch.Tensor, decision_send: torch.Tensor, step_dt: float, stream_rate: float
) -> torch.Tensor:
    """How far a command is through the interpolation between two decisions, in [0, 1], as the runtime computes it.

    The dance runtime (``DanceCommandLaw`` in ``deploy/rby1_reach_runtime/dance_command_law.py``, control mode)
    interpolates the policy's correction with ``(step - decision_step) / decision_every``: in stream periods since the
    decision, over the periods of a decision. The same from stream indices; a decision that is not a whole number of
    periods divides by the fraction.

    Args:
        send: Stream index of the command (:func:`stream_tick`).
        decision_send: Stream index of the decision's first command, broadcastable to ``send``.
        step_dt: Decision period [s].
        stream_rate: Commands per second [Hz].

    Returns:
        The fraction, shaped like ``send``, float32.
    """
    periods = (send - decision_send).double() / (step_dt * stream_rate)
    return torch.clamp(periods, 0.0, 1.0).float()


def _plan(cp: torch.Tensor, cv: torch.Tensor, tp: torch.Tensor, v_max: torch.Tensor, a_max: torch.Tensor):
    """Four segments ``(start_t, end_t, init_p, init_v, a)`` per joint. Inputs have one shape; output adds (4, 5)."""
    half_cv2 = 0.5 * cv * cv / a_max
    forward = tp > cp
    positive = cv > 0
    # --- segment 0: bring the velocity to zero (or rewind to a virtual standstill) ---
    a_reach = forward & positive & (cp + half_cv2 < tp)  # moving toward the target, room to stop
    a_slow = a_reach & (cv < v_max)
    a_fast = a_reach & ~(cv < v_max)
    a_over = forward & positive & ~(cp + half_cv2 < tp)  # would overshoot: stop, then come back
    b = forward & ~positive  # moving away: stop first
    c = ~forward & positive  # moving away: stop first
    d_reach = ~forward & ~positive & (cp - half_cv2 > tp)
    d_slow = d_reach & (cv > -v_max)
    d_fast = d_reach & ~(cv > -v_max)
    d_over = ~forward & ~positive & ~(cp - half_cv2 > tp)

    zero = torch.zeros_like(cp)
    seg0_end = zero.clone()
    seg0_a = zero.clone()
    t = zero.clone()
    p = cp.clone()
    direction = forward.clone()

    # a_slow: rewind to the virtual standstill behind the current state
    seg0_a = torch.where(a_slow, -a_max, seg0_a)
    t = torch.where(a_slow, -cv / a_max, t)
    p = torch.where(a_slow, cp - half_cv2, p)
    # a_fast: brake to v_max, then rewind
    seg0_end = torch.where(a_fast, (cv - v_max) / a_max, seg0_end)
    seg0_a = torch.where(a_fast, -a_max, seg0_a)
    t = torch.where(a_fast, (cv - v_max) / a_max - v_max / a_max, t)
    p = torch.where(a_fast, cp + 0.5 * (cv + v_max) * (cv - v_max) / a_max - 0.5 * v_max * v_max / a_max, p)
    # a_over / c: stop moving up, then go down
    stop_up = a_over | c
    seg0_end = torch.where(stop_up, cv / a_max, seg0_end)
    seg0_a = torch.where(stop_up, -a_max, seg0_a)
    t = torch.where(stop_up, cv / a_max, t)
    p = torch.where(stop_up, cp + half_cv2, p)
    direction = torch.where(a_over, torch.zeros_like(direction), direction)
    # b / d_over: stop moving down, then go up
    stop_down = b | d_over
    seg0_end = torch.where(stop_down, -cv / a_max, seg0_end)
    seg0_a = torch.where(stop_down, a_max, seg0_a)
    t = torch.where(stop_down, -cv / a_max, t)
    p = torch.where(stop_down, cp - half_cv2, p)
    direction = torch.where(d_over, torch.ones_like(direction), direction)
    # d_slow: rewind (moving down toward the target)
    seg0_a = torch.where(d_slow, a_max, seg0_a)
    t = torch.where(d_slow, cv / a_max, t)
    p = torch.where(d_slow, cp + half_cv2, p)
    # d_fast: brake to -v_max, then rewind
    seg0_end = torch.where(d_fast, (-cv - v_max) / a_max, seg0_end)
    seg0_a = torch.where(d_fast, a_max, seg0_a)
    t = torch.where(d_fast, (-cv - v_max) / a_max - v_max / a_max, t)
    p = torch.where(d_fast, cp - 0.5 * (cv + v_max) * (cv - v_max) / a_max + 0.5 * v_max * v_max / a_max, p)

    # --- segments 1-3: accelerate, cruise, decelerate from the standstill (t, p) ---
    sign = torch.where(direction, torch.ones_like(cp), -torch.ones_like(cp))
    remain = sign * (tp - p)
    ramp = v_max * v_max / a_max
    trapezoid = remain > ramp
    cruise = torch.where(trapezoid, (remain - ramp) / v_max, zero)
    t_acc = torch.where(trapezoid, v_max / a_max, torch.sqrt(torch.clamp(remain, min=0.0) / a_max))
    v_peak = torch.where(trapezoid, v_max, a_max * t_acc)
    t1 = t + t_acc
    p1 = p + sign * 0.5 * a_max * t_acc * t_acc
    t2 = t1 + cruise
    p2 = p1 + sign * v_peak * cruise
    t3 = t2 + t_acc

    segments = torch.stack(
        (
            torch.stack((zero, seg0_end, cp, cv, seg0_a), dim=-1),
            torch.stack((t, t1, p, zero, sign * a_max), dim=-1),
            torch.stack((t1, t2, p1, sign * v_peak, zero), dim=-1),
            torch.stack((t2, t3, p2, sign * v_peak, -sign * a_max), dim=-1),
        ),
        dim=-2,
    )
    return segments


def _synchronized_velocity(
    cp: torch.Tensor, cv: torch.Tensor, tp: torch.Tensor, v_lim: torch.Tensor, a_max: torch.Tensor, total: torch.Tensor
) -> torch.Tensor:
    """Cruise velocity at which a joint's profile ends at ``total``: the limit of the controller's bisection.

    In coordinates mirrored so that the target lies ahead (distance ``D``, velocity ``w``), the
    profile from a standstill at time ``t0`` with remaining distance ``R`` ends at
    ``t0 + R / v + v / a`` (trapezoid, ``R > v^2 / a``) or ``t0 + 2 sqrt(R / a)`` (triangle). Only
    the case "moving toward the target faster than ``v``" makes ``t0`` and ``R`` depend on ``v``; its
    end time is ``w / a + (D - w^2 / 2a) / v``. Solving end time = ``total`` gives the velocity the
    bisection converges to; the stretch of the time axis then removes the residual, as on the robot.
    """
    sign = torch.where(tp > cp, torch.ones_like(cp), -torch.ones_like(cp))
    distance = sign * (tp - cp)
    w = sign * cv
    half_w2 = 0.5 * w * w / a_max
    reach = (w > 0) & (distance > half_w2)  # moving toward the target with room to stop
    # standstill time and remaining distance for every case but "reach and faster than v"
    t0 = torch.where(w > 0, torch.where(reach, -w / a_max, w / a_max), -w / a_max)
    remain = torch.where(reach | (w <= 0), distance + half_w2, half_w2 - distance)
    span = total - t0
    disc = torch.clamp(a_max * a_max * span * span - 4.0 * a_max * remain, min=0.0)
    v_slow = 0.5 * (a_max * span - torch.sqrt(disc))
    # "reach and faster than v": end = w / a + (D - w^2 / 2a) / v
    v_fast = (distance - half_w2) / torch.clamp(total - w / a_max, min=1e-9)
    v = torch.where(reach & (v_slow <= w), v_fast, v_slow)
    v = torch.where(remain > 1e-12, v, v_lim)
    return torch.clamp(v, min=1e-9).minimum(v_lim)


class TrapezoidalGenerator:
    """Batched generator state: one synchronized plan per environment and joint group.

    Shapes: ``num_envs`` environments, ``num_joints`` joints, ``num_groups`` synchronization groups.

    Args:
        num_envs: Number of environments.
        num_joints: Number of joints.
        device: Device of the state tensors.
        iterations: Unused; kept for compatibility.
        groups: Synchronization group of every joint, shape (num_joints,). The joints of a group share one
            total time, as the joints of one joint command do on the robot. Defaults to None, which
            synchronizes all joints.
    """

    def __init__(
        self,
        num_envs: int,
        num_joints: int,
        device: str | torch.device,
        iterations: int = 30,
        groups: torch.Tensor | None = None,
    ):
        self.iterations = iterations
        if groups is None:
            groups = torch.zeros(num_joints, dtype=torch.long)
        self.groups = torch.as_tensor(groups, dtype=torch.long, device=device)
        if self.groups.shape != (num_joints,) or int(self.groups.min()) < 0:
            raise ValueError("groups needs one non-negative group index per joint.")
        self.num_groups = int(self.groups.max()) + 1
        self.coeffs = torch.zeros(num_envs, num_joints, 4, 5, device=device)
        self.target = torch.zeros(num_envs, num_joints, device=device)
        self.total_time = torch.zeros(num_envs, self.num_groups, device=device)
        """Total time of the plan of every group. Shape is (num_envs, num_groups)."""

    def reset(self, env_ids, position: torch.Tensor) -> None:
        """Hold still at ``position`` (no motion planned)."""
        self.coeffs[env_ids] = 0.0
        self.coeffs[env_ids, ..., _P0] = position.unsqueeze(-1)
        self.target[env_ids] = position
        self.total_time[env_ids] = 0.0

    def update(
        self,
        env_ids,
        position: torch.Tensor,
        velocity: torch.Tensor,
        target: torch.Tensor,
        velocity_limit: float | torch.Tensor,
        acceleration_limit: float | torch.Tensor,
        minimum_time: float,
    ) -> None:
        """Re-plan the given environments from ``position``/``velocity`` toward ``target`` (``Update``).

        The limits are one value for all joints or one per joint (shape ``(num_joints,)``), as the
        robot's joint commands carry one of each per joint.
        """
        a_max = torch.as_tensor(acceleration_limit, dtype=position.dtype, device=position.device).expand_as(position)
        v_lim = torch.as_tensor(velocity_limit, dtype=position.dtype, device=position.device).expand_as(position)
        planned = _plan(position, velocity, target, v_lim, a_max)
        end = planned[..., 3, _END]
        # the slowest joint of a group sets the group's total time
        index = self.groups.expand_as(end)
        total = torch.full((end.shape[0], self.num_groups), minimum_time, dtype=end.dtype, device=end.device)
        total = total.scatter_reduce(1, index, end, reduce="amax", include_self=True)
        joint_total = total.gather(1, index)
        # joints that finish early run at the velocity the controller's bisection converges to
        early = (joint_total - end) >= 1e-5
        v_sync = _synchronized_velocity(position, velocity, target, v_lim, a_max, joint_total)
        answer = torch.where(
            early[..., None, None], _plan(position, velocity, target, torch.where(early, v_sync, v_lim), a_max), planned
        )
        self.coeffs[env_ids] = answer
        self.target[env_ids] = target
        self.total_time[env_ids] = total

    def at_time(self, t: torch.Tensor, env_ids=slice(None)) -> tuple[torch.Tensor, torch.Tensor]:
        """Position and velocity at time ``t`` (per environment) after the last update."""
        coeffs = self.coeffs[env_ids]
        target = self.target[env_ids]
        total = self.total_time[env_ids][..., self.groups]
        reached = t.unsqueeze(-1) >= total
        safe_total = torch.where(total > 0, total, torch.ones_like(total))
        stretch = coeffs[..., 3, _END] / safe_total
        local_t = t.unsqueeze(-1) * stretch
        position = target.clone()
        velocity = torch.zeros_like(target)
        chosen = torch.zeros_like(target, dtype=torch.bool)
        for j in range(4):
            seg = coeffs[..., j, :]
            in_seg = ~chosen & (local_t < seg[..., _END])
            dt = local_t - seg[..., _START]
            position = torch.where(in_seg, seg[..., _P0] + seg[..., _V0] * dt + 0.5 * seg[..., _A] * dt * dt, position)
            velocity = torch.where(in_seg, (seg[..., _V0] + seg[..., _A] * dt) * stretch, velocity)
            chosen = chosen | in_seg
        position = torch.where(reached, target, position)
        velocity = torch.where(reached, torch.zeros_like(velocity), velocity)
        return position, velocity
