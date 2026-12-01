# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The model of the robot's joint position controller that the policy was trained with.

In joint position mode the controller re-plans a velocity- and acceleration-limited trajectory
toward the latest command and low-pass filters it. Training reproduced that path, so the policy
relies on it. This module is the same model in NumPy. Feeding it the targets of a recorded run and
comparing the result with what the robot did shows how well the training assumption holds.
"""

from __future__ import annotations

import math

import numpy as np


class TrapezoidalMotionGenerator:
    """NumPy port of ``rb::TrapezoidalMotionGenerator`` (rby1-sdk ``math/trapezoidal_motion_generator.h``).

    The robot controller re-plans this generator every time a command arrives, from the position and
    velocity it generated last. Each joint gets a four-segment profile (stop or rewind, accelerate,
    cruise, decelerate). All joints are synchronized to one total time: the slowest joint at the
    velocity limit, or the command's minimum time if that is longer. Joints that would finish early
    get a lower cruise velocity, found by bisection; whatever difference remains, and every
    triangular profile that a lower velocity cannot lengthen, is removed by stretching the joint's
    time axis to the total time.
    """

    def __init__(self, max_iterations: int = 30):
        self.max_iterations = max_iterations
        self._coeffs: np.ndarray | None = None  # (joints, 4, 5): start_t, end_t, init_p, init_v, a
        self._target: np.ndarray | None = None
        self.total_time = 0.0

    @staticmethod
    def _plan_joint(cp: float, cv: float, tp: float, v_max: float, a_max: float) -> np.ndarray:
        """Four segments ``(start_t, end_t, init_p, init_v, a)`` of one joint, as in ``Update``."""
        segments = np.zeros((4, 5))
        direction = tp > cp
        t = 0.0
        if direction:
            if cv > 0:
                if cp + 0.5 * cv * cv / a_max < tp:
                    if cv < v_max:
                        segments[0] = (0.0, 0.0, cp, cv, -a_max)
                        t = -cv / a_max
                        cp -= 0.5 * cv * cv / a_max
                        cv = 0.0
                    else:
                        segments[0] = (0.0, (cv - v_max) / a_max, cp, cv, -a_max)
                        t = (cv - v_max) / a_max - v_max / a_max
                        cp += 0.5 * (cv + v_max) * (cv - v_max) / a_max - 0.5 * v_max * v_max / a_max
                        cv = 0.0
                else:
                    segments[0] = (0.0, cv / a_max, cp, cv, -a_max)
                    t = cv / a_max
                    cp += 0.5 * cv * cv / a_max
                    cv = 0.0
                    direction = False
            else:
                segments[0] = (0.0, -cv / a_max, cp, cv, a_max)
                t = -cv / a_max
                cp -= 0.5 * cv * cv / a_max
                cv = 0.0
        else:
            if cv > 0:
                segments[0] = (0.0, cv / a_max, cp, cv, -a_max)
                t = cv / a_max
                cp += 0.5 * cv * cv / a_max
                cv = 0.0
            else:
                if cp - 0.5 * cv * cv / a_max > tp:
                    if cv > -v_max:
                        segments[0] = (0.0, 0.0, cp, cv, a_max)
                        t = cv / a_max
                        cp += 0.5 * cv * cv / a_max
                        cv = 0.0
                    else:
                        segments[0] = (0.0, (-cv - v_max) / a_max, cp, cv, a_max)
                        t = (-cv - v_max) / a_max - v_max / a_max
                        cp -= 0.5 * (cv + v_max) * (cv - v_max) / a_max - 0.5 * v_max * v_max / a_max
                        cv = 0.0
                else:
                    segments[0] = (0.0, -cv / a_max, cp, cv, a_max)
                    t = -cv / a_max
                    cp -= 0.5 * cv * cv / a_max
                    cv = 0.0
                    direction = True
        remain = tp - cp
        if direction:
            if remain > v_max * v_max / a_max:
                cruise = (remain - v_max * v_max / a_max) / v_max
                segments[1] = (t, t + v_max / a_max, cp, cv, a_max)
                t += v_max / a_max
                cp += 0.5 * v_max * v_max / a_max
                cv = v_max
                segments[2] = (t, t + cruise, cp, cv, 0.0)
                t += cruise
                cp += v_max * cruise
                segments[3] = (t, t + v_max / a_max, cp, cv, -a_max)
            else:
                t1 = math.sqrt(max(remain, 0.0) / a_max)
                segments[1] = (t, t + t1, cp, cv, a_max)
                t += t1
                cp += 0.5 * a_max * t1 * t1
                cv += a_max * t1
                segments[2] = (t, t, cp, cv, 0.0)
                segments[3] = (t, t + t1, cp, cv, -a_max)
        else:
            if -remain > v_max * v_max / a_max:
                cruise = (-remain - v_max * v_max / a_max) / v_max
                segments[1] = (t, t + v_max / a_max, cp, cv, -a_max)
                t += v_max / a_max
                cp -= 0.5 * v_max * v_max / a_max
                cv = -v_max
                segments[2] = (t, t + cruise, cp, cv, 0.0)
                cp -= v_max * cruise
                t += cruise
                segments[3] = (t, t + v_max / a_max, cp, cv, a_max)
            else:
                t1 = math.sqrt(max(-remain, 0.0) / a_max)
                segments[1] = (t, t + t1, cp, cv, -a_max)
                t += t1
                cp -= 0.5 * a_max * t1 * t1
                cv -= a_max * t1
                segments[2] = (t, t, cp, cv, 0.0)
                segments[3] = (t, t + t1, cp, cv, a_max)
        return segments

    def update(
        self,
        position: np.ndarray,
        velocity: np.ndarray,
        target: np.ndarray,
        velocity_limit: np.ndarray,
        acceleration_limit: np.ndarray,
        minimum_time: float,
    ) -> None:
        """Plan from the current position and velocity to a new target (``Update``)."""
        position, velocity, target = (np.asarray(v, dtype=np.float64) for v in (position, velocity, target))
        joints = len(target)
        v_lim = np.broadcast_to(np.asarray(velocity_limit, dtype=np.float64), (joints,))
        a_lim = np.broadcast_to(np.asarray(acceleration_limit, dtype=np.float64), (joints,))
        low = np.zeros(joints)
        high = v_lim.copy()
        middle = v_lim.copy()
        answer = np.zeros((joints, 4, 5))
        planned = np.zeros((joints, 4, 5))
        done = np.zeros(joints, dtype=bool)
        total = None
        for _ in range(self.max_iterations):
            for i in range(joints):
                if not done[i]:
                    planned[i] = self._plan_joint(position[i], velocity[i], target[i], middle[i], a_lim[i])
            if total is None:
                total = max(float(minimum_time), float(planned[:, 3, 1].max()))
            for i in range(joints):
                if done[i]:
                    continue
                end = planned[i, 3, 1]
                if abs(end - total) < 1e-5:
                    answer[i] = planned[i]
                    done[i] = True
                    continue
                if total < end:
                    low[i] = middle[i]
                else:
                    answer[i] = planned[i]
                    high[i] = middle[i]
                middle[i] = 0.5 * (low[i] + high[i])
        self._coeffs = answer
        self._target = target.copy()
        self.total_time = total

    def at_time(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        """Position and velocity of the planned profile at time ``t`` after the update."""
        if self._coeffs is None:
            raise RuntimeError("The generator has not been planned.")
        if t >= self.total_time:
            return self._target.copy(), np.zeros_like(self._target)
        position = self._target.copy()
        velocity = np.zeros_like(position)
        for i in range(len(position)):
            segments = self._coeffs[i]
            stretch = segments[3, 1] / self.total_time if self.total_time > 0 else 1.0
            local_t = t * stretch
            for start, end, p0, v0, a in segments:
                if local_t < end:
                    dt = local_t - start
                    position[i] = p0 + v0 * dt + 0.5 * a * dt * dt
                    velocity[i] = (v0 + a * dt) * stretch
                    break
        return position, velocity


def simulate_core_reference(
    commands: np.ndarray,
    command_times: np.ndarray,
    start: np.ndarray,
    *,
    controller_period: float,
    velocity_limit: float | np.ndarray,
    acceleration_limit: float | np.ndarray,
    minimum_time: float,
    cutoff_frequency: float | None,
    delay: float = 0.0,
    duration: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run the robot controller's reference path at its own period, as the core does.

    Every command re-plans :class:`TrapezoidalMotionGenerator` from the last generated position and
    velocity when it reaches the controller (``command_times + delay``, rounded up to a controller
    tick). In joint position mode (``cutoff_frequency`` set) the generated position is low-pass
    filtered; the joint impedance controller (``None``) uses it directly.

    Returns:
        ``(times, position, velocity)`` of the reference at every controller tick from the first
        command on [s, rad, rad/s]; ``position`` is the filtered one in position mode.
    """
    commands = np.asarray(commands, dtype=np.float64)
    command_times = np.asarray(command_times, dtype=np.float64)
    arrival = command_times - command_times[0] + delay
    end = duration if duration is not None else float(arrival[-1] + 1.0)
    ticks = int(math.ceil(end / controller_period)) + 1
    generator = TrapezoidalMotionGenerator()
    alpha = None
    if cutoff_frequency is not None:
        omega = 2.0 * math.pi * cutoff_frequency * controller_period
        alpha = omega / (1.0 + omega)
    position = np.array(start, dtype=np.float64)
    velocity = np.zeros_like(position)
    filtered = position.copy()
    out_t = np.zeros(ticks)
    out_p = np.zeros((ticks, len(position)))
    out_v = np.zeros((ticks, len(position)))
    next_command = 0
    local_t = 0.0
    planned = False
    for k in range(ticks):
        now = k * controller_period
        latest = None
        while next_command < len(commands) and arrival[next_command] <= now + 1e-9:
            latest = next_command
            next_command += 1
        if latest is not None:
            generator.update(position, velocity, commands[latest], velocity_limit, acceleration_limit, minimum_time)
            local_t = controller_period
            planned = True
        if planned:
            position, velocity = generator.at_time(local_t)
            local_t += controller_period
        filtered = position if alpha is None else alpha * position + (1.0 - alpha) * filtered
        out_t[k] = now
        out_p[k] = filtered
        out_v[k] = velocity
    return out_t, out_p, out_v


def simulate_reference(
    targets: np.ndarray,
    start: np.ndarray,
    *,
    rate: float,
    controller_period: float,
    velocity_limit: float,
    acceleration_limit: float,
    minimum_time: float,
    cutoff_frequency: float,
    delay: float = 0.0,
) -> np.ndarray:
    """Return the filtered joint position reference the model predicts for a sequence of targets.

    Args:
        targets: Joint position targets, one row per control step [rad]. Shape is (steps, joints).
        start: Joint positions when the first target was computed [rad]. Shape is (joints,).
        rate: Rate of the control steps [Hz].
        controller_period: Period of the robot controller [s].
        velocity_limit: Velocity limit of the trajectory [rad/s].
        acceleration_limit: Acceleration limit of the trajectory [rad/s^2].
        minimum_time: Minimum duration of a motion to a new target [s].
        cutoff_frequency: Cutoff frequency of the low-pass filter [Hz].
        delay: Time between the moment a control step read the robot state and the moment the
            controller starts to act on its target [s].

    Returns:
        The predicted reference at the moment each control step read the robot state [rad].
        Shape is (steps, joints).
    """
    targets = np.asarray(targets, dtype=np.float64)
    steps = len(targets)
    substeps = int(round(1.0 / (rate * controller_period)))
    delay_substeps = int(round(delay / controller_period))
    omega = 2.0 * math.pi * cutoff_frequency * controller_period
    alpha = omega / (1.0 + omega)
    max_step = acceleration_limit * controller_period

    position = np.array(start, dtype=np.float64)
    velocity = np.zeros_like(position)
    filtered = position.copy()
    goal = position.copy()
    reference = np.zeros_like(targets)
    for step in range(steps):
        reference[step] = filtered
        for substep in range(substeps):
            # the target of a control step takes effect after the delay
            arrived = (step * substeps + substep - delay_substeps) // substeps
            if arrived >= 0:
                goal = targets[arrived]
            error = goal - position
            distance = np.abs(error)
            speed = np.minimum(np.sqrt(2.0 * acceleration_limit * distance), 2.0 * distance / minimum_time)
            np.minimum(speed, velocity_limit, out=speed)
            velocity += np.clip(np.sign(error) * speed - velocity, -max_step, max_step)
            position += velocity * controller_period
            filtered += alpha * (position - filtered)
    return reference
