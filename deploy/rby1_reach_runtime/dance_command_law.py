# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The command law of a dance: the joint targets and the base velocity each control step streams.

:class:`DanceCommandLaw` computes them in the contract's joint order from the reference motion, the run's speed and,
in control, the policy's actions; :class:`JointTargetLimits` puts the joint targets in robot order and clamps them to
the robot's joint range and around the measured joints. :class:`~.dance_session.DanceSession` runs both every step
between its safety checks; ``scripts/export_dance_policy.py`` runs the law on a trace's actions, without a robot, to
check the simulation's commands against it.

Neither talks to the robot. Their outputs are buffers allocated once: every call returns the same arrays, overwritten
by the next call, so a 100 Hz loop allocates nothing for them.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np

from .dance_contract import DanceContract, DanceMotion
from .safety import SafetyViolation

if TYPE_CHECKING:
    from .dance_io import DanceSnapshot

DANCE_MODES = ("dry-run", "hold", "playback", "control")
RUNTIME_BASE_VELOCITY_SOURCE = "pose_difference"
"""The base velocity control feeds the policy (:func:`odometry_velocity_body`), one of
:data:`~.dance_contract.BASE_VELOCITY_SOURCES`; control refuses a bundle whose
``policy.observation.base_velocity_source`` is another."""


def decision_every(contract: DanceContract) -> int:
    """Stream steps per decision; the loader refuses rates that do not make it whole."""
    return max(1, int(round(contract.rate / contract.decision_rate)))


class TrajectoryPolicy:
    """The playback "policy": reference joint targets ahead of time and reference base velocity with correction."""

    def __init__(self, motion: DanceMotion, contract: DanceContract, lead_time: float, feedback_gain: float):
        self.motion, self.contract = motion, contract
        self.lead_time, self.gain = lead_time, feedback_gain

    def joint_targets(self, t: float, speed: float) -> np.ndarray:
        return self.motion.sample(self.motion.joint_pos, t + self.lead_time * speed)

    def base_velocity(self, t: float, speed: float, odometry: np.ndarray | None) -> np.ndarray:
        velocity = self.motion.sample(self.motion.base_vel_b, t) * speed
        if odometry is not None and self.gain > 0.0:
            error = base_error_in_body(self.motion.sample(self.motion.base_pose, t), odometry)
            velocity = velocity + self.gain * error
        return velocity


def limit_wheel_speed(se2: np.ndarray, settings: dict, out: np.ndarray | None = None) -> np.ndarray:
    """Scale an SE(2) velocity ``(vx, vy, wz)`` as a whole so that no mecanum wheel exceeds the bundle's limit.

    The fastest wheel turns at ``(|vx| + |vy| + (Lx + Ly)|wz|) / r`` (rby1-sdk mecanum inverse kinematics). Scaling
    the whole command keeps its direction and curvature. A bundle without ``wheel_speed_limit`` is not limited.

    Args:
        se2: The velocity [m/s, m/s, rad/s].
        settings: The contract's ``control.se2`` block.
        out: Array of 3 the result is written into (may be ``se2``); None returns ``se2`` itself when it is within
            the limit and a new array when it is scaled.
    """
    limit = settings.get("wheel_speed_limit")
    scale = None
    if limit:
        rim = abs(se2[0]) + abs(se2[1]) + float(settings.get("mecanum_lever", 0.49)) * abs(se2[2])
        allowed = float(limit) * float(settings.get("wheel_radius", 0.076))
        if rim > allowed:
            scale = allowed / rim
    if out is None:
        return se2 if scale is None else se2 * scale
    if scale is None:
        if out is not se2:
            np.copyto(out, se2)
        return out
    return np.multiply(se2, scale, out=out)


def base_error_in_body(reference: np.ndarray, odometry: np.ndarray) -> np.ndarray:
    """Reference base pose relative to the measured one, in the measured base frame: ``(dx, dy, dyaw)``."""
    delta = reference - odometry
    cos, sin = math.cos(odometry[2]), math.sin(odometry[2])
    return np.array(
        [
            cos * delta[0] + sin * delta[1],
            -sin * delta[0] + cos * delta[1],
            math.atan2(math.sin(delta[2]), math.cos(delta[2])),
        ]
    )


def odometry_velocity_body(odometry: np.ndarray, previous: np.ndarray, dt: float, out: np.ndarray) -> np.ndarray:
    """Base velocity ``(vx, vy, wz)`` in the base frame of ``odometry`` from two odometry poses ``dt`` apart.

    The policy's ``base_velocity`` observation (contract ``base_velocity_source`` ``pose_difference``): the yaw change
    wrapped into [-pi, pi], the position change rotated by the newer yaw. Training computes the same in
    ``tasks/dance/mdp/motion.py`` (``pose_difference_velocity_body``). Scalar arithmetic into ``out``: the control loop
    calls it every decision and allocates nothing for it.

    Args:
        odometry: The newer pose ``(x, y, yaw)`` [m, m, rad].
        previous: The older pose.
        dt: Time between the two [s], more than 0.
        out: Array of 3 the velocity is written into [m/s, m/s, rad/s].

    Returns:
        ``out``.
    """
    vx, vy = (odometry[0] - previous[0]) / dt, (odometry[1] - previous[1]) / dt
    yaw = odometry[2]
    cos, sin = math.cos(yaw), math.sin(yaw)
    out[0] = cos * vx + sin * vy
    out[1] = -sin * vx + cos * vy
    out[2] = math.atan2(math.sin(yaw - previous[2]), math.cos(yaw - previous[2])) / dt
    return out


class DanceObservationBuilder:
    """Builds the observation of the dance policy in the layout of training (``tasks/dance/mdp/observations.py``)."""

    def __init__(self, contract: DanceContract, motion: DanceMotion):
        self.contract, self.motion = contract, motion
        self.spec = contract.policy
        self.offsets = np.asarray(self.spec.reference_offsets)
        self.observation = np.zeros(self.spec.observation_size, dtype=np.float32)

    def build(self, t_command: float, odometry: np.ndarray, base_velocity_b: np.ndarray, last_action: np.ndarray):
        motion, parts = self.motion, []
        for name, size in self.spec.observation_terms:
            if name == "phase":
                phase = min(max(t_command / motion.duration, 0.0), 1.0)
                value = [phase, math.sin(2 * math.pi * phase), math.cos(2 * math.pi * phase)]
            elif name == "reference_joints":
                value = np.concatenate(
                    [
                        motion.sample(motion.joint_pos, t_command + o) - self.contract.default_joint_position
                        for o in self.offsets
                    ]
                )
            elif name == "base_pose_error":
                d = base_error_in_body(motion.sample(motion.base_pose, t_command), odometry)
                value = [d[0], d[1], math.sin(d[2]), math.cos(d[2])]
            elif name == "base_velocity":
                value = base_velocity_b
            elif name == "reference_base_velocity":
                value = np.concatenate([motion.sample(motion.base_vel_b, t_command + o) for o in self.offsets])
            elif name == "actions":
                value = last_action
            else:
                raise ValueError(f"Unknown observation term '{name}'.")
            value = np.asarray(value, dtype=np.float32).reshape(-1)
            if value.size != size:
                raise ValueError(f"Observation term '{name}' has {value.size} values, the bundle says {size}.")
            parts.append(value)
        self.observation[:] = np.concatenate(parts)
        return self.observation


class DanceCommandLaw:
    """Joint targets and base velocity of each control step of a dance, in the contract's joint order.

    * ``hold``: the start posture and zero base velocity.
    * ``playback`` and ``dry-run``: :class:`TrajectoryPolicy`.
    * ``control``: the policy decides every :attr:`decision_every` steps (:meth:`decide`). A decision's joint correction
      is ``ramp * speed * joint_scale * action`` and its base correction ``ramp * base_scale * action``; the ramp fades
      both in over ``policy_ramp_time`` of wall time from step 0. With ``target_interpolation`` "hold" a decision's
      joint target, the reference one decision ahead plus its correction, is streamed until the next decision; with
      "smooth" each step streams the reference one decision ahead of the step plus the correction interpolated from
      the one streamed until the decision (as training does). The base command is likewise the reference velocity at
      the decision's command time ("hold") or at the step ("smooth") plus its correction, times the speed.

    Then in every mode: zero base velocity without the base, the head at the start posture with ``freeze_head``, the
    base velocity clipped to the contract's velocity limit and scaled to its wheel speed limit. A held base command
    stays in its buffer between decisions and goes through these limits again every step.

    Args:
        contract: The bundle's contract.
        motion: The run's reference motion (re-based for a start inside it).
        mode: One of :data:`DANCE_MODES`.
        speed_scale: Time scale of the motion; the step's motion time ``t`` already includes it.
        start_time: Motion time of step 0 [s]: the start posture is the reference there.
        use_base: False keeps the base still (zero velocity in every command); control then shows the policy the
            reference base path in place of the odometry.
        freeze_head: Hold the head at the start posture.
        trajectory: The playback reference; playback and dry-run need it.
        policy: Called with the observation at each decision of :meth:`step` in control; :meth:`decide` takes the
            actions without it.
        policy_ramp_time: Wall time the policy's corrections fade in over [s]; 0 for none, as in training.
    """

    def __init__(
        self,
        contract: DanceContract,
        motion: DanceMotion,
        mode: str,
        *,
        speed_scale: float = 1.0,
        start_time: float = 0.0,
        use_base: bool = True,
        freeze_head: bool = False,
        trajectory: TrajectoryPolicy | None = None,
        policy: Callable[[np.ndarray], np.ndarray] | None = None,
        policy_ramp_time: float = 0.0,
    ):
        if mode not in DANCE_MODES:
            raise ValueError(f"Unknown mode '{mode}'.")
        if mode in ("playback", "dry-run") and trajectory is None:
            raise ValueError(f"Mode '{mode}' needs the playback trajectory.")
        if mode == "control" and contract.policy is None:
            raise ValueError("Mode 'control' needs a bundle with a policy.")
        self.contract, self.motion, self.mode = contract, motion, mode
        self.speed = speed_scale
        self.use_base, self.freeze_head = use_base, freeze_head
        self.trajectory, self.policy, self.policy_ramp_time = trajectory, policy, policy_ramp_time
        self.period = 1.0 / contract.rate
        self.decision_every = decision_every(contract)
        """Stream steps per decision."""
        self.start_position = motion.sample(motion.joint_pos, start_time)
        """The start posture [rad]: the reference at ``start_time``."""
        n = len(contract.joint_names)
        self._joints = n
        self._head = np.array([name.startswith("head_") for name in contract.joint_names])
        self._se2_settings = contract.raw["control"]["se2"]
        self._se2_upper = contract.se2_velocity_limit
        self._se2_lower = -contract.se2_velocity_limit

        # NaN until computed: a command streamed in control before the first decision is not finite, which the
        # session's command check stops, instead of pulling the joints toward 0 rad and the base along a zero command
        self.targets = np.full(n, np.nan)
        """Joint targets of the last step [rad], before the joint range and lead clamps."""
        self.se2 = np.full(3, np.nan)
        """Base velocity of the last step ``(vx, vy, wz)`` [m/s, m/s, rad/s], after the base limits; in control with
        the held base command, the last decision's until the next one."""
        self.decision_targets = np.full(n, np.nan)
        """Control: the last decision's joint target, the reference at its command time plus its correction [rad]."""
        self.last_action = np.zeros(n + 3, dtype=np.float32)
        """Control: the last decision's action, as the next observation shows it to the policy."""
        self._smooth = mode == "control" and contract.target_interpolation == "smooth"
        self._smooth_base = mode == "control" and contract.se2_reference_interpolation == "smooth"
        # the correction streamed until the last decision, the decision's own and the step's interpolation of them
        self._previous_correction, self._new_correction, self._correction = np.zeros(n), np.zeros(n), np.zeros(n)
        self._previous_base_correction, self._new_base_correction = np.zeros(3), np.zeros(3)
        self._base_correction = np.zeros(3)
        self._decision_step = 0
        # one per run: it holds the run's motion (re-based for a start inside it) and its observation buffer
        self._builder = DanceObservationBuilder(contract, motion) if mode == "control" else None
        # the policy's base velocity: the odometry difference since the pose of the previous decision, kept in
        # these buffers (odometry_velocity_body); NaN time: no pose kept yet
        self._previous_odometry, self._previous_odometry_time = np.zeros(3), math.nan
        self._base_velocity_b = np.zeros(3)
        self._motion_time_velocity = np.zeros(3)

    def step(self, step: int, t: float, snapshot: DanceSnapshot) -> tuple[np.ndarray, np.ndarray]:
        """The commands of control step ``step`` at motion time ``t`` from the robot state ``snapshot``.

        In control, a decision step first asks the policy (:meth:`decide`). Returns :attr:`targets` and :attr:`se2`.

        Raises:
            SafetyViolation: The policy returned values that are not finite (``not_finite``).
        """
        if self.mode == "control" and step % self.decision_every == 0:
            self.decide(step, t, self._infer(t, snapshot))
        return self.command(step, t, snapshot.odometry)

    def _infer(self, t: float, snapshot: DanceSnapshot) -> np.ndarray:
        """The policy's action at the decision of motion time ``t``: its observation built from ``snapshot``."""
        if self.policy is None:
            raise RuntimeError("Control steps need the policy; DanceCommandLaw.decide takes actions without one.")
        odometry = snapshot.odometry
        if odometry is not None:
            elapsed = snapshot.received - self._previous_odometry_time
            if elapsed > 0.0:
                odometry_velocity_body(odometry, self._previous_odometry, elapsed, self._base_velocity_b)
            # Decision 0 only keeps its pose and observes zero: the robot starts at rest, and a state from before
            # the stream opened can hold a pose from before the odometry reset. A decision without a newer state
            # keeps the velocity and the pose it was measured from.
            if elapsed > 0.0 or math.isnan(elapsed):
                self._previous_odometry[:] = odometry
                self._previous_odometry_time = snapshot.received
        speed = self.speed
        t_command = t + self.decision_every * self.period * speed
        if self.use_base:
            # base speed in motion time, the clock the policy was trained on
            seen_pose = odometry if odometry is not None else np.zeros(3)
            seen_velocity = np.divide(self._base_velocity_b, speed, out=self._motion_time_velocity)
        else:
            seen_pose = self.motion.sample(self.motion.base_pose, t_command)
            seen_velocity = self.motion.sample(self.motion.base_vel_b, t_command)
        observation = self._builder.build(t_command, seen_pose, seen_velocity, self.last_action)
        action = np.asarray(self.policy(observation), dtype=np.float64)
        if not np.all(np.isfinite(action)):
            raise SafetyViolation("not_finite", "The policy returned values that are not finite.")
        return action

    def decide(self, step: int, t: float, action: np.ndarray) -> None:
        """Take the policy's ``action`` (joints, then ``vx, vy, wz``) at decision step ``step``, motion time ``t``.

        Sets :attr:`decision_targets`, :attr:`last_action` and the held base command; :meth:`command` streams them.
        """
        n, speed, policy = self._joints, self.speed, self.contract.policy
        self.last_action[:] = action
        ramp = min(1.0, step * self.period / self.policy_ramp_time) if self.policy_ramp_time > 0 else 1.0
        # smooth: interpolate from the correction streamed until now (as training does)
        np.copyto(
            self._previous_correction,
            self._interpolate(self._previous_correction, self._new_correction, step, self._correction),
        )
        np.copyto(
            self._previous_base_correction,
            self._interpolate(self._previous_base_correction, self._new_base_correction, step, self._base_correction),
        )
        np.multiply(action[:n], ramp * speed * policy.joint_scale, out=self._new_correction)
        np.multiply(policy.base_scale, ramp, out=self._new_base_correction)
        self._new_base_correction *= action[n:]
        self._decision_step = step
        t_command = t + self.decision_every * self.period * speed
        np.add(self.motion.sample(self.motion.joint_pos, t_command), self._new_correction, out=self.decision_targets)
        np.add(self.motion.sample(self.motion.base_vel_b, t_command), self._new_base_correction, out=self.se2)
        self.se2 *= speed

    def _interpolate(self, previous: np.ndarray, new: np.ndarray, step: int, out: np.ndarray) -> np.ndarray:
        """``previous`` moved toward ``new`` by the part of the decision that ``step`` is into, written into ``out``
        (an array other than ``previous``)."""
        fraction = min(max((step - self._decision_step) / self.decision_every, 0.0), 1.0)
        np.subtract(new, previous, out=out)
        out *= fraction
        out += previous
        return out

    def command(self, step: int, t: float, odometry: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """The commands of step ``step`` at motion time ``t``; in control after the decision of its step, if any.

        In control, :meth:`decide` comes first: a held joint target or base command is NaN before the first decision.

        Args:
            step: Control step from the start of the run.
            t: Motion time of the step [s].
            odometry: Measured base pose ``(x, y, yaw)`` for playback's path correction, or None.

        Returns:
            :attr:`targets` and :attr:`se2`.
        """
        targets, se2, speed = self.targets, self.se2, self.speed
        if self.mode == "hold":
            np.copyto(targets, self.start_position)
            se2.fill(0.0)
        elif self.mode == "control":
            if self._smooth:
                lead_time = self.decision_every * self.period * speed
                np.add(
                    self.motion.sample(self.motion.joint_pos, t + lead_time),
                    self._interpolate(self._previous_correction, self._new_correction, step, self._correction),
                    out=targets,
                )
            else:
                np.copyto(targets, self.decision_targets)
            if self._smooth_base:
                # the reference velocity of this step's own motion time (as training does)
                np.add(
                    self.motion.sample(self.motion.base_vel_b, t),
                    self._interpolate(
                        self._previous_base_correction, self._new_base_correction, step, self._base_correction
                    ),
                    out=se2,
                )
                se2 *= speed
        else:  # playback and dry-run compute the playback commands
            np.copyto(targets, self.trajectory.joint_targets(t, speed))
            np.copyto(se2, self.trajectory.base_velocity(t, speed, odometry))
        if not self.use_base:
            se2.fill(0.0)
        if self.freeze_head:
            np.copyto(targets, self.start_position, where=self._head)
        np.clip(se2, self._se2_lower, self._se2_upper, out=se2)
        limit_wheel_speed(se2, self._se2_settings, out=se2)
        return targets, se2


class JointTargetLimits:
    """Joint targets in robot order, clamped to the joint range and to ``max_target_lead`` around the measured joints.

    The lead clamp is training's: a joint target is never more than ``max_target_lead`` from where the joint is, so a
    run that stops updating its targets leaves each joint at most that far to travel. The robot's joints outside the
    dance keep their measured position.

    Args:
        lower: Lower end of each robot joint's range [rad], robot order (-inf: none).
        upper: Upper end [rad].
        dance_ids: Robot indices of the contract's joints, in contract order.
        max_target_lead: The contract's ``control.max_target_lead`` [rad].
    """

    def __init__(self, lower: np.ndarray, upper: np.ndarray, dance_ids: np.ndarray, max_target_lead: float):
        self.lower, self.upper = lower, upper
        self.dance_ids = dance_ids
        self.max_target_lead = max_target_lead
        self.robot_targets = np.zeros(len(lower))
        """The last clamped targets, robot order [rad]; :meth:`apply` returns this array every call."""

    def apply(self, targets: np.ndarray, position: np.ndarray) -> np.ndarray:
        """Clamp ``targets`` (contract order) around the measured ``position`` (robot order); returns
        :attr:`robot_targets`."""
        out, ids, lead = self.robot_targets, self.dance_ids, self.max_target_lead
        np.copyto(out, position)
        out[ids] = targets
        np.clip(out, self.lower, self.upper, out=out)
        out[ids] = np.clip(out[ids], position[ids] - lead, position[ids] + lead)
        return out
