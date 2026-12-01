# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Limits applied to every command and conditions that stop a run.

Nothing here replaces the emergency stop. The robot controller does not stop for self-collision,
and none of these checks sees the surroundings of the robot.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .contract import Contract
from .kinematics import RobotKinematics


class SafetyViolation(RuntimeError):
    """Raised when a run has to stop. The command stream is cancelled by the caller."""

    def __init__(self, code: str, message: str):
        super().__init__(f"[{code}] {message}")
        self.code = code


@dataclass
class SafetyConfig:
    """Thresholds of the safety checks. The defaults are deliberately conservative."""

    joint_limit_factor: float = 0.95
    """Fraction of each joint range of the robot, about its midpoint, that targets may use."""
    max_target_lead: float | None = None
    """Largest distance between a joint position target and the measured position [rad].

    This bounds how far a joint can travel if the run stops updating its target. Defaults to None,
    which uses the value the policy was trained with. A larger value is reduced to the trained one.
    """
    max_tracking_error: float = 0.3
    """Largest distance between the controller's reference and the measured position [rad]."""
    max_joint_speed: float = 1.0
    """Largest measured speed of a commanded joint [rad/s]."""
    max_state_age: float = 0.1
    """Oldest robot state a command may be computed from [s]."""
    max_loop_delay: float = 0.05
    """Largest time by which one control step may overrun its period [s]."""
    min_link_distance: float = 0.03
    """Smallest allowed distance between two links of the robot [m]."""
    lookahead: float = 0.1
    """Joint distance toward the target at which link clearance is also checked [rad].

    Stopping from the trained velocity limit at the trained acceleration limit takes 0.0625 rad.
    """
    max_posture_error: float = 0.05
    """Largest deviation of the joints that are held from the trained posture [rad]."""
    max_impedance_tracking_error: float = 0.03
    """Largest distance between the impedance reference and the measured position [rad].

    Replaces :attr:`max_tracking_error` in joint impedance mode. The reference is the one the
    controller generated (command feedback); at the impedance stiffness a 0.03 rad error means
    20-40 N*m pushing the arm, e.g. from a collision.
    """
    torque_saturation_fraction: float = 0.95
    """Fraction of the impedance torque limit at which a joint counts as saturated [-]."""
    torque_saturation_steps: int = 5
    """Consecutive control steps a commanded joint may stay saturated in joint impedance mode."""


class SafetyMonitor:
    """Shapes joint position targets and raises :class:`SafetyViolation` when a run must stop."""

    def __init__(self, contract: Contract, config: SafetyConfig, kinematics: RobotKinematics | None):
        self.config = config
        self._contract = contract
        self._kinematics = kinematics
        self._arm_ids = contract.arm_ids
        self.lower_limit = contract.lower_limit.copy()
        self.upper_limit = contract.upper_limit.copy()
        if kinematics is not None:
            # never command beyond what the robot itself reports, whatever was trained
            lower, upper = (limit[self._arm_ids] for limit in kinematics.position_limits())
            middle = 0.5 * (lower + upper)
            half_range = 0.5 * config.joint_limit_factor * (upper - lower)
            self.lower_limit = np.maximum(self.lower_limit, middle - half_range)
            self.upper_limit = np.minimum(self.upper_limit, middle + half_range)
        self.max_target_lead = contract.max_target_lead
        if config.max_target_lead is not None:
            self.max_target_lead = min(config.max_target_lead, contract.max_target_lead)
        if np.any(self.lower_limit >= self.upper_limit):
            raise SafetyViolation("limits", "The joint limits of robot and bundle leave no range to command.")
        self._lookahead_position = np.zeros(len(contract.joint_names))
        self._target = np.zeros(len(contract.arm_ids))
        self._impedance = getattr(contract, "controller", "position") == "impedance"
        self._tracking_limit = config.max_impedance_tracking_error if self._impedance else config.max_tracking_error
        self._saturated_steps = np.zeros(len(contract.arm_ids), dtype=np.int64)

    def check_posture(self, joint_position: np.ndarray, held_ids: np.ndarray) -> None:
        """Check that the joints that are held stand in the posture the policy was trained with.

        The commanded arm may start anywhere: the policy does not depend on where the arm is.
        """
        error = np.abs(joint_position - self._contract.default_joint_position)
        worst = int(held_ids[np.argmax(error[held_ids])])
        if error[worst] > self.config.max_posture_error:
            raise SafetyViolation(
                "posture",
                f"Joint '{self._contract.joint_names[worst]}' is {error[worst]:.3f} rad from the trained posture"
                f" (allowed: {self.config.max_posture_error} rad). Move to the posture first.",
            )

    def check_state(
        self, joint_position: np.ndarray, joint_velocity: np.ndarray, reference: np.ndarray | None, state_age: float
    ) -> None:
        """Check one robot state before a command is computed from it."""
        if state_age > self.config.max_state_age:
            raise SafetyViolation("stale_state", f"The newest robot state is {state_age * 1000:.0f} ms old.")
        if not (np.all(np.isfinite(joint_position)) and np.all(np.isfinite(joint_velocity))):
            raise SafetyViolation("not_finite", "The robot state contains values that are not finite.")
        speed = np.abs(joint_velocity[self._arm_ids])
        if speed.max() > self.config.max_joint_speed:
            name = self._contract.arm_joint_names[int(speed.argmax())]
            raise SafetyViolation("joint_speed", f"Joint '{name}' moves at {speed.max():.2f} rad/s.")
        if reference is not None:
            error = np.abs(reference - joint_position)[self._arm_ids]
            if error.max() > self._tracking_limit:
                name = self._contract.arm_joint_names[int(error.argmax())]
                code = "impedance_tracking" if self._impedance else "tracking"
                raise SafetyViolation(code, f"Joint '{name}' is {error.max():.3f} rad from its reference.")

    def check_torque(self, joint_torque: np.ndarray | None) -> None:
        """In joint impedance mode, stop when a commanded joint stays at its torque limit.

        The controller clips the impedance torque at the commanded limit; a joint held there for
        several steps is blocked or pushed, and no longer follows the trained behavior.
        """
        if not self._impedance or joint_torque is None:
            return
        limit = self.config.torque_saturation_fraction * self._contract.impedance.torque_limit
        saturated = np.abs(joint_torque[self._arm_ids]) >= limit
        self._saturated_steps = np.where(saturated, self._saturated_steps + 1, 0)
        if self._saturated_steps.max() >= self.config.torque_saturation_steps:
            joint = int(self._saturated_steps.argmax())
            raise SafetyViolation(
                "torque_saturation",
                f"Joint '{self._contract.arm_joint_names[joint]}' stayed at its torque limit"
                f" {self._contract.impedance.torque_limit[joint]:g} N*m for {self._saturated_steps[joint]} steps.",
            )

    def nominal_target(self, action: np.ndarray) -> np.ndarray:
        """Return the joint position target an action stands for. The returned array is reused.

        As in training, the target is the trained posture plus ``scale * action``, clipped to the
        joint limits.
        """
        if not np.all(np.isfinite(action)):
            raise SafetyViolation("not_finite", "The policy returned values that are not finite.")
        target = self._target
        np.multiply(action, self._contract.action_scale, out=target)
        target += self._contract.arm_default_position
        np.clip(target, self.lower_limit, self.upper_limit, out=target)
        return target

    def target_from_action(self, action: np.ndarray, arm_position: np.ndarray) -> np.ndarray:
        """Return the joint position target to send for an action. The returned array is reused.

        This is :meth:`nominal_target` clipped to the allowed lead around the measured position,
        as in training. The arm therefore approaches a distant target step by step at the
        controller's velocity limit.

        Args:
            action: Output of the policy.
            arm_position: Measured positions of the commanded joints [rad].
        """
        return self.limit_target(self.nominal_target(action), arm_position)

    def limit_target(self, target: np.ndarray, arm_position: np.ndarray) -> np.ndarray:
        """Return a joint position target clipped to the limits and to the allowed lead.

        The returned array is reused.
        """
        if not np.all(np.isfinite(target)):
            raise SafetyViolation("not_finite", "A joint position target is not finite.")
        np.clip(target, self.lower_limit, self.upper_limit, out=self._target)
        lead = self.max_target_lead
        np.clip(self._target, arm_position - lead, arm_position + lead, out=self._target)
        return self._target

    def check_clearance(self, joint_position: np.ndarray, arm_target: np.ndarray | None = None) -> float:
        """Return the smallest link distance [m], checked now and a short way toward the target."""
        if self._kinematics is None:
            return float("nan")
        distance, link_a, link_b = self._kinematics.nearest_links(joint_position)
        where = "now"
        if arm_target is not None and distance >= self.config.min_link_distance:
            position = self._lookahead_position
            position[:] = joint_position
            step = np.clip(arm_target - joint_position[self._arm_ids], -self.config.lookahead, self.config.lookahead)
            position[self._arm_ids] += step
            ahead, ahead_a, ahead_b = self._kinematics.nearest_links(position)
            if ahead < distance:
                distance, link_a, link_b, where = ahead, ahead_a, ahead_b, "on the way to the target"
        if distance < self.config.min_link_distance:
            raise SafetyViolation(
                "self_collision",
                f"Links '{link_a}' and '{link_b}' are {distance * 100:.1f} cm apart {where}"
                f" (allowed: {self.config.min_link_distance * 100:.1f} cm).",
            )
        return distance

    def check_loop(self, lateness: float) -> None:
        """Check the lateness of a control step [s]."""
        if lateness > self.config.max_loop_delay:
            raise SafetyViolation("loop_delay", f"The control step is {lateness * 1000:.0f} ms late.")
