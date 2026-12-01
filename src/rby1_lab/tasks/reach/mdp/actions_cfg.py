# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING, Literal

from isaaclab.envs.mdp.actions.actions_cfg import JointPositionActionCfg
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from .actions import ReferenceJointPositionAction


@configclass
class ReferenceJointPositionActionCfg(JointPositionActionCfg):
    """Configuration for the joint position action that goes through a reference generator.

    See :class:`ReferenceJointPositionAction` for more details. The defaults reproduce the
    joint position controller as the release policy was trained with it.
    """

    class_type: type[ReferenceJointPositionAction] | str = "{DIR}.actions:ReferenceJointPositionAction"

    velocity_limit: float | Sequence[float] | dict[str, float] = MISSING
    """Velocity limit of the generated reference [rad/s]: one value, one per commanded joint in the
    order of the articulation's joints, or a mapping from joint name patterns to values."""

    acceleration_limit: float | Sequence[float] | dict[str, float] = MISSING
    """Acceleration limit of the generated reference [rad/s^2]; same forms as :attr:`velocity_limit`."""

    minimum_time: float = MISSING
    """Minimum duration of the motion to a new target [s]."""

    cutoff_frequency: float | None = MISSING
    """Cutoff frequency of the first-order low-pass filter applied to the generated reference [Hz].

    The joint position controller filters its reference; the joint impedance controller does not
    (None).
    """

    max_target_lead: float | None = None
    """Largest distance between a joint position target and the measured joint position [rad].

    The deployment runtime limits targets this way, so that a joint cannot travel far if the
    runtime stops updating them. Defaults to None, which applies no limit.
    """

    cutoff_frequency_scale_range: tuple[float, float] | None = None
    """Range of a per-episode scale on :attr:`cutoff_frequency`. Defaults to None, which keeps it fixed."""

    generator: Literal["approximate", "exact"] = "approximate"
    """Model of the controller's trajectory generator.

    * ``"approximate"``: a per-joint time-optimal law, advanced every physics step toward the latest
      target. This is what the release policy was trained with.
    * ``"exact"``: the controller's synchronized trapezoidal generator
      (:mod:`.reference_generator`), re-planned when each streamed command reaches the controller,
      at :attr:`stream_rate` after :attr:`command_delay_range`.
    """

    synchronization_groups: Sequence[str] | None = None
    """Joint name patterns of the joints the exact generator synchronizes together, one pattern per group.

    The robot runs one generator per joint command. A component-based command carries one joint command
    per component (torso, right arm, left arm, head), so only the joints of a component share a total
    time. Every commanded joint must match exactly one pattern. Defaults to None: all commanded joints
    form one group, as with a single joint command (e.g. the reach runtime's arm command).
    """

    stream_rate: float = 100.0
    """Rate at which the deployment runtime streams commands [Hz]. Used by the exact generator."""

    controller_period: float = 0.002
    """Control period of the robot controller [s]. Used by the exact generator."""

    command_delay_range: tuple[float, float] | None = None
    """Range of the per-episode delay between sending a command and the controller acting on it [s].

    Used by the exact generator; must stay below two stream periods. Defaults to None (no delay).
    """

    controller: Literal["position", "impedance"] = "position"
    """Robot controller the term models.

    ``"impedance"`` also sends the generated velocity as velocity target, so the joint damping acts
    on the velocity error as in the controller's law ``K e + D (v_ref - v)``. It requires
    :attr:`cutoff_frequency` None and the ``command_*`` fields.
    """

    feedforward_velocity: bool | None = None
    """Send the generated velocity as velocity target. Defaults to None: on for the impedance controller."""

    relative_anchor: Literal["measured", "target"] | None = None
    """Add the scaled action to an anchor instead of the offset, once per policy step.

    * ``"measured"``: the joint positions measured at the policy step, as Isaac ROS's action decoder does with
      the joint state it received. Torques the controller does not model (gravity error, friction) make the
      arm sag, and every step re-anchors on the sagged position.
    * ``"target"``: the previous target, so the action integrates. Needs its own decoder on the robot.

    The target is then streamed unchanged until the next policy step. Use it with ``use_default_offset=False``.
    Isaac Lab's :class:`~isaaclab.envs.mdp.actions.RelativeJointPositionAction` instead re-anchors on the
    measured position at every physics step.
    """

    gravity_error_scale_range: tuple[float, float] | None = None
    """Range of a per-episode scale ``delta`` of a gravity-model error [-].

    The robot is simulated without gravity because its controller compensates gravity with its
    model. The robot's links are heavier than that model (static torques 8-13 % above the URDF
    gravity term, 2026-10-14). A torque ``-delta * g(q)`` on the commanded joints reproduces the
    resulting sag. Defaults to None (no error).
    """

    bias_torque_limits: tuple[float, ...] | None = None
    """Bound of a per-episode constant torque on each commanded joint [N*m], drawn from ``U(-b, b)``.

    The robot's joints stop anywhere inside their friction band, ``|e| <= tau_c / K``; at the
    impedance stiffness that leaves 0.15-0.3 deg. PhysX joints stop close to the reference (its static
    friction acts only at exactly zero velocity), so a constant torque of the size of the Coulomb
    friction reproduces the spread of the steady-state errors. Defaults to None (no bias).
    """

    command_stiffness: tuple[float, ...] | None = None
    """Joint stiffness sent with every impedance command [N*m/rad], one per commanded joint.

    The simulated actuator uses the stiffness the robot realizes for it; this is what the deployment
    runtime sends.
    """

    command_damping_ratio: float | None = None
    """Damping ratio sent with every impedance command [-]."""

    command_torque_limit: tuple[float, ...] | None = None
    """Torque limit sent with every impedance command [N*m], one per commanded joint."""

    impedance_law: Literal["drive", "core"] = "drive"
    """How the simulation realizes the joint impedance law.

    * ``"drive"``: the joint drive's stiffness and damping (the actuator's), on the true joint velocity, with
      the fitted stiffness, damping and friction of :func:`~rby1_lab.assets.robots.rby1_impedance_arm_actuators`.
    * ``"core"``: the core's law computed explicitly (:class:`~.core_impedance.CoreImpedanceLaw`) from
      :attr:`command_stiffness`, :attr:`command_damping_ratio` and :attr:`command_torque_limit`, on its 10 ms
      velocity estimate and after its torque delay, applied as joint effort. The actuator's stiffness and
      damping must be zero (:func:`~rby1_lab.assets.robots.rby1_core_impedance_arm_actuators`).
    """

    core_torque_delay: tuple[float, ...] | None = None
    """Core law: delay of the applied torque per commanded joint [s]. Defaults to None:
    :data:`~.core_impedance.ARM_TORQUE_DELAY`."""

    core_mass_with_armature: bool = True
    """Core law: compute the damping from the mass matrix with the motor armature (PhysX's), else from the link
    inertias only, as the core's model does."""

    core_integral_gain: float = 0.0
    """Core law: integral gain [1/s] of the ``feature/impedance-integral`` core; 0 disables the integral term."""

    core_integral_limit: tuple[float, ...] | None = None
    """Core law: bound of the integral torque per commanded joint [N*m]."""

    core_integral_deadband: float = 1.7e-4
    """Core law: no integral accumulation while the position error is below it [rad]."""

    core_integral_error_max: float = 0.035
    """Core law: no integral accumulation while the position error is above it [rad]."""

    core_stiffness_scale_range: tuple[float, float] | None = None
    """Core law: range of a per-episode scale of the stiffness. Defaults to None (no scaling)."""

    core_damping_scale_range: tuple[float, float] | None = None
    """Core law: range of a per-episode scale of the damping. Defaults to None (no scaling)."""

    def validate_controller(self) -> None:
        """Raise if the controller settings are inconsistent."""
        if self.controller == "impedance":
            if self.cutoff_frequency is not None:
                raise ValueError(
                    "The joint impedance controller has no reference filter: cutoff_frequency must be None."
                )
            if (
                self.command_stiffness is None
                or self.command_damping_ratio is None
                or self.command_torque_limit is None
            ):
                raise ValueError(
                    "The impedance controller needs command_stiffness, command_damping_ratio and command_torque_limit."
                )
            if self.generator != "exact":
                raise ValueError("The impedance controller is modeled with the exact generator.")
        elif self.impedance_law == "core":
            raise ValueError("impedance_law='core' models the joint impedance controller: set controller='impedance'.")
        elif self.cutoff_frequency is None:
            raise ValueError("The joint position controller filters its reference: set cutoff_frequency.")
        if self.relative_anchor is not None and self.use_default_offset:
            raise ValueError(
                "relative_anchor adds the action to an anchor, not the offset: set use_default_offset=False."
            )
        if self.command_delay_range is not None and self.command_delay_range[1] >= 2.0 / self.stream_rate:
            raise ValueError("command_delay_range must stay below two stream periods.")
