# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from dataclasses import MISSING
from typing import TYPE_CHECKING, Literal

from isaaclab.managers import ActionTermCfg
from isaaclab.utils import configclass

from rby1_lab.tasks.reach.mdp.actions_cfg import ReferenceJointPositionActionCfg

if TYPE_CHECKING:
    from .actions import ReferenceTrackingJointPositionAction, Se2VelocityAction


@configclass
class ReferenceTrackingJointPositionActionCfg(ReferenceJointPositionActionCfg):
    """Joint position action whose targets are offsets from the reference motion.

    See :class:`ReferenceTrackingJointPositionAction`. ``use_default_offset`` must be False.
    """

    class_type: type[ReferenceTrackingJointPositionAction] | str = "{DIR}.actions:ReferenceTrackingJointPositionAction"

    command_name: str = MISSING
    """Name of the :class:`~.commands.MotionPhaseCommand` whose reference joint positions are the offset."""

    use_default_offset: bool = False

    smooth_targets: bool = False
    """Stream a new target every stream period instead of holding the decision's target: the reference one decision
    ahead of the current motion time plus the policy's correction, interpolated from the previous decision's to this
    one's. Needs the exact generator. Matches ``run_dance.py`` with a bundle whose ``target_interpolation`` is
    ``smooth``; holding targets for a decision steps them at the decision rate, which shakes the real arms."""

    reference_check: Literal["warn", "error", "off"] = "warn"
    """What to do at start when the reference motion asks for more than the joint commands allow.

    The motion is compared with the range the targets are clipped to (the soft joint limits), the velocity limit and
    the acceleration limit (:func:`~.motion.reference_limit_report`): ``"warn"`` logs what it finds, ``"error"``
    refuses to start, ``"off"`` skips the check. Nothing is clipped: the tracking terms keep comparing the robot with
    the reference as it is, so a reference beyond the limits rewards a motion the robot cannot make."""

    start_moving: bool = False
    """Start the controller's reference generator with the joints' measured velocity at a reset.

    An episode may start on a moving reference (``reset_to_reference`` writes the reference's joint velocities). When
    False the generator holds still at the measured positions, as on a robot that starts at rest, and the joint drives
    brake the moving joints until the first command re-plans from rest. When True the generator coasts at the measured
    velocity for one decision, from where the joints are plus the reference filter's lag, so that the first command,
    which arrives after the command delay (0-19 ms in the dance task), re-plans from that motion, as
    :class:`Se2VelocityAction` continues the base's velocity. A measured velocity above ``velocity_limit`` coasts at
    the limit. A joint whose coast would start or end outside the soft joint limits is held. A joint at rest starts as
    when False."""


@configclass
class Se2VelocityActionCfg(ActionTermCfg):
    """SE(2) velocity command of the base, as the robot's mobility command.

    See :class:`Se2VelocityAction` for more details.
    """

    class_type: type[Se2VelocityAction] | str = "{DIR}.actions:Se2VelocityAction"

    command_name: str | None = None
    """Motion command whose reference base velocity is added to the scaled action, or None for none."""

    joint_names: tuple[str, str, str] = ("base_x", "base_y", "base_yaw")
    """Planar joints moved by the command: x and y prismatic, yaw revolute, in that order."""

    scale: tuple[float, float, float] = (0.3, 0.3, 0.5)
    """Velocity ``(vx, vy, wz)`` of a unit action [m/s, m/s, rad/s]."""

    velocity_limit: tuple[float, float, float] = (1.5, 1.5, 6.0)
    """Largest commanded velocity per axis [m/s, m/s, rad/s]. Model A must use 0 for ``vy``."""

    acceleration_limit: tuple[float, float, float] = (4.0, 4.0, 12.0)
    """Acceleration limit sent with every command, per axis [m/s^2, m/s^2, rad/s^2]."""

    wheel_speed_limit: float | None = None
    """Largest wheel speed of the mecanum base [rad/s], or None for no limit.

    The fastest wheel turns at ``(|vx| + |vy| + lever |wz|) / wheel_radius`` (rby1-sdk mecanum inverse kinematics);
    a command above the limit is scaled down as a whole, which keeps its direction and curvature.
    """

    wheel_radius: float = 0.076
    """Wheel radius of the mecanum base [m] (URDF ``<mobile>``)."""

    mecanum_lever: float = 0.49
    """Lx + Ly of the mecanum base [m] (URDF ``<mobile>``)."""

    minimum_time: float = 0.02
    """Minimum ramp time sent with every command [s]."""

    stream_rate: float = 100.0
    """Rate at which the runtime streams commands [Hz]; the ramp is re-planned at each one."""

    smooth_reference: bool = False
    """Stream the reference velocity of each command's own motion time, with the correction interpolated.

    Every streamed command is the reference base velocity at the motion time of that command plus a correction
    interpolated linearly from the last decision's to this one's. When False one command per decision is held:
    the reference velocity at the end of the decision plus the scaled action. Needs ``command_name``.
    """

    tracking_gain_range: tuple[float, float] | None = (0.9, 1.05)
    """Per-episode scale of the realized velocity: wheel slip and controller gain error. None disables it."""
