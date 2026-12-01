# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The stages of a dance on the robot: dry run, hold, playback of the reference and closed-loop control.

* ``dry-run``: compute every command from the live state without sending anything.
* ``hold``: stream the start posture of the motion with zero base velocity.
* ``playback``: stream the reference motion: joint targets slightly ahead of the reference (the
  controller lags) and the reference base velocity with a proportional correction of the odometry
  error. ``--speed-scale`` slows the whole motion down. This is the baseline without a policy.
* ``control``: the trained policy corrects joint targets and base velocity at its decision rate.
  ``--speed-scale`` below 1 runs the motion's clock slower: the policy sees its observations in motion
  time (as in training, at speed 1) and its corrections are scaled to the wall clock (joint corrections,
  which mostly make up for the controller's lag, times the speed; base velocities times the speed).

``--no-base`` keeps the base still (zero SE(2) velocity in every command): the upper body dances in
place. The policy is then told the base follows its path exactly (zero pose error, reference velocity),
the base path checks are replaced by the stage check alone and the base error is logged as NaN.

Before streaming, the robot moves to the start posture of the motion and the odometry is reset, so
the base path of the motion starts where the robot stands, facing where it faces. With ``--start-time``
the path is taken from the reference pose at that time; the robot starts there from rest.

Start gates: a stream opens only within ``max_start_posture_error`` of the start posture (``[posture]``).
Hold, playback and control need the robot's model (link distance check, joint range clamp), and playback
with the base needs the odometry (stage and path checks); ``--allow-missing-checks`` runs without them.
Control never drives the base without odometry: the policy steers by it.

Every run that passes its option and start checks (see :meth:`DanceSession.run`) ends the same way, whatever ends it
(the motion's end, a stop, a declined question, Ctrl-C, ``kill``, a closed terminal or an error): zero base velocity,
the stream cancelled, the robot's parameters restored and the record written (outcome ``completed``, ``stopped``,
``declined``, ``interrupted`` or ``error``). An error is raised again after its record is written.
"""

from __future__ import annotations

import contextlib
import copy
import faulthandler
import gc
import json
import math
import shlex
import subprocess
import sys
import time
import traceback
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal, TypeVar

import numpy as np

from .dance_contract import BASE_DOF_NAMES, DanceContract, DanceMotion
from .dance_io import DanceRobotIO, DanceSnapshot
from .robot_io import CUTOFF_FREQUENCY_PARAMETER, RobotError
from .safety import SafetyViolation
from .state_recorder import StateRecorder
from .stop_signals import StopSignals

DANCE_MODES = ("dry-run", "hold", "playback", "control")
RUNTIME_BASE_VELOCITY_SOURCE = "pose_difference"
"""The base velocity control feeds the policy (:func:`odometry_velocity_body`), one of
:data:`~.dance_contract.BASE_VELOCITY_SOURCES`; control refuses a bundle whose
``policy.observation.base_velocity_source`` is another."""
_STALL_TIME = 2.0
_SHUTDOWN_STALL_TIME = 5.0
"""Time after which a shutdown step that has not finished prints where it hangs [s]; cancelling the stream alone may
wait 2 s for the controller."""
_T = TypeVar("_T")


class _Declined(Exception):
    """A question before the dance was answered with no; the run ends with outcome ``declined``."""


def _watch_for_hang(seconds: float) -> None:
    """Print the stack to stderr if the runtime is still at work ``seconds`` from now (cancelled by the caller)."""
    # a closed or missing stderr must not keep the robot from being stopped
    with contextlib.suppress(ValueError, OSError, RuntimeError):
        faulthandler.dump_traceback_later(seconds, file=sys.stderr)


@dataclass
class DanceSafetyConfig:
    """Thresholds that stop a dance. Nothing here replaces the emergency stop."""

    joint_limit_factor: float = 0.95
    """Fraction of each joint range of the robot, about its midpoint, that targets may use."""
    max_tracking_error: float = 0.15
    """Largest distance between the controller's reference and the measured position [rad].

    The controller itself declares a major fault (power off) at 0.2 rad ("Tracking error" in its log,
    seen in the vendor simulator 2026-11-03); the run stops cleanly before that.
    """
    joint_speed_factor: float = 1.15
    """Largest measured joint speed as a multiple of the URDF velocity limit (contract ``urdf_velocity_limit``)."""
    max_state_age: float = 0.1
    max_loop_delay: float = 0.05
    min_link_distance: float = 0.02
    """Smallest allowed distance between an arm link and another link with a collision capsule in the robot's model,
    neighbours excepted [m]. Capsules cover the torso without torso_3 and both arms up to link_*_arm_5, whose capsule
    also spans arm_6 and the gripper; the head, the base and torso_3 have none and are not checked."""
    stage_half_size: tuple[float, float] = (2.0, 2.0)
    """Half lengths of the floor rectangle around the start pose the base must stay in [m]."""
    max_base_position_error: float = 0.5
    """Largest distance between the odometry and the reference base path [m]; the training episode ends there."""
    max_start_posture_error: float = 0.05
    """Largest distance of a joint from the start posture of the motion when the stream opens [rad], as Reach's
    ``max_posture_error``: beyond it the first commands cross the gap at the command limits."""
    max_base_yaw_error: float = 0.8
    """Largest difference between the odometry heading and the reference base heading [rad]; the training
    episode ends there."""
    max_schedule_slip: float | None = None
    """Largest time the dance may fall behind its clock [s]; None takes :meth:`schedule_slip_limit`'s default.

    Counted from the second control step: the first sends the stream's first command and makes the first inference.
    The step lateness alone misses it, because after an overrun the loop starts the next step at once: a slow
    inference, a slow send or steps that each take longer than the period put the dance behind the music with every
    step on time.
    """

    def schedule_slip_limit(self) -> float:
        """The slip that stops the dance [s]: ``max_schedule_slip``, by default twice ``max_loop_delay`` and at least
        0.1 s, so the LAN recipe ``--max-loop-delay 0.2`` allows 0.4 s; an infinite ``max_loop_delay`` gives an
        infinite default, and the run warns that it has no schedule stop."""
        if self.max_schedule_slip is not None:
            return self.max_schedule_slip
        return max(0.1, 2.0 * self.max_loop_delay)


@dataclass
class DanceOptions:
    mode: str = "dry-run"
    speed_scale: float = 1.0
    """Time scale of the motion in playback and control; 0.5 plays it at half speed."""
    use_base: bool = True
    """Drive the base along the motion's path; ``False`` keeps it still and dances in place."""
    policy_ramp_time: float = 1.0
    """Control: the policy's corrections fade in over this wall time [s]. Training starts episodes with the
    robot already moving with the reference; the robot starts at rest, and a full first correction (made for a
    moving robot) swings the arms."""
    start_time: float = 0.0
    """Time in the motion to start at [s]."""
    duration: float | None = None
    """Time to run [s, wall clock]; defaults to the rest of the motion."""
    lead_time: float = 0.1
    """Playback: how far ahead of the reference the joint targets are taken [s of motion at speed 1]."""
    base_feedback_gain: float = 1.0
    """Playback: gain of the odometry correction of the base velocity [1/s]."""
    freeze_head: bool = False
    """Hold the head at its start posture, e.g. in the vendor simulator, whose head does not follow a stream."""
    move_to_start: bool = True
    posture_duration: float = 6.0
    bring_up: bool = False
    reset_fault: bool = False
    power: str = ".*"
    servo: str = ".*"
    apply_cutoff_frequency: bool = True
    audio: str | None = None
    """Audio file played with the motion (needs ``ffplay``)."""
    audio_song_time: float = 0.0
    """Time in the audio file that corresponds to motion time zero [s]."""
    audio_latency: float = 0.0
    """Time from starting the player until the sound is heard [s]; the motion waits that long."""
    record_states: bool = True
    """Keep every robot state of the run (``state.npz``): currents, torques, temperatures, odometry, ..."""
    safety: DanceSafetyConfig = field(default_factory=DanceSafetyConfig)
    allow_missing_checks: bool = False
    """Run hold, playback and control without the robot's model (no link distance check, no joint range clamp)
    and playback with the base without odometry (no stage and path checks). Control with the base always needs
    the odometry."""


@dataclass
class DanceResult:
    outcome: str
    reason: str
    log_directory: Path
    summary: dict
    cleanup_errors: list[str] = field(default_factory=list)
    """Shutdown steps that raised (``"<step>: <type>: <message>"``); the steps after them ran anyway."""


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


def limit_wheel_speed(se2: np.ndarray, settings: dict) -> np.ndarray:
    """Scale an SE(2) velocity ``(vx, vy, wz)`` as a whole so that no mecanum wheel exceeds the bundle's limit.

    The fastest wheel turns at ``(|vx| + |vy| + (Lx + Ly)|wz|) / r`` (rby1-sdk mecanum inverse kinematics). Scaling
    the whole command keeps its direction and curvature. A bundle without ``wheel_speed_limit`` is not limited.
    """
    limit = settings.get("wheel_speed_limit")
    if not limit:
        return se2
    rim = abs(se2[0]) + abs(se2[1]) + float(settings.get("mecanum_lever", 0.49)) * abs(se2[2])
    allowed = float(limit) * float(settings.get("wheel_radius", 0.076))
    return se2 * (allowed / rim) if rim > allowed else se2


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


def rebase_motion(motion: DanceMotion, start_time: float) -> DanceMotion:
    """The motion with its base path in the frame of its reference base pose at ``start_time``.

    The odometry is reset where the robot stands, so a run from ``start_time`` follows the path from there, as
    training puts the base on the reference pose of the drawn start. Pose errors in the base frame, body-frame
    velocities and the joints are invariant to this common SE(2) transform: those buffers are shared. The yaw is
    shifted, not wrapped, so the interpolation between frames stays as it was.
    """
    x0, y0, yaw0 = motion.sample(motion.base_pose, start_time)
    cos, sin = math.cos(yaw0), math.sin(yaw0)
    dx, dy = motion.base_pose[:, 0] - x0, motion.base_pose[:, 1] - y0
    vw = motion.base_vel_w
    rebased = copy.copy(motion)
    rebased.base_pose = np.stack((cos * dx + sin * dy, -sin * dx + cos * dy, motion.base_pose[:, 2] - yaw0), axis=1)
    rebased.base_vel_w = np.stack((cos * vw[:, 0] + sin * vw[:, 1], -sin * vw[:, 0] + cos * vw[:, 1], vw[:, 2]), axis=1)
    return rebased


def _frames(motion: DanceMotion, start: float, end: float) -> slice:
    """Frames of the motion that cover motion times ``start`` to ``end`` [s], at least one."""
    last = len(motion.base_pose) - 1
    first = min(max(int(start / motion.dt), 0), last)
    return slice(first, min(max(math.ceil(end / motion.dt), first), last) + 1)


_CHECK_NAMES = {
    "link_distance": "link distance",
    "joint_range": "joint range",
    "stage": "stage",
    "base_tracking": "base path",
}
"""Operator names of the checks a run can go without (``disabled_checks`` in run.json)."""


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


class DanceSession:
    """Runs one dance stage against a robot (or the vendor simulator, or the fake robot of the tests)."""

    def __init__(
        self,
        io: DanceRobotIO,
        contract: DanceContract,
        policy=None,
        log_root: str | Path = "runs",
        now: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        report: Callable[[str], None] = print,
        confirm: Callable[[str], bool] = lambda question: False,
    ):
        self.io, self.contract, self.policy = io, contract, policy
        self.motion = contract.load_motion()
        self.log_root = Path(log_root)
        self._now, self._sleep, self._report, self._confirm = now, sleep, report, confirm
        self.kinematics = None
        self.kinematics_error: str | None = None
        """Why :attr:`kinematics` could not be made from the robot's model (``"<type>: <message>"``), or None."""
        self._recorder: StateRecorder | None = None
        self.last_result: DanceResult | None = None
        """Result of the last :meth:`run`, also of one that raised after writing its record; None if none was
        written."""

    def open(self, state_rate: float = 200.0) -> None:
        self.io.connect()
        try:
            self.kinematics = self.io.kinematics()
        except (RuntimeError, AttributeError) as error:
            self.kinematics_error = f"{type(error).__name__}: {error}"
            self._say(f"warning: no link distance check and no joint range clamp without the robot's model ({error})")
        self.io.start_state_updates(state_rate)
        self.io.wait_for_state()

    def close(self) -> None:
        self.io.disconnect()

    # -- helpers

    def _say(self, line: str) -> None:
        # a terminal that closed (an ssh session that dropped) must not cut the stop or the record short
        with contextlib.suppress(OSError, ValueError):
            self._report(line)

    def _ask(self, question: str) -> bool:
        """Ask the operator; the state record pauses while the question waits.

        The robot stands still meanwhile, and a long wait used up the record's room before the dance: a field
        record with 158 s at the start question kept 35 s of a 52 s dance and no stop.
        """
        recorder = self._recorder
        if recorder is None:
            return self._confirm(question)
        recorder.stop()
        try:
            return self._confirm(question)
        finally:
            recorder.resume()

    def _guarded(self, what: str, call: Callable[[], _T], default: _T, errors: list[str]) -> _T:
        """Run one shutdown step; if it raises, note it in ``errors``, warn and return ``default``.

        The steps after it run anyway: a lost connection must not keep the parameters from being restored or the
        record from being written.
        """
        try:
            return call()
        except Exception as error:  # noqa: BLE001 - the shutdown goes on whatever one step raised
            errors.append(f"{what}: {type(error).__name__}: {error}")
            self._say(f"warning: could not {what}: {error}")
            return default

    def _limits(self, safety: DanceSafetyConfig) -> tuple[np.ndarray, np.ndarray]:
        n = len(self.io.robot_joint_names)
        lower, upper = np.full(n, -np.inf), np.full(n, np.inf)
        if self.kinematics is not None:
            lower, upper = self.kinematics.position_limits()
            lower, upper = np.asarray(lower, dtype=np.float64), np.asarray(upper, dtype=np.float64)
            # the wheels report +-DBL_MAX: no limit
            finite = (np.abs(lower) < 1e6) & (np.abs(upper) < 1e6)
            lower, upper = np.where(finite, lower, 0.0), np.where(finite, upper, 0.0)
            middle, half = 0.5 * (lower + upper), 0.5 * safety.joint_limit_factor * (upper - lower)
            lower = np.where(finite, middle - half, -np.inf)
            upper = np.where(finite, middle + half, np.inf)
        return lower, upper

    def _robot_order(self, values: np.ndarray, base: np.ndarray) -> np.ndarray:
        out = base.copy()
        out[self.io.dance_ids] = values
        return out

    def _check_state(
        self, snapshot: DanceSnapshot, age: float, safety: DanceSafetyConfig, speed_limit: np.ndarray, sends: bool
    ):
        ids = self.io.dance_ids
        if age > safety.max_state_age:
            raise SafetyViolation("stale_state", f"The newest robot state is {age * 1000:.0f} ms old.")
        if not (np.all(np.isfinite(snapshot.position)) and np.all(np.isfinite(snapshot.velocity))):
            raise SafetyViolation("not_finite", "The robot state contains values that are not finite.")
        ratio = np.abs(snapshot.velocity[ids]) / speed_limit
        if ratio.max() > 1.0:
            index = int(ratio.argmax())
            name = self.contract.joint_names[index]
            # the multiple of the URDF limit, not of the stop threshold: that is what --joint-speed-factor is set in;
            # speed_limit is joint_speed_factor times the URDF limit, so no division a zero limit could make raise
            speed = abs(float(snapshot.velocity[ids[index]]))
            multiple = float(ratio[index]) * safety.joint_speed_factor
            raise SafetyViolation(
                "joint_speed",
                f"Joint '{name}' moves at {speed:.2f} rad/s, {multiple:.2f} of its URDF limit"
                f" (stop at {safety.joint_speed_factor:.2f}).",
            )
        if sends and np.all(np.abs(snapshot.reference[ids]) < 100.0):
            error = np.abs(snapshot.reference[ids] - snapshot.position[ids])
            if error.max() > safety.max_tracking_error:
                name = self.contract.joint_names[int(error.argmax())]
                raise SafetyViolation("tracking", f"Joint '{name}' is {error.max():.3f} rad from its reference.")
        if sends and snapshot.manager_state != "Enabled":
            raise SafetyViolation("control_manager", f"The control manager is {snapshot.manager_state}.")

    def _check_clearance(self, position: np.ndarray, safety: DanceSafetyConfig) -> float:
        if self.kinematics is None:
            return float("nan")
        distance, a, b = self.kinematics.nearest_links(position)
        if distance < safety.min_link_distance:
            raise SafetyViolation("self_collision", f"Links '{a}' and '{b}' are {distance * 100:.1f} cm apart.")
        return distance

    def _check_base(
        self, odometry: np.ndarray | None, reference: np.ndarray | None, safety: DanceSafetyConfig
    ) -> float:
        """Stage check of the odometry and, given the reference pose the base follows, the path checks.

        Returns the distance to the path [m]; NaN without odometry or without a path (the base kept still).
        """
        if odometry is None:
            return float("nan")
        if abs(odometry[0]) > safety.stage_half_size[0] or abs(odometry[1]) > safety.stage_half_size[1]:
            raise SafetyViolation(
                "stage", f"The base left the stage: odometry ({odometry[0]:.2f}, {odometry[1]:.2f}) m."
            )
        if reference is None:
            return float("nan")
        error = float(np.hypot(*(reference[:2] - odometry[:2])))
        if error > safety.max_base_position_error:
            raise SafetyViolation("base_tracking", f"The base is {error:.2f} m from its path.")
        heading = abs(math.atan2(math.sin(reference[2] - odometry[2]), math.cos(reference[2] - odometry[2])))
        if heading > safety.max_base_yaw_error:
            raise SafetyViolation("base_tracking", f"The base heading is {heading:.2f} rad from its path.")
        return error

    def _start_posture_error(self, position: np.ndarray, start_robot: np.ndarray) -> tuple[float, str]:
        """Largest distance of a dance joint from the start posture (both in robot order) [rad] and that joint."""
        ids = self.io.dance_ids
        error = np.abs(position[ids] - start_robot[ids])
        index = int(error.argmax())
        return float(error[index]), self.contract.joint_names[index]

    @staticmethod
    def _check_start_posture(
        error: float, joint: str, safety: DanceSafetyConfig, when: Literal["posture_move", "no_move", "stream_open"]
    ) -> None:
        """Raise ``[posture]`` for a stream that would open farther than allowed from the start posture: the
        controller would cross the gap at the command limits.

        ``when`` names the check, so the message points at the cause: the end of the posture move, a run with
        ``--no-move-to-start``, or the state the stream opens from (the robot moved after the first check).
        """
        if error <= safety.max_start_posture_error:
            return
        allowed = f"(allowed: {safety.max_start_posture_error:g} rad)"
        if when == "posture_move":
            message = f"The posture move ended {error:.3f} rad from the start posture at '{joint}' {allowed}."
        elif when == "no_move":
            message = (
                f"Joint '{joint}' is {error:.3f} rad from the start posture of the motion {allowed}. Leave out"
                " --no-move-to-start; if that move stops on [self_collision], lower --min-link-distance for that run."
            )
        else:
            message = (
                f"Joint '{joint}' is {error:.3f} rad from the start posture when the stream opens {allowed}:"
                " the robot moved after its posture was checked."
            )
        raise SafetyViolation("posture", message)

    def _check_posture_move(self, snapshot: DanceSnapshot, safety: DanceSafetyConfig, sent: float) -> None:
        """Checks while the robot moves to the start posture: a frozen state stream or a fault must not let it
        run blind until it times out.

        The control manager is judged only on states that arrived after ``sent``, the time the move was sent: a
        bring-up enables it over RPC, and the newest state can still be one from before.
        """
        age = self._now() - snapshot.received
        if age > safety.max_state_age:
            raise SafetyViolation("stale_state", f"The newest robot state is {age * 1000:.0f} ms old.")
        if snapshot.received > sent and snapshot.manager_state != "Enabled":
            raise SafetyViolation("control_manager", f"The control manager is {snapshot.manager_state}.")
        self._check_clearance(snapshot.position, safety)

    def check_options(self, options: DanceOptions) -> None:
        """Raise :class:`ValueError` for options that do not fit the bundle, the robot's model name or each other,
        for a run of less than one control step, and for safety thresholds that are NaN or would turn a new check off.

        Needs no connection: ``run_dance`` calls it before connecting, :meth:`run` before anything else.
        """
        contract, motion = self.contract, self.motion
        if options.mode not in DANCE_MODES:
            raise ValueError(f"Unknown mode '{options.mode}'.")
        if options.mode == "control" and (self.policy is None or contract.policy is None):
            raise ValueError("Mode 'control' needs a bundle with a policy.")
        if options.mode == "control" and contract.policy.base_velocity_source != RUNTIME_BASE_VELOCITY_SOURCE:
            raise ValueError(
                f"The policy was trained on the base velocity {contract.policy.base_velocity_source!r}"
                " (policy.observation.base_velocity_source), which is not supported by this runtime: it feeds"
                f" {RUNTIME_BASE_VELOCITY_SOURCE!r}, the odometry difference over a decision. Run this bundle in"
                " mode playback, hold or dry-run, which do not feed the policy, or train with the task's default"
                f" (source={RUNTIME_BASE_VELOCITY_SOURCE!r}) and export again."
            )
        if (
            options.mode in ("playback", "control")
            and options.use_base
            and self.io.robot_model.upper() != contract.robot_model.upper()
        ):
            raise ValueError(
                f"The motion's base path is for Model {contract.robot_model}; the robot is Model {self.io.robot_model}"
                " (another base): run it with --no-base."
            )
        # written so that NaN fails every range check
        if not 0.05 <= options.speed_scale <= 1.0:
            raise ValueError("--speed-scale must be between 0.05 and 1.")
        if options.audio and options.speed_scale != 1.0:
            raise ValueError("Music plays at its own speed: use --audio with --speed-scale 1 only.")
        if not 0.0 <= options.start_time < motion.duration:
            raise ValueError(f"--start-time must be at least 0 and less than the motion's {motion.duration:g} s.")
        if options.duration is not None:
            if options.mode == "hold" and not options.duration >= 0.0:
                raise ValueError("--duration must not be negative in hold (0 holds for 3 s).")
            if options.mode != "hold" and not options.duration > 0.0:
                raise ValueError("--duration must be more than 0.")
        duration = self._wall_duration(options)
        if not math.isfinite(duration):
            raise ValueError("--duration must be finite in hold.")
        # as _run counts the steps: a run of none would move to the start posture and end there as completed
        if round(duration * contract.rate) < 1:
            short = options.duration is not None and round(options.duration * contract.rate) < 1
            raise ValueError(
                f"{'--duration' if short else '--start-time'} leaves less than one control step"
                f" ({1.0 / contract.rate:g} s) to run."
            )
        safety = options.safety
        for name, value in asdict(safety).items():
            # None is a threshold left to its default
            if value is not None and np.isnan(value).any():
                raise ValueError(f"--{name.replace('_', '-')} is not a number.")
        # beyond these the start posture gate, the heading stop and the schedule stop would be off without a word
        for name in ("max_start_posture_error", "max_base_yaw_error", "max_schedule_slip"):
            value = getattr(safety, name)
            if value is not None and not 0.0 < value < math.inf:
                raise ValueError(f"--{name.replace('_', '-')} must be more than 0 and finite.")

    def _wall_duration(self, options: DanceOptions) -> float:
        """Time the run streams [s, wall clock]: the rest of the motion from ``start_time``, at most ``duration``;
        hold streams ``duration``, 3 s when it is 0 or not given."""
        if options.mode == "hold":
            return options.duration or 3.0
        remaining = (self.motion.duration - options.start_time) / options.speed_scale
        return remaining if options.duration is None else min(options.duration, remaining)

    def _missing_checks(self, options: DanceOptions) -> list[str]:
        """Checks this robot cannot provide in this run; raises :class:`RobotError` where running without is refused.

        Called before the run changes or records anything.
        """
        missing = []
        if self.kinematics is None:
            missing += ["link_distance", "joint_range"]
            if options.mode != "dry-run" and not options.allow_missing_checks:
                raise RobotError(
                    f"The robot's model could not be loaded ({self.kinematics_error}): no link distance check and no"
                    f" joint range clamp. Pass --allow-missing-checks to run {options.mode} without them."
                )
        if options.mode in ("playback", "control"):
            latest = self.io.snapshot() or self.io.wait_for_state()
            if latest.odometry is None and not options.use_base:
                missing.append("stage")
            elif latest.odometry is None:
                if options.mode == "control":
                    raise RobotError(
                        "The robot reports no odometry: the policy steers the base by it. Run it with --no-base."
                    )
                if not options.allow_missing_checks:
                    raise RobotError(
                        "The robot reports no odometry: the base would drive without the stage and path checks."
                        " Run it with --no-base, or pass --allow-missing-checks to drive the base without them."
                    )
                missing += ["stage", "base_tracking"]
        return missing

    def _start_question(self, options: DanceOptions, motion: DanceMotion, duration: float, not_checked: str) -> str:
        """The question before a playback or control: how long, how fast, from where and where the base goes."""
        speed, start = options.speed_scale, options.start_time
        question = f"Start the {options.mode} of {duration:.1f} s at speed {speed:g}?"
        if start > 0.0:
            # the robot waits at the start posture: a start inside the motion begins from rest
            joint_speed = np.abs(motion.joint_vel[_frames(motion, start, start + 0.5 * speed)]).max(axis=0) * speed
            index = int(np.argmax(joint_speed / self.contract.velocity_limit))
            question += (
                f" It starts {start:g} s into the motion, from rest; in the first 0.5 s"
                f" '{self.contract.joint_names[index]}' moves at up to {joint_speed[index]:.2f} rad/s"
                f" ({joint_speed[index] / self.contract.velocity_limit[index]:.0%} of its command limit)."
            )
        if options.use_base:
            path = motion.base_pose[_frames(motion, start, start + duration * speed), :2]
            distance = np.hypot(path[:, 0], path[:, 1])
            far = int(distance.argmax())
            x, y = path[far]
            question += (
                f" The base will drive up to {distance[far]:.2f} m from here (farthest {abs(x):.2f} m"
                f" {'ahead' if x >= 0.0 else 'back'}, {abs(y):.2f} m {'left' if y >= 0.0 else 'right'})."
            )
        else:
            question += " The base stays still."
        return question + not_checked

    # -- the run

    def run(self, options: DanceOptions) -> DanceResult:
        """Run one stage and return its result, also kept in :attr:`last_result`.

        Options that do not fit raise :class:`ValueError` (:meth:`check_options`), and checks the robot cannot
        provide raise :class:`RobotError` unless ``allow_missing_checks`` lets the run go without them, before
        anything is done or recorded. From then on every way the run ends leaves a record; an exception is recorded
        as outcome ``error`` and raised again. Ctrl-C, SIGTERM and SIGHUP end the run as outcome ``interrupted``
        (see :mod:`.stop_signals`); the handlers of the calling program are put back when the run returns.
        """
        self.last_result = None
        self.check_options(options)
        with StopSignals() as signals:
            return self._run(options, signals)

    def _run(self, options: DanceOptions, signals: StopSignals) -> DanceResult:
        contract, io, safety = self.contract, self.io, options.safety
        # a start inside the motion follows the path from where the robot stands; from 0 the motion is used as is
        motion = self.motion if options.start_time == 0.0 else rebase_motion(self.motion, options.start_time)
        disabled_checks = self._missing_checks(options)
        not_checked = (
            f" Not checked: {', '.join(_CHECK_NAMES[name] for name in disabled_checks)}." if disabled_checks else ""
        )
        sends = options.mode != "dry-run"
        moves = options.mode in ("playback", "control")
        speed = options.speed_scale
        period = 1.0 / contract.rate
        decision_every = max(1, int(round(contract.rate / contract.decision_rate)))
        duration = self._wall_duration(options)
        steps = int(round(duration * contract.rate))
        lower, upper = self._limits(safety)
        speed_limit = safety.joint_speed_factor * contract.urdf_velocity_limit
        slip_limit = safety.schedule_slip_limit()
        if not math.isfinite(slip_limit):
            # an infinite --max-loop-delay stays accepted, but the schedule stop it turns off must not go unsaid
            self._say(
                "warning: no schedule stop: --max-loop-delay is infinite and so is the default of --max-schedule-slip."
            )
        trajectory = TrajectoryPolicy(motion, contract, options.lead_time, options.base_feedback_gain)
        metadata = {
            "mode": options.mode,
            "options": asdict(options),
            "bundle": {
                "directory": str(contract.directory),
                "contract_sha256": contract.sha256,
                "task": contract.task,
                "base_velocity_source": contract.policy.base_velocity_source if contract.policy is not None else None,
            },
            "robot_model": io.robot_model,
            "motion": {"duration_s": motion.duration, "metadata": motion.metadata},
            "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        # written after the keys records had before (see _finish)
        start_record = {
            "disabled_checks": disabled_checks,
            # where the odometry origin (the robot at the start) lies in the motion's frame
            "base_origin": self.motion.sample(self.motion.base_pose, options.start_time).tolist()
            if options.start_time > 0.0
            else [0.0, 0.0, 0.0],
            "start_posture_error_rad": None,
            "schedule_slip_limit_s": slip_limit,
        }

        # whatever ends the run from here on is recorded; a run that ends without saying why was cut short
        outcome, reason = "error", "the run did not finish"
        log = DanceLog(
            self.log_root / time.strftime(f"%Y%m%d_%H%M%S_dance-{options.mode}"),
            steps,
            contract.joint_names,
            action_size=len(contract.joint_names) + 3,
        )
        self._recorder = recorder = None
        audio = None
        joint_target = None
        changed_parameters: list[str] = []
        cleanup_errors: list[str] = []
        failure: Exception | None = None
        try:
            snapshot = io.wait_for_state()
            start_q = motion.sample(motion.joint_pos, options.start_time)
            head_mask = np.array([name.startswith("head_") for name in contract.joint_names])
            start_robot = self._robot_order(
                np.clip(start_q, lower[io.dance_ids], upper[io.dance_ids]), snapshot.position
            )
            if options.record_states:
                # room for the posture move, the dance and the stop at up to 500 states per second
                seconds = options.posture_duration + duration + 20.0
                self._recorder = recorder = StateRecorder(io.robot_joint_names, int(seconds * 500))
                io.recorder = recorder
                recorder.start("idle")
            if sends:
                problems = io.control_readiness(options.power, options.servo)
                if problems and options.bring_up:
                    if not self._ask("Power on, servo on and enable the control manager?"):
                        raise _Declined("bring-up declined")
                    io.bring_up(options.power, options.servo, options.reset_fault)
                    problems = io.control_readiness(options.power, options.servo)
                if problems:
                    raise RobotError("The robot is not ready: " + "; ".join(problems))
                if options.apply_cutoff_frequency and contract.cutoff_frequency is not None:
                    # named before the call: a refused change may still need restoring
                    changed_parameters.append(CUTOFF_FREQUENCY_PARAMETER)
                    io.set_parameter_temporarily(CUTOFF_FREQUENCY_PARAMETER, str(contract.cutoff_frequency))
                if options.move_to_start:
                    if not self._ask(
                        f"Move torso, arms and head to the start posture in {options.posture_duration:g} s?"
                        + not_checked
                    ):
                        raise _Declined("posture move declined")
                    if not math.isfinite(start_robot[io.dance_ids].sum()):
                        raise SafetyViolation("not_finite", "The start posture of the motion is not finite.")
                    if recorder is not None:
                        recorder.set_phase("posture")
                    sent = self._now()
                    io.move_to_posture(
                        start_robot,
                        options.posture_duration,
                        check=lambda s: self._check_posture_move(s, safety, sent),
                    )
                # the newest state rather than the next one: a wait here would shift the dance against the states
                latest = io.snapshot()
                age = self._now() - latest.received
                if age > safety.max_state_age:
                    raise SafetyViolation("stale_state", f"The newest robot state is {age * 1000:.0f} ms old.")
                error, joint = self._start_posture_error(latest.position, start_robot)
                start_record["start_posture_error_rad"] = round(error, 5)
                self._check_start_posture(error, joint, safety, "posture_move" if options.move_to_start else "no_move")
                if moves and not self._ask(self._start_question(options, motion, duration, not_checked)):
                    raise _Declined(f"{options.mode} declined")
                io.reset_odometry()
            if options.audio and moves:
                command = [
                    "ffplay",
                    "-nodisp",
                    "-autoexit",
                    "-loglevel",
                    "error",
                    "-ss",
                    f"{options.audio_song_time + options.start_time:.3f}",
                    options.audio,
                ]
                audio = subprocess.Popen(command, stdin=subprocess.DEVNULL)
                metadata["audio_command"] = shlex.join(command)
                self._sleep(options.audio_latency)
            gc.collect()
            gc.disable()
            snapshot = io.wait_for_state()
            # the state the stream opens from: the robot may have been moved while the question waited
            error, joint = self._start_posture_error(snapshot.position, start_robot)
            start_record["start_posture_error_rad"] = round(error, 5)
            if sends:
                self._check_start_posture(error, joint, safety, "stream_open")
            elif error > safety.max_start_posture_error:
                self._say(
                    f"note: joint '{joint}' is {error:.3f} rad from the start posture; hold, playback and control move"
                    " there first (with --no-move-to-start they stop on [posture])."
                )
            if recorder is not None:
                recorder.set_phase("dance")
            if sends:
                io.open_stream()
            joint_target = snapshot.position.copy()
            se2 = np.zeros(3)
            last_action = np.zeros(len(contract.joint_names) + 3, dtype=np.float32)
            # the policy's base velocity: the odometry difference since the pose of the previous decision, kept in
            # these buffers (odometry_velocity_body); NaN time: no pose kept yet
            previous_odometry, previous_odometry_time = np.zeros(3), math.nan
            base_velocity_b = np.zeros(3)
            motion_time_velocity = np.zeros(3)
            smooth = options.mode == "control" and contract.target_interpolation == "smooth"
            smooth_base = options.mode == "control" and contract.se2_reference_interpolation == "smooth"
            n_joints = len(contract.joint_names)
            previous_correction = np.zeros(n_joints)
            new_correction = np.zeros(n_joints)
            previous_base_correction = np.zeros(3)
            new_base_correction = np.zeros(3)
            decision_step = 0
            # one per run: it holds the run's motion (re-based for a start inside it) and its observation buffer
            builder = DanceObservationBuilder(contract, motion) if options.mode == "control" else None

            def interpolated_correction(at_step: int) -> np.ndarray:
                fraction = min(max((at_step - decision_step) / decision_every, 0.0), 1.0)
                return previous_correction + fraction * (new_correction - previous_correction)

            def interpolated_base_correction(at_step: int) -> np.ndarray:
                fraction = min(max((at_step - decision_step) / decision_every, 0.0), 1.0)
                return previous_base_correction + fraction * (new_base_correction - previous_base_correction)

            # wall time, compute time, send time and schedule slip of the step (DanceLog.TIMING); NaN where not
            # measured: no send in a dry run, no slip in step 0. Filled in place: the loop allocates no array for it
            timing = np.full(len(DanceLog.TIMING), np.nan)
            start = self._now()
            next_step = start
            slip_anchor = math.nan  # the tick of step 1
            for step in range(steps):
                faulthandler.dump_traceback_later(_STALL_TIME, file=sys.stderr)
                tick = self._now()
                snapshot = io.snapshot()
                lateness = tick - next_step
                if step > 0 and lateness > safety.max_loop_delay:
                    raise SafetyViolation("loop_delay", f"The control step is {lateness * 1000:.0f} ms late.")
                # The loop starts the next step at once after an overrun, so lateness misses time lost inside steps;
                # the slip against the clock of step 1 does not. Step 0 (the stream's first send, the first inference)
                # is not held against the clock.
                if step == 1:
                    slip_anchor = tick
                slip = tick - slip_anchor - (step - 1) * period if step > 0 else math.nan
                if slip > slip_limit:
                    raise SafetyViolation(
                        "loop_delay",
                        f"The dance is {slip * 1000:.0f} ms behind its clock (allowed: {slip_limit * 1000:.0f} ms).",
                    )
                timing[0], timing[3] = tick - start, slip
                age = tick - snapshot.received
                self._check_state(snapshot, age, safety, speed_limit, sends)
                t = options.start_time + step * period * options.speed_scale
                odometry = snapshot.odometry
                reference_base = motion.sample(motion.base_pose, t)
                base_error = float("nan")
                if moves:
                    # without the base only the stage check applies: the path is not followed
                    base_error = self._check_base(odometry, reference_base if options.use_base else None, safety)

                if options.mode == "hold":
                    targets, se2 = start_q, np.zeros(3)
                elif options.mode == "control":
                    if step % decision_every == 0:
                        if odometry is not None:
                            elapsed = snapshot.received - previous_odometry_time
                            if elapsed > 0.0:
                                odometry_velocity_body(odometry, previous_odometry, elapsed, base_velocity_b)
                            # Decision 0 only keeps its pose and observes zero: the robot starts at rest, and a state
                            # from before the stream opened can hold a pose from before the odometry reset. A decision
                            # without a newer state keeps the velocity and the pose it was measured from.
                            if elapsed > 0.0 or math.isnan(elapsed):
                                previous_odometry[:] = odometry
                                previous_odometry_time = snapshot.received
                        t_command = t + decision_every * period * speed
                        if options.use_base:
                            # base speed in motion time, the clock the policy was trained on
                            seen_pose = odometry if odometry is not None else np.zeros(3)
                            seen_velocity = np.divide(base_velocity_b, speed, out=motion_time_velocity)
                        else:
                            seen_pose = motion.sample(motion.base_pose, t_command)
                            seen_velocity = motion.sample(motion.base_vel_b, t_command)
                        observation = builder.build(t_command, seen_pose, seen_velocity, last_action)
                        action = np.asarray(self.policy(observation), dtype=np.float64)
                        if not np.all(np.isfinite(action)):
                            raise SafetyViolation("not_finite", "The policy returned values that are not finite.")
                        last_action[:] = action
                        n = len(contract.joint_names)
                        ramp = (
                            min(1.0, step * period / options.policy_ramp_time) if options.policy_ramp_time > 0 else 1.0
                        )
                        correction = ramp * speed * contract.policy.joint_scale * action[:n]
                        # smooth: interpolate from the correction streamed until now (as training does)
                        previous_correction = interpolated_correction(step)
                        previous_base_correction = interpolated_base_correction(step)
                        new_correction, decision_step = correction, step
                        new_base_correction = ramp * contract.policy.base_scale * action[n:]
                        targets = motion.sample(motion.joint_pos, t_command) + correction
                        reference_velocity = motion.sample(motion.base_vel_b, t_command)
                        se2 = speed * (reference_velocity + new_base_correction)
                    if smooth:
                        lead_time = decision_every * period * speed
                        targets = motion.sample(motion.joint_pos, t + lead_time) + interpolated_correction(step)
                    if smooth_base:
                        # the reference velocity of this step's own motion time (as training does)
                        se2 = speed * (motion.sample(motion.base_vel_b, t) + interpolated_base_correction(step))
                else:  # playback and dry-run compute the playback commands
                    targets = trajectory.joint_targets(t, speed)
                    se2 = trajectory.base_velocity(t, speed, odometry)
                if not options.use_base:
                    se2 = np.zeros(3)

                if options.freeze_head:
                    targets = np.where(head_mask, start_q, targets)
                robot_targets = self._robot_order(targets, snapshot.position)
                np.clip(robot_targets, lower, upper, out=robot_targets)
                lead = contract.max_target_lead
                ids = io.dance_ids
                robot_targets[ids] = np.clip(
                    robot_targets[ids], snapshot.position[ids] - lead, snapshot.position[ids] + lead
                )
                se2 = np.clip(se2, -contract.se2_velocity_limit, contract.se2_velocity_limit)
                se2 = limit_wheel_speed(se2, contract.raw["control"]["se2"])
                clearance = self._check_clearance(snapshot.position, safety)
                # one sum and no new array: NaN from any source (odometry, policy, motion) shows in it, and clipping
                # and the wheel limit let NaN through
                if sends and not math.isfinite(robot_targets.sum() + se2.sum()):
                    raise SafetyViolation("not_finite", "A command to be sent is not finite.")
                computed = self._now()
                timing[1] = computed - tick
                if sends:
                    if moves:
                        io.send_dance(robot_targets, se2)
                    else:
                        io.send_dance(robot_targets, np.zeros(3))
                    timing[2] = self._now() - computed
                joint_target = robot_targets
                log.add(
                    (step * period, lateness, age, t, clearance, base_error),
                    odometry if odometry is not None else np.full(3, np.nan),
                    reference_base,
                    se2,
                    snapshot.position[ids],
                    snapshot.reference[ids],
                    robot_targets[ids],
                    motion.sample(motion.joint_pos, t),
                    last_action if options.mode == "control" else np.full(len(last_action), np.nan),
                    timing,
                )
                next_step += period
                wait = next_step - self._now()
                if wait > 0:
                    self._sleep(wait)
                elif -wait > period:
                    next_step = self._now()
            outcome, reason = "completed", ""
        # only assignments until begin_shutdown(): a signal during a print or a traceback here would escape the run
        except _Declined as declined:
            outcome, reason = "declined", str(declined)
        except KeyboardInterrupt:
            outcome, reason = "interrupted", "interrupted"
        except SafetyViolation as error:
            outcome, reason = "stopped", str(error)
        except Exception as error:
            outcome, reason, failure = "error", f"{type(error).__name__}: {error}", error
            raise
        finally:
            # from here on signals are swallowed and a hanging step says where it hangs
            signals.begin_shutdown()
            _watch_for_hang(_SHUTDOWN_STALL_TIME)
            try:
                gc.enable()
                if outcome == "stopped":
                    self._say(f"stopped: {reason}")
                if recorder is not None:
                    recorder.set_phase("stop")
                if sends:

                    def stop_base() -> None:
                        # the stop is a command too: after a [not_finite] state it holds the joints at the last
                        # targets sent, and with none finite the cancel alone stops the stream
                        latest = io.snapshot()
                        candidates = (latest.position if latest is not None else None, joint_target)
                        hold = next((q for q in candidates if q is not None and np.isfinite(q).all()), None)
                        if hold is not None:
                            io.stop_base(hold)

                    def restore_parameters() -> list[str]:
                        refused = io.restore_parameters()
                        if refused:
                            self._say(f"warning: could not restore robot parameters: {refused}")
                        return refused

                    self._guarded("stop the base", stop_base, None, cleanup_errors)
                    metadata["controller_idle_after_cancel"] = self._guarded(
                        "cancel the stream", io.cancel_stream, False, cleanup_errors
                    )
                    # if restoring raises, every parameter the run changed counts as not restored
                    metadata["parameters_not_restored"] = self._guarded(
                        "restore the parameters", restore_parameters, changed_parameters, cleanup_errors
                    )
                if audio is not None:

                    def stop_music() -> None:
                        if audio.poll() is None:
                            audio.terminate()

                    self._guarded("stop the music", stop_music, None, cleanup_errors)
                if recorder is not None:
                    self._sleep(0.5)  # the base and the joints coming to rest
                self.last_result = self._finish(log, metadata, outcome, reason, cleanup_errors, failure, start_record)
            finally:
                faulthandler.cancel_dump_traceback_later()
        return self.last_result

    def _finish(
        self,
        log: DanceLog,
        metadata: dict,
        outcome: str,
        reason: str,
        cleanup_errors: list[str],
        failure: Exception | None,
        start_record: dict,
    ) -> DanceResult:
        metadata["outcome"] = {"result": outcome, "reason": reason}
        # detached first: no state may arrive in the record while it is written, nor after a failed write
        recorder, self._recorder = self._recorder, None
        if recorder is not None:
            recorder.stop()
            self.io.recorder = None
            metadata["state_record"] = {"states": recorder.count, "dropped": recorder.dropped}
        # after the keys records had before, so older records and new ones line up
        metadata["cleanup_errors"] = cleanup_errors
        metadata.update(start_record)
        if failure is not None:
            metadata["error"] = {
                "type": type(failure).__name__,
                "message": str(failure),
                "traceback": "".join(traceback.format_exception(failure)),
            }
        _watch_for_hang(_SHUTDOWN_STALL_TIME)
        directory = log.write(metadata)
        if recorder is not None:
            limit = self.contract.velocity_limit
            recorder.write(
                directory / "state.npz",
                {
                    "dance_joint_names": np.array(self.contract.joint_names),
                    "dance_ids": np.asarray(self.io.dance_ids),
                    "command_velocity_limit": np.asarray(limit),
                    "urdf_velocity_limit": np.asarray(self.contract.urdf_velocity_limit),
                    "command_acceleration_limit": np.asarray(self.contract.acceleration_limit),
                },
            )
        if failure is None:
            self._say(f"{outcome}{': ' + reason if reason else ''}; record: {directory}")
        else:
            # the error goes on to the caller, which reports it: one error line for the operator
            self._say(f"record: {directory}")
        return DanceResult(outcome, reason, directory, log.summary(), list(cleanup_errors))


def _timing_stats(seconds: np.ndarray) -> dict | None:
    """Median, 99th percentile and largest of the finite values, in ms (Reach's ``RunLog.summary`` figures); None
    without any."""
    values = 1000.0 * seconds[np.isfinite(seconds)]
    if values.size == 0:
        return None
    return {
        "median": round(float(np.median(values)), 4),
        "p99": round(float(np.percentile(values, 99)), 4),
        "max": round(float(values.max()), 4),
    }


class DanceLog:
    """Preallocated table of control steps of a dance, written as ``steps.csv`` and ``run.json``."""

    SCALARS = ("time", "step_lateness", "state_age", "motion_time", "link_distance", "base_error")
    TIMING = ("wall_time", "compute_time", "send_time", "schedule_slip")
    """Last columns, after ``action_*`` so the columns of older records keep their positions [s]: time since step 0
    began, from the step's start to its send, of the send (NaN without one), and how far the step started behind
    the clock of step 1 (NaN in step 0). ``time`` stays the step's place on the clock.

    A stop ends the run before its step is logged: the slip that stopped it shows only in the reason, and the
    interval from step 0 to 1 in ``step_period_ms`` holds the first inference that the slip does not count."""

    def __init__(self, directory: Path, max_steps: int, joint_names: tuple[str, ...], action_size: int = 0):
        self.directory = directory
        self.columns = [
            *self.SCALARS,
            *(f"odometry_{a}" for a in ("x", "y", "yaw")),
            *(f"reference_{name}" for name in BASE_DOF_NAMES),
            *(f"se2_{a}" for a in ("vx", "vy", "wz")),
            *(f"q_{name}" for name in joint_names),
            *(f"controller_{name}" for name in joint_names),
            *(f"target_{name}" for name in joint_names),
            *(f"qref_{name}" for name in joint_names),
            *(f"action_{i}" for i in range(action_size)),
            *self.TIMING,
        ]
        self._index = {name: i for i, name in enumerate(self.columns)}
        self._rows = np.full((max(max_steps, 1), len(self.columns)), np.nan)
        self.count = 0

    def add(self, scalars, *vectors) -> None:
        if self.count >= len(self._rows):
            return
        row, offset = self._rows[self.count], len(scalars)
        row[:offset] = scalars
        for vector in vectors:
            row[offset : offset + len(vector)] = vector
            offset += len(vector)
        self.count += 1

    def block(self, prefix: str) -> np.ndarray:
        return self._rows[: self.count, [i for name, i in self._index.items() if name.startswith(prefix)]]

    def summary(self) -> dict:
        if self.count == 0:
            return {"steps": 0}
        rows = self._rows[: self.count]
        finite = lambda v: v[np.isfinite(v)]  # noqa: E731
        lateness = finite(rows[:, self._index["step_lateness"]])
        base_error = finite(rows[:, self._index["base_error"]])
        slip = finite(rows[:, self._index["schedule_slip"]])
        tracking = np.abs(self.block("qref_") - self.block("q_"))
        return {
            "steps": self.count,
            "duration_s": round(float(rows[-1, 0]), 3),
            "step_lateness_ms_p99": round(1000.0 * float(np.percentile(lateness, 99)), 2) if lateness.size else None,
            "reference_tracking_error_deg": {
                "mean": round(math.degrees(float(np.nanmean(tracking))), 2),
                "max": round(math.degrees(float(np.nanmax(tracking))), 2),
            },
            "base_error_m": {"mean": round(float(base_error.mean()), 3), "max": round(float(base_error.max()), 3)}
            if base_error.size
            else None,
            "min_link_distance_m": round(float(np.nanmin(rows[:, self._index["link_distance"]])), 4)
            if np.isfinite(rows[:, self._index["link_distance"]]).any()
            else None,
            "step_period_ms": _timing_stats(np.diff(rows[:, self._index["wall_time"]])),
            "compute_time_ms": _timing_stats(rows[:, self._index["compute_time"]]),
            "send_time_ms": _timing_stats(rows[:, self._index["send_time"]]),
            "schedule_slip_ms_max": round(1000.0 * float(slip.max()), 2) if slip.size else None,
        }

    def write(self, metadata: dict) -> Path:
        """Write ``steps.csv`` and ``run.json`` into a directory of their own and return it (also :attr:`directory`).

        Names have a resolution of one second, and refusals and errors leave records too, so two runs can share a
        name: the later record goes to ``<name>_2``, ``<name>_3``, ... instead of overwriting the earlier one.
        """
        self.directory = self._new_directory(self.directory)
        np.savetxt(
            self.directory / "steps.csv",
            self._rows[: self.count],
            delimiter=",",
            header=",".join(self.columns),
            comments="",
            fmt="%.7g",
        )
        (self.directory / "run.json").write_text(
            json.dumps({**metadata, "summary": self.summary()}, indent=2, default=str) + "\n"
        )
        return self.directory

    @staticmethod
    def _new_directory(base: Path) -> Path:
        base.parent.mkdir(parents=True, exist_ok=True)
        number = 1
        while True:
            directory = base if number == 1 else base.with_name(f"{base.name}_{number}")
            try:
                # creating the directory claims the name: a record written at the same moment gets the next one
                directory.mkdir()
            except FileExistsError:
                number += 1
            else:
                return directory
