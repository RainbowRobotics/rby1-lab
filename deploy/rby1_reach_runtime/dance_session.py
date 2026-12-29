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
  which mostly make up for the controller's lag, times the speed; base velocities times the speed). Its base
  velocity is the odometry pose difference between decisions (``pose_difference``): a bundle whose
  ``policy.observation.base_velocity_source`` names another is refused before connecting
  (:meth:`DanceSession.check_options`).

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

A start can be scheduled: a ``start_gate`` given to :class:`DanceSession` is asked, once the questions are answered,
when control step 0 begins (:class:`ScheduledStart`). The run waits for that time, opens the stream shortly before it
and takes it as the clock of the dance, so that several robots and the music start together. Without a gate, or with
one that returns None, the dance starts as soon as the questions are answered.

What a scheduled start guarantees: no dance command leaves before the start time; a start time that has passed or is
nearer than :data:`MIN_START_LEAD` is refused (``declined``) with nothing streamed; and control step 0 begins within
``max_start_delay`` (10 ms) of the start time, or the run stops (``[loop_delay]``) before it sends anything. What it
does not guarantee: the work of step 0 itself (in control the first inference, and the stream's first send) comes
after that check, so the first command leaves later than step 0 begins; the record's ``schedule`` block says when
(``first_command_delay_s``). And time that is lost is not regained, since the commands would have to run faster than
the motion for it: a step that ends no more than a period after the next one was due is made up by the next steps
starting at once, but after a longer one the loop goes on from where it is and the dance stays that far behind its
clock (``schedule_slip``) to its end. Such a run still ends ``completed``; it is stopped only once the slip passes the
slip limit (:meth:`DanceSafetyConfig.schedule_slip_limit`, 100 ms by default).

Every run that passes its option and start checks (see :meth:`DanceSession.run`) ends the same way, whatever ends it
(the motion's end, a stop, a declined question, Ctrl-C, ``kill``, a closed terminal or an error): zero base velocity,
the stream cancelled, the robot's parameters restored and the record written (outcome ``completed``, ``stopped``,
``declined``, ``interrupted`` or ``error``). An error is raised again after its record is written.

Each control step runs the checks of :class:`DanceSafetyMonitor` on the newest state, the command law
(:class:`~.dance_command_law.DanceCommandLaw`, :class:`~.dance_command_law.JointTargetLimits`), the link distance and
command checks, the send and the record, in that order: a step that stops sends nothing.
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

from .dance_command_law import (
    DANCE_MODES,
    RUNTIME_BASE_VELOCITY_SOURCE,
    DanceCommandLaw,
    JointTargetLimits,
    TrajectoryPolicy,
)

# public names of this module that the law's module holds: the policy export and the tests import them from here
from .dance_command_law import DanceObservationBuilder as DanceObservationBuilder
from .dance_command_law import base_error_in_body as base_error_in_body
from .dance_command_law import limit_wheel_speed as limit_wheel_speed
from .dance_command_law import odometry_velocity_body as odometry_velocity_body
from .dance_contract import BASE_DOF_NAMES, DanceContract, DanceMotion
from .dance_io import DanceRobotIO, DanceSnapshot
from .kinematics import RobotKinematics
from .robot_io import CUTOFF_FREQUENCY_PARAMETER, RobotError
from .safety import SafetyViolation
from .state_recorder import StateRecorder
from .stop_signals import StopSignals

_STALL_TIME = 2.0
_SHUTDOWN_STALL_TIME = 5.0
"""Time after which a shutdown step that has not finished prints where it hangs [s]; cancelling the stream alone may
wait 2 s for the controller."""
_T = TypeVar("_T")

MIN_START_LEAD = 0.2
"""Least time from a start gate's answer to the start time it names [s]: collecting the garbage, the state the stream
opens from and opening the stream all come before step 0. A start nearer than this is refused."""
STREAM_OPEN_LEAD = 0.02
"""How long before a scheduled start time the command stream is opened [s]."""
_GC_LEAD = 0.5
"""How long before a scheduled start time the garbage is collected and its collector turned off [s]."""
_STATE_LEAD = 0.05
"""How long before a scheduled start time the run waits for the state the stream opens from [s]."""
_CLOCK_TOLERANCE = 1.0e-6
"""A wait for an instant ends this close before it [s]: what the rounding of the clock's floats leaves must not cost
one more sleep, which lasts a timer tick at least and would end late."""


class _Declined(Exception):
    """A question before the dance was answered with no; the run ends with outcome ``declined``."""


@dataclass(frozen=True)
class ScheduledStart:
    """When control step 0 of a run begins, on the clock of the session's ``now``."""

    time: float
    """Start time [s], a reading of the session's ``now`` (``time.monotonic`` unless another clock was given)."""
    info: dict = field(default_factory=dict)
    """What the scheduler wants kept with the run (a show id, the clock offset it measured, ...): copied into the
    ``schedule`` block of run.json."""


class StartCancelled(Exception):
    """Raised by a start gate: the start was called off before the stream opened; the run ends as ``declined``, with
    the exception's text as the reason."""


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
    max_start_delay: float = 0.01
    """Largest time control step 0 may begin after a scheduled start time [s]; a later step 0 stops the run on
    ``[loop_delay]`` before it sends anything: a dance that cannot begin on time does not start. The line is held
    against the instant step 0 begins. What its computation and its send take comes after the check: it is recorded
    (``first_command_delay_s`` of the record's ``schedule`` block) and counts as schedule slip from step 1 on. Used
    only with a scheduled start (:class:`ScheduledStart`); every other run has no start time to be late for."""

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


class DanceSafetyMonitor:
    """The checks that stop a dance (:class:`SafetyViolation`), on one run's thresholds and the robot's model.

    One per run: the schedule check keeps the time of step 1 as its clock, or the start time of a scheduled start
    (:meth:`schedule_start`). Without the robot's model (``kinematics`` None) the link distance is not checked and
    reads NaN.

    Args:
        safety: The run's thresholds.
        contract: The bundle's contract: joint names, URDF velocity limits and stream rate.
        dance_ids: Robot indices of the contract's joints, in contract order.
        kinematics: The robot's model (:meth:`~.dance_io.DanceRobotIO.kinematics`), or None.
        now: The clock of the states' ``received`` times [s].
    """

    def __init__(
        self,
        safety: DanceSafetyConfig,
        contract: DanceContract,
        dance_ids: np.ndarray,
        kinematics: RobotKinematics | None,
        now: Callable[[], float],
    ):
        self.safety = safety
        self._joint_names = contract.joint_names
        self._ids = dance_ids
        self._kinematics = kinematics
        self._now = now
        self._period = 1.0 / contract.rate
        self.speed_limit = safety.joint_speed_factor * contract.urdf_velocity_limit
        """Measured joint speed that stops the dance [rad/s], contract order."""
        self.slip_limit = safety.schedule_slip_limit()
        """Schedule slip that stops the dance [s]."""
        self._slip_anchor = math.nan  # the tick of step 1
        self._start_time: float | None = None
        self.start_delay = math.nan
        """How long after its scheduled start time step 0 began [s]; NaN before step 0 and without a scheduled
        start."""

    def schedule_start(self, start_time: float) -> None:
        """Hold the run against a clock that starts at ``start_time`` [s, the clock of ``now``]: step 0 belongs
        there and step ``k`` ``k`` periods later (:meth:`check_loop`)."""
        self._start_time = start_time

    def check_loop(self, step: int, tick: float, lateness: float) -> float:
        """Check the start of control step ``step`` at ``tick``, ``lateness`` after its time [s]; returns how far the
        dance is behind the clock of step 1 [s] (NaN in step 0).

        With a scheduled start (:meth:`schedule_start`) the clock is the start time instead: step 0 has a slip too,
        and one beyond ``max_start_delay`` stops the run before that step sends anything.
        """
        if step > 0 and lateness > self.safety.max_loop_delay:
            raise SafetyViolation("loop_delay", f"The control step is {lateness * 1000:.0f} ms late.")
        if self._start_time is None:
            # The loop starts the next step at once after an overrun, so lateness misses time lost inside steps;
            # the slip against the clock of step 1 does not. Step 0 (the stream's first send, the first inference)
            # is not held against the clock.
            if step == 1:
                self._slip_anchor = tick
            slip = tick - self._slip_anchor - (step - 1) * self._period if step > 0 else math.nan
        else:
            # the others start by the same clock (robots, the music): time lost in step 0 counts as well
            slip = tick - self._start_time - step * self._period
            if step == 0:
                self.start_delay = slip
                if slip > self.safety.max_start_delay:
                    raise SafetyViolation(
                        "loop_delay",
                        f"The dance would start {slip * 1000:.0f} ms after its start time"
                        f" (allowed: {self.safety.max_start_delay * 1000:.0f} ms).",
                    )
        if slip > self.slip_limit:
            raise SafetyViolation(
                "loop_delay",
                f"The dance is {slip * 1000:.0f} ms behind its clock (allowed: {self.slip_limit * 1000:.0f} ms).",
            )
        return slip

    def check_state_age(self, age: float) -> None:
        """Check the age of the newest robot state [s]: a command must not come from a stream that froze."""
        if age > self.safety.max_state_age:
            raise SafetyViolation("stale_state", f"The newest robot state is {age * 1000:.0f} ms old.")

    def check_state(self, snapshot: DanceSnapshot, age: float, sends: bool) -> None:
        """Check the state a control step computes its commands from; ``sends``: the run streams commands."""
        safety, ids = self.safety, self._ids
        self.check_state_age(age)
        if not (np.all(np.isfinite(snapshot.position)) and np.all(np.isfinite(snapshot.velocity))):
            raise SafetyViolation("not_finite", "The robot state contains values that are not finite.")
        ratio = np.abs(snapshot.velocity[ids]) / self.speed_limit
        if ratio.max() > 1.0:
            index = int(ratio.argmax())
            name = self._joint_names[index]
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
                name = self._joint_names[int(error.argmax())]
                raise SafetyViolation("tracking", f"Joint '{name}' is {error.max():.3f} rad from its reference.")
        if sends and snapshot.manager_state != "Enabled":
            raise SafetyViolation("control_manager", f"The control manager is {snapshot.manager_state}.")

    def check_clearance(self, position: np.ndarray) -> float:
        """Smallest link distance at ``position`` (robot order) [m]; NaN without the robot's model."""
        if self._kinematics is None:
            return float("nan")
        distance, a, b = self._kinematics.nearest_links(position)
        if distance < self.safety.min_link_distance:
            raise SafetyViolation("self_collision", f"Links '{a}' and '{b}' are {distance * 100:.1f} cm apart.")
        return distance

    def check_base(self, odometry: np.ndarray | None, reference: np.ndarray | None) -> float:
        """Stage check of the odometry and, given the reference pose the base follows, the path checks.

        Returns the distance to the path [m]; NaN without odometry or without a path (the base kept still).
        """
        safety = self.safety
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

    def check_command(self, robot_targets: np.ndarray, se2: np.ndarray) -> None:
        """Check the commands a step is about to send."""
        # one sum and no new array: NaN from any source (odometry, policy, motion) shows in it, and clipping and the
        # wheel limit let NaN through
        if not math.isfinite(robot_targets.sum() + se2.sum()):
            raise SafetyViolation("not_finite", "A command to be sent is not finite.")

    def start_posture_error(self, position: np.ndarray, start_robot: np.ndarray) -> tuple[float, str]:
        """Largest distance of a dance joint from the start posture (both in robot order) [rad] and that joint."""
        ids = self._ids
        error = np.abs(position[ids] - start_robot[ids])
        index = int(error.argmax())
        return float(error[index]), self._joint_names[index]

    def check_start_posture_target(self, start_robot: np.ndarray) -> None:
        """Check the posture the robot is about to be moved to (robot order)."""
        if not math.isfinite(start_robot[self._ids].sum()):
            raise SafetyViolation("not_finite", "The start posture of the motion is not finite.")

    def check_start_posture(
        self, error: float, joint: str, when: Literal["posture_move", "no_move", "stream_open"]
    ) -> None:
        """Raise ``[posture]`` for a stream that would open farther than allowed from the start posture: the
        controller would cross the gap at the command limits.

        ``when`` names the check, so the message points at the cause: the end of the posture move, a run with
        ``--no-move-to-start``, or the state the stream opens from (the robot moved after the first check).
        """
        safety = self.safety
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

    def check_posture_move(self, snapshot: DanceSnapshot, sent: float) -> None:
        """Checks while the robot moves to the start posture: a frozen state stream or a fault must not let it
        run blind until it times out.

        The control manager is judged only on states that arrived after ``sent``, the time the move was sent: a
        bring-up enables it over RPC, and the newest state can still be one from before.
        """
        self.check_state_age(self._now() - snapshot.received)
        if snapshot.received > sent and snapshot.manager_state != "Enabled":
            raise SafetyViolation("control_manager", f"The control manager is {snapshot.manager_state}.")
        self.check_clearance(snapshot.position)


class DanceSession:
    """Runs one dance stage against a robot (or the vendor simulator, or the fake robot of the tests).

    Args:
        start_gate: Asked once per run, after the questions and in every mode, when control step 0 begins. It may
            block (the state record pauses meanwhile) and returns a :class:`ScheduledStart`, or None to start at
            once; raising :class:`StartCancelled` ends the run as ``declined``. None: no gate, the run starts at once.
        on_phase: Told the name of each phase of a run as it begins: ``bring_up_question``, ``posture_question``,
            ``posture``, ``start_question``, ``waiting`` (the start gate is asked), ``countdown`` (the start time is
            known), ``dance`` (right before the stream opens; with a scheduled start about 50 ms before its time)
            and ``stop`` (the shutdown begins). A question's phase comes right before its question. Never called
            from the control loop; an exception it raises is dropped. The phases of the state record are the
            recorder's own (:data:`~.state_recorder.PHASES`): there ``dance`` begins with step 0, which with a
            scheduled start is the start time, and the wait for that time is ``countdown``.
    """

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
        start_gate: Callable[[], ScheduledStart | None] | None = None,
        on_phase: Callable[[str], None] | None = None,
    ):
        self.io, self.contract, self.policy = io, contract, policy
        self.motion = contract.load_motion()
        self.log_root = Path(log_root)
        self._now, self._sleep, self._report, self._confirm = now, sleep, report, confirm
        self._start_gate, self._on_phase = start_gate, on_phase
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

    def _announce(self, phase: str, dropped: type[BaseException] = Exception) -> None:
        """Tell ``on_phase`` that ``phase`` begins. What it raises is dropped: the listener must not change the run.

        A :class:`KeyboardInterrupt` passes, since that is how a stop signal ends the run (:mod:`.stop_signals`); the
        shutdown, where signals are swallowed, drops everything (``dropped=BaseException``).
        """
        if self._on_phase is None:
            return
        with contextlib.suppress(dropped):
            self._on_phase(phase)

    def _scheduled_start(self) -> dict | None:
        """Ask the start gate when step 0 begins and return the run's ``schedule`` record, with the start time [s]
        as ``start_time_s``; None without a gate and when the gate names no time.

        The gate waits for the go of whoever schedules the start, as long as a question waits for its answer: the
        state record pauses meanwhile, as in :meth:`_ask`.
        """
        if self._start_gate is None:
            return None
        self._announce("waiting")
        recorder = self._recorder
        if recorder is not None:
            recorder.stop()
        try:
            scheduled = self._start_gate()
        except StartCancelled as cancelled:
            raise _Declined(str(cancelled) or "start cancelled") from None
        finally:
            if recorder is not None:
                recorder.resume()
        if scheduled is None:
            return None
        # the delays and the stream's lead are filled in as far as the run gets
        record = {
            "start_time_s": float(scheduled.time),
            "step0_delay_s": None,
            "first_command_delay_s": None,
            "stream_opened_before_s": None,
        }
        # the scheduler's notes never replace what the run measured; keys as JSON takes them
        record.update((str(key), value) for key, value in scheduled.info.items() if str(key) not in record)
        return record

    def _sleep_until(self, instant: float) -> None:
        """Sleep until the session's clock reads ``instant`` [s]; returns at once if it already does.

        A sleep that returns early is slept again, so nothing after it begins early. One that ends late is not made
        up for: the caller holds what follows against the clock.
        """
        while (wait := instant - self._now()) > _CLOCK_TOLERANCE:
            self._sleep(wait)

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

    def check_options(self, options: DanceOptions, state_rate: float | None = None) -> None:
        """Raise :class:`ValueError` for options that do not fit the bundle, the robot's model name or each other,
        for a run of less than one control step, for safety thresholds that are NaN or would turn a new check off,
        and for values with which no run can succeed (a posture move of no time, a stage of no size, ...).

        ``state_rate`` is the rate :meth:`open` will be given [Hz], for a caller that has one to check; None
        leaves it to the default.

        Needs no connection: ``run_dance`` calls it before connecting, :meth:`run` before anything else. It is
        the one place of these rules: whoever starts dance processes (``show_agent.py``) asks it too.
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
        if options.audio and self._start_gate is not None:
            # --audio starts its player when the questions are answered, not at the start time
            raise ValueError("A scheduled start plays no music itself: leave out --audio; its scheduler plays it.")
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
        # The move is sent to the robot as it is, and its time is part of the room the state record gets, with
        # or without the move.
        if options.move_to_start and not 0.0 < options.posture_duration < math.inf:
            raise ValueError("--posture-duration must be more than 0 and finite.")
        if not 0.0 <= options.posture_duration < math.inf:
            raise ValueError("--posture-duration must be at least 0 and finite.")
        if not 0.0 <= options.lead_time < math.inf:
            raise ValueError("--lead-time must be at least 0 and finite.")
        # 0 would be taken for "the default" further down, and at no other of these rates a state ever arrives
        if state_rate is not None and not 0.0 < state_rate < math.inf:
            raise ValueError("--state-rate must be more than 0 and finite.")
        safety = options.safety
        for name, value in asdict(safety).items():
            # None is a threshold left to its default
            if value is not None and np.isnan(value).any():
                raise ValueError(f"--{name.replace('_', '-')} is not a number.")
        # a robot is never inside a stage of no size, and never on time for a limit of none: the first step of
        # every run would be its stop (infinite is "no such limit" and stays a choice)
        if not all(value > 0.0 for value in safety.stage_half_size):
            raise ValueError("--stage-half-size must be more than 0 in x and y.")
        for name in ("max_loop_delay", "max_state_age"):
            if not getattr(safety, name) > 0.0:
                raise ValueError(f"--{name.replace('_', '-')} must be more than 0.")
        # beyond these the start posture gate, the heading stop, the schedule stop and the refusal of a late
        # scheduled start would be off without a word
        for name in ("max_start_posture_error", "max_base_yaw_error", "max_schedule_slip", "max_start_delay"):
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
        period = 1.0 / contract.rate
        duration = self._wall_duration(options)
        steps = int(round(duration * contract.rate))
        lower, upper = self._limits(safety)
        monitor = DanceSafetyMonitor(safety, contract, io.dance_ids, self.kinematics, self._now)
        if not math.isfinite(monitor.slip_limit):
            # an infinite --max-loop-delay stays accepted, but the schedule stop it turns off must not go unsaid
            self._say(
                "warning: no schedule stop: --max-loop-delay is infinite and so is the default of --max-schedule-slip."
            )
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
            # what the bundle was made for, what the robot said and what the operator said, so that a run on a robot
            # that reports no version can be traced to the statement it relied on
            "robot_model_version": {
                "bundle": contract.robot_model_version,
                "robot": io.robot_model_version,
                "reported": io.reported_model_version,
                "stated": io.stated_model_version,
            },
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
            "schedule_slip_limit_s": monitor.slip_limit,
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
        schedule: dict | None = None
        joint_target = None
        changed_parameters: list[str] = []
        cleanup_errors: list[str] = []
        failure: Exception | None = None
        try:
            snapshot = io.wait_for_state()
            law = DanceCommandLaw(
                contract,
                motion,
                options.mode,
                speed_scale=options.speed_scale,
                start_time=options.start_time,
                use_base=options.use_base,
                freeze_head=options.freeze_head,
                trajectory=TrajectoryPolicy(motion, contract, options.lead_time, options.base_feedback_gain),
                policy=self.policy,
                policy_ramp_time=options.policy_ramp_time,
            )
            joint_limits = JointTargetLimits(lower, upper, io.dance_ids, contract.max_target_lead)
            start_q = law.start_position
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
                    self._announce("bring_up_question")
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
                    self._announce("posture_question")
                    if not self._ask(
                        f"Move torso, arms and head to the start posture in {options.posture_duration:g} s?"
                        + not_checked
                    ):
                        raise _Declined("posture move declined")
                    monitor.check_start_posture_target(start_robot)
                    if recorder is not None:
                        recorder.set_phase("posture")
                    self._announce("posture")
                    sent = self._now()
                    io.move_to_posture(
                        start_robot,
                        options.posture_duration,
                        check=lambda s: monitor.check_posture_move(s, sent),
                    )
                # the newest state rather than the next one: a wait here would shift the dance against the states
                latest = io.snapshot()
                monitor.check_state_age(self._now() - latest.received)
                error, joint = monitor.start_posture_error(latest.position, start_robot)
                start_record["start_posture_error_rad"] = round(error, 5)
                monitor.check_start_posture(error, joint, "posture_move" if options.move_to_start else "no_move")
                if moves:
                    self._announce("start_question")
                if moves and not self._ask(self._start_question(options, motion, duration, not_checked)):
                    raise _Declined(f"{options.mode} declined")
                io.reset_odometry()
            schedule = self._scheduled_start()
            start_at = None if schedule is None else schedule["start_time_s"]
            if start_at is not None:
                # what comes before step 0 needs its time, or step 0 would begin late; written so that a start time
                # that is NaN is refused too
                if not MIN_START_LEAD <= start_at - self._now() < math.inf:
                    raise _Declined("start time missed")
                monitor.schedule_start(start_at)
                if recorder is not None:
                    # the robot stands and waits: neither the posture move nor the dance
                    recorder.set_phase("countdown")
                self._announce("countdown")
                self._sleep_until(start_at - _GC_LEAD)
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
            if start_at is not None:
                self._sleep_until(start_at - _STATE_LEAD)
            snapshot = io.wait_for_state()
            # the state the stream opens from: the robot may have been moved while the question waited
            error, joint = monitor.start_posture_error(snapshot.position, start_robot)
            start_record["start_posture_error_rad"] = round(error, 5)
            if sends:
                monitor.check_start_posture(error, joint, "stream_open")
            elif error > safety.max_start_posture_error:
                self._say(
                    f"note: joint '{joint}' is {error:.3f} rad from the start posture; hold, playback and control move"
                    " there first (with --no-move-to-start they stop on [posture])."
                )
            if recorder is not None and start_at is None:
                recorder.set_phase("dance")
            self._announce("dance")
            if start_at is not None:
                self._sleep_until(start_at - STREAM_OPEN_LEAD)
                # the last point at which nothing was sent and no stream is open
                if self._now() > start_at:
                    raise _Declined("start time missed")
            if sends:
                io.open_stream()
                if schedule is not None:
                    schedule["stream_opened_before_s"] = round(start_at - self._now(), 6)
            # the last joint targets streamed, which the stop holds if the state is not finite: the law's buffers
            # already hold the next step's when that step stops before its send
            joint_target = snapshot.position.copy()
            ids = io.dance_ids
            # what a step logs without odometry or without actions, and the base command of hold: allocated once
            no_odometry, no_action, no_base = np.full(3, np.nan), np.full(len(law.last_action), np.nan), np.zeros(3)
            # wall time, compute time, send time and schedule slip of the step (DanceLog.TIMING); NaN where not
            # measured: no send in a dry run, no slip in step 0. Filled in place: the loop allocates no array for it
            timing = np.full(len(DanceLog.TIMING), np.nan)
            if start_at is None:
                start = self._now()
            else:
                # step 0 belongs at the start time whenever the wait for it ends: what it ends late shows as the
                # delay of step 0, which the monitor checks before anything is sent
                self._sleep_until(start_at)
                start = start_at
                if recorder is not None:
                    # the dance phase of the state record is the dance, as in a run that starts at once: a reader
                    # takes its first state as motion time 0, and the wait for the start time is not motion
                    recorder.set_phase("dance")
            next_step = start
            for step in range(steps):
                faulthandler.dump_traceback_later(_STALL_TIME, file=sys.stderr)
                tick = self._now()
                snapshot = io.snapshot()
                lateness = tick - next_step
                slip = monitor.check_loop(step, tick, lateness)
                timing[0], timing[3] = tick - start, slip
                age = tick - snapshot.received
                monitor.check_state(snapshot, age, sends)
                t = options.start_time + step * period * options.speed_scale
                odometry = snapshot.odometry
                reference_base = motion.sample(motion.base_pose, t)
                base_error = float("nan")
                if moves:
                    # without the base only the stage check applies: the path is not followed
                    base_error = monitor.check_base(odometry, reference_base if options.use_base else None)
                targets, se2 = law.step(step, t, snapshot)
                robot_targets = joint_limits.apply(targets, snapshot.position)
                clearance = monitor.check_clearance(snapshot.position)
                if sends:
                    monitor.check_command(robot_targets, se2)
                computed = self._now()
                timing[1] = computed - tick
                if sends:
                    io.send_dance(robot_targets, se2 if moves else no_base)
                    timing[2] = self._now() - computed
                joint_target[:] = robot_targets
                log.add(
                    (step * period, lateness, age, t, clearance, base_error),
                    odometry if odometry is not None else no_odometry,
                    reference_base,
                    se2,
                    snapshot.position[ids],
                    snapshot.reference[ids],
                    robot_targets[ids],
                    motion.sample(motion.joint_pos, t),
                    law.last_action if options.mode == "control" else no_action,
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
                self._announce("stop", dropped=BaseException)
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
                # the block of a scheduled start, None for a run that starts at once; written before the keys of
                # _finish, which stay the last ones of every record
                if schedule is not None:
                    if math.isfinite(monitor.start_delay):
                        schedule["step0_delay_s"] = round(monitor.start_delay, 6)
                    schedule["first_command_delay_s"] = log.first_command_delay()
                metadata["schedule"] = schedule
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
    the clock of step 1 (NaN in step 0), or with a scheduled start behind the clock that starts at the start time
    (step 0 included); ``wall_time`` then counts from the start time as well. ``time`` stays the step's place on the
    clock.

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

    def first_command_delay(self) -> float | None:
        """Time from the instant ``wall_time`` counts from (the start time of a scheduled start) to the end of the
        first step's send [s]: when the first command of the stream had left. None when no step was logged (the run
        ended before or in step 0) and when the first step sent nothing (a dry run).

        The sum of the three times step 0 logs like every step, read after the run: the control loop measures
        nothing for it.
        """
        # NaN for a step that was not logged and for a time that was not measured (no send in a dry run)
        delay = float(sum(self._rows[0, self._index[name]] for name in ("wall_time", "compute_time", "send_time")))
        return round(delay, 6) if math.isfinite(delay) else None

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
