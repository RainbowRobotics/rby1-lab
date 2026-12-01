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
and the base path check is replaced by the stage check alone.

Before streaming, the robot moves to the start posture of the motion and the odometry is reset, so
the base path of the motion starts where the robot stands, facing where it faces.
"""

from __future__ import annotations

import faulthandler
import gc
import json
import math
import shlex
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .dance_contract import BASE_DOF_NAMES, DanceContract, DanceMotion
from .dance_io import DanceRobotIO, DanceSnapshot
from .robot_io import CUTOFF_FREQUENCY_PARAMETER, RobotError
from .safety import SafetyViolation
from .state_recorder import StateRecorder

DANCE_MODES = ("dry-run", "hold", "playback", "control")
_STALL_TIME = 2.0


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
    """Smallest allowed distance between links of arms, torso and head [m]."""
    stage_half_size: tuple[float, float] = (2.0, 2.0)
    """Half lengths of the floor rectangle around the start pose the base must stay in [m]."""
    max_base_position_error: float = 0.5
    """Largest distance between the odometry and the reference base path [m]."""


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


@dataclass
class DanceResult:
    outcome: str
    reason: str
    log_directory: Path
    summary: dict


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

    def open(self, state_rate: float = 200.0) -> None:
        self.io.connect()
        try:
            self.kinematics = self.io.kinematics()
        except (RuntimeError, AttributeError) as error:
            self._report(f"warning: no link clearance check ({error})")
        self.io.start_state_updates(state_rate)
        self.io.wait_for_state()

    def close(self) -> None:
        self.io.disconnect()

    # -- helpers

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

    def _check_base(self, odometry: np.ndarray | None, reference: np.ndarray, safety: DanceSafetyConfig) -> float:
        if odometry is None:
            return float("nan")
        if abs(odometry[0]) > safety.stage_half_size[0] or abs(odometry[1]) > safety.stage_half_size[1]:
            raise SafetyViolation(
                "stage", f"The base left the stage: odometry ({odometry[0]:.2f}, {odometry[1]:.2f}) m."
            )
        error = float(np.hypot(*(reference[:2] - odometry[:2])))
        if error > safety.max_base_position_error:
            raise SafetyViolation("base_tracking", f"The base is {error:.2f} m from its path.")
        return error

    # -- the run

    def run(self, options: DanceOptions) -> DanceResult:
        contract, motion, io, safety = self.contract, self.motion, self.io, options.safety
        if options.mode not in DANCE_MODES:
            raise ValueError(f"Unknown mode '{options.mode}'.")
        if options.mode == "control" and (self.policy is None or contract.policy is None):
            raise ValueError("Mode 'control' needs a bundle with a policy.")
        if (
            options.mode in ("playback", "control")
            and options.use_base
            and io.robot_model.upper() != contract.robot_model.upper()
        ):
            raise ValueError(
                f"The motion's base path is for Model {contract.robot_model}; the robot is Model {io.robot_model}"
                " (another base): run it with --no-base."
            )
        if not 0.05 <= options.speed_scale <= 1.0:
            raise ValueError("--speed-scale must be between 0.05 and 1.")
        if options.audio and options.speed_scale != 1.0:
            raise ValueError("Music plays at its own speed: use --audio with --speed-scale 1 only.")
        sends = options.mode != "dry-run"
        moves = options.mode in ("playback", "control")
        speed = options.speed_scale
        period = 1.0 / contract.rate
        decision_every = max(1, int(round(contract.rate / contract.decision_rate)))
        remaining = (motion.duration - options.start_time) / options.speed_scale
        duration = remaining if options.duration is None else min(options.duration, remaining)
        if options.mode == "hold":
            duration = options.duration or 3.0
        steps = int(round(duration * contract.rate))
        lower, upper = self._limits(safety)
        speed_limit = safety.joint_speed_factor * contract.urdf_velocity_limit
        trajectory = TrajectoryPolicy(motion, contract, options.lead_time, options.base_feedback_gain)
        metadata = {
            "mode": options.mode,
            "options": asdict(options),
            "bundle": {"directory": str(contract.directory), "contract_sha256": contract.sha256, "task": contract.task},
            "robot_model": io.robot_model,
            "motion": {"duration_s": motion.duration, "metadata": motion.metadata},
            "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }

        snapshot = io.wait_for_state()
        start_q = motion.sample(motion.joint_pos, options.start_time)
        head_mask = np.array([name.startswith("head_") for name in contract.joint_names])
        start_robot = self._robot_order(np.clip(start_q, lower[io.dance_ids], upper[io.dance_ids]), snapshot.position)
        outcome, reason = "completed", ""
        log = DanceLog(
            self.log_root / time.strftime(f"%Y%m%d_%H%M%S_dance-{options.mode}"),
            steps,
            contract.joint_names,
            action_size=len(contract.joint_names) + 3,
        )
        self._recorder = None
        if options.record_states:
            # room for the posture move, the dance and the stop at up to 500 states per second
            seconds = options.posture_duration + duration + 20.0
            self._recorder = StateRecorder(io.robot_joint_names, int(seconds * 500))
            io.recorder = self._recorder
            self._recorder.start("idle")
        recorder = self._recorder
        audio = None
        try:
            if sends:
                problems = io.control_readiness(options.power, options.servo)
                if problems and options.bring_up:
                    if not self._confirm("Power on, servo on and enable the control manager?"):
                        return self._finish(log, metadata, "declined", "bring-up declined")
                    io.bring_up(options.power, options.servo, options.reset_fault)
                    problems = io.control_readiness(options.power, options.servo)
                if problems:
                    raise RobotError("The robot is not ready: " + "; ".join(problems))
                if options.apply_cutoff_frequency and contract.cutoff_frequency is not None:
                    io.set_parameter_temporarily(CUTOFF_FREQUENCY_PARAMETER, str(contract.cutoff_frequency))
                if options.move_to_start:
                    if not self._confirm(
                        f"Move torso, arms and head to the start posture in {options.posture_duration:g} s?"
                    ):
                        return self._finish(log, metadata, "declined", "posture move declined")
                    if recorder is not None:
                        recorder.set_phase("posture")
                    io.move_to_posture(
                        start_robot, options.posture_duration, check=lambda s: self._check_clearance(s.position, safety)
                    )
                if moves:
                    reach = np.abs(motion.base_pose[:, :2]).max()
                    base_note = (
                        f" The base will drive up to {reach:.2f} m from here."
                        if options.use_base
                        else " The base stays still."
                    )
                    question = f"Start the {options.mode} of {duration:.1f} s at speed {speed:g}?{base_note}"
                    if not self._confirm(question):
                        return self._finish(log, metadata, "declined", f"{options.mode} declined")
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
            if recorder is not None:
                recorder.set_phase("dance")
            if sends:
                io.open_stream()
            joint_target = snapshot.position.copy()
            se2 = np.zeros(3)
            last_action = np.zeros(len(contract.joint_names) + 3, dtype=np.float32)
            previous_odometry, previous_odometry_time = snapshot.odometry, snapshot.received
            base_velocity_b = np.zeros(3)
            smooth = options.mode == "control" and contract.target_interpolation == "smooth"
            smooth_base = options.mode == "control" and contract.se2_reference_interpolation == "smooth"
            n_joints = len(contract.joint_names)
            previous_correction = np.zeros(n_joints)
            new_correction = np.zeros(n_joints)
            previous_base_correction = np.zeros(3)
            new_base_correction = np.zeros(3)
            decision_step = 0

            def interpolated_correction(at_step: int) -> np.ndarray:
                fraction = min(max((at_step - decision_step) / decision_every, 0.0), 1.0)
                return previous_correction + fraction * (new_correction - previous_correction)

            def interpolated_base_correction(at_step: int) -> np.ndarray:
                fraction = min(max((at_step - decision_step) / decision_every, 0.0), 1.0)
                return previous_base_correction + fraction * (new_base_correction - previous_base_correction)

            start = self._now()
            next_step = start
            for step in range(steps):
                faulthandler.dump_traceback_later(_STALL_TIME, file=sys.stderr)
                tick = self._now()
                snapshot = io.snapshot()
                lateness = tick - next_step
                if step > 0 and lateness > safety.max_loop_delay:
                    raise SafetyViolation("loop_delay", f"The control step is {lateness * 1000:.0f} ms late.")
                age = tick - snapshot.received
                self._check_state(snapshot, age, safety, speed_limit, sends)
                t = options.start_time + step * period * options.speed_scale
                odometry = snapshot.odometry
                reference_base = motion.sample(motion.base_pose, t)
                base_error = float("nan")
                if moves:
                    # without the base only the stage check applies: the path is not followed
                    path = reference_base if options.use_base else odometry
                    base_error = self._check_base(odometry, path, safety)

                if options.mode == "hold":
                    targets, se2 = start_q, np.zeros(3)
                elif options.mode == "control":
                    if step % decision_every == 0:
                        if (
                            odometry is not None
                            and previous_odometry is not None
                            and snapshot.received > previous_odometry_time
                        ):
                            delta = (odometry - previous_odometry) / (snapshot.received - previous_odometry_time)
                            delta[2] = math.atan2(
                                math.sin(odometry[2] - previous_odometry[2]),
                                math.cos(odometry[2] - previous_odometry[2]),
                            ) / (snapshot.received - previous_odometry_time)
                            c, s = math.cos(odometry[2]), math.sin(odometry[2])
                            base_velocity_b = np.array(
                                [c * delta[0] + s * delta[1], -s * delta[0] + c * delta[1], delta[2]]
                            )
                        previous_odometry, previous_odometry_time = odometry, snapshot.received
                        t_command = t + decision_every * period * speed
                        builder = getattr(self, "_builder", None) or DanceObservationBuilder(contract, motion)
                        self._builder = builder
                        if options.use_base:
                            # base speed in motion time, the clock the policy was trained on
                            seen_pose = odometry if odometry is not None else np.zeros(3)
                            seen_velocity = base_velocity_b / speed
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
                if sends:
                    if moves:
                        io.send_dance(robot_targets, se2)
                    else:
                        io.send_dance(robot_targets, np.zeros(3))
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
                )
                next_step += period
                wait = next_step - self._now()
                if wait > 0:
                    self._sleep(wait)
                elif -wait > period:
                    next_step = self._now()
        except KeyboardInterrupt:
            outcome, reason = "interrupted", "interrupted"
        except SafetyViolation as error:
            outcome, reason = "stopped", str(error)
            self._report(f"stopped: {error}")
        finally:
            faulthandler.cancel_dump_traceback_later()
            gc.enable()
            if recorder is not None:
                recorder.set_phase("stop")
            if sends:
                try:
                    snapshot = io.snapshot()
                    io.stop_base(snapshot.position if snapshot is not None else joint_target)
                except Exception as error:  # noqa: BLE001 - shut down whatever happened
                    self._report(f"warning: could not stop the base: {error}")
                metadata["controller_idle_after_cancel"] = io.cancel_stream()
                metadata["parameters_not_restored"] = io.restore_parameters()
            if audio is not None and audio.poll() is None:
                audio.terminate()
            if recorder is not None:
                self._sleep(0.5)  # the base and the joints coming to rest
        return self._finish(log, metadata, outcome, reason)

    def _finish(self, log: DanceLog, metadata: dict, outcome: str, reason: str) -> DanceResult:
        metadata["outcome"] = {"result": outcome, "reason": reason}
        recorder = getattr(self, "_recorder", None)
        if recorder is not None:
            recorder.stop()
            self.io.recorder = None
            metadata["state_record"] = {"states": recorder.count, "dropped": recorder.dropped}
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
            self._recorder = None
        self._report(f"{outcome}{': ' + reason if reason else ''}; record: {directory}")
        return DanceResult(outcome, reason, directory, log.summary())


class DanceLog:
    """Preallocated table of control steps of a dance, written as ``steps.csv`` and ``run.json``."""

    SCALARS = ("time", "step_lateness", "state_age", "motion_time", "link_distance", "base_error")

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
        }

    def write(self, metadata: dict) -> Path:
        self.directory.mkdir(parents=True, exist_ok=True)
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
