# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The stages of bringing a policy onto the robot, from reading its state to closed-loop control."""

from __future__ import annotations

import faulthandler
import gc
import sys
import time
import traceback
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np

from .contract import Contract, ContractError
from .geometry import pose_error
from .kinematics import RobotKinematics
from .observation import ObservationBuilder
from .robot_io import CUTOFF_FREQUENCY_PARAMETER, RobotError, RobotIO
from .run_log import RunLog
from .safety import SafetyConfig, SafetyMonitor, SafetyViolation
from .stop_signals import StopSignals
from .targets import TargetSchedule
from .workspace import Workspace

MODES = ("read-only", "dry-run", "hold", "replay", "control")
"""Stages in the order they are meant to be passed.

* ``read-only``: connect and report. Sends nothing and changes nothing.
* ``dry-run``: compute observations and actions from the live state. Sends nothing.
* ``hold``: stream the measured posture. The policy is computed but not applied.
* ``replay``: stream the joint targets recorded in simulation, scaled about the trained posture.
  The policy is computed but not applied. Shows how the robot follows a known command sequence.
* ``control``: stream the targets of the policy.
"""


_STALL_TIME = 2.0
"""Time after which a control step that has not finished prints where it hangs [s]."""

IMPEDANCE_FEEDBACK_TIMEOUT = 0.5
"""Longest a joint impedance stream may run before the controller reports a reference near the measured
posture [s]. The first feedbacks of a stream carry an uninitialized reference (zeros on the vendor core)."""


@dataclass
class RunOptions:
    """What one run does."""

    mode: str = "dry-run"
    """One of :data:`MODES`."""
    duration: float = 5.0
    """Time the policy runs [s]."""
    settle_time: float = 1.0
    """Time the measured posture is streamed after a ``replay`` or ``control`` run, to come to rest [s]."""
    replay_scale: float = 0.25
    """Scale of the recorded joint targets about the trained posture in ``replay`` mode."""
    state_rate: float = 200.0
    """Rate of the robot state stream [Hz]."""
    move_to_posture: bool = False
    """Whether to move torso and arms to the trained posture before streaming."""
    hold_current_posture: bool = False
    """Whether torso and the other arm are held where they are instead of in the trained posture.

    Only the commanded arm moves then. The policy is valid for any posture of the torso, because it
    observes its target relative to the link the arm is mounted on.
    """
    posture_duration: float = 8.0
    """Minimum duration of the motion to the trained posture [s]."""
    bring_up: bool = False
    """Whether to power on, servo on and enable the control manager if they are not."""
    reset_fault: bool = False
    """Whether ``bring_up`` may clear a control manager fault."""
    power: str = ".*"
    """Regular expression of the devices that have to be powered."""
    servo: str = ".*"
    """Regular expression of the joints that have to be servoed."""
    apply_cutoff_frequency: bool = True
    """Whether to set the robot's command filter to the trained value for the run."""
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    """Thresholds of the safety checks."""


@dataclass
class RunResult:
    """Outcome of one run."""

    outcome: str
    """``"completed"``, ``"interrupted"`` or ``"stopped"``; an exception is recorded as ``"error"`` and raised."""
    reason: str
    """Why the run stopped early. Empty for a completed run."""
    summary: dict
    """Timing and tracking figures of the run."""
    log_directory: Path | None
    """Where the record of the run was written."""


class ReachSession:
    """One connection to a robot on which the stages are run."""

    def __init__(
        self,
        io: RobotIO,
        contract: Contract,
        policy,
        workspace: Workspace,
        log_root: str | Path,
        now: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        report: Callable[[str], None] = print,
        confirm: Callable[[str], bool] = lambda question: False,
    ):
        self.io = io
        self.contract = contract
        self.policy = policy
        self.workspace = workspace
        self.log_root = Path(log_root)
        self._now = now
        self._sleep = sleep
        self._report = report
        self._confirm = confirm
        self.kinematics: RobotKinematics | None = None
        self.robot_description: dict = {}

    """
    Connection.
    """

    def open(self, state_rate: float) -> None:
        """Connect, check that robot and bundle fit together, and start the state stream."""
        contract = self.contract
        if self.policy.observation_dim != contract.observation_size or self.policy.action_dim != len(contract.arm_ids):
            raise ContractError("The policy network does not have the sizes the bundle declares.")
        self.io.connect()
        self.robot_description = self.io.describe()
        contract = self.io.contract
        self.kinematics = self.io.kinematics()
        self._check_arm_kinematics(contract)
        if contract.robot_model != self.contract.robot_model:
            self._report(
                f"robot is model {contract.robot_model}, the policy was trained on model {self.contract.robot_model}:"
                f" the arm is the same relative to '{contract.policy_frame}'"
            )
        self.contract = self.io.contract = contract
        self.io.start_state_updates(state_rate)
        self.io.wait_for_state()

    def _check_arm_kinematics(self, contract: Contract) -> None:
        """Check that the robot's own model has the arm the policy was trained on.

        The policy maps poses in the policy frame to joint positions of one arm. It fits the robot
        if the robot's model places the commanded body in that frame where simulation did, for
        the joint configurations recorded in the bundle. Robot models that differ before the
        policy frame, e.g. in their mobile base, pass.
        """
        for joint_position, expected in contract.kinematics_check:
            distance, angle = pose_error(self.kinematics.pose_in_policy_frame(joint_position), expected)
            if distance > 0.002 or angle > 0.01:
                raise ContractError(
                    f"The robot's kinematic model places the commanded point of '{contract.command_body}'"
                    f" {distance * 1000:.1f} mm and"
                    f" {angle:.3f} rad away from where simulation did, relative to '{contract.policy_frame}'."
                    " The arm or its frames differ from the trained robot."
                )

    def _hold_current_posture(self, contract: Contract, joint_position: np.ndarray) -> Contract:
        """Return the contract for holding torso and the other arm where they are now."""
        held = self.io.held_ids
        posture = contract.default_joint_position.copy()
        posture[held] = joint_position[held]
        contract = replace(contract, default_joint_position=posture)
        self._report("torso and the other arm are held where they are")
        self.contract = self.io.contract = contract
        return contract

    def close(self) -> None:
        """Disconnect from the robot."""
        self.io.disconnect()

    """
    Stages.
    """

    def read_only(self, duration: float, state_rate: float) -> dict:
        """Report what the robot says about itself. Sends nothing and changes nothing."""
        contract, io, kinematics = self.contract, self.io, self.kinematics
        first = io.wait_for_state()
        start = self._now()
        self._sleep(duration)
        last = io.wait_for_state()
        measured_rate = (last.count - first.count) / max(last.received - first.received, 1.0e-9)

        lower, upper = kinematics.position_limits()
        arm_ids = contract.arm_ids
        posture_error = np.abs(last.position - contract.default_joint_position)
        distance, link_a, link_b = kinematics.nearest_links(last.position)
        parameters = io.read_parameters()
        report = {
            "robot": self.robot_description,
            "state_rate_hz": {"requested": state_rate, "measured": round(measured_rate, 2)},
            "control_manager": {
                "state": last.manager_state,
                "control_state": last.control_state,
                "time_scale": last.time_scale,
            },
            "joint_position": dict(zip(contract.joint_names, np.round(last.position, 5).tolist(), strict=True)),
            "joint_limits": {
                name: [round(float(lower[i]), 5), round(float(upper[i]), 5)]
                for i, name in enumerate(contract.joint_names)
            },
            "trained_limits": {
                name: [contract.lower_limit[k], contract.upper_limit[k]]
                for k, name in enumerate(contract.arm_joint_names)
            },
            "posture_error_rad": dict(zip(contract.joint_names, np.round(posture_error, 4).tolist(), strict=True)),
            "body_pose": np.round(kinematics.pose(last.position), 5).tolist(),
            "body_pose_in_policy_frame": np.round(kinematics.pose_in_policy_frame(last.position), 5).tolist(),
            "policy_frame_pose": np.round(kinematics.policy_frame_pose(last.position), 5).tolist(),
            "nearest_links": {"distance_m": round(distance, 4), "links": [link_a, link_b]},
            "parameters": parameters,
            "observed_for_s": round(self._now() - start, 3),
        }
        robot_range = np.stack([lower[arm_ids], upper[arm_ids]], axis=1)
        trained_range = np.stack([contract.lower_limit, contract.upper_limit], axis=1)
        outside = (trained_range[:, 0] < robot_range[:, 0]) | (trained_range[:, 1] > robot_range[:, 1])
        report["trained_limits_outside_robot_limits"] = [
            name for name, flag in zip(contract.arm_joint_names, outside, strict=True) if flag
        ]

        self._report(
            f"robot: {self.robot_description.get('robot_model_name')} "
            f"{self.robot_description.get('robot_model_version')}, "
            f"robot software {self.robot_description.get('robot_version')}, "
            f"sdk {self.robot_description.get('sdk_version')}"
        )
        self._report(f"state stream: {measured_rate:.1f} Hz measured, {state_rate:.0f} Hz requested")
        self._report(f"control manager: {last.manager_state} / {last.control_state}, time scale {last.time_scale}")
        if getattr(contract, "controller", "position") == "impedance":
            settings = contract.impedance
            self._report(
                f"controller: joint impedance on {io.commanded_group}, stiffness {settings.stiffness.tolist()},"
                f" damping ratio {settings.damping_ratio:g}, torque limit {settings.torque_limit.tolist()}"
            )
        else:
            self._report(
                f"{CUTOFF_FREQUENCY_PARAMETER}: {parameters.get(CUTOFF_FREQUENCY_PARAMETER)}"
                f" (trained with {contract.cutoff_frequency})"
            )
        self._report(
            f"largest posture error: {posture_error[io.held_ids].max():.3f} rad on held joints,"
            f" {posture_error[arm_ids].max():.3f} rad on commanded joints"
        )
        self._report(f"nearest links: {link_a} / {link_b} at {distance * 100:.1f} cm")
        if report["trained_limits_outside_robot_limits"]:
            self._report(
                f"trained limits exceed robot limits on: {report['trained_limits_outside_robot_limits']}"
                " (targets are clipped to the robot limits)"
            )
        return report

    def run(
        self, options: RunOptions, make_schedule: Callable[[np.ndarray, np.ndarray, np.ndarray], TargetSchedule]
    ) -> RunResult:
        """Run the policy in ``dry-run``, ``hold``, ``replay`` or ``control`` mode.

        Args:
            options: What the run does.
            make_schedule: Returns the pose targets, given the current pose of the commanded body,
                its pose at the trained start posture and the pose of the policy frame, all in
                the command frame.
        """
        if options.mode not in MODES[1:]:
            raise ValueError(f"Mode '{options.mode}' is not a policy run. Available: {MODES[1:]}.")
        contract, io, kinematics = self.contract, self.io, self.kinematics
        sends = options.mode in ("hold", "replay", "control")
        moves = options.mode in ("replay", "control")
        replay_targets = None
        if options.mode == "replay":
            if not 0.0 < options.replay_scale <= 1.0:
                raise ValueError("The replay scale has to be in (0, 1].")
            with np.load(contract.path("trace.npz")) as trace:
                recorded = trace["joint_target"].astype(np.float64)
            posture = contract.arm_default_position
            replay_targets = posture + options.replay_scale * (recorded - posture)
            options = replace(options, duration=min(options.duration, len(replay_targets) / contract.trace_rate))
        safety = SafetyMonitor(contract, options.safety, kinematics)
        arm_ids = contract.arm_ids
        period = 1.0 / contract.rate
        metadata = {
            "mode": options.mode,
            "options": asdict(options),
            "bundle": {"directory": str(contract.directory), "contract_sha256": contract.sha256, "task": contract.task},
            "robot_model": contract.robot_model,
            "robot": self.robot_description,
            "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }

        # -- everything that can refuse is done before anything moves
        snapshot = io.wait_for_state()
        if sends:
            problems = io.control_readiness(options.power, options.servo)
            if problems and options.bring_up:
                if not self._confirm("Power on, servo on and enable the control manager?"):
                    raise RobotError("Bring-up was not confirmed.")
                io.bring_up(options.power, options.servo, options.reset_fault)
                problems = io.control_readiness(options.power, options.servo)
            if problems:
                raise RobotError("The robot is not ready for motion: " + "; ".join(problems) + ".")
            current_cutoff = io.get_parameter(CUTOFF_FREQUENCY_PARAMETER)
            metadata["cutoff_frequency_before"] = current_cutoff
            if contract.controller == "impedance":
                pass  # the joint impedance controller has no reference filter
            elif options.apply_cutoff_frequency:
                io.set_parameter_temporarily(CUTOFF_FREQUENCY_PARAMETER, f"{contract.cutoff_frequency:g}")
            elif abs(float(current_cutoff) - contract.cutoff_frequency) > 1.0e-6:
                self._report(
                    f"warning: the robot filters commands at {current_cutoff} Hz,"
                    f" the policy was trained with {contract.cutoff_frequency} Hz"
                )
        if options.hold_current_posture and not options.move_to_posture:
            snapshot = io.wait_for_state()
            contract = self._hold_current_posture(contract, snapshot.position)
            safety = SafetyMonitor(contract, options.safety, kinematics)
        try:
            if sends and options.move_to_posture:
                if not self._confirm(
                    f"Move torso and both arms to the trained posture in {options.posture_duration} s?"
                ):
                    raise RobotError("The posture motion was not confirmed.")
                io.move_to_posture(
                    contract.default_joint_position,
                    options.posture_duration,
                    check=lambda state: safety.check_clearance(state.position),
                )
                self._sleep(0.5)
                snapshot = io.wait_for_state()
            if sends:
                if not options.hold_current_posture or options.move_to_posture:
                    safety.check_posture(snapshot.position, io.held_ids)
                safety.check_clearance(snapshot.position)
            # Where the policy frame stands in the command frame. It is taken from the posture that
            # is commanded to the held joints, not from their measured positions: the policy must
            # not react to the measured state of the robot.
            policy_frame_pose = kinematics.policy_frame_pose(contract.default_joint_position)
            metadata["policy_frame"] = {
                "link": contract.policy_frame,
                "pose_in_command_frame": policy_frame_pose.round(6).tolist(),
            }
            self._report(
                f"targets are given in '{contract.command_frame}'; the policy sees them in '{contract.policy_frame}',"
                f" which stands at {np.round(policy_frame_pose[:3], 4).tolist()} m in '{contract.command_frame}'"
            )
            schedule = make_schedule(
                kinematics.pose(snapshot.position), kinematics.pose(contract.default_joint_position), policy_frame_pose
            )
            metadata["targets"] = schedule.poses.round(6).tolist()
            if options.mode == "control" and not self._confirm(
                f"Start closed-loop control for {options.duration} s toward {len(schedule.poses)} target(s)?"
            ):
                raise RobotError("Control was not confirmed.")
            if options.mode == "replay" and not self._confirm(
                f"Replay the recorded joint targets for {options.duration} s at scale {options.replay_scale}?"
            ):
                raise RobotError("The replay was not confirmed.")
        except BaseException:
            metadata["parameters_not_restored"] = io.restore_parameters()
            raise

        # -- the loop
        steps = int(round(options.duration * contract.rate))
        settle_steps = int(round(options.settle_time * contract.rate)) if moves else 0
        log = RunLog(
            self.log_root / time.strftime(f"%Y%m%d_%H%M%S_{options.mode}"),
            steps + settle_steps,
            contract.arm_joint_names,
        )
        builder = ObservationBuilder(contract)
        last_action = np.zeros(len(arm_ids), dtype=np.float32)
        command = contract.default_joint_position.copy()
        command[arm_ids] = snapshot.position[arm_ids]
        settle_position = None
        reported_index = -1  # last target whose final error was printed
        final_error = None  # error to the active target on the previous step
        largest_target_distance = 0.0
        reference_reported = True
        missing_reference = np.full(len(arm_ids), np.nan)
        # a run that ends without saying why was cut short
        outcome, reason = "error", "the run did not finish"
        failure: Exception | None = None

        gc.collect()
        impedance = contract.controller == "impedance"
        impedance_reference = None
        # the stream starts at the measured posture, so the controller's first real reference is there; until
        # one is, the feedback is uninitialized (the vendor core fills it with zeros or with garbage)
        reference_started = False
        metadata["controller"] = contract.controller
        gc.disable()
        # A closed terminal or a kill request ends the run like Ctrl-C does: the stream is cancelled
        # and the record is written.
        signals = StopSignals().install()
        try:
            io.wait_for_state()  # the first step must not see a state from before the preparations
            if sends:
                io.open_stream()
            start = self._now()
            next_step = start
            for step in range(steps + settle_steps):
                # if this step hangs, e.g. in a call to the robot, say where
                faulthandler.dump_traceback_later(_STALL_TIME, file=sys.stderr)
                tick = self._now()
                snapshot = io.snapshot()
                state_age = tick - snapshot.received
                if step > 0:
                    safety.check_loop(tick - next_step)
                # a robot that does not report its reference leaves the field uninitialized; in joint
                # impedance mode the state's reference is the measured position and the one the
                # controller generated comes with the feedback of the previous command
                reference = snapshot.reference if np.all(np.abs(snapshot.reference) < 100.0) else None
                if impedance:
                    reference = None
                    if impedance_reference is not None:
                        reference = snapshot.position.copy()
                        reference[arm_ids] = impedance_reference
                reference_reported = reference_reported and reference is not None
                safety.check_state(snapshot.position, snapshot.velocity, reference if sends else None, state_age)
                if sends:
                    safety.check_torque(snapshot.torque)
                if sends and snapshot.manager_state != "Enabled":
                    raise SafetyViolation("control_manager", f"The control manager is {snapshot.manager_state}.")

                target_index = schedule.index_at(step * period)
                # before moving on to the next target, or to rest, say how close the arm got to this one
                leaving = final_error is not None and (final_error[0] != target_index or step == steps)
                if leaving and reported_index < final_error[0]:
                    reported_index = final_error[0]
                    self._report(
                        f"target {final_error[0] + 1}/{len(schedule.poses)}:"
                        f" position error {final_error[1] * 100.0:.2f} cm,"
                        f" orientation error {np.degrees(final_error[2]):.2f} deg"
                    )
                pose_command = schedule.poses[target_index]
                body_pose = kinematics.pose(snapshot.position)
                # the command that was sent last; before the first step it is the measured posture
                arm_command = command[arm_ids]
                observation = builder.build(
                    snapshot.position,
                    snapshot.velocity,
                    pose_command,
                    last_action,
                    body_pose,
                    arm_command,
                    policy_frame_pose,
                )
                action = self.policy(observation)
                # the joint configuration the policy asks for, and the next step toward it
                target_distance = float(np.abs(safety.nominal_target(action) - snapshot.position[arm_ids]).max())
                largest_target_distance = max(largest_target_distance, target_distance)
                arm_target = safety.target_from_action(action, snapshot.position[arm_ids])
                if step >= steps:
                    # come to rest: the controller decelerates toward the posture measured when the motion ended
                    if settle_position is None:
                        settle_position = snapshot.position[arm_ids].copy()
                    command[arm_ids] = settle_position
                elif options.mode == "control":
                    command[arm_ids] = arm_target
                elif options.mode == "replay":
                    recorded_step = min(int(step * period * contract.trace_rate), len(replay_targets) - 1)
                    command[arm_ids] = safety.limit_target(
                        replay_targets[recorded_step].copy(), snapshot.position[arm_ids]
                    )
                # what is sent, or in a dry run what the policy would send
                arm_target = command[arm_ids] if sends else arm_target
                link_distance = safety.check_clearance(snapshot.position, arm_target)
                measured_torque = snapshot.torque is not None and len(snapshot.torque) == len(snapshot.position)
                computed = self._now()
                if sends:
                    fed_back = io.send(command)
                    fed_back = fed_back if impedance else None
                    if fed_back is not None and not reference_started:
                        offset = np.abs(fed_back - snapshot.position[arm_ids]).max()
                        reference_started = offset <= safety.config.max_impedance_tracking_error
                    if fed_back is not None and reference_started:
                        impedance_reference = fed_back
                    elif impedance and not reference_started and step * period > IMPEDANCE_FEEDBACK_TIMEOUT:
                        raise SafetyViolation(
                            "impedance_feedback",
                            f"The controller reported no reference near the measured posture in"
                            f" {IMPEDANCE_FEEDBACK_TIMEOUT:g} s of streaming.",
                        )
                sent = self._now()

                position_error, orientation_error = pose_error(body_pose, pose_command)
                if step < steps:
                    final_error = (target_index, position_error, orientation_error)
                log.add(
                    (
                        tick - start,
                        tick - next_step,
                        computed - tick,
                        sent - computed,
                        state_age,
                        target_index,
                        position_error,
                        orientation_error,
                        link_distance,
                    ),
                    snapshot.position[arm_ids],
                    snapshot.velocity[arm_ids],
                    reference[arm_ids] if reference is not None else missing_reference,
                    arm_target,
                    action,
                    body_pose,
                    pose_command,
                    snapshot.torque[arm_ids] if measured_torque else missing_reference,
                )
                last_action[:] = action
                next_step += period
                remaining = next_step - self._now()
                if remaining > 0.0:
                    self._sleep(remaining)
                else:
                    # This step overran. Start the next one now instead of trying to catch up, so
                    # that one slow command does not count against the steps that follow it.
                    next_step = self._now()
            outcome, reason = "completed", ""
        except SafetyViolation as violation:
            outcome, reason = "stopped", str(violation)
        except KeyboardInterrupt:
            outcome, reason = "interrupted", "interrupted from the keyboard or by a signal"
        except Exception as error:
            # only assignments until begin_shutdown(): a signal during a traceback here would escape the run
            outcome, reason, failure = "error", f"{type(error).__name__}: {error}", error
            raise
        finally:
            # nothing may interrupt stopping the robot and writing the record
            signals.begin_shutdown()
            try:
                faulthandler.cancel_dump_traceback_later()
                gc.enable()
                if sends:
                    if impedance:
                        # end the impedance command with the arm held by the position servo where it is
                        latest = io.snapshot()
                        try:
                            io.hold_in_position(latest.position if latest is not None else command)
                        except Exception as error:  # noqa: BLE001 - stopping must go on
                            metadata["hold_in_position_error"] = str(error)
                    metadata["controller_idle_after_cancel"] = io.cancel_stream()
                metadata["parameters_not_restored"] = io.restore_parameters()
                metadata["outcome"] = {"result": outcome, "reason": reason}
                metadata["largest_policy_target_distance_rad"] = round(largest_target_distance, 4)
                metadata["robot_reported_reference"] = reference_reported
                # after the keys records had before, so older records and new ones line up
                if failure is not None:
                    metadata["error"] = {
                        "type": type(failure).__name__,
                        "message": str(failure),
                        "traceback": "".join(traceback.format_exception(failure)),
                    }
                directory = log.write(metadata)
            finally:
                signals.restore()

        summary = log.summary()
        # how far the arm has to move in joint space to do what the policy asks; known before anything moves
        summary["largest_policy_target_distance_rad"] = round(largest_target_distance, 4)
        self._report(f"{options.mode}: {outcome}" + (f" - {reason}" if reason else ""))
        for key, value in summary.items():
            self._report(f"  {key}: {value}")
        if metadata["parameters_not_restored"]:
            self._report(f"warning: could not restore robot parameters: {metadata['parameters_not_restored']}")
        self._report(f"  record: {directory}")
        return RunResult(outcome, reason, summary, directory)
