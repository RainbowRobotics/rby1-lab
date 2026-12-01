# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Export a trained dance policy as a bundle for the deployment runtime (``deploy/run_dance.py``).

The bundle holds ``contract.json`` (schema 4), the reference motion, the network as NumPy weights and
ONNX, and a trace of one deterministic episode. Before the bundle is written the script checks that
both exported backends reproduce the rsl_rl actions of the trace and that the runtime's observation
builder reproduces the simulation's observations, term by term, from the robot state the runtime has:
the simulation's base pose stands in for the odometry, and the base velocity is rebuilt from it by the
runtime's rule (zero at the first decision, then the pose difference over a decision). The episode starts
at rest, as the robot does, and the task must observe that base velocity (``pose_difference``). The
contract's ``policy.observation.base_velocity_source`` names the one the checkpoint's run names, or
``pose_difference`` for a run from before the parameter (v15, which runs on it); ``training.base_velocity_source``
keeps the one the checkpoint was trained on.
A NaN anywhere fails these checks, and so does a task that decides at another rate than 10 Hz, streams
joints and base at different rates or clips actions: the runtime does neither.
The commands of the trace are checked against the runtime's command law too (:func:`runtime_commands`): from the
trace's actions and the joints measured at each send, the decision's joint target (``joint_target``), the last joint
target streamed in each decision (``joint_stream_target``, measured joints at its send in ``joint_stream_position``)
and the last base command (``se2_command``) must be what ``deploy/run_dance.py --mode control`` sends at speed 1
without the correction ramp, within :data:`COMMAND_TOLERANCE`. The joint range of that check is the task's
(:data:`COMMAND_RANGE`, also in the contract's ``parity``): the runtime clips to its robot model's range, which the
check does not cover.

Before the simulation starts, the checkpoint is checked against the configuration its run recorded
(``params/env.yaml``, ``params/agent.yaml``; :func:`rby1_lab.tasks.dance.rollout.require_training_config`).
Without a motion override the bundle gets the motion the checkpoint was trained on; an override
(``env.commands.motion.motion_file=<npz>``) must have the same content. Other control, action or
observation-term settings than training stop the export, naming the keys; ``--allow-config-mismatch
KEY,KEY`` (or ``all``) exports anyway. Differences of the simulation (drives, USD, physics) and of
observation parameters are printed and kept in the contract's ``training`` block, which also holds the checkpoint's
and the configuration files' sha256; the ``assets`` block holds those of the robot's USD layers, its
URDF and their provenance notes. ``checkpoint`` and ``motion.source`` are paths relative to the project.
A checkpoint copied out of its run (no ``params/env.yaml`` next to it) needs a named motion and
``--allow-config-mismatch run_config``: the task's default, the synthetic ``test_groove_stance.npz``, would
otherwise be bundled.

.. code-block:: bash

    uv run --extra isaacsim python scripts/export_dance_policy.py \
        --checkpoint logs/rsl_rl/dance_rby1_m/<run>/model_900.pt
"""

import argparse

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="Export a trained dance policy as a runtime bundle.")
parser.add_argument("--task", type=str, default="Rby1Lab-Dance-RBY1-M")
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument(
    "--output", type=str, default=None, help="Bundle directory. Defaults to deploy/bundles/dance_<run>_<model>."
)
parser.add_argument("--trace_steps", type=int, default=100, help="Decisions recorded in the trace.")
parser.add_argument("--overwrite", action="store_true")
parser.add_argument(
    "--allow-config-mismatch",
    "--allow_config_mismatch",
    dest="allow_config_mismatch",
    default="",
    metavar="KEYS",
    help="Export although these settings (comma-separated keys, or 'all') differ from the checkpoint's training run.",
)
add_launcher_args(parser)
args_cli, overrides = parser.parse_known_args()

import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import TYPE_CHECKING  # noqa: E402

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from isaaclab_rl.rsl_rl import (  # noqa: E402
    RslRlVecEnvWrapper,
    check_rsl_rl_version,
    create_rsl_rl_runner,
    handle_deprecated_rsl_rl_cfg,
)

from isaaclab_tasks.utils import resolve_task_config  # noqa: E402

import rby1_lab.tasks  # noqa: F401, E402
from rby1_lab.policy_export import (  # noqa: E402
    OBSERVATION_TOLERANCE,
    fold_normalization,
    max_abs_error,
    require_parity,
    require_runtime_rates,
    write_onnx,
)
from rby1_lab.tasks.dance.mdp.capsules import DEFAULT_URDF  # noqa: E402
from rby1_lab.tasks.dance.rollout import (  # noqa: E402
    asset_record,
    before_each_physics_step,
    check_physics_step_sampling,
    load_run_config,
    prepare_rollout_cfg,
    project_path,
    require_training_config,
)
from rby1_lab.tasks.reach.mdp.reference_generator import stream_tick  # noqa: E402

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR / "deploy"))

from rby1_reach_runtime.dance_contract import DanceContract, load_dance_contract  # noqa: E402
from rby1_reach_runtime.dance_session import (  # noqa: E402
    RUNTIME_BASE_VELOCITY_SOURCE,
    DanceObservationBuilder,
    limit_wheel_speed,
    odometry_velocity_body,
)
from rby1_reach_runtime.policy import NumpyPolicy, OnnxPolicy  # noqa: E402

if TYPE_CHECKING:
    from rby1_lab.tasks.dance.mdp.actions import ReferenceTrackingJointPositionAction, Se2VelocityAction
    from rby1_lab.tasks.dance.mdp.commands import MotionPhaseCommand

RUNTIME_TERMS = ("phase", "reference_joints", "base_pose_error", "base_velocity", "reference_base_velocity", "actions")

CONTROL_HOLD_TIME = 1.0
"""``control.control_hold_time`` [s], the hold time of the joint commands' SDK command header (``dance_io.py``): a
setting of the robot's command stream that the task does not simulate."""

SE2_HOLD_TIME = 0.3
"""``control.se2.hold_time`` [s], the hold time of the base commands' SDK command header (``dance_io.py``): a setting of
the robot's command stream that the task does not simulate."""

BASE_VELOCITY_SOURCE_KEY = "observations.policy.base_velocity.params.source"
"""The task setting that chooses how the simulation measures the policy's base velocity (Hydra: ``env.<key>=``)."""


LEGACY_BASE_VELOCITY_SOURCE = "instantaneous"
"""What runs from before the ``source`` parameter (v15 and older) observed: ``mdp.base_velocity_body``'s default."""


def training_base_velocity_source(checkpoint: Path) -> tuple[str | None, bool]:
    """The base velocity the checkpoint was trained on, as its run's ``params/env.yaml`` records it.

    Returns:
        The source (None without a run configuration or without the term) and whether the run names it: a run from
        before the ``source`` parameter (v15 and older) does not and observed :data:`LEGACY_BASE_VELOCITY_SOURCE`.
    """
    run = load_run_config(checkpoint)
    term = run.env if run is not None else None
    for key in ("observations", "policy", "base_velocity"):
        term = term.get(key) if isinstance(term, dict) else None
    if not isinstance(term, dict):
        return None, False
    params = term.get("params")
    if isinstance(params, dict) and "source" in params:
        return params["source"], True
    return LEGACY_BASE_VELOCITY_SOURCE, False


def base_velocity_sources(env_cfg, checkpoint: Path) -> tuple[str, str | None]:
    """The contract's ``policy.observation.base_velocity_source`` and its ``training.base_velocity_source``.

    The trace must observe what the runtime feeds, so that the parity checks the policy's input on the robot: a task
    observing another base velocity is refused before the simulation starts. The contract names the base velocity the
    policy is to be fed: the one its run names, which the runtime refuses control with unless it feeds it. A run from
    before the parameter (v15) was trained on the instantaneous velocity and runs on the pose difference, as a bundle
    without the key means and as v15 ran on the robot on 2026-11-24: its re-export names the pose difference, so that
    it runs as before, and warns. The training block keeps what the checkpoint was trained on.

    Returns:
        The contract's source and the trained one (None when no run configuration names it).

    Raises:
        RuntimeError: The task observes another base velocity than the runtime feeds, or none.
    """
    term = getattr(env_cfg.observations.policy, "base_velocity", None)
    if term is None:
        raise RuntimeError("The runtime feeds the policy its base velocity; the task has no base_velocity term.")
    observed = term.params.get("source", "instantaneous")
    if observed != RUNTIME_BASE_VELOCITY_SOURCE:
        raise RuntimeError(
            f"The task observes the base velocity {observed!r} ({BASE_VELOCITY_SOURCE_KEY}); the runtime feeds"
            f" {RUNTIME_BASE_VELOCITY_SOURCE!r}, the odometry difference over a decision, which the trace must check."
            f" Export without the override env.{BASE_VELOCITY_SOURCE_KEY}={observed}; a task of its own that leaves"
            " the parameter out gets mdp.base_velocity_body's default and needs params"
            f" source={RUNTIME_BASE_VELOCITY_SOURCE!r}."
        )
    trained, named = training_base_velocity_source(checkpoint)
    if trained is None:
        print(
            "[export] warning: no run configuration names the base velocity the checkpoint was trained on; the"
            f" contract names the task's, {observed!r}."
        )
        return observed, None
    if not named:
        print(
            f"[export] warning: the checkpoint's run is from before the base velocity source: it was trained on"
            f" {trained!r} (training.base_velocity_source). The runtime feeds {observed!r}, which the trace and the"
            f" parity check; the contract names it, so that the bundle runs as v15's did on 2026-11-24."
        )
        return observed, trained
    if trained != observed:
        print(
            f"[export] warning: the checkpoint was trained on the base velocity {trained!r}. The runtime feeds"
            f" {observed!r}, which the trace and the parity check, and refuses control with this bundle, which names"
            f" {trained!r}: it only plays back."
        )
    return trained, trained


def runtime_base_velocities(base_pose: np.ndarray, period: float) -> np.ndarray:
    """The base velocity the runtime observes at each decision of a trace, from the decisions' base poses.

    Zero at decision 0 (the robot starts at rest), then the odometry difference over the decision before
    (``odometry_velocity_body`` of ``deploy/rby1_reach_runtime/dance_session.py``).

    Args:
        base_pose: Measured base pose ``(x, y, yaw)`` at each decision, shape (decisions, 3).
        period: Time between two decisions [s].

    Returns:
        The velocities ``(vx, vy, wz)``, shape (decisions, 3), float64.
    """
    poses = np.asarray(base_pose, dtype=np.float64)
    velocities = np.zeros_like(poses)
    for k in range(1, len(poses)):
        odometry_velocity_body(poses[k], poses[k - 1], period, velocities[k])
    return velocities


def observation_term_errors(built: np.ndarray, observed: np.ndarray, terms, sizes) -> dict[str, float]:
    """Largest difference of each observation term between the runtime's observations and the simulation's
    (:func:`max_abs_error`: NaN if a value is NaN), so that a failed parity names the term."""
    errors, start = {}, 0
    for name, size in zip(terms, sizes, strict=True):
        errors[name] = max_abs_error(built[:, start : start + size], observed[:, start : start + size])
        start += size
    return errors


def require_observation_term_parity(errors: dict[str, float], tolerance: float = OBSERVATION_TOLERANCE) -> None:
    """Raise unless every term's error is within ``tolerance``; NaN fails (``not error <= tolerance``)."""
    failed = [f"{name} {error}" for name, error in errors.items() if not error <= tolerance]
    if failed:
        raise RuntimeError(f"Parity check failed: observation terms {'; '.join(failed)} (tolerance {tolerance:g}).")


COMMAND_TOLERANCE = 1e-4
"""Largest difference of the simulation's commands to the runtime's command law over the trace [rad, m/s, rad/s].

Both compute one law, the simulation in float32 at float32 motion times (1e-6 s at 15 s, a few 1e-6 rad on a joint at
3 rad/s). Another law shows far above it: 2 ms of reference is 6e-3 rad at 3 rad/s, and a correction interpolated at
0.92 instead of 0.9 of a decision is 2 % of the correction's step off (1e-3 rad for a step of 0.2 action)."""

TRACE_COMMANDS = ("joint_target", "joint_stream_target", "se2_command")
"""Trace keys of the commands checked against the runtime's command law (:func:`runtime_command_errors`)."""

COMMAND_RANGE = "task soft limits"
"""The joint range the command parity clips to (:func:`trace_command_errors`), as the contract's ``parity`` records it.
The runtime clips to its robot model's range narrowed by ``joint_limit_factor``, which the contract does not carry:
a difference between the two ranges does not show in the parity."""


def decision_every(contract: DanceContract) -> int:
    """Stream steps per decision, as the runtime counts them (``DanceSession._run``); the loader keeps it whole."""
    return max(1, int(round(contract.rate / contract.decision_rate)))


def last_send_step(decision: int, decimation: int, physics_dt: float, stream_rate: float) -> int:
    """The physics step of a decision, 0 to ``decimation - 1``, on which the action terms send its last command.

    A command goes out on the first physics step at or after its time (:func:`stream_tick`); the runtime clips the
    joint target around the joints measured then, so the trace keeps them (``joint_stream_position``).
    """
    steps = torch.arange(decision * decimation, (decision + 1) * decimation)
    ticks = stream_tick(steps, physics_dt, stream_rate)
    return int(torch.nonzero(ticks == ticks[-1])[0, 0])


def runtime_commands(
    contract: DanceContract,
    actions: np.ndarray,
    steps: np.ndarray,
    positions: np.ndarray,
    *,
    lower: np.ndarray | float = -np.inf,
    upper: np.ndarray | float = np.inf,
    start_time: float = 0.0,
    speed: float = 1.0,
    policy_ramp_time: float = 0.0,
) -> dict[str, np.ndarray]:
    """The commands the runtime's control mode computes at stream ``steps`` from the policy's actions.

    The command law of ``DanceSession._run`` (``deploy/rby1_reach_runtime/dance_session.py``, control mode) without
    the robot: decision ``k`` (step ``k * every``) takes the joint correction ``ramp * speed * joint_scale * action``
    and the base correction ``ramp * base_scale * action``. Its joint target is the reference at the command time, one
    decision ahead, plus the correction. With ``target_interpolation`` "hold" that target is sent until the next
    decision; with "smooth" every step sends the reference one decision ahead of the step plus the correction
    interpolated from the last decision's by ``(step - k * every) / every``. The base command is likewise the
    reference velocity at the command time (hold) or at the step (smooth) plus its correction, times the speed. Joint
    targets are clipped to the joint range and to ``max_target_lead`` around the measured joints, base commands to the
    velocity and wheel speed limits. ``tests/test_policy_export.py`` checks this copy of the law against the runtime's
    golden record (``deploy/tests/data/dance_commands_golden.npz``).

    Args:
        contract: The bundle's contract; its motion is the reference.
        actions: The policy's action of every decision, shape (decisions, joints + 3).
        steps: Stream steps from the start of the run, shape (S,), each in a decision of ``actions``.
        positions: Joints measured at those steps [rad], shape (S, joints): the centre of the lead clip.
        lower: Lower end of the joint range [rad]. The runtime clips to its robot model's range narrowed by
            ``joint_limit_factor``, which the contract does not carry: pass the range to check the law with.
        upper: Upper end of the joint range [rad].
        start_time: Motion time of step 0 [s].
        speed: Speed scale of the run.
        policy_ramp_time: Time the corrections fade in over [s]; 0 for none, as in training.

    Returns:
        By trace key, one row per step: ``joint_target``, the decision's joint target clipped to the joint range (what
        the simulation's joint term keeps as its processed action), ``joint_stream_target``, the joint target sent,
        and ``se2_command``, the base command sent.
    """
    policy, motion = contract.policy, contract.motion
    every, period = decision_every(contract), 1.0 / contract.rate
    n = len(contract.joint_names)
    actions = np.asarray(actions, dtype=np.float64)
    steps = np.asarray(steps, dtype=np.int64)
    decisions = len(actions)
    if steps.ndim != 1 or (len(steps) > 0 and (steps.min() < 0 or steps.max() >= decisions * every)):
        raise ValueError(f"The steps must lie in the {decisions} decisions of the actions ({decisions * every} steps).")
    ramp = np.ones(decisions)
    if policy_ramp_time > 0.0:
        ramp = np.minimum(1.0, np.arange(decisions) * every * period / policy_ramp_time)
    joint_corrections = (ramp * speed * policy.joint_scale)[:, None] * actions[:, :n]
    base_corrections = ramp[:, None] * np.asarray(policy.base_scale) * actions[:, n:]
    lead = contract.max_target_lead
    se2_settings = contract.raw["control"]["se2"]
    commands = {key: np.zeros((len(steps), 3 if key == "se2_command" else n)) for key in TRACE_COMMANDS}
    for row, (step, position) in enumerate(zip(steps, np.asarray(positions, dtype=np.float64), strict=True)):
        k = int(step) // every
        t = start_time + step * period * speed
        t_command = start_time + k * every * period * speed + every * period * speed
        # the correction streamed until decision k: the last decision's (none before the first)
        previous = joint_corrections[k - 1] if k > 0 else np.zeros(n)
        previous_base = base_corrections[k - 1] if k > 0 else np.zeros(3)
        fraction = min(max((step - k * every) / every, 0.0), 1.0)
        decision_target = motion.sample(motion.joint_pos, t_command) + joint_corrections[k]
        commands["joint_target"][row] = np.clip(decision_target, lower, upper)
        if contract.target_interpolation == "smooth":
            correction = previous + fraction * (joint_corrections[k] - previous)
            target = motion.sample(motion.joint_pos, t + every * period * speed) + correction
        else:
            target = decision_target
        target = np.clip(target, lower, upper)
        commands["joint_stream_target"][row] = np.clip(target, position - lead, position + lead)
        if contract.se2_reference_interpolation == "smooth":
            base_correction = previous_base + fraction * (base_corrections[k] - previous_base)
            se2 = speed * (motion.sample(motion.base_vel_b, t) + base_correction)
        else:
            se2 = speed * (motion.sample(motion.base_vel_b, t_command) + base_corrections[k])
        se2 = np.clip(se2, -contract.se2_velocity_limit, contract.se2_velocity_limit)
        commands["se2_command"][row] = limit_wheel_speed(se2, se2_settings)
    return commands


def runtime_command_errors(
    trace: dict[str, np.ndarray], contract: DanceContract, lower: np.ndarray, upper: np.ndarray, decisions: int
) -> dict[str, float]:
    """Largest difference of each command of the trace's first ``decisions`` rows to the runtime's command law.

    Row ``k`` of the trace holds what decision ``k`` streamed last: the runtime's step ``k * every + every - 1``. The
    run starts one decision before the first command time, at speed 1 and without the correction ramp: training's
    law. A row the environment was reset in holds the reset's commands and is left out by the caller.

    Returns:
        ``<key>_max_error`` for each of :data:`TRACE_COMMANDS` (:func:`max_abs_error`: NaN if a value is NaN).
    """
    every = decision_every(contract)
    commands = runtime_commands(
        contract,
        trace["action"][:decisions],
        np.arange(decisions) * every + every - 1,
        trace["joint_stream_position"][:decisions],
        lower=lower,
        upper=upper,
        start_time=float(trace["time"][0]) - every / contract.rate,
    )
    return {f"{key}_max_error": max_abs_error(commands[key], trace[key][:decisions]) for key in TRACE_COMMANDS}


def require_command_parity(errors: dict[str, float], tolerance: float = COMMAND_TOLERANCE) -> None:
    """Raise unless every command's error is within ``tolerance``; NaN fails (``not error <= tolerance``)."""
    failed = [f"{name} {error}" for name, error in errors.items() if not error <= tolerance]
    if failed:
        raise RuntimeError(
            "Parity check failed: the simulation streams other commands than the runtime's command law:"
            f" {'; '.join(failed)} (tolerance {tolerance:g})."
        )


def trace_command_errors(
    trace: dict[str, np.ndarray], contract: DanceContract, joints: "ReferenceTrackingJointPositionAction", ended: bool
) -> dict[str, float]:
    """The command errors of a trace recorded by :class:`CommandRecorder` (:func:`runtime_command_errors`).

    Every row but one the episode ended in is compared: that row holds the commands of the reset. The joint range is the
    task's (:data:`COMMAND_RANGE`).

    Raises:
        RuntimeError: No row is left to compare: a check of nothing would pass on NaN only.
    """
    decisions = len(trace["action"]) - int(ended)
    if decisions < 1:
        reason = "its episode ended in its first decision" if ended else "it holds no decision"
        raise RuntimeError(
            f"The trace has no command to check against the runtime's command law: {reason}. Record more decisions"
            " (--trace_steps) of an episode that does not end in its first decision."
        )
    joint_range = joints.position_limits[0].cpu().numpy()
    return runtime_command_errors(trace, contract, joint_range[:, 0], joint_range[:, 1], decisions)


class CommandRecorder:
    """Records the commands of each decision of the trace from the action terms, as the command parity needs them.

    The command time (``time``) is read before the environment steps: the decision's actions are processed with it and
    the environment advances it after the physics steps. After the step come the joint term's decision target
    (``joint_target``), the joint target it streamed last (``joint_stream_target``), the base command (``se2_command``)
    and the joints measured on the physics step of the decision's last send (``joint_stream_position``): the runtime
    clips that command around them. A hook on the joint term keeps the joints of every physics step of the decision
    before the term streams; the trace must start with the terms' stream clock, at a reset.

    Args:
        joints: The joint action term.
        base: The base action term.
        command: The motion command.
        decimation: Physics steps per decision.
        physics_dt: Physics step [s].
    """

    KEYS = ("time", "joint_target", "se2_command", "joint_stream_target", "joint_stream_position")
    """Trace keys the recorder fills; the caller makes them lists."""

    def __init__(
        self,
        joints: "ReferenceTrackingJointPositionAction",
        base: "Se2VelocityAction",
        command: "MotionPhaseCommand",
        decimation: int,
        physics_dt: float,
    ):
        self._joints, self._base, self._command = joints, base, command
        self._decimation, self._physics_dt = decimation, physics_dt
        # one buffer for the trace: the hook writes into it every physics step
        self._step_positions = torch.zeros(decimation, len(joints.joint_names), device=joints.device)
        self.physics_steps = 0
        """Physics steps the hook has seen since the recorder was installed."""
        before_each_physics_step(joints, self._keep_joint_positions)

    def _keep_joint_positions(self) -> None:
        self._step_positions[self.physics_steps % self._decimation] = self._joints.measured_joint_pos[0]
        self.physics_steps += 1

    def before_step(self, trace: dict[str, list]) -> None:
        """Record what the decision starts from; call before the environment steps."""
        trace["time"].append(float(self._command.time[0]))

    def after_step(self, trace: dict[str, list], decision: int) -> None:
        """Record the commands of decision ``decision`` (0 at the trace's start); call after the environment steps."""
        trace["joint_target"].append(self._joints.processed_actions[0].cpu().numpy().copy())
        trace["se2_command"].append(self._base.processed_actions[0].cpu().numpy().copy())
        trace["joint_stream_target"].append(self._joints.streamed_target[0].cpu().numpy().copy())
        sent = last_send_step(decision, self._decimation, self._physics_dt, self._joints.cfg.stream_rate)
        trace["joint_stream_position"].append(self._step_positions[sent].cpu().numpy().copy())

    def check_sampling(self, decisions: int) -> None:
        """Raise unless the actions were applied once per physics step of ``decisions`` decisions: the joints at the
        sends assume it (:func:`check_physics_step_sampling`)."""
        check_physics_step_sampling(self.physics_steps, decisions, self._decimation)


def main() -> None:
    env_cfg, agent_cfg = resolve_task_config(
        args_cli.task, "rsl_rl_cfg_entry_point", play_mode=True, overrides=overrides
    )
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
    checkpoint = Path(args_cli.checkpoint).resolve()
    # on the configuration as the command line left it; it also selects the run's motion
    training = require_training_config(
        checkpoint, env_cfg, agent_cfg, overrides=overrides, allow=args_cli.allow_config_mismatch
    )
    # from the configuration, so that a task the runtime cannot run fails before the simulator starts
    jcfg, bcfg = env_cfg.actions.joints, env_cfg.actions.base
    clips = {
        "agent clip_actions": agent_cfg.clip_actions,
        "actions.joints.clip": jcfg.clip,
        "actions.base.clip": bcfg.clip,
    }
    if clipped := [name for name, clip in clips.items() if clip is not None]:
        raise RuntimeError(f"The runtime does not clip actions; the task clips with {', '.join(clipped)}.")
    require_runtime_rates(env_cfg.sim.dt * env_cfg.decimation, jcfg.stream_rate, bcfg.stream_rate)
    env_cfg.scene.num_envs = 1
    prepare_rollout_cfg(env_cfg, agent_cfg, whole_motion=False)
    # the task's odometry noise goes with the corruption; this keeps an override of drift_std, which applies
    # whatever the corruption says, out of the trace the runtime is checked against
    env_cfg.observations.policy.base_pose_error.params["drift_std"] = 0.0
    # from rest, as the robot starts: the runtime observes zero base velocity at decision 0, a simulation at rest too
    env_cfg.events.reset_to_reference.params["joint_velocity_scale_range"] = (0.0, 0.0)
    base_velocity_source, training["base_velocity_source"] = base_velocity_sources(env_cfg, checkpoint)
    output = Path(
        args_cli.output or PROJECT_DIR / "deploy" / "bundles" / f"dance_{checkpoint.parent.name}_{checkpoint.stem}"
    )
    if output.exists() and not args_cli.overwrite:
        raise FileExistsError(f"{output} exists; pass --overwrite.")

    with launch_simulation(env_cfg, args_cli):
        # USD once Kit runs, which brings its own pxr; before the trace, so that a failure costs no rollout
        assets = asset_record(env_cfg, DEFAULT_URDF)
        env = RslRlVecEnvWrapper(gym.make(args_cli.task, cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
        runner = create_rsl_rl_runner(env, agent_cfg)
        runner.load(str(checkpoint))
        policy = runner.get_inference_policy(device=env.unwrapped.device)
        base_env = env.unwrapped
        terms = tuple(base_env.observation_manager.active_terms["policy"])
        if terms not in (RUNTIME_TERMS, RUNTIME_TERMS[:-1]):
            raise RuntimeError(f"The runtime builds {RUNTIME_TERMS}, the task observes {terms}.")
        sizes = [math.prod(shape) for shape in base_env.observation_manager.group_obs_term_dim["policy"]]
        if tuple(base_env.action_manager.active_terms) != ("joints", "base"):
            raise RuntimeError("The runtime expects the action terms ('joints', 'base').")
        command = base_env.command_manager.get_term("motion")
        joints = base_env.action_manager.get_term("joints")
        base = base_env.action_manager.get_term("base")
        jcfg, bcfg = joints.cfg, base.cfg
        robot = command.robot
        # the decision period the environment really has
        require_runtime_rates(base_env.step_dt, jcfg.stream_rate, bcfg.stream_rate)

        # after the reset of the wrapper, so that the trace starts with the terms' stream clock
        recorder = CommandRecorder(joints, base, command, base_env.cfg.decimation, base_env.physics_dt)

        # -- trace of one deterministic episode with the rsl_rl policy
        trace = {
            key: []
            for key in (
                "observation",
                "action",
                "time",
                "base_pose",
                "joint_target",
                "se2_command",
                "joint_stream_target",
                "joint_stream_position",
            )
        }
        ended = False
        obs = env.get_observations()
        for decision in range(args_cli.trace_steps):
            with torch.inference_mode():
                trace["observation"].append(obs["policy"][0].cpu().numpy().copy())
                recorder.before_step(trace)
                trace["base_pose"].append(command.base_pose[0].cpu().numpy().copy())
                action = policy(obs)
                trace["action"].append(action[0].cpu().numpy().copy())
                obs, _, dones, _ = env.step(action)
                recorder.after_step(trace, decision)
                if bool(dones[0]):
                    ended = True
                    break
        recorder.check_sampling(len(trace["action"]))
        trace = {key: np.asarray(value, dtype=np.float32) for key, value in trace.items()}
        # what the runtime computes from the odometry, not the simulation's own term: the parity then checks the rule
        trace["base_velocity_b"] = runtime_base_velocities(trace["base_pose"], base_env.step_dt).astype(np.float32)

        state_dict = {key: value.detach() for key, value in policy.state_dict().items()}
        normalizer = getattr(policy, "obs_normalizer", None)
        eps = float(getattr(normalizer, "eps", 0.0))
        weights, biases = fold_normalization(state_dict, eps, env.num_actions)
        joint_names = joints.joint_names
        default = robot.data.default_joint_pos.torch[0, joints.joint_ids].cpu().numpy()
        velocity = joints.velocity_limit.cpu().numpy()
        import isaaclab.utils.string as string_utils

        from rby1_lab.tasks.dance.config.rby1.dance_env_cfg import URDF_VELOCITY_LIMIT

        urdf_velocity = np.asarray(string_utils.resolve_matching_names_values(URDF_VELOCITY_LIMIT, joint_names)[2])
        acceleration = joints.acceleration_limit.cpu().numpy()
        if not isinstance(jcfg.scale, float):
            raise RuntimeError("The runtime expects one joint action scale.")

        staging = output.with_name(output.name + ".staging")
        shutil.rmtree(staging, ignore_errors=True)
        staging.mkdir(parents=True)
        arrays = {f"weight_{i}": w for i, w in enumerate(weights)} | {f"bias_{i}": b for i, b in enumerate(biases)}
        np.savez(staging / "policy.npz", activation=np.array("elu"), **arrays)
        write_onnx(staging / "policy.onnx", weights, biases)
        shutil.copyfile(command.motion.path, staging / "motion.npz")
        np.savez(staging / "trace.npz", **trace)
        files = ("policy.npz", "policy.onnx", "motion.npz", "trace.npz")
        contract = {
            "schema_version": 4,
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "task": args_cli.task,
            "checkpoint": project_path(checkpoint),
            "robot": {"model": "m"},
            "motion": {"file": "motion.npz", "source": project_path(command.motion.path)},
            "control": {
                "rate": float(jcfg.stream_rate),
                "decision_rate": 1.0 / base_env.step_dt,
                "joint_names": joint_names,
                "default_joint_position": default.round(6).tolist(),
                "velocity_limit": velocity.round(6).tolist(),
                "urdf_velocity_limit": urdf_velocity.round(6).tolist(),
                "acceleration_limit": acceleration.round(6).tolist(),
                "minimum_time": jcfg.minimum_time,
                "cutoff_frequency": jcfg.cutoff_frequency,
                "control_hold_time": CONTROL_HOLD_TIME,
                "max_target_lead": jcfg.max_target_lead,
                "target_interpolation": "smooth" if getattr(jcfg, "smooth_targets", False) else "hold",
                "se2": {
                    "velocity_limit": list(bcfg.velocity_limit),
                    "acceleration_limit": list(bcfg.acceleration_limit),
                    "minimum_time": bcfg.minimum_time,
                    "hold_time": SE2_HOLD_TIME,
                    "reference_interpolation": "smooth" if getattr(bcfg, "smooth_reference", False) else "hold",
                    "wheel_speed_limit": bcfg.wheel_speed_limit,
                    "wheel_radius": bcfg.wheel_radius,
                    "mecanum_lever": bcfg.mecanum_lever,
                },
            },
            "policy": {
                "default_backend": "numpy",
                "files": {"numpy": "policy.npz", "onnxruntime": "policy.onnx"},
                "observation": {
                    "terms": [{"name": n, "size": s} for n, s in zip(terms, sizes, strict=False)],
                    "reference_offsets": list(command.cfg.reference_offsets),
                    "base_velocity_source": base_velocity_source,
                },
                "action": {"joint_scale": jcfg.scale, "base_scale": list(bcfg.scale)},
            },
            "sha256": {name: hashlib.sha256((staging / name).read_bytes()).hexdigest() for name in files},
            "training": training,
            "assets": assets,
        }
        (staging / "contract.json").write_text(json.dumps(contract, indent=2) + "\n")

        # -- parity: exported network and runtime observations
        loaded = load_dance_contract(staging)
        parity = {}
        for name, backend in (
            ("numpy", NumpyPolicy(staging / "policy.npz")),
            ("onnxruntime", OnnxPolicy(staging / "policy.onnx")),
        ):
            # both backends return one reused buffer: copy each row before the next call
            exported = np.stack([backend(o).copy() for o in trace["observation"]])
            parity[f"{name}_action_max_error"] = max_abs_error(exported, trace["action"])
        builder = DanceObservationBuilder(loaded, loaded.load_motion())
        built = np.stack(
            [
                builder.build(
                    float(trace["time"][k]),
                    trace["base_pose"][k].astype(np.float64),
                    trace["base_velocity_b"][k],
                    trace["action"][k - 1] if k > 0 else np.zeros(env.num_actions),
                ).copy()
                for k in range(len(trace["observation"]))
            ]
        )
        parity["observation_max_error"] = max_abs_error(built, trace["observation"])
        parity["observation_term_max_error"] = observation_term_errors(built, trace["observation"], terms, sizes)
        # the runtime must stream targets and base commands the way the environment did
        interpolation = {
            "target_interpolation": "smooth" if getattr(jcfg, "smooth_targets", False) else "hold",
            "se2_reference_interpolation": "smooth" if getattr(bcfg, "smooth_reference", False) else "hold",
        }
        for name, expected in interpolation.items():
            if getattr(loaded, name) != expected:
                raise RuntimeError(
                    f"Parity check failed: runtime {name} is {getattr(loaded, name)!r}, not {expected!r}"
                )
        parity.update(interpolation)
        # and with the numbers the runtime computes
        command_errors = trace_command_errors(trace, loaded, joints, ended)
        parity.update(command_errors)
        parity["command_range"] = COMMAND_RANGE
        print(json.dumps(parity, indent=1))
        # first: a failure then names the term
        require_observation_term_parity(parity["observation_term_max_error"])
        require_parity(parity)
        require_command_parity(command_errors)
        contract["parity"] = parity
        (staging / "contract.json").write_text(json.dumps(contract, indent=2) + "\n")
        shutil.rmtree(output, ignore_errors=True)
        staging.rename(output)
        print(f"wrote {output}")
        env.close()


if __name__ == "__main__":
    main()
