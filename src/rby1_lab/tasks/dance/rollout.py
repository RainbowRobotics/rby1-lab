# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Whole-motion rollouts of the dance task, for ``scripts/evaluate_dance.py`` and ``scripts/record_dance_rollout.py``.

One definition of the rollout: the deterministic settings (:func:`prepare_rollout_cfg`), the number of decisions
(:func:`decision_steps`), how an environment that ends early is counted (:func:`record_ended`, :func:`ended_reasons`),
the per-physics-step hook (:func:`before_each_physics_step`, :func:`check_physics_step_sampling`) with the extremes it
collects (:class:`PhysicsExtremes`), the tracking errors at the time of the measured state (:func:`tracking_errors`)
and the report arithmetic (:func:`summarize_tracking`, :func:`outside_support_seconds`). :class:`DanceMetrics`
accumulates all of it over an evaluation and builds the evaluation report; :class:`EvaluationRun` is what the report
names besides the measurements.

The scripts that run a checkpoint (these two and ``scripts/export_dance_policy.py``) also share its check against the
configuration it was trained with (:func:`require_training_config`), the choice of the checkpoint when none is named
(:func:`default_checkpoint`), the link-torque tool call (:func:`link_torque_report`, :func:`torque_failure`) and the
provenance they write (:func:`project_path`, :func:`file_sha256`, :func:`asset_record`).

The module imports only torch, NumPy and PyYAML, so its unit tests run without a simulator; the environment's objects
come in as arguments, and the few functions that need Isaac Lab or USD import it when they are called.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import re
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from rby1_lab.assets import RBY1_LAB_ASSETS_DIR, rby1_models

EFFORT_SATURATION = 0.99
"""Fraction of a joint's simulated effort limit from which :class:`PhysicsExtremes` counts the drive as saturated."""


def prepare_rollout_cfg(env_cfg: Any, agent_cfg: Any, *, whole_motion: bool) -> int:
    """Make a dance task configuration deterministic: start of the motion, no corruption, a fixed seed.

    Every environment starts at the beginning of the motion without joint noise, the policy observations are not
    corrupted and the episode clock never times out. The dance task's odometry noise is the ``base_pose_error``
    term's noise model (:class:`~rby1_lab.tasks.dance.mdp.OdometryErrorNoiseCfg`), so it goes with the corruption. A
    noise an observation term adds itself, such as an override of that term's ``drift_std``, is not corruption and is
    left to the caller. The environment seed is the agent's unless one was given (``env.seed=``).

    Args:
        env_cfg: Configuration of a dance task (``RBY1MDanceEnvCfg``); changed in place.
        agent_cfg: Its rsl_rl agent configuration, whose ``seed`` is the default.
        whole_motion: Remove the ``motion_finished`` termination, so the rollout runs as long as the caller steps it
            (see :func:`decision_steps`): nothing then ends at the motion's end, the reference holds its last frame,
            and every termination is a failure.

    Returns:
        The environment seed.
    """
    env_cfg.events.reset_to_reference.params.update({"random_start": False, "joint_position_noise": 0.0})
    env_cfg.observations.policy.enable_corruption = False
    env_cfg.episode_length_s = 1.0e4
    if env_cfg.seed is None:
        env_cfg.seed = agent_cfg.seed
    if whole_motion:
        # the termination manager skips terms set to None
        env_cfg.terminations.motion_finished = None
    return env_cfg.seed


def decision_steps(duration: float, step_dt: float) -> int:
    """Decisions that cover a motion of ``duration`` [s] at one decision per ``step_dt`` [s].

    The runtime streams ``round(duration * rate)`` commands and decides every ``step_dt``, which is this ceiling: 131
    for 13.1 s at 10 Hz, 121 for 12.1 s (a floor gives 120). The tolerance keeps a whole number of decisions that
    rounding in ``frames / fps`` puts a hair above itself from counting one more.
    """
    return math.ceil(duration / step_dt - 1e-6)


def record_ended(alive: torch.Tensor, ended_at: torch.Tensor, dones: torch.Tensor, time: float) -> torch.Tensor:
    """Mark the environments that ended in the step just taken; both state tensors are changed in place.

    Call it right after ``env.step``, before anything is measured: an environment that ended has already been reset.
    An environment that ended keeps its first end time, whatever its restarted episodes do.

    Args:
        alive: Whether each environment still runs its first episode, shape (N,), bool.
        ended_at: Time each environment ended at, NaN while it runs, shape (N,).
        dones: Terminations of the step, shape (N,).
        time: Time of the rollout clock at the end of the step, ``(step + 1) * step_dt`` [s] (not the command time,
            which is one decision later).

    Returns:
        The environments that ended in this step, shape (N,), bool.
    """
    ended = dones.bool() & alive
    ended_at.masked_fill_(ended, time)
    alive &= ~ended
    return ended


def ended_reasons(termination_manager: Any, env_ids: torch.Tensor | Sequence[int]) -> list[list[str]]:
    """Names of the termination terms that fired for each of ``env_ids`` in the step just taken.

    The termination manager keeps the terms' values of the last step after it resets the environments.
    """
    names = list(termination_manager.active_terms)
    fired = torch.stack([termination_manager.get_term(name) for name in names], dim=-1)[env_ids]
    return [[name for name, hit in zip(names, row, strict=True) if hit] for row in fired.bool().tolist()]


def final_frame_on_grid(ended: bool, counter: int, every: int) -> bool:
    """Whether a recording that keeps every ``every``-th physics state also keeps the final one.

    ``counter`` physics steps have run and the states ``0, every, 2 * every, ...`` below it are kept; the final state
    is the one after the last step. A rollout that ended early has no final state of its own: the environment was
    reset.
    """
    return not ended and counter % every == 0


def before_each_physics_step(term: Any, callback: Callable[[], None]) -> None:
    """Call ``callback`` every physics step, before the action term ``term`` applies its action.

    The action manager applies every term once per physics step, after the scene took the previous step's state, so
    the callback sees the state the step starts from. Replaces ``term.apply_actions`` once; call it once per term.
    """
    apply_actions = term.apply_actions

    def callback_then_apply() -> None:
        callback()
        apply_actions()

    term.apply_actions = callback_then_apply


def check_physics_step_sampling(samples: int, decisions: int, decimation: int) -> None:
    """Raise unless the hook of :func:`before_each_physics_step` ran once per physics step of ``decisions`` decisions.

    A physics backend that runs the whole decimation in one call (``handles_decimation``) applies the actions once
    per decision, so the hook would sample at the decision rate while the report claims the physics rate.
    """
    if samples != decisions * decimation:
        raise RuntimeError(
            f"The actions were applied {samples} times in {decisions} decisions of {decimation} physics steps: this"
            " physics backend does not apply them every physics step, which the per-physics-step sampling needs."
        )


class PhysicsExtremes:
    """Worst values over a rollout of quantities sampled every physics step, for the environments still running.

    Per joint: the peak speed over its limit and the peak controller error (:meth:`update`); the peak applied and
    computed (unclipped) effort over the simulated effort limit, and the most time in total one environment spent at
    :data:`EFFORT_SATURATION` of that limit or above (:meth:`update_effort`). Per capsule pair: the smallest distance,
    with the smallest overall and its time, and the smallest of the samples taken at decisions (the earlier sampling
    rate, for comparison). The buffers are allocated once.

    Args:
        num_envs: Number of environments.
        num_joints: Number of joints.
        num_pairs: Number of capsule pairs.
        sample_dt: Time between two samples [s].
        device: Device of the samples.
    """

    def __init__(self, num_envs: int, num_joints: int, num_pairs: int, sample_dt: float, device: torch.device | str):
        self.sample_dt = sample_dt
        self.peak_speed_ratio = torch.zeros(num_joints, device=device)
        self.peak_controller_error = torch.zeros(num_joints, device=device)
        self.peak_effort_ratio = torch.zeros(num_joints, device=device)
        self.peak_computed_effort_ratio = torch.zeros(num_joints, device=device)
        self.min_pair_distance = torch.full((num_pairs,), math.inf, device=device)
        self.min_distance = torch.tensor(math.inf, device=device)
        self.min_distance_time = torch.tensor(math.nan, device=device)
        """Sample time of :attr:`min_distance` [s]; NaN before an environment that runs was sampled."""
        self.min_distance_at_decisions = torch.tensor(math.inf, device=device)
        self._saturated_samples = torch.zeros(num_envs, num_joints, dtype=torch.int32, device=device)

    @property
    def effort_saturated_seconds(self) -> torch.Tensor:
        """Per joint, the most time [s] in total one environment spent at or above :data:`EFFORT_SATURATION` of
        the limit, not the longest stretch."""
        return self._saturated_samples.amax(dim=0) * self.sample_dt

    def update(
        self,
        alive: torch.Tensor,
        *,
        speed_ratio: torch.Tensor,
        controller_error: torch.Tensor,
        pair_distance: torch.Tensor,
        time: float,
        at_decision: bool,
    ) -> None:
        """Take one sample of the state.

        Args:
            alive: Environments whose sample counts, shape (N,), bool.
            speed_ratio: Joint speed over its limit, shape (N, J).
            controller_error: Distance between the controller's reference and the joint [rad], shape (N, J).
            pair_distance: Capsule distances [m], shape (N, P).
            time: Time of the sample [s].
            at_decision: Whether the sample is the state a decision is taken in.
        """
        running = alive.unsqueeze(-1)
        # masked rather than indexed: no host synchronization and no buffers that depend on how many still run
        for peak, value in ((self.peak_speed_ratio, speed_ratio), (self.peak_controller_error, controller_error)):
            torch.maximum(peak, torch.where(running, value, 0.0).amax(dim=0), out=peak)
        distance = torch.where(running, pair_distance, math.inf)
        torch.minimum(self.min_pair_distance, distance.amin(dim=0), out=self.min_pair_distance)
        smallest = distance.amin()
        self.min_distance_time.masked_fill_(smallest < self.min_distance, time)
        torch.minimum(self.min_distance, smallest, out=self.min_distance)
        if at_decision:
            torch.minimum(self.min_distance_at_decisions, smallest, out=self.min_distance_at_decisions)

    def update_effort(self, alive: torch.Tensor, *, applied_ratio: torch.Tensor, computed_ratio: torch.Tensor) -> None:
        """Take one sample of the drives' effort, the one of a physics step that ran.

        Args:
            alive: Environments whose sample counts, shape (N,), bool.
            applied_ratio: Magnitude of the applied effort over the simulated effort limit, shape (N, J).
            computed_ratio: Magnitude of the computed effort, before the limit clips it, over that limit, shape (N, J).
        """
        running = alive.unsqueeze(-1)
        for peak, value in ((self.peak_effort_ratio, applied_ratio), (self.peak_computed_effort_ratio, computed_ratio)):
            torch.maximum(peak, torch.where(running, value, 0.0).amax(dim=0), out=peak)
        self._saturated_samples += running & (applied_ratio >= EFFORT_SATURATION)


def _wrap(angle: torch.Tensor) -> torch.Tensor:
    """Angles wrapped into ``[-pi, pi]``: :func:`~.mdp.commands.wrap_angle`, which needs Isaac Lab to import."""
    return torch.atan2(torch.sin(angle), torch.cos(angle))


def tracking_errors(command: Any) -> dict[str, torch.Tensor]:
    """Errors of the measured state against the reference at the motion time of that state.

    Read between steps: the motion command then already holds the next decision's reference, one step after the
    state (:attr:`~.mdp.commands.MotionPhaseCommand.state_time`).

    Args:
        command: The task's :class:`~.mdp.commands.MotionPhaseCommand`.

    Returns:
        ``time`` (N,) [s]; ``joint_reference`` and ``joint_error`` (absolute) (N, J) [rad]; ``keypoint_error`` (N, B)
        [m], the distance per keypoint in the base frame; ``base_position_error`` (N,) [m]; ``base_yaw_error`` (N,)
        [rad], wrapped and absolute.
    """
    time = command.state_time
    reference = command.reference_at(time)
    joint_pos = command.robot.data.joint_pos.torch[:, command.joint_ids]
    base_error = reference["base_pose"] - command.base_pose
    return {
        "time": time,
        "joint_reference": reference["joint_pos"],
        "joint_error": (joint_pos - reference["joint_pos"]).abs(),
        "keypoint_error": torch.linalg.norm(command.keypoints_b - reference["keypoints_b"], dim=-1),
        "base_position_error": torch.linalg.norm(base_error[:, :2], dim=1),
        "base_yaw_error": _wrap(base_error[:, 2]).abs(),
    }


def summarize_tracking(
    errors: dict[str, torch.Tensor], joint_names: Sequence[str], body_names: Sequence[str]
) -> dict[str, dict]:
    """The tracking blocks of the evaluation report from every sample of :func:`tracking_errors`.

    Args:
        errors: ``joint_error`` (S, J), ``keypoint_error`` (S, B), ``base_position_error`` (S,) and ``base_yaw_error``
            (S,), one row per environment and decision that was measured.
        joint_names: Names of the J joints.
        body_names: Names of the B keypoint bodies.

    Returns:
        ``joint_error_deg`` (mean, p95, the five joints with the largest mean), ``keypoint_error_cm`` (mean per body),
        ``base_position_error_cm`` and ``base_yaw_error_deg`` (mean, max), rounded to 0.01.
    """
    joint_error = errors["joint_error"].float()
    position_error = errors["base_position_error"].float()
    yaw_error = errors["base_yaw_error"].float()
    # numpy over every sample: torch.quantile refuses inputs above 2**24 elements
    p95 = float(np.quantile(joint_error.cpu().numpy(), 0.95))
    worst = sorted(zip(joint_names, joint_error.mean(dim=0).tolist(), strict=True), key=lambda kv: -kv[1])[:5]
    return {
        "joint_error_deg": {
            "mean": round(math.degrees(float(joint_error.mean())), 2),
            "p95": round(math.degrees(p95), 2),
            "worst_joint_mean": {name: round(math.degrees(e), 2) for name, e in worst},
        },
        "keypoint_error_cm": {
            name: round(100.0 * e, 2)
            for name, e in zip(body_names, errors["keypoint_error"].float().mean(dim=0).tolist(), strict=True)
        },
        "base_position_error_cm": {
            "mean": round(100.0 * float(position_error.mean()), 2),
            "max": round(100.0 * float(position_error.max()), 2),
        },
        "base_yaw_error_deg": {
            "mean": round(math.degrees(float(yaw_error.mean())), 2),
            "max": round(math.degrees(float(yaw_error.max())), 2),
        },
    }


def outside_support_seconds(margins: Sequence[torch.Tensor], step_dt: float) -> float:
    """Average time [s] an environment's zero-moment point spent outside the support polygon.

    Args:
        margins: Per decision, the support margins (environments measured at that decision, windows of the step);
            negative is outside.
        step_dt: Time between decisions [s].

    Returns:
        The fraction of measured (environment, window) samples outside, times the time the decisions cover. Without
        early ends this is the summed outside time over the number of environments; environments that ended early
        no longer dilute it.
    """
    outside = sum(int((margin < 0.0).sum()) for margin in margins)
    measured = sum(margin.numel() for margin in margins)
    return outside / measured * len(margins) * step_dt if measured else 0.0


_TRACKING_ERRORS: tuple[str, ...] = ("joint_error", "keypoint_error", "base_position_error", "base_yaw_error")
"""The errors of :func:`tracking_errors` that :func:`summarize_tracking` reports."""


def _ranked(names: Sequence[str], values: torch.Tensor, digits: int, *, smallest: bool = False, count: int = 6) -> dict:
    """The ``count`` largest (or smallest) of per-name ``values``, in that order, rounded to ``digits``."""
    pairs = sorted(zip(names, values.tolist(), strict=True), key=lambda kv: kv[1] if smallest else -kv[1])
    return {name: round(value, digits) for name, value in pairs[:count]}


def _concatenated(rows: Sequence[torch.Tensor]) -> torch.Tensor:
    """The rows recorded at each decision one after the other, as float32."""
    return torch.cat([row.reshape(-1, *row.shape[1:]) for row in rows]).float()


@dataclass(frozen=True)
class EvaluationRun:
    """What an evaluation ran, as its report names it besides the measurements (:meth:`DanceMetrics.report`).

    A parameter object: the script fills it during its setup, so that the report takes the run's description in one
    value and the measurements from :class:`DanceMetrics` alone.
    """

    task: str
    policy: str
    """The ``--policy`` choice; the report names the checkpoint instead when there is one."""
    checkpoint: str | Path | None
    motion: str | Path
    """The motion file the rollout played."""
    motion_duration: float
    """Duration of the motion [s]."""
    decisions: int
    """Decisions the rollout ran (:func:`decision_steps`)."""
    seed: int
    capsule_threshold: float
    """Capsule distance below which the self-collision penalty acts [m]."""
    observation_drift_std: float
    """Odometry drift the base pose observation adds although corruption is off [m]."""
    training: dict[str, Any] | None
    """The ``training`` block (:func:`require_training_config`); None without a checkpoint."""
    assets: dict[str, Any]
    """The ``assets`` block (:func:`asset_record`)."""
    torque_urdf: str | Path
    """Robot description of the link-torque tool (:func:`link_torque_report`)."""
    torque_smoothing: float
    """Gaussian sigma the link-torque tool smooths the positions with [s] (:data:`TORQUE_SMOOTHING`)."""


class DanceMetrics:
    """What the dance evaluation measures over a rollout, and the report it makes of it.

    The caller steps the environment and hands over what it reads, as tensors: every physics step the joint and base
    positions and the ratios :class:`PhysicsExtremes` keeps (:meth:`sample_physics_step`, from the hook of
    :func:`before_each_physics_step`); after every step the terminations (:meth:`end_step`) and then, while any
    environment runs, the tracking errors and support margins of the decision (:meth:`record_decision`). An
    environment counts until its first episode ends: :attr:`alive` leaves it out of every later sample.

    :meth:`report` builds the report (``report_version`` 2: its keys, their order and rounding), the link-torque tool
    gets :meth:`physics_trajectory` and :meth:`physics_lengths`. An accumulator: the loop hands over each sample as it
    reads it and only this class knows how samples become the report, so the script keeps stepping and file writing,
    and the report is tested without a simulator (the environment's objects stay with the caller).

    Args:
        num_envs: Number of environments.
        joint_names: Names of the J joints of the samples.
        body_names: Names of the B keypoint bodies of the tracking errors.
        pair_names: Names of the P capsule pairs.
        physics_dt: Time between two physics steps [s].
        decimation: Physics steps per decision.
        device: Device of the samples.
    """

    def __init__(
        self,
        num_envs: int,
        joint_names: Sequence[str],
        body_names: Sequence[str],
        pair_names: Sequence[str],
        *,
        physics_dt: float,
        decimation: int,
        device: torch.device | str,
    ):
        self.num_envs = num_envs
        self.joint_names = list(joint_names)
        self.body_names = list(body_names)
        self.pair_names = list(pair_names)
        self.physics_dt = physics_dt
        self.decimation = decimation
        self.alive = torch.ones(num_envs, dtype=torch.bool, device=device)
        """Whether each environment still runs its first episode."""
        self.ended_at = torch.full((num_envs,), math.nan, device=device)
        """Rollout time each environment ended at [s], NaN while it runs."""
        self.ended_terms: list[list[str]] = [[] for _ in range(num_envs)]
        """Termination terms that ended each environment, empty while it runs."""
        self.extremes = PhysicsExtremes(num_envs, len(self.joint_names), len(self.pair_names), physics_dt, device)
        self._positions: list[torch.Tensor] = []
        self._tracking: dict[str, list[torch.Tensor]] = {name: [] for name in _TRACKING_ERRORS}
        self._zmp_margins: list[torch.Tensor] = []
        self._zmp_margin_times: list[float] = []
        self._step_end_time: float | None = None

    @property
    def step_dt(self) -> float:
        """Time between decisions [s], the product Isaac Lab's ``ManagerBasedEnv.step_dt`` is.

        The report's one decision clock: the ends and margin times of :meth:`end_step` and the time outside the
        support use it, so they cannot disagree.
        """
        return self.physics_dt * self.decimation

    @property
    def physics_samples(self) -> int:
        """Samples :meth:`sample_physics_step` took so far."""
        return len(self._positions)

    def sample_physics_step(
        self,
        positions: torch.Tensor,
        *,
        speed_ratio: torch.Tensor,
        controller_error: torch.Tensor,
        pair_distance: torch.Tensor,
        applied_ratio: torch.Tensor,
        computed_ratio: torch.Tensor,
    ) -> None:
        """Take the sample of the state a physics step starts from; after the last step once more, of the final state.

        Args:
            positions: Joint and base positions, shape (N, D): the link torques need the accelerations between
                decisions.
            speed_ratio: Joint speed over its limit, shape (N, J).
            controller_error: Distance between the controller's reference and the joint [rad], shape (N, J).
            pair_distance: Capsule distances [m], shape (N, P).
            applied_ratio: Magnitude of the applied effort of the physics step before over the simulated effort
                limit, shape (N, J).
            computed_ratio: The same of the computed effort, before the limit clips it, shape (N, J).

        The first sample's efforts are left out: they are the reset's, computed before any action set a target.
        """
        sample = len(self._positions)
        self._positions.append(positions.clone())
        self.extremes.update(
            self.alive,
            speed_ratio=speed_ratio,
            controller_error=controller_error,
            pair_distance=pair_distance,
            time=sample * self.physics_dt,
            at_decision=sample > 0 and sample % self.decimation == 0,
        )
        if sample > 0:
            self.extremes.update_effort(self.alive, applied_ratio=applied_ratio, computed_ratio=computed_ratio)

    def end_step(self, step: int, dones: torch.Tensor, termination_manager: Any) -> None:
        """Mark the environments whose first episode ended in decision ``step``, with the terms that fired.

        Call it right after ``env.step``, before :meth:`record_decision` (:func:`record_ended`). The step ends at
        ``(step + 1) * step_dt`` of the rollout clock: the time of these ends and of the decision's margins.

        Args:
            step: Index of the decision just taken, from 0.
            dones: Terminations of the step, shape (N,).
            termination_manager: The environment's termination manager (:func:`ended_reasons`).
        """
        self._step_end_time = (step + 1) * self.step_dt
        ended = record_ended(self.alive, self.ended_at, dones, self._step_end_time)
        if ended.any():
            ids = ended.nonzero().squeeze(-1)
            for env_id, terms in zip(ids.tolist(), ended_reasons(termination_manager, ids), strict=True):
                self.ended_terms[env_id] = terms

    def record_decision(self, errors: Mapping[str, torch.Tensor], margin: torch.Tensor) -> None:
        """Keep the tracking errors and support margins of the step :meth:`end_step` marked last, for the environments
        still running.

        Args:
            errors: :func:`tracking_errors` of the decision's state; the keys the report does not use are ignored.
            margin: Margin of the zero-moment point inside the support polygon [m] per environment and moving window
                of the step, shape (N, W); negative is outside.
        """
        if self._step_end_time is None:
            raise RuntimeError("record_decision() needs the step's end time: call end_step() after env.step first")
        ids = self.alive.nonzero().squeeze(-1)
        for name, rows in self._tracking.items():
            rows.append(errors[name][ids])
        self._zmp_margins.append(margin[ids])
        self._zmp_margin_times.append(self._step_end_time)

    def physics_trajectory(self) -> np.ndarray:
        """Positions of every physics sample, shape (N, samples, D), for :func:`link_torque_report`."""
        return torch.stack(self._positions, dim=1).cpu().numpy()

    def physics_lengths(self) -> list[int]:
        """Physics samples of each environment that belong to its first episode: every sample for one that ran to
        the end, the samples before its end time for one that ended early."""
        return [
            int(round(float(t) / self.physics_dt)) if math.isfinite(t) else len(self._positions)
            for t in self.ended_at.tolist()
        ]

    def report(self, run: EvaluationRun, link_torque: dict[str, Any]) -> dict[str, Any]:
        """The evaluation report of what was recorded, JSON-ready and in its key order.

        Args:
            run: What the evaluation ran.
            link_torque: The link-torque tool's report on :meth:`physics_trajectory`, or its error
                (:func:`link_torque_report`).
        """
        names, extremes = self.joint_names, self.extremes
        margins, margin_times = self._zmp_margins, self._zmp_margin_times
        ended_early = torch.isfinite(self.ended_at)
        tracking = summarize_tracking(
            {name: _concatenated(rows) for name, rows in self._tracking.items()}, names, self.body_names
        )
        return {
            "task": run.task,
            "policy": run.policy if run.checkpoint is None else project_path(run.checkpoint),
            "motion": project_path(run.motion),
            "motion_duration_s": round(run.motion_duration, 2),
            "environments": self.num_envs,
            "completed": int((~ended_early).sum()),
            "ended_early_at_s": [round(float(t), 2) for t in self.ended_at[ended_early].tolist()],
            **tracking,
            "peak_controller_error_rad (robot faults at 0.2)": _ranked(names, extremes.peak_controller_error, 3),
            "peak_speed_over_urdf_limit": _ranked(names, extremes.peak_speed_ratio, 3),
            "link_torque": link_torque,
            "min_zmp_margin_cm": round(100.0 * float(_concatenated(margins).min()), 2),
            "min_zmp_margin_at_s": round(
                margin_times[min(range(len(margins)), key=lambda i: float(margins[i].min()))], 1
            ),
            "zmp_outside_support_s": round(outside_support_seconds(margins, self.step_dt), 3),
            "min_capsule_distance_cm": round(100.0 * float(extremes.min_distance), 2),
            "closest_capsule_pairs_cm": _ranked(self.pair_names, 100.0 * extremes.min_pair_distance, 1, smallest=True),
            "capsule_penalty_threshold_cm": round(100.0 * run.capsule_threshold, 1),
            "report_version": 2,
            "report_note": (
                "Not comparable with reports without report_version: tracking is now measured against the reference"
                " at the time of the measured state (before: one decision later), the whole motion runs"
                f" ({run.decisions} decisions), the run is seeded and the extrema are sampled every physics step."
                " The 1 cm odometry noise of base_pose_error is observation corruption now and off;"
                " observation_drift_std_m is what a drift_std override of the term still adds (0 without one)."
                " Reports made before the odometry noise became corruption show observation_drift_std_m 0.01 and had"
                " the noise in the observation."
            ),
            "seed": run.seed,
            "ended_early_reason": [self.ended_terms[i] for i in ended_early.nonzero().squeeze(-1).tolist()],
            "min_capsule_distance_at_s": round(float(extremes.min_distance_time), 3),
            "min_capsule_distance_at_decisions_cm": round(100.0 * float(extremes.min_distance_at_decisions), 2),
            "peak_applied_effort_over_sim_limit": _ranked(names, extremes.peak_effort_ratio, 3),
            "peak_computed_effort_over_sim_limit": _ranked(names, extremes.peak_computed_effort_ratio, 3),
            "applied_effort_at_sim_limit_s": _ranked(names, extremes.effort_saturated_seconds, 3),
            "extrema_sampling_hz": round(1.0 / self.physics_dt),
            "extrema_note": (
                "peak_*, applied_effort_* and min_capsule_distance_* are sampled every physics step,"
                " min_capsule_distance_at_decisions_cm only at decisions (the sampling before report_version 2)."
                " An environment that ended early counts up to the state before its end (see ended_early_reason),"
                " so one that self_collision ended can show a larger distance than the one that ended it."
            ),
            "effort_note": (
                "Computed effort: the implicit drives' estimate stiffness * (target - position) + damping * (target"
                " velocity - velocity); applied effort: the same clipped at the simulated effort limit, so its peak"
                " is at most 1; Isaac Lab calls both approximate. Each is the effort of a physics step that ran: the"
                " value of the reset, computed before the first target, is left out."
                f" applied_effort_at_sim_limit_s is the most time in total one environment spent at"
                f" {EFFORT_SATURATION:g} of the limit or above. Where the simulated limit is the drive's current"
                " limit less its gravity share (rby1_drive_data.DANCE_EFFORT_LIMIT), this saturation is the"
                " simulation's only sign of that limit."
            ),
            "observation_drift_std_m": run.observation_drift_std,
            "checkpoint_sha256": run.training["checkpoint_sha256"] if run.training else None,
            "motion_sha256": file_sha256(run.motion),
            "assets": run.assets,
            "torque_tool": {"urdf": project_path(run.torque_urdf), "smoothing_s": run.torque_smoothing},
            "training": run.training,
        }


# -- the checkpoint, its training configuration and the provenance of a run (scripts-2, scripts-5, scripts-6)

PROJECT_DIR = Path(__file__).resolve().parents[4]
"""Root of the rby1_lab repository: reports, recordings and bundles name files relative to it (:func:`project_path`)."""

MOTIONS_DIR = RBY1_LAB_ASSETS_DIR / "motions"
"""Where a training motion that is no longer at its recorded path is looked up by file name."""

TORQUE_TOOL = PROJECT_DIR / "tools" / "dance" / "motion_torques.py"
"""The link-torque tool :func:`link_torque_report` runs in its own process."""

TORQUE_SMOOTHING = 0.012
"""Gaussian sigma [s] passed to the torque tool: ``motion_torques.SMOOTHING``, its default for simulated positions,
given explicitly so that the report names it (a test ties the two)."""

FLOAT_TOLERANCE = 1e-9
"""Relative and absolute tolerance within which two configuration floats are the same: the YAML file of a run holds
their shortest decimal, which need not round-trip to the bits the task computes now."""

MOTION_KEY = "commands.motion.motion_file"
OBSERVATION_GROUP = "observations.policy"
TERM_NAMES_KEY = f"{OBSERVATION_GROUP}.term_names"
"""Key of the policy's ordered observation term names among the differences (no configuration path)."""

RUN_CONFIG_KEY = "run_config"
"""Key of the difference a checkpoint without ``params/env.yaml`` next to it gives."""

ALLOW_ALL = "all"
"""Value of ``--allow-config-mismatch`` that runs whatever differs."""

DANCE_CONTROL_KEYS: tuple[str, ...] = (
    "decimation",
    "sim.dt",
    "commands.motion.joint_names",
    "commands.motion.body_names",
    "commands.motion.reference_offsets",
    *(
        f"actions.joints.{name}"
        for name in (
            "joint_names",
            "preserve_order",
            "scale",
            "offset",
            "use_default_offset",
            "clip",
            "velocity_limit",
            "acceleration_limit",
            "minimum_time",
            "cutoff_frequency",
            "max_target_lead",
            "stream_rate",
            "smooth_targets",
            "generator",
            "synchronization_groups",
            "controller",
        )
    ),
    *(
        f"actions.base.{name}"
        for name in (
            "joint_names",
            "scale",
            "clip",
            "velocity_limit",
            "acceleration_limit",
            "minimum_time",
            "stream_rate",
            "smooth_reference",
            "wheel_speed_limit",
            "wheel_radius",
            "mecanum_lever",
        )
    ),
    "scene.robot.soft_joint_pos_limit_factor",
    "scene.robot.init_state.joint_pos",
    "agent.actor.class_name",
    "agent.actor.hidden_dims",
    "agent.actor.activation",
    "agent.actor.obs_normalization",
    "agent.clip_actions",
    "agent.obs_groups",
)
"""Settings that decide what the policy observes and what its actions command, as dotted paths into the environment
configuration (``agent.`` paths into the agent's): decision and physics periods, the motion's joints, keypoints and
reference offsets, the action terms as the runtime reproduces them, the soft joint limits, the default joint pose (the
reference observation is relative to it, and the contract's ``default_joint_position`` is it) and the actor's layout.
A checkpoint trained with another value, or whose run did not record one, is refused unless
``--allow-config-mismatch`` names the key; so are other observation term names or order (:data:`TERM_NAMES_KEY`) and
another motion (:data:`MOTION_KEY`, compared by content)."""

DANCE_PLANT_KEYS: tuple[str, ...] = (
    "scene.robot.actuators",
    "scene.robot.spawn.usd_path",
    "actions",
    "commands",
    "events",
    "sim",
)
"""Subtrees whose differences are reported (``plant_differences``) but do not refuse a checkpoint: the simulated drives,
the robot's USD (by file name: the directory differs between computers), the action terms' settings that model the
robot's controller rather than the commands (controller period, command delay, randomization ranges) and their
classes, the motion command's class, the events and the physics settings. The keys of :data:`DANCE_CONTROL_KEYS` and
:data:`_UNREPORTED_KEYS` are left out. The policy commands the same on another plant, and running an older policy on
the corrected plant is what a re-evaluation is for. Observation settings other than the term names (parameters, noise,
the terms' functions) are reported the same way (``observation_differences``)."""

_UNREPORTED_KEYS: tuple[str, ...] = (
    MOTION_KEY,
    "commands.motion.debug_vis",
    "sim.device",
    "sim.render_interval",
    "sim.visualizer_cfgs",
    "sim.default_visualizer_cfg",
    "sim.logging_level",
    "sim.save_logs_to_file",
    "sim.log_dir",
    "actions.joints.reference_check",
)
"""Keys under :data:`DANCE_PLANT_KEYS` that are not compared: the motion (compared by content), the display, logging
and device settings, which change with the Isaac Lab version and the command line rather than the simulated robot, and
the start-up check of the reference motion, which only warns."""

_MOTION_OVERRIDE = re.compile(r"^\+{0,2}(?:env\.)?commands\.motion\.motion_file=")
"""A Hydra override of the motion file in any of its spellings (``x=``, ``+x=``, ``++x=``)."""


class _Absent:
    """A key that one of the two compared configurations does not have."""

    def __repr__(self) -> str:
        return "absent"


_ABSENT = _Absent()


class _TrainingConfigLoader(yaml.SafeLoader):
    """Reads the ``params/*.yaml`` Isaac Lab writes: ``!!python/tuple`` becomes a tuple and every other ``!!python/*``
    tag (slices, objects) None, so that nothing in the file is executed."""


_TrainingConfigLoader.add_constructor(
    "tag:yaml.org,2002:python/tuple", lambda loader, node: tuple(loader.construct_sequence(node, deep=True))
)
_TrainingConfigLoader.add_multi_constructor("tag:yaml.org,2002:python/", lambda loader, suffix, node: None)


def file_sha256(path: str | Path) -> str:
    """SHA-256 hex digest of a file."""
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def project_path(path: str | Path, project_dir: Path = PROJECT_DIR) -> str:
    """``path`` relative to the project when it lies inside it, else ``<parent>/<name>``.

    Reports, recordings and bundles leave the developer's computer: they name files the way any checkout finds them,
    and a checkpoint outside the project keeps its run name.
    """
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(project_dir.resolve()).as_posix()
    except ValueError:
        return f"{resolved.parent.name}/{resolved.name}" if resolved.parent.name else resolved.name


@dataclass(frozen=True)
class RunConfig:
    """The configuration a checkpoint was trained with, as its run recorded it (:func:`load_run_config`)."""

    directory: Path
    env: dict[str, Any]
    """``params/env.yaml``."""
    agent: dict[str, Any]
    """``params/agent.yaml``; empty when the run has none."""
    created_at: datetime
    """When the run started (``run.json``), else when ``params/env.yaml`` was written; time-zone aware."""

    @property
    def tree(self) -> dict[str, Any]:
        """The environment configuration with the agent's under ``agent``, the layout of :data:`DANCE_CONTROL_KEYS`."""
        return {**self.env, "agent": self.agent}


def _read_yaml(path: Path) -> dict[str, Any]:
    content = yaml.load(path.read_text(), Loader=_TrainingConfigLoader)
    return content if isinstance(content, dict) else {}


def load_run_config(checkpoint: str | Path) -> RunConfig | None:
    """The training configuration of the run directory a checkpoint lies in, or None without ``params/env.yaml``."""
    run_dir = Path(checkpoint).resolve().parent
    env_yaml, agent_yaml = run_dir / "params" / "env.yaml", run_dir / "params" / "agent.yaml"
    if not env_yaml.is_file():
        return None
    try:
        created_at = datetime.fromisoformat(json.loads((run_dir / "run.json").read_text())["created_at"])
    except (OSError, ValueError, KeyError, TypeError):
        # runs of Isaac Lab versions without the manifest
        created_at = datetime.fromtimestamp(env_yaml.stat().st_mtime, UTC)
    if created_at.tzinfo is None:
        created_at = created_at.replace(tzinfo=UTC)
    agent = _read_yaml(agent_yaml) if agent_yaml.is_file() else {}
    return RunConfig(run_dir, _read_yaml(env_yaml), agent, created_at)


def locate_recorded_file(recorded: str | None, search_dir: Path = MOTIONS_DIR) -> tuple[Path | None, str | None]:
    """A file a run recorded, at its path or else by its name in ``search_dir``.

    Returns:
        The file, or None when it is found nowhere; and a warning when another file of the same name stands in. The
        warning names the recorded path by :func:`project_path`: it goes into contracts and reports, and a run trained
        on another computer recorded that computer's home directory.
    """
    if not isinstance(recorded, str) or not recorded:
        return None, None
    path = Path(recorded)
    if path.is_file():
        return path, None
    substitute = search_dir / path.name
    if substitute.is_file():
        stands_in = f"{project_path(substitute)}, the file of the same name, stands in"
        return substitute, f"{project_path(recorded)} does not exist; {stands_in}."
    return None, None


def motion_named(overrides: Sequence[str], motion_file: str, default_motion: str, motion_option: str | None) -> bool:
    """Whether the caller chose the motion rather than leaving the task's default.

    Either test alone is not enough: the text of an override that names the default file is a choice, and a value
    can differ from the default without an override of this key (another task variant).
    """
    return (
        motion_option is not None
        or any(_MOTION_OVERRIDE.match(override) for override in overrides)
        or str(motion_file) != str(default_motion)
    )


def _lookup(tree: Any, key: str) -> Any:
    for part in key.split("."):
        if not isinstance(tree, Mapping) or part not in tree:
            return _ABSENT
        tree = tree[part]
    return tree


def _same(trained: Any, current: Any) -> bool:
    """Whether two configuration values are equal: tuples equal lists, numbers agree within :data:`FLOAT_TOLERANCE`, a
    slice (read from the YAML file as None) equals None."""
    trained, current = (None if isinstance(value, slice) else value for value in (trained, current))
    if isinstance(trained, Mapping) and isinstance(current, Mapping):
        return trained.keys() == current.keys() and all(_same(trained[key], current[key]) for key in trained)
    if isinstance(trained, list | tuple) and isinstance(current, list | tuple):
        return len(trained) == len(current) and all(_same(a, b) for a, b in zip(trained, current, strict=True))
    if isinstance(trained, bool) or isinstance(current, bool):
        return type(trained) is type(current) and trained == current
    if isinstance(trained, int | float) and isinstance(current, int | float):
        both_nan = math.isnan(trained) and math.isnan(current)
        return both_nan or math.isclose(trained, current, rel_tol=FLOAT_TOLERANCE, abs_tol=FLOAT_TOLERANCE)
    return trained == current


def _jsonable(value: Any, absent: str) -> Any:
    if value is _ABSENT:
        return absent
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item, absent) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_jsonable(item, absent) for item in value]
    if value is None or isinstance(value, bool | int | float | str):
        return value
    return None if isinstance(value, slice) else str(value)


def _difference(key: str, trained: Any, now: Any) -> dict[str, Any]:
    return {"key": key, "trained": _jsonable(trained, "not recorded"), "now": _jsonable(now, "not in the task")}


def _leaves(tree: Any, prefix: str) -> dict[str, Any]:
    if isinstance(tree, Mapping) and tree:
        leaves = {}
        for name, value in tree.items():
            leaves |= _leaves(value, f"{prefix}.{name}")
        return leaves
    return {prefix: tree}


def _leaf_differences(
    trained: Mapping, current: Mapping, prefix: str, skip: Iterable[str] = (), normalize: Callable | None = None
) -> list[dict[str, Any]]:
    """Differences of every leaf under ``prefix``, apart from the subtrees ``skip``."""
    old, new = _leaves(_lookup(trained, prefix), prefix), _leaves(_lookup(current, prefix), prefix)
    skip = tuple(skip)
    differences = []
    for key in dict.fromkeys([*old, *new]):
        if any(key == other or key.startswith(f"{other}.") for other in skip):
            continue
        a, b = old.get(key, _ABSENT), new.get(key, _ABSENT)
        if normalize is not None:
            a, b = normalize(a), normalize(b)
        if a is _ABSENT or not _same(a, b):
            differences.append(_difference(key, a, b))
    return differences


def observation_term_names(tree: Mapping) -> list[str] | _Absent:
    """Names of the policy's observation terms in their order (terms set to None are not observed)."""
    group = _lookup(tree, OBSERVATION_GROUP)
    if not isinstance(group, Mapping):
        return _ABSENT
    return [name for name, term in group.items() if isinstance(term, Mapping) and "func" in term]


def config_differences(
    trained: Mapping, current: Mapping, keys: Sequence[str] = DANCE_CONTROL_KEYS
) -> list[dict[str, Any]]:
    """Differences of ``keys`` and of the observation term names between a run's configuration and the task's.

    Args:
        trained: :attr:`RunConfig.tree` of the run.
        current: The task's configuration in the same layout (``isaaclab.utils.class_to_dict`` of the environment
            configuration, with the agent's under ``agent``).
        keys: Dotted paths to compare.

    Returns:
        ``{key, trained, now}`` per difference, JSON-ready. A key the run did not record is a difference.
    """
    differences = []
    for key in keys:
        old, new = _lookup(trained, key), _lookup(current, key)
        if old is _ABSENT or not _same(old, new):
            differences.append(_difference(key, old, new))
    old_terms, new_terms = observation_term_names(trained), observation_term_names(current)
    if old_terms is _ABSENT or old_terms != new_terms:
        differences.append(_difference(TERM_NAMES_KEY, old_terms, new_terms))
    return differences


def observation_differences(trained: Mapping, current: Mapping) -> list[dict[str, Any]]:
    """Differences of the policy group's settings and of the terms both configurations observe (parameters, noise)."""
    old_terms, new_terms = observation_term_names(trained), observation_term_names(current)
    one_sided = set() if _ABSENT in (old_terms, new_terms) else set(old_terms) ^ set(new_terms)
    # the scripts run without corruption on purpose (prepare_rollout_cfg), whatever training and play mode set
    skip = [f"{OBSERVATION_GROUP}.enable_corruption", *(f"{OBSERVATION_GROUP}.{term}" for term in one_sided)]
    return _leaf_differences(trained, current, OBSERVATION_GROUP, skip=skip)


def plant_differences(trained: Mapping, current: Mapping) -> list[dict[str, Any]]:
    """Differences under :data:`DANCE_PLANT_KEYS`, leaf by leaf, without the keys of :data:`DANCE_CONTROL_KEYS` and
    :data:`_UNREPORTED_KEYS`."""
    differences = []
    for prefix in DANCE_PLANT_KEYS:
        skip = [key for key in (*DANCE_CONTROL_KEYS, *_UNREPORTED_KEYS) if key.startswith(f"{prefix}.")]
        normalize = _file_name if prefix == "scene.robot.spawn.usd_path" else None
        differences += _leaf_differences(trained, current, prefix, skip=skip, normalize=normalize)
    return differences


def _file_name(value: Any) -> Any:
    return Path(value).name if isinstance(value, str) else value


@dataclass(frozen=True)
class TrainingCheck:
    """What :func:`check_training_config` found."""

    run: RunConfig | None
    motion: Path
    """The motion file to run: the run's unless the caller named one."""
    motion_source: str
    """Where :attr:`motion` comes from: ``run``, ``named`` (by the caller) or ``task`` (its default)."""
    differences: list[dict[str, Any]]
    """Differences that refuse the checkpoint unless allowed: control settings, observation term names, the motion, a
    missing run configuration."""
    observation_differences: list[dict[str, Any]]
    plant_differences: list[dict[str, Any]]
    warnings: list[str]


def check_training_config(
    run: RunConfig | None,
    current: Mapping,
    *,
    motion_file: str | Path,
    motion_is_named: bool,
    motions_dir: Path = MOTIONS_DIR,
) -> TrainingCheck:
    """Compare a run's configuration with the task's and choose the motion.

    Without a named motion the run's is used (found at its recorded path, else by file name in ``motions_dir``). A
    named motion must have the content of the run's; when the run's file is found nowhere, the same file name is
    accepted with a warning. A motion file changed after the run started is a warning: no run recorded the content it
    trained on.

    Args:
        run: The checkpoint's run configuration; None when it has none.
        current: The task's configuration in the layout of :attr:`RunConfig.tree`.
        motion_file: The task's motion file now.
        motion_is_named: Whether the caller chose ``motion_file`` (:func:`motion_named`).
        motions_dir: Where to look for a training motion that moved.
    """
    motion_file = Path(motion_file)
    differences, warnings = [], []
    if run is None:
        differences.append(_difference(RUN_CONFIG_KEY, _ABSENT, "no params/env.yaml next to the checkpoint"))
        if not motion_is_named:
            differences.append(_difference(MOTION_KEY, _ABSENT, project_path(motion_file)))
        return TrainingCheck(None, motion_file, "named" if motion_is_named else "task", differences, [], [], warnings)

    recorded = _lookup(run.env, MOTION_KEY)
    trained_motion, substitution = locate_recorded_file(recorded if isinstance(recorded, str) else None, motions_dir)
    if substitution:
        warnings.append(substitution)
    motion, source = motion_file, "named" if motion_is_named else "task"
    if trained_motion is None:
        # the recorded path by project_path: the block leaves this computer (see locate_recorded_file)
        recorded_name = Path(recorded).name if isinstance(recorded, str) else None
        shown = project_path(recorded) if isinstance(recorded, str) else recorded
        if motion_is_named and recorded_name == motion_file.name:
            warnings.append(
                f"the training motion {shown} is found nowhere; {motion_file.name} matches it by name only."
            )
        else:
            differences.append(_difference(MOTION_KEY, f"{shown} (found nowhere)", project_path(motion_file)))
    elif not motion_is_named:
        motion, source = trained_motion, "run"
    elif (trained_hash := file_sha256(trained_motion)) != (named_hash := file_sha256(motion_file)):
        differences.append(
            _difference(
                MOTION_KEY,
                f"{project_path(trained_motion)} (sha256 {trained_hash[:12]})",
                f"{project_path(motion_file)} (sha256 {named_hash[:12]})",
            )
        )
    if trained_motion is not None:
        modified = datetime.fromtimestamp(trained_motion.stat().st_mtime, UTC)
        if modified > run.created_at:
            warnings.append(
                f"{project_path(trained_motion)} changed at {modified:%Y-%m-%d %H:%M} UTC, after the run started"
                f" ({run.created_at.astimezone(UTC):%Y-%m-%d %H:%M} UTC): it may hold other content than the run"
                " trained on."
            )
    differences += config_differences(run.tree, current)
    return TrainingCheck(
        run,
        motion,
        source,
        differences,
        observation_differences(run.tree, current),
        plant_differences(run.tree, current),
        warnings,
    )


def require_allowed(
    differences: Sequence[Mapping[str, Any]], allow: str = "", always_allowed: Iterable[str] = ()
) -> None:
    """Raise unless every difference is allowed.

    Args:
        differences: :attr:`TrainingCheck.differences`.
        allow: The value of ``--allow-config-mismatch``: comma-separated keys, or ``all``.
        always_allowed: Keys the caller changed on purpose (``record_dance_rollout.py --base-*``).

    Raises:
        RuntimeError: Naming each difference that is not allowed and the exact option that would run the checkpoint.
    """
    allowed = {key.strip() for key in allow.split(",") if key.strip()}
    if ALLOW_ALL in allowed:
        return
    allowed |= set(always_allowed)
    blocking = [difference for difference in differences if difference["key"] not in allowed]
    if not blocking:
        return
    listing = "\n".join(f"  {d['key']}: trained {_shown(d['trained'])}, now {_shown(d['now'])}" for d in blocking)
    needed = ",".join(dict.fromkeys(d["key"] for d in differences if d["key"] not in set(always_allowed)))
    raise RuntimeError(
        "The checkpoint was trained with other settings than the task has now:\n"
        f"{listing}\n"
        f"Pass --allow-config-mismatch {needed} (or {ALLOW_ALL}) to run it anyway; the differences then go into the"
        " report."
    )


def _shown(value: Any, width: int = 160) -> str:
    text = value if isinstance(value, str) else json.dumps(value)
    return text if len(text) <= width else f"{text[: width - 3]}..."


def _version(distribution: str) -> str | None:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def training_record(checkpoint: str | Path, check: TrainingCheck) -> dict[str, Any]:
    """The ``training`` block of a report, a recording's metadata and a bundle contract.

    It ties the output to the checkpoint and to the configuration it was trained with by their sha256, and keeps the
    differences the run went ahead with. A report, a recording or a bundle names the same checkpoint and motion when
    their ``checkpoint_sha256`` and ``motion_sha256`` agree.
    """
    params = Path(checkpoint).resolve().parent / "params"
    return {
        "checkpoint": project_path(checkpoint),
        "checkpoint_sha256": file_sha256(checkpoint),
        "run_created_at": check.run.created_at.isoformat() if check.run else None,
        "config_sha256": {
            path.name: file_sha256(path) for path in (params / "env.yaml", params / "agent.yaml") if path.is_file()
        },
        "motion": project_path(check.motion),
        "motion_sha256": file_sha256(check.motion),
        "motion_source": check.motion_source,
        "config_differences": check.differences,
        "observation_differences": check.observation_differences,
        "plant_differences": check.plant_differences,
        "warnings": check.warnings,
        "isaaclab": _version("isaaclab"),
        "rsl_rl": _version("rsl-rl-lib"),
    }


def _print_differences(title: str, differences: Sequence[Mapping[str, Any]]) -> None:
    if differences:
        print(f"[training] {len(differences)} {title}:")
        for d in differences:
            print(f"  {d['key']}: trained {_shown(d['trained'])}, now {_shown(d['now'])}")


def _print_check(checkpoint: str | Path, check: TrainingCheck) -> None:
    started = f"run started {check.run.created_at.isoformat()}" if check.run else "no run configuration"
    source = {"run": "the run's", "named": "named", "task": "the task's default"}[check.motion_source]
    print(f"[training] {project_path(checkpoint)}: {started}; motion {project_path(check.motion)} ({source})")
    for warning in check.warnings:
        print(f"[training] warning: {warning}")
    _print_differences("simulation settings differ from training (reported, not refused)", check.plant_differences)
    _print_differences(
        "observation settings differ from training (reported, not refused)", check.observation_differences
    )


def require_training_config(
    checkpoint: str | Path,
    env_cfg: Any,
    agent_cfg: Any,
    *,
    overrides: Sequence[str] = (),
    motion_option: str | None = None,
    allow: str = "",
    always_allowed: Iterable[str] = (),
) -> dict[str, Any]:
    """Check a checkpoint against the configuration it was trained with, before the simulation starts.

    Runs the checkpoint's own motion unless one was named (``env_cfg`` is changed in place), prints what it found and
    raises on a difference that is not allowed (:func:`check_training_config`, :func:`require_allowed`). Call it on the
    configuration as the command line left it, before the script changes it for the rollout.

    Args:
        checkpoint: The model file.
        env_cfg: The task's environment configuration.
        agent_cfg: Its agent configuration, after ``handle_deprecated_rsl_rl_cfg`` (as training wrote it).
        overrides: The Hydra overrides of the command line.
        motion_option: A script's own motion option, if it was given.
        allow: The value of ``--allow-config-mismatch``.
        always_allowed: Keys the script changed on purpose.

    Returns:
        The ``training`` block (:func:`training_record`).

    Raises:
        FileNotFoundError: No file at ``checkpoint``; a mistyped run directory would otherwise read as a run without
            configuration and ask for an allowance.
        RuntimeError: A difference that is not allowed.
    """
    if not Path(checkpoint).is_file():
        raise FileNotFoundError(f"No checkpoint at {Path(checkpoint).resolve()}.")
    # Isaac Lab only here, so that the module imports without it
    from isaaclab.utils.dict import class_to_dict

    current = {**class_to_dict(env_cfg), "agent": class_to_dict(agent_cfg)}
    motion_file = env_cfg.commands.motion.motion_file
    default_motion = type(env_cfg)().commands.motion.motion_file
    check = check_training_config(
        load_run_config(checkpoint),
        current,
        motion_file=motion_file,
        motion_is_named=motion_named(overrides, motion_file, default_motion, motion_option),
    )
    env_cfg.commands.motion.motion_file = str(check.motion)
    _print_check(checkpoint, check)
    require_allowed(check.differences, allow, always_allowed)
    # on the console too, not only in the output: ``all`` lets anything through
    _print_differences("settings differ from training and run as allowed", check.differences)
    return training_record(checkpoint, check)


def default_checkpoint(log_root: str | Path, task: str, load_run: str, load_checkpoint: str) -> str:
    """The checkpoint a script runs when none is named.

    With the agent's default patterns (``.*``, ``model_.*.pt``), the last checkpoint of the newest run of ``task`` by
    the start time its manifest (``run.json``) records: sorting run names, as ``get_checkpoint_path`` does, puts
    renamed runs (``stopped_...``) after every dated one. Other patterns select as ``agent.load_run`` and
    ``agent.load_checkpoint`` always did.

    Raises:
        ValueError: No run with a manifest and a checkpoint.
    """
    if (load_run, load_checkpoint) == (".*", "model_.*.pt"):
        from isaaclab_rl.entrypoints.common import resolve_checkpoint_selector

        try:
            return resolve_checkpoint_selector(
                str(log_root), "latest", library="rsl_rl", task=task, checkpoint_pattern=r"model_\d+\.pt"
            )
        except ValueError as error:
            # Isaac Lab's message suggests '--checkpoint latest', which these scripts do not take
            raise ValueError(
                f"No run of {task} with a run.json and a checkpoint in {log_root}: pass --checkpoint <model.pt>, or"
                " select a run with agent.load_run=<regex>."
            ) from error
    from isaaclab_tasks.utils.parse_cfg import get_checkpoint_path

    return get_checkpoint_path(str(log_root), load_run, load_checkpoint)


def link_torque_report(
    positions: np.ndarray,
    dof_names: Sequence[str],
    fps: float,
    lengths: Sequence[int],
    output: Path | None,
    *,
    urdf: str | Path,
    smoothing: float = TORQUE_SMOOTHING,
    tool: Path = TORQUE_TOOL,
) -> dict[str, Any]:
    """Torques the gears pass on to the links, by the torque tool in a separate process.

    Pinocchio is not loaded into the simulator's process, where its native libraries could clash with Isaac Sim's.

    Args:
        positions: Joint and base positions (envs, physics steps, dofs).
        dof_names: Names of the last axis of ``positions``.
        fps: Physics rate [Hz].
        lengths: Physics steps of each environment that belong to its run (fewer for runs that ended early).
        output: Directory to keep the trajectory in; a temporary one if ``None``.
        urdf: Robot description of the inverse dynamics and the ratings.
        smoothing: Gaussian sigma on the positions [s].
        tool: The tool (:data:`TORQUE_TOOL`).

    Returns:
        The tool's report; on a non-zero exit or output that is no JSON object, ``error`` (the last line of its
        stderr, or what went wrong) and ``stderr`` (its last 4000 characters) instead (:func:`torque_failure`).
    """
    with tempfile.TemporaryDirectory() as scratch:
        path = (output or Path(scratch)) / "physics_trajectory.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path, fps=np.float64(fps), dof_names=np.array(dof_names), positions=positions, lengths=np.array(lengths)
        )
        command = [sys.executable, str(tool), str(path), "--urdf", str(urdf), "--smoothing", repr(float(smoothing))]
        result = subprocess.run(command, capture_output=True, text=True)
    stderr = result.stderr.strip()
    if result.returncode != 0:
        error = stderr.splitlines()[-1] if stderr else f"{Path(tool).name} exited with status {result.returncode}"
        return {"error": error, "stderr": stderr[-4000:]}
    try:
        report = json.loads(result.stdout)
    except json.JSONDecodeError as error:
        return {"error": f"{Path(tool).name} printed no JSON report ({error})", "stderr": stderr[-4000:]}
    if not isinstance(report, dict):
        return {"error": f"{Path(tool).name} printed no JSON object", "stderr": stderr[-4000:]}
    return report


def torque_failure(report: Mapping[str, Any]) -> str | None:
    """Why the evaluation must fail after writing its report, or None: the link torques could not be computed."""
    if "error" in report:
        return f"the link torques could not be computed: {report['error']}"
    return None


def usd_layer_hashes(usd_path: str | Path) -> dict[str, str]:
    """SHA-256 of every file layer the USD stage of ``usd_path`` composes, by :func:`project_path`.

    The robot's USD references the base robot and the grippers; a hash of the root file alone would miss a rebuilt
    reference. Payloads are not loaded (the robot assets have none).
    """
    # USD only here, so that the module imports without it
    from pxr import Usd

    stage = Usd.Stage.Open(str(usd_path), Usd.Stage.LoadNone)
    layers = {}
    for layer in stage.GetUsedLayers():
        if not layer.anonymous and layer.realPath:
            layers[project_path(layer.realPath)] = file_sha256(layer.realPath)
    return dict(sorted(layers.items()))


def task_robot_model(env_cfg: Any) -> rby1_models.RobotModel:
    """The hardware version of the task's robot: the registry entry its motion command names.

    The evaluation and the export take the URDF of the capsules, of the torque tool and of the ``assets`` block from
    it, and the export the version the runtime compares with the robot's. A configuration from before the command
    named a model is Model M v1.2's.

    Raises:
        ValueError: The command names a model the registry does not have.
    """
    key = getattr(env_cfg.commands.motion, "robot_model", rby1_models.DEFAULT_MODEL.key)
    if key not in rby1_models.MODELS:
        raise ValueError(
            f"Unknown robot model '{key}' in commands.motion.robot_model; known: {sorted(rby1_models.MODELS)}."
        )
    return rby1_models.MODELS[key]


def asset_record(env_cfg: Any, urdf: str | Path) -> dict[str, Any]:
    """The ``assets`` block: the robot's USD with every layer it composes, the URDF, and the provenance notes.

    Args:
        env_cfg: The task's configuration (its ``scene.robot.spawn.usd_path``).
        urdf: The URDF of the capsules and of the torque tool.

    The hashes describe the files at the time of the call, which need not be the files a checkpoint was trained on.
    """
    usd = Path(env_cfg.scene.robot.spawn.usd_path)
    provenance = usd.parent / "PROVENANCE.md"
    return {
        "usd": project_path(usd),
        "usd_sha256": file_sha256(usd),
        "usd_layers_sha256": usd_layer_hashes(usd),
        "urdf": project_path(urdf),
        "urdf_sha256": file_sha256(urdf),
        "provenance": project_path(provenance) if provenance.is_file() else None,
        "provenance_sha256": file_sha256(provenance) if provenance.is_file() else None,
    }
