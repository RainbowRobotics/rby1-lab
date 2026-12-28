# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The whole-motion rollout of the dance evaluation and recording scripts, and the checks and provenance the scripts
that run a checkpoint share, without a simulator."""

import contextlib
import copy
import hashlib
import importlib.util
import json
import math
import os
import re
import subprocess
import sys
import types
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

from rby1_lab.assets import RBY1_LAB_ASSETS_DIR
from rby1_lab.tasks.dance import rollout
from rby1_lab.tasks.dance.mdp.commands import MotionPhaseCommand
from rby1_lab.tasks.dance.mdp.motion import DanceMotion, pose_difference_velocity_body
from rby1_lab.tasks.dance.rollout import (
    DANCE_CONTROL_KEYS,
    DANCE_PLANT_KEYS,
    EFFORT_SATURATION,
    MOTION_KEY,
    PROJECT_DIR,
    TERM_NAMES_KEY,
    TORQUE_SMOOTHING,
    DanceMetrics,
    EvaluationRun,
    PhysicsExtremes,
    asset_record,
    before_each_physics_step,
    check_physics_step_sampling,
    check_training_config,
    config_differences,
    decision_steps,
    default_checkpoint,
    ended_reasons,
    file_sha256,
    final_frame_on_grid,
    link_torque_report,
    load_run_config,
    locate_recorded_file,
    motion_named,
    observation_differences,
    outside_support_seconds,
    plant_differences,
    prepare_rollout_cfg,
    project_path,
    record_ended,
    require_allowed,
    require_training_config,
    summarize_tracking,
    torque_failure,
    tracking_errors,
    usd_layer_hashes,
)

MOTION = RBY1_LAB_ASSETS_DIR / "motions" / "test_groove.npz"
JOINTS = ["torso_5", "right_arm_0", "head_1"]
BODIES = ["link_right_arm_6", "link_torso_5"]
STEP_DT = 0.1
TASK = "Rby1Lab-Dance-RBY1-M"


@pytest.fixture(scope="module")
def motion():
    return DanceMotion(MOTION, JOINTS, BODIES, "cpu")


class _Command:
    """A motion command whose ``state_time`` and ``reference_at`` are the real ones; the test sets the state."""

    state_time = MotionPhaseCommand.state_time
    reference_at = MotionPhaseCommand.reference_at

    def __init__(self, motion: DanceMotion, time: torch.Tensor, state_time: torch.Tensor):
        self.motion = motion
        self.time = time
        self._env = SimpleNamespace(step_dt=STEP_DT)
        self.joint_ids = slice(None)
        joint_pos = motion.sample(motion.joint_pos, state_time)
        self.robot = SimpleNamespace(data=SimpleNamespace(joint_pos=SimpleNamespace(torch=joint_pos)))
        self.base_pose = motion.sample(motion.base_pose, state_time)
        self.keypoints_b = motion.sample(motion.keypoints_b, state_time)


def _measured_at_the_state_time(motion: DanceMotion, command_time: list[float]) -> _Command:
    """A command after a step: the measured state is the reference one decision before the command time."""
    time = torch.tensor(command_time)
    return _Command(motion, time, time - STEP_DT)


# -- tracking at the time of the measured state (scripts-1)


@pytest.mark.unit
def test_tracking_errors_use_the_state_time(motion):
    # environment 1 was reset in the step with start 0: its command time is one step in, its state the start state
    command = _measured_at_the_state_time(motion, [0.3, 0.1])
    errors = tracking_errors(command)
    for name in ("joint_error", "keypoint_error", "base_position_error", "base_yaw_error"):
        assert float(errors[name].max()) < 1e-6, name
    # the comparison before, against the reference at the command time, measures the reference's own motion
    stale = command.robot.data.joint_pos.torch - motion.sample(motion.joint_pos, command.time)
    assert float(stale.abs().max()) > 1e-3


@pytest.mark.unit
def test_tracking_reference_and_time_outputs(motion):
    command = _measured_at_the_state_time(motion, [0.3, 0.1])
    errors = tracking_errors(command)
    torch.testing.assert_close(errors["time"], command.time - STEP_DT)
    torch.testing.assert_close(errors["joint_reference"], motion.sample(motion.joint_pos, errors["time"]))
    reference = command.reference_at(errors["time"])
    torch.testing.assert_close(reference["keypoints_b"], motion.sample(motion.keypoints_b, errors["time"]))
    assert reference["keypoints_b"].shape == (2, len(BODIES), 3)


@pytest.mark.unit
def test_keypoint_error_is_a_per_body_distance(motion):
    command = _measured_at_the_state_time(motion, [0.3, 0.1])
    command.keypoints_b[0, 1] += torch.tensor([0.03, 0.04, 0.0])
    expected = torch.zeros(2, len(BODIES))
    expected[0, 1] = 0.05
    torch.testing.assert_close(tracking_errors(command)["keypoint_error"], expected, atol=1e-6, rtol=0)


@pytest.mark.unit
def test_base_yaw_error_is_wrapped():
    motion = DanceMotion(MOTION, JOINTS, BODIES, "cpu")
    motion.base_pose[:, 2] = 3.1
    command = _measured_at_the_state_time(motion, [0.3])
    command.base_pose[:, 2] = -3.1
    errors = tracking_errors(command)
    torch.testing.assert_close(errors["base_yaw_error"], torch.tensor([2.0 * math.pi - 6.2]), atol=1e-5, rtol=0)
    assert float(errors["base_position_error"][0]) < 1e-6


# -- one definition of the whole-motion rollout (scripts-3)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("duration", "step_dt", "steps"),
    [(13.1, 0.1, 131), (0.01 * 1310, 25 * 0.004, 131), (12.1, 0.1, 121), (13.14, 0.1, 132)],
)
def test_decision_steps_cover_the_whole_motion(duration, step_dt, steps):
    # a floor would give 120 for 12.1 s and leave its last 0.1 s out
    assert decision_steps(duration, step_dt) == steps


def _dance_cfgs():
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

    import rby1_lab.tasks  # noqa: F401

    return load_cfg_from_registry(TASK, "env_cfg_entry_point"), load_cfg_from_registry(TASK, "rsl_rl_cfg_entry_point")


@pytest.mark.unit
def test_rollout_cfg_is_seeded_noise_free_and_runs_to_the_end():
    env_cfg, agent_cfg = _dance_cfgs()
    observation_params = dict(env_cfg.observations.policy.base_pose_error.params)
    assert env_cfg.seed is None
    assert prepare_rollout_cfg(env_cfg, agent_cfg, whole_motion=True) == env_cfg.seed == agent_cfg.seed == 42
    assert env_cfg.events.reset_to_reference.params["random_start"] is False
    assert env_cfg.events.reset_to_reference.params["joint_position_noise"] == 0.0
    assert env_cfg.observations.policy.enable_corruption is False
    assert env_cfg.episode_length_s >= 1.0e4
    assert env_cfg.terminations.motion_finished is None
    # the odometry noise is the term's noise model, which the corruption switch removes; the parameters stay
    assert env_cfg.observations.policy.base_pose_error.params == observation_params

    env_cfg, agent_cfg = _dance_cfgs()
    env_cfg.seed = 7
    assert prepare_rollout_cfg(env_cfg, agent_cfg, whole_motion=False) == 7
    assert env_cfg.terminations.motion_finished is not None


@pytest.mark.unit
def test_an_end_in_the_last_step_is_recorded_at_the_loop_time():
    alive = torch.tensor([True, True])
    ended_at = torch.full((2,), math.nan)
    # the wrapper's dones are numbers, not booleans
    ended = record_ended(alive, ended_at, torch.tensor([0.0, 1.0]), 13.1)
    assert ended.tolist() == [False, True]
    assert alive.tolist() == [True, False]
    assert math.isnan(float(ended_at[0]))
    assert float(ended_at[1]) == pytest.approx(13.1)


@pytest.mark.unit
def test_a_later_done_of_an_ended_environment_is_ignored():
    alive = torch.tensor([True, True])
    ended_at = torch.full((2,), math.nan)
    for step in range(10):
        # environment 1 ends at step 3 and its restarted episode ends again at step 9
        dones = torch.tensor([False, step + 1 in (3, 9)])
        ended = record_ended(alive, ended_at, dones, (step + 1) * STEP_DT)
        if step + 1 == 9:
            assert ended.tolist() == [False, False]
    assert alive.tolist() == [True, False]
    assert math.isnan(float(ended_at[0]))
    assert float(ended_at[1]) == pytest.approx(0.3)


@pytest.mark.unit
def test_ended_reasons_name_the_firing_terms():
    values = {
        "base_pose_error": torch.tensor([False, False, True]),
        "joint_tracking_error": torch.tensor([False, False, True]),
        "self_collision": torch.tensor([False, True, False]),
    }
    manager = SimpleNamespace(active_terms=list(values), get_term=lambda name: values[name])
    assert ended_reasons(manager, torch.tensor([1])) == [["self_collision"]]
    assert ended_reasons(manager, [0, 2]) == [[], ["base_pose_error", "joint_tracking_error"]]


@pytest.mark.unit
def test_final_frame_rule():
    # 131 decisions of 25 physics steps: 3275 states before the final one
    assert final_frame_on_grid(False, 3275, 5)
    assert not final_frame_on_grid(False, 3275, 2)
    assert not final_frame_on_grid(True, 3275, 5)


# -- every physics step through one hook (scripts-4)


@pytest.mark.unit
def test_callback_runs_before_every_apply():
    events = []
    term = SimpleNamespace(apply_actions=lambda: events.append("apply"))
    before_each_physics_step(term, lambda: events.append("sample"))
    for _ in range(3):
        term.apply_actions()
    assert events == ["sample", "apply"] * 3


def _update(extremes, alive, speed, error, distance, time, at_decision=False):
    extremes.update(
        torch.tensor(alive),
        speed_ratio=torch.tensor(speed),
        controller_error=torch.tensor(error),
        pair_distance=torch.tensor(distance),
        time=time,
        at_decision=at_decision,
    )


def _update_effort(extremes, alive, applied, computed=None):
    applied = torch.tensor(applied)
    computed = applied if computed is None else torch.tensor(computed)
    extremes.update_effort(torch.tensor(alive), applied_ratio=applied, computed_ratio=computed)


@pytest.mark.unit
def test_extremes_ignore_environments_that_ended():
    extremes = PhysicsExtremes(2, 2, 2, 0.004, "cpu")
    # environment 1 has ended: it is faster, closer and saturated, and none of it counts
    alive = [True, False]
    _update(
        extremes,
        alive,
        [[0.5, 0.6], [2.0, 2.0]],
        [[0.01, 0.02], [0.3, 0.3]],
        [[0.05, 0.06], [0.001, 0.001]],
        0.0,
    )
    _update_effort(extremes, alive, [[0.5, 0.2], [1.0, 1.0]], [[0.6, 0.2], [3.0, 3.0]])
    torch.testing.assert_close(extremes.peak_speed_ratio, torch.tensor([0.5, 0.6]))
    torch.testing.assert_close(extremes.peak_controller_error, torch.tensor([0.01, 0.02]))
    torch.testing.assert_close(extremes.peak_effort_ratio, torch.tensor([0.5, 0.2]))
    torch.testing.assert_close(extremes.peak_computed_effort_ratio, torch.tensor([0.6, 0.2]))
    torch.testing.assert_close(extremes.effort_saturated_seconds, torch.tensor([0.0, 0.0]))
    torch.testing.assert_close(extremes.min_pair_distance, torch.tensor([0.05, 0.06]))
    assert float(extremes.min_distance) == pytest.approx(0.05)


@pytest.mark.unit
def test_extremes_keep_the_worst_over_steps():
    extremes = PhysicsExtremes(2, 2, 2, 0.004, "cpu")
    both = [True, True]
    # (speed ratio, controller error, capsule distances) of three samples, 4 ms apart
    samples = (
        ([[0.1, 0.9], [0.2, 0.1]], [[0.0, 0.1], [0.0, 0.0]], [[0.05, 0.04], [0.06, 0.07]]),
        ([[0.3, 0.1], [0.1, 0.1]], [[0.05, 0.0], [0.0, 0.0]], [[0.05, 0.03], [0.02, 0.07]]),
        ([[0.1, 0.1], [0.1, 1.2]], [[0.0, 0.0], [0.0, 0.0]], [[0.05, 0.03], [0.02, 0.07]]),
    )
    for index, (speed, error, distance) in enumerate(samples):
        _update(extremes, both, speed, error, distance, index * 0.004)
    torch.testing.assert_close(extremes.peak_speed_ratio, torch.tensor([0.3, 1.2]))
    torch.testing.assert_close(extremes.peak_controller_error, torch.tensor([0.05, 0.1]))
    torch.testing.assert_close(extremes.min_pair_distance, torch.tensor([0.02, 0.03]))
    assert float(extremes.min_distance) == pytest.approx(0.02)
    # the first sample at the smallest distance: the equal one at 0.008 s does not move it
    assert float(extremes.min_distance_time) == pytest.approx(0.004)


@pytest.mark.unit
def test_decision_minimum_is_not_below_the_physics_minimum():
    generator = torch.Generator().manual_seed(0)
    extremes = PhysicsExtremes(3, 1, 4, 0.004, "cpu")
    flagged = []
    for sample in range(50):
        distance = 0.02 + 0.1 * torch.rand(3, 4, generator=generator)
        at_decision = sample % 25 == 0
        if at_decision:
            flagged.append(float(distance.min()))
        extremes.update(
            torch.ones(3, dtype=torch.bool),
            speed_ratio=torch.zeros(3, 1),
            controller_error=torch.zeros(3, 1),
            pair_distance=distance,
            time=sample * 0.004,
            at_decision=at_decision,
        )
    assert float(extremes.min_distance) <= float(extremes.min_distance_at_decisions)
    assert float(extremes.min_distance_at_decisions) == pytest.approx(min(flagged))


@pytest.mark.unit
def test_effort_saturation_time_is_the_most_of_one_environment():
    extremes = PhysicsExtremes(2, 2, 1, 0.004, "cpu")
    saturated = EFFORT_SATURATION
    # joint 0: environment 0 saturates in samples 1, 3 and 4; environment 1 in samples 1 and 2, and 4 after it ended
    for alive, effort in (
        ([True, True], [[saturated, 0.5], [1.0, 0.5]]),
        ([True, True], [[0.5, 0.98], [1.0, 0.5]]),
        ([True, True], [[1.0, 0.5], [0.5, 0.5]]),
        ([True, False], [[1.0, 0.5], [1.0, 0.5]]),
    ):
        _update_effort(extremes, alive, effort)
    # the time in total (environment 0's three samples), not the longest stretch (two samples)
    torch.testing.assert_close(extremes.effort_saturated_seconds, torch.tensor([3 * 0.004, 0.0]))
    torch.testing.assert_close(extremes.peak_effort_ratio, torch.tensor([1.0, 0.98]))


@pytest.mark.unit
def test_computed_effort_shows_how_far_past_the_limit():
    extremes = PhysicsExtremes(1, 2, 1, 0.004, "cpu")
    # the applied effort is clipped at the limit; the computed one is not
    _update_effort(extremes, [True], [[1.0, 0.4]], [[3.5, 0.4]])
    torch.testing.assert_close(extremes.peak_effort_ratio, torch.tensor([1.0, 0.4]))
    torch.testing.assert_close(extremes.peak_computed_effort_ratio, torch.tensor([3.5, 0.4]))


@pytest.mark.unit
def test_sampling_check_refuses_one_apply_per_decision():
    check_physics_step_sampling(25, 1, 25)
    check_physics_step_sampling(3275, 131, 25)
    # a backend that runs the decimation in one call applies the actions once per decision
    with pytest.raises(RuntimeError, match="every physics step"):
        check_physics_step_sampling(1, 1, 25)


# -- report arithmetic (scripts-8)


def _errors(joint_error, keypoint_error=((0.0,),), position=(0.0,), yaw=(0.0,)) -> dict[str, torch.Tensor]:
    return {
        "joint_error": torch.as_tensor(joint_error, dtype=torch.float32),
        "keypoint_error": torch.tensor(keypoint_error),
        "base_position_error": torch.tensor(position),
        "base_yaw_error": torch.tensor(yaw),
    }


@pytest.mark.unit
def test_p95_uses_every_sample():
    joint_error = torch.cat((torch.zeros(1_000_000, 1), torch.ones(1_000_000, 1)))
    summary = summarize_tracking(_errors(joint_error), ["torso_5"], ["link_torso_5"])
    assert summary["joint_error_deg"]["p95"] == round(math.degrees(1.0), 2)
    # the expression before took the first million samples, which are the early part of the run
    assert float(torch.quantile(joint_error.flatten()[:1_000_000], 0.95)) == 0.0


@pytest.mark.unit
def test_outside_support_time_matches_today_without_early_ends():
    generator = torch.Generator().manual_seed(1)
    margins = [torch.randn(16, 12, generator=generator) - 1.5 for _ in range(129)]
    before = float((torch.cat(margins) < 0.0).float().mean(dim=1).sum()) * STEP_DT / 16
    assert before > 0.0
    assert outside_support_seconds(margins, STEP_DT) == pytest.approx(before, rel=1e-6)


@pytest.mark.unit
def test_outside_support_time_is_not_diluted_by_ended_environments():
    inside, outside = torch.full((1, 2), 0.05), torch.full((1, 2), -0.01)
    # environment 1 ends after two decisions; environment 0 is outside in both windows of the last two
    margins = [torch.cat((inside, inside)), torch.cat((inside, inside)), outside, outside]
    # 4 of the 12 measured (environment, window) samples are outside, over the 0.4 s the decisions cover; the
    # expression before divided environment 0's 0.2 s by both environments, as if environment 1 had run on inside
    assert outside_support_seconds(margins, STEP_DT) == pytest.approx(4 / 12 * 0.4)
    assert outside_support_seconds([], STEP_DT) == 0.0


@pytest.mark.unit
def test_tracking_summary_keeps_report_keys_and_rounding():
    errors = _errors(
        [[0.1, 0.0, 0.3], [0.3, 0.0, 0.1]],
        keypoint_error=[[0.01, 0.02], [0.03, 0.04]],
        position=[0.01, 0.05],
        yaw=[0.1, 0.2],
    )
    summary = summarize_tracking(errors, ["torso_5", "right_arm_0", "head_1"], ["link_right_arm_6", "link_torso_5"])
    assert list(summary) == ["joint_error_deg", "keypoint_error_cm", "base_position_error_cm", "base_yaw_error_deg"]
    assert summary == {
        "joint_error_deg": {
            "mean": 7.64,
            "p95": 17.19,
            "worst_joint_mean": {"torso_5": 11.46, "head_1": 11.46, "right_arm_0": 0.0},
        },
        "keypoint_error_cm": {"link_right_arm_6": 2.0, "link_torso_5": 3.0},
        "base_position_error_cm": {"mean": 3.0, "max": 5.0},
        "base_yaw_error_deg": {"mean": 8.59, "max": 11.46},
    }


# -- the evaluation report of a recorded rollout (scripts-8, DanceMetrics)

METRIC_JOINTS = ["torso_1", "torso_5", "right_arm_0", "right_arm_3", "left_arm_3", "left_arm_6", "head_1"]
METRIC_BODIES = ["link_torso_5", "link_right_arm_6", "link_left_arm_6"]
METRIC_PAIRS = ["link_torso_5-link_right_arm_5", "link_torso_4-link_left_arm_5", "link_right_arm_6-link_left_arm_6"]
METRIC_PHYSICS_DT, METRIC_DECIMATION, METRIC_DECISIONS = 0.004, 25, 4


def _recorded_rollout(restart_offset: float = 1.0) -> tuple[list[dict], list[dict]]:
    """Seeded stand-ins for what ``evaluate_dance.py`` reads from three environments: per physics step the positions
    and the ratios of the extremes, per decision the terminations, the tracking errors and the support margins.

    Environment 2 ends by self_collision in decision 2 and environment 1 by base_pose_error in the last, where
    environment 2 fires base_pose_error too. From its end on, environment 2 (restarted) reads ``restart_offset`` worse
    in every quantity the report takes.
    """
    generator = torch.Generator().manual_seed(7)
    num_envs, joints, pairs = 3, len(METRIC_JOINTS), len(METRIC_PAIRS)
    joint_scale = torch.linspace(0.4, 1.2, joints)
    pair_offset = torch.tensor([0.0, 0.01, 0.02])

    def uniform(*shape: int, low: float = 0.0, high: float = 1.0) -> torch.Tensor:
        return low + (high - low) * torch.rand(*shape, generator=generator)

    def worse(restarted: bool) -> torch.Tensor:
        return torch.tensor([[0.0], [0.0], [restart_offset if restarted else 0.0]])

    physics = []
    for sample in range(METRIC_DECISIONS * METRIC_DECIMATION + 1):
        # the physics steps of decision 3 start from environment 2's reset
        offset = worse(sample >= 2 * METRIC_DECIMATION)
        physics.append(
            {
                "positions": uniform(num_envs, joints + 3, low=-1.0),
                "speed_ratio": uniform(num_envs, joints) * joint_scale + offset,
                "controller_error": uniform(num_envs, joints, high=0.04) * joint_scale + 0.1 * offset,
                "pair_distance": uniform(num_envs, pairs, low=0.03, high=0.06) + pair_offset - 0.02 * offset,
                "applied_ratio": (uniform(num_envs, joints) * joint_scale + offset).clamp(max=1.0),
                "computed_ratio": uniform(num_envs, joints, high=3.0) * joint_scale + offset,
            }
        )
    steps = []
    for step in range(METRIC_DECISIONS):
        fired = {name: torch.zeros(num_envs, dtype=torch.bool) for name in ("base_pose_error", "self_collision")}
        fired["self_collision"][2] = step == 1
        fired["base_pose_error"][1:] = step == METRIC_DECISIONS - 1
        offset = worse(step >= 1)
        steps.append(
            {
                "fired": fired,
                "errors": {
                    # tracking_errors also returns these, which the report does not take
                    "time": torch.full((num_envs,), (step + 1) * STEP_DT),
                    "joint_reference": uniform(num_envs, joints),
                    "joint_error": uniform(num_envs, joints, high=0.1) + offset,
                    "keypoint_error": uniform(num_envs, len(METRIC_BODIES), high=0.05) + offset,
                    "base_position_error": uniform(num_envs, high=0.05) + offset[:, 0],
                    "base_yaw_error": uniform(num_envs, high=0.02) + offset[:, 0],
                },
                "margin": uniform(num_envs, 12, low=-0.02, high=0.08) - 0.5 * offset,
            }
        )
    return physics, steps


def _feed(metrics: DanceMetrics, physics: list[dict], steps: list[dict]) -> None:
    """Hand a recorded rollout to ``metrics`` in the order the loop of ``evaluate_dance.py`` does."""
    samples = iter(physics)
    for step, recorded in enumerate(steps):
        # env.step: the hook samples before every physics step
        for _ in range(METRIC_DECIMATION):
            metrics.sample_physics_step(**next(samples))
        fired = recorded["fired"]
        dones = torch.stack(list(fired.values())).any(dim=0).float()
        metrics.end_step(step, dones, SimpleNamespace(active_terms=list(fired), get_term=fired.__getitem__))
        if not metrics.alive.any():
            break
        metrics.record_decision(recorded["errors"], recorded["margin"])
    # the state after the last physics step
    metrics.sample_physics_step(**next(samples))


METRIC_MOTION_BYTES = b"stand-in of a motion file\n"
"""Content of the motion the report hashes: fixed here, so that no rebuilt motion fixture changes the saved report."""


def _evaluation_run(motion: Path) -> EvaluationRun:
    return EvaluationRun(
        task=TASK,
        policy="zero",
        checkpoint=None,
        motion=motion,
        motion_duration=0.4,
        decisions=METRIC_DECISIONS,
        seed=42,
        capsule_threshold=0.04,
        observation_drift_std=0.0,
        training=None,
        assets={"usd": "src/rby1_lab/assets/data/robots/rby1/rby1_m_planar.usd"},
        torque_urdf=PROJECT_DIR / "src/rby1_lab/assets/data/robots/rby1/urdf/rby1_m_v1.2.urdf",
        torque_smoothing=TORQUE_SMOOTHING,
    )


SAVED_REPORT: dict = {
    "task": "Rby1Lab-Dance-RBY1-M",
    "policy": "zero",
    # a file outside the project: its folder and name
    "motion": "motions/dance.npz",
    "motion_duration_s": 0.4,
    "environments": 3,
    "completed": 1,
    "ended_early_at_s": [0.4, 0.2],
    "joint_error_deg": {
        "mean": 3.02,
        "p95": 5.28,
        "worst_joint_mean": {
            "torso_5": 3.6,
            "left_arm_6": 3.28,
            "right_arm_0": 3.08,
            "torso_1": 2.99,
            "left_arm_3": 2.96,
        },
    },
    "keypoint_error_cm": {"link_torso_5": 2.46, "link_right_arm_6": 2.23, "link_left_arm_6": 2.84},
    "base_position_error_cm": {"mean": 1.85, "max": 3.2},
    "base_yaw_error_deg": {"mean": 0.56, "max": 0.96},
    "peak_controller_error_rad (robot faults at 0.2)": {
        "head_1": 0.048,
        "left_arm_6": 0.043,
        "left_arm_3": 0.037,
        "right_arm_3": 0.032,
        "right_arm_0": 0.026,
        "torso_5": 0.021,
    },
    "peak_speed_over_urdf_limit": {
        "head_1": 1.2,
        "left_arm_6": 1.059,
        "left_arm_3": 0.932,
        "right_arm_3": 0.795,
        "right_arm_0": 0.665,
        "torso_5": 0.53,
    },
    "link_torque": {"peak_over_momentary_rating": {"right_arm_3": 0.871}},
    "min_zmp_margin_cm": -2.0,
    "min_zmp_margin_at_s": 0.1,
    "zmp_outside_support_s": 0.096,
    "min_capsule_distance_cm": 3.03,
    "closest_capsule_pairs_cm": {
        "link_torso_5-link_right_arm_5": 3.0,
        "link_torso_4-link_left_arm_5": 4.0,
        "link_right_arm_6-link_left_arm_6": 5.0,
    },
    "capsule_penalty_threshold_cm": 4.0,
    "report_version": 2,
    "report_note": (
        "Not comparable with reports without report_version: tracking is now measured against the reference at the"
        " time of the measured state (before: one decision later), the whole motion runs (4 decisions), the run is"
        " seeded and the extrema are sampled every physics step. The 1 cm odometry noise of base_pose_error is"
        " observation corruption now and off; observation_drift_std_m is what a drift_std override of the term"
        " still adds (0 without one). Reports made before the odometry noise became corruption show"
        " observation_drift_std_m 0.01 and had the noise in the observation."
    ),
    "seed": 42,
    "ended_early_reason": [["base_pose_error"], ["self_collision"]],
    "min_capsule_distance_at_s": 0.296,
    "min_capsule_distance_at_decisions_cm": 3.49,
    "peak_applied_effort_over_sim_limit": {
        "left_arm_6": 1.0,
        "head_1": 1.0,
        "left_arm_3": 0.933,
        "right_arm_3": 0.8,
        "right_arm_0": 0.665,
        "torso_5": 0.532,
    },
    "peak_computed_effort_over_sim_limit": {
        "head_1": 3.594,
        "left_arm_6": 3.196,
        "left_arm_3": 2.796,
        "right_arm_3": 2.354,
        "right_arm_0": 1.986,
        "torso_5": 1.588,
    },
    "applied_effort_at_sim_limit_s": {
        "head_1": 0.08,
        "left_arm_6": 0.036,
        "torso_1": 0.0,
        "torso_5": 0.0,
        "right_arm_0": 0.0,
        "right_arm_3": 0.0,
    },
    "extrema_sampling_hz": 250,
    "extrema_note": (
        "peak_*, applied_effort_* and min_capsule_distance_* are sampled every physics step,"
        " min_capsule_distance_at_decisions_cm only at decisions (the sampling before report_version 2). An"
        " environment that ended early counts up to the state before its end (see ended_early_reason), so one that"
        " self_collision ended can show a larger distance than the one that ended it."
    ),
    "effort_note": (
        "Computed effort: the implicit drives' estimate stiffness * (target - position) + damping * (target"
        " velocity - velocity); applied effort: the same clipped at the simulated effort limit, so its peak is at"
        " most 1; Isaac Lab calls both approximate. Each is the effort of a physics step that ran: the value of the"
        " reset, computed before the first target, is left out. applied_effort_at_sim_limit_s is the most time in"
        " total one environment spent at 0.99 of the limit or above. Where the simulated limit is the drive's"
        " current limit less its gravity share (rby1_drive_data.DANCE_EFFORT_LIMIT), this saturation is the"
        " simulation's only sign of that limit."
    ),
    "observation_drift_std_m": 0.0,
    "checkpoint_sha256": None,
    # sha256 of METRIC_MOTION_BYTES
    "motion_sha256": "35767d3492156c8d7ad6ee335174dd3a8fcd6da3d714f30fa3afd76c9e6c61f7",
    "assets": {"usd": "src/rby1_lab/assets/data/robots/rby1/rby1_m_planar.usd"},
    "torque_tool": {"urdf": "src/rby1_lab/assets/data/robots/rby1/urdf/rby1_m_v1.2.urdf", "smoothing_s": 0.012},
    "training": None,
}
"""The report ``evaluate_dance.py`` built from :func:`_recorded_rollout` before :class:`DanceMetrics` existed: its
report code of commit 2c3d02f run on these inputs (the motion holding :data:`METRIC_MOTION_BYTES`), keys in their
order."""


@pytest.mark.unit
@pytest.mark.parametrize("restart_offset", [1.0, 5.0])
def test_dance_metrics_report_matches_the_saved_report(tmp_path, restart_offset):
    # what environment 2 reads after its end must not count, however far off it is
    physics, steps = _recorded_rollout(restart_offset)
    motion = tmp_path / "motions" / "dance.npz"
    motion.parent.mkdir()
    motion.write_bytes(METRIC_MOTION_BYTES)
    metrics = DanceMetrics(
        3,
        METRIC_JOINTS,
        METRIC_BODIES,
        METRIC_PAIRS,
        physics_dt=METRIC_PHYSICS_DT,
        decimation=METRIC_DECIMATION,
        device="cpu",
    )
    _feed(metrics, physics, steps)
    report = metrics.report(_evaluation_run(motion), {"peak_over_momentary_rating": {"right_arm_3": 0.871}})
    # the text report.json holds: a dict comparison misses the order of the ranked blocks and 250 against 250.0
    assert json.dumps(report, indent=1) == json.dumps(SAVED_REPORT, indent=1)
    # the link-torque tool's input: every physics sample, each environment up to its end
    assert metrics.physics_samples == METRIC_DECISIONS * METRIC_DECIMATION + 1
    assert metrics.physics_lengths() == [101, 100, 50]
    np.testing.assert_array_equal(
        metrics.physics_trajectory(), torch.stack([sample["positions"] for sample in physics], dim=1).numpy()
    )


# -- the scripts' loops against a fake environment, without a simulator

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
DANCE_MOTION = RBY1_LAB_ASSETS_DIR / "motions" / "upload_63-77_crisp_v6.npz"
DANCE_JOINTS = [
    *(f"torso_{i}" for i in range(6)),
    *(f"right_arm_{i}" for i in range(7)),
    *(f"left_arm_{i}" for i in range(7)),
    "head_0",
    "head_1",
]
EFFORT_LIMIT = 100.0


class _FakeMotionCommand:
    """The motion command of :class:`_FakeDanceEnv`; ``state_time`` and ``reference_at`` are the real ones."""

    state_time = MotionPhaseCommand.state_time
    reference_at = MotionPhaseCommand.reference_at

    def __init__(self, env: "_FakeDanceEnv"):
        self._env = env
        self.motion = env.motion
        self.robot = env.robot
        self.joint_ids = list(range(len(DANCE_JOINTS)))
        self.base_ids = [len(DANCE_JOINTS) + i for i in range(3)]
        self.joint_names = list(DANCE_JOINTS)
        self.cfg = SimpleNamespace(body_names=list(BODIES))
        # the command time runs one decision ahead of the state
        self.time = torch.full((env.num_envs,), env.step_dt)

    @property
    def base_pose(self) -> torch.Tensor:
        return self.robot.data.joint_pos.torch[:, self.base_ids]

    @property
    def keypoints_b(self) -> torch.Tensor:
        return self.motion.sample(self.motion.keypoints_b, self._env.physical_time)


class _FakeDanceEnv:
    """Steps like the dance environment without a simulator: the robot follows the reference exactly.

    ``ends`` maps an environment to the decision whose step ends its episode by ``self_collision``. The drives report
    half their limit (computed: 0.6 of it) in every physics step and, as the reset's telemetry before any target does,
    their limit (computed: 30 times it) before the first one. ``fold_decimation`` applies the actions once per
    decision, as a physics backend that runs the decimation in one call does.
    """

    step_dt, physics_dt, device = 0.1, 0.004, "cpu"

    def __init__(self, num_envs: int, ends: dict[int, int], fold_decimation: bool):
        self.num_envs, self.ends, self.fold_decimation = num_envs, ends, fold_decimation
        self.cfg = SimpleNamespace(decimation=25)
        self.motion = DanceMotion(DANCE_MOTION, DANCE_JOINTS, BODIES, "cpu")
        joints, dofs = len(DANCE_JOINTS), len(DANCE_JOINTS) + 3
        limit = torch.full((num_envs, dofs), EFFORT_LIMIT)
        self.robot = SimpleNamespace(
            data=SimpleNamespace(
                joint_pos=SimpleNamespace(torch=torch.zeros(num_envs, dofs)),
                joint_vel=SimpleNamespace(torch=torch.zeros(num_envs, dofs)),
                joint_effort_limits=SimpleNamespace(torch=limit),
            ),
            actuators=SimpleNamespace(
                applied_effort=SimpleNamespace(torch=limit.clone()),
                computed_effort=SimpleNamespace(torch=30.0 * limit),
            ),
        )
        self.physical_time = torch.zeros(num_envs)
        self.episode_length = torch.zeros(num_envs)
        self.decisions = 0
        self.joint_term = SimpleNamespace(
            apply_actions=self._apply_actions,
            reference=torch.zeros(num_envs, joints),
            processed_actions=torch.zeros(num_envs, joints),
            _joint_names=list(DANCE_JOINTS),
        )
        terms = {"joints": self.joint_term, "base": SimpleNamespace(processed_actions=torch.zeros(num_envs, 3))}
        self.action_manager = SimpleNamespace(get_term=terms.__getitem__)
        self.command = _FakeMotionCommand(self)
        self.command_manager = SimpleNamespace(get_term={"motion": self.command}.__getitem__)
        self.fired = {name: torch.zeros(num_envs, dtype=torch.bool) for name in ("base_pose_error", "self_collision")}
        self.termination_manager = SimpleNamespace(active_terms=list(self.fired), get_term=self.fired.__getitem__)
        self._follow_reference()

    def _follow_reference(self) -> None:
        motion, time, joints = self.motion, self.physical_time, len(DANCE_JOINTS)
        self.robot.data.joint_pos.torch[:, :joints] = motion.sample(motion.joint_pos, time)
        self.robot.data.joint_pos.torch[:, joints:] = motion.sample(motion.base_pose, time)
        self.robot.data.joint_vel.torch[:, :joints] = motion.sample(motion.joint_vel, time)

    def _apply_actions(self) -> None:
        self.joint_term.reference[:] = self.motion.sample(self.motion.joint_pos, self.physical_time)
        limit = self.robot.data.joint_effort_limits.torch
        self.robot.actuators.applied_effort.torch[:] = 0.5 * limit
        self.robot.actuators.computed_effort.torch[:] = 0.6 * limit

    def step(self, actions: torch.Tensor):
        self.joint_term.processed_actions[:] = self.motion.sample(self.motion.joint_pos, self.command.time)
        calls = 1 if self.fold_decimation else self.cfg.decimation
        for _ in range(calls):
            self.joint_term.apply_actions()
            self.physical_time += self.step_dt / calls
            self._follow_reference()
        self.decisions += 1
        self.episode_length += 1.0
        dones = torch.zeros(self.num_envs)
        for fired in self.fired.values():
            fired.zero_()
        for env_id, decision in self.ends.items():
            if decision == self.decisions:
                # the episode ends and the environment restarts the motion
                self.fired["self_collision"][env_id] = True
                dones[env_id] = 1.0
                self.episode_length[env_id] = 0.0
                self.physical_time[env_id] = 0.0
        self._follow_reference()
        self.command.time[:] = (self.episode_length + 1.0) * self.step_dt
        return {"policy": torch.zeros(self.num_envs, 1)}, None, dones, {}


class _FakeVecEnv:
    """The rsl_rl wrapper around :class:`_FakeDanceEnv`."""

    def __init__(self, env: _FakeDanceEnv, clip_actions=None):
        self.unwrapped, self.num_envs, self.num_actions = env, env.num_envs, len(DANCE_JOINTS) + 3

    def get_observations(self):
        return {"policy": torch.zeros(self.num_envs, 1)}

    def step(self, actions: torch.Tensor):
        return self.unwrapped.step(actions)

    def close(self) -> None:
        pass


@pytest.fixture
def run_script(monkeypatch):
    """Run ``scripts/<name>.py`` with Kit, rsl_rl's wrapper and ``gym.make`` replaced; returns the fake environment."""
    rsl_rl = pytest.importorskip("isaaclab_rl.rsl_rl")
    import gymnasium as gym

    import isaaclab_tasks.utils as task_utils

    app = types.ModuleType("isaaclab.app")
    app.add_launcher_args = lambda parser: parser.add_argument("--device", default=None)
    app.launch_simulation = lambda env_cfg, args: contextlib.nullcontext()
    monkeypatch.setitem(sys.modules, "isaaclab.app", app)
    monkeypatch.setattr(rsl_rl, "RslRlVecEnvWrapper", _FakeVecEnv)
    monkeypatch.setattr(rsl_rl, "check_rsl_rl_version", lambda: None)
    monkeypatch.setattr(rsl_rl, "handle_deprecated_rsl_rl_cfg", lambda cfg, version: cfg)
    monkeypatch.setattr(task_utils, "resolve_task_config", lambda task, entry_point, **kwargs: _dance_cfgs())

    def run(
        name: str,
        *argv: str,
        ends: dict[int, int] | None = None,
        fold_decimation: bool = False,
        torque: dict | None = None,
    ):
        """``torque`` stands in for the link-torque tool's report; by default the report holds the input's shape."""
        environments = []

        def make(task, cfg):
            environments.append(_FakeDanceEnv(cfg.scene.num_envs, ends or {}, fold_decimation))
            return environments[-1]

        monkeypatch.setattr(gym, "make", make)
        monkeypatch.setattr(sys, "argv", [f"{name}.py", *argv])
        spec = importlib.util.spec_from_file_location(f"_script_{name}", SCRIPTS_DIR / f"{name}.py")
        script = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(script)
        if name == "evaluate_dance":
            # the scene's measurements; pair 0 comes closest (3 cm) at pi / 3 s, between two decisions
            def capsule_pair_names(env, urdf):
                env.capsule_urdfs = {urdf}
                return ["link_a-link_b", "link_c-link_d"]

            def capsule_distances(env, urdf):
                env.capsule_urdfs.add(urdf)
                return torch.stack(
                    (0.03 + (env.physical_time - math.pi / 3.0) ** 2, torch.full((env.num_envs,), 0.04)), dim=-1
                )

            script.capsule_pair_names, script.capsule_distances = capsule_pair_names, capsule_distances
            script.support_zmp_windows = lambda env: torch.zeros(env.num_envs, 12, 2)

            def link_torque_report(positions, dof_names, fps, lengths, output, **tool):
                environments[-1].torque_tool = tool
                return torque if torque is not None else {"shape": list(positions.shape), "lengths": lengths}

            script.link_torque_report = link_torque_report
        script.main()
        return environments[-1]

    return run


def _evaluate(run_script, output: Path, num_envs: int, **fake) -> tuple[dict, dict, _FakeDanceEnv]:
    argv = ("--policy", "zero", "--num_envs", str(num_envs), "--output", str(output))
    env = run_script("evaluate_dance", *argv, **fake)
    with np.load(output / "trace.npz") as trace:
        return json.loads((output / "report.json").read_text()), dict(trace), env


@pytest.mark.unit
def test_evaluate_runs_the_whole_motion_at_the_physics_rate(run_script, tmp_path):
    # environment 1 ends in the last decision, environment 2 at 4.0 s
    report, trace, env = _evaluate(run_script, tmp_path, 3, ends={1: 131, 2: 40})
    assert env.decisions == 131
    assert trace["time"].shape == (131, 1)
    np.testing.assert_allclose(trace["time"][[0, -1], 0], [0.1, 13.1], atol=1e-5)
    np.testing.assert_allclose(trace["command_time"] - trace["time"], 0.1, atol=1e-5)
    reference = env.motion.sample(env.motion.joint_pos, torch.from_numpy(trace["time"][:, 0]))
    np.testing.assert_allclose(trace["joint_reference"], reference.numpy(), atol=1e-5)
    assert int(trace["trace_version"]) == 2
    # the end in the last decision counts
    assert report["completed"] == 1
    assert report["ended_early_at_s"] == [13.1, 4.0]
    assert report["ended_early_reason"] == [["self_collision"], ["self_collision"]]
    assert report["link_torque"] == {"shape": [3, 131 * 25 + 1, 25], "lengths": [3276, 3275, 1000]}
    assert (report["seed"], report["report_version"], report["extrema_sampling_hz"]) == (42, 2, 250)
    assert report["min_capsule_distance_cm"] == pytest.approx(3.0, abs=1e-3)
    assert report["min_capsule_distance_at_s"] == pytest.approx(math.pi / 3.0, abs=0.004)
    assert report["min_capsule_distance_at_decisions_cm"] > report["min_capsule_distance_cm"]
    # the reset's telemetry, at the limit before any target, is no physics step of the rollout
    assert set(report["peak_applied_effort_over_sim_limit"].values()) == {0.5}
    assert set(report["peak_computed_effort_over_sim_limit"].values()) == {0.6}
    assert set(report["applied_effort_at_sim_limit_s"].values()) == {0.0}
    # the odometry noise is corruption, which the evaluation switches off
    assert report["observation_drift_std_m"] == 0.0


@pytest.mark.unit
def test_evaluate_writes_an_empty_trace_when_environment_0_ends_first(run_script, tmp_path):
    report, trace, _ = _evaluate(run_script, tmp_path, 2, ends={0: 1, 1: 3})
    assert report["ended_early_at_s"] == [0.1, 0.3]
    assert {name: values.shape for name, values in trace.items() if name not in ("step_dt", "trace_version")} == {
        "joint_names": (len(DANCE_JOINTS),),
        "time": (0, 1),
        "joint_target": (0, len(DANCE_JOINTS)),
        "joint_reference": (0, len(DANCE_JOINTS)),
        "joint_position": (0, len(DANCE_JOINTS)),
        "se2_command": (0, 3),
        "base_pose": (0, 3),
        "zmp_margin": (0,),
        "command_time": (0, 1),
    }


@pytest.mark.unit
def test_evaluate_refuses_a_backend_that_applies_once_per_decision(run_script, tmp_path):
    with pytest.raises(RuntimeError, match="every physics step"):
        _evaluate(run_script, tmp_path, 1, fold_decimation=True)


@pytest.mark.unit
def test_record_runs_the_whole_motion_and_stops_at_an_early_end(run_script, tmp_path):
    for name, ends, frames, ended_at, reason in (
        ("whole.npz", None, 656, None, None),
        ("ended.npz", {0: 40}, 200, 4.0, ["self_collision"]),
    ):
        run_script("record_dance_rollout", "--policy", "zero", "--output", str(tmp_path / name), ends=ends)
        with np.load(tmp_path / name) as recording:
            assert recording["dof_positions"].shape == (frames, len(DANCE_JOINTS) + 3)
            assert float(recording["fps"]) == 50.0
            metadata = json.loads(str(recording["metadata"]))
        assert metadata["ended_early_at_s"] == ended_at
        assert metadata["ended_early_reason"] == reason
        assert metadata["seed"] == 42


# -- checks that stop the scripts (scripts-5)

PROJECT_URDF = "src/rby1_lab/assets/data/robots/rby1/urdf/rby1_m_v1.2.urdf"


def _fake_tool(directory: Path, body: str) -> Path:
    tool = directory / "fake_tool.py"
    tool.write_text(f"import json, sys\n{body}\n")
    return tool


def _torques(tool: Path, output: Path | None = None) -> dict:
    return link_torque_report(
        np.zeros((1, 10, 25)), [*DANCE_JOINTS, "base_x", "base_y", "base_yaw"], 250.0, [10], output,
        urdf=PROJECT_DIR / PROJECT_URDF, tool=tool,
    )  # fmt: skip


@pytest.mark.unit
def test_failed_torque_tool_is_reported_with_its_stderr(tmp_path):
    tool = _fake_tool(
        tmp_path, "print('first line', file=sys.stderr)\nprint('error: second', file=sys.stderr)\nsys.exit(3)"
    )
    report = _torques(tool)
    assert report["error"] == "error: second"
    assert report["stderr"] == "first line\nerror: second"
    assert torque_failure(report) == "the link torques could not be computed: error: second"


@pytest.mark.unit
def test_unreadable_torque_output_is_an_error(tmp_path):
    report = _torques(_fake_tool(tmp_path, "print('not json')"))
    assert "printed no JSON report" in report["error"]
    assert torque_failure(report) is not None


@pytest.mark.unit
def test_torque_tool_gets_the_urdf_and_the_smoothing(tmp_path):
    report = _torques(_fake_tool(tmp_path, "print(json.dumps({'argv': sys.argv[1:]}))"), output=tmp_path / "kept")
    trajectory = tmp_path / "kept" / "physics_trajectory.npz"
    assert report["argv"] == [str(trajectory), "--urdf", str(PROJECT_DIR / PROJECT_URDF), "--smoothing", "0.012"]
    with np.load(trajectory) as saved:
        assert saved["positions"].shape == (1, 10, 25)
        assert saved["lengths"].tolist() == [10]
    assert torque_failure(report) is None


@pytest.mark.unit
def test_torque_smoothing_is_the_tool_default(monkeypatch):
    spec = importlib.util.spec_from_file_location("_motion_torques", PROJECT_DIR / "tools/dance/motion_torques.py")
    tool = importlib.util.module_from_spec(spec)
    # registered as an import does: its dataclasses look the module up while it runs
    monkeypatch.setitem(sys.modules, "_motion_torques", tool)
    monkeypatch.setattr(sys, "path", list(sys.path))
    spec.loader.exec_module(tool)
    assert tool.SMOOTHING == TORQUE_SMOOTHING


@pytest.mark.unit
def test_evaluate_fails_after_writing_the_report_when_the_torques_fail(run_script, tmp_path, capsys):
    failed = {"error": "error: No robot description at x.urdf.", "stderr": "error: No robot description at x.urdf."}
    argv = ("--policy", "zero", "--num_envs", "1", "--output", str(tmp_path))
    with pytest.raises(SystemExit) as exit_info:
        run_script("evaluate_dance", *argv, torque=failed)
    # the reason is printed before the exit: Kit's shutdown would swallow a SystemExit message
    assert exit_info.value.code == 1
    assert (
        "error: the link torques could not be computed: error: No robot description at x.urdf."
        in capsys.readouterr().err
    )
    assert json.loads((tmp_path / "report.json").read_text())["link_torque"] == failed
    assert (tmp_path / "trace.npz").is_file()


@pytest.mark.unit
def test_record_without_a_checkpoint_is_a_usage_error(run_script, tmp_path, capsys):
    with pytest.raises(SystemExit) as exit_info:
        run_script("record_dance_rollout", "--output", str(tmp_path / "rollout.npz"))
    assert exit_info.value.code == 2
    assert "--policy checkpoint needs --checkpoint" in capsys.readouterr().err
    assert not (tmp_path / "rollout.npz").exists()


@pytest.mark.unit
def test_default_checkpoint_is_the_newest_manifested_run(tmp_path):
    from isaaclab_rl.entrypoints.common import write_run_manifest

    for run, created_at, models in (
        ("a_new", "2026-11-19T07:46:25+00:00", ("model_9.pt", "model_10.pt")),
        ("z_old_stopped", "2026-11-10T05:00:00+00:00", ("model_0.pt",)),
    ):
        write_run_manifest(str(tmp_path / run), library="rsl_rl", task=TASK)
        manifest = json.loads((tmp_path / run / "run.json").read_text())
        (tmp_path / run / "run.json").write_text(json.dumps(manifest | {"created_at": created_at}))
        for model in models:
            (tmp_path / run / model).write_bytes(b"")
    # sorting the names picks z_old_stopped/model_0.pt, which is what evaluate ran before
    assert default_checkpoint(tmp_path, TASK, ".*", "model_.*.pt") == str(tmp_path / "a_new" / "model_10.pt")
    assert default_checkpoint(tmp_path, TASK, "z_.*", "model_.*.pt") == str(tmp_path / "z_old_stopped" / "model_0.pt")
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="pass --checkpoint <model.pt>") as error:
        default_checkpoint(tmp_path / "empty", TASK, ".*", "model_.*.pt")
    assert "--checkpoint latest" not in str(error.value)


# -- the configuration a checkpoint was trained with (scripts-2)

DANCE_LOG_ROOT = PROJECT_DIR / "logs" / "rsl_rl" / "dance_rby1_m"
V15_CHECKPOINT = DANCE_LOG_ROOT / "2026-11-19_16-46-25_upload_63-77_crisp_v15" / "model_900.pt"
LATER = "2099-01-01T00:00:00+00:00"
"""A run start after every file a test writes, so that no motion is newer than its run."""


@pytest.fixture(scope="module")
def task_tree() -> dict:
    """The task's configuration in a run's layout (``class_to_dict``, the agent's under ``agent``)."""
    from isaaclab.utils.dict import class_to_dict

    env_cfg, agent_cfg = _dance_cfgs()
    return {**class_to_dict(env_cfg), "agent": class_to_dict(agent_cfg)}


def _write_run(directory: Path, tree: dict, created_at: str | None = LATER) -> Path:
    """A run directory as Isaac Lab's training writes it (``dump_yaml``: PyYAML's default dumper, so tuples and slices
    carry ``!!python`` tags); returns its checkpoint."""
    params = directory / "params"
    params.mkdir(parents=True)
    env = {key: value for key, value in tree.items() if key != "agent"}
    (params / "env.yaml").write_text(yaml.dump(env, default_flow_style=False, sort_keys=False))
    (params / "agent.yaml").write_text(yaml.dump(tree.get("agent", {}), default_flow_style=False, sort_keys=False))
    if created_at is not None:
        (directory / "run.json").write_text(json.dumps({"created_at": created_at, "library": "rsl_rl", "task": TASK}))
    checkpoint = directory / "model_9.pt"
    checkpoint.write_bytes(b"weights")
    return checkpoint


def _with_motion(tree: dict, motion: Path) -> dict:
    trained = copy.deepcopy(tree)
    trained["commands"]["motion"]["motion_file"] = str(motion)
    return trained


@pytest.mark.unit
def test_run_config_reads_isaaclab_yaml_tags(tmp_path):
    executed = tmp_path / "executed"
    (tmp_path / "run" / "params").mkdir(parents=True)
    (tmp_path / "run" / "params" / "env.yaml").write_text(
        "offsets: !!python/tuple\n- 0.0\n- 0.1\n"
        "ids: !!python/object/apply:builtins.slice\n- null\n- null\n- null\n"
        f"attack: !!python/object/apply:os.system\n- touch {executed}\n"
    )
    run = load_run_config(tmp_path / "run" / "model_1.pt")
    assert run.env == {"offsets": (0.0, 0.1), "ids": None, "attack": None}
    assert isinstance(run.env["offsets"], tuple)
    assert not executed.exists()
    assert run.agent == {}
    assert load_run_config(tmp_path / "elsewhere" / "model_1.pt") is None


@pytest.mark.unit
def test_created_at_is_timezone_aware_with_env_yaml_fallback(tmp_path):
    checkpoint = _write_run(tmp_path / "run", {"decimation": 25}, created_at="2026-11-19T07:46:25.323837+00:00")
    assert load_run_config(checkpoint).created_at == datetime(2026, 11, 19, 7, 46, 25, 323837, tzinfo=UTC)
    (tmp_path / "run" / "run.json").unlink()
    os.utime(tmp_path / "run" / "params" / "env.yaml", (1.7e9, 1.7e9))
    created_at = load_run_config(checkpoint).created_at
    assert created_at == datetime.fromtimestamp(1.7e9, UTC) and created_at.tzinfo is not None


@pytest.mark.unit
def test_recorded_motion_is_found_by_path_then_by_name(tmp_path):
    motions = tmp_path / "motions"
    motions.mkdir()
    (motions / "a.npz").write_bytes(b"a")
    assert locate_recorded_file(str(motions / "a.npz"), motions) == (motions / "a.npz", None)
    found, warning = locate_recorded_file("/other/home/rby1_lab/motions/a.npz", motions)
    assert found == motions / "a.npz"
    # the warning goes into contracts and reports: no other computer's home directory
    assert warning.startswith("motions/a.npz does not exist") and "/other/home" not in warning
    assert locate_recorded_file("/nowhere/b.npz", motions) == (None, None)
    assert locate_recorded_file(None, motions) == (None, None)


@pytest.mark.unit
def test_run_motion_is_the_default_and_an_explicit_motion_must_match_by_content(tmp_path, task_tree):
    trained, same, other = tmp_path / "train" / "m.npz", tmp_path / "copy" / "c.npz", tmp_path / "other" / "m.npz"
    for path, content in ((trained, b"one"), (same, b"one"), (other, b"two")):
        path.parent.mkdir()
        path.write_bytes(content)
    run = load_run_config(_write_run(tmp_path / "run", _with_motion(task_tree, trained)))
    default = task_tree["commands"]["motion"]["motion_file"]

    check = check_training_config(run, task_tree, motion_file=default, motion_is_named=False)
    assert (check.motion, check.motion_source, check.differences) == (trained, "run", [])
    check = check_training_config(run, task_tree, motion_file=same, motion_is_named=True)
    assert (check.motion, check.motion_source, check.differences) == (same, "named", [])
    check = check_training_config(run, task_tree, motion_file=other, motion_is_named=True)
    assert check.motion == other
    [difference] = check.differences
    assert difference["key"] == MOTION_KEY
    assert hashlib.sha256(b"one").hexdigest()[:12] in difference["trained"]
    assert hashlib.sha256(b"two").hexdigest()[:12] in difference["now"]


@pytest.mark.unit
def test_a_training_motion_found_nowhere_is_matched_by_name_only(tmp_path, task_tree):
    named = tmp_path / "here" / "gone.npz"
    named.parent.mkdir()
    named.write_bytes(b"x")
    run = load_run_config(_write_run(tmp_path / "run", _with_motion(task_tree, Path("/nowhere/gone.npz"))))
    check = check_training_config(run, task_tree, motion_file=named, motion_is_named=True, motions_dir=tmp_path)
    assert check.differences == [] and "matches it by name only" in check.warnings[0]
    # without a named motion the task's default would run in its place
    default = task_tree["commands"]["motion"]["motion_file"]
    check = check_training_config(run, task_tree, motion_file=default, motion_is_named=False, motions_dir=tmp_path)
    [difference] = check.differences
    assert (difference["key"], difference["trained"]) == (MOTION_KEY, "nowhere/gone.npz (found nowhere)")


@pytest.mark.unit
def test_motion_override_is_detected_in_hydra_spellings():
    default = "/project/motions/test_groove_stance.npz"
    for override in (
        "env.commands.motion.motion_file=a.npz",
        "+env.commands.motion.motion_file=a.npz",
        "++env.commands.motion.motion_file='a b.npz'",
    ):
        assert motion_named([override], default, default, None), override
    assert not motion_named(["env.scene.num_envs=4"], default, default, None)
    # an override that names the default file is still a choice
    assert motion_named([f"env.commands.motion.motion_file={default}"], default, default, None)
    assert motion_named([], "/elsewhere/a.npz", default, None)
    assert motion_named([], default, default, "a.npz")


@pytest.mark.unit
@pytest.mark.parametrize(
    ("key", "change"),
    [
        ("actions.joints.acceleration_limit", lambda tree: tree["actions"]["joints"].update(acceleration_limit=40.0)),
        ("decimation", lambda tree: tree.update(decimation=50)),
        ("actions.joints.scale", lambda tree: tree["actions"]["joints"].update(scale=0.5)),
        (
            TERM_NAMES_KEY,
            lambda tree: tree["observations"]["policy"].update(
                actions={"func": "isaaclab.envs.mdp.observations:last_action", "params": {}}
            ),
        ),
        ("agent.actor.activation", lambda tree: tree["agent"]["actor"].update(activation="relu")),
        # the reference observation is relative to it, and the contract's default_joint_position is it
        (
            "scene.robot.init_state.joint_pos",
            lambda tree: tree["scene"]["robot"]["init_state"]["joint_pos"].update(torso_1=0.3),
        ),
    ],
)
def test_changed_control_values_are_differences(task_tree, key, change):
    trained = copy.deepcopy(task_tree)
    change(trained)
    [difference] = config_differences(trained, task_tree)
    assert difference["key"] == key
    assert difference["trained"] != difference["now"]


@pytest.mark.unit
def test_tuples_lists_and_float_noise_are_equal():
    keys = ("actions.base.scale", "actions.base.wheel_speed_limit", "actions.joints.ids")
    trained = {"actions": {"base": {"scale": (0.3, 0.3, 0.5), "wheel_speed_limit": 18.84955592153876}}}
    current = {"actions": {"base": {"scale": [0.3, 0.3, 0.5], "wheel_speed_limit": 18.849555921538759}}}
    trained["actions"]["joints"], current["actions"]["joints"] = {"ids": None}, {"ids": slice(None)}
    trained["observations"] = current["observations"] = {"policy": {"phase": {"func": "m:phase"}}}
    assert config_differences(trained, current, keys) == []
    current["actions"]["base"]["wheel_speed_limit"] = 18.85
    assert [d["key"] for d in config_differences(trained, current, keys)] == ["actions.base.wheel_speed_limit"]


@pytest.mark.unit
def test_unrecorded_key_blocks_and_plant_changes_do_not(task_tree):
    trained = copy.deepcopy(task_tree)
    del trained["actions"]["joints"]["smooth_targets"]
    actuator = next(iter(trained["scene"]["robot"]["actuators"]))
    trained["scene"]["robot"]["actuators"][actuator]["armature"] = 123.0
    trained["actions"]["joints"]["controller_period"] = 0.004
    trained["observations"]["policy"]["base_pose_error"]["params"]["drift_std"] = 0.5
    [difference] = config_differences(trained, task_tree)
    assert difference == {
        "key": "actions.joints.smooth_targets",
        "trained": "not recorded",
        "now": task_tree["actions"]["joints"]["smooth_targets"],
    }
    trained["commands"]["motion"]["class_type"] = "rby1_lab.tasks.dance.mdp.commands:OtherCommand"
    trained["sim"]["gravity"] = (0.0, 0.0, -9.7)
    # display and logging settings change with Isaac Lab, not with the robot
    trained["sim"]["default_visualizer_cfg"] = {"eye": (1.0, 2.0, 3.0)}
    trained["sim"]["log_dir"] = "/home/someone/logs"
    plant = [d["key"] for d in plant_differences(trained, task_tree)]
    assert any(key.startswith(f"scene.robot.actuators.{actuator}.armature") for key in plant)
    assert "actions.joints.controller_period" in plant
    assert "actions.joints.smooth_targets" not in plant
    assert {"commands.motion.class_type", "sim.gravity"} <= set(plant)
    assert not [key for key in plant if key.startswith(("sim.default_visualizer_cfg", "sim.log_dir", MOTION_KEY))]
    assert [d["key"] for d in observation_differences(trained, task_tree)] == [
        "observations.policy.base_pose_error.params.drift_std"
    ]


@pytest.mark.unit
def test_the_task_against_its_own_dump_has_no_difference(tmp_path, task_tree):
    run = load_run_config(_write_run(tmp_path / "same", task_tree))
    default = task_tree["commands"]["motion"]["motion_file"]
    check = check_training_config(run, task_tree, motion_file=default, motion_is_named=False)
    assert check.motion_source == "run"
    assert (check.differences, check.observation_differences, check.plant_differences, check.warnings) == (
        [],
        [],
        [],
        [],
    )
    # the same through YAML after a change of each kind
    changed = copy.deepcopy(task_tree)
    changed["actions"]["joints"]["max_target_lead"] = 0.25
    changed["scene"]["robot"]["spawn"]["usd_path"] = "/other/computer/rby1_m_planar.usd"
    changed["events"]["reset_to_reference"]["params"]["joint_position_noise"] = 0.5
    run = load_run_config(_write_run(tmp_path / "changed", changed))
    check = check_training_config(run, task_tree, motion_file=default, motion_is_named=False)
    assert [d["key"] for d in check.differences] == ["actions.joints.max_target_lead"]
    # the USD is compared by file name: the same file on another computer is no difference
    assert [d["key"] for d in check.plant_differences] == ["events.reset_to_reference.params.joint_position_noise"]


@pytest.mark.unit
def test_motion_newer_than_the_run_is_a_warning(tmp_path, task_tree):
    motion = tmp_path / "m.npz"
    motion.write_bytes(b"m")
    run = load_run_config(_write_run(tmp_path / "run", _with_motion(task_tree, motion), "2026-11-19T07:46:25+00:00"))
    check = check_training_config(run, task_tree, motion_file=motion, motion_is_named=False)
    assert check.differences == []
    [warning] = check.warnings
    assert "after the run started" in warning


@pytest.mark.unit
def test_allow_list_unblocks_only_named_keys():
    differences = [
        {"key": "actions.joints.acceleration_limit", "trained": 80.0, "now": 40.0},
        {"key": MOTION_KEY, "trained": "a.npz (sha256 0)", "now": "b.npz (sha256 1)"},
    ]
    with pytest.raises(RuntimeError) as error:
        require_allowed(differences, "actions.joints.acceleration_limit")
    message = str(error.value)
    assert f"{MOTION_KEY}: trained a.npz (sha256 0), now b.npz (sha256 1)" in message
    assert "acceleration_limit: trained" not in message
    assert f"--allow-config-mismatch actions.joints.acceleration_limit,{MOTION_KEY} (or all)" in message
    require_allowed(differences, "all")
    require_allowed(differences, f" actions.joints.acceleration_limit , {MOTION_KEY}")
    require_allowed(differences, MOTION_KEY, always_allowed=["actions.joints.acceleration_limit"])
    with pytest.raises(RuntimeError, match=f"--allow-config-mismatch {re.escape(MOTION_KEY)} "):
        require_allowed(differences, always_allowed=["actions.joints.acceleration_limit"])
    require_allowed([])


@pytest.mark.unit
def test_a_checkpoint_without_its_run_needs_a_named_motion_and_an_allowance(tmp_path, task_tree):
    default = task_tree["commands"]["motion"]["motion_file"]
    check = check_training_config(None, task_tree, motion_file=default, motion_is_named=False)
    assert [d["key"] for d in check.differences] == ["run_config", MOTION_KEY]
    check = check_training_config(None, task_tree, motion_file=default, motion_is_named=True)
    assert [d["key"] for d in check.differences] == ["run_config"]


@pytest.mark.unit
def test_every_compared_key_exists_in_the_task_cfg(task_tree):
    for key in (*DANCE_CONTROL_KEYS, *DANCE_PLANT_KEYS, MOTION_KEY):
        assert rollout._lookup(task_tree, key) is not rollout._ABSENT, key
    assert rollout.observation_term_names(task_tree)
    assert config_differences(task_tree, task_tree) == []


@pytest.mark.unit
@pytest.mark.skipif(not DANCE_LOG_ROOT.is_dir(), reason="no dance training runs on this computer")
def test_recorded_runs_parse_and_their_motion_is_found_or_reported_missing():
    runs = [path for path in sorted(DANCE_LOG_ROOT.iterdir()) if (path / "params" / "env.yaml").is_file()]
    assert runs
    for run_dir in runs:
        run = load_run_config(run_dir / "model_0.pt")
        assert run.created_at.tzinfo is not None, run_dir.name
        # None for a run on a motion that no longer ships (the motions before crisp_v4 left the tree on 2026-12-14;
        # they are in the history up to 2766e52): evaluating such a run needs its motion named
        motion, _ = locate_recorded_file(rollout._lookup(run.env, MOTION_KEY))
        assert motion is None or motion.is_file(), run_dir.name


@pytest.mark.unit
@pytest.mark.skipif(not V15_CHECKPOINT.is_file(), reason="the v15 run is not on this computer")
def test_v15_needs_one_allowance_and_brings_its_motion(capsys):
    # the deployed policy exported and evaluated without --allow-config-mismatch until 2026-12-09; since arm_3 is
    # commanded 60 rad/s^2 (v15 was trained with 80) it needs that one key. Another deliberate change of a control
    # setting that breaks it must say so here
    from isaaclab_rl.rsl_rl import check_rsl_rl_version, handle_deprecated_rsl_rl_cfg

    from isaaclab_tasks.utils import resolve_task_config

    import rby1_lab.tasks  # noqa: F401

    # the scripts' configuration: play mode, whose changes the check must not count as training differences
    env_cfg, agent_cfg = resolve_task_config(TASK, "rsl_rl_cfg_entry_point", play_mode=True, overrides=[])
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
    with pytest.raises(RuntimeError, match="--allow-config-mismatch actions.joints.acceleration_limit"):
        require_training_config(V15_CHECKPOINT, env_cfg, agent_cfg)
    env_cfg, agent_cfg = resolve_task_config(TASK, "rsl_rl_cfg_entry_point", play_mode=True, overrides=[])
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
    training = require_training_config(V15_CHECKPOINT, env_cfg, agent_cfg, allow="actions.joints.acceleration_limit")
    assert [d["key"] for d in training["config_differences"]] == ["actions.joints.acceleration_limit"]
    # v15 drew its 1 cm odometry noise through drift_std; the task's noise model has it now (reported, not refused)
    # and v15 observed the instantaneous base velocity, which its run did not name (reported, not refused)
    assert [d["key"] for d in training["observation_differences"]] == [
        "observations.policy.base_pose_error.params.drift_std",
        "observations.policy.base_pose_error.noise.func",
        "observations.policy.base_pose_error.noise.position_std",
        "observations.policy.base_velocity.params.source",
    ]
    source = next(d for d in training["observation_differences"] if d["key"].endswith("base_velocity.params.source"))
    assert (source["trained"], source["now"]) == ("not recorded", "pose_difference")
    # the plant it was not trained on: actuator settings (drive data of 2026-11-27, arm_6 in real units of 2026-12-01)
    # and the episode start that keeps the joints moving (2026-12-02)
    assert training["plant_differences"]
    assert all(
        d["key"].startswith("scene.robot.actuators.") or d["key"] == "actions.joints.start_moving"
        for d in training["plant_differences"]
    )
    assert training["motion"] == "src/rby1_lab/assets/data/motions/upload_63-77_crisp_v6.npz"
    assert training["motion_source"] == "run"
    # the same file as deploy/bundles/dance_upload_63-77_crisp_v15/motion.npz
    assert training["motion_sha256"].startswith("7f3a97a3")
    assert env_cfg.commands.motion.motion_file == str(PROJECT_DIR / training["motion"])
    assert training["checkpoint"] == project_path(V15_CHECKPOINT)
    assert set(training["config_sha256"]) == {"env.yaml", "agent.yaml"}
    assert "differ from training (reported, not refused)" in capsys.readouterr().out


class _FakeRunner:
    """rsl_rl's runner for :class:`_FakeVecEnv`: loads nothing and acts with zeros."""

    def __init__(self, env: _FakeVecEnv, agent_cfg=None):
        self.env = env

    def load(self, path: str) -> None:
        pass

    def get_inference_policy(self, device):
        return lambda obs: torch.zeros(self.env.num_envs, self.env.num_actions)


@pytest.fixture
def no_simulation(run_script, monkeypatch):
    """Make starting the simulation of :func:`run_script` fail; call the returned function to allow it again."""

    def refuse(env_cfg, args):
        raise AssertionError("the simulation started")

    monkeypatch.setattr(sys.modules["isaaclab.app"], "launch_simulation", refuse)
    return lambda: monkeypatch.setattr(
        sys.modules["isaaclab.app"], "launch_simulation", lambda env_cfg, args: contextlib.nullcontext()
    )


@pytest.mark.unit
def test_evaluate_checks_the_training_run_before_the_simulation(
    run_script, no_simulation, monkeypatch, tmp_path, task_tree, capsys
):
    trained = copy.deepcopy(task_tree)
    trained["actions"]["joints"]["acceleration_limit"] = 40.0
    checkpoint = _write_run(tmp_path / "run", trained)
    argv = ("--checkpoint", str(checkpoint), "--num_envs", "1", "--output", str(tmp_path / "out"))
    with pytest.raises(RuntimeError, match=r"actions\.joints\.acceleration_limit: trained 40\.0"):
        run_script("evaluate_dance", *argv)
    # a mistyped run directory is no run without a configuration
    with pytest.raises(FileNotFoundError, match="No checkpoint at"):
        run_script("evaluate_dance", "--checkpoint", str(tmp_path / "rnu" / "model_9.pt"))

    no_simulation()
    monkeypatch.setattr(pytest.importorskip("isaaclab_rl.rsl_rl"), "create_rsl_rl_runner", _FakeRunner)
    capsys.readouterr()
    run_script("evaluate_dance", *argv, "--allow-config-mismatch", "actions.joints.acceleration_limit")
    assert "1 settings differ from training and run as allowed" in capsys.readouterr().out
    report = json.loads((tmp_path / "out" / "report.json").read_text())
    assert [d["key"] for d in report["training"]["config_differences"]] == ["actions.joints.acceleration_limit"]
    assert report["checkpoint_sha256"] == hashlib.sha256(b"weights").hexdigest()
    assert report["policy"] == project_path(checkpoint)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda env_cfg, agent_cfg: setattr(agent_cfg, "clip_actions", 1.0), "agent clip_actions"),
        (lambda env_cfg, agent_cfg: setattr(env_cfg.actions.base, "clip", {".*": (-1.0, 1.0)}), "actions.base.clip"),
        (lambda env_cfg, agent_cfg: setattr(env_cfg, "decimation", 50), "10 Hz decisions"),
        (lambda env_cfg, agent_cfg: setattr(env_cfg.actions.base, "stream_rate", 50.0), "joints and base at one rate"),
    ],
)
def test_export_refuses_a_task_the_runtime_cannot_run(
    run_script, no_simulation, monkeypatch, tmp_path, change, message
):
    from isaaclab.utils.dict import class_to_dict

    import isaaclab_tasks.utils as task_utils

    env_cfg, agent_cfg = _dance_cfgs()
    change(env_cfg, agent_cfg)
    monkeypatch.setattr(task_utils, "resolve_task_config", lambda task, entry_point, **kwargs: (env_cfg, agent_cfg))
    # trained so: the training check passes and the runtime's limits are what stops the export
    checkpoint = _write_run(tmp_path / "run", {**class_to_dict(env_cfg), "agent": class_to_dict(agent_cfg)})
    # the exporter puts deploy/ on the path when it is loaded
    monkeypatch.setattr(sys, "path", list(sys.path))
    with pytest.raises(RuntimeError, match=message):
        run_script("export_dance_policy", "--checkpoint", str(checkpoint), "--output", str(tmp_path / "bundle"))
    assert not (tmp_path / "bundle").exists()


# -- the base velocity the export checks: the runtime's (task-1)


class _SimulationStarted(Exception):
    """Raised in place of the simulation, once the exporter has prepared its configuration."""


@pytest.fixture
def export_script(run_script, monkeypatch):
    """The exporter's module, loaded as :func:`run_script` loads it, without running ``main``."""
    monkeypatch.setattr(sys, "argv", ["export_dance_policy.py", "--checkpoint", "model.pt"])
    # the exporter puts deploy/ on the path when it is loaded
    monkeypatch.setattr(sys, "path", list(sys.path))
    spec = importlib.util.spec_from_file_location("_script_export_helpers", SCRIPTS_DIR / "export_dance_policy.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.unit
def test_export_rebuilds_the_base_velocity_by_the_runtime_rule(export_script):
    motion = DanceMotion(DANCE_MOTION, DANCE_JOINTS, BODIES, "cpu")
    poses = motion.sample(motion.base_pose, torch.arange(0.0, 5.0, STEP_DT)).double()
    rebuilt = export_script.runtime_base_velocities(poses.numpy(), STEP_DT)
    # the robot starts at rest; after a start at rest the simulation's first observation is zero too
    assert np.array_equal(rebuilt[0], np.zeros(3))
    # then the term the task trains on: the pose difference over a decision
    expected = pose_difference_velocity_body(poses[1:], poses[:-1], STEP_DT).numpy()
    np.testing.assert_allclose(rebuilt[1:], expected, rtol=0.0, atol=1e-9)
    assert np.abs(expected).max() > 0.1


@pytest.mark.unit
def test_export_parity_names_the_observation_term(export_script):
    terms, sizes = ("phase", "base_velocity", "actions"), (3, 3, 25)
    observed = np.random.default_rng(0).normal(size=(10, 31)).astype(np.float32)
    built = observed.copy()
    built[4, 3:6] += 2e-3
    errors = export_script.observation_term_errors(built, observed, terms, sizes)
    assert errors["phase"] == errors["actions"] == 0.0
    assert errors["base_velocity"] == pytest.approx(2e-3, rel=1e-3)
    with pytest.raises(RuntimeError, match=r"observation terms base_velocity 0\.002"):
        export_script.require_observation_term_parity(errors)
    built[4, 3:6] = observed[4, 3:6] + 5e-4
    built[7, 0] = np.nan
    errors = export_script.observation_term_errors(built, observed, terms, sizes)
    with pytest.raises(RuntimeError, match=r"observation terms phase nan"):
        export_script.require_observation_term_parity(errors)
    built[7, 0] = observed[7, 0]
    export_script.require_observation_term_parity(export_script.observation_term_errors(built, observed, terms, sizes))


@pytest.mark.unit
def test_export_names_the_base_velocity_the_policy_is_fed(export_script, tmp_path, task_tree, capsys):
    """The contract's source (what the runtime must feed) and the training block's (what the checkpoint saw)."""
    env_cfg, _ = _dance_cfgs()
    trained_now = _write_run(tmp_path / "now", task_tree)
    assert export_script.base_velocity_sources(env_cfg, trained_now) == ("pose_difference", "pose_difference")
    assert "warning" not in capsys.readouterr().out
    # a run from before the parameter (v15) observed the simulator's velocity and runs on the pose difference, as
    # its bundle without the key does: the re-export keeps running in control and keeps the trained source
    before = copy.deepcopy(task_tree)
    del before["observations"]["policy"]["base_velocity"]["params"]["source"]
    trained_before = _write_run(tmp_path / "before", before)
    assert export_script.base_velocity_sources(env_cfg, trained_before) == ("pose_difference", "instantaneous")
    assert "trained on 'instantaneous' (training.base_velocity_source)" in capsys.readouterr().out
    # a run that names another source gets it: the runtime refuses control with that bundle
    named = copy.deepcopy(task_tree)
    named["observations"]["policy"]["base_velocity"]["params"]["source"] = "instantaneous"
    trained_named = _write_run(tmp_path / "named", named)
    assert export_script.base_velocity_sources(env_cfg, trained_named) == ("instantaneous", "instantaneous")
    assert "refuses control with this bundle" in capsys.readouterr().out
    # a checkpoint without its run: the task's
    alone = tmp_path / "alone" / "model_9.pt"
    alone.parent.mkdir()
    alone.write_bytes(b"weights")
    assert export_script.base_velocity_sources(env_cfg, alone) == ("pose_difference", None)
    assert "no run configuration names the base velocity" in capsys.readouterr().out
    if V15_CHECKPOINT.is_file():
        # its re-export keeps working on the robot and records what it was trained on
        assert export_script.base_velocity_sources(env_cfg, V15_CHECKPOINT) == ("pose_difference", "instantaneous")


@pytest.mark.unit
def test_export_starts_at_rest_and_refuses_a_task_that_observes_another_base_velocity(
    run_script, monkeypatch, tmp_path
):
    from isaaclab.utils.dict import class_to_dict

    import isaaclab_tasks.utils as task_utils

    env_cfg, agent_cfg = _dance_cfgs()
    monkeypatch.setattr(task_utils, "resolve_task_config", lambda task, entry_point, **kwargs: (env_cfg, agent_cfg))
    checkpoint = _write_run(tmp_path / "run", {**class_to_dict(env_cfg), "agent": class_to_dict(agent_cfg)})
    started = []

    def launch(cfg, args):
        started.append(cfg)
        raise _SimulationStarted

    monkeypatch.setattr(sys.modules["isaaclab.app"], "launch_simulation", launch)
    monkeypatch.setattr(sys, "path", list(sys.path))
    argv = ("--checkpoint", str(checkpoint), "--output", str(tmp_path / "bundle"))
    with pytest.raises(_SimulationStarted):
        run_script("export_dance_policy", *argv)
    assert started[0].events.reset_to_reference.params["joint_velocity_scale_range"] == (0.0, 0.0)
    assert started[0].observations.policy.base_velocity.params["source"] == "pose_difference"

    env_cfg.observations.policy.base_velocity.params["source"] = "instantaneous"
    with pytest.raises(RuntimeError, match=r"env\.observations\.policy\.base_velocity\.params\.source=instantaneous"):
        run_script("export_dance_policy", *argv)
    assert len(started) == 1


# -- provenance (scripts-6)


@pytest.mark.unit
def test_project_path_keeps_the_run_name_outside_the_project(tmp_path):
    assert project_path(PROJECT_DIR / "logs" / "run_a" / "model_9.pt") == "logs/run_a/model_9.pt"
    assert project_path("/elsewhere/run_a/model_9.pt") == "run_a/model_9.pt"
    assert project_path(tmp_path / "x.npz", project_dir=tmp_path) == "x.npz"


@pytest.mark.unit
def test_usd_layer_hashes_cover_the_composed_robot():
    robot_dir = RBY1_LAB_ASSETS_DIR / "robots" / "rby1"
    layers = usd_layer_hashes(robot_dir / "rby1_m_planar.usd")
    expected = (
        "rby1_m_planar.usd",
        "rby1_m_gripper.usd",
        "rby1_m.usd",
        "gripper/rb_gripper_left.usd",
        "gripper/rb_gripper_right.usd",
    )
    assert set(layers) == {project_path(robot_dir / name) for name in expected}
    for name, digest in layers.items():
        assert digest == hashlib.sha256((PROJECT_DIR / name).read_bytes()).hexdigest(), name
    # the shipped file is the one its provenance notes describe
    notes = (robot_dir / "PROVENANCE.md").read_text().split("## `rby1_m_planar.usd`")[1]
    output = re.search(r"Output sha256: `([0-9a-f]{64})`", notes).group(1)
    assert layers[project_path(robot_dir / "rby1_m_planar.usd")] == output


@pytest.mark.unit
def test_asset_record_hashes_usd_urdf_and_provenance(tmp_path):
    (tmp_path / "part.usda").write_text('#usda 1.0\ndef Xform "Part" {}\n')
    (tmp_path / "robot.usda").write_text(
        '#usda 1.0\ndef Xform "Robot" (prepend references = @./part.usda@</Part>) {}\n'
    )
    (tmp_path / "PROVENANCE.md").write_text("notes\n")
    (tmp_path / "robot.urdf").write_text("<robot name='r'/>\n")
    env_cfg = SimpleNamespace(
        scene=SimpleNamespace(robot=SimpleNamespace(spawn=SimpleNamespace(usd_path=str(tmp_path / "robot.usda"))))
    )
    record = asset_record(env_cfg, tmp_path / "robot.urdf")
    sha = {
        name: hashlib.sha256((tmp_path / name).read_bytes()).hexdigest()
        for name in ("robot.usda", "part.usda", "robot.urdf", "PROVENANCE.md")
    }
    assert record["usd_sha256"] == sha["robot.usda"]
    assert sorted(record["usd_layers_sha256"].values()) == sorted((sha["robot.usda"], sha["part.usda"]))
    assert record["urdf_sha256"] == sha["robot.urdf"] and record["provenance_sha256"] == sha["PROVENANCE.md"]
    assert record["usd"] == project_path(tmp_path / "robot.usda")
    assert file_sha256(tmp_path / "robot.urdf") == sha["robot.urdf"]


@pytest.mark.unit
def test_evaluate_report_names_files_relative_to_the_project(run_script, tmp_path):
    report, _, env = _evaluate(run_script, tmp_path, 1)
    assert report["policy"] == "zero"
    assert (
        report["motion"] == project_path(DANCE_MOTION) == "src/rby1_lab/assets/data/motions/upload_63-77_crisp_v6.npz"
    )
    assert report["motion_sha256"] == hashlib.sha256(DANCE_MOTION.read_bytes()).hexdigest()
    assert report["torque_tool"] == {"urdf": PROJECT_URDF, "smoothing_s": TORQUE_SMOOTHING}
    assert env.torque_tool == {"urdf": PROJECT_DIR / PROJECT_URDF, "smoothing": TORQUE_SMOOTHING}
    assert env.capsule_urdfs == {PROJECT_DIR / PROJECT_URDF}
    assert report["assets"]["usd"] == "src/rby1_lab/assets/data/robots/rby1/rby1_m_planar.usd"
    assert report["assets"]["urdf"] == PROJECT_URDF
    assert report["training"] is None and report["checkpoint_sha256"] is None
    assert str(PROJECT_DIR) not in json.dumps(report)


@pytest.mark.unit
def test_record_metadata_names_the_motion_and_the_base_limits(run_script, tmp_path):
    path = tmp_path / "rollout.npz"
    run_script(
        "record_dance_rollout", "--policy", "zero", "--output", str(path), "--base-velocity", "1.0", "1.0", "3.0"
    )
    with np.load(path) as recording:
        metadata = json.loads(str(recording["metadata"]))
    # motion_torques.py tells a simulated rollout by this source
    assert metadata["source"] == "scripts/record_dance_rollout.py"
    assert metadata["motion"] == "src/rby1_lab/assets/data/motions/upload_63-77_crisp_v6.npz"
    assert metadata["motion_sha256"] == hashlib.sha256(DANCE_MOTION.read_bytes()).hexdigest()
    # the task's hardware version, by which tools/dance pick the robot description for this file
    assert metadata["robot_model"]["key"] == "m_v1.2" and metadata["robot_model"]["urdf"] == "rby1_m_v1.2.urdf"
    assert metadata["base_limits"]["velocity_limit"] == [1.0, 1.0, 3.0]
    assert metadata["base_limits"]["overridden"] == ["actions.base.velocity_limit"]
    assert metadata["training"] is None


# -- public names (scripts-7)


@pytest.mark.unit
def test_scripts_use_public_names_of_the_task_terms():
    private = re.compile(r"\b(?:joints|joint_term|base|base_term|command|robot)\._[a-z]\w*")
    for name in ("export_dance_policy", "evaluate_dance", "record_dance_rollout"):
        source = (SCRIPTS_DIR / f"{name}.py").read_text()
        assert private.findall(source) == [], name
        assert "_capsule_set" not in source, name


# -- imports


@pytest.mark.unit
@pytest.mark.kitless
def test_rollout_imports_without_isaac_lab():
    # the module is loaded from its file, apart from its package, whose __init__ registers the Isaac Lab tasks
    code = "\n".join(
        (
            "import importlib.util, json, sys",
            f"spec = importlib.util.spec_from_file_location('rollout', {str(Path(rollout.__file__))!r})",
            "module = importlib.util.module_from_spec(spec)",
            # registered as an import does: dataclasses look their module up while it runs
            "sys.modules['rollout'] = module",
            "spec.loader.exec_module(module)",
            "heavy = {'isaaclab', 'isaaclab_tasks', 'isaacsim', 'omni', 'carb', 'pxr', 'warp'}",
            "print(json.dumps(sorted(m for m in sys.modules if m.split('.')[0] in heavy)))",
        )
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, timeout=120)
    assert json.loads(result.stdout.splitlines()[-1]) == []


@pytest.mark.unit
def test_numpy_quantile_matches_torch_below_its_limit():
    # the report's p95 moved from torch.quantile to numpy: the same linear interpolation where both work
    values = torch.rand(1000, 7, generator=torch.Generator().manual_seed(2))
    assert float(np.quantile(values.numpy(), 0.95)) == pytest.approx(float(torch.quantile(values.flatten(), 0.95)))


def test_modules_imported_before_the_simulator_starts_leave_scipy_unloaded():
    # the dance scripts import these before launch_simulation; SciPy loaded before Kit makes Kit crash at startup
    import subprocess
    import sys

    code = (
        "import sys\n"
        "import rby1_lab.tasks.dance.mdp.capsules, rby1_lab.tasks.dance.mdp.rewards\n"
        "import rby1_lab.tasks.dance.mdp.support_reaction, rby1_lab.tasks.dance.rollout, rby1_lab.policy_export\n"
        "print(sorted(m for m in sys.modules if m == 'scipy' or m.startswith('scipy.')))\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "[]", result.stdout


@pytest.mark.unit
def test_task_robot_model_is_the_model_of_the_motion_command():
    from rby1_lab.assets import rby1_models
    from rby1_lab.tasks.dance.config.rby1.dance_env_cfg import RBY1MV13DanceEnvCfg

    env_cfg, _ = _dance_cfgs()
    assert rollout.task_robot_model(env_cfg) is rby1_models.M_V12
    assert rollout.task_robot_model(RBY1MV13DanceEnvCfg()) is rby1_models.M_V13
    # a configuration from before the command named a model is v1.2's
    legacy = SimpleNamespace(commands=SimpleNamespace(motion=SimpleNamespace()))
    assert rollout.task_robot_model(legacy) is rby1_models.M_V12
    env_cfg.commands.motion.robot_model = "m_v9"
    with pytest.raises(ValueError, match="m_v9"):
        rollout.task_robot_model(env_cfg)


@pytest.mark.unit
def test_evaluate_of_the_v13_task_uses_the_v13_urdf(run_script, tmp_path, monkeypatch):
    import isaaclab_tasks.utils as task_utils
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

    from rby1_lab.assets import rby1_models

    task = "Rby1Lab-Dance-RBY1-M-v1.3"
    cfgs = lambda *args, **kwargs: tuple(  # noqa: E731
        load_cfg_from_registry(task, entry) for entry in ("env_cfg_entry_point", "rsl_rl_cfg_entry_point")
    )
    monkeypatch.setattr(task_utils, "resolve_task_config", cfgs)
    argv = ("--task", task, "--policy", "zero", "--num_envs", "1", "--output", str(tmp_path))
    env = run_script("evaluate_dance", *argv)
    report = json.loads((tmp_path / "report.json").read_text())
    urdf = rby1_models.M_V13.urdf
    assert env.torque_tool["urdf"] == urdf
    # the capsule distances of the report are those of the v1.3 capsules, the hand capsules included
    assert env.capsule_urdfs == {urdf}
    assert report["torque_tool"]["urdf"] == report["assets"]["urdf"] == project_path(urdf)
    assert report["assets"]["urdf_sha256"] == file_sha256(urdf)
    assert Path(report["assets"]["usd"]).name == rby1_models.M_V13.planar_usd_file
