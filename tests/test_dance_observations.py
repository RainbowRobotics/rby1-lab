# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The dance task's observation terms and their noise, without a simulator."""

import inspect
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from isaaclab.managers import ObservationManager, ObservationTermCfg
from isaaclab.utils.noise import UniformNoiseCfg, uniform_noise

from rby1_lab.tasks.dance.config.rby1.dance_env_cfg import RBY1MDanceEnvCfg
from rby1_lab.tasks.dance.mdp.commands import MotionPhaseCommand
from rby1_lab.tasks.dance.mdp.motion import pose_difference_velocity_body
from rby1_lab.tasks.dance.mdp.noise_cfg import OdometryErrorNoiseCfg, odometry_position_noise_std
from rby1_lab.tasks.dance.mdp.observations import (
    BASE_VELOCITY_SOURCES,
    base_velocity_body,
    odometry_error_noise,
    reference_base_pose_error,
)
from rby1_lab.tasks.dance.rollout import prepare_rollout_cfg

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "deploy"))

from rby1_reach_runtime.dance_contract import BASE_VELOCITY_SOURCES as CONTRACT_BASE_VELOCITY_SOURCES  # noqa: E402
from rby1_reach_runtime.dance_session import RUNTIME_BASE_VELOCITY_SOURCE, odometry_velocity_body  # noqa: E402

ROWS = 200_000
"""Samples per statistic: the standard deviation of a std estimate is then about 0.16 % of it."""

UNIFORM_STD = 0.02 / math.sqrt(12.0)
"""Standard deviation of the task's uniform noise in [-0.01, 0.01] [m]."""


def _fake_env(base_pose: torch.Tensor, ref_base_pose: torch.Tensor) -> SimpleNamespace:
    """What the base pose error term and the observation manager read of an environment."""
    command = SimpleNamespace(base_pose=base_pose, ref_base_pose=ref_base_pose)
    return SimpleNamespace(
        num_envs=base_pose.shape[0],
        device="cpu",
        # a playing simulation: the manager resolves its terms at once instead of waiting for the physics
        sim=SimpleNamespace(is_playing=lambda: True),
        command_manager=SimpleNamespace(get_term={"motion": command}.__getitem__),
    )


def _base_pose_error_manager(observations: object, env: SimpleNamespace) -> ObservationManager:
    """Observation manager over the task's own observation groups, as the environment builds it from its cfg.

    Every term but ``base_pose_error`` is left out: the others read the robot and the action manager, which the fake
    environment does not have. The groups are not rebuilt, so their own settings (``enable_corruption``,
    ``concatenate_terms``) and term configurations reach the manager.
    """
    for group in vars(observations).values():
        for name, term in list(vars(group).items()):
            if isinstance(term, ObservationTermCfg) and name != "base_pose_error":
                setattr(group, name, None)
    return ObservationManager(observations, env)


def _random_poses(rows: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Measured and reference base poses ``(x, y, yaw)`` with yaws across the circle."""
    pose = torch.empty(rows, 3).uniform_(-math.pi, math.pi)
    reference = pose + torch.empty(rows, 3).uniform_(-0.3, 0.3)
    return pose, reference


@pytest.mark.unit
def test_odometry_error_noise_statistics():
    torch.manual_seed(0)
    data = torch.zeros(ROWS, 4)
    noisy = odometry_error_noise(data, OdometryErrorNoiseCfg())
    torch.testing.assert_close(data, torch.zeros(ROWS, 4))
    std = noisy.std(dim=0)
    torch.testing.assert_close(std[:2], torch.full((2,), math.hypot(0.01, UNIFORM_STD)), rtol=0.03, atol=0.0)
    torch.testing.assert_close(std[2:], torch.full((2,), UNIFORM_STD), rtol=0.03, atol=0.0)
    assert noisy.mean(dim=0).abs().max() < 2e-4
    # the uniform part stays within its range
    assert noisy[:, 2:].abs().max() <= 0.01

    # without the uniform part uniform_noise hands back its input; the Gaussian must not land in it
    data = torch.zeros(4, 4)
    noisy = odometry_error_noise(data, OdometryErrorNoiseCfg(n_min=0.0, n_max=0.0))
    assert noisy is not data
    torch.testing.assert_close(data, torch.zeros(4, 4))
    assert (noisy[:, :2] != 0.0).all() and (noisy[:, 2:] == 0.0).all()


@pytest.mark.unit
def test_odometry_error_noise_has_the_distribution_of_the_former_drift_noise():
    """Gaussian noise on the measured position before the rotation into the base frame (``drift_std``, as v15
    trained) plus the uniform noise, against the uniform noise plus the Gaussian on ``(dx, dy)``."""
    torch.manual_seed(1)
    pose, reference = _random_poses(ROWS)
    env = _fake_env(pose, reference)
    exact = reference_base_pose_error(env, "motion")
    uniform = UniformNoiseCfg(n_min=-0.01, n_max=0.01)
    former = uniform_noise(reference_base_pose_error(env, "motion", drift_std=0.01), uniform) - exact
    now = odometry_error_noise(exact, OdometryErrorNoiseCfg()) - exact
    expected_std = torch.tensor([math.hypot(0.01, UNIFORM_STD)] * 2 + [UNIFORM_STD] * 2)
    torch.testing.assert_close(former.std(dim=0), now.std(dim=0), rtol=0.02, atol=0.0)
    for error in (former, now):
        torch.testing.assert_close(error.std(dim=0), expected_std, rtol=0.03, atol=0.0)
        assert error.mean(dim=0).abs().max() < 2e-4
        # the noise of dx and dy is independent whatever the yaw
        assert abs(float(torch.corrcoef(error[:, :2].T)[0, 1])) < 0.01


@pytest.mark.unit
def test_drift_std_parameter_still_works():
    pose = torch.tensor([[1.0, 2.0, 0.5]]).repeat(ROWS, 1)
    reference = torch.tensor([[1.3, 1.6, 0.9]]).repeat(ROWS, 1)
    env = _fake_env(pose, reference)
    cos, sin = math.cos(0.5), math.sin(0.5)
    expected = torch.tensor([cos * 0.3 - sin * 0.4, -sin * 0.3 - cos * 0.4, math.sin(0.4), math.cos(0.4)])

    torch.manual_seed(2)
    exact = reference_base_pose_error(env, "motion", drift_std=0.0)
    torch.testing.assert_close(exact, expected.expand(ROWS, 4), rtol=0.0, atol=1e-6)
    noisy = reference_base_pose_error(env, "motion", drift_std=0.01)
    # the noise goes on a copy: the command's measured pose is the robot's state
    torch.testing.assert_close(pose, torch.tensor([[1.0, 2.0, 0.5]]).expand(ROWS, 3), rtol=0.0, atol=0.0)
    error = noisy - exact
    torch.testing.assert_close(error[:, :2].std(dim=0), torch.full((2,), 0.01), rtol=0.03, atol=0.0)
    assert error[:, :2].mean(dim=0).abs().max() < 2e-4
    torch.testing.assert_close(noisy[:, 2:], exact[:, 2:], rtol=0.0, atol=0.0)


@pytest.mark.unit
def test_noise_follows_enable_corruption_in_the_task_cfg():
    env_cfg = RBY1MDanceEnvCfg()
    policy, critic = env_cfg.observations.policy, env_cfg.observations.critic
    for group in (policy, critic):
        term = group.base_pose_error
        # still a uniform noise: checks and overrides of n_min / n_max keep working
        assert isinstance(term.noise, OdometryErrorNoiseCfg) and isinstance(term.noise, UniformNoiseCfg)
        assert (term.noise.n_min, term.noise.n_max, term.noise.position_std) == (-0.01, 0.01, 0.01)
        assert str(term.noise.func) == "rby1_lab.tasks.dance.mdp.observations:odometry_error_noise"
        assert term.params == {"command_name": "motion", "drift_std": 0.0}
    assert policy.enable_corruption is True and critic.enable_corruption is False
    assert odometry_position_noise_std(policy) == pytest.approx(0.01)
    assert odometry_position_noise_std(critic) == 0.0

    # the observation manager keeps the noise of the policy and drops the critic's
    torch.manual_seed(3)
    pose, reference = _random_poses(64)
    env = _fake_env(pose, reference)
    exact = reference_base_pose_error(env, "motion")
    manager = _base_pose_error_manager(env_cfg.observations, env)
    assert manager.active_terms == {"policy": ["base_pose_error"], "critic": ["base_pose_error"]}
    observations = manager.compute()
    torch.testing.assert_close(observations["critic"], exact, rtol=0.0, atol=0.0)
    error = observations["policy"] - exact
    assert (error != 0.0).all() and error[:, 2:].abs().max() <= 0.01

    # the deterministic scripts switch the corruption off, and with it the noise
    prepare_rollout_cfg(env_cfg, SimpleNamespace(seed=42), whole_motion=True)
    assert odometry_position_noise_std(policy) == 0.0
    observations = _base_pose_error_manager(env_cfg.observations, env).compute()
    for group_name in ("policy", "critic"):
        torch.testing.assert_close(observations[group_name], exact, rtol=0.0, atol=0.0)


@pytest.mark.unit
def test_position_noise_std_combines_drift_std_and_the_noise_model():
    group = RBY1MDanceEnvCfg().observations.policy
    group.base_pose_error.params["drift_std"] = 0.01
    assert odometry_position_noise_std(group) == pytest.approx(math.sqrt(2.0) * 0.01)
    # drift_std applies whatever the corruption says
    group.enable_corruption = False
    assert odometry_position_noise_std(group) == pytest.approx(0.01)
    # a plain uniform noise puts no Gaussian on the position
    group.enable_corruption = True
    group.base_pose_error.noise = UniformNoiseCfg(n_min=-0.01, n_max=0.01)
    assert odometry_position_noise_std(group) == pytest.approx(0.01)


# -- base velocity: the pose difference over a decision, as the runtime measures it (task-1)

STEP_DT = 0.1
"""Decision period of the dance task [s]."""


def _runtime_velocity(pose: np.ndarray, previous: np.ndarray, dt: float = STEP_DT) -> np.ndarray:
    """The runtime's base velocity observation of one environment (float64)."""
    return odometry_velocity_body(np.asarray(pose, np.float64), np.asarray(previous, np.float64), dt, np.zeros(3))


@pytest.mark.unit
def test_pose_difference_velocity_matches_the_runtime():
    rng = np.random.default_rng(0)
    previous = np.column_stack((rng.uniform(-2.0, 2.0, (200, 2)), rng.uniform(-math.pi, math.pi, 200)))
    # yaw changes up to 1.5 rad, which cross +-pi in about one pair of eight
    pose = previous + np.column_stack((rng.uniform(-0.2, 0.2, (200, 2)), rng.uniform(-1.5, 1.5, 200)))
    pose[:, 2] = np.arctan2(np.sin(pose[:, 2]), np.cos(pose[:, 2]))
    assert (np.abs(pose[:, 2] - previous[:, 2]) > math.pi).sum() > 10
    lab = pose_difference_velocity_body(torch.from_numpy(pose), torch.from_numpy(previous), STEP_DT).numpy()
    runtime = np.stack([_runtime_velocity(p, q) for p, q in zip(pose, previous, strict=True)])
    np.testing.assert_allclose(lab, runtime, rtol=0.0, atol=1e-6)
    assert np.abs(runtime[:, 2]).max() < 1.51 / STEP_DT


@pytest.mark.unit
def test_pose_difference_of_steady_motion_is_the_body_velocity():
    # straight at (0.4, -0.25) m/s in the base frame, heading 0.7 rad
    yaw = 0.7
    world = torch.tensor(
        [math.cos(yaw) * 0.4 + math.sin(yaw) * 0.25, math.sin(yaw) * 0.4 - math.cos(yaw) * 0.25], dtype=torch.float64
    )
    previous = torch.tensor([1.0, -0.5, yaw], dtype=torch.float64)
    pose = previous + torch.cat((STEP_DT * world, torch.zeros(1, dtype=torch.float64)))
    velocity = pose_difference_velocity_body(pose, previous, STEP_DT)
    torch.testing.assert_close(velocity, torch.tensor([0.4, -0.25, 0.0], dtype=torch.float64), rtol=0.0, atol=1e-12)
    # turning in place, across +-pi: (0, 0, wz)
    previous = torch.tensor([[0.3, 0.2, 3.0]], dtype=torch.float64)
    pose = torch.tensor([[0.3, 0.2, 3.0 + 0.2 - 2.0 * math.pi]], dtype=torch.float64)
    velocity = pose_difference_velocity_body(pose, previous, STEP_DT)
    torch.testing.assert_close(velocity, torch.tensor([[0.0, 0.0, 2.0]], dtype=torch.float64), rtol=0.0, atol=1e-9)


def _planar_command(num_envs: int) -> tuple[MotionPhaseCommand, SimpleNamespace]:
    """The command's base velocity bookkeeping on a robot that is only a planar base: the real reset and update
    methods, the references left out. Returns the command and its environment, whose robot state a test writes."""
    env = SimpleNamespace(
        num_envs=num_envs,
        device="cpu",
        step_dt=STEP_DT,
        episode_length_buf=torch.zeros(num_envs, dtype=torch.long),
    )
    robot = SimpleNamespace(
        data=SimpleNamespace(
            joint_pos=SimpleNamespace(torch=torch.zeros(num_envs, 3)),
            joint_vel=SimpleNamespace(torch=torch.zeros(num_envs, 3)),
        )
    )
    command = MotionPhaseCommand.__new__(MotionPhaseCommand)
    command._env, command.robot, command.base_ids = env, robot, [0, 1, 2]
    command.start_time, command.time = torch.zeros(num_envs), torch.zeros(num_envs)
    command.previous_base_vel_w = torch.zeros(num_envs, 3)
    command.previous_base_pose = torch.zeros(num_envs, 3)
    command.base_vel_difference_b = torch.zeros(num_envs, 3)
    command._compute_references = lambda env_ids: None
    env.command_manager = SimpleNamespace(get_term={"motion": command}.__getitem__)
    return command, env


def _set_base_state(env: SimpleNamespace, env_ids, pose, velocity) -> None:
    data = env.command_manager.get_term("motion").robot.data
    data.joint_pos.torch[env_ids] = torch.as_tensor(pose, dtype=torch.float32)
    data.joint_vel.torch[env_ids] = torch.as_tensor(velocity, dtype=torch.float32)


def _observed(env: SimpleNamespace) -> np.ndarray:
    return base_velocity_body(env, "motion", source="pose_difference").numpy().astype(np.float64)


@pytest.mark.unit
def test_base_velocity_observation_is_the_pose_difference_after_both_kinds_of_reset():
    """env.reset() observes without a command update, a reset inside a step observes after one: either way the first
    observation of an episode is the start state's velocity, every later one the difference over the last decision."""
    command, env = _planar_command(2)
    start = np.array([[0.0, 0.0, 3.0], [1.0, -1.0, -0.5]])
    _set_base_state(env, slice(None), start, [[0.3, 0.1, 0.5], [0.0, 0.0, 0.0]])

    # path A: env.reset() resets every environment and observes at once
    command._resample_command(slice(None))
    torch.testing.assert_close(base_velocity_body(env, "motion", source="pose_difference"), command.base_vel_b)
    poses, crossed = [start], False
    for step in range(3):
        poses.append(poses[-1] + np.array([[0.04, -0.03, 0.12], [0.02, 0.05, -0.08]]) * (step + 1))
        poses[-1][:, 2] = np.arctan2(np.sin(poses[-1][:, 2]), np.cos(poses[-1][:, 2]))
        _set_base_state(env, slice(None), poses[-1], [[0.3, 0.1, 0.5], [0.2, 0.5, -0.8]])
        env.episode_length_buf += 1
        command._update_command()
        expected = np.stack([_runtime_velocity(poses[-1][i], poses[-2][i]) for i in range(2)])
        np.testing.assert_allclose(_observed(env), expected, rtol=0.0, atol=1e-5)
        crossed |= bool(poses[-2][0, 2] > 0.0 > poses[-1][0, 2])
    # environment 0 turned across +-pi
    assert crossed

    # path B: environment 1 times out inside a step; the command updates after its reset
    before_step = poses[-1]
    after_physics = before_step + np.array([[0.05, 0.0, 0.1], [0.05, 0.0, 0.1]])
    _set_base_state(env, slice(None), after_physics, [[0.5, 0.0, 1.0], [0.5, 0.0, 1.0]])
    env.episode_length_buf += 1
    restart = np.array([2.0, 2.0, 1.0])
    _set_base_state(env, [1], restart[None], [[0.7, -0.2, 0.4]])
    command._resample_command([1])
    env.episode_length_buf[1] = 0
    command._update_command()
    observed = _observed(env)
    np.testing.assert_allclose(observed[0], _runtime_velocity(after_physics[0], before_step[0]), rtol=0.0, atol=1e-5)
    np.testing.assert_allclose(observed[1], command.base_vel_b[1].numpy(), rtol=0.0, atol=0.0)
    # one decision later environment 1 differences from its start pose, not from the pose before its reset
    moved = np.array([[2.1, 2.0, 1.05]])
    _set_base_state(env, [1], moved, [[0.7, -0.2, 0.4]])
    env.episode_length_buf += 1
    command._update_command()
    np.testing.assert_allclose(_observed(env)[1], _runtime_velocity(moved[0], restart), rtol=0.0, atol=1e-5)


@pytest.mark.unit
def test_base_velocity_sources():
    command, env = _planar_command(1)
    _set_base_state(env, slice(None), [[0.5, 0.2, 1.2]], [[0.3, -0.1, 0.4]])
    command.base_vel_difference_b[:] = torch.tensor([1.0, 2.0, 3.0])
    # the default is the input of the policies trained before the source existed (v15)
    assert inspect.signature(base_velocity_body).parameters["source"].default == "instantaneous"
    torch.testing.assert_close(base_velocity_body(env, "motion"), command.base_vel_b)
    difference = base_velocity_body(env, "motion", source="pose_difference")
    torch.testing.assert_close(difference, torch.tensor([[1.0, 2.0, 3.0]]))
    with pytest.raises(ValueError, match="wheel_velocity"):
        base_velocity_body(env, "motion", source="wheel_velocity")
    # the names a bundle contract carries and the one the runtime computes
    assert set(BASE_VELOCITY_SOURCES) == set(CONTRACT_BASE_VELOCITY_SOURCES)
    assert RUNTIME_BASE_VELOCITY_SOURCE == "pose_difference"


@pytest.mark.unit
def test_task_observes_the_pose_difference():
    observations = RBY1MDanceEnvCfg().observations
    for group in (observations.policy, observations.critic):
        assert group.base_velocity.params == {"command_name": "motion", "source": "pose_difference"}
