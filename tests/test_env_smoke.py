# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Smoke tests that step every project environment in Isaac Sim.

These tests start Isaac Sim once for the module and need the ``isaacsim`` extra:

.. code-block:: bash

    uv run --extra isaacsim pytest -m integration
"""

import logging
import math
import sys
from types import SimpleNamespace

import gymnasium as gym
import pytest
import torch

import rby1_lab.tasks  # noqa: F401

TASKS = sorted(task_id for task_id in gym.registry if task_id.startswith("Rby1Lab-"))
NUM_ENVS = 2
NUM_STEPS = 20


@pytest.fixture(scope="module", autouse=True)
def simulation_app(request):
    """Start Isaac Sim for the tests in this module."""
    pytest.importorskip("isaacsim", reason="Isaac Sim is not installed; run with '--extra isaacsim'.")
    from isaaclab.test.utils import launch_test_simulation

    # Kit writes to the process file descriptors and crashes when pytest has redirected them.
    capture_manager = request.config.pluginmanager.getplugin("capturemanager")
    capture_manager.suspend_global_capture(in_=True)
    # Kit parses ``sys.argv`` on startup and aborts on pytest options such as ``-m``.
    argv = sys.argv
    sys.argv = argv[:1]
    try:
        launch_test_simulation()
    finally:
        sys.argv = argv
    yield
    capture_manager.resume_global_capture()


@pytest.mark.integration
@pytest.mark.parametrize("task_id", TASKS)
def test_random_actions(task_id):
    """An environment resets and steps with random actions without producing non-finite values."""
    from isaaclab.envs.utils.spaces import sample_space
    from isaaclab.sim import SimulationContext

    from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

    env_cfg = parse_env_cfg(task_id, num_envs=NUM_ENVS)
    env = None
    try:
        env = gym.make(task_id, cfg=env_cfg)
        observations, _ = env.reset()
        assert torch.isfinite(observations["policy"]).all()
        with torch.inference_mode():
            for _ in range(NUM_STEPS):
                actions = sample_space(
                    env.unwrapped.single_action_space, device=env.unwrapped.device, batch_size=NUM_ENVS
                )
                observations, rewards, _, _, _ = env.step(actions)
                assert torch.isfinite(observations["policy"]).all()
                assert torch.isfinite(rewards).all()
    finally:
        if env is not None:
            env.close()
        SimulationContext.clear_instance()


@pytest.mark.integration
def test_dance_base_command_follows_the_reference_at_the_stream_rate():
    """Every streamed base command is the reference velocity of its own time plus an interpolated correction."""
    from isaaclab.sim import SimulationContext

    from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

    task_id = "Rby1Lab-Dance-RBY1-M"
    env_cfg = parse_env_cfg(task_id, num_envs=NUM_ENVS)
    env_cfg.actions.base.tracking_gain_range = None
    env = None
    try:
        env = gym.make(task_id, cfg=env_cfg)
        env.reset()
        base_env = env.unwrapped
        command = base_env.command_manager.get_term("motion")
        base = base_env.action_manager.get_term("base")
        motion, step_dt = command.motion, base_env.step_dt
        scale = torch.tensor(env_cfg.actions.base.scale, device=base_env.device)
        actions = torch.zeros(NUM_ENVS, base_env.action_manager.total_action_dim, device=base_env.device)
        with torch.inference_mode():
            # the last command of a decision is due 0.09 s into it and computed for that time, as on the robot, although
            # the 250 Hz step that sends it is at 0.092 s; the command time is one step past the end of that decision
            env.step(actions)
            last = command.time - 2.0 * step_dt + 0.09
            torch.testing.assert_close(
                base.processed_actions, motion.sample(motion.base_vel_b, last), atol=1e-5, rtol=0
            )
            # a correction is reached over the decision, from the one streamed before it
            actions[:, -3:] = 0.2
            env.step(actions)
            last = command.time - 2.0 * step_dt + 0.09
            expected = motion.sample(motion.base_vel_b, last) + 0.9 * 0.2 * scale
            torch.testing.assert_close(base.processed_actions, expected, atol=1e-5, rtol=0)
            actions[:, -3:] = -0.2
            env.step(actions)
            last = command.time - 2.0 * step_dt + 0.09
            expected = motion.sample(motion.base_vel_b, last) + (0.2 + 0.9 * (-0.2 - 0.2)) * scale
            torch.testing.assert_close(base.processed_actions, expected, atol=1e-5, rtol=0)
    finally:
        if env is not None:
            env.close()
        SimulationContext.clear_instance()


class _Records(logging.Handler):
    """Keeps the warnings a logger emits."""

    def __init__(self):
        super().__init__(logging.WARNING)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


@pytest.mark.integration
def test_dance_action_accessors():
    """The joint action's public accessors describe its commands, and its start-up check reads the robot's ranges."""
    from isaaclab.sim import SimulationContext

    from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

    from rby1_lab.assets import RBY1_LAB_ASSETS_DIR
    from rby1_lab.tasks.dance.mdp.motion import DanceMotion, reference_limit_report

    task_id = "Rby1Lab-Dance-RBY1-M"
    env_cfg = parse_env_cfg(task_id, num_envs=NUM_ENVS)
    # on the action module's own logger and at its level: Kit may configure the root logger or stop propagation
    action_logger = logging.getLogger("rby1_lab.tasks.dance.mdp.actions")
    start_warnings, previous_level = _Records(), action_logger.level
    action_logger.addHandler(start_warnings)
    action_logger.setLevel(logging.WARNING)
    env = None
    try:
        # the default motion asks for more than the commands allow, so the default check warns and does not refuse
        env = gym.make(task_id, cfg=env_cfg)
        [warning] = [record.getMessage() for record in start_warnings.records]
        assert "test_groove_stance.npz" in warning
        assert "torso_2: acceleration 23.56 rad/s^2, 1.18 times the commanded 20 rad/s^2" in warning
        base_env = env.unwrapped
        command = base_env.command_manager.get_term("motion")
        joints = base_env.action_manager.get_term("joints")
        num_joints = len(joints.joint_names)
        assert num_joints == 22
        assert joints.joint_names == list(command.joint_names)
        assert joints.velocity_limit.shape == (num_joints,)
        assert joints.acceleration_limit.shape == (num_joints,)
        soft_limits = command.robot.data.soft_joint_pos_limits.torch[:, joints.joint_ids]
        torch.testing.assert_close(joints.position_limits, soft_limits)
        assert joints.measured_joint_pos.shape == joints.measured_joint_vel.shape == (NUM_ENVS, num_joints)

        def report(motion: DanceMotion) -> list[str]:
            limits = joints.position_limits[0].cpu().numpy()
            return reference_limit_report(
                joints.joint_names,
                motion.joint_pos.cpu().numpy(),
                motion.dt,
                limits[:, 0],
                limits[:, 1],
                joints.velocity_limit.cpu().numpy(),
                joints.acceleration_limit.cpu().numpy(),
            )

        # the simulated robot's own ranges give the report the unit tests derive from the URDF
        assert report(command.motion) == ["torso_2: acceleration 23.56 rad/s^2, 1.18 times the commanded 20 rad/s^2"]
        crisp_v6 = DanceMotion(
            RBY1_LAB_ASSETS_DIR / "motions" / "upload_63-77_crisp_v6.npz", joints.joint_names, [], "cpu"
        )
        # the lines follow the articulation's joint order; arm_3 is commanded 60 rad/s^2 since 2026-12-09 and this
        # motion of before was made with 80 (tests/test_dance_motion.py has the full lines)
        lines = report(crisp_v6)
        clipped = [line.split(":")[0] for line in lines if "outside the range targets are clipped to" in line]
        too_fast = [line.split(":")[0] for line in lines if "times the commanded 60 rad/s^2" in line]
        assert sorted(clipped) == ["left_arm_1", "right_arm_1", "right_arm_3"]
        assert sorted(too_fast) == ["left_arm_3", "right_arm_3"]
        assert len(lines) == len(clipped) + len(too_fast)
    finally:
        action_logger.removeHandler(start_warnings)
        action_logger.setLevel(previous_level)
        if env is not None:
            env.close()
        SimulationContext.clear_instance()


@pytest.mark.integration
def test_dance_observations_repeat_without_corruption():
    """Without corruption, every reset to the start of the motion observes the same base pose error.

    The odometry noise is the term's noise model (``OdometryErrorNoiseCfg``), so it goes with the corruption: in the
    critic always, in the policy once the deterministic scripts switch the corruption off.
    """
    from isaaclab.sim import SimulationContext

    from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

    from rby1_lab.tasks.dance.rollout import prepare_rollout_cfg

    task_id = "Rby1Lab-Dance-RBY1-M"
    env_cfg = parse_env_cfg(task_id, num_envs=NUM_ENVS)
    # corruption off, random_start off, joint noise 0, as in evaluation and export
    prepare_rollout_cfg(env_cfg, SimpleNamespace(seed=42), whole_motion=False)
    env = None
    try:
        env = gym.make(task_id, cfg=env_cfg)
        manager = env.unwrapped.observation_manager
        # no reseeding between the resets: a seed would repeat the noise too and hide it
        first = {group: obs.clone() for group, obs in env.reset()[0].items()}
        second = env.reset()[0]
        for group in ("policy", "critic"):
            names = manager.active_terms[group]
            dims = [math.prod(dim) for dim in manager.group_obs_term_dim[group]]
            index = names.index("base_pose_error")
            start = sum(dims[:index])
            part = slice(start, start + dims[index])
            torch.testing.assert_close(first[group][:, part], second[group][:, part], rtol=0.0, atol=0.0)
    finally:
        if env is not None:
            env.close()
        SimulationContext.clear_instance()


DANCE_START_ENVS = 64
DANCE_START_DECISIONS = 21


@pytest.mark.integration
def test_dance_episode_start_keeps_the_joints_moving():
    """Episodes start at a random time of the moving reference. With start_moving the controller's reference stays on
    the joints over the first decision instead of braking them, and no farther from them than later on."""
    from isaaclab.sim import SimulationContext

    from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

    task_id = "Rby1Lab-Dance-RBY1-M"
    errors = {}
    for start_moving in (False, True):
        env_cfg = parse_env_cfg(task_id, num_envs=DANCE_START_ENVS)
        # the same start times, noise and drive draws in both runs
        env_cfg.seed = 0
        env_cfg.actions.joints.start_moving = start_moving
        env = None
        try:
            env = gym.make(task_id, cfg=env_cfg)
            env.reset(seed=0)
            base_env = env.unwrapped
            joints = base_env.action_manager.get_term("joints")
            largest = torch.zeros(DANCE_START_ENVS, device=base_env.device)
            apply_actions = joints.apply_actions

            # bound now: the loop builds a new environment for each setting
            def recording_apply_actions(apply_actions=apply_actions, joints=joints, largest=largest):
                # the target the drives get on this physics step against where the joints are before it
                apply_actions()
                error = (joints.reference - joints.measured_joint_pos).abs().amax(dim=1)
                torch.maximum(largest, error, out=largest)

            joints.apply_actions = recording_apply_actions
            actions = torch.zeros(DANCE_START_ENVS, base_env.action_manager.total_action_dim, device=base_env.device)
            alive = torch.ones(DANCE_START_ENVS, dtype=torch.bool, device=base_env.device)
            per_decision = []
            with torch.inference_mode():
                for _ in range(DANCE_START_DECISIONS):
                    largest.zero_()
                    _, _, terminated, truncated, _ = env.step(actions)
                    # a decision that ends an episode still belongs to it; the next one is another start
                    per_decision.append(torch.where(alive, largest, torch.nan))
                    alive &= ~(terminated | truncated)
            errors[start_moving] = torch.stack(per_decision).cpu()
        finally:
            if env is not None:
                env.close()
            SimulationContext.clear_instance()

    moving, at_rest = errors[True], errors[False]
    first, braking = float(moving[0].amax()), float(at_rest[0].amax())
    # every environment is on its first episode in decision 0. The servo's own lag is not preloaded, so the first
    # decision stays above the later ones (2026-12-02, seed 0: 0.068 against 0.047 rad; at rest 0.112 rad)
    assert first < 0.75 * braking, (first, braking)
    assert first < 0.1, first
