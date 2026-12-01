# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Smoke tests that step every project environment in Isaac Sim.

These tests start Isaac Sim once for the module and need the ``isaacsim`` extra:

.. code-block:: bash

    uv run --extra isaacsim pytest -m integration
"""

import sys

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
            # the last command of a decision is sent 0.092 s into it (the first 250 Hz step past 0.09 s); the command
            # time is one step past the end of that decision
            env.step(actions)
            last = command.time - 2.0 * step_dt + 0.092
            torch.testing.assert_close(
                base.processed_actions, motion.sample(motion.base_vel_b, last), atol=1e-5, rtol=0
            )
            # a correction is reached over the decision, from the one streamed before it
            actions[:, -3:] = 0.2
            env.step(actions)
            last = command.time - 2.0 * step_dt + 0.092
            expected = motion.sample(motion.base_vel_b, last) + 0.92 * 0.2 * scale
            torch.testing.assert_close(base.processed_actions, expected, atol=1e-5, rtol=0)
            actions[:, -3:] = -0.2
            env.step(actions)
            last = command.time - 2.0 * step_dt + 0.092
            expected = motion.sample(motion.base_vel_b, last) + (0.2 + 0.92 * (-0.2 - 0.2)) * scale
            torch.testing.assert_close(base.processed_actions, expected, atol=1e-5, rtol=0)
    finally:
        if env is not None:
            env.close()
        SimulationContext.clear_instance()
