# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The impedance deploy environment drives the arm the way the robot's impedance controller does.

Needs Isaac Sim (``uv run --extra isaacsim pytest -m integration tests/test_impedance_action.py``).
"""

import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
import torch

import rby1_lab.tasks  # noqa: F401

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "deploy"))

TASK = "Rby1Lab-Deploy-Reach-RBY1-M-Impedance"
NUM_ENVS = 2
DELAY = 0.008


@pytest.fixture(scope="module", autouse=True)
def simulation_app(request):
    """Start Isaac Sim for the tests in this module."""
    pytest.importorskip("isaacsim", reason="Isaac Sim is not installed; run with '--extra isaacsim'.")
    from isaaclab.test.utils import launch_test_simulation

    capture_manager = request.config.pluginmanager.getplugin("capturemanager")
    capture_manager.suspend_global_capture(in_=True)
    argv = sys.argv
    sys.argv = argv[:1]
    try:
        launch_test_simulation()
    finally:
        sys.argv = argv
    yield
    capture_manager.resume_global_capture()


def _make_env(gravity_error=None, frictionless=False):
    """The impedance environment stepped at the physics rate, with a fixed delay and no randomization."""
    from isaaclab.utils import replace

    from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

    cfg = parse_env_cfg(TASK, num_envs=NUM_ENVS)
    cfg.decimation = 1
    cfg.actions.arm_action = replace(
        cfg.actions.arm_action,
        max_target_lead=None,
        command_delay_range=(DELAY, DELAY),
        gravity_error_scale_range=gravity_error,
        bias_torque_limits=None,
    )
    cfg.events.randomize_arm_friction = None
    cfg.events.randomize_arm_gains = None
    # start from the work posture itself: the checks below assume the travel of the commanded step, and the reset's
    # +-0.2 rad offset on every arm joint made the reference comparison pass or fail with the draw
    cfg.events.reset_robot_joints.params["position_range"] = (0.0, 0.0)
    if frictionless:
        actuators = dict(cfg.scene.robot.actuators)
        for name, actuator in actuators.items():
            if name.startswith("right_arm_impedance"):
                actuators[name] = replace(actuator, friction=0.0, dynamic_friction=0.0)
        cfg.scene.robot = replace(cfg.scene.robot, actuators=actuators)
    return gym.make(TASK, cfg=cfg)


def _close(env):
    from isaaclab.sim import SimulationContext

    if env is not None:
        env.close()
    SimulationContext.clear_instance()


@pytest.mark.integration
def test_reference_follows_the_controller_generator_and_the_arm_tracks_it():
    """The reference equals the NumPy port of the controller; with the velocity target the arm keeps up."""
    from rby1_reach_runtime.reference_model import simulate_core_reference

    env = None
    try:
        env = _make_env()
        env.reset()
        term = env.unwrapped.action_manager.get_term("arm_action")
        robot = env.unwrapped.scene["robot"]
        joint_ids = term._joint_ids
        start = term.reference[0].detach().cpu().numpy().astype(np.float64)
        action = torch.zeros(NUM_ENVS, term.action_dim, device=env.unwrapped.device)
        action[:, 0] = 1.2  # shoulder pitch 0.6 rad away: a long cruise at the velocity limit
        dt = env.unwrapped.physics_dt
        steps = 500
        references, positions = [], []
        with torch.inference_mode():
            for _ in range(steps):
                env.step(action)
                references.append(term.reference[0].cpu().numpy().copy())
                positions.append(robot.data.joint_pos.torch[0, joint_ids].cpu().numpy().copy())
        goal = term.processed_actions[0].cpu().numpy().astype(np.float64)
        references, positions = np.array(references), np.array(positions)

        command_times = np.arange(0.0, steps * dt, 1.0 / term.cfg.stream_rate)
        commands = np.repeat(goal[None], len(command_times), axis=0)
        times, model, _ = simulate_core_reference(
            commands,
            command_times,
            start,
            controller_period=term.cfg.controller_period,
            velocity_limit=term.cfg.velocity_limit,
            acceleration_limit=term.cfg.acceleration_limit,
            minimum_time=term.cfg.minimum_time,
            cutoff_frequency=None,
            delay=DELAY,
            duration=steps * dt,
        )
        sample = np.clip(np.searchsorted(times, np.arange(steps) * dt + 1e-9, side="right") - 1, 0, len(times) - 1)
        np.testing.assert_allclose(references, model[sample], atol=2e-4)
        # re-planned every 10 ms with a 0.1 s minimum time, the reference approaches its goal asymptotically
        np.testing.assert_allclose(references[-1], goal, atol=1e-4)

        # while cruising at 0.5 rad/s the arm lags its reference by friction only (without the
        # velocity target the damping would add D v / K = 0.024 rad on the shoulder)
        cruise = slice(int(0.5 / dt), int(1.0 / dt))
        lag = np.abs(references[cruise, 0] - positions[cruise, 0]).max()
        assert lag < 0.01
    finally:
        _close(env)


@pytest.mark.integration
def test_gravity_error_sags_the_arm_by_delta_g_over_k():
    """With gravity disabled the drive holds the reference; the gravity error adds a sag of delta g / K.

    Without joint friction, which would add a band of +-tau_c / K around it.
    """
    env = None
    try:
        env = _make_env(gravity_error=(0.1, 0.1), frictionless=True)
        env.reset()
        term = env.unwrapped.action_manager.get_term("arm_action")
        robot = env.unwrapped.scene["robot"]
        joint_ids = term._joint_ids
        action = torch.zeros(NUM_ENVS, term.action_dim, device=env.unwrapped.device)
        with torch.inference_mode():
            for _ in range(750):  # 3 s: reach the work pose and settle
                env.step(action)
        gravity = robot.data.gravity_compensation_forces.torch[0, joint_ids].cpu().numpy()
        assert np.abs(gravity[:2]).max() > 5.0  # PhysX reports the gravity torques with gravity disabled
        stiffness = robot.data.joint_stiffness.torch[0, joint_ids].cpu().numpy()
        sag = (term.reference[0] - robot.data.joint_pos.torch[0, joint_ids]).cpu().numpy()
        expected = -0.1 * gravity / stiffness
        for joint in (0, 1, 3):  # the joints with a gravity load
            assert sag[joint] == pytest.approx(-expected[joint], rel=0.25, abs=5e-5)
    finally:
        _close(env)
