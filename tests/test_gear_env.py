# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The RB-Y1 gear assembly environment grasps the gear at reset and moves only the right arm.

Needs Isaac Sim (``uv run --extra isaacsim pytest -m integration tests/test_gear_env.py``).
"""

import math
import sys

import gymnasium as gym
import pytest
import torch

import rby1_lab.tasks  # noqa: F401

TASK = "Rby1Lab-GearAssembly-RBY1-A"
NUM_ENVS = 8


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


@pytest.fixture(scope="module")
def env(simulation_app):
    """The gear environment with long episodes and without the arm's plant randomization."""
    from isaaclab.sim import SimulationContext

    from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

    cfg = parse_env_cfg(TASK, num_envs=NUM_ENVS)
    cfg.episode_length_s = 30.0
    cfg.events.randomize_arm_friction = None
    cfg.events.randomize_arm_gains = None
    environment = gym.make(TASK, cfg=cfg).unwrapped
    environment.reset()
    yield environment
    environment.close()
    SimulationContext.clear_instance()


def _ids(robot, names):
    return robot.find_joints(names, preserve_order=True)[0]


@pytest.mark.integration
def test_reset_grasps_the_gear_between_the_pads(env):
    import isaaclab.utils.math as math_utils

    from rby1_lab.tasks.gear_assembly.mdp.events import GEAR_ASSET_NAMES

    robot = env.scene["robot"]
    grasp = env.event_manager.get_term_cfg("set_robot_to_grasp_pose").func
    assert grasp.last_position_error.max() < 1.0e-3
    assert grasp.last_rotation_error.max() < 1.0e-3
    # the pads straddle the selected gear's shaft axis along the closing direction
    gear_index = env._gear_type_manager.get_all_gear_type_indices()
    rows = torch.arange(env.num_envs, device=env.device)
    gear_pos = torch.stack([env.scene[name].data.root_link_pos_w.torch for name in GEAR_ASSET_NAMES], 1)[
        rows, gear_index
    ]
    gear_quat = torch.stack([env.scene[name].data.root_link_quat_w.torch for name in GEAR_ASSET_NAMES], 1)[
        rows, gear_index
    ]
    shaft = torch.tensor([[o, 0.0, 0.0] for o in (0.076125, 0.030375, -0.045375)], device=env.device)[gear_index]
    axis = gear_pos + math_utils.quat_apply(gear_quat, shaft)
    wrist = robot.find_bodies("link_right_arm_6")[0][0]
    closing = math_utils.quat_apply(
        robot.data.body_quat_w.torch[:, wrist],
        torch.tensor([[1.0, 0.0, 0.0]], device=env.device).expand(env.num_envs, 3),
    )
    pads = robot.find_bodies(["ee_finger_r1", "ee_finger_r2"], preserve_order=True)[0]
    along = torch.einsum("nkd,nd->nk", robot.data.body_pos_w.torch[:, pads] - axis.unsqueeze(1), closing)
    assert bool(((along[:, 0] > 0.0) & (along[:, 1] < 0.0)).all())


@pytest.mark.integration
def test_observation_sizes_match_the_ros_metadata(env):
    from rby1_lab.tasks.gear_assembly.config.rby1.ros_inference_env_cfg import (
        CRITIC_OBSERVATION_SIZE,
        POLICY_OBSERVATION_SIZE,
    )

    dims = env.observation_manager.group_obs_dim
    assert dims["policy"] == (POLICY_OBSERVATION_SIZE,)
    assert dims["critic"] == (CRITIC_OBSERVATION_SIZE,)
    assert env.action_manager.total_action_dim == 7


@pytest.mark.integration
def test_relative_action_adds_the_increment_to_the_measured_position(env):
    robot = env.scene["robot"]
    term = env.action_manager.get_term("arm_action")
    arm = _ids(robot, [f"right_arm_{i}" for i in range(7)])
    measured = robot.data.joint_pos.torch[:, arm].clone()
    actions = torch.full((env.num_envs, 7), 0.4, device=env.device)
    env.action_manager.process_action(actions)
    torch.testing.assert_close(term.processed_actions, measured + 0.025 * 0.4, atol=1e-6, rtol=0)


@pytest.mark.integration
def test_only_the_right_arm_moves_while_lifting_the_gear(env):
    robot = env.scene["robot"]
    # the asset locks torso, head, left arm and wheels: only the right arm and its fingers are joints
    assert robot.joint_names == [f"right_arm_{i}" for i in range(7)] + ["gripper_finger_r1", "gripper_finger_r2"]
    still = robot.find_bodies(["link_torso_5", "link_head_2", "link_left_arm_6"], preserve_order=True)[0]
    start = robot.data.body_link_pos_w.torch[:, still].clone()
    actions = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)
    ended = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    arm = _ids(robot, [f"right_arm_{i}" for i in range(7)])
    wrist = robot.find_bodies("link_right_arm_6")[0][0]
    lift = torch.zeros(env.num_envs, 6, 1, device=env.device)
    lift[:, 2] = 0.03 / 30.0  # 3 cm over one second
    for _ in range(30):
        # lift the gear clear of everything, by differential inverse kinematics of the wrist
        jacobian = robot.data.body_link_jacobian_w.torch[:, wrist - 1][:, :, arm]
        jjt = jacobian @ jacobian.transpose(1, 2) + 1.0e-4 * torch.eye(6, device=env.device)
        delta = (jacobian.transpose(1, 2) @ torch.linalg.solve(jjt, lift)).squeeze(-1)
        actions[:] = torch.clamp(delta / 0.025, -1.0, 1.0)
        with torch.inference_mode():
            _, _, terminated, truncated, _ = env.step(actions)
        ended |= terminated | truncated
    assert (robot.data.body_link_pos_w.torch[:, still] - start).abs().max() < 1.0e-4
    assert not bool(ended.any())


@pytest.mark.integration
def test_gear_base_placements_stay_in_their_ranges(env):
    import isaaclab.utils.math as math_utils

    from rby1_lab.tasks.gear_assembly.config.rby1.joint_pos_env_cfg import GEAR_BASE_POSITION

    base = env.scene["factory_gear_base"]
    ranges = env.event_manager.get_term_cfg("randomize_gears_and_base_pose").params["pose_range"]
    offset = (
        base.data.root_link_pos_w.torch - env.scene.env_origins - torch.tensor(GEAR_BASE_POSITION, device=env.device)
    )
    for axis, key in enumerate("xyz"):
        assert bool((offset[:, axis].abs() <= ranges[key][1] + 1.0e-5).all())
    up = torch.tensor([[0.0, 0.0, 1.0]], device=env.device).expand(env.num_envs, 3)
    tilt = torch.acos(torch.clamp(math_utils.quat_apply(base.data.root_link_quat_w.torch, up)[:, 2], -1.0, 1.0))
    assert bool((tilt <= math.sqrt(2.0) * ranges["roll"][1] + 1.0e-4).all())


@pytest.mark.integration
def test_reset_keeps_the_wrist_away_from_its_limits(env):
    robot = env.scene["robot"]
    wrist = _ids(robot, ["right_arm_6"])
    q = robot.data.joint_pos.torch[:, wrist]
    limits = robot.data.joint_pos_limits.torch[:, wrist]
    # the grasp keeps joint 6 near the middle of its range, so that the policy can turn the wrist either way
    assert bool((torch.minimum(q - limits[..., 0], limits[..., 1] - q) > 0.6).all())
