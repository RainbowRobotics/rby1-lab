# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the project's task registrations."""

import gymnasium as gym
import pytest

from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

import rby1_lab.tasks  # noqa: F401

EXPECTED_TASKS = {
    "Rby1Lab-Dance-RBY1-M": "rby1_lab.tasks.dance.config.rby1.dance_env_cfg:RBY1MDanceEnvCfg",
    "Rby1Lab-Dance-RBY1-M-v1.3": "rby1_lab.tasks.dance.config.rby1.dance_env_cfg:RBY1MV13DanceEnvCfg",
    "Rby1Lab-Reach-RBY1-A": "rby1_lab.tasks.reach.config.rby1.joint_pos_env_cfg:RBY1AReachEnvCfg",
    "Rby1Lab-Reach-RBY1-M": "rby1_lab.tasks.reach.config.rby1.joint_pos_env_cfg:RBY1MReachEnvCfg",
    "Rby1Lab-Deploy-Reach-RBY1-M": "rby1_lab.tasks.reach.config.rby1.deploy_env_cfg:RBY1MDeployReachEnvCfg",
    "Rby1Lab-Deploy-Reach-RBY1-M-Impedance": (
        "rby1_lab.tasks.reach.config.rby1.deploy_env_cfg:RBY1MDeployImpedanceReachEnvCfg"
    ),
    "Rby1Lab-Reach-RBY1-A-Bi": "rby1_lab.tasks.reach_bimanual.config.rby1.joint_pos_env_cfg:RBY1ABimanualReachEnvCfg",
    "Rby1Lab-Reach-RBY1-M-Bi": "rby1_lab.tasks.reach_bimanual.config.rby1.joint_pos_env_cfg:RBY1MBimanualReachEnvCfg",
    "Rby1Lab-GearAssembly-RBY1-A": "rby1_lab.tasks.gear_assembly.config.rby1.joint_pos_env_cfg:RBY1AGearAssemblyEnvCfg",
    "Rby1Lab-GearAssembly-RBY1-A-CoreLaw": (
        "rby1_lab.tasks.gear_assembly.config.rby1.joint_pos_env_cfg:RBY1AGearAssemblyCoreLawEnvCfg"
    ),
    "Rby1Lab-GearAssembly-RBY1-A-ROS-Inference": (
        "rby1_lab.tasks.gear_assembly.config.rby1.ros_inference_env_cfg:RBY1AGearAssemblyROSInferenceEnvCfg"
    ),
}


@pytest.mark.unit
@pytest.mark.parametrize("task_id", EXPECTED_TASKS)
def test_task_registration(task_id):
    """Every project task exposes the expected environment and a default agent."""
    spec = gym.spec(task_id)
    assert spec.entry_point == "isaaclab.envs:ManagerBasedRLEnv"
    assert spec.kwargs["env_cfg_entry_point"] == EXPECTED_TASKS[task_id]
    assert spec.kwargs["default_agent"] == "rsl_rl"


@pytest.mark.unit
def test_no_unexpected_project_tasks():
    """The project registers exactly the documented tasks."""
    registered = {task_id for task_id in gym.registry if task_id.startswith("Rby1Lab-")}
    assert registered == set(EXPECTED_TASKS)


@pytest.mark.unit
@pytest.mark.parametrize("task_id", EXPECTED_TASKS)
@pytest.mark.parametrize("entry_point", ["env_cfg_entry_point", "rsl_rl_cfg_entry_point"])
def test_task_configs_load(task_id, entry_point):
    """Environment and agent configurations can be constructed without a simulator."""
    assert load_cfg_from_registry(task_id, entry_point) is not None
