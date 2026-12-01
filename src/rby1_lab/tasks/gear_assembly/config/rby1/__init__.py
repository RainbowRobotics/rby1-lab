# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""RB-Y1 gear assembly environments."""

import gymnasium as gym

from . import agents

##
# Register Gym environments.
##

gym.register(
    id="Rby1Lab-GearAssembly-RBY1-A",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.joint_pos_env_cfg:RBY1AGearAssemblyEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:RBY1AGearAssemblyPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)

gym.register(
    id="Rby1Lab-GearAssembly-RBY1-A-ROS-Inference",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.ros_inference_env_cfg:RBY1AGearAssemblyROSInferenceEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:RBY1AGearAssemblyPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)

gym.register(
    id="Rby1Lab-GearAssembly-RBY1-A-CoreLaw",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.joint_pos_env_cfg:RBY1AGearAssemblyCoreLawEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:RBY1AGearAssemblyPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)
