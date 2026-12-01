# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""RB-Y1 right-arm reach environments."""

import gymnasium as gym

from . import agents

##
# Register Gym environments.
##

gym.register(
    id="Rby1Lab-Reach-RBY1-A",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.joint_pos_env_cfg:RBY1AReachEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:RBY1AReachPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)

gym.register(
    id="Rby1Lab-Reach-RBY1-M",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.joint_pos_env_cfg:RBY1MReachEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:RBY1MReachPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)

gym.register(
    id="Rby1Lab-Deploy-Reach-RBY1-M",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.deploy_env_cfg:RBY1MDeployReachEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:RBY1MDeployReachPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)

gym.register(
    id="Rby1Lab-Deploy-Reach-RBY1-M-Impedance",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.deploy_env_cfg:RBY1MDeployImpedanceReachEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:RBY1MDeployImpedanceReachPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)
