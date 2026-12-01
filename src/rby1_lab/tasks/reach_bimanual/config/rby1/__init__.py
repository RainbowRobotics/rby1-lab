# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""RB-Y1 bimanual reach environments."""

import gymnasium as gym

from . import agents

##
# Register Gym environments.
##

gym.register(
    id="Rby1Lab-Reach-RBY1-A-Bi",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.joint_pos_env_cfg:RBY1ABimanualReachEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:RBY1ABimanualReachPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)

gym.register(
    id="Rby1Lab-Reach-RBY1-M-Bi",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.joint_pos_env_cfg:RBY1MBimanualReachEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:RBY1MBimanualReachPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)
