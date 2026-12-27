# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""RB-Y1 dance environments: whole-body motion tracking with a moving base."""

import gymnasium as gym

from . import agents

##
# Register Gym environments.
##

gym.register(
    id="Rby1Lab-Dance-RBY1-M",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.dance_env_cfg:RBY1MDanceEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:RBY1MDancePPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)

# "v1.3" is part of the name: gymnasium reads a trailing "-v<int>" as its own version, which "-v1.3" is not
gym.register(
    id="Rby1Lab-Dance-RBY1-M-v1.3",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.dance_env_cfg:RBY1MV13DanceEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:RBY1MV13DancePPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)
