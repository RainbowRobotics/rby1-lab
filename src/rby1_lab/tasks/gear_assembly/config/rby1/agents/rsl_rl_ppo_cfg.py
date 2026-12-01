# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""RSL-RL agent of the RB-Y1 gear assembly task: Isaac Lab's gear assembly agent (LSTM actor-critic)."""

from isaaclab.utils import configclass

from isaaclab_tasks.contrib.deploy.gear_assembly.config.ur_10e.agents.rsl_rl_ppo_cfg import (
    UR10GearAssemblyRNNPPORunnerCfg,
)


@configclass
class RBY1AGearAssemblyPPORunnerCfg(UR10GearAssemblyRNNPPORunnerCfg):
    """Isaac Lab's gear assembly agent: 2x256 LSTM with a [256, 128, 64] MLP, observation normalization, PPO."""

    experiment_name = "gear_assembly_rby1_a"
