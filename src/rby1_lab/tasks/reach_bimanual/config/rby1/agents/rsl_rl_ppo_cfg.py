# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@configclass
class RBY1ABimanualReachPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """PPO configuration for the RB-Y1 Model A reach task.

    Observations are normalized. The pose commands vary by about 0.1 m around an offset of 1 m from
    the base frame; without normalization the policy first learns to reach and then collapses to
    holding the work pose.
    """

    num_steps_per_env = 24
    max_iterations = 1500
    save_interval = 50
    experiment_name = "reach_bimanual_rby1_a"
    run_name = ""
    actor = RslRlMLPModelCfg(
        hidden_dims=[128, 128],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
    )
    critic = RslRlMLPModelCfg(
        hidden_dims=[128, 128],
        activation="elu",
        obs_normalization=True,
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.001,
        num_learning_epochs=8,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class RBY1MBimanualReachPPORunnerCfg(RBY1ABimanualReachPPORunnerCfg):
    """PPO configuration for the RB-Y1 Model M reach task. Logs to its own experiment directory."""

    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "reach_bimanual_rby1_m"
