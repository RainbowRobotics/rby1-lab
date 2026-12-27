# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@configclass
class RBY1MDancePPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """PPO configuration for the RB-Y1 Model M dance task.

    The actions are corrections around the reference motion, so the initial noise is small: a zero
    action already replays the reference. Observations are normalized (required, see the reach tasks).
    The critic sees the measured joint state in addition to the policy observation.
    """

    num_steps_per_env = 24
    max_iterations = 3000
    save_interval = 100
    experiment_name = "dance_rby1_m"
    run_name = ""
    actor = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.3),
    )
    critic = RslRlMLPModelCfg(hidden_dims=[512, 256, 128], activation="elu", obs_normalization=True)
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.002,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=5.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class RBY1MV13DancePPORunnerCfg(RBY1MDancePPORunnerCfg):
    """:class:`RBY1MDancePPORunnerCfg` for the Model M v1.3 dance task: the same training, logged apart so that the
    runs of the two hardware versions are not mixed up."""

    experiment_name = "dance_rby1_m_v1.3"
