# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@configclass
class RBY1AReachPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """PPO configuration for the RB-Y1 Model A reach task.

    Observations are normalized. The pose commands vary by about 0.1 m around an offset of 1 m from
    the base frame; without normalization the policy first learns to reach and then collapses to
    holding the work pose.
    """

    num_steps_per_env = 24
    max_iterations = 1000
    save_interval = 50
    experiment_name = "reach_rby1_a"
    run_name = ""
    actor = RslRlMLPModelCfg(
        hidden_dims=[64, 64],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
    )
    critic = RslRlMLPModelCfg(
        hidden_dims=[64, 64],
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
class RBY1MReachPPORunnerCfg(RBY1AReachPPORunnerCfg):
    """PPO configuration for the RB-Y1 Model M reach task. Logs to its own experiment directory."""

    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "reach_rby1_m"


@configclass
class RBY1MDeployReachPPORunnerCfg(RBY1AReachPPORunnerCfg):
    """PPO configuration for the controller-aligned RB-Y1 Model M reach task.

    The policy decides at 10 Hz, so the rollout is shorter in steps and the discount lower than for
    the example tasks, which keeps their horizon in seconds. The network is larger because the
    commands cover the whole workspace.
    """

    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "deploy_reach_rby1_m"
        self.num_steps_per_env = 16
        self.max_iterations = 800
        self.actor.hidden_dims = [256, 128, 64]
        self.critic.hidden_dims = [256, 128, 64]
        self.algorithm.gamma = 0.95
        # Keep exploring while the fit is refined. With the coefficient of the example tasks the
        # action noise falls below 0.02 within 500 iterations and the error stops improving.
        self.algorithm.entropy_coef = 0.005


@configclass
class RBY1MDeployImpedanceReachPPORunnerCfg(RBY1MDeployReachPPORunnerCfg):
    """PPO configuration for the RB-Y1 Model M reach task with the joint impedance controller."""

    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "deploy_reach_rby1_m_impedance"
        self.max_iterations = 1000
