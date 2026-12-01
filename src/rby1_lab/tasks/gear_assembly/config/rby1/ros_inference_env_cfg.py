# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""RB-Y1 gear assembly with the metadata Isaac ROS's gear insertion inference reads from ``params/env.yaml``.

Isaac Manipulator's ``inference_node`` loads the training run's ``env.yaml`` and exposes these keys as parameters;
its observation encoder and action decoder fetch them to order the observation and scale the action. The keys and
their derivation follow Isaac Lab's ``UR10e2F140GearAssemblyROSInferenceEnvCfg``.
"""

import math

from isaaclab.utils import configclass

from .joint_pos_env_cfg import (
    ARM_JOINT_NAMES,
    ARM_WORK_POSE,
    FINGER_JOINT_NAMES,
    GEAR_BASE_POSITION,
    GEAR_BASE_YAW,
    RBY1AGearAssemblyEnvCfg,
)

POLICY_OBSERVATION_SIZE = 2 * len(ARM_JOINT_NAMES) + 3 + 4
"""Arm joint positions and velocities, shaft position and orientation (Isaac ROS ``obs_order``)."""

CRITIC_OBSERVATION_SIZE = 2 * (len(ARM_JOINT_NAMES) + len(FINGER_JOINT_NAMES)) + 3 + 4 + 3 + 4
"""Arm and finger joint positions and velocities, shaft pose and gear pose."""


@configclass
class RBY1AGearAssemblyROSInferenceEnvCfg(RBY1AGearAssemblyEnvCfg):
    """The training configuration plus the variables Isaac ROS's inference nodes read."""

    def __post_init__(self):
        super().__post_init__()
        self.obs_order = ["arm_dof_pos", "arm_dof_vel", "shaft_pos", "shaft_quat"]
        self.policy_action_space = "joint"
        self.arm_joint_names = list(self.observations.policy.joint_pos.params["asset_cfg"].joint_names)
        self.num_arm_joints = len(self.arm_joint_names)
        self.action_space = self.num_arm_joints
        self.state_space = CRITIC_OBSERVATION_SIZE
        self.observation_space = POLICY_OBSERVATION_SIZE
        self.joint_action_scale = self.actions.arm_action.scale
        self.action_scale_joint_space = [self.joint_action_scale] * self.action_space
        self.initial_joint_pos = list(ARM_WORK_POSE)

        # the gear base placement in the robot base frame, which the shaft observation is relative to
        pose_range = self.events.randomize_gears_and_base_pose.params["pose_range"]
        self.fixed_asset_init_pos_center = list(GEAR_BASE_POSITION)
        self.fixed_asset_init_pos_range = [pose_range["x"][1], pose_range["y"][1], pose_range["z"][1]]
        self.fixed_asset_init_orn_deg = [0.0, 0.0, math.degrees(GEAR_BASE_YAW)]
        self.fixed_asset_init_orn_deg_range = [
            math.degrees(pose_range["roll"][1]),
            math.degrees(pose_range["pitch"][1]),
            math.degrees(pose_range["yaw"][1]),
        ]
        noise = self.observations.policy.gear_shaft_pos.noise.noise_cfg.n_max
        self.fixed_asset_pos_obs_noise_level = [noise, noise, noise]
