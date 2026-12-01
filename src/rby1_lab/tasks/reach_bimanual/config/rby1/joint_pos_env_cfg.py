# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for the RB-Y1 bimanual reach environments."""

import isaaclab.envs.mdp as mdp
from isaaclab.assets import ArticulationCfg
from isaaclab.utils import configclass, replace
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
from isaaclab_physx.physics import PhysxCfg

from isaaclab_tasks.utils import PresetCfg

from rby1_lab.assets.robots import RBY1_A_CFG, RBY1_ARM_WORK_JOINT_POS, RBY1_M_CFG

from ...reach_bimanual_env_cfg import ReachBimanualEnvCfg

LEFT_ARM_JOINT_NAMES = ["left_arm_[0-6]"]
RIGHT_ARM_JOINT_NAMES = ["right_arm_[0-6]"]
"""Joints driven by the policy. No term resets or commands the other joints, so they stay at zero."""

LEFT_EE_BODY_NAME = "link_left_arm_6"
RIGHT_EE_BODY_NAME = "link_right_arm_6"
"""End-effector links. The gripper mounts are 0.1261 m along their negative z axes."""

##
# Physics backend presets
##


@configclass
class RBY1BimanualReachPhysicsCfg(PresetCfg):
    """Physics backend presets validated for the RB-Y1 bimanual reach environments."""

    isaacsim_physx: PhysxCfg = PhysxCfg(bounce_threshold_velocity=0.2)
    newton_mjwarp: NewtonCfg = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(njmax=100, nconmax=40, cone="pyramidal", integrator="implicitfast", impratio=1),
        num_substeps=1,
        debug_mode=False,
        use_cuda_graph=True,
    )
    default: PhysxCfg = isaacsim_physx


##
# Environment configuration
##


def _fixed_base_robot_at_work_pose(robot_cfg: ArticulationCfg) -> ArticulationCfg:
    """Return a robot configuration with a fixed base whose arms start at the work pose.

    Joint position actions are offsets from the default joint positions, so starting at the work
    pose puts a zero action at the center of the command regions.
    """
    return replace(
        robot_cfg,
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=replace(robot_cfg.spawn, fix_root_link=True),
        init_state=replace(
            robot_cfg.init_state, joint_pos={**robot_cfg.init_state.joint_pos, **RBY1_ARM_WORK_JOINT_POS}
        ),
    )


@configclass
class RBY1ABimanualReachEnvCfg(ReachBimanualEnvCfg):
    """RB-Y1 Model A bimanual reach configuration: both arms track a pose with a fixed base."""

    def __post_init__(self):
        super().__post_init__()

        self.sim.physics = RBY1BimanualReachPhysicsCfg()

        self.scene.robot = _fixed_base_robot_at_work_pose(RBY1_A_CFG)

        self.set_arm_joint_names(left=LEFT_ARM_JOINT_NAMES, right=RIGHT_ARM_JOINT_NAMES)
        self.set_end_effector_body_names(left=LEFT_EE_BODY_NAME, right=RIGHT_EE_BODY_NAME)

        # override actions
        self.actions.left_arm_action = mdp.JointPositionActionCfg(
            asset_name="robot", joint_names=LEFT_ARM_JOINT_NAMES, scale=0.5, use_default_offset=True
        )
        self.actions.right_arm_action = mdp.JointPositionActionCfg(
            asset_name="robot", joint_names=RIGHT_ARM_JOINT_NAMES, scale=0.5, use_default_offset=True
        )

        # override command ranges
        # Poses are expressed in the root (``base``) frame, whose origin is on the ground. Each box
        # lies in front of its shoulder and is centered on the work pose; the two boxes are mirrored
        # about the sagittal plane. The pitch range tilts the tool axis forward from straight down.
        for command, pos_y in (
            (self.commands.left_ee_pose, (0.10, 0.35)),
            (self.commands.right_ee_pose, (-0.35, -0.10)),
        ):
            command.ranges.pos_x = (0.20, 0.35)
            command.ranges.pos_y = pos_y
            command.ranges.pos_z = (1.00, 1.25)
            command.ranges.roll = (-0.3, 0.3)
            command.ranges.pitch = (-0.8, -0.2)
            command.ranges.yaw = (-0.5, 0.5)


@configclass
class RBY1MBimanualReachEnvCfg(RBY1ABimanualReachEnvCfg):
    """RB-Y1 Model M bimanual reach configuration. Same task as Model A on the mecanum-base robot."""

    def __post_init__(self):
        super().__post_init__()

        self.scene.robot = _fixed_base_robot_at_work_pose(RBY1_M_CFG)
