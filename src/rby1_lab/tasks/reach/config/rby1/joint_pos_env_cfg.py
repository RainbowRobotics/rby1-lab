# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for the RB-Y1 right-arm reach environments."""

import isaaclab.envs.mdp as mdp
from isaaclab.assets import ArticulationCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass, replace
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
from isaaclab_physx.physics import PhysxCfg

from isaaclab_tasks.core.reach.reach_env_cfg import ReachEnvCfg, RewardsCfg, TerminationsCfg
from isaaclab_tasks.utils import PresetCfg

from rby1_lab.assets.robots import RBY1_A_CFG, RBY1_ARM_WORK_JOINT_POS, RBY1_M_CFG

ARM_JOINT_NAMES = ["right_arm_[0-6]"]
"""Joints driven by the policy. No term resets or commands the other joints, so they stay at zero."""

EE_BODY_NAME = "link_right_arm_6"
"""End-effector link. The gripper mount is 0.1261 m along its negative z axis."""

##
# Physics backend presets
##


@configclass
class RBY1ReachPhysicsCfg(PresetCfg):
    """Physics backend presets validated for the RB-Y1 reach environments."""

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
    pose puts a zero action at the center of the command region.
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
class RBY1ReachRewardsCfg(RewardsCfg):
    """Continuous pose-tracking rewards without a terminal success bonus."""

    end_effector_position_tracking_fine_grained = RewTerm(
        func=mdp.position_command_error_tanh,
        weight=0.1,
        params={"asset_cfg": SceneEntityCfg("robot", body_names=EE_BODY_NAME), "std": 0.1, "command_name": "ee_pose"},
    )
    success: RewTerm | None = None


@configclass
class RBY1AReachEnvCfg(ReachEnvCfg):
    """RB-Y1 Model A reach configuration: the right arm tracks a pose with a fixed base."""

    rewards: RBY1ReachRewardsCfg = RBY1ReachRewardsCfg()
    # Report success while continuing to track poses until timeout.
    terminations: TerminationsCfg = replace(TerminationsCfg(), success=None)

    def __post_init__(self):
        super().__post_init__()

        # 50 Hz policy on 200 Hz physics
        self.decimation = 4
        self.sim.dt = 1 / 200
        self.sim.render_interval = self.decimation
        self.sim.physics = RBY1ReachPhysicsCfg()

        # the robot stands on the ground with a fixed base instead of sitting on a table
        self.scene.robot = _fixed_base_robot_at_work_pose(RBY1_A_CFG)
        self.scene.table = None
        self.scene.ground.init_state.pos = (0.0, 0.0, 0.0)

        # only the right arm is observed, actuated and reset
        self.observations.policy.joint_pos.params["asset_cfg"] = SceneEntityCfg("robot", joint_names=ARM_JOINT_NAMES)
        self.observations.policy.joint_vel.params["asset_cfg"] = SceneEntityCfg("robot", joint_names=ARM_JOINT_NAMES)
        self.events.reset_robot_joints = EventTerm(
            func=mdp.reset_joints_by_offset,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=ARM_JOINT_NAMES),
                "position_range": (-0.2, 0.2),
                "velocity_range": (0.0, 0.0),
            },
        )
        self.actions.arm_action = mdp.JointPositionActionCfg(
            asset_name="robot", joint_names=ARM_JOINT_NAMES, scale=0.5, use_default_offset=True
        )

        # override rewards
        self.rewards.end_effector_position_tracking.params["asset_cfg"].body_names = [EE_BODY_NAME]
        self.rewards.end_effector_orientation_tracking.params["asset_cfg"].body_names = [EE_BODY_NAME]
        self.rewards.joint_vel.params["asset_cfg"].joint_names = ARM_JOINT_NAMES

        # override command generator body and ranges
        # Poses are expressed in the root (``base``) frame, whose origin is on the ground. The box
        # lies in front of the right shoulder and is centered on the work pose. At zero roll and
        # pitch the tool axis points straight down; the pitch range tilts it forward, which keeps
        # the wrist away from its limits. Every pose in these ranges has an IK solution with the
        # torso at the ready pose; with the torso at zero, as it is here, the wrist is 3.5 mm higher.
        self.commands.ee_pose.body_name = EE_BODY_NAME
        self.commands.ee_pose.ranges.pos_x = (0.20, 0.35)
        self.commands.ee_pose.ranges.pos_y = (-0.35, -0.10)
        self.commands.ee_pose.ranges.pos_z = (1.00, 1.25)
        self.commands.ee_pose.ranges.roll = (-0.3, 0.3)
        self.commands.ee_pose.ranges.pitch = (-0.8, -0.2)
        self.commands.ee_pose.ranges.yaw = (-0.5, 0.5)


@configclass
class RBY1MReachEnvCfg(RBY1AReachEnvCfg):
    """RB-Y1 Model M reach configuration. Same task as Model A on the mecanum-base robot."""

    def __post_init__(self):
        super().__post_init__()

        self.scene.robot = _fixed_base_robot_at_work_pose(RBY1_M_CFG)
