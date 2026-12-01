# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for the RB-Y1 reach environment that is aligned with the real robot controller.

The policy trained here is meant to run on the robot through the rby1-sdk joint position command
stream. The environment therefore reproduces what that controller does with a streamed target and
uses the robot as it is deployed: Model M with RB grippers mounted.

The policy maps a pose command to joint position targets and observes nothing else. It observes
the command in the frame of the link the arms are mounted on, not in the root frame. The robot's
own controller moves the arm to those targets. A policy that also reacts to the measured joint
state closes a second loop around that controller: in training such policies kept the arm moving
around the target instead of bringing it to rest, and came to rest centimeters away from it.
"""

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass, replace
from isaaclab_newton.sim.schemas import MujocoRigidBodyCfg
from isaaclab_physx.sim.schemas import PhysxRigidBodyCfg

from rby1_lab.assets import RBY1_LAB_ASSETS_DIR
from rby1_lab.assets.robots import (
    RBY1_GRIPPER_TCP_OFFSET,
    RBY1_M_GRIPPER_CFG,
    RBY1_M_HIGH_PD_CFG,
    rby1_impedance_arm_actuators,
)

from ... import mdp
from .joint_pos_env_cfg import ARM_JOINT_NAMES, EE_BODY_NAME, RBY1MReachEnvCfg, _fixed_base_robot_at_work_pose

##
# Control contract shared with the deployment runtime
##

STREAM_RATE = 100.0
"""Rate at which the runtime evaluates the policy and streams joint position commands [Hz]."""

PHYSICS_DT = 1.0 / 250.0
"""Physics step [s]. The reference generator of the controller is advanced at this step."""

DECIMATION = 25
"""Physics steps per policy step in training: the policy decides at 10 Hz.

The policy output depends on the pose command only, so it is the same at any rate and the runtime
may evaluate it at :data:`STREAM_RATE`. Training decides less often because the controller limits
velocity and acceleration: exploration noise that changes every 10 ms hardly moves the arm, and its
effect on the reward cannot be told from chance.
"""

REFERENCE_VELOCITY_LIMIT = 0.5
"""Velocity limit sent with every joint position command [rad/s]."""

REFERENCE_ACCELERATION_LIMIT = 2.0
"""Acceleration limit sent with every joint position command [rad/s^2]."""

REFERENCE_MINIMUM_TIME = 0.1
"""Minimum time sent with every joint position command [s].

The controller plans each motion to take at least this long. It keeps the last millimeters of an
approach smooth; motions longer than about 0.01 rad are bound by the velocity and acceleration
limits only.
"""

REFERENCE_CUTOFF_FREQUENCY = 5.0
"""Robot parameter ``joint_position_command.cutoff_frequency`` [Hz]."""

SOFT_JOINT_POS_LIMIT_FACTOR = 0.95
"""Fraction of each joint range, about its midpoint, that commands may use."""

ACTION_SCALE = 0.5
"""Offset of a joint position target from the work pose for a unit action [rad]."""

MAX_TARGET_LEAD = 0.1
"""Largest distance between a streamed joint position target and the measured position [rad].

Above ``REFERENCE_VELOCITY_LIMIT**2 / (2 * REFERENCE_ACCELERATION_LIMIT)`` = 0.0625 rad the
controller moves at its velocity limit regardless of the distance, so this limit does not slow the
arm. It bounds how far a joint travels if the runtime stops updating its target.
"""

COMMAND_RESAMPLING_TIME = 8.0
"""Time a pose command is held [s]. Long enough to cross the workspace at the velocity limit."""

POLICY_FRAME_BODY_NAME = "link_torso_5"
"""Link in whose frame the policy observes the pose command: the one the arms are mounted on.

Pose commands are given in the root (``base``) frame, as in every reach task. For given arm joint
positions the wrist pose relative to this link is the same for any torso posture and for both robot
models, whose root frames differ in height.
"""

REACH_BANK_PATH = RBY1_LAB_ASSETS_DIR / "robots" / "rby1" / "workspace" / "reach_bank_m_right.npz"
"""Reachable, self-collision-free poses of the gripper's tool centre point (gripper included in the collision check).
Built by ``tools/workspace/build_reach_bank.py --tool fingertip``."""

##
# Environment configuration
##


@configclass
class RBY1MDeployReachEnvCfg(RBY1MReachEnvCfg):
    """RB-Y1 Model M reach configuration aligned with the robot's joint position controller.

    Differences from :class:`RBY1MReachEnvCfg`:

    * The robot carries RB grippers and uses the stiff position-servo arm gains.
    * Gravity is disabled on the robot, because the controller always adds gravity compensation.
    * Actions pass through the controller's reference generator (velocity- and acceleration-limited
      trajectory followed by a low-pass filter).
    * Commands are drawn from a bank of reachable poses that covers the arm's workspace.
    * The policy observes the pose command only, in the frame of the last torso link, and decides
      at 10 Hz.
    * Rewards for the last centimeters and degrees of the approach and a penalty for joints near
      their limits are added. The penalty on the action magnitude is removed.
    * Joint friction, servo gains, gripper mass and the reference filter are randomized.
    """

    def __post_init__(self):
        super().__post_init__()

        self.decimation = DECIMATION
        self.sim.dt = PHYSICS_DT
        self.sim.render_interval = 5
        self.episode_length_s = 3 * COMMAND_RESAMPLING_TIME

        # robot as deployed: grippers mounted, position-servo gains, gravity compensated by the controller
        robot = _fixed_base_robot_at_work_pose(
            replace(
                RBY1_M_GRIPPER_CFG,
                actuators=RBY1_M_HIGH_PD_CFG.actuators,
                soft_joint_pos_limit_factor=SOFT_JOINT_POS_LIMIT_FACTOR,
            )
        )
        robot.spawn.rigid_props = [
            PhysxRigidBodyCfg(disable_gravity=True, max_depenetration_velocity=5.0),
            MujocoRigidBodyCfg(gravcomp=1.0),
        ]
        self.scene.robot = robot

        # joint position targets relative to the work pose, sent through the controller's reference generator
        self.actions.arm_action = mdp.ReferenceJointPositionActionCfg(
            asset_name="robot",
            joint_names=ARM_JOINT_NAMES,
            scale=ACTION_SCALE,
            use_default_offset=True,
            velocity_limit=REFERENCE_VELOCITY_LIMIT,
            acceleration_limit=REFERENCE_ACCELERATION_LIMIT,
            minimum_time=REFERENCE_MINIMUM_TIME,
            cutoff_frequency=REFERENCE_CUTOFF_FREQUENCY,
            cutoff_frequency_scale_range=(0.8, 1.25),
            max_target_lead=MAX_TARGET_LEAD,
        )

        # commands cover the reachable workspace instead of a box; the commanded point is the gripper's tool
        # centre point (midpoint of the closed fingertips), 0.26 m beyond the wrist link along the tool axis
        self.commands.ee_pose = mdp.PoseBankCommandCfg(
            asset_name="robot",
            body_name=EE_BODY_NAME,
            body_offset=RBY1_GRIPPER_TCP_OFFSET,
            bank_path=str(REACH_BANK_PATH),
            resampling_time_range=(COMMAND_RESAMPLING_TIME, COMMAND_RESAMPLING_TIME),
            debug_vis=True,
            position_success_threshold=0.05,
            orientation_success_threshold=0.2,
        )

        # the policy observes the pose command only, in the frame of the link the arm is mounted on
        self.observations.policy.pose_command = ObsTerm(
            func=mdp.pose_command_in_body_frame,
            params={"command_name": "ee_pose", "asset_cfg": SceneEntityCfg("robot", body_names=POLICY_FRAME_BODY_NAME)},
        )
        self.observations.policy.joint_pos = None
        self.observations.policy.joint_vel = None
        self.observations.policy.actions = None

        # Actions are offsets from the work pose, and the bank holds poses far from it. A penalty on
        # the action magnitude would trade tracking error for staying near the work pose.
        self.rewards.action_magnitude = None
        # The rewards of the base task are nearly flat within a few centimeters and degrees of the
        # target, which leaves a steady error of that size. Kernels of decreasing width reward the
        # whole approach down to the last millimeters and degrees. The weights are balanced so that
        # near the target one centimeter is worth about three degrees; with the weights of the base
        # task the policy fits the position and leaves the orientation tens of degrees off.
        # Position terms measure the commanded point (the tool centre point), not the wrist link's origin.
        self.rewards.end_effector_position_tracking = RewTerm(
            func=mdp.point_position_command_error, weight=-1.0, params={"command_name": "ee_pose"}
        )
        self.rewards.end_effector_position_tracking_fine_grained = RewTerm(
            func=mdp.point_position_command_error_tanh, weight=0.6, params={"std": 0.1, "command_name": "ee_pose"}
        )
        self.rewards.end_effector_position_tracking_precise = RewTerm(
            func=mdp.point_position_command_error_tanh, weight=0.6, params={"std": 0.02, "command_name": "ee_pose"}
        )
        self.rewards.end_effector_orientation_tracking.weight = -0.5
        self.rewards.end_effector_orientation_tracking_fine_grained = RewTerm(
            func=mdp.orientation_command_error_tanh,
            weight=0.4,
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=EE_BODY_NAME),
                "std": 0.2,
                "command_name": "ee_pose",
            },
        )
        self.rewards.end_effector_orientation_tracking_precise = RewTerm(
            func=mdp.orientation_command_error_tanh,
            weight=0.3,
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=EE_BODY_NAME),
                "std": 0.05,
                "command_name": "ee_pose",
            },
        )
        # Use the arm's redundancy to stay clear of the joint limits. A target beyond a limit is
        # clipped, which leaves the wrist short of a pose that other joints could reach.
        self.rewards.joint_limit_proximity = RewTerm(
            func=mdp.joint_limit_proximity_l2, weight=-5.0, params={"action_name": "arm_action", "margin": 0.05}
        )

        # the curriculum of the base task counts policy steps; keep its timing relative to training length
        self.curriculum.action_rate.params["num_steps"] = 3000
        self.curriculum.joint_vel.params["num_steps"] = 3000

        # domain randomization
        # ranges follow the identification on the robot (rby1_sysid, 2026-10-15): Coulomb friction scatters
        # +-10 % between the joints of one robot and about +-30 % between motors of one type (vendor
        # per-motor data); the servo stiffness was identified within +-5 % on both arms, while the
        # simulator's damping is a fit to the step overshoot and the real servo has none, so it stays wide
        self.events.randomize_arm_friction = EventTerm(
            func=mdp.randomize_joint_parameters,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=ARM_JOINT_NAMES),
                "friction_distribution_params": (0.7, 1.3),
                "operation": "scale",
            },
        )
        self.events.randomize_arm_gains = EventTerm(
            func=mdp.randomize_actuator_gains,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=ARM_JOINT_NAMES),
                "stiffness_distribution_params": (0.9, 1.1),
                "damping_distribution_params": (0.7, 1.3),
                "operation": "scale",
            },
        )
        self.events.randomize_gripper_mass = EventTerm(
            func=mdp.randomize_rigid_body_mass,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=["ee_right", "ee_finger_r[12]"]),
                "mass_distribution_params": (0.8, 1.2),
                "operation": "scale",
            },
        )


##
# Joint impedance controller
##

IMPEDANCE_COMMAND_STIFFNESS = (900.0, 900.0, 900.0, 500.0, 500.0, 500.0, 1000.0)
"""Joint stiffness the runtime sends with every impedance command [N*m/rad].

The robot realizes 1.3-1.45x this stiffness (1.06x on the wrist roll), as the published controller
law does too; the simulated drive uses the realized values (``rby1_impedance_arm_actuators``).
"""

IMPEDANCE_DAMPING_RATIO = 1.0
"""Damping ratio the runtime sends with every impedance command [-]. The only value identified."""

IMPEDANCE_TORQUE_LIMIT = (70.0, 70.0, 70.0, 40.0, 15.0, 15.0, 20.0)
"""Torque limit the runtime sends with every impedance command [N*m].

Shoulder and elbow keep the URDF effort limits (70, 40) of the rby1-sdk release the robots are assumed to run
(300a585, not read from the robots); the measured-mass URDF of this repository (rby1-sdk dev 1ac54c7, since
2026-11-27) rates these gears at 110 and 54 N*m momentary. The URDF wrist limits (10, 8) are not the
drives' saturation and are too low for the impedance law. In the old core units of the arm_6 torque constant, which
report twice the real torque (``rby1.py``), the roll drive delivered at least 44 N*m on steps (21.8 N*m real; its
4 A current limit gives 33.1 N*m), the roll's Coulomb friction alone is 4 N*m, and a replay of the trained
trajectory through the vendor controller held the roll at 8 N*m (2026-10-15). 15 and 20 N*m leave room for the motion.
"""

IMPEDANCE_COMMAND_DELAY_RANGE = (0.004, 0.014)
"""Range of the delay between sending a command and the controller acting on it [s].

Identified 9-10 ms from command to torque in impedance mode and 12 ms from command to generated
reference in position mode (2026-10-15).
"""

IMPEDANCE_BIAS_TORQUE = (3.33, 3.33, 3.33, 2.18, 1.63, 1.63, 4.03)
"""Bound of the per-episode constant torque on the impedance arm [N*m]: the joints' identified Coulomb
friction, so the steady-state errors spread over the robot's friction band (0.15-0.3 deg)."""

GRAVITY_ERROR_SCALE_RANGE = (0.0, 0.15)
"""Range of the gravity-model error [-]: the robot's static torques are 8-13 % above its model's."""


@configclass
class RBY1MDeployImpedanceReachEnvCfg(RBY1MDeployReachEnvCfg):
    """RB-Y1 Model M reach configuration aligned with the robot's joint impedance controller.

    Differences from :class:`RBY1MDeployReachEnvCfg`:

    * The right arm runs the joint impedance controller: its drive is the impedance law the robot
      realizes for the stiffness :data:`IMPEDANCE_COMMAND_STIFFNESS`, driven by the reference
      position and velocity. Torso, head and left arm keep the position servo, as on the robot.
    * Actions pass through the controller's exact trapezoidal generator, re-planned by every
      streamed command after a random delay, without the low-pass filter of position mode.
    * A gravity-model error ``-delta * g(q)`` and a constant torque within the joints' Coulomb
      friction are added on the right arm, both drawn per episode.
    * Friction and damping are randomized more widely: the impedance response is far more
      sensitive to them than the stiff position servo.
    """

    def __post_init__(self):
        super().__post_init__()

        actuators = {name: cfg for name, cfg in RBY1_M_HIGH_PD_CFG.actuators.items() if not name.startswith("arm_")}
        actuators.update(rby1_impedance_arm_actuators("right"))
        self.scene.robot = replace(self.scene.robot, actuators=actuators)

        action = self.actions.arm_action
        self.actions.arm_action = replace(
            action,
            controller="impedance",
            generator="exact",
            cutoff_frequency=None,
            cutoff_frequency_scale_range=None,
            stream_rate=STREAM_RATE,
            command_delay_range=IMPEDANCE_COMMAND_DELAY_RANGE,
            gravity_error_scale_range=GRAVITY_ERROR_SCALE_RANGE,
            bias_torque_limits=IMPEDANCE_BIAS_TORQUE,
            command_stiffness=IMPEDANCE_COMMAND_STIFFNESS,
            command_damping_ratio=IMPEDANCE_DAMPING_RATIO,
            command_torque_limit=IMPEDANCE_TORQUE_LIMIT,
        )

        # the drive gains are the controller's law (stiffness within the 1.27-1.45 scatter of the
        # realized ratio); friction and damping are the uncertain plant
        self.events.randomize_arm_friction.params["friction_distribution_params"] = (0.6, 1.6)
        self.events.randomize_arm_gains.params["stiffness_distribution_params"] = (0.93, 1.07)
        self.events.randomize_arm_gains.params["damping_distribution_params"] = (0.6, 1.4)
