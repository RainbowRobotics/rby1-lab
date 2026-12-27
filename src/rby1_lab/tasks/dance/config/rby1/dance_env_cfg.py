# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration of the RB-Y1 dance environment: track a reference motion with the upper body and the base.

The robot is Model M with RB grippers on the planar-base asset (:obj:`~rby1_lab.assets.robots.RBY1_M_PLANAR_DANCE_CFG`):
the base moves on driven x, y and yaw joints that take the SE(2) velocity the robot's mobility command
takes. The 22 upper-body joints are commanded through the controller's reference generator, as in the
deployment Reach task, with targets that are corrections of the reference motion.

Following the lesson of the deployment Reach task, the policy does not observe the measured joint state
of the upper body: the robot's controller tracks the joint targets, and a policy that reacts to the
measured state closes a second loop around it. It observes where it is in the motion, the reference
ahead, and the base pose error and velocity (on the robot: the wheel odometry), which nothing else
corrects. The critic also sees the joint state.

:class:`RBY1MV13DanceEnvCfg` is the same task on Model M v1.3 (``Rby1Lab-Dance-RBY1-M-v1.3``): the v1.3 asset and
drive tables, the v1.3 URDF's capsules with the hand capsules of the registry, and motions retargeted for v1.3. The
control contract below is the same for both versions: their URDFs command the same joints at the same speeds.
"""

import math

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass, replace
from isaaclab.utils.noise import UniformNoiseCfg as Unoise
from isaaclab_physx.physics import PhysxCfg
from isaaclab_physx.sim.schemas import PhysxRigidBodyCfg

from rby1_lab.assets import RBY1_LAB_ASSETS_DIR, rby1_models
from rby1_lab.assets.rby1_drive_data import ACCELERATION_LIMIT, VELOCITY_LIMIT
from rby1_lab.assets.robots import RBY1_M_PLANAR_DANCE_CFG, RBY1_M_V13_PLANAR_DANCE_CFG

from ... import mdp

##
# Control contract shared with the deployment runtime
##

MOTION_FILE = RBY1_LAB_ASSETS_DIR / "motions" / "test_groove_stance.npz"
"""Default reference motion: a synthetic test motion around the dance stance (``tools/dance/make_test_motion.py``),
kept as the default until the v16 reference motion (owner decision). Choreographies are trained with
``env.commands.motion.motion_file=<npz>``, e.g. ``upload_63-77_crisp_v6.npz`` in the same motions folder; evaluation
and export take the run's motion. At start the joint action compares the motion with its command limits
(``reference_check``): this file asks torso_2 for 23.6 rad/s^2 against the commanded 20. It stays as it is (owner
decision: not regenerated; tests and the test_groove_stance playback bundle use it); its generator now keeps to the
limits."""

M_V13_MOTION_FILE = RBY1_LAB_ASSETS_DIR / "motions" / "test_groove_stance_m_v1.3.npz"
"""Default reference motion of the Model M v1.3 task: the synthetic test motion of :data:`MOTION_FILE` written for the
v1.3 URDF (``make_test_motion.py --urdf``, generator revision 2), whose ``*_arm_5`` swing stops at the v1.3 range."""

JOINT_NAMES = ["torso_[0-5]", "right_arm_[0-6]", "left_arm_[0-6]", "head_[0-1]"]
"""Upper-body joints commanded through the joint position stream (articulation order).

One pattern per component: the runtime sends each as its own joint command, and the controller synchronizes
only the joints of one command (real Model A playback, 2026-11-04: reported reference within 0.08 deg RMS of
the per-component model, 0.64 deg with all joints synchronized)."""

KEYPOINT_BODIES = [
    "link_torso_5",
    "link_right_arm_3",
    "link_right_arm_6",
    "link_left_arm_3",
    "link_left_arm_6",
    "link_head_1",
]
"""Bodies whose positions in the base frame are tracked."""

STREAM_RATE = 100.0
PHYSICS_DT = 1.0 / 250.0
DECIMATION = 25
"""The policy decides at 10 Hz, like the deployment Reach task; the runtime streams at 100 Hz."""
ZMP_WINDOW_STEPS = 12
"""Physics steps (48 ms) of the moving average the balance penalty takes of the support reaction."""

REFERENCE_OFFSETS = (0.0, 0.1, 0.2, 0.5)
"""Times ahead at which the policy observes the reference [s]."""

URDF_VELOCITY_LIMIT = {
    "torso_[0-2]": 2.0944,
    "torso_[3-5]": 3.1416,
    ".*_arm_[0-3]": 3.1416,
    ".*_arm_[4-5]": 6.2832,
    ".*_arm_6": 2.0944,
    "head_[0-1]": 3.14,
}
"""URDF velocity limits [rad/s]. The runtime stops a dance above 1.15 times these."""

# VELOCITY_LIMIT and ACCELERATION_LIMIT, the limits sent with every joint command, are imported from
# rby1_lab.assets.rby1_drive_data, where tools without Isaac Lab can read them.

MINIMUM_TIME = 0.05
"""Minimum time sent with every joint command [s]."""

CUTOFF_FREQUENCY = 10.0
"""Robot parameter ``joint_position_command.cutoff_frequency`` during a dance [Hz]."""

MAX_TARGET_LEAD = 0.5
"""Largest distance between a streamed target and the measured position [rad]; dance motions lead by more than reach."""

COMMAND_DELAY_RANGE = (0.0, 0.019)
"""Delay between sending a command and the controller acting on it [s]. Wider than the Reach task's estimate
(``IMPEDANCE_COMMAND_DELAY_RANGE``) so the policy does not lean on one delay (the stream model needs it under two
stream periods)."""

JOINT_ACTION_SCALE = 0.25
"""Correction of a joint target for a unit action [rad]."""

BASE_ACTION_SCALE = (0.3, 0.3, 0.5)
"""Correction of the SE(2) velocity for a unit action [m/s, m/s, rad/s]."""

BASE_VELOCITY_LIMIT = (1.5, 1.5, 6.0)
"""Velocity limit of the SE(2) command [m/s, m/s, rad/s]. To be confirmed on the robot."""

BASE_ACCELERATION_LIMIT = (4.0, 4.0, 12.0)
"""Acceleration limit sent with every SE(2) command [m/s^2, m/s^2, rad/s^2]. To be confirmed on the robot."""

WHEEL_SPEED_LIMIT = 180.0 * 2.0 * math.pi / 60.0
"""Wheel speed limit [rad/s]: 180 rpm. The SE(2) command is scaled as a whole to keep every mecanum wheel below it."""

SUPPORT_POLYGON = ((0.243, -0.245), (0.243, 0.245), (-0.247, 0.0))
"""Support polygon of Model M in the base frame [m], counterclockwise: the two front wheel contacts and the
middle of the rear axle (wheel axles at x 0.243 / -0.247, y +-0.245). The rear wheels count as one support
at the axle center, which leaves out the rear corners of the wheel contact rectangle."""

TIPPING_MAX_SHORTFALL = 0.10
"""Shortfall of the support margin at which the balance reward reaches zero [m]."""

SELF_COLLISION_THRESHOLD = 0.04
"""Capsule distance [m] below which the self-collision penalty starts: the clearance the retargeted motions keep, so
the policy is penalized only for taking the arms closer than the reference does."""

SELF_COLLISION_TERMINATION = 0.02
"""Capsule distance [m] that ends an episode: the runtime's stop line (``DanceSafetyConfig.min_link_distance``)."""


##
# Scene
##


@configclass
class DanceSceneCfg(InteractiveSceneCfg):
    """The robot alone. The planar base needs no ground: its wheels are locked and have no colliders."""

    robot: ArticulationCfg = replace(
        RBY1_M_PLANAR_DANCE_CFG,
        prim_path="{ENV_REGEX_NS}/Robot",
        soft_joint_pos_limit_factor=0.95,
        spawn=replace(
            RBY1_M_PLANAR_DANCE_CFG.spawn,
            # the controller compensates gravity; see the deployment Reach task
            rigid_props=[PhysxRigidBodyCfg(disable_gravity=True, max_depenetration_velocity=5.0)],
        ),
    )
    # what the floor does to the wheels; the balance penalty reads every window that ends in a policy step
    support_reaction = mdp.SupportReactionSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        history_steps=DECIMATION + ZMP_WINDOW_STEPS - 1,
        window_steps=ZMP_WINDOW_STEPS,
    )
    light = AssetBaseCfg(
        prim_path="/World/light", spawn=sim_utils.DomeLightCfg(color=(0.9, 0.9, 0.9), intensity=2500.0)
    )


##
# MDP
##


@configclass
class CommandsCfg:
    motion = mdp.MotionPhaseCommandCfg(
        asset_name="robot",
        motion_file=str(MOTION_FILE),
        joint_names=JOINT_NAMES,
        body_names=KEYPOINT_BODIES,
        reference_offsets=REFERENCE_OFFSETS,
    )


@configclass
class ActionsCfg:
    joints = mdp.ReferenceTrackingJointPositionActionCfg(
        asset_name="robot",
        joint_names=JOINT_NAMES,
        command_name="motion",
        scale=JOINT_ACTION_SCALE,
        velocity_limit=VELOCITY_LIMIT,
        acceleration_limit=ACCELERATION_LIMIT,
        minimum_time=MINIMUM_TIME,
        cutoff_frequency=CUTOFF_FREQUENCY,
        cutoff_frequency_scale_range=(0.8, 1.25),
        max_target_lead=MAX_TARGET_LEAD,
        generator="exact",
        synchronization_groups=JOINT_NAMES,
        stream_rate=STREAM_RATE,
        command_delay_range=COMMAND_DELAY_RANGE,
        smooth_targets=True,
        # episodes start at a random time of the moving reference: without it every start brakes the joints, a
        # transient the robot, which starts at rest at t = 0, never has
        start_moving=True,
    )
    base = mdp.Se2VelocityActionCfg(
        asset_name="robot",
        command_name="motion",
        scale=BASE_ACTION_SCALE,
        velocity_limit=BASE_VELOCITY_LIMIT,
        acceleration_limit=BASE_ACCELERATION_LIMIT,
        wheel_speed_limit=WHEEL_SPEED_LIMIT,
        stream_rate=STREAM_RATE,
        smooth_reference=True,
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        phase = ObsTerm(func=mdp.motion_phase, params={"command_name": "motion"})
        reference_joints = ObsTerm(func=mdp.reference_joint_window, params={"command_name": "motion"})
        # the 1 cm odometry noise is the term's noise, so that the critic and the deterministic scripts observe
        # without it; drift_std stays (at 0) so that overrides of it keep working
        base_pose_error = ObsTerm(
            func=mdp.reference_base_pose_error,
            params={"command_name": "motion", "drift_std": 0.0},
            noise=mdp.OdometryErrorNoiseCfg(),
        )
        # what the runtime computes from the odometry; "instantaneous" reproduces the input v15 was trained on. The
        # critic inherits it like every term here: it observes the policy's input without the noise
        base_velocity = ObsTerm(
            func=mdp.base_velocity_body,
            params={"command_name": "motion", "source": "pose_difference"},
            noise=Unoise(n_min=-0.03, n_max=0.03),
        )
        reference_base_velocity = ObsTerm(func=mdp.reference_base_velocity_window, params={"command_name": "motion"})
        # no last action: the policy sees no joint state, so the term only closes a loop through the network
        # itself; in v7 and v8 that loop went unstable on torso_5 (targets alternating every decision)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class CriticCfg(PolicyCfg):
        joint_pos = ObsTerm(
            func=mdp.joint_pos_rel, params={"asset_cfg": SceneEntityCfg("robot", joint_names=JOINT_NAMES)}
        )
        joint_vel = ObsTerm(
            func=mdp.joint_vel_rel, params={"asset_cfg": SceneEntityCfg("robot", joint_names=JOINT_NAMES)}
        )
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class EventsCfg:
    reset_to_reference = EventTerm(
        func=mdp.reset_to_reference,
        mode="reset",
        params={"command_name": "motion", "min_remaining_time": 2.0, "joint_position_noise": 0.05},
    )
    randomize_joint_friction = EventTerm(
        func=mdp.randomize_joint_parameters,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=JOINT_NAMES),
            "friction_distribution_params": (0.7, 1.3),
            "operation": "scale",
        },
    )
    randomize_joint_gains = EventTerm(
        func=mdp.randomize_actuator_gains,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=JOINT_NAMES),
            # the real joints follow the controller's reference more stiffly than these actuators do at 1x and less
            # than at 2x: randomize across both so the policy does not lean on one lag
            "stiffness_distribution_params": (1.0, 2.5),
            "damping_distribution_params": (0.7, 1.3),
            "operation": "scale",
        },
    )
    randomize_gripper_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=["ee_right", "ee_left"]),
            "mass_distribution_params": (0.8, 1.2),
            "operation": "scale",
        },
    )


@configclass
class RewardsCfg:
    joint_tracking = RewTerm(func=mdp.joint_tracking_exp, weight=2.0, params={"command_name": "motion", "std": 0.15})
    joint_velocity_tracking = RewTerm(
        func=mdp.joint_velocity_tracking_exp, weight=0.3, params={"command_name": "motion", "std": 1.0}
    )
    keypoint_tracking = RewTerm(
        func=mdp.keypoint_tracking_exp, weight=1.5, params={"command_name": "motion", "std": 0.07}
    )
    base_pose_tracking = RewTerm(
        func=mdp.base_pose_tracking_exp,
        weight=1.0,
        params={"command_name": "motion", "position_std": 0.15, "yaw_std": 0.2},
    )
    base_velocity_tracking = RewTerm(
        func=mdp.base_velocity_tracking_exp, weight=0.5, params={"command_name": "motion", "std": 0.3}
    )
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.1)
    # a change of the action's rate is a velocity step of the linearly interpolated correction: v9 without
    # this term stepped torso_5 by 58 deg/s rms at the decisions (the term was 0.4 per step there). On all
    # actions at -1.25 with action_rate at -0.5 (v10) the steps were gone but so were the large, smooth
    # corrections of torso_5 and the base that keep the balance at 2.8 s: joints only, at half the weight
    action_acceleration = RewTerm(func=mdp.action_acceleration_l2, weight=-0.6, params={"action_name": "joints"})
    joint_velocity_limit = RewTerm(func=mdp.joint_velocity_limit_penalty, weight=-1.0, params={"action_name": "joints"})
    # no torque limit penalty: the implicit actuator's applied efforts are several times the inverse-dynamics
    # torques on the stiff torso, so the term made the policy give up torso tracking; the retargeting bounds
    # the reference's torques (motion_io.check_motion) and the evaluation reports the gears' torques against their
    # ratings (tools/dance/motion_torques.py)
    # bounded: full while the zero-moment point keeps the margin, falling with the square of the shortfall to
    # zero at 10 cm. Its maximum of 5 matches the tracking rewards' sum (5.3): at 20 the reward lost to
    # exploration noise outweighed tracking and the policy jittered every joint
    tipping_margin = RewTerm(
        func=mdp.support_margin_reward,
        weight=500.0 * TIPPING_MAX_SHORTFALL**2,
        params={
            "support_polygon": SUPPORT_POLYGON,
            "margin": 0.05,
            "max_distance": TIPPING_MAX_SHORTFALL,
        },
    )
    # the robot's own self-collision capsules (3 cm short of the threshold costs about 0.9 per step)
    self_collision = RewTerm(
        func=mdp.self_collision_penalty, weight=-1000.0, params={"threshold": SELF_COLLISION_THRESHOLD}
    )
    base_acceleration = RewTerm(func=mdp.base_acceleration_l2, weight=-0.005, params={"command_name": "motion"})
    controller_tracking = RewTerm(
        func=mdp.controller_tracking_penalty, weight=-50.0, params={"action_name": "joints", "threshold": 0.1}
    )


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    motion_finished = DoneTerm(func=mdp.motion_finished, time_out=True, params={"command_name": "motion"})
    base_pose_error = DoneTerm(
        func=mdp.base_pose_error_exceeded,
        params={"command_name": "motion", "max_position_error": 0.5, "max_yaw_error": 0.8},
    )
    joint_tracking_error = DoneTerm(
        func=mdp.joint_tracking_error_exceeded, params={"command_name": "motion", "max_error": 0.8}
    )
    # the robot's controller faults at 0.2 rad between its reference and a joint
    controller_tracking_error = DoneTerm(
        func=mdp.controller_tracking_error_exceeded, params={"action_name": "joints", "max_error": 0.2}
    )
    self_collision = DoneTerm(func=mdp.self_collision, params={"min_distance": SELF_COLLISION_TERMINATION})


##
# Environment configuration
##


@configclass
class RBY1MDanceEnvCfg(ManagerBasedRLEnvCfg):
    """RB-Y1 Model M follows a reference dance with its 22 upper-body joints and its mecanum base."""

    scene: DanceSceneCfg = DanceSceneCfg(num_envs=4096, env_spacing=8.0)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventsCfg = EventsCfg()

    def __post_init__(self):
        self.decimation = DECIMATION
        self.episode_length_s = 10.0
        self.sim.dt = PHYSICS_DT
        self.sim.render_interval = 5
        self.sim.physics = PhysxCfg(bounce_threshold_velocity=0.2)
        self.viewer.eye = (4.0, 4.0, 2.5)
        self.viewer.lookat = (0.0, 0.0, 1.0)


@configclass
class RBY1MV13DanceEnvCfg(RBY1MDanceEnvCfg):
    """:class:`RBY1MDanceEnvCfg` on RB-Y1 Model M v1.3, whose wrist differs (``rby1_lab.assets.rby1_models``).

    The robot, the model the motion must be made for, the default motion and the URDF of the self-collision capsules
    are the v1.3 ones; everything else is the v1.2 task's. The v1.3 wrist drives are stand-ins that have not been
    identified on a robot, and no dance has run on a v1.3 robot: results of this task are simulation results.
    """

    def __post_init__(self):
        super().__post_init__()
        model = rby1_models.M_V13
        self.scene.robot = replace(
            RBY1_M_V13_PLANAR_DANCE_CFG,
            prim_path=self.scene.robot.prim_path,
            soft_joint_pos_limit_factor=self.scene.robot.soft_joint_pos_limit_factor,
            spawn=replace(RBY1_M_V13_PLANAR_DANCE_CFG.spawn, rigid_props=self.scene.robot.spawn.rigid_props),
        )
        self.commands.motion.robot_model = model.key
        self.commands.motion.motion_file = str(M_V13_MOTION_FILE)
        # the capsules of the v1.3 URDF with the hand capsules its registry entry adds
        self.rewards.self_collision.params["urdf"] = str(model.urdf)
        self.terminations.self_collision.params["urdf"] = str(model.urdf)
