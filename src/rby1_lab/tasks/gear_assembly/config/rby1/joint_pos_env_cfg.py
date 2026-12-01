# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""RB-Y1 Model A gear assembly: insert a gear held in the right hand onto its shaft.

The task follows Isaac Lab's ``IsaacContrib-Deploy-GearAssembly-*`` example (scene, gear assets, observations,
keypoint rewards, terminations, LSTM agent), so that a policy can be served by Isaac ROS's unmodified inference
nodes, which feed it the arm joint states and the shaft pose and add ``0.025 * action`` to the joint positions
they received. On RB-Y1 those joint targets are streamed at 100 Hz to the robot's joint impedance controller,
whose trapezoidal reference generator, command delay and realized impedance law the action term reproduces
(:class:`~rby1_lab.tasks.reach.mdp.ReferenceJointPositionActionCfg`).

Only the right arm and its gripper move. Torso, head, left arm and wheels hold still on the robot; the asset locks
them at zero with fixed joints (:obj:`~rby1_lab.assets.robots.RBY1_A_GEAR_RIGHT_ARM_CFG`), which leaves 9 joints to
simulate instead of 26. As in the example the gear base floats in free space, without a table.
The layout comes from ``tools/workspace/gear_placement.py`` (2026-10-19). With the torso at zero and the left arm
hanging, the right arm holding the gripper straight down cannot cover the example's randomization (x +-10, y +-25,
z +-10 cm, yaw +-30 deg): there 97 % of the placements are reached and 87 % keep 0.15 rad from every joint limit and
3 cm from the body, the wrist joints 3 and 5 running into their limits. Half the example's ranges, placed in front of
the right shoulder, keep 99.9 % of the placements that smooth; 0.6 and 0.7 of them keep 98.9 %.
"""

from __future__ import annotations

import math

from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass, replace
from isaaclab.utils.noise import UniformNoiseCfg
from isaaclab_newton.sim.schemas import NewtonArticulationCfg
from isaaclab_physx.sim.schemas import PhysxArticulationCfg, PhysxCollisionCfg, PhysxRigidBodyCfg

from isaaclab_tasks.contrib.deploy.gear_assembly.gear_assembly_env_cfg import GearAssemblyEnvCfg

from rby1_lab.assets.robots import (
    RBY1_A_GEAR_RIGHT_ARM_CFG,
    rby1_core_impedance_arm_actuators,
    rby1_impedance_arm_actuators,
)
from rby1_lab.tasks.reach import mdp as reach_mdp
from rby1_lab.tasks.reach.config.rby1.deploy_env_cfg import (
    GRAVITY_ERROR_SCALE_RANGE,
    IMPEDANCE_BIAS_TORQUE,
    IMPEDANCE_COMMAND_DELAY_RANGE,
    IMPEDANCE_COMMAND_STIFFNESS,
    IMPEDANCE_DAMPING_RATIO,
    IMPEDANCE_TORQUE_LIMIT,
    STREAM_RATE,
)

from ... import mdp

##
# Robot, layout and controller constants
##

ARM_JOINT_NAMES = [f"right_arm_{index}" for index in range(7)]
"""Joints the policy commands, in policy order."""

FINGER_JOINT_NAMES = ["gripper_finger_r1", "gripper_finger_r2"]
"""Actuated right finger joints."""

FINGER_OPENING_SIGNS = (-1.0, 1.0)
"""Joint direction that opens each finger: r1 opens towards negative, r2 towards positive positions."""

EE_BODY_NAME = "link_right_arm_6"
"""Wrist link the grasp pose and the terminations refer to. The RB gripper hangs 0.1261 m below it."""

PHYSICS_DT = 1.0 / 120.0
"""Physics step [s], as the example. Replaying the robot's 5 deg impedance steps (rby1_sysid
``impedance_validation.sh dt120``) at 1/120 s lowers the overshoot by 1-2.6 %p against the 2 ms replay (the implicit
drive's numerical damping) and moves the rise time 4-9 ms towards the robot, within the damping randomization; the
action term's response to one action and its drift stay within a few percent of 1/240 s. It runs 1.6 times faster
than 1/240 s with the gear solver iterations below (2026-10-20)."""

DECIMATION = 4
"""Physics steps per policy step: 30 Hz, as the example and Isaac ROS's goal pose publisher."""

ACTION_SCALE = 0.025
"""Joint position increment per unit action [rad], as the example."""

REFERENCE_VELOCITY_LIMIT = 3.0
"""Velocity limit sent with every joint impedance command [rad/s]."""

REFERENCE_ACCELERATION_LIMIT = 20.0
"""Acceleration limit sent with every joint impedance command [rad/s^2]."""

REFERENCE_MINIMUM_TIME = 0.01
"""Minimum time sent with every joint impedance command [s].

These are the generator settings the robot ran in the impedance identification (rby1_sysid, 2026-10-15). Through
the 100 Hz stream and a 10 ms delay they follow one 0.025 rad action to 90 % in 71 ms and a 0.75 rad/s staircase
with 55 ms lag; the reach task's 0.5 / 2.0 / 0.1 would take 195 ms and lag 371 ms.
"""

GEAR_ARM_EFFORT_LIMITS = {"0": 47.5, "1": 50.7, "2": 59.8, "3": 31.4, "[4-5]": 14.8, "6": 20.0}
"""Simulated effort limits of the impedance arm [N*m]: the commanded torque limit 70/70/70/40/15/15/20 minus the
largest gravity torque over the gear workspace with gripper and large gear (47 g, docs/gear_assembly_implementation.md
G0; tools/workspace/gear_workspace.py; joint 1 lowered to the 19.3 N*m of the placements of
:data:`GEAR_BASE_POSITION`, 2026-10-19).

The gravity torques are those of the URDF masses before 2026-11-27 (rby1-sdk 610870a, the masses of the core's
300a585), not of the measured-mass assets the task now simulates. On the reach bank the measured masses lower the
derived limit by 1.1-2.5 N*m on right_arm_0-3 (tools/workspace/gravity_caps.py with and without ``--urdf`` <300a585
copy>), so these limits are probably too high by a similar amount. They are kept so that the trained Gear checkpoints
see the limits they were trained with. Re-deriving them takes a gear_workspace.py cells file (``--torso zero``; none
is shipped) and ``gravity_caps.py --task gear --poses <cells> --payload_mass 0.047``.

right_arm_6: 20 is the commanded impedance torque limit, not an identified value. It is real torque on a core from
4cea75c on; an older core converts arm_6 torque with the old torque constant, so there it probably allows about
0.4946 x 20 N*m (inferred). The identified arm_6 values (driver output, armature, friction, impedance law ``"6"``)
are in the old units (x0.4946 for real units, rby1-sysid fix/arm6-torque-constant)."""

ARM_WORK_POSE = (-0.287, -1.062, 0.538, -1.764, -1.056, 1.456, 1.309)
"""Right arm posture holding the gripper straight down 5 cm above a seated gear at the centre of the placements,
wrist yaw 105 deg; the grasp reset starts its inverse kinematics here [rad] (tools/workspace/gear_placement.py)."""

GEAR_BASE_HEIGHT = 0.85
"""Height of the gear base origin, its bottom face, above the floor [m] at the centre of the placements: the wrist
joints keep more margin for lower bases (a table top 6 cm below the earlier 0.91 m)."""

GEAR_BASE_POSITION = (0.30, -0.35, GEAR_BASE_HEIGHT)
"""Centre of the gear base placements in the robot base frame [m]: in front of the right shoulder."""

GEAR_BASE_YAW = math.radians(15.0)
"""Centre yaw of the gear base [rad]: the wrist then turns 105 deg."""

GEAR_BASE_RANGE_SCALE = 0.5
"""Scale of the example's gear base randomization (x +-10, y +-25, z +-10 cm, yaw +-30 deg) the right arm covers
smoothly (tools/workspace/gear_placement.py)."""

GEAR_GRASP_HEIGHT = 0.2926
"""Height of ``link_right_arm_6`` above the gear origin when grasping [m]: the fingertips (0.2616 m below the
wrist) are 31 mm above the gear origin, 5 mm above the toothed disc, so the pads hold the 14 mm of hub above it."""

GEAR_HUB_DIAMETERS = {"gear_small": 0.0240, "gear_medium": 0.0450, "gear_large": 0.0526}
"""Diameter of the hub above each gear's toothed disc, where the fingers hold it [m] (factory gear USDs)."""

GEAR_OFFSETS = {"gear_small": 0.076125, "gear_medium": 0.030375, "gear_large": -0.045375}
"""Position of each gear's shaft along the gear base x axis [m] (Isaac Lab's ``GearAssemblyEnvCfg``)."""

GRASP_ROT_OFFSET = (0.0, 0.0, math.sin(math.pi / 4), math.cos(math.pi / 4))
"""Wrist orientation relative to the gear (x, y, z, w): 90 deg about the shaft, so the fingers, which close
along the wrist x axis, close across the gear y axis, perpendicular to the row of shafts.

The two fingers are alike, so the grasp turned by -90 deg holds the gear the same way, with joint 6 half a turn away.
At this layout +90 deg keeps the reset farther from the joint 6 limits (tools/workspace/gear_placement.py: 0.82 rad
for 99 % of the resets). The policies turn the wrist by up to 0.5 rad in an episode (trials 2026-10-16/17)."""

GEAR_OFFSETS_GRASP = {name: [0.0, -offset, GEAR_GRASP_HEIGHT] for name, offset in GEAR_OFFSETS.items()}
"""Wrist position relative to each gear, in the gear frame turned by :data:`GRASP_ROT_OFFSET` [m]."""

TERMINATION_PENALTY = 2.0
"""Return lost when the gear drops or tilts out of the hand (the episode ends early) [-].

The keypoint tracking term costs 1.5 x the keypoint distance per second, about 0.09 m at reset (training log of
2026-10-20), so an episode that stays at the reset distance loses about 1.5 x 0.09 x 6.66 s = 0.9. Ending it early
used to save that: the run of 2026-10-20 (seed 42) learned to tilt the gear out within about 1 s (tilt endings
96 %, episodes 34 steps). A penalty of 2.0, above that worst remaining loss, makes ending early never pay."""

GEAR_SOLVER_POSITION_ITERATIONS = 32
"""PhysX position iterations of the gears and the gear base, as the example.

Bodies in contact are solved with the largest count of their island, so the gears set the count for the whole
robot. At 1/120 s physics 16 lets the small gear slip out of a still hand (9 of 512 grasps in 2 s, none at 1/240 s);
32 keeps 510 of 512 (scripts/check_gear_grasp.py, 2026-10-20)."""

_GEAR_BASE_ROT = (0.0, 0.0, math.sin(GEAR_BASE_YAW / 2), math.cos(GEAR_BASE_YAW / 2))


@configclass
class RBY1GearAssemblyObservationsCfg:
    """Observations: the example's terms on the right arm, with per-episode sensor errors."""

    @configclass
    class PolicyCfg(ObsGroup):
        joint_pos = ObsTerm(
            func=mdp.joint_pos,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=ARM_JOINT_NAMES, preserve_order=True)},
            # encoder offsets and the arm's deflection, which the motor-side encoders do not see
            noise=mdp.ResetSampledPerElementNoiseModelCfg(
                noise_cfg=UniformNoiseCfg(n_min=-math.radians(0.2), n_max=math.radians(0.2), operation="add")
            ),
        )
        joint_vel = ObsTerm(
            func=mdp.joint_vel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=ARM_JOINT_NAMES, preserve_order=True)},
        )
        gear_shaft_pos = ObsTerm(
            func=mdp.gear_shaft_pos_w,
            params={},
            noise=mdp.ResetSampledPerElementNoiseModelCfg(
                noise_cfg=UniformNoiseCfg(n_min=-0.005, n_max=0.005, operation="add")
            ),
        )
        gear_shaft_quat = ObsTerm(
            func=mdp.gear_shaft_quat_w,
            noise=mdp.ResetSampledQuaternionNoiseModelCfg(
                roll_range=(-0.03491, 0.03491), pitch_range=(-0.03491, 0.03491), yaw_range=(-0.03491, 0.03491)
            ),
        )

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        joint_pos = ObsTerm(
            func=mdp.joint_pos,
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot", joint_names=ARM_JOINT_NAMES + FINGER_JOINT_NAMES, preserve_order=True
                )
            },
        )
        joint_vel = ObsTerm(
            func=mdp.joint_vel,
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot", joint_names=ARM_JOINT_NAMES + FINGER_JOINT_NAMES, preserve_order=True
                )
            },
        )
        gear_shaft_pos = ObsTerm(func=mdp.gear_shaft_pos_w, params={})
        gear_shaft_quat = ObsTerm(func=mdp.gear_shaft_quat_w)
        gear_pos = ObsTerm(func=mdp.gear_pos_w)
        gear_quat = ObsTerm(func=mdp.gear_quat_w)

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class RBY1GearAssemblyEventCfg:
    """Reset events: gear type, scene reset, gear and base placement, grasp, then the plant randomization."""

    randomize_gear_type = EventTerm(
        func=mdp.randomize_gear_type_vectorized,
        mode="reset",
        params={"gear_types": ["gear_small", "gear_medium", "gear_large"]},
    )
    reset_all = EventTerm(func=mdp.reset_scene_to_default, mode="reset")
    randomize_gears_and_base_pose = EventTerm(
        func=mdp.randomize_gears_and_base_pose,
        mode="reset",
        params={
            "pose_range": {
                # the example's ranges scaled by GEAR_BASE_RANGE_SCALE (tools/workspace/gear_placement.py)
                "x": [-0.10 * GEAR_BASE_RANGE_SCALE, 0.10 * GEAR_BASE_RANGE_SCALE],
                "y": [-0.25 * GEAR_BASE_RANGE_SCALE, 0.25 * GEAR_BASE_RANGE_SCALE],
                "z": [-0.10 * GEAR_BASE_RANGE_SCALE, 0.10 * GEAR_BASE_RANGE_SCALE],
                "roll": [-math.pi / 90, math.pi / 90],
                "pitch": [-math.pi / 90, math.pi / 90],
                "yaw": [-math.pi / 6 * GEAR_BASE_RANGE_SCALE, math.pi / 6 * GEAR_BASE_RANGE_SCALE],
            },
            # the held gear starts above and beside its shaft
            "gear_pos_range": {"x": [-0.02, 0.02], "y": [-0.02, 0.02], "z": [0.0575, 0.0775]},
            "velocity_range": {},
        },
    )
    set_robot_to_grasp_pose = EventTerm(
        func=mdp.set_rby1_grasp_pose,
        mode="reset",
        params={
            "arm_joint_names": ARM_JOINT_NAMES,
            "finger_joint_names": FINGER_JOINT_NAMES,
            "finger_signs": FINGER_OPENING_SIGNS,
            "end_effector_body_name": EE_BODY_NAME,
            "gear_offsets_grasp": GEAR_OFFSETS_GRASP,
            "hub_diameters": GEAR_HUB_DIAMETERS,
            "grasp_rot_offset": GRASP_ROT_OFFSET,
            # position of the hand on the gear, as the UR10e example (y +-5 mm, z +-3 mm less 1 mm above the disc)
            "pos_randomization_range": {"y": (-0.005, 0.005), "z": (-0.002, 0.002)},
        },
    )
    gear_materials = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("factory_gear_small", body_names=".*"),
            "static_friction_range": (0.75, 0.75),
            "dynamic_friction_range": (0.75, 0.75),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 16,
        },
    )
    finger_materials = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="ee_finger_r[12]"),
            # pad material unknown; 1.0 is the middle of the grasp check (0.75-1.5)
            "static_friction_range": (0.8, 1.2),
            "dynamic_friction_range": (0.8, 1.2),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 16,
        },
    )
    # the RB gripper's force is unknown: 30 N per finger holds every gear through a lift and a 0.15 m/s circle
    # (2-3 % tilt past 15 deg while circling, as with the UR10e example); 20 and 40 N bracket it
    # (scripts/check_gear_grasp.py, 2026-10-16)
    randomize_grip_force = EventTerm(
        func=mdp.randomize_grip_force,
        mode="reset",
        params={"force_range": (20.0, 40.0), "asset_cfg": SceneEntityCfg("robot", joint_names=FINGER_JOINT_NAMES)},
    )
    # the right arm's plant, as the reach impedance task (rby1_sysid identification, 2026-10-15)
    randomize_arm_friction = EventTerm(
        func=mdp.randomize_joint_parameters,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=ARM_JOINT_NAMES),
            # x0.6-2.4 (up to the identified friction under the halved impedance-law values) stalled learning
            # (2026-10-21 ablation); the identified friction is modelled by the core-law variant instead
            "friction_distribution_params": (0.6, 1.6),
            "operation": "scale",
        },
    )
    randomize_arm_gains = EventTerm(
        func=mdp.randomize_actuator_gains,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=ARM_JOINT_NAMES),
            "stiffness_distribution_params": (0.93, 1.07),
            "damping_distribution_params": (0.6, 1.4),
            "operation": "scale",
        },
    )


@configclass
class RBY1AGearAssemblyEnvCfg(GearAssemblyEnvCfg):
    """RB-Y1 Model A gear assembly with the right arm under the robot's joint impedance controller."""

    observations: RBY1GearAssemblyObservationsCfg = RBY1GearAssemblyObservationsCfg()
    events: RBY1GearAssemblyEventCfg = RBY1GearAssemblyEventCfg()

    def __post_init__(self):
        super().__post_init__()
        self.sim.dt = PHYSICS_DT
        self.decimation = DECIMATION
        self.sim.render_interval = DECIMATION

        # scene: the robot stands on the floor at the origin instead of the example's stand; the gear base floats
        self.scene.stand = None
        self.scene.ground = replace(self.scene.ground, init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0)))
        for name in ("factory_gear_base", "factory_gear_small", "factory_gear_medium", "factory_gear_large"):
            asset: RigidObjectCfg = getattr(self.scene, name)
            props = asset.spawn.rigid_props
            props = [
                replace(p, solver_position_iteration_count=GEAR_SOLVER_POSITION_ITERATIONS)
                if hasattr(p, "solver_position_iteration_count")
                else p
                for p in (props if isinstance(props, list) else [props])
            ]
            setattr(
                self.scene,
                name,
                replace(
                    asset,
                    spawn=replace(
                        asset.spawn, rigid_props=props if isinstance(asset.spawn.rigid_props, list) else props[0]
                    ),
                    init_state=replace(asset.init_state, pos=GEAR_BASE_POSITION, rot=_GEAR_BASE_ROT),
                ),
            )

        # torso, head, left arm and wheels are locked at zero in the asset; only the right arm and its fingers move
        robot = RBY1_A_GEAR_RIGHT_ARM_CFG
        arm = rby1_impedance_arm_actuators("right", effort_limits=GEAR_ARM_EFFORT_LIMITS, other_arm=False)
        actuators = {**robot.actuators, **arm}
        self.scene.robot = replace(
            robot,
            prim_path="{ENV_REGEX_NS}/Robot",
            spawn=replace(
                robot.spawn,
                fix_root_link=True,
                # the controller compensates the arm's gravity; held gears load it through the contacts
                rigid_props=PhysxRigidBodyCfg(disable_gravity=True, max_depenetration_velocity=5.0),
                articulation_props=[
                    PhysxArticulationCfg(
                        enabled_self_collisions=False,
                        solver_position_iteration_count=8,
                        solver_velocity_iteration_count=1,
                    ),
                    NewtonArticulationCfg(self_collision_enabled=False),
                ],
                collision_props=PhysxCollisionCfg(
                    contact_offset=0.005,
                    rest_offset=0.0,
                    torsional_patch_radius=0.005,
                    min_torsional_patch_radius=0.002,
                ),
            ),
            init_state=replace(
                robot.init_state,
                joint_pos={
                    **dict(zip(ARM_JOINT_NAMES, ARM_WORK_POSE, strict=True)),
                    FINGER_JOINT_NAMES[0]: -0.02,
                    FINGER_JOINT_NAMES[1]: 0.02,
                },
            ),
            actuators=actuators,
        )

        self.actions.arm_action = reach_mdp.ReferenceJointPositionActionCfg(
            asset_name="robot",
            joint_names=ARM_JOINT_NAMES,
            preserve_order=True,
            scale=ACTION_SCALE,
            use_default_offset=False,
            relative_anchor="measured",
            velocity_limit=REFERENCE_VELOCITY_LIMIT,
            acceleration_limit=REFERENCE_ACCELERATION_LIMIT,
            minimum_time=REFERENCE_MINIMUM_TIME,
            cutoff_frequency=None,
            controller="impedance",
            generator="exact",
            stream_rate=STREAM_RATE,
            command_delay_range=IMPEDANCE_COMMAND_DELAY_RANGE,
            gravity_error_scale_range=GRAVITY_ERROR_SCALE_RANGE,
            bias_torque_limits=IMPEDANCE_BIAS_TORQUE,
            command_stiffness=IMPEDANCE_COMMAND_STIFFNESS,
            command_damping_ratio=IMPEDANCE_DAMPING_RATIO,
            command_torque_limit=IMPEDANCE_TORQUE_LIMIT,
        )

        self.gear_offsets = {name: [offset, 0.0, 0.0] for name, offset in GEAR_OFFSETS.items()}
        for group in (self.observations.policy, self.observations.critic):
            group.gear_shaft_pos.params["gear_offsets"] = self.gear_offsets

        # ending the episode by dropping or tilting the gear costs TERMINATION_PENALTY once (weight x step interval)
        self.rewards.termination_penalty = RewTerm(
            func=mdp.is_terminated_term,
            weight=-TERMINATION_PENALTY / (self.sim.dt * self.decimation),
            params={"term_keys": ["gear_dropped", "gear_orientation_exceeded"]},
        )
        # the right arm's 7 joints have a null space: keep them off their limits
        self.rewards.joint_limits = RewTerm(
            func=reach_mdp.joint_limit_proximity_l2, weight=-1.0, params={"action_name": "arm_action", "margin": 0.15}
        )

        for term in (self.terminations.gear_dropped, self.terminations.gear_orientation_exceeded):
            term.params["end_effector_body_name"] = EE_BODY_NAME
            term.params["grasp_rot_offset"] = list(GRASP_ROT_OFFSET)
        self.terminations.gear_dropped.params["gear_offsets_grasp"] = GEAR_OFFSETS_GRASP
        self.terminations.gear_orientation_exceeded.params["roll_threshold_deg"] = 15.0
        self.terminations.gear_orientation_exceeded.params["pitch_threshold_deg"] = 15.0
        self.terminations.gear_orientation_exceeded.params["yaw_threshold_deg"] = 180.0

        # the example's material terms for the base and the other gears
        for name, key in (
            ("factory_gear_medium", "medium"),
            ("factory_gear_large", "large"),
            ("factory_gear_base", "base"),
        ):
            setattr(
                self.events,
                f"{key}_materials",
                replace(
                    self.events.gear_materials,
                    params={**self.events.gear_materials.params, "asset_cfg": SceneEntityCfg(name, body_names=".*")},
                ),
            )


CORE_LAW_PHYSICS_DT = 1.0 / 240.0
"""Physics step of the core-law variant [s]: at 1/120 s the 2-10 ms torque delays and the 10 ms velocity window
fall within one step and the elbow, wrist and roll overshoot 5-14 %p more than at the controller's 2 ms; at
1/240 s they stay within 3 %p of it (rby1_sysid impedance_validation core240, 2026-10-21)."""


CORE_LAW_STIFFNESS = (791.29, 728.35, 426.67, 196.19, 187.29, 206.65, 433.51)
"""Commanded joint stiffness of the core-law variant [N*m/rad]: K = M (2 pi f_n)^2 on the link plus rotor inertia of the
right arm in the ready posture (rby1_sysid stiffness_table.json), f_n 3 Hz for the shoulder and the elbow (the impedance
stability sweeps of 2026-10-20) and 6 Hz for the wrist and the roll.

At 3 Hz the wrist (47, 52) and the roll (108) cannot leave their Coulomb friction (1.63, 4.03 N*m) under the measured-
anchor action: one action of 0.025 rad commands at most 1.2-2.7 N*m, the integral adds at most 1 N*m, and 8-13 % of an
action was realized after 15 policy steps; at 6 Hz 41-47 % is (2026-10-23). The robot's wrist and roll stability at
6 Hz is still to be measured. The earlier 900/900/900/500/500/500/1000 rang the roll at about 10 Hz."""

CORE_LAW_INTEGRAL = {
    "gain": 2.0,
    "limit": (10.0, 10.0, 10.0, 7.0, 1.0, 1.0, 1.0),
    "deadband": 1.7e-4,
    "error_max": 0.035,
}
"""Integral term of the core-law variant: the ``feature/impedance-integral`` core parameters of the last robot sweeps
(2026-10-20; gain [1/s], limit [N*m], deadband and error_max [rad])."""


@configclass
class RBY1AGearAssemblyCoreLawEnvCfg(RBY1AGearAssemblyEnvCfg):
    """RB-Y1 Model A gear assembly with the core's joint impedance law computed explicitly.

    The right arm's torque is the RB-Y1 core's law (commanded stiffness, damping from the mass matrix on the
    core's 10 ms velocity estimate, torque limit, torque delay; :class:`~rby1_lab.tasks.reach.mdp.CoreImpedanceLaw`)
    applied as joint effort, with the identified friction and armature of the arm motors. The plant randomization
    scales the law's stiffness and damping instead of the drive gains.
    """

    def __post_init__(self):
        super().__post_init__()
        self.sim.dt = CORE_LAW_PHYSICS_DT
        self.decimation = int(round(1.0 / (30.0 * CORE_LAW_PHYSICS_DT)))
        self.sim.render_interval = self.decimation
        self.rewards.termination_penalty.weight = -TERMINATION_PENALTY / (self.sim.dt * self.decimation)
        robot = self.scene.robot
        actuators = {"right_gripper": robot.actuators["right_gripper"], **rby1_core_impedance_arm_actuators("right")}
        self.scene.robot = replace(robot, actuators=actuators)
        self.actions.arm_action = replace(
            self.actions.arm_action,
            impedance_law="core",
            command_stiffness=CORE_LAW_STIFFNESS,
            core_integral_gain=CORE_LAW_INTEGRAL["gain"],
            core_integral_limit=CORE_LAW_INTEGRAL["limit"],
            core_integral_deadband=CORE_LAW_INTEGRAL["deadband"],
            core_integral_error_max=CORE_LAW_INTEGRAL["error_max"],
            core_stiffness_scale_range=(0.93, 1.07),
            core_damping_scale_range=(0.6, 1.4),
        )
        # the drive gains are zero; the law's stiffness and damping are scaled by the action term
        self.events.randomize_arm_gains = None
