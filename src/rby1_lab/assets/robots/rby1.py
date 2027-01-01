# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration of Rainbow Robotics RB-Y1 robots.

The following configurations are available:

* :obj:`RBY1_A_CFG`: RB-Y1 Model A v1.2 (two-wheel differential base) without grippers.
* :obj:`RBY1_A_HIGH_PD_CFG`: RB-Y1 Model A v1.2 with stiffer PD control of the arms.
* :obj:`RBY1_M_CFG`: RB-Y1 Model M v1.2 (mecanum base) without grippers.
* :obj:`RBY1_M_HIGH_PD_CFG`: RB-Y1 Model M v1.2 with stiffer PD control of the arms.
* :obj:`RBY1_A_GRIPPER_CFG`: RB-Y1 Model A v1.2 with RB grippers mounted, fingers locked.
* :obj:`RBY1_M_GRIPPER_CFG`: RB-Y1 Model M v1.2 with RB grippers mounted, fingers locked.
* :obj:`RBY1_A_PLANAR_CFG`, :obj:`RBY1_M_PLANAR_CFG`: RB-Y1 with RB grippers on a planar base (x, y
  and yaw joints in place of the wheels), for tasks that move the base.
* :obj:`RBY1_M_V13_PLANAR_DANCE_CFG`: Model M v1.3 (built-in grippers) on the planar base with the drive data of
  the dance, whose wrist values are stand-ins (``rby1_lab.assets.rby1_models``).
* :obj:`RBY1_M_PLANAR_DANCE_CFG`: :obj:`RBY1_M_PLANAR_CFG` with the drive data of the dance and
  gravity off.
* :obj:`RBY1_A_GRIPPER_ACTUATED_CFG`: RB-Y1 Model A v1.2 with an actuated right gripper, for grasping.
* :obj:`RBY1_A_GEAR_RIGHT_ARM_CFG`: RB-Y1 Model A v1.2 with only the right arm and its actuated
  gripper free, for the gear task.

Building blocks of the tasks:

* :obj:`RBY1_ARM_WORK_JOINT_POS`: Arm joint positions with both hands in front of the chest.
* :obj:`RBY1_GRIPPER_TCP_OFFSET`: Tool centre point of an RB gripper in its wrist link.
* :obj:`RBY1_RIGHT_GRIPPER_FINGER_ACTUATOR`: Position drive of the actuated right fingers.
* :func:`rby1_impedance_arm_actuators`, :func:`rby1_core_impedance_arm_actuators`: Arm actuators
  of the robot's joint impedance controller (its simplified law in the drives, or the core's law
  applied as joint effort).

Both models share the upper body: a 6-DoF torso, two 7-DoF arms and a 2-DoF head. The USD files
are built by ``tools/assets/build_rby1_usd.py``; see ``data/robots/rby1/PROVENANCE.md``.

The USD files only carry placeholder drive gains and no motor model, so every actuator parameter
is defined here. Where a value comes from:

* Rotor inertia (armature), friction, effort limits, and the position-servo stiffness of the torso and
  the arms (``HIGH_PD``) equal the public joint values of the RB-Y1 simulator, ``rby1-sim-isaac`` 4bb8828:
  ``src/motor_profiles.py`` (inertia, friction), ``_MOTOR_PD_GAINS`` of ``src/rby1_task.py`` (servo gains) and
  the drive limits of its v1.2 USD files (effort limits). The comments call these values "simulator" and give
  its earlier ones (2417a2b, same files) as "vendor".
* arm_6 (``right_arm_6``, ``left_arm_6``) is in the units of the core's old arm_6 torque constant
  (0.0837 instead of 0.0414 N·m/A): the real values, which the simulator holds, are 0.4946 times those
  here. Ratios (overshoot, realized-to-commanded stiffness) are unaffected. The dance uses the real
  values; Reach and Gear keep these, which their policies were trained with, until the owner decides.
* The head keeps the vendor values; the simulator drives the heads with the arm_4-5 values.
* The damping, the default arm profile (:obj:`RBY1_A_CFG`, :obj:`RBY1_M_CFG`) and the simplified impedance law
  (:func:`rby1_impedance_arm_actuators`) are this project's own fits to the robot's behaviour; neither the
  simulator nor the URDF holds them. The one exception is the ``HIGH_PD`` damping of arm_4-5 (11.2), which equals
  the simulator's.
* The dance replaces part of the values with the drive data of ``rby1_drive_data``
  (:obj:`RBY1_M_PLANAR_DANCE_CFG`).

What the values mean and leave out:

* The armature was derived with the link inertia of the URDF before 2026-11-27 (rby1-sdk 610870a, the
  link masses of the robot core's 300a585); the assets now carry the measured masses. These raise the arm
  link inertia at the ready pose (Model M with grippers) by 10-12 % (arm_0-3), 20 % (arm_4-5) and 48 %
  (arm_6), so the simulated total inertia is somewhat too high.
* The effort limits are the simulator's drive limits, not the URDF efforts: 270/120/70/40/10/8 N·m (torso_0-2,
  torso_3-5, arm_0-2, arm_3, arm_4-5, arm_6) are those of the core's URDF (300a585), and the reference
  URDF's 647/232.3/110/54/31 N·m (31 for arm_4-6 and the head) are the gears' momentary peak ratings.
* The real position servo has almost no derivative term and a delay; a simulator without that delay
  oscillates with kd ~ 0, so the damping of ``HIGH_PD`` stands in for both: it was chosen so that a position
  step overshoots in Isaac Lab as the servo does.
* The default arm profile is the joint impedance mode. Its stiffness is the effective one of the robot's
  controller for the commonly commanded stiffness (900/500/500/1000 N·m/rad), which is higher than the
  commanded one; the damping is half the critical-damping law ``2 * sqrt(K * link inertia)`` with the link
  inertia of the earlier URDF. The Coulomb friction makes PhysX impedance responses too sluggish; if a
  policy is trained in this profile, consider halving the friction, as :func:`rby1_impedance_arm_actuators`
  does.
* The robot has structural resonances of the torso and the arms that a rigid simulation does not
  reproduce.

References:

* https://github.com/RainbowRobotics/rby1-sim-isaac (4bb8828 and 2417a2b, see above)
* https://github.com/RainbowRobotics/rby1-sdk
"""

import math

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.utils import replace
from isaaclab_newton.sim.schemas import NewtonArticulationCfg
from isaaclab_physx.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg

from rby1_lab.assets import RBY1_LAB_ASSETS_DIR, rby1_drive_data, rby1_models

##
# Joint poses
##

_READY_JOINT_POS = {
    "torso_0": 0.0,
    "torso_1": 0.1,
    "torso_2": -0.2,
    "torso_3": 0.1,
    "torso_4": 0.0,
    "torso_5": 0.0,
    "right_arm_0": 0.2,
    "right_arm_1": -0.2,
    "right_arm_2": 0.0,
    "right_arm_3": -1.0,
    "right_arm_4": 0.0,
    "right_arm_5": 0.7,
    "right_arm_6": 0.0,
    "left_arm_0": 0.2,
    "left_arm_1": 0.2,
    "left_arm_2": 0.0,
    "left_arm_3": -1.0,
    "left_arm_4": 0.0,
    "left_arm_5": 0.7,
    "left_arm_6": 0.0,
    "head_.*": 0.0,
}
"""Ready pose [rad]: torso slightly bent, elbows flexed, hands in front of the hips."""

RBY1_ARM_WORK_JOINT_POS = {
    "right_arm_0": 0.0,
    "right_arm_1": -0.32,
    "right_arm_2": 0.25,
    "right_arm_3": -1.87,
    "right_arm_4": -0.15,
    "right_arm_5": 1.30,
    "right_arm_6": -0.34,
    "left_arm_0": 0.0,
    "left_arm_1": 0.32,
    "left_arm_2": -0.25,
    "left_arm_3": -1.87,
    "left_arm_4": 0.15,
    "left_arm_5": 1.30,
    "left_arm_6": 0.34,
}
"""Arm work pose [rad] for manipulation in front of the chest.

With the torso at the ready pose, the wrist links are at ``(0.276, -+0.226, 1.126)`` m in the
``base`` frame with the tool axis tilted 0.5 rad forward from straight down. Every arm joint is at
least 0.3 rad away from its limits.
"""

RBY1_GRIPPER_TCP_OFFSET = (0.0, 0.0, -0.2616)
"""Tool centre point of an RB gripper in the frame of the wrist link it is mounted on (``link_*_arm_6``) [m].

The midpoint of the closed fingertips: the gripper mount ``ee_right`` / ``ee_left`` (0.1261 m along the tool
axis, fixed joint ``tool_right`` of the rby1-sdk URDF v1.2) plus the bottom of the finger meshes (0.1355 m below
the mount). The tool axis is the wrist link's -z axis; the orientation of the tool centre point is the wrist's.
"""

##
# Actuators
##

_ARM_MOTOR_PARAMS = {
    # equal to the simulator's values except for arm_wrist_roll's unit; its earlier values are noted as "vendor"
    # (module docstring)
    "arm_shoulder": dict(
        joint_names_expr=[".*_arm_[0-2]"],
        armature=1.00397,  # vendor 0.77308
        friction=3.33369,  # vendor 3.31953
        dynamic_friction=3.33369,
        viscous_friction=6.92762,  # vendor 11.78777
        joint_effort_limit=136.522,  # vendor USD 143.0
        joint_velocity_limit=math.radians(180.0),
    ),
    "arm_elbow": dict(
        joint_names_expr=[".*_arm_3"],
        armature=0.242567,  # vendor 0.33557
        friction=2.1804,  # vendor 1.84784
        dynamic_friction=2.1804,
        viscous_friction=4.65157,  # vendor 8.24941
        joint_effort_limit=78.0,  # vendor USD 70.0
        joint_velocity_limit=math.radians(180.0),
    ),
    "arm_wrist": dict(
        joint_names_expr=[".*_arm_[4-5]"],
        armature=0.118914,  # vendor 0.10867
        friction=1.63119,  # vendor 1.61256
        dynamic_friction=1.63119,
        viscous_friction=3.46067,  # vendor 9.1138
        joint_effort_limit=70.0,  # as the vendor USD
        joint_velocity_limit=math.radians(360.0),
    ),
    "arm_wrist_roll": dict(
        # the simulator's arm_6 values in the old core units of the arm_6 torque constant: 0.4946 times these are
        # its armature 0.150234, friction 1.99358, viscous friction 1.55096 and torque limit 21.763 (module docstring)
        joint_names_expr=[".*_arm_6"],
        armature=0.303734,  # vendor 0.12, a copy of the wrist profile although the roll drive has another gear (200:1)
        friction=4.03049,  # vendor 3.903784765
        dynamic_friction=4.03049,
        viscous_friction=3.13564,  # vendor 15.625317589
        joint_effort_limit=44.0,  # vendor USD 70.0 (Model A USD 140)
        joint_velocity_limit=math.radians(120.0),
    ),
}
"""Motor model and limits of the arm joints, grouped by motor family."""

_ARM_ACTUATORS = {
    # not in the simulator, whose gains are the position servo's
    # stiffness: the effective one of the robot's joint impedance controller for the commonly commanded
    # 900/500/500/1000 (arm_wrist_roll in the old arm_6 units);
    # damping: 0.5 x critical-damping law 2*sqrt(K * link inertia), link inertia before 2026-11-27;
    # with the measured masses the law gives 5-6 % (arm_0-3), 9 % (arm_4-5) and 22 % (arm_6) more at the ready pose,
    # kept for the trained checkpoints (owner decision)
    "arm_shoulder": ImplicitActuatorCfg(stiffness=1301.66, damping=36.9686, **_ARM_MOTOR_PARAMS["arm_shoulder"]),
    "arm_elbow": ImplicitActuatorCfg(stiffness=688.664, damping=14.591, **_ARM_MOTOR_PARAMS["arm_elbow"]),
    "arm_wrist": ImplicitActuatorCfg(stiffness=652.792, damping=3.1242, **_ARM_MOTOR_PARAMS["arm_wrist"]),
    "arm_wrist_roll": ImplicitActuatorCfg(stiffness=1063.11, damping=1.04421, **_ARM_MOTOR_PARAMS["arm_wrist_roll"]),
}
"""Arm actuators with the compliant joint-impedance stiffness profile (realized stiffness of the robot)."""

_ARM_HIGH_PD_ACTUATORS = {
    # stiffness: the simulator's position-servo gain (vendor 10640 / 4655 / 2151.3 / 4365.12);
    # arm_wrist_roll in the old arm_6 units (0.4946 times it is the simulator's 6866.6);
    # damping: this project's own, except arm_wrist's, which equals the simulator's: it stands in for the servo's
    # command delay, which the simulator models (its damping: 200 / 50 / 11.2 / 4.946, see the module docstring)
    "arm_shoulder": ImplicitActuatorCfg(stiffness=20377.9, damping=198.3, **_ARM_MOTOR_PARAMS["arm_shoulder"]),
    "arm_elbow": ImplicitActuatorCfg(stiffness=9079.95, damping=53.7, **_ARM_MOTOR_PARAMS["arm_elbow"]),
    "arm_wrist": ImplicitActuatorCfg(stiffness=4043.89, damping=11.2, **_ARM_MOTOR_PARAMS["arm_wrist"]),
    "arm_wrist_roll": ImplicitActuatorCfg(stiffness=13882.5, damping=15.2, **_ARM_MOTOR_PARAMS["arm_wrist_roll"]),
}
"""Arm actuators with the gains of the robot's position servo."""

_ARM_IMPEDANCE_LAW = {
    # joints: (K, D, Coulomb, viscous, effort limit, motor family)
    # This project's own fit: neither the simulator nor the URDF holds K, D or the friction.
    # K: the effective stiffness of the robot's controller for the commanded 900/900/900/500/500/500/1000 at
    # damping ratio 1.
    # D, Coulomb, viscous: chosen so that the controller's impedance step response is reproduced in Isaac Lab.
    # Coulomb/viscous start from half the values of _ARM_MOTOR_PARAMS; the wrist roll is friction-dominated, so its
    # K, D and friction were fitted together (in the old arm_6 units; its effort 20 is the commanded limit).
    # Effort: the commanded torque limit 70/70/70/40/15/15/20 minus the largest gravity torque over the
    # reach pose bank, which the controller also spends from that limit (the simulation has no gravity).
    # The gravity is that of the URDF masses before 2026-11-27: the measured masses lower the rule's result by up
    # to 2.5 N*m (right_arm_1; tools/workspace/gravity_caps.py prints every joint).
    # This rule contradicts rby1_core_impedance_arm_actuators, which follows the core in clipping the impedance
    # torque before gravity is added: by that order gravity is not spent from the commanded limit, and these limits
    # are lower than the robot's law by the gravity torque. Kept for the trained Reach checkpoints (owner decision).
    "0": (1302.0, 90.9, 1.667, 3.464, 44.0, "arm_shoulder"),
    "1": (1302.0, 69.5, 1.667, 3.464, 44.0, "arm_shoulder"),
    "2": (1185.0, 16.9, 1.667, 3.464, 58.0, "arm_shoulder"),
    "3": (689.0, 12.5, 1.090, 2.326, 30.0, "arm_elbow"),
    "[4-5]": (670.0, 1.0, 0.816, 1.730, 13.2, "arm_wrist"),
    "6": (1063.0, 0.83, 2.23, 4.0, 20.0, "arm_wrist_roll"),
}
"""Simulated joint impedance controller of one arm, per joint group (see :func:`rby1_impedance_arm_actuators`)."""


def rby1_impedance_arm_actuators(
    side: str, effort_limits: dict[str, float] | None = None, other_arm: bool = True
) -> dict[str, ImplicitActuatorCfg]:
    """Actuators of a robot whose ``side`` arm runs the joint impedance controller and the other arm a position servo.

    The impedance arm's drive gains are the impedance law the robot realizes, so a joint position and
    velocity target from the controller's reference generator give the torque the robot computes;
    gravity must be disabled in the simulation (the controller compensates it). The other arm uses
    :obj:`_ARM_HIGH_PD_ACTUATORS`. Torso, head and wheel actuators are not included.

    Args:
        side: ``"right"`` or ``"left"``.
        effort_limits: Effort limits [N*m] that replace the reach-task values of :obj:`_ARM_IMPEDANCE_LAW`, keyed
            like it (``"0"``, ``"1"``, ``"2"``, ``"3"``, ``"[4-5]"``, ``"6"``). A task whose poses or payload
            differ sets the commanded torque limit minus its own largest gravity torque.
        other_arm: Include the position servo of the other arm; an asset that locks it has no joints for it.
    """
    if side not in ("right", "left"):
        raise ValueError(f"Unknown arm side '{side}'.")
    if effort_limits is not None and not set(effort_limits) <= set(_ARM_IMPEDANCE_LAW):
        raise ValueError(f"Unknown joint groups {sorted(set(effort_limits) - set(_ARM_IMPEDANCE_LAW))}.")
    other = "left" if side == "right" else "right"
    actuators: dict[str, ImplicitActuatorCfg] = {}
    for joints, (stiffness, damping, coulomb, viscous, effort, family) in _ARM_IMPEDANCE_LAW.items():
        params = dict(_ARM_MOTOR_PARAMS[family])
        params.update(
            joint_names_expr=[f"{side}_arm_{joints}"],
            friction=coulomb,
            dynamic_friction=coulomb,
            viscous_friction=viscous,
            joint_effort_limit=effort if effort_limits is None else effort_limits.get(joints, effort),
        )
        actuators[f"{side}_arm_impedance_{joints.strip('[]').replace('-', '')}"] = ImplicitActuatorCfg(
            stiffness=stiffness, damping=damping, **params
        )
    for group, cfg in _ARM_HIGH_PD_ACTUATORS.items() if other_arm else ():
        expressions = [expr.replace(".*_arm_", f"{other}_arm_") for expr in cfg.joint_names_expr]
        actuators[f"{other}_{group}"] = replace(cfg, joint_names_expr=expressions)
    return actuators


def rby1_core_impedance_arm_actuators(side: str) -> dict[str, ImplicitActuatorCfg]:
    """Actuators of an arm whose joint impedance law is computed explicitly and applied as joint effort.

    For :class:`~rby1_lab.tasks.reach.mdp.ReferenceJointPositionActionCfg` with ``impedance_law="core"``: the
    drives have no stiffness or damping, and the motor model (armature, Coulomb and viscous friction, driver
    torque limit) is that of :obj:`_ARM_MOTOR_PARAMS`, not the halved friction of
    :obj:`_ARM_IMPEDANCE_LAW`, which compensated the simplified law of :func:`rby1_impedance_arm_actuators`. The
    law itself clips its torque to the commanded torque limit, as the core does before adding gravity; the effort
    limits of :obj:`_ARM_IMPEDANCE_LAW` assume instead that gravity is spent from that limit (see there).

    Args:
        side: ``"right"`` or ``"left"``.
    """
    if side not in ("right", "left"):
        raise ValueError(f"Unknown arm side '{side}'.")
    actuators: dict[str, ImplicitActuatorCfg] = {}
    for family, params in _ARM_MOTOR_PARAMS.items():
        expressions = [expr.replace(".*_arm_", f"{side}_arm_") for expr in params["joint_names_expr"]]
        actuators[f"{side}_{family}_core"] = ImplicitActuatorCfg(
            stiffness=0.0, damping=0.0, **{**params, "joint_names_expr": expressions}
        )
    return actuators


_TORSO_HEAD_ACTUATORS = {
    "torso_lower": ImplicitActuatorCfg(
        joint_names_expr=["torso_[0-2]"],
        # simulator values except the damping (module docstring)
        stiffness=198373.0,  # vendor 99750.05
        # own value from the overshoot formula 2 * zeta * sqrt(kp * J); the simulator's 3557 lets the saturated
        # 0.1 rad step of scripts/check_robot.py overshoot 31-33 % (the robot never accepts such a step).
        # vendor: 398.2526
        damping=4403.0,
        armature=8.8327,  # as vendor
        friction=9.11269,  # vendor 10.12066
        dynamic_friction=9.11269,
        viscous_friction=89.1002,  # vendor 73.30826
        joint_effort_limit=841.0,  # as the vendor USD
        joint_velocity_limit=math.radians(120.0),
    ),
    "torso_upper": ImplicitActuatorCfg(
        joint_names_expr=["torso_[3-5]"],
        # simulator values except the damping (module docstring)
        stiffness=27229.0,  # vendor 29260.1
        # own value: 0.68 x overshoot formula, not verified by a replay; simulator 250, vendor 106.4
        damping=380.196,
        armature=2.12243,  # as vendor
        friction=7.97434,  # vendor 9.25639
        dynamic_friction=7.97434,
        viscous_friction=34.6797,  # vendor 30.11842
        joint_effort_limit=369.0,
        joint_velocity_limit=math.radians(180.0),
    ),
    "head": ImplicitActuatorCfg(
        joint_names_expr=["head_[0-1]"],
        # vendor values except the damping; the simulator drives the heads with the arm_4-5 values
        stiffness=2151.3,
        damping=24.0,  # vendor: 6.024
        armature=0.10867,
        friction=1.61256,
        dynamic_friction=1.61256,
        viscous_friction=9.1138,
        # as the vendor USD and the simulator; above the torque at the drive's current limit (rby1_drive_data), which
        # the dance takes
        joint_effort_limit=70.0,
        joint_velocity_limit=math.radians(180.0),
    ),
}
"""Torso and head actuators. Shared by all models."""

_WHEEL_DRIVE_PARAMS = dict(
    stiffness=262.8,
    damping=7.51,
    armature=0.5,
    friction=2.0,
    dynamic_friction=2.0,
    viscous_friction=3.0,
    joint_effort_limit=100.0,
    joint_velocity_limit=math.radians(900.0),
)
"""Wheel drive parameters. The position gain holds the wheels, as the vendor simulator does."""

_MODEL_A_WHEEL_ACTUATORS = {
    "wheels": ImplicitActuatorCfg(joint_names_expr=["(left|right)_wheel"], **_WHEEL_DRIVE_PARAMS),
}

_MODEL_M_WHEEL_ACTUATORS = {
    "wheels": ImplicitActuatorCfg(joint_names_expr=["wheel_[fr][lr]"], **_WHEEL_DRIVE_PARAMS),
    "wheel_rollers": ImplicitActuatorCfg(
        joint_names_expr=["wheel_[fr][lr]_roller_[0-9]+_joint"],
        stiffness=0.0,
        damping=0.0005,
        armature=0.005,
        friction=0.0,
    ),
}

_PLANAR_BASE_ACTUATORS = {
    "base_planar": ImplicitActuatorCfg(
        joint_names_expr=["base_x", "base_y", "base_yaw"],
        stiffness=0.0,
        damping=1.0e4,
        joint_effort_limit={"base_x": 3000.0, "base_y": 3000.0, "base_yaw": 1500.0},
        joint_velocity_limit={"base_x": 1.8, "base_y": 1.8, "base_yaw": 7.0},
    ),
}
"""Velocity drives of the planar base joints of the ``rby1_<model>_planar.usd`` assets.

The robot's mobility command is an SE(2) velocity that its controller turns into wheel speeds. The planar
variants replace the wheels by three joints (x, y prismatic and yaw revolute between a fixed root and
``base``) whose velocity targets are that command; the joint positions are the base pose in the spawn
frame, as the robot's odometry reports it. The damping is the velocity-tracking gain; the effort limits
bound the base acceleration to about 18 m/s^2 and 150 rad/s^2, well above what the controller allows.
"""

##
# Configuration
##

_RBY1_USD_DIR = RBY1_LAB_ASSETS_DIR / "robots" / "rby1"

RBY1_A_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=str(_RBY1_USD_DIR / "rby1_a.usd"),
        rigid_props=PhysxRigidBodyCfg(disable_gravity=False, max_depenetration_velocity=5.0),
        articulation_props=[
            PhysxArticulationCfg(
                enabled_self_collisions=False, solver_position_iteration_count=8, solver_velocity_iteration_count=0
            ),
            NewtonArticulationCfg(self_collision_enabled=False),
        ],
    ),
    init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0), joint_pos=_READY_JOINT_POS),
    actuators={**_TORSO_HEAD_ACTUATORS, **_ARM_ACTUATORS, **_MODEL_A_WHEEL_ACTUATORS},
    soft_joint_pos_limit_factor=1.0,
)
"""Configuration of RB-Y1 Model A v1.2 without grippers.

The root link is ``base``, whose origin is on the ground between the wheels. The base is
floating by default; set ``spawn.fix_root_link = True`` for fixed-base manipulation tasks.
"""

RBY1_A_HIGH_PD_CFG = replace(
    RBY1_A_CFG,
    actuators={**_TORSO_HEAD_ACTUATORS, **_ARM_HIGH_PD_ACTUATORS, **_MODEL_A_WHEEL_ACTUATORS},
)
"""Configuration of RB-Y1 Model A v1.2 with stiffer PD control of the arms.

Use it for task-space control with differential IK or for tracking planned trajectories.
"""

RBY1_M_CFG = replace(
    RBY1_A_CFG,
    spawn=replace(RBY1_A_CFG.spawn, usd_path=str(_RBY1_USD_DIR / "rby1_m.usd")),
    actuators={**_TORSO_HEAD_ACTUATORS, **_ARM_ACTUATORS, **_MODEL_M_WHEEL_ACTUATORS},
)
"""Configuration of RB-Y1 Model M v1.2 without grippers.

Same upper body as :obj:`RBY1_A_CFG`. Each mecanum wheel has eight passive rollers that are part
of the articulation.
"""

RBY1_M_HIGH_PD_CFG = replace(
    RBY1_M_CFG,
    actuators={**_TORSO_HEAD_ACTUATORS, **_ARM_HIGH_PD_ACTUATORS, **_MODEL_M_WHEEL_ACTUATORS},
)
"""Configuration of RB-Y1 Model M v1.2 with stiffer PD control of the arms."""

RBY1_A_GRIPPER_CFG = replace(
    RBY1_A_CFG,
    spawn=replace(RBY1_A_CFG.spawn, usd_path=str(_RBY1_USD_DIR / "rby1_a_gripper.usd")),
)
"""Configuration of RB-Y1 Model A v1.2 with RB grippers mounted.

Each gripper adds 0.68 kg at the wrist (``ee_*`` 0.60 kg and two ``ee_finger_*`` of 0.04 kg).
The fingers are locked at the closed position by fixed joints, as in the robot's own dynamics
model, so the articulation has the same joints as :obj:`RBY1_A_CFG`. The gripper bodies and the fingers have one
box collider each.
"""

RBY1_M_GRIPPER_CFG = replace(
    RBY1_M_CFG,
    spawn=replace(RBY1_M_CFG.spawn, usd_path=str(_RBY1_USD_DIR / "rby1_m_gripper.usd")),
)
"""Configuration of RB-Y1 Model M v1.2 with RB grippers mounted. See :obj:`RBY1_A_GRIPPER_CFG`."""

RBY1_RIGHT_GRIPPER_FINGER_ACTUATOR = ImplicitActuatorCfg(
    joint_names_expr=["gripper_finger_r[12]"],
    stiffness=10000.0,
    damping=40.0,
    armature=0.0,
    friction=0.0,
    joint_effort_limit=30.0,
    joint_velocity_limit=0.05,
)
"""Position drive of each actuated right finger [N/m, N*s/m], critically damped for the 40 g finger.

The drive is stiff so that a target a few millimetres inside the grasped object saturates it: the effort limit is
then the grip force of one finger [N], as with a current-limited gripper. The real force is unknown, so tasks
randomize it. The velocity limit is the URDF's 0.05 m/s."""

RBY1_M_PLANAR_CFG = replace(
    RBY1_M_GRIPPER_CFG,
    spawn=replace(RBY1_M_GRIPPER_CFG.spawn, usd_path=str(_RBY1_USD_DIR / "rby1_m_planar.usd"), fix_root_link=True),
    init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0), joint_pos={**_READY_JOINT_POS, "base_.*": 0.0}),
    actuators={**_TORSO_HEAD_ACTUATORS, **_ARM_HIGH_PD_ACTUATORS, **_PLANAR_BASE_ACTUATORS},
)
"""Configuration of RB-Y1 Model M v1.2 with RB grippers on a planar base, for tasks that move the base.

The articulation root ``base_root`` is fixed to the world; ``base`` moves on the planar joints ``base_x``,
``base_y`` and ``base_yaw`` (:data:`_PLANAR_BASE_ACTUATORS`). The wheels are locked and have no colliders,
so the asset must not rest on a ground plane at the height of the wheels. The arms use the stiff PD
profile of the deployment Reach task; the grippers are mounted and locked.
"""

_DANCE_BASE_ACTUATORS = {**_TORSO_HEAD_ACTUATORS, **_ARM_HIGH_PD_ACTUATORS}

# a misspelt group would otherwise keep the other tasks' values without notice; failing here, before the drive tables
# are read by group, stops every configuration of this module from loading, which only an edit of the drive data or of
# the groups above can cause
if not set(rby1_drive_data.DRIVE_GROUPS) <= set(_DANCE_BASE_ACTUATORS):
    _unknown = sorted(set(rby1_drive_data.DRIVE_GROUPS) - set(_DANCE_BASE_ACTUATORS))
    raise ValueError(
        f"rby1_drive_data.DRIVE_GROUPS names groups without a dance actuator {_unknown}: its groups must be those of"
        " RBY1_M_PLANAR_DANCE_CFG (tests/test_dance_constants.py::test_dance_actuators_are_the_drive_tables)."
    )


def _dance_actuator_changes(drive: rby1_models.DriveTables) -> dict[str, dict[str, float]]:
    """Actuator values of the dance that replace those of the other tasks, per actuator group, from the drive tables
    of one hardware version.

    The servo gains of the tables replace those of ``_ARM_HIGH_PD_ACTUATORS`` and ``_TORSO_HEAD_ACTUATORS`` in the
    groups they name; the other groups keep theirs.
    """
    servo_gains = {"stiffness": drive.servo_stiffness, "damping": drive.servo_damping}
    return {
        group: dict(
            armature=drive.rotor_inertia[group],
            friction=drive.coulomb_friction[group],
            dynamic_friction=drive.coulomb_friction[group],
            viscous_friction=drive.viscous_friction[group],
            joint_effort_limit=drive.dance_effort_limit[group],
            **{field: table[group] for field, table in servo_gains.items() if group in table},
        )
        for group in rby1_drive_data.DRIVE_GROUPS
    }


def _dance_actuators(drive: rby1_models.DriveTables) -> dict[str, ImplicitActuatorCfg]:
    """The upper-body actuators of the dance for the drive tables of one hardware version."""
    changes = _dance_actuator_changes(drive)
    return {name: replace(cfg, **changes.get(name, {})) for name, cfg in _DANCE_BASE_ACTUATORS.items()}


_DANCE_ACTUATOR_CHANGES = _dance_actuator_changes(rby1_models.M_V12.drive)
"""Actuator values of the dance that replace those of the other tasks, per actuator group (Model M v1.2).

The values and their basis are in :mod:`rby1_lab.assets.rby1_drive_data`: rotor inertia and friction fitted to the
dance on a robot in some groups, arm_6 (rotor inertia, friction and servo gains) in the units of the corrected core
torque constant, and effort limits that are the firmware current-limit torque less the controller's gravity
compensation.
"""

_DANCE_ACTUATORS = _dance_actuators(rby1_models.M_V12.drive)

RBY1_M_PLANAR_DANCE_CFG = replace(
    RBY1_M_PLANAR_CFG,
    spawn=replace(
        RBY1_M_PLANAR_CFG.spawn,
        # the effort limits leave out the gravity the robot's controller compensates from the same current
        rigid_props=replace(RBY1_M_PLANAR_CFG.spawn.rigid_props, disable_gravity=True),
    ),
    actuators={**_DANCE_ACTUATORS, **_PLANAR_BASE_ACTUATORS},
)
"""Configuration of :obj:`RBY1_M_PLANAR_CFG` with the drive data of the dance and gravity off.

Every actuator group of the upper body takes its rotor inertia, friction and effort limit from
:mod:`rby1_lab.assets.rby1_drive_data` (:data:`_DANCE_ACTUATOR_CHANGES`), whose tables give the basis of each value;
arm_6 also takes its position-servo gains there, in the units of the corrected core torque constant. The other servo
gains are those of :obj:`RBY1_M_PLANAR_CFG`.

The effort limits are the torque each drive delivers at its firmware current limit less the gravity share of the
group's representative joint (``rby1_drive_data.GRAVITY_SHARE``, which also names the joints that carry more), because
the robot's controller compensates gravity from the same current. They assume gravity off: a simulation that switches
it on subtracts it twice. For the arms and the head the gears' momentary peak ratings (the URDF efforts 110/54/31 N*m,
31 for arm_4-6 and the head) are below these limits; the motion checks of ``tools/dance`` report them.

Other tasks keep the values of :obj:`_TORSO_HEAD_ACTUATORS` and :obj:`_ARM_MOTOR_PARAMS` until they are checked
against it.
"""

RBY1_M_V13_PLANAR_DANCE_CFG = replace(
    RBY1_M_PLANAR_DANCE_CFG,
    spawn=replace(RBY1_M_PLANAR_DANCE_CFG.spawn, usd_path=str(rby1_models.M_V13.planar_usd)),
    actuators={**_dance_actuators(rby1_models.M_V13.drive), **_PLANAR_BASE_ACTUATORS},
)
"""Configuration of RB-Y1 Model M v1.3 on a planar base with the drive data of the dance and gravity off.

The asset is the v1.3 robot with its built-in grippers, fingers locked (``rby1_m_v1.3_planar.usd``). The actuators are
those of :obj:`RBY1_M_PLANAR_DANCE_CFG` with the v1.3 drive tables (``rby1_models.M_V13_DRIVE``): the three wrist
joints of each arm take the values of the v1.2 ``arm_4``/``arm_5`` drive, position-servo gains included, because the
v1.3 wrist has not been identified on a robot. A policy trained on it has not met the real wrist. The ready pose is
the v1.2 one, which the narrower v1.3 wrist ranges contain (``*_arm_5`` at 0.7 of +-0.873 rad).
"""

RBY1_A_PLANAR_CFG = replace(
    RBY1_A_GRIPPER_CFG,
    spawn=replace(RBY1_A_GRIPPER_CFG.spawn, usd_path=str(_RBY1_USD_DIR / "rby1_a_planar.usd"), fix_root_link=True),
    init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0), joint_pos={**_READY_JOINT_POS, "base_.*": 0.0}),
    actuators={**_TORSO_HEAD_ACTUATORS, **_ARM_HIGH_PD_ACTUATORS, **_PLANAR_BASE_ACTUATORS},
)
"""Configuration of RB-Y1 Model A v1.2 with RB grippers on a planar base; see :obj:`RBY1_M_PLANAR_CFG`.

Model A has a differential base: a task must keep the ``base_y`` velocity at zero.
"""

RBY1_A_GRIPPER_ACTUATED_CFG = replace(
    RBY1_A_CFG,
    spawn=replace(RBY1_A_CFG.spawn, usd_path=str(_RBY1_USD_DIR / "rby1_a_gripper_actuated.usd")),
    actuators={**RBY1_A_CFG.actuators, "right_gripper": RBY1_RIGHT_GRIPPER_FINGER_ACTUATOR},
)
"""Configuration of RB-Y1 Model A v1.2 with RB grippers and an actuated right gripper, for grasping tasks.

Unlike :obj:`RBY1_A_GRIPPER_CFG`, the right fingers ``gripper_finger_r1``/``r2`` are prismatic joints of the
articulation, and ``link_right_arm_5``, ``link_right_arm_6``, the right palm and both right finger pads have box
colliders of their own, the ones the gear policies were trained with, in place of the shapes of the other assets.
The fingers move mirrored: (r1, r2) = (-s, +s) opens both by ``s`` [m], (0, 0) is closed, and ``s`` goes up to
0.05, so the pad gap ranges 0-100 mm. The left gripper stays locked, as in :obj:`RBY1_A_GRIPPER_CFG`.
"""

RBY1_A_GEAR_RIGHT_ARM_CFG = replace(
    RBY1_A_GRIPPER_ACTUATED_CFG,
    spawn=replace(RBY1_A_CFG.spawn, usd_path=str(_RBY1_USD_DIR / "rby1_a_gripper_actuated_right_arm.usd")),
    init_state=replace(
        RBY1_A_CFG.init_state,
        joint_pos={**{f"right_arm_{i}": 0.0 for i in range(7)}, "gripper_finger_r1": 0.0, "gripper_finger_r2": 0.0},
    ),
    actuators={"right_gripper": RBY1_RIGHT_GRIPPER_FINGER_ACTUATOR},
)
"""Configuration of RB-Y1 Model A v1.2 with only the right arm and its actuated gripper free, for the gear task.

The asset is :obj:`RBY1_A_GRIPPER_ACTUATED_CFG`'s with the torso, the head, the left arm and the wheels locked at
zero by fixed joints, so the articulation has 9 degrees of freedom (``right_arm_0``-``6`` and the two right
fingers) instead of 26. It carries only the finger actuator; the task adds the right arm's actuators.
"""
