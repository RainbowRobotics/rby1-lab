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
is defined here. The arm and torso values were identified on a Model A v1.2 robot on 2026-10-13/15
with the ``rby1_sysid`` toolchain (see its ``robot/runs/sysid/EVALUATION_2026-10-14.md``), against
the URDF masses before 2026-11-27 (rby1-sdk 610870a, the link masses of the robot core's 300a585);
the assets now carry the measured masses. The vendor simulator's values
(``rby1-sim-isaac/src/motor_profiles.py``, ``_MOTOR_PD_GAINS``) are kept in comments next to each
number. The dance replaces part of them with the drive data of ``rby1_drive_data``
(:obj:`RBY1_M_PLANAR_DANCE_CFG`): fits to its records on the measured masses for the torso and
arm_3, the Model A identification for the other arm groups with arm_6 in real units, and the
vendor profile for the head.

* Armature, Coulomb and viscous friction of the arms come from zero-torque coast-downs and
  constant-velocity ramps (armature = identified total inertia - link inertia of that earlier
  URDF). The measured masses raise the arm link inertia at the ready pose (Model M with grippers)
  by 10-12 % (arm_0-3), 20 % (arm_4-5) and 48 % (arm_6), so the simulated total inertia is
  0.2-7 % above the identified one. Coulomb friction is the mean of that identification and the
  vendor profile, which agree within a few percent; the vendor's viscous friction is 1.7-5x higher
  than measured. The torso armature keeps the vendor profile because the robot-side estimate is
  an unreliable difference of large numbers.
* Effort limits are the measured driver saturation where steps revealed it (shoulder 136.5,
  elbow 78, wrist roll 44 N·m in the old arm_6 units below); elsewhere the vendor Model M USD
  values remain. URDF efforts are not the saturation: 270/120/70/40/10/8 N·m (torso_0-2, torso_3-5,
  arm_0-2, arm_3, arm_4-5, arm_6) are those of the core's URDF (300a585), and the reference URDF's
  647/232.3/110/54/31 N·m (31 for arm_4-6 and the head) are the gears' momentary peak ratings.
* arm_6 (``right_arm_6``, ``left_arm_6``) was identified with the core's old arm_6 torque constant
  (0.0837 instead of 0.0414 N·m/A): the real values of its armature, friction, measured saturation,
  position-servo gains and impedance-law gains and friction are 0.4946 times those here (rby1-sysid
  ``fix/arm6-torque-constant`` 4aeb0a3, ``docs/reports/ARM6_TORQUE_CONSTANT_2026-11-27.md``). Ratios
  (overshoot, realized-to-commanded stiffness) are unaffected. The dance uses the real values; Reach
  and Gear keep these, which their policies were trained with, until the owner decides.
* ``HIGH_PD`` stiffness is the position-servo gain identified on the robot (arm_0-5 about twice the
  vendor gains): a delayed PD fit to each joint's position-mode records, small chirps and steps,
  the median per joint and then over the group (rby1_sysid ``robot/runs/sysid/identified_params.json``).
  arm_6's rests on its chirps (r^2 0.8, uncertain) and is in the old arm_6 units (above). A refit of
  the chirps that models the driver's current report filter agrees within about 10 % on the other
  groups but gives 1.5 times this on arm_6 (rby1-sysid
  ``docs/reports/identified_params_2026-10_cad_urdf.json``, ``kp_chirp``). The real servo has almost
  no derivative term and a 14-16 ms delay (command to reported current; about 4 ms of it is the
  driver's current report filter); a simulator without that delay oscillates with kd ~ 0, so the
  damping here reproduces the measured step overshoot (shoulder 11 %, elbow 12 %, wrist 24 %,
  wrist roll 55 %, torso 5 %) in Isaac Lab replays of the recorded steps.
* The default arm profile is the joint impedance mode. For the commonly commanded stiffness
  (900/500/500/1000 N·m/rad) the robot's controller realizes about 1.2-1.4x that stiffness (wrist
  roll 1.03x; sysid evaluation 2026-10-14, section 7b); the values set here (1.45/1.38/1.31/1.06x)
  are the earlier 2026-10-15 fit; the damping is half the critical-damping law
  ``2 * sqrt(K * link inertia)`` with the link inertia of the earlier URDF, the value at which
  replays matched the measured impedance steps.
  The identified Coulomb friction makes PhysX impedance responses too sluggish; if a policy is
  trained in this profile, consider halving the friction (see the evaluation, section 3c).
* The robot has structural resonances at 2.5-2.75 Hz (torso) and 8-10 Hz (arms) that a rigid
  simulation does not reproduce.

References:

* https://github.com/RainbowRobotics/rby1-sim-isaac
* https://github.com/RainbowRobotics/rby1-sdk
"""

import math

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.utils import replace
from isaaclab_newton.sim.schemas import NewtonArticulationCfg
from isaaclab_physx.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg

from rby1_lab.assets import RBY1_LAB_ASSETS_DIR, rby1_drive_data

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
    # identified on the Model A v1.2 robot, 2026-10-13/15 (rby1_sysid, EVALUATION_2026-10-14.md);
    # the vendor simulator's values are noted in the comments
    "arm_shoulder": dict(
        joint_names_expr=[".*_arm_[0-2]"],
        armature=1.00397,  # vendor 0.77308
        friction=3.33369,  # mean of ramp identification 3.348 and vendor 3.31953
        dynamic_friction=3.33369,
        viscous_friction=6.92762,  # vendor 11.78777
        joint_effort_limit=136.522,  # measured driver saturation on steps; vendor USD 143.0
        joint_velocity_limit=math.radians(180.0),
    ),
    "arm_elbow": dict(
        joint_names_expr=[".*_arm_3"],
        armature=0.242567,  # vendor 0.33557
        friction=2.1804,  # mean of 2.513 and vendor 1.84784
        dynamic_friction=2.1804,
        viscous_friction=4.65157,  # vendor 8.24941
        joint_effort_limit=78.0,  # measured driver saturation; vendor USD 70.0
        joint_velocity_limit=math.radians(180.0),
    ),
    "arm_wrist": dict(
        joint_names_expr=[".*_arm_[4-5]"],
        armature=0.118914,  # vendor 0.10867
        friction=1.63119,  # mean of 1.650 and vendor 1.61256
        dynamic_friction=1.63119,
        viscous_friction=3.46067,  # vendor 9.1138
        joint_effort_limit=70.0,  # no saturation observed (steps reach 10 N*m); vendor USD value kept
        joint_velocity_limit=math.radians(360.0),
    ),
    "arm_wrist_roll": dict(
        # old core units of the arm_6 torque constant: 0.4946 times these in real units (module docstring)
        joint_names_expr=[".*_arm_6"],
        armature=0.303734,  # vendor 0.12 (copied from the wrist profile; the 200:1 roll drive measures 0.30)
        friction=4.03049,  # vendor 3.903784765
        dynamic_friction=4.03049,
        viscous_friction=3.13564,  # vendor 15.625317589
        # measured driver output on steps (>= 44, 21.8 real; the drive's 4 A give 33.1 real);
        # vendor USD 70.0 (Model A USD 140)
        joint_effort_limit=44.0,
        joint_velocity_limit=math.radians(120.0),
    ),
}
"""Motor model and limits of the arm joints, grouped by motor family."""

_ARM_ACTUATORS = {
    # stiffness: what the robot's joint impedance controller realizes for the commonly commanded 900/500/500/1000
    # (fit of 2026-10-15: 1.06-1.45x; re-fit about 1.2-1.4x; arm_wrist_roll in the old arm_6 units);
    # damping: 0.5 x critical-damping law 2*sqrt(K * link inertia) (Isaac replays), link inertia before 2026-11-27;
    # with the measured masses the law gives 5-6 % (arm_0-3), 9 % (arm_4-5) and 22 % (arm_6) more at the ready pose,
    # kept for the trained checkpoints (owner decision)
    "arm_shoulder": ImplicitActuatorCfg(stiffness=1301.66, damping=36.9686, **_ARM_MOTOR_PARAMS["arm_shoulder"]),
    "arm_elbow": ImplicitActuatorCfg(stiffness=688.664, damping=14.591, **_ARM_MOTOR_PARAMS["arm_elbow"]),
    "arm_wrist": ImplicitActuatorCfg(stiffness=652.792, damping=3.1242, **_ARM_MOTOR_PARAMS["arm_wrist"]),
    "arm_wrist_roll": ImplicitActuatorCfg(stiffness=1063.11, damping=1.04421, **_ARM_MOTOR_PARAMS["arm_wrist_roll"]),
}
"""Arm actuators with the compliant joint-impedance stiffness profile (realized stiffness of the robot)."""

_ARM_HIGH_PD_ACTUATORS = {
    # stiffness: position-servo gain identified on the robot from chirps and steps, see the module docstring
    # (vendor 10640 / 4655 / 2151.3 / 4365.12);
    # damping: matched to the measured step overshoot in Isaac replays (the real servo has kd ~ 0 and a 15 ms delay);
    # arm_wrist_roll in the old arm_6 units (the dance's real-unit gains are in rby1_drive_data)
    "arm_shoulder": ImplicitActuatorCfg(stiffness=20377.9, damping=198.3, **_ARM_MOTOR_PARAMS["arm_shoulder"]),
    "arm_elbow": ImplicitActuatorCfg(stiffness=9079.95, damping=53.7, **_ARM_MOTOR_PARAMS["arm_elbow"]),
    "arm_wrist": ImplicitActuatorCfg(stiffness=4043.89, damping=11.2, **_ARM_MOTOR_PARAMS["arm_wrist"]),
    "arm_wrist_roll": ImplicitActuatorCfg(stiffness=13882.5, damping=15.2, **_ARM_MOTOR_PARAMS["arm_wrist_roll"]),
}
"""Arm actuators with the position-servo gains identified on the robot."""

_ARM_IMPEDANCE_LAW = {
    # joints: (K, D, Coulomb, viscous, effort limit, motor family)
    # K: the stiffness the robot realizes for the commanded 900/900/900/500/500/500/1000 at damping ratio 1
    # (fit of its feedforward torque, 2026-10-15, both arms within 1 %; 1.2-1.45x the command).
    # D, Coulomb, viscous: matched to the robot's 5 deg impedance steps (overshoot within 1 %p on the right
    # arm, rise 5-17 % faster) by Isaac replays of the recorded commands through the controller's generator
    # (rby1_sysid replay_isaac --mode impedance --profile training, 2026-10-15). Coulomb/viscous start from
    # the position-mode identification halved; the wrist roll is friction-dominated and was fitted on all three
    # (its K, D and friction in the old arm_6 units; its effort 20 is the commanded limit, not identified).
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
    torque limit) is the identification of :obj:`_ARM_MOTOR_PARAMS`, not the halved friction of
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
        stiffness=198373.0,  # identified position-servo gain (vendor 99750.05)
        # 2 * zeta * sqrt(kp * J) from the measured 4.6 % step overshoot; the replay-matched 3557 lets the saturated
        # 0.1 rad step of scripts/check_robot.py overshoot 31-33 % (the robot never accepts such a step).
        # vendor: 398.2526
        damping=4403.0,
        armature=8.8327,  # vendor motor profile kept: the robot-side estimate (12.3) is a difference of large numbers
        friction=9.11269,  # mean of ramp identification 8.105 and vendor 10.12066
        dynamic_friction=9.11269,
        viscous_friction=89.1002,  # vendor 73.30826
        joint_effort_limit=841.0,  # no saturation observed (ramps reach 357 N*m); vendor USD value kept
        joint_velocity_limit=math.radians(120.0),
    ),
    "torso_upper": ImplicitActuatorCfg(
        joint_names_expr=["torso_[3-5]"],
        stiffness=27229.0,  # identified (vendor 29260.1)
        damping=380.196,  # 0.68 x overshoot formula, not replay-verified (vendor 106.4)
        armature=2.12243,  # vendor motor profile kept (robot-side estimate 0.5-2.9 unreliable)
        friction=7.97434,  # mean of 6.692 and vendor 9.25639
        dynamic_friction=7.97434,
        viscous_friction=34.6797,  # vendor 30.11842
        joint_effort_limit=369.0,
        joint_velocity_limit=math.radians(180.0),
    ),
    "head": ImplicitActuatorCfg(
        joint_names_expr=["head_[0-1]"],
        stiffness=2151.3,
        damping=24.0,  # vendor: 6.024
        armature=0.10867,
        friction=1.61256,
        dynamic_friction=1.61256,
        viscous_friction=9.1138,
        # vendor USD value, above the drive's 38.5 N*m at its 7 A (rby1_drive_data), which the dance takes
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
model, so the articulation has the same joints as :obj:`RBY1_A_CFG`. The grippers have no colliders.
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

# a misspelt group would otherwise keep the Model A values without notice; failing here, before the drive tables are
# read by group, stops every configuration of this module from loading, which only an edit of the drive data or of the
# groups above can cause
if not set(rby1_drive_data.DRIVE_GROUPS) <= set(_DANCE_BASE_ACTUATORS):
    _unknown = sorted(set(rby1_drive_data.DRIVE_GROUPS) - set(_DANCE_BASE_ACTUATORS))
    raise ValueError(
        f"rby1_drive_data.DRIVE_GROUPS names groups without a dance actuator {_unknown}: its groups must be those of"
        " RBY1_M_PLANAR_DANCE_CFG (tests/test_dance_constants.py::test_dance_actuators_are_the_drive_tables)."
    )

_DANCE_SERVO_GAINS = {"stiffness": rby1_drive_data.SERVO_STIFFNESS, "damping": rby1_drive_data.SERVO_DAMPING}
"""Drive-data tables of the servo gains that replace those of ``_ARM_HIGH_PD_ACTUATORS`` and ``_TORSO_HEAD_ACTUATORS``
in the groups they name, by actuator field."""

_DANCE_ACTUATOR_CHANGES = {
    group: dict(
        armature=rby1_drive_data.ROTOR_INERTIA[group],
        friction=rby1_drive_data.COULOMB_FRICTION[group],
        dynamic_friction=rby1_drive_data.COULOMB_FRICTION[group],
        viscous_friction=rby1_drive_data.VISCOUS_FRICTION[group],
        joint_effort_limit=rby1_drive_data.DANCE_EFFORT_LIMIT[group],
        **{field: table[group] for field, table in _DANCE_SERVO_GAINS.items() if group in table},
    )
    for group in rby1_drive_data.DRIVE_GROUPS
}
"""Actuator values of the dance that replace the identification on Model A (2026-10-13/15), per actuator group.

The values and their basis are in :mod:`rby1_lab.assets.rby1_drive_data`: rotor inertia and friction fitted to the
1x dance records of robot 1.60 where those differ from the Model A identification, arm_6 (rotor inertia, friction and
servo gains) in the units of the corrected core torque constant, and effort limits that are the firmware
current-limit torque less the controller's gravity compensation.
"""

_DANCE_ACTUATORS = {
    name: replace(cfg, **_DANCE_ACTUATOR_CHANGES.get(name, {})) for name, cfg in _DANCE_BASE_ACTUATORS.items()
}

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

Other tasks keep the Model A identification until they are checked against it.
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
articulation, and the right palm, both right finger pads and the ``link_right_arm_6`` flange have box colliders.
The fingers move mirrored: (r1, r2) = (-s, +s) opens both by ``s`` [m], (0, 0) is closed, and ``s`` goes up to
0.05, so the pad gap ranges 0-100 mm. The left gripper stays locked and collider-free.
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
