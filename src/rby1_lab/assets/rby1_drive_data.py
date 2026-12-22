# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Drive data of the RB-Y1 Model M v1.2 upper body and the joint command limits of the dance.

One source for the numbers that the dance tools (``tools/dance/motion_io.py``: torque limit of the retargeting,
motion checks) and the simulated dance actuators (``rby1_lab.assets.robots.rby1``, ``RBY1_M_PLANAR_DANCE_CFG``)
take from the robot's drives and gears. The drive tables are keyed by the dance actuator groups; :data:`DRIVE_GROUPS`
names the joints of each group.

The dance tools and the simulated dance actuators use every group. Dance policies up to v15 (trained 2026-11-19)
simulated every group with the values of ``RBY1_M_PLANAR_CFG``. From 2026-11-27 until 2026-12-02 the dance actuators
took these tables for every group except arm_wrist_roll (old core units, effort 44 N*m) and head (effort 70 N*m).

This module uses the standard library only: ``rby1_lab.assets.robots`` imports Isaac Lab, and the tools run without
it. The deployment runtime (``deploy/``) is installed on the robot's UPC on its own and keeps its own literals;
``tests/test_dance_constants.py`` ties them to these tables.

"simulator" below is the public joint data of the RB-Y1 simulator (rby1-sim-isaac 4bb8828: ``src/motor_profiles.py``
and ``_MOTOR_PD_GAINS`` of ``src/rby1_task.py``), "vendor profile" its earlier ``src/motor_profiles.py`` (2417a2b). A
value without one of these sources is this project's own.

arm_6 values are in the units of the corrected core torque constant, 0.0414 N*m/A (core dev 4cea75c, 2026-11-30),
as the simulator's. Cores before it report arm_6 torque 2.02 times too large (0.0837 N*m/A); the arm_6 values of
``rby1.py`` are in those units, 1 / 0.4946 times the real ones (user decision 2026-12-01).
"""

import re

##
# Drive data per actuator group
##

DRIVE_GROUPS = {
    "torso_lower": "torso_[0-2]",
    "torso_upper": "torso_[3-5]",
    "arm_shoulder": "arm_[0-2]",
    "arm_elbow": "arm_3",
    "arm_wrist": "arm_[4-5]",
    "arm_wrist_roll": "arm_6",
    "head": "head",
}
"""Actuator group -> pattern that :func:`re.search` finds in the names of its joints (both arms for the arm groups).

The groups are those of the dance actuators (``RBY1_M_PLANAR_DANCE_CFG.actuators`` without the planar base)."""

ROTOR_INERTIA = {
    "torso_lower": 11.5,
    "torso_upper": 2.5,
    "arm_shoulder": 1.00397,
    "arm_elbow": 0.50,
    "arm_wrist": 0.118914,
    "arm_wrist_roll": 0.150,
    "head": 0.10867,
}
"""Rotor inertia seen at the joint, the dance simulation's armature [kg*m^2] (arm_wrist_roll: see the module note).

* torso_lower, torso_upper, arm_elbow: this project's own, fitted to the dance on a robot with the measured-mass URDF;
  larger than the simulator's 8.8327, 2.12243 and 0.242567. With the simulator's value the simulated elbow
  follows the dance's 79 rad/s^2 reversals; the real one runs into its current limit there and lags.
* arm_shoulder, arm_wrist: simulator.
* arm_wrist_roll: simulator (0.150234), rounded.
* head: the vendor profile.
"""

COULOMB_FRICTION = {
    "torso_lower": 19.0,
    "torso_upper": 7.97434,
    "arm_shoulder": 3.33369,
    "arm_elbow": 2.1804,
    "arm_wrist": 1.63119,
    "arm_wrist_roll": 1.99,
    "head": 1.61256,
}
"""Coulomb friction of the drives [N*m].

* torso_lower: this project's own, fitted to the dance on a robot (simulator 9.11269).
* torso_upper, arm_shoulder, arm_elbow, arm_wrist: simulator.
* arm_wrist_roll: simulator (1.99358), rounded.
* head: the vendor profile.
"""

VISCOUS_FRICTION = {
    "torso_lower": 40.0,
    "torso_upper": 25.0,
    "arm_shoulder": 6.92762,
    "arm_elbow": 4.65157,
    "arm_wrist": 3.46067,
    "arm_wrist_roll": 1.55,
    "head": 9.1138,
}
"""Viscous friction of the drives [N*m*s/rad].

* torso_lower, torso_upper: this project's own, below the simulator's 89.1002 and 34.6797; uncertain, the dance's
  motions determine them poorly.
* arm_shoulder, arm_elbow, arm_wrist: simulator.
* arm_wrist_roll: simulator (1.55096), rounded.
* head: the vendor profile.
"""

CURRENT_LIMIT_A = {
    "torso_lower": 46.0,
    "torso_upper": 23.0,
    "arm_shoulder": 14.0,
    "arm_elbow": 9.0,
    "arm_wrist": 7.0,
    "arm_wrist_roll": 4.0,
    "head": 7.0,
}
"""Firmware current limit of each drive [A]. head: the owner's table (2026-12-01)."""

DRIVE_PEAK_TORQUE = {
    "torso_lower": 697.0,
    "torso_upper": 232.3,
    "arm_shoulder": 141.4,
    "arm_elbow": 90.9,
    "arm_wrist": 38.5,
    "arm_wrist_roll": 33.1,
    "head": 38.5,
}
"""Joint torque each drive delivers at its firmware current limit (:data:`CURRENT_LIMIT_A`) [N*m]: current times the
core's torque constant times the gear ratio, without the gear's efficiency (arm_6: 4 A x 0.0414 N*m/A x 200). It
covers gravity (the controller compensates it with the same current), the links, the rotor and friction.
head: the owner's table (2026-12-01)."""

REPEATED_PEAK_TORQUE = {
    "torso_lower": 333.0,
    "torso_upper": 157.0,
    "arm_shoulder": 54.0,
    "arm_elbow": 28.0,
    "arm_wrist": 19.0,
    "arm_wrist_roll": 19.0,
    "head": 19.0,
}
"""Repeated peak torque rating of each joint's gear [N*m] (KSF-32/25/17/14-100 and KCD-14-100, Model v1.2).

The URDF effort is the momentary peak rating: a dance may reach it for an instant, but the time spent above the
repeated peak is what wears the gear, so the checks report it. arm_wrist_roll (the 200:1 roll drive): the owner's
table (2026-12-01), not a gear data sheet."""

GRAVITY_SHARE = {
    "torso_lower": 145.0,
    "torso_upper": 10.0,
    "arm_shoulder": 8.0,
    "arm_elbow": 12.0,
    "arm_wrist": 2.0,
}
"""Gravity torque that the robot's controller spends from the drive's current where the 1x dances drew the most
torque [N*m]: torso_1, torso_4, arm_0, arm_3 (with a margin over the model) and arm_5.

One representative joint per group is a simplification: other joints of a group carry more in some poses (torso_3
up to 56 N*m in crisp_v6). arm_wrist_roll and head have no share: their dance effort limit is the drive peak."""

DANCE_EFFORT_LIMIT = {
    "torso_lower": 550.0,
    "torso_upper": 222.0,
    "arm_shoulder": 133.0,
    "arm_elbow": 79.0,
    "arm_wrist": 36.5,
    "arm_wrist_roll": 33.1,
    "head": 38.5,
}
"""Effort limit of the simulated dance actuators: the torque a drive has left for motion [N*m].

The dance simulates no gravity because the robot's controller compensates it, and that compensation takes its share
of the same current: the limit is :data:`DRIVE_PEAK_TORQUE` less :data:`GRAVITY_SHARE`, within 1 % (697 - 145 = 552
-> 550). Switching gravity on in a simulation with these limits subtracts it twice."""

SERVO_STIFFNESS = {"arm_wrist_roll": 6866.3}
"""Position-servo stiffness of the dance actuators where the ``HIGH_PD`` gain of ``rby1.py`` is in other units
[N*m/rad]; the other groups keep the gains of ``rby1.py``.

arm_wrist_roll: the ``HIGH_PD`` gain 13882.5 (old core units) times 0.4946 (see the module note), the simulator's
6866.6 up to rounding. The servo turns position error into current, so a gain derived from the reported torque scales
with the torque constant."""

SERVO_DAMPING = {"arm_wrist_roll": 7.52}
"""Position-servo damping of the dance actuators where the ``HIGH_PD`` value of ``rby1.py`` is in other units
[N*m*s/rad].

arm_wrist_roll: 15.2 (old core units) times 0.4946. It was matched to a step overshoot, a ratio that the torque unit
does not change, so it scales with the stiffness and the rotor inertia."""


def drive_group(joint_name: str) -> str:
    """Actuator group of a joint (:data:`DRIVE_GROUPS`); KeyError for a joint without drive data, e.g. a wheel."""
    for group, pattern in DRIVE_GROUPS.items():
        if re.search(pattern, joint_name):
            return group
    raise KeyError(f"No drive group for joint '{joint_name}'.")


##
# Joint command limits of the dance (control contract shared with the deployment runtime)
##

# Keyed by joint name patterns that match whole names, as the dance task resolves them (Isaac Lab
# resolve_matching_names_values); the drive tables above are keyed by group instead.

VELOCITY_LIMIT = {
    "torso_[0-2]": 1.9,
    "torso_[3-5]": 2.8,
    ".*_arm_[0-3]": 3.1416,
    ".*_arm_[4-5]": 6.2832,
    ".*_arm_6": 2.0944,
    "head_[0-1]": 2.8,
}
"""Velocity limit sent with every joint command [rad/s]: the URDF limits for the arms, which the reference uses up to
them (``retarget_dance.py --velocity-scale 1``), and 0.9 times them for torso and head."""

ACCELERATION_LIMIT = {"torso_.*": 20.0, ".*_arm_[0-2]": 80.0, ".*_arm_3": 60.0, ".*_arm_[4-6]": 80.0, "head_.*": 80.0}
"""Acceleration limit sent with every joint command [rad/s^2], the limits the reference was retargeted with: 4 times
the URDF's 5 for the torso and 8 times its 10 for the arms; the URDF gives none for the head, which uses the arm value.
Patterns must not overlap (the action term resolves each joint to exactly one). arm_3 is 60 (crisp_v7, 2026-12-09):
the highest per-joint limit at which the robot controller's generated reference of the retargeted motion keeps every
arm joint within 0.85 of both the gear's momentary rating and the drive's current-limit torque in the model, for
both arm frames (heading and chest; study of 2026-12-09); the real peaks can be higher than the model's.
The arms of the reference follow the dancer sharply (``retarget_dance.py --arm-task-gain``) and need 80 to stay clear
of the body. The torque this asks for is not within the drives: the shipped crisp_v6 needs 1.20 (left_arm_0) and 1.07
(right_arm_3) times the current-limit torque (``motion_io.check_motion`` with the measured-mass URDF), and at 1x speed
left_arm_3 and right_arm_3 ran into their current limit on a robot."""
