# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The RB-Y1 hardware versions the dance supports, and the data that differs between them.

One entry per hardware version (:data:`MODELS`): the URDF copy and the planar-base asset built from it, the version
the robot's core reports, the drive tables of its upper body and the collision shapes the URDF lacks. The dance tools
(``tools/dance``), the simulated dance actuators (``rby1_lab.assets.robots.rby1``) and the dance task look a model up
here, by key or by the file name of its URDF copy (:func:`model_for_urdf`), the rule
:mod:`rby1_lab.assets.core_joint_limits` uses.

Model M v1.3 differs from v1.2 in the wrist only: a forearm 53.5 mm longer, ``*_arm_5`` limited to +-50 deg and
10 N*m, ``*_arm_6`` rolling about x within +-90 deg at 8 N*m on a 100:1 drive (v1.2: yaw about z, 200:1), and a
built-in gripper. Its wrist drives have not been identified on a robot: :data:`M_V13_DRIVE` gives all three wrist
joints the v1.2 values of ``arm_4`` and ``arm_5``, as the RB-Y1 simulator does (rby1-sim-isaac 4bb8828,
``motor_group_overrides`` of ``m_v1.3`` in ``src/rby1_task.py``), and names them in
:attr:`DriveTables.unidentified_groups`.

This module uses the standard library only, like :mod:`rby1_lab.assets.rby1_drive_data`: ``rby1_lab.assets.robots``
imports Isaac Lab, and the tools run without it.
"""

from __future__ import annotations

import functools
import hashlib
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path

from . import rby1_drive_data

ASSET_DIR = Path(__file__).resolve().parent / "data" / "robots" / "rby1"
"""Directory of the robot assets: the planar-base files, with the URDF copies in ``urdf`` below it."""


@dataclass(frozen=True)
class DriveTables:
    """Drive data of one hardware version's upper body, keyed by the actuator groups of
    ``rby1_drive_data.DRIVE_GROUPS`` (every version has the same groups and joints).

    :mod:`rby1_lab.assets.rby1_drive_data` gives the meaning, the unit and the basis of each table for Model M v1.2.
    """

    rotor_inertia: Mapping[str, float]
    coulomb_friction: Mapping[str, float]
    viscous_friction: Mapping[str, float]
    current_limit_a: Mapping[str, float]
    drive_peak_torque: Mapping[str, float]
    repeated_peak_torque: Mapping[str, float | None]
    """Repeated peak rating of each group's gear [N*m]; None where no rating is known, which the motion checks report
    instead of a time above it."""
    gravity_share: Mapping[str, float]
    dance_effort_limit: Mapping[str, float]
    servo_stiffness: Mapping[str, float]
    servo_damping: Mapping[str, float]
    unidentified_groups: tuple[str, ...] = ()
    """Groups whose values stand in for drives that have not been measured on a robot of this version."""


@dataclass(frozen=True)
class LinkCapsule:
    """A collision capsule on a link, in the terms of a URDF ``<collision>``: the segment of ``length`` along the z
    axis of the frame ``xyz``/``rpy`` in the link, inflated by ``radius`` [m, rad]."""

    link: str
    xyz: tuple[float, float, float]
    rpy: tuple[float, float, float]
    radius: float
    length: float


@dataclass(frozen=True)
class RobotModel:
    """One hardware version of the RB-Y1 as the dance uses it."""

    key: str
    """Name of the entry in :data:`MODELS`, written into the motions retargeted for it."""
    name: str
    """Model name the robot's core reports (``robot_model_name``)."""
    version: str
    """Hardware version the robot's core reports (``robot_model_version``)."""
    urdf_file: str
    """File name of the URDF copy in ``assets/data/robots/rby1/urdf``."""
    planar_usd_file: str
    """File name of the planar-base asset in ``assets/data/robots/rby1`` (``tools/assets/build_rby1_usd.py``)."""
    drive: DriveTables
    extra_capsules: tuple[LinkCapsule, ...] = ()
    """Collision capsules added to those of the URDF, where its shapes leave a moving part uncovered. The URDF copy
    stays the robot's own file, so the shapes are kept here."""

    @property
    def urdf(self) -> Path:
        """The model's URDF copy."""
        return ASSET_DIR / "urdf" / self.urdf_file

    @property
    def planar_usd(self) -> Path:
        """The model's planar-base asset."""
        return ASSET_DIR / self.planar_usd_file


M_V12_DRIVE = DriveTables(
    rotor_inertia=rby1_drive_data.ROTOR_INERTIA,
    coulomb_friction=rby1_drive_data.COULOMB_FRICTION,
    viscous_friction=rby1_drive_data.VISCOUS_FRICTION,
    current_limit_a=rby1_drive_data.CURRENT_LIMIT_A,
    drive_peak_torque=rby1_drive_data.DRIVE_PEAK_TORQUE,
    repeated_peak_torque=rby1_drive_data.REPEATED_PEAK_TORQUE,
    gravity_share=rby1_drive_data.GRAVITY_SHARE,
    dance_effort_limit=rby1_drive_data.DANCE_EFFORT_LIMIT,
    servo_stiffness=rby1_drive_data.SERVO_STIFFNESS,
    servo_damping=rby1_drive_data.SERVO_DAMPING,
)
"""Drive tables of Model M v1.2: the tables of :mod:`rby1_lab.assets.rby1_drive_data` themselves."""

_M_V13_WRIST_ROLL_AS_WRIST = ("rotor_inertia", "coulomb_friction", "viscous_friction", "current_limit_a")
"""Tables in which the v1.3 roll drive takes the value of the v1.2 ``arm_wrist`` group."""

_M_V13_WRIST_GROUPS = ("arm_wrist", "arm_wrist_roll")

M_V13_DRIVE = replace(
    M_V12_DRIVE,
    **{
        table: {**getattr(M_V12_DRIVE, table), "arm_wrist_roll": getattr(M_V12_DRIVE, table)["arm_wrist"]}
        for table in _M_V13_WRIST_ROLL_AS_WRIST
    },
    # 7 A x 0.055 N*m/A x 100 for all three wrist joints, as arm_4 and arm_5 of v1.2
    drive_peak_torque={**M_V12_DRIVE.drive_peak_torque, "arm_wrist_roll": M_V12_DRIVE.drive_peak_torque["arm_wrist"]},
    # no rating of the v1.3 wrist gears is known: the URDF efforts 10 N*m (arm_5) and 8 N*m (arm_6) are below the
    # v1.2 gears' repeated rating of 19 N*m, which therefore says nothing about them
    repeated_peak_torque={**M_V12_DRIVE.repeated_peak_torque, **dict.fromkeys(_M_V13_WRIST_GROUPS)},
    # the largest gravity torque of the v1.3 URDF over the joint ranges: 1.51 (arm_4), 1.44 (arm_5), 1.44 N*m (arm_6,
    # which now carries the gripper off its axis); no dance has run on a v1.3 robot to take the share from
    gravity_share={**M_V12_DRIVE.gravity_share, **dict.fromkeys(_M_V13_WRIST_GROUPS, 1.5)},
    dance_effort_limit={**M_V12_DRIVE.dance_effort_limit, **dict.fromkeys(_M_V13_WRIST_GROUPS, 37.0)},
    # the position-servo gains of arm_4 and arm_5 (``_ARM_HIGH_PD_ACTUATORS["arm_wrist"]`` of ``rby1.py``) in place of
    # those of the v1.2 roll drive
    servo_stiffness={"arm_wrist_roll": 4043.89},
    servo_damping={"arm_wrist_roll": 11.2},
    unidentified_groups=_M_V13_WRIST_GROUPS,
)
"""Drive tables of Model M v1.3: those of v1.2 with stand-in values for the wrist (module docstring).

The URDF efforts of the v1.3 wrist (31, 10 and 8 N*m) are far below the stand-in current-limit torque of 38.5 N*m,
so the gear limits bind first: the retargeter keeps the link torque within them (``retarget_dance.py
--torque-limit``) whatever the drives could deliver."""

M_V12 = RobotModel(
    key="m_v1.2",
    name="M",
    version="v1.2",
    urdf_file="rby1_m_v1.2.urdf",
    planar_usd_file="rby1_m_planar.usd",
    drive=M_V12_DRIVE,
)

M_V13_HAND_CAPSULES = tuple(
    LinkCapsule(link=f"link_{side}_arm_6", xyz=(0.0, 0.0, -0.08), rpy=(0.0, 0.0, 0.0), radius=0.07, length=0.15)
    for side in ("right", "left")
)
"""Capsule of each v1.3 hand: the roll housing, the gripper body and its fingers, open or closed.

The URDF gives ``link_*_arm_6`` no shape. On v1.2 the hand hangs on the ``link_*_arm_5`` capsule's own axis and stays
inside it; the v1.3 roll joint swings the hand about x, out of that capsule: the gripper's root leaves its axis by
6 cm at 30 deg of roll and 12.5 cm at 90 deg. The capsule runs along the hand's axis from 0.5 cm to 15.5 cm below the
roll joint with a radius of 7 cm. Every vertex of the hand's meshes (rby1-sdk v0.10.2: ``LINK_13_WR``, ``EE_GR_TF``,
``EE_FINGER`` with the fingers at either end of their travel; the fingertips are 18.6 cm below the joint, the widest
vertex 6.3 cm from the axis) lies 6 mm or more inside it (``tests/test_self_collision.py``).

The robot's own self-collision check has no such shape: it reads the robot's model (``deploy/``)."""

M_V13 = RobotModel(
    key="m_v1.3",
    name="M",
    version="v1.3",
    urdf_file="rby1_m_v1.3.urdf",
    planar_usd_file="rby1_m_v1.3_planar.usd",
    drive=M_V13_DRIVE,
    extra_capsules=M_V13_HAND_CAPSULES,
)

MODELS = {model.key: model for model in (M_V12, M_V13)}
"""Hardware versions the dance supports, by key."""

DEFAULT_MODEL = M_V12
"""Model of the dances made before the versions were told apart: a motion or a bundle that names none is for it."""


MOTION_MODEL_ENTRY = "robot_model"
"""Metadata entry of a motion file that names the model it was made for (:func:`motion_model_record`)."""


def motion_model_record(urdf: str | Path) -> dict[str, str]:
    """What a motion file records about the robot it was made for: the model's key and version, and the URDF's file
    name and sha256 (:func:`model_for_urdf`, so a URDF that is no model's copy records the default model)."""
    urdf = Path(urdf)
    model = model_for_urdf(urdf)
    return {
        "key": model.key,
        "version": model.version,
        "urdf": urdf.name,
        "urdf_sha256": hashlib.sha256(urdf.read_bytes()).hexdigest(),
    }


def motion_model(metadata: Mapping) -> RobotModel:
    """The model a motion file was made for, from its metadata; :data:`DEFAULT_MODEL` for a motion that names none
    (every motion written before the versions were told apart is Model M v1.2's).

    Raises:
        ValueError: The metadata names a model that is not registered.
    """
    record = metadata.get(MOTION_MODEL_ENTRY)
    if record is None:
        return DEFAULT_MODEL
    key = record.get("key") if isinstance(record, Mapping) else None
    if key not in MODELS:
        raise ValueError(f"The motion is for the robot model {key!r}; registered: {', '.join(MODELS)}.")
    return MODELS[key]


def extra_capsules(urdf: str | Path) -> tuple[LinkCapsule, ...]:
    """Collision capsules a model adds to those of its URDF copy (:attr:`RobotModel.extra_capsules`); none for a file
    that is no registered model's, without a warning."""
    model = registered_model(urdf)
    return () if model is None else model.extra_capsules


def registered_model(urdf: str | Path) -> RobotModel | None:
    """The model whose URDF copy has the file name of ``urdf``; None for any other file (Model A, an edited copy
    under another name)."""
    name = Path(urdf).name
    return next((model for model in MODELS.values() if model.urdf_file == name), None)


def model_for_urdf(urdf: str | Path) -> RobotModel:
    """The model a URDF is of, by its file name; :data:`DEFAULT_MODEL` with a warning for a file that is no model's.

    A URDF under another name (an edited copy, a file from the robot) cannot be told apart by its name, and before
    the versions were registered every URDF used the v1.2 tables: that stays, but not silently, because a v1.3 URDF
    under another name would be checked against v1.2 drives. The warning is given once per file.
    """
    return _model_for_urdf(Path(urdf).resolve())


@functools.cache
def _model_for_urdf(urdf: Path) -> RobotModel:
    model = registered_model(urdf)
    if model is None:
        # Warned inside the cache: once per URDF, whatever the warnings filter (as core_joint_limits does).
        warnings.warn(
            f"{urdf} is not the URDF copy of a registered model ({', '.join(m.urdf_file for m in MODELS.values())}):"
            f" the drive data of {DEFAULT_MODEL.key} is used. Name the file after its model to select another.",
            stacklevel=1,
        )
        return DEFAULT_MODEL
    return model
