# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The registry of RB-Y1 hardware versions (``rby1_lab.assets.rby1_models``) against the files it names."""

import dataclasses
import hashlib
import json
import math
import subprocess
import sys
import warnings
from pathlib import Path
from xml.etree import ElementTree

import pytest

from rby1_lab.assets import rby1_drive_data, rby1_models

URDF_DIR = Path(rby1_models.__file__).parent / "data" / "robots" / "rby1" / "urdf"

M_V13_URDF_SHA256 = "dd86e3548ef4e2e2c57d86f67a3189b69bcef01ce8aa0eab275f9058e4954636"
"""``models/rby1m/urdf/model_v1.3.urdf`` of rby1-sdk v0.10.2 (1ac54c7), the reference commit of the v1.2 copies."""

WRIST_TORQUE_CONSTANT = 0.055
"""Core torque constant of the arm_4 and arm_5 drives [N*m/A], which stand in for the v1.3 wrist."""

WRIST_GEAR_RATIO = 100.0

M_V13_WRIST = {
    # joint: (axis, lower [deg], upper [deg], effort [N*m], velocity [rad/s])
    "arm_4": ("0 0 1", -180.0, 180.0, 31.0, 6.2832),
    "arm_5": ("0 1 0", -50.0, 50.0, 10.0, 6.2832),
    "arm_6": ("1 0 0", -90.0, 90.0, 8.0, 2.0944),
}
"""Wrist joints of ``rby1_m_v1.3.urdf``, both arms: a change of the URDF must be checked against
``rby1_models.M_V13_DRIVE``, whose wrist values are stand-ins chosen for these limits."""

DRIVE_TABLES = tuple(
    field.name for field in dataclasses.fields(rby1_models.DriveTables) if field.name != "unidentified_groups"
)


def _joints(urdf: Path) -> dict[str, ElementTree.Element]:
    return {joint.get("name"): joint for joint in ElementTree.parse(urdf).getroot().findall("joint")}


@pytest.mark.unit
@pytest.mark.kitless
def test_registry_imports_without_isaac_lab():
    # the retargeting tools read the registry: an import of Isaac Lab here would make them need it
    code = "\n".join(
        (
            "import json, sys",
            "import rby1_lab.assets.rby1_models",
            "heavy = {'isaaclab', 'isaacsim', 'omni', 'torch', 'warp', 'numpy'}",
            "print(json.dumps(sorted(m for m in sys.modules if m.split('.')[0] in heavy)))",
        )
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, timeout=120)
    assert json.loads(result.stdout.splitlines()[-1]) == []


@pytest.mark.unit
def test_every_model_names_its_shipped_urdf():
    assert set(rby1_models.MODELS) == {"m_v1.2", "m_v1.3"}
    assert rby1_models.DEFAULT_MODEL is rby1_models.MODELS["m_v1.2"]
    for key, model in rby1_models.MODELS.items():
        assert model.key == key and (model.name, f"m_{model.version}") == ("M", key)
        urdf = URDF_DIR / model.urdf_file
        assert urdf.is_file(), urdf
        assert rby1_models.registered_model(urdf) is model
        assert rby1_models.model_for_urdf(urdf) is model
    files = [model.urdf_file for model in rby1_models.MODELS.values()]
    usd_files = [model.planar_usd_file for model in rby1_models.MODELS.values()]
    assert len(set(files)) == len(files) and len(set(usd_files)) == len(usd_files)
    # every registered copy has its core ranges listed, so no tool warns about it
    listed = json.loads((URDF_DIR / "core_joint_limits.json").read_text())["limits"]
    assert set(files) <= set(listed)


@pytest.mark.unit
def test_v13_urdf_is_the_sdk_file():
    urdf = URDF_DIR / rby1_models.M_V13.urdf_file
    assert hashlib.sha256(urdf.read_bytes()).hexdigest() == M_V13_URDF_SHA256


@pytest.mark.unit
def test_unregistered_urdf_uses_the_default_model_with_one_warning(tmp_path):
    other = tmp_path / "model_v1.3.urdf"
    other.write_bytes((URDF_DIR / rby1_models.M_V13.urdf_file).read_bytes())
    assert rby1_models.registered_model(other) is None
    assert rby1_models.registered_model(URDF_DIR / "rby1_a_v1.2.urdf") is None
    with pytest.warns(UserWarning, match=r"model_v1\.3\.urdf is not the URDF copy of a registered model.*m_v1\.2"):
        assert rby1_models.model_for_urdf(other) is rby1_models.DEFAULT_MODEL
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert rby1_models.model_for_urdf(other) is rby1_models.DEFAULT_MODEL


@pytest.mark.unit
def test_v12_tables_are_the_drive_data_module():
    drive = rby1_models.M_V12.drive
    assert drive.rotor_inertia is rby1_drive_data.ROTOR_INERTIA
    assert drive.coulomb_friction is rby1_drive_data.COULOMB_FRICTION
    assert drive.viscous_friction is rby1_drive_data.VISCOUS_FRICTION
    assert drive.current_limit_a is rby1_drive_data.CURRENT_LIMIT_A
    assert drive.drive_peak_torque is rby1_drive_data.DRIVE_PEAK_TORQUE
    assert drive.repeated_peak_torque is rby1_drive_data.REPEATED_PEAK_TORQUE
    assert drive.gravity_share is rby1_drive_data.GRAVITY_SHARE
    assert drive.dance_effort_limit is rby1_drive_data.DANCE_EFFORT_LIMIT
    assert drive.servo_stiffness is rby1_drive_data.SERVO_STIFFNESS
    assert drive.servo_damping is rby1_drive_data.SERVO_DAMPING
    assert drive.unidentified_groups == ()


@pytest.mark.unit
def test_v13_tables_differ_from_v12_in_the_wrist_only():
    v12, v13 = rby1_models.M_V12.drive, rby1_models.M_V13.drive
    wrist = {"arm_wrist", "arm_wrist_roll"}
    assert set(v13.unidentified_groups) == wrist
    for table in DRIVE_TABLES:
        old, new = getattr(v12, table), getattr(v13, table)
        if table == "gravity_share":
            assert set(new) == set(old) | {"arm_wrist_roll"}
        else:
            assert set(new) == set(old), table
        changed = {group for group in new if new[group] != old.get(group)}
        assert changed <= wrist, table
        # building the v1.3 tables must leave the v1.2 ones (the drive data module's dicts) as they are
        assert new is not old, table
    assert rby1_drive_data.ROTOR_INERTIA["arm_wrist_roll"] == 0.150
    assert set(rby1_drive_data.SERVO_STIFFNESS) == set(v13.servo_stiffness) == {"arm_wrist_roll"}


@pytest.mark.unit
def test_v13_wrist_roll_stands_in_with_the_wrist_drive():
    drive = rby1_models.M_V13.drive
    for table in ("rotor_inertia", "coulomb_friction", "viscous_friction", "current_limit_a", "drive_peak_torque"):
        values = getattr(drive, table)
        assert values["arm_wrist_roll"] == values["arm_wrist"] == getattr(rby1_models.M_V12.drive, table)["arm_wrist"]
    peak = drive.current_limit_a["arm_wrist_roll"] * WRIST_TORQUE_CONSTANT * WRIST_GEAR_RATIO
    assert drive.drive_peak_torque["arm_wrist_roll"] == pytest.approx(peak, abs=0.05)
    for group in ("arm_wrist", "arm_wrist_roll"):
        assert drive.repeated_peak_torque[group] is None
        left = drive.drive_peak_torque[group] - drive.gravity_share[group]
        assert drive.dance_effort_limit[group] == pytest.approx(left, rel=0.01)
    assert all(
        drive.repeated_peak_torque[group] is not None for group in drive.repeated_peak_torque if "wrist" not in group
    )


@pytest.mark.unit
def test_v13_urdf_wrist_is_the_one_the_stand_in_values_assume():
    v12, v13 = (_joints(URDF_DIR / model.urdf_file) for model in (rby1_models.M_V12, rby1_models.M_V13))
    for side in ("right", "left"):
        for joint, (axis, lower, upper, effort, velocity) in M_V13_WRIST.items():
            element = v13[f"{side}_{joint}"]
            limit = element.find("limit")
            assert element.find("axis").get("xyz") == axis
            assert math.degrees(float(limit.get("lower"))) == pytest.approx(lower, abs=1e-3)
            assert math.degrees(float(limit.get("upper"))) == pytest.approx(upper, abs=1e-3)
            assert float(limit.get("effort")) == effort
            assert float(limit.get("velocity")) == pytest.approx(velocity, abs=1e-4)
    # the stand-in current-limit torque is above every wrist gear's limit: the gears bind first
    assert (
        max(effort for _, _, _, effort, _ in M_V13_WRIST.values())
        < rby1_models.M_V13.drive.drive_peak_torque["arm_wrist"]
    )
    # outside the wrist the two versions command the same joints at the same speeds
    speeds = [
        {
            name: joint.find("limit").get("velocity")
            for name, joint in joints.items()
            if "_arm_" in name or "torso" in name
        }
        for joints in (v12, v13)
    ]
    assert speeds[0] == speeds[1] and len(speeds[0]) == 20


@pytest.mark.unit
def test_v13_gravity_share_covers_the_urdf():
    pin = pytest.importorskip("pinocchio")
    import numpy as np

    model = pin.buildModelFromUrdf(str(URDF_DIR / rby1_models.M_V13.urdf_file))
    data = model.createData()
    lower, upper = np.maximum(model.lowerPositionLimit, -np.pi), np.minimum(model.upperPositionLimit, np.pi)
    wrist = [name for name in model.names if re_wrist(name)]
    columns = [model.joints[model.getJointId(name)].idx_v for name in wrist]
    rng = np.random.default_rng(0)
    worst = np.zeros(len(wrist))
    for _ in range(4000):
        gravity = pin.computeGeneralizedGravity(model, data, rng.uniform(lower, upper))
        worst = np.maximum(worst, np.abs(gravity[columns]))
    for name, torque in zip(wrist, worst, strict=True):
        share = rby1_models.M_V13.drive.gravity_share[rby1_drive_data.drive_group(name)]
        assert 0.8 * share < torque < share + 0.05, name


def re_wrist(name: str) -> bool:
    """Whether a joint is one of the arms' wrist joints (arm_4 to arm_6)."""
    return "_arm_" in name and name[-1] in "456"
