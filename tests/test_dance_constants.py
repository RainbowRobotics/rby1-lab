# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Values the dance task and the robot runtime keep apart and must agree on.

The runtime is installed on the robot's UPC on its own, so it keeps its own literals; these tests tie them to the
task's. The runtime is imported from ``deploy/`` without the robot SDK. The drive data of the tools and the simulated
actuators comes from one module, ``rby1_lab.assets.rby1_drive_data``; these tests tie its users to it.
"""

import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from isaaclab.utils.string import resolve_matching_names_values

from rby1_lab.assets import rby1_drive_data, rby1_models
from rby1_lab.assets.robots import RBY1_M_PLANAR_DANCE_CFG, RBY1_M_V13_PLANAR_DANCE_CFG
from rby1_lab.tasks.dance.config.rby1 import dance_env_cfg
from rby1_lab.tasks.dance.config.rby1.dance_env_cfg import RBY1MDanceEnvCfg, RBY1MV13DanceEnvCfg

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEPLOY_DIR = PROJECT_ROOT / "deploy"
TOOLS_DANCE_DIR = PROJECT_ROOT / "tools" / "dance"
V15_CONTRACT = DEPLOY_DIR / "bundles" / "dance_upload_63-77_crisp_v15" / "contract.json"

sys.path.insert(0, str(TOOLS_DANCE_DIR))

DANCE_GRAVITY_SHARE = {
    "torso_lower": 145.0,
    "torso_upper": 10.0,
    "arm_shoulder": 8.0,
    "arm_elbow": 12.0,
    "arm_wrist": 2.0,
    "arm_wrist_roll": 0.0,
    "head": 0.0,
}
"""Gravity torque the robot's controller spends from each dance group's drive current [N*m] (torso_1, torso_4, arm_0,
arm_3, arm_5; none on arm_6 and the head), kept here apart from ``rby1_drive_data.GRAVITY_SHARE`` so that a change of
the simulated effort limits has to be made on purpose in both places."""

PRE_DRIVE_DATA_DANCE_OVERRIDES = (
    "env.scene.robot.actuators.arm_wrist_roll.armature=0.303734",
    "env.scene.robot.actuators.arm_wrist_roll.friction=4.03049",
    "env.scene.robot.actuators.arm_wrist_roll.dynamic_friction=4.03049",
    "env.scene.robot.actuators.arm_wrist_roll.viscous_friction=3.13564",
    "env.scene.robot.actuators.arm_wrist_roll.stiffness=13882.5",
    "env.scene.robot.actuators.arm_wrist_roll.damping=15.2",
    "env.scene.robot.actuators.arm_wrist_roll.joint_effort_limit=44.0",
    "env.scene.robot.actuators.head.joint_effort_limit=70.0",
)
"""Task overrides that give the dance the arm_wrist_roll and head actuators it had until 2026-12-02 (the values of
``RBY1_M_PLANAR_CFG``; the other groups already took the drive data then). Appended to the overrides of
``scripts/evaluate_dance.py``, they give the before side of an A/B evaluation of these two groups' drive data. They do
not give the plant of v15 and earlier, which simulated every group with the values of ``RBY1_M_PLANAR_CFG``."""

ARM6_TORQUE_CONSTANT = 0.0414
"""Corrected core torque constant of the arm_6 drive [N*m/A] (core dev 4cea75c)."""

ARM6_OLD_TORQUE_CONSTANT = 0.0837
"""arm_6 torque constant of the cores before it [N*m/A], the old core units of ``rby1.py``."""

ARM6_GEAR_RATIO = 200.0
"""Gear ratio of the arm_6 roll drive."""

URDF_EFFORT = {
    "torso_lower": 647.0,
    "torso_upper": 232.3,
    "arm_shoulder": 110.0,
    "arm_elbow": 54.0,
    "arm_wrist": 31.0,
    "arm_wrist_roll": 31.0,
    "head": 31.0,
}
"""URDF effort of each group in ``rby1_m_v1.2.urdf`` (rby1-sdk measured-mass URDF), the gear's momentary peak
rating that the retargeting and the motion checks limit to: a change of the URDF must be checked against the drive
tables."""


@pytest.mark.unit
def test_runtime_base_stops_match_the_training_terminations(monkeypatch):
    monkeypatch.syspath_prepend(str(DEPLOY_DIR))
    from rby1_reach_runtime.dance_session import DanceSafetyConfig

    # a robot run stops where a training episode ends: a stricter stop ends runs the policy would recover from,
    # a looser one lets the base go where the policy was never trained
    termination = RBY1MDanceEnvCfg().terminations.base_pose_error.params
    safety = DanceSafetyConfig()
    assert safety.max_base_position_error == termination["max_position_error"]
    assert safety.max_base_yaw_error == termination["max_yaw_error"]


def _load_by_path(path: Path):
    """A deployment tool as a module, loaded from its file (the tools are scripts, not a package)."""
    spec = importlib.util.spec_from_file_location(f"_tool_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _per_joint(table: dict, names) -> dict[str, object]:
    """Value of each named joint in a table keyed by joint name patterns, resolved the way the dance task does."""
    _, matched, values = resolve_matching_names_values(table, list(names))
    return dict(zip(matched, values, strict=True))


def _dance_joint_names() -> tuple[str, ...]:
    from motion_io import JOINT_NAMES

    return JOINT_NAMES


@pytest.mark.unit
@pytest.mark.kitless
def test_drive_data_imports_without_isaac_lab():
    # the retargeting tools and the checks run without Isaac Lab: an import of it here would make them need it
    code = "\n".join(
        (
            "import json, sys",
            f"sys.path.insert(0, {str(TOOLS_DANCE_DIR)!r})",
            "import rby1_lab.assets.rby1_drive_data",
            "import motion_io",
            "heavy = {'isaaclab', 'isaacsim', 'omni', 'torch', 'warp'}",
            "print(json.dumps(sorted(m for m in sys.modules if m.split('.')[0] in heavy)))",
        )
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, timeout=120)
    assert json.loads(result.stdout.splitlines()[-1]) == []


@pytest.mark.unit
def test_dance_actuators_are_the_drive_tables():
    from rby1_lab.assets.robots import RBY1_M_PLANAR_CFG

    actuators = dict(RBY1_M_PLANAR_DANCE_CFG.actuators)
    # a group name that is misspelt on either side cannot be skipped silently
    assert set(rby1_drive_data.DRIVE_GROUPS) == set(actuators) - {"base_planar"}
    gain_tables = {"stiffness": rby1_drive_data.SERVO_STIFFNESS, "damping": rby1_drive_data.SERVO_DAMPING}
    assert set(rby1_drive_data.SERVO_STIFFNESS) == set(rby1_drive_data.SERVO_DAMPING)
    assert set(rby1_drive_data.SERVO_STIFFNESS) <= set(rby1_drive_data.DRIVE_GROUPS)
    names = _dance_joint_names()
    for group in rby1_drive_data.DRIVE_GROUPS:
        cfg = actuators[group]
        driven = {name for name in names if any(re.fullmatch(expr, name) for expr in cfg.joint_names_expr)}
        assert driven == {name for name in names if rby1_drive_data.drive_group(name) == group}, group
        built = {field: getattr(cfg, field) for field in ("armature", "friction", "dynamic_friction")}
        built |= {field: getattr(cfg, field) for field in ("viscous_friction", "joint_effort_limit", *gain_tables)}
        # the servo gains of a group the drive data leaves out are the stiff profile of the planar robot
        general = RBY1_M_PLANAR_CFG.actuators[group]
        tables = {
            "armature": rby1_drive_data.ROTOR_INERTIA[group],
            "friction": rby1_drive_data.COULOMB_FRICTION[group],
            "dynamic_friction": rby1_drive_data.COULOMB_FRICTION[group],
            "viscous_friction": rby1_drive_data.VISCOUS_FRICTION[group],
            "joint_effort_limit": rby1_drive_data.DANCE_EFFORT_LIMIT[group],
            **{field: table.get(group, getattr(general, field)) for field, table in gain_tables.items()},
        }
        assert built == tables, group


@pytest.mark.unit
def test_arm6_drive_data_is_in_the_corrected_torque_constant_units():
    from rby1_lab.assets.robots import RBY1_M_PLANAR_CFG

    # user decision 2026-12-01: the values of the general profile, which keeps the old core units of rby1.py, scaled
    # to the corrected torque constant; the servo gains turn position error into current, so they scale too
    general = RBY1_M_PLANAR_CFG.actuators["arm_wrist_roll"]
    scale = ARM6_TORQUE_CONSTANT / ARM6_OLD_TORQUE_CONSTANT
    group = "arm_wrist_roll"
    assert rby1_drive_data.ROTOR_INERTIA[group] == pytest.approx(general.armature * scale, abs=5e-3)
    assert rby1_drive_data.COULOMB_FRICTION[group] == pytest.approx(general.friction * scale, abs=5e-3)
    assert rby1_drive_data.VISCOUS_FRICTION[group] == pytest.approx(general.viscous_friction * scale, abs=5e-3)
    assert rby1_drive_data.SERVO_STIFFNESS[group] == pytest.approx(general.stiffness * scale, rel=5e-4)
    assert rby1_drive_data.SERVO_DAMPING[group] == pytest.approx(general.damping * scale, rel=5e-4)
    peak = rby1_drive_data.CURRENT_LIMIT_A[group] * ARM6_TORQUE_CONSTANT * ARM6_GEAR_RATIO
    assert rby1_drive_data.DRIVE_PEAK_TORQUE[group] == pytest.approx(peak, abs=0.05)
    assert rby1_drive_data.DANCE_EFFORT_LIMIT[group] == rby1_drive_data.DRIVE_PEAK_TORQUE[group]
    # the damping ratio of the general profile is kept: damping, stiffness and rotor inertia scale alike
    ratio = general.damping / (general.stiffness * general.armature) ** 0.5
    real = rby1_drive_data.SERVO_DAMPING[group]
    real /= (rby1_drive_data.SERVO_STIFFNESS[group] * rby1_drive_data.ROTOR_INERTIA[group]) ** 0.5
    assert real == pytest.approx(ratio, rel=5e-3)


@pytest.mark.unit
def test_motion_io_tables_come_from_the_drive_data():
    import motion_io

    # one module object: the fallback import path of motion_io must not load a second copy
    assert motion_io.rby1_drive_data is rby1_drive_data
    by_group = {
        "REPEATED_PEAK_TORQUE": rby1_drive_data.REPEATED_PEAK_TORQUE,
        "DRIVE_PEAK_TORQUE": rby1_drive_data.DRIVE_PEAK_TORQUE,
        "DRIVE_ROTOR_INERTIA": rby1_drive_data.ROTOR_INERTIA,
    }
    for name in motion_io.JOINT_NAMES:
        group = rby1_drive_data.drive_group(name)
        for table, values in by_group.items():
            assert motion_io.joint_value(getattr(motion_io, table), name) == values[group], (table, name)
        friction = (rby1_drive_data.COULOMB_FRICTION[group], rby1_drive_data.VISCOUS_FRICTION[group])
        assert motion_io.joint_value(motion_io.DRIVE_FRICTION, name) == friction, name
        assert motion_io.repeated_peak_torque(name) == rby1_drive_data.REPEATED_PEAK_TORQUE[group]
        assert motion_io.drive_peak_torque(name) == rby1_drive_data.DRIVE_PEAK_TORQUE[group]


@pytest.mark.unit
def test_simulated_effort_limits_stay_under_the_drive_limits():
    peak, effort = rby1_drive_data.DRIVE_PEAK_TORQUE, rby1_drive_data.DANCE_EFFORT_LIMIT
    for group in rby1_drive_data.DRIVE_GROUPS:
        # the controller's gravity compensation spends its share of the drive's current
        left = peak[group] - rby1_drive_data.GRAVITY_SHARE.get(group, 0.0)
        assert effort[group] <= peak[group], group
        assert abs(effort[group] - left) <= 0.01 * peak[group], group
    actuators = RBY1_M_PLANAR_DANCE_CFG.actuators
    above = {group for group in rby1_drive_data.DRIVE_GROUPS if actuators[group].joint_effort_limit > peak[group]}
    assert above == set()


@pytest.mark.unit
def test_dance_effort_limits_follow_the_drive_limits():
    from motion_io import drive_peak_torque

    # per joint, as the simulation applies them: the drive's current-limit torque less the gravity its controller
    # compensates from the same current; within -0.5 (arm_3 is 0.1 above) and +2 N*m (rounding down)
    assert set(DANCE_GRAVITY_SHARE) == set(rby1_drive_data.DRIVE_GROUPS)
    shares = {group: rby1_drive_data.GRAVITY_SHARE.get(group, 0.0) for group in DANCE_GRAVITY_SHARE}
    assert shares == DANCE_GRAVITY_SHARE
    actuators = {group: cfg for group, cfg in RBY1_M_PLANAR_DANCE_CFG.actuators.items() if group != "base_planar"}
    matched = set()
    for name in _dance_joint_names():
        groups = [
            group
            for group, cfg in actuators.items()
            if any(re.fullmatch(expression, name) for expression in cfg.joint_names_expr)
        ]
        assert len(groups) == 1, (name, groups)
        group = groups[0]
        matched.add(group)
        limit = actuators[group].joint_effort_limit
        limit = limit[name] if isinstance(limit, dict) else limit
        left = drive_peak_torque(name) - DANCE_GRAVITY_SHARE[group]
        assert -0.5 <= left - limit <= 2.0, (name, left, limit)
    assert matched == set(DANCE_GRAVITY_SHARE)


@pytest.mark.unit
def test_dance_robot_is_simulated_without_gravity():
    from isaaclab_physx.sim.schemas import PhysxRigidBodyCfg

    from rby1_lab.assets.robots import RBY1_M_HIGH_PD_CFG, RBY1_M_PLANAR_CFG

    def gravity_settings(cfg) -> list[bool]:
        props = cfg.spawn.rigid_props
        props = props if isinstance(props, list | tuple) else [props]
        return [prop.disable_gravity for prop in props if isinstance(prop, PhysxRigidBodyCfg)]

    # the dance's effort limits leave gravity out, so the configuration itself carries gravity off
    for cfg in (RBY1_M_PLANAR_DANCE_CFG, RBY1MDanceEnvCfg().scene.robot):
        settings = gravity_settings(cfg)
        assert settings and all(settings)
    # the configurations it derives from keep gravity on
    for cfg in (RBY1_M_PLANAR_CFG, RBY1_M_HIGH_PD_CFG):
        assert gravity_settings(cfg) == [False]


@pytest.mark.unit
def test_pre_drive_data_dance_actuators_come_back_by_overrides():
    from isaaclab_tasks.utils import resolve_task_config

    import rby1_lab.tasks  # noqa: F401
    from rby1_lab.assets.robots import RBY1_M_PLANAR_CFG

    # env.* overrides are set on the configuration directly: no simulator and no Hydra run (no outputs/ directory)
    overrides = ["env.seed=0", *PRE_DRIVE_DATA_DANCE_OVERRIDES]
    task = "Rby1Lab-Dance-RBY1-M"
    env_cfg, _ = resolve_task_config(task, "rsl_rl_cfg_entry_point", play_mode=True, overrides=overrides)
    assert env_cfg.seed == 0
    resolved = env_cfg.scene.robot.actuators
    # every field the drive data changed in these two groups comes back, and the other groups keep the drive data
    restored = {"arm_wrist_roll", "head"}
    for group, cfg in RBY1_M_PLANAR_DANCE_CFG.actuators.items():
        expected = RBY1_M_PLANAR_CFG.actuators[group] if group in restored else cfg
        assert resolved[group] == expected, group
    # the overrides change the resolved copy, not the module's configuration
    assert RBY1_M_PLANAR_DANCE_CFG.actuators["head"].joint_effort_limit == rby1_drive_data.DANCE_EFFORT_LIMIT["head"]


@pytest.mark.unit
def test_command_limits_are_the_same_everywhere():
    import retarget_dance

    names = _dance_joint_names()
    assert dance_env_cfg.VELOCITY_LIMIT is rby1_drive_data.VELOCITY_LIMIT
    assert dance_env_cfg.ACCELERATION_LIMIT is rby1_drive_data.ACCELERATION_LIMIT
    env_cfg = RBY1MDanceEnvCfg()
    joints, base = env_cfg.actions.joints, env_cfg.actions.base
    ready = _per_joint(RBY1_M_PLANAR_DANCE_CFG.init_state.joint_pos, ("base_x", "base_y", "base_yaw", *names))
    expected = {
        "velocity_limit": _per_joint(joints.velocity_limit, names),
        "urdf_velocity_limit": _per_joint(dance_env_cfg.URDF_VELOCITY_LIMIT, names),
        "acceleration_limit": _per_joint(joints.acceleration_limit, names),
        "default_joint_position": {name: ready[name] for name in names},
    }
    assert expected["velocity_limit"] == _per_joint(rby1_drive_data.VELOCITY_LIMIT, names)
    assert expected["acceleration_limit"] == _per_joint(rby1_drive_data.ACCELERATION_LIMIT, names)

    # the playback bundle tool keeps its own copy (it is installed on the UPC without the task)
    control = _load_by_path(DEPLOY_DIR / "tools" / "make_playback_bundle.py").control_block()
    assert tuple(control["joint_names"]) == names
    for key, values in expected.items():
        assert dict(zip(control["joint_names"], control[key], strict=True)) == pytest.approx(values), key
    assert control["rate"] == joints.stream_rate == dance_env_cfg.STREAM_RATE
    assert control["decision_rate"] == pytest.approx(1.0 / (dance_env_cfg.PHYSICS_DT * dance_env_cfg.DECIMATION))
    assert control["minimum_time"] == joints.minimum_time
    assert control["cutoff_frequency"] == joints.cutoff_frequency
    assert control["max_target_lead"] == joints.max_target_lead
    se2 = control["se2"]
    assert se2["velocity_limit"] == list(base.velocity_limit) == list(dance_env_cfg.BASE_VELOCITY_LIMIT)
    assert se2["acceleration_limit"] == list(base.acceleration_limit) == list(dance_env_cfg.BASE_ACCELERATION_LIMIT)
    assert se2["wheel_speed_limit"] == pytest.approx(base.wheel_speed_limit) == dance_env_cfg.WHEEL_SPEED_LIMIT
    assert se2["wheel_radius"] == base.wheel_radius
    assert se2["mecanum_lever"] == base.mecanum_lever
    assert se2["minimum_time"] == base.minimum_time

    # the retargeter's default acceleration limits are the commanded ones: its (torso, arm, head) group values, each
    # joint at most its commanded limit (arm_3)
    defaults = retarget_dance.build_parser().parse_args(["--keypoints", "k", "--output", "o"])
    retarget = retarget_dance.joint_acceleration_limits(defaults)
    assert tuple(retarget) == tuple(retarget_dance.JOINT_NAMES) and set(retarget) == set(names)
    assert retarget == expected["acceleration_limit"]


@pytest.mark.unit
def test_shipped_v15_contract_has_the_task_command_limits():
    if not V15_CONTRACT.is_file():
        pytest.skip(f"{V15_CONTRACT} is not in this checkout")
    contract = json.loads(V15_CONTRACT.read_text())["control"]
    names = _dance_joint_names()
    joints = RBY1MDanceEnvCfg().actions.joints
    # v15 was trained and exported with 80 rad/s^2 on every arm joint; arm_3 is commanded 60 since 2026-12-09
    v15_arm_3 = {"right_arm_3": 80.0, "left_arm_3": 80.0}
    expected = {
        "velocity_limit": _per_joint(joints.velocity_limit, names),
        "urdf_velocity_limit": _per_joint(dance_env_cfg.URDF_VELOCITY_LIMIT, names),
        "acceleration_limit": {**_per_joint(joints.acceleration_limit, names), **v15_arm_3},
    }
    assert {name: _per_joint(joints.acceleration_limit, names)[name] for name in v15_arm_3} == dict.fromkeys(
        v15_arm_3, 60.0
    )
    # the contract lists the joints in articulation order, its values as the float32 tensors held them
    for key, values in expected.items():
        assert dict(zip(contract["joint_names"], contract[key], strict=True)) == pytest.approx(values, abs=1e-6), key
    control = _load_by_path(DEPLOY_DIR / "tools" / "make_playback_bundle.py").control_block()
    # every value the bundle tool writes today; a key added after v15 is not in its contract
    for key in (set(control) & set(contract)) - {"joint_names", "se2"}:
        if isinstance(control[key], list):
            today = dict(zip(control["joint_names"], control[key], strict=True))
            if key == "acceleration_limit":
                today.update(v15_arm_3)
            assert dict(zip(contract["joint_names"], contract[key], strict=True)) == pytest.approx(today, abs=1e-6), key
        else:
            assert contract[key] == pytest.approx(control[key]), key
    for key, value in control["se2"].items():
        assert contract["se2"][key] == pytest.approx(value), key


@pytest.mark.unit
def test_urdf_figures_match_the_tables():
    from xml.etree import ElementTree

    from motion_io import DEFAULT_URDF, MECANUM_LX_LY, MECANUM_RADIUS, effort_limits

    names = _dance_joint_names()
    root = ElementTree.parse(DEFAULT_URDF).getroot()
    limits = {joint.get("name"): joint.find("limit") for joint in root.findall("joint")}
    velocity = {name: float(limits[name].get("velocity")) for name in names}
    assert velocity == pytest.approx(_per_joint(dance_env_cfg.URDF_VELOCITY_LIMIT, names), abs=1e-4)
    efforts = effort_limits(DEFAULT_URDF)
    for name in names:
        group = rby1_drive_data.drive_group(name)
        assert efforts[name] == URDF_EFFORT[group], name
        # the gear's repeated rating is below its momentary one, which the drive can deliver
        assert rby1_drive_data.REPEATED_PEAK_TORQUE[group] < efforts[name] <= rby1_drive_data.DRIVE_PEAK_TORQUE[group]
    # <mobile params="Lx Ly wheel_radius">
    lx, ly, radius = (float(value) for value in root.find("mobile").get("params").split())
    base = RBY1MDanceEnvCfg().actions.base
    assert lx + ly == pytest.approx(MECANUM_LX_LY) == base.mecanum_lever
    assert radius == MECANUM_RADIUS == base.wheel_radius


@pytest.mark.unit
def test_runtime_analysis_uses_the_drive_current_limits():
    analysis = _load_by_path(DEPLOY_DIR / "tools" / "analyze_dance_run.py")
    if not hasattr(analysis, "DRIVE_CURRENT_LIMIT"):
        pytest.skip("analyze_dance_run.py has no DRIVE_CURRENT_LIMIT table yet")
    for name in _dance_joint_names():
        current = next(value for pattern, value in analysis.DRIVE_CURRENT_LIMIT.items() if re.search(pattern, name))
        assert current == rby1_drive_data.CURRENT_LIMIT_A[rby1_drive_data.drive_group(name)], name


@pytest.mark.unit
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "review of 2026-11-29: the default training motion test_groove_stance.npz has torso_2 at 23.6 rad/s^2 against"
        " the commanded 20; regenerating it changes the training default (owner decision), then remove this marker"
    ),
)
def test_default_training_motion_keeps_to_the_commanded_acceleration():
    names = _dance_joint_names()
    with np.load(dance_env_cfg.MOTION_FILE) as data:
        dof_names = [str(name) for name in data["dof_names"]]
        fps = float(data["fps"])
        positions = data["dof_positions"].astype(np.float64)[:, [dof_names.index(name) for name in names]]
    # interior second differences: the controller's reference generator follows at most the commanded acceleration
    peak = np.abs(np.diff(positions, 2, axis=0)).max(axis=0) * fps**2
    limits = _per_joint(dance_env_cfg.ACCELERATION_LIMIT, names)
    assert {name: round(float(p), 1) for name, p in zip(names, peak, strict=True) if p > limits[name]} == {}


@pytest.mark.unit
def test_playback_tool_matches_the_dance_task(monkeypatch):
    import ast
    import importlib.util

    from isaaclab.utils.string import resolve_matching_names_values

    from rby1_lab.tasks.dance.config.rby1 import dance_env_cfg

    # the playback tool is installed on the UPC without the task, so it keeps its own copy of the task's settings
    monkeypatch.syspath_prepend(str(DEPLOY_DIR))
    spec = importlib.util.spec_from_file_location("_playback_tool", DEPLOY_DIR / "tools" / "make_playback_bundle.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    control = tool.control_block()
    names = control["joint_names"]

    def by_name(table: dict) -> dict:
        # every pattern must name a joint (the ready pose also names the base's); every joint needs a value
        _, matched, values = resolve_matching_names_values(table, [*names, "base_x", "base_y", "base_yaw"])
        found = {name: value for name, value in zip(matched, values, strict=True) if name in names}
        assert set(found) == set(names), sorted(set(names) - set(found))
        return found

    env_cfg = RBY1MDanceEnvCfg()
    joints, base = env_cfg.actions.joints, env_cfg.actions.base
    by_name(dict.fromkeys(joints.joint_names, 0.0))
    per_joint = {
        "velocity_limit": by_name(joints.velocity_limit),
        "urdf_velocity_limit": by_name(dance_env_cfg.URDF_VELOCITY_LIMIT),
        "acceleration_limit": by_name(joints.acceleration_limit),
        "default_joint_position": by_name(env_cfg.scene.robot.init_state.joint_pos),
    }
    for key, values in per_joint.items():
        assert dict(zip(names, control[key], strict=True)) == pytest.approx(values), key
    joint_settings = ("minimum_time", "cutoff_frequency", "max_target_lead")
    se2_lists = ("velocity_limit", "acceleration_limit")
    se2_settings = ("wheel_speed_limit", "wheel_radius", "mecanum_lever", "minimum_time")
    assert control["rate"] == joints.stream_rate == base.stream_rate
    assert control["decision_rate"] == pytest.approx(1.0 / (env_cfg.sim.dt * env_cfg.decimation))
    for key in joint_settings:
        assert control[key] == getattr(joints, key), key
    se2 = control["se2"]
    for key in se2_lists:
        assert se2[key] == list(getattr(base, key)), key
    for key in se2_settings:
        assert se2[key] == pytest.approx(getattr(base, key)), key

    # the hold times are the runtime's, not the task's: the policy exporter keeps them as module constants
    exporter = ast.parse((DEPLOY_DIR.parent / "scripts" / "export_dance_policy.py").read_text())
    constants = {
        target.id: node.value.value
        for node in exporter.body
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant)
        for target in node.targets
        if isinstance(target, ast.Name)
    }
    assert control["control_hold_time"] == constants["CONTROL_HOLD_TIME"]
    assert se2["hold_time"] == constants["SE2_HOLD_TIME"]

    # a setting added to the tool without a counterpart here would go unchecked
    compared = {"rate", "decision_rate", "joint_names", "control_hold_time", "se2"}
    assert set(control) == {*compared, *per_joint, *joint_settings}
    assert set(se2) == {"hold_time", *se2_lists, *se2_settings}


@pytest.mark.unit
def test_retarget_torque_limit_counts_the_drive_data_of_the_checks():
    import motion_io
    from retarget_dance import JointTorqueLimit, reduced_model

    # the retargeter's in-IK torque limit and the motion checks must bound the same drive torque
    names = list(motion_io.JOINT_NAMES)
    _, model = reduced_model(motion_io.DEFAULT_URDF)
    limit = JointTorqueLimit(model, [model.getJointId(name) for name in names], names, margin=0.0)
    checks = dict(zip(("rotor", "coulomb", "viscous"), motion_io.drive_parameters(names), strict=True))
    tables = {
        "rotor": rby1_drive_data.ROTOR_INERTIA,
        "coulomb": rby1_drive_data.COULOMB_FRICTION,
        "viscous": rby1_drive_data.VISCOUS_FRICTION,
    }
    for key, table in tables.items():
        by_group = [table[rby1_drive_data.drive_group(name)] for name in names]
        assert getattr(limit, key).tolist() == checks[key].tolist() == by_group, key
    peak = [rby1_drive_data.DRIVE_PEAK_TORQUE[rby1_drive_data.drive_group(name)] for name in names]
    assert limit.drive.tolist() == peak


@pytest.mark.unit
def test_retarget_defaults_match_the_dance_env():
    import motion_io
    import retarget_dance

    defaults = retarget_dance.build_parser().parse_args(["--keypoints", "k", "--output", "o"])
    # the reference's base path: at the commanded velocity limits, within the commanded acceleration limits (the
    # acceleration defaults are tied in test_command_limits_are_the_same_everywhere)
    assert tuple(defaults.base_velocity) == dance_env_cfg.BASE_VELOCITY_LIMIT
    assert all(
        a <= limit for a, limit in zip(defaults.base_acceleration, dance_env_cfg.BASE_ACCELERATION_LIMIT, strict=True)
    )
    assert defaults.wheel_speed_limit == pytest.approx(dance_env_cfg.WHEEL_SPEED_LIMIT)
    # the base path stage after it (--support-shaping) may use all of the commanded acceleration
    assert motion_io.COMMAND_BASE_ACCELERATION == dance_env_cfg.BASE_ACCELERATION_LIMIT
    # joint speeds: the arms at the commanded limits, which are the URDF's; torso and head below theirs
    names = _dance_joint_names()
    urdf = dict(zip(names, motion_io.joint_limits(motion_io.load_model())[2], strict=True))
    commanded = _per_joint(dance_env_cfg.VELOCITY_LIMIT, names)
    for name in names:
        if "_arm_" in name:
            assert defaults.velocity_scale * urdf[name] == pytest.approx(commanded[name], abs=1e-4), name
        elif name.startswith("torso"):
            assert defaults.torso_velocity_scale * urdf[name] <= commanded[name], name
        else:
            assert defaults.head_velocity <= commanded[name], name


@pytest.mark.unit
def test_ready_pose_matches_the_robot_asset():
    import motion_io

    names = _dance_joint_names()
    ready = _per_joint(RBY1_M_PLANAR_DANCE_CFG.init_state.joint_pos, ("base_x", "base_y", "base_yaw", *names))
    assert {name: motion_io.READY.get(name, 0.0) for name in names} == {name: ready[name] for name in names}
    # a misspelt joint would read as zero above
    assert set(motion_io.READY) <= set(names)


@pytest.mark.unit
def test_retarget_range_margin_is_the_soft_limit_of_task_and_runtime(monkeypatch):
    import motion_io
    import retarget_dance

    monkeypatch.syspath_prepend(str(DEPLOY_DIR))
    from rby1_reach_runtime.dance_session import DanceSafetyConfig

    # the task and the runtime clamp joint targets to the middle of each range; a reference outside it is cut there
    factor = 1.0 - 2.0 * motion_io.JOINT_RANGE_MARGIN_FRACTION
    robot = RBY1MDanceEnvCfg().scene.robot
    assert robot.soft_joint_pos_limit_factor == pytest.approx(factor)
    assert DanceSafetyConfig().joint_limit_factor == pytest.approx(factor)
    assert retarget_dance.build_parser().get_default("range_margin_fraction") == motion_io.JOINT_RANGE_MARGIN_FRACTION
    # a fraction of the same ranges: the retargeter's model (the core's ranges) and the simulated robot's USD
    usd_physics = pytest.importorskip("pxr.UsdPhysics")
    from pxr import Usd

    usd = {}
    stage = Usd.Stage.Open(robot.spawn.usd_path)  # held: its prims expire with it
    for prim in stage.Traverse():
        if prim.IsA(usd_physics.RevoluteJoint):
            joint = usd_physics.RevoluteJoint(prim)
            usd[prim.GetName()] = np.radians([joint.GetLowerLimitAttr().Get(), joint.GetUpperLimitAttr().Get()])
    lower, upper, _ = motion_io.joint_limits(motion_io.load_model())
    for name, low, high in zip(_dance_joint_names(), lower, upper, strict=True):
        np.testing.assert_allclose(usd[name], [low, high], atol=1e-4, err_msg=name)


@pytest.mark.unit
def test_gravity_is_the_task_gravity():
    import motion_io
    import pinocchio as pin
    from retarget_dance import JointTorqueLimit, reduced_model

    from rby1_lab.tasks.dance.mdp.support_reaction import GRAVITY

    # the tools' inverse dynamics (Pinocchio's default, the retargeter's torque limit) and the task's support
    # reaction weigh the robot alike
    default = pin.Model().gravity.linear
    assert motion_io.GRAVITY == GRAVITY == -default[2] and default[0] == default[1] == 0.0
    names = list(motion_io.JOINT_NAMES)
    _, model = reduced_model(motion_io.DEFAULT_URDF)
    limit = JointTorqueLimit(model, [model.getJointId(name) for name in names], names, margin=0.0)
    q = pin.neutral(model)
    for name, value in motion_io.DANCE_STANCE.items():
        q[model.joints[model.getJointId(name)].idx_q] = value
    # the base at rest: the torque limit's tilted gravity is the default one
    link, _ = limit.torques(q, np.zeros(model.nv), np.zeros(model.nv))
    gravity = pin.computeGeneralizedGravity(model, model.createData(), q)[limit.v_index]
    np.testing.assert_allclose(link, gravity, atol=1e-9)


@pytest.mark.unit
def test_runtime_stop_lines_match_the_task_terminations(monkeypatch):
    monkeypatch.syspath_prepend(str(DEPLOY_DIR))
    from rby1_reach_runtime.dance_session import DanceSafetyConfig

    safety = DanceSafetyConfig()
    terminations = RBY1MDanceEnvCfg().terminations
    # the policy learns to keep the links apart down to the distance at which the runtime stops the robot
    assert safety.min_link_distance == dance_env_cfg.SELF_COLLISION_TERMINATION
    assert terminations.self_collision.params["min_distance"] == dance_env_cfg.SELF_COLLISION_TERMINATION
    # training ends where the robot's controller faults; the runtime stops cleanly before it gets there
    fault = terminations.controller_tracking_error.params["max_error"]
    assert fault == pytest.approx(0.2)
    assert 0.0 < safety.max_tracking_error < fault


@pytest.mark.unit
def test_command_velocity_limits_stay_within_the_urdf_limits():
    # the runtime refuses a bundle that commands a joint faster than its URDF limit (dance_contract.py)
    names = _dance_joint_names()
    commanded = _per_joint(dance_env_cfg.VELOCITY_LIMIT, names)
    urdf = _per_joint(dance_env_cfg.URDF_VELOCITY_LIMIT, names)
    assert {name: (commanded[name], urdf[name]) for name in names if commanded[name] > urdf[name]} == {}


@pytest.mark.unit
def test_runtime_wheel_limit_fallbacks_match_the_urdf(monkeypatch):
    from motion_io import MECANUM_LX_LY, MECANUM_RADIUS

    monkeypatch.syspath_prepend(str(DEPLOY_DIR))
    from rby1_reach_runtime.dance_session import limit_wheel_speed

    # a bundle that gives a wheel speed limit without the base's dimensions is limited with the URDF's <mobile>
    # values (tied to motion_io in test_urdf_figures_match_the_tables)
    limit = {"wheel_speed_limit": dance_env_cfg.WHEEL_SPEED_LIMIT}
    explicit = {**limit, "mecanum_lever": MECANUM_LX_LY, "wheel_radius": MECANUM_RADIUS}
    # a translation alone depends on the wheel radius only, a turn on the lever as well
    for se2 in (np.array([1.2, 0.6, 0.0]), np.array([0.1, 0.0, 6.0])):
        scaled = limit_wheel_speed(se2, limit)
        assert not np.allclose(scaled, se2), "the sample must reach the limit"
        np.testing.assert_allclose(scaled, limit_wheel_speed(se2, explicit), rtol=1e-12)


@pytest.mark.unit
def test_support_carriers_are_the_planar_chain_of_the_asset_builder():
    from rby1_lab.tasks.dance.mdp.support_reaction import SUPPORT_CARRIER_BODIES

    # the zero-moment point leaves out exactly the bodies the builder adds under the base (1 kg each, as the
    # task's docstrings say); a renamed or added carrier would otherwise be refused only once Isaac Sim runs
    builder = sys.modules.get("build_rby1_usd")
    if builder is None:
        spec = importlib.util.spec_from_file_location("build_rby1_usd", PROJECT_ROOT / "tools/assets/build_rby1_usd.py")
        builder = importlib.util.module_from_spec(spec)
        # its dataclasses look the module up while it runs, as tests/test_assets.py loads it
        sys.modules["build_rby1_usd"] = builder
        spec.loader.exec_module(builder)
    assert (builder.PLANAR_ROOT_LINK, *builder.PLANAR_DUMMY_BODIES) == SUPPORT_CARRIER_BODIES
    assert builder.PLANAR_DUMMY_MASS == 1.0


@pytest.mark.unit
def test_retarget_clearance_warning_and_reference_gate_share_the_tolerance(monkeypatch):
    import motion_io

    # the tool puts deploy/ on sys.path when it loads: restored after the test
    monkeypatch.setattr(sys, "path", list(sys.path))
    # the retargeter warns below --min-distance less this, check_motion_clearance gates a reference there: one value
    clearance_tool = _load_by_path(DEPLOY_DIR / "tools" / "check_motion_clearance.py")
    assert motion_io.CLEARANCE_TOLERANCE == clearance_tool.BARRIER_TOLERANCE


@pytest.mark.unit
def test_limits_file_of_the_run_analysis_is_the_drive_data(tmp_path, monkeypatch):
    import hashlib

    from motion_io import DEFAULT_URDF, effort_limits

    # the analysis on the robot PC has no drive data of its own for --limits-from: the file the lab tool writes must
    # hold the tables, read back the way the robot PC reads it
    monkeypatch.setattr(sys, "path", list(sys.path))
    output = tmp_path / "limits.json"
    writer = _load_by_path(TOOLS_DANCE_DIR / "write_limits_file.py")
    assert writer.main([str(output)]) == 0
    analysis = _load_by_path(DEPLOY_DIR / "tools" / "analyze_dance_run.py")
    written = json.loads(output.read_text())
    assert list(written) == [*analysis.LIMIT_TABLES, "source"]
    limits = analysis.load_limits(output)
    names = _dance_joint_names()
    efforts = effort_limits(DEFAULT_URDF)
    tables = {
        "gear_repeated_torque": rby1_drive_data.REPEATED_PEAK_TORQUE,
        "drive_peak_torque": rby1_drive_data.DRIVE_PEAK_TORQUE,
        "current_limit": rby1_drive_data.CURRENT_LIMIT_A,
    }
    for key, values in limits.items():
        assert list(values) == list(names), key
    for name in names:
        group = rby1_drive_data.drive_group(name)
        assert limits["gear_peak_torque"][name] == efforts[name] == URDF_EFFORT[group], name
        for key, table in tables.items():
            assert limits[key][name] == table[group], (key, name)
    source = written["source"]
    assert source["urdf"] == DEFAULT_URDF.relative_to(PROJECT_ROOT).as_posix()
    assert source["drive_data_sha256"] == hashlib.sha256(Path(rby1_drive_data.__file__).read_bytes()).hexdigest()
    # the analysis holds the file's model against each record's
    assert analysis.limits_robot_model(output) == "M"
    assert source["robot_model_version"] == "v1.2"
    # --urdf selects another hardware version; one with a gear of unknown rating gets no file (the analysis needs a
    # limit for every joint), which is the writer's error and leaves nothing behind
    v12 = tmp_path / "v12.json"
    assert writer.main([str(v12), "--urdf", str(DEFAULT_URDF)]) == 0
    assert json.loads(v12.read_text()) == written
    v13 = tmp_path / "v13.json"
    assert writer.main([str(v13), "--urdf", str(DEFAULT_URDF.with_name("rby1_m_v1.3.urdf"))]) == 2
    assert not v13.exists()
    with pytest.raises(ValueError, match=r"Model M v1\.3 has no known gear_repeated_torque of left_arm_4"):
        writer.limits_file(DEFAULT_URDF.with_name("rby1_m_v1.3.urdf"))
    # a broken URDF is the writer's error (exit status 2), not a traceback
    broken = tmp_path / "broken.urdf"
    broken.write_text("<robot><joint")
    with pytest.raises(ValueError, match="not valid XML"):
        writer.limits_file(broken)


@pytest.mark.unit
def test_v13_dance_actuators_are_the_v13_drive_tables():
    from rby1_lab.assets.robots import RBY1_M_HIGH_PD_CFG

    drive = rby1_models.M_V13.drive
    v12, v13 = dict(RBY1_M_PLANAR_DANCE_CFG.actuators), dict(RBY1_M_V13_PLANAR_DANCE_CFG.actuators)
    assert set(v13) == set(v12)
    for group in rby1_drive_data.DRIVE_GROUPS:
        cfg = v13[group]
        assert cfg.joint_names_expr == v12[group].joint_names_expr, group
        built = {field: getattr(cfg, field) for field in ("armature", "friction", "dynamic_friction")}
        built |= {field: getattr(cfg, field) for field in ("viscous_friction", "joint_effort_limit")}
        assert built == {
            "armature": drive.rotor_inertia[group],
            "friction": drive.coulomb_friction[group],
            "dynamic_friction": drive.coulomb_friction[group],
            "viscous_friction": drive.viscous_friction[group],
            "joint_effort_limit": drive.dance_effort_limit[group],
        }, group
    # only the wrist differs: every other group is the v1.2 dance actuator, the planar base included
    wrist = {"arm_wrist", "arm_wrist_roll"}
    assert {group for group in v12 if v13[group] != v12[group]} == wrist
    assert set(drive.unidentified_groups) == wrist
    # the stand-in of both wrist groups is the arm_4/arm_5 servo and motor of v1.2, whose drive the v1.3 arm_6 has
    servo = RBY1_M_HIGH_PD_CFG.actuators["arm_wrist"]
    for group in wrist:
        assert (v13[group].stiffness, v13[group].damping) == (servo.stiffness, servo.damping), group
        assert (v13[group].armature, v13[group].friction) == (servo.armature, servo.friction), group
    assert v13["arm_wrist"].joint_effort_limit == v13["arm_wrist_roll"].joint_effort_limit


@pytest.mark.unit
def test_v13_dance_task_is_the_v12_task_on_the_v13_robot():
    from isaaclab_physx.sim.schemas import PhysxRigidBodyCfg

    v12, v13 = RBY1MDanceEnvCfg(), RBY1MV13DanceEnvCfg()
    model = rby1_models.M_V13
    assert Path(v13.scene.robot.spawn.usd_path) == model.planar_usd
    assert model.planar_usd.is_file() and model.urdf.is_file()
    assert v13.scene.robot.actuators == RBY1_M_V13_PLANAR_DANCE_CFG.actuators
    # what the v1.2 task sets on its robot is kept: the prim, the soft limits and gravity carried off
    assert v13.scene.robot.prim_path == v12.scene.robot.prim_path
    assert v13.scene.robot.soft_joint_pos_limit_factor == v12.scene.robot.soft_joint_pos_limit_factor
    assert v13.scene.robot.spawn.rigid_props == v12.scene.robot.spawn.rigid_props
    gravity = [p.disable_gravity for p in v13.scene.robot.spawn.rigid_props if isinstance(p, PhysxRigidBodyCfg)]
    assert gravity == [True]
    assert v13.scene.robot.init_state == v12.scene.robot.init_state
    # the capsules are those of the v1.3 URDF (its registry entry adds the hand capsules); v1.2 keeps its default
    for cfg, urdf in ((v12, None), (v13, str(model.urdf))):
        assert cfg.rewards.self_collision.params.get("urdf") == urdf
        assert cfg.terminations.self_collision.params.get("urdf") == urdf
    assert (v12.commands.motion.robot_model, v13.commands.motion.robot_model) == ("m_v1.2", "m_v1.3")
    # the control contract is one: the joints, their order, the action scales and the command limits
    assert v13.commands.motion.joint_names == v12.commands.motion.joint_names
    assert v13.actions == v12.actions
    assert v13.sim.dt == v12.sim.dt and v13.decimation == v12.decimation


@pytest.mark.unit
def test_dance_task_refuses_the_motion_of_another_model():
    from rby1_lab.tasks.dance.mdp.commands import require_motion_of_model

    def metadata(path) -> dict:
        with np.load(path, allow_pickle=False) as data:
            return json.loads(str(data["metadata"])) if "metadata" in data.files else {}

    files = {
        "m_v1.2": RBY1MDanceEnvCfg().commands.motion.motion_file,
        "m_v1.3": RBY1MV13DanceEnvCfg().commands.motion.motion_file,
    }
    assert Path(files["m_v1.3"]) == dance_env_cfg.M_V13_MOTION_FILE
    for key, path in files.items():
        require_motion_of_model(path, metadata(path), key)
        other = next(k for k in files if k != key)
        with pytest.raises(ValueError, match=f"made for the robot model {re.escape(key)}.*--urdf"):
            require_motion_of_model(path, metadata(path), other)
    # the shipped v1.2 motions were written before the entry existed; the v1.3 one names its model and URDF
    assert "robot_model" not in metadata(files["m_v1.2"])
    record = metadata(files["m_v1.3"])["robot_model"]
    assert record == rby1_models.motion_model_record(rby1_models.M_V13.urdf)
    with pytest.raises(ValueError):
        require_motion_of_model("x.npz", {"robot_model": {"key": "m_v9"}}, "m_v1.2")
