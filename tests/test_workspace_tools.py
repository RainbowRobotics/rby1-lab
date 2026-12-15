# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The workspace tools keep to the joint ranges the robot's core enforces; the gravity-cap tool reads its inputs."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pinocchio as pin
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "tools" / "workspace"))
sys.path.insert(0, str(PROJECT_ROOT / "tools" / "dance"))

URDF_DIR = PROJECT_ROOT / "src/rby1_lab/assets/data/robots/rby1/urdf"


def _joint_range(model: pin.Model, name: str) -> tuple[float, float]:
    index = model.joints[model.getJointId(name)].idx_q
    return float(model.lowerPositionLimit[index]), float(model.upperPositionLimit[index])


@pytest.mark.unit
@pytest.mark.parametrize("robot_model", ["a", "m"])
def test_workspace_loaders_keep_to_the_core_ranges(robot_model, older_core_urdf_dir, monkeypatch):
    from xml.etree import ElementTree

    import build_reach_sequence
    from build_reach_bank import load_urdf
    from build_reach_sequence import kinematic_model

    from rby1_lab.assets.core_joint_limits import core_joint_limits

    monkeypatch.setattr(build_reach_sequence, "URDF_DIR", older_core_urdf_dir)
    urdf = older_core_urdf_dir / f"rby1_{robot_model}_v1.2.urdf"
    core = core_joint_limits(urdf)
    wide_upper = {
        joint.get("name"): float(joint.find("limit").get("upper"))
        for joint in ElementTree.parse(urdf).getroot().findall("joint")
        if joint.get("type") == "revolute"
    }
    bank_model, _ = load_urdf(urdf)
    sequence_model = kinematic_model(robot_model)
    assert core, "the reference URDF is wider than the older core somewhere"
    for name, (lower, upper) in core.items():
        assert wide_upper[name] > upper
        assert _joint_range(bank_model, name) == pytest.approx((lower, upper))
        assert _joint_range(sequence_model, name) == pytest.approx((lower, upper))


@pytest.mark.unit
def test_workspace_loader_narrows_like_the_dance_tools():
    from build_reach_bank import load_urdf
    from motion_io import DEFAULT_URDF, JOINT_NAMES, load_model

    bank_model, dance_model = load_urdf(DEFAULT_URDF)[0], load_model(DEFAULT_URDF)
    for name in JOINT_NAMES:
        assert _joint_range(bank_model, name) == pytest.approx(_joint_range(dance_model, name))


def _ranges_by_the_rule(urdf: Path) -> dict[str, tuple[float, float]]:
    """Revolute ranges [rad] of a URDF narrowed to its entry in core_joint_limits.json, worked out without the shared
    reader so that a change of its rule shows: each end keeps the narrower bound."""
    from xml.etree import ElementTree

    ranges = {
        joint.get("name"): (float(joint.find("limit").get("lower")), float(joint.find("limit").get("upper")))
        for joint in ElementTree.parse(urdf).getroot().findall("joint")
        if joint.get("type") == "revolute"
    }
    core = json.loads((urdf.parent / "core_joint_limits.json").read_text())["limits"][urdf.name]
    for name, (lower, upper) in core.items():
        ranges[name] = (max(ranges[name][0], lower), min(ranges[name][1], upper))
    return ranges


def _check_robot_urdf_loader():
    """``load_urdf_model`` of scripts/check_robot.py, run without the Isaac Lab app the script launches on import, with
    the narrowing helper it imports."""
    import ast
    import importlib
    from xml.etree import ElementTree

    script = ast.parse((PROJECT_ROOT / "scripts" / "check_robot.py").read_text(encoding="utf-8"))
    loader = next(node for node in script.body if isinstance(node, ast.FunctionDef) and node.name == "load_urdf_model")
    (source,) = [
        node.module
        for node in script.body
        if isinstance(node, ast.ImportFrom) and "apply_core_joint_limits" in [alias.name for alias in node.names]
    ]
    namespace = {
        "ElementTree": ElementTree,
        "pin": pin,
        "apply_core_joint_limits": importlib.import_module(source).apply_core_joint_limits,
    }
    exec(compile(ast.Module(body=[loader], type_ignores=[]), "scripts/check_robot.py", "exec"), namespace)
    return source, namespace["load_urdf_model"]


@pytest.mark.unit
@pytest.mark.parametrize("robot_model", ["a", "m"])
def test_every_urdf_loader_narrows_to_the_core_ranges_by_one_rule(robot_model):
    import motion_io
    from build_reach_bank import load_urdf
    from build_reach_sequence import kinematic_model

    from rby1_lab.assets import core_joint_limits as shared

    urdf = URDF_DIR / f"rby1_{robot_model}_v1.2.urdf"
    source, check_robot_loader = _check_robot_urdf_loader()
    assert source == "rby1_lab.assets.core_joint_limits", "check_robot reads the core's ranges with the shared reader"
    models = {
        "build_reach_bank.load_urdf": load_urdf(urdf)[0],
        "build_reach_sequence.kinematic_model": kinematic_model(robot_model),
        "check_robot.load_urdf_model": check_robot_loader(str(urdf)),
    }
    if robot_model == "m":
        # Pinocchio cannot parse Model A's URDF as it is (a limit without effort): the dance tools are Model M only
        models["motion_io.load_model"] = motion_io.load_model(urdf)
    expected = _ranges_by_the_rule(urdf)
    for caller, model in models.items():
        # exact: one rule, so not a rounding apart
        assert {name: _joint_range(model, name) for name in expected} == expected, caller
    # one reader and one cache: the dance tools' wrappers return the shared dict itself
    assert motion_io.core_joint_limits(urdf) is shared.core_joint_limits(urdf)
    assert motion_io.core_limits_listed(urdf) and shared.core_limits_listed(urdf)
    assert motion_io.CORE_LIMITS_FILE == shared.CORE_LIMITS_FILE == "core_joint_limits.json"


@pytest.mark.unit
@pytest.mark.kitless
def test_core_range_reader_needs_only_the_standard_library():
    # the workspace and dance tools run without Isaac Lab, and the reader must not pull the dance tools in either
    code = "\n".join(
        (
            "import json, sys",
            "loaded = set(sys.modules)",
            "import rby1_lab.assets.core_joint_limits",
            "new = {name.split('.')[0] for name in set(sys.modules) - loaded}",
            "print(json.dumps(sorted(new - set(sys.stdlib_module_names) - {'rby1_lab'})))",
        )
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, timeout=120)
    assert json.loads(result.stdout.splitlines()[-1]) == []


@pytest.mark.unit
def test_workspace_tools_do_not_load_the_dance_tools():
    # the reader is in rby1_lab: the workspace tools need neither the dance tools nor their directory on the path
    code = "\n".join(
        (
            "import json, sys",
            f"sys.path.insert(0, {str(PROJECT_ROOT / 'tools' / 'workspace')!r})",
            "import build_reach_bank, build_reach_sequence",
            "dance = str(build_reach_bank.PROJECT_ROOT / 'tools' / 'dance')",
            "print(json.dumps(['motion_io' in sys.modules, dance in sys.path]))",
        )
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, timeout=120)
    assert json.loads(result.stdout.splitlines()[-1]) == [False, False]


@pytest.mark.unit
def test_shipped_reach_bank_needs_no_regeneration_for_the_core_ranges():
    """The bank's own sampling settings draw from the same box with and without the core's ranges.

    The bank keeps ``right_arm_6`` within 1 rad of the work pose, inside the core's +-2.705 rad, so the shipped
    file stays valid; a bank generated from now on records the ranges it used.
    """
    from build_reach_bank import arm_sampling_bounds, load_urdf
    from build_reach_sequence import within_joint_ranges

    with np.load(PROJECT_ROOT / "src/rby1_lab/assets/data/robots/rby1/workspace/reach_bank_m_right.npz") as bank:
        joint_positions = bank["joint_position"].astype(np.float64)
        metadata = json.loads(str(bank["metadata"]))
    urdf = URDF_DIR / f"rby1_{metadata['model']}_v1.2.urdf"
    settings = (metadata["joint_margin"], metadata["limit_factor"], metadata["joint_range"])
    narrowed, _ = load_urdf(urdf)
    for got, wide in zip(
        arm_sampling_bounds(narrowed, *settings),
        arm_sampling_bounds(pin.buildModelFromUrdf(str(urdf)), *settings),
        strict=True,
    ):
        np.testing.assert_array_equal(got, wide)
    assert within_joint_ranges(narrowed, metadata["joint_names"], joint_positions).all()


@pytest.mark.unit
def test_sequence_skips_bank_poses_outside_the_core_ranges(older_core_urdf_dir, monkeypatch):
    import build_reach_sequence
    from build_reach_bank import ARM_JOINT_NAMES, RIGHT_ARM_WORK_POSE
    from build_reach_sequence import kinematic_model, within_joint_ranges

    monkeypatch.setattr(build_reach_sequence, "URDF_DIR", older_core_urdf_dir)
    model = kinematic_model("m")
    beyond_core = list(RIGHT_ARM_WORK_POSE)
    # inside the reference URDF's +-170 deg, outside the older core's +-155 deg
    beyond_core[6] = 2.8
    allowed = within_joint_ranges(model, ARM_JOINT_NAMES, np.array([RIGHT_ARM_WORK_POSE, beyond_core]))
    assert allowed.tolist() == [True, False]


@pytest.mark.unit
def test_sequence_refuses_a_bank_with_no_pose_inside_the_core_ranges(tmp_path, monkeypatch, older_core_urdf_dir):
    import build_reach_sequence
    from build_reach_bank import ARM_JOINT_NAMES, RIGHT_ARM_WORK_POSE

    beyond_core = list(RIGHT_ARM_WORK_POSE)
    beyond_core[6] = 2.8
    upright = np.array([[0.0, 0.0, 0.0, 1.0]] * 2, dtype=np.float32)
    np.savez(
        tmp_path / "reach_bank_m_right.npz",
        position=np.zeros((2, 3), dtype=np.float32),
        quaternion_xyzw=upright,
        nominal_quaternion_xyzw=upright,
        joint_position=np.array([beyond_core, beyond_core], dtype=np.float32),
        metadata=json.dumps({"joint_names": list(ARM_JOINT_NAMES)}),
    )
    monkeypatch.setattr(build_reach_sequence, "BANK_DIR", tmp_path)
    monkeypatch.setattr(build_reach_sequence, "URDF_DIR", older_core_urdf_dir)
    monkeypatch.setattr(sys, "argv", ["build_reach_sequence.py", "--count", "1", "--output", str(tmp_path / "s.npz")])
    with pytest.raises(RuntimeError, match="inside the core's ranges"):
        build_reach_sequence.main()
    assert not (tmp_path / "s.npz").exists()


@pytest.mark.unit
def test_gravity_caps_reads_the_reachable_cells_of_a_gear_workspace_file(tmp_path):
    from build_reach_bank import ARM_JOINT_NAMES, TORSO_READY_POSE
    from gravity_caps import load_poses

    joint_positions = np.arange(21, dtype=np.float64).reshape(3, 7) * 0.01
    path = tmp_path / "gear_workspace.npz"
    np.savez(
        path,
        cells=np.zeros((3, 4)),
        ok=np.array([True, False, True]),
        joint_position=joint_positions,
        metadata=json.dumps({"model": "a", "torso": "ready", "left_arm": "zero"}),
    )
    model, names, poses, fixed = load_poses(path)
    assert (model, names, fixed) == ("a", list(ARM_JOINT_NAMES), TORSO_READY_POSE)
    np.testing.assert_array_equal(poses, joint_positions[[0, 2]])


@pytest.mark.unit
def test_gravity_caps_payload_hangs_at_the_tool_centre_point():
    """A point mass m at the tool centre point adds m * g * J_z (the Jacobian row of that point's height)."""
    from build_reach_bank import ARM_JOINT_NAMES, EE_LINK_NAME, FINGERTIP_DEPTH, RIGHT_ARM_WORK_POSE
    from gravity_caps import max_gravity_torques

    urdf = URDF_DIR / "rby1_m_v1.2.urdf"
    mass = 0.5
    pose = np.array([RIGHT_ARM_WORK_POSE])
    model = pin.buildModelFromUrdf(str(urdf))
    parent = model.frames[model.getFrameId(EE_LINK_NAME)]
    tcp = model.addFrame(
        pin.Frame(
            "tcp",
            parent.parentJoint,
            model.getFrameId(EE_LINK_NAME),
            parent.placement * pin.SE3(np.eye(3), np.array([0.0, 0.0, -FINGERTIP_DEPTH])),
            pin.FrameType.OP_FRAME,
        )
    )
    data = model.createData()
    q = pin.neutral(model)
    idx_q = [model.joints[model.getJointId(name)].idx_q for name in ARM_JOINT_NAMES]
    idx_v = [model.joints[model.getJointId(name)].idx_v for name in ARM_JOINT_NAMES]
    q[idx_q] = pose[0]
    gravity = pin.computeGeneralizedGravity(model, data, q)[idx_v]
    jacobian = pin.computeFrameJacobian(model, data, q, tcp, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
    expected = np.abs(gravity + mass * 9.81 * jacobian[2, idx_v])

    got = max_gravity_torques(urdf, list(ARM_JOINT_NAMES), pose, {}, payload_mass=mass)
    np.testing.assert_allclose(got, expected, atol=1e-9)
    assert max_gravity_torques(urdf, list(ARM_JOINT_NAMES), pose, {}) == pytest.approx(np.abs(gravity))
