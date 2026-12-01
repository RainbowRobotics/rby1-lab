# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""``tools/check_motion_clearance.py``: the gate, joints mapped by name, bundles in policy order, the exit codes and
the link set it shares with the runtime.

Tests that compute distances need rby1-sdk and the repository's robot descriptions (the ``dance_dynamics`` fixtures);
those on a shipped motion need the repository's motions. Each is skipped without them, as in a deploy directory copied
alone to a UPC.
"""

import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest
from test_dance import make_rig

from rby1_reach_runtime import dance_io
from rby1_reach_runtime.dance_contract import load_dance_contract
from rby1_reach_runtime.dance_io import dance_kinematics
from rby1_reach_runtime.dance_session import DanceSafetyConfig

DEPLOY_DIR = Path(__file__).resolve().parents[1]
MOTIONS = DEPLOY_DIR.parent / "src/rby1_lab/assets/data/motions"
SHIPPED_REFERENCE = MOTIONS / "upload_63-77_crisp_v6.npz"
"""Reference of the v15 policy and of the crisp_v6 playback bundle."""
OLD_CRISP_REFERENCE = MOTIONS / "upload_63-77_crisp_v4.npz"
"""Reference of the crisp_v4 playback bundle (installed on robot 1.80), 3.60 cm."""

POLICY_JOINT_ORDER = (
    *(f"torso_{i}" for i in range(6)),
    "left_arm_0",
    "right_arm_0",
    "head_0",
    "left_arm_1",
    "right_arm_1",
    "head_1",
    *(f"{side}_arm_{i}" for i in range(2, 7) for side in ("left", "right")),
)
"""Joint order of a policy bundle (Isaac articulation order), as in dance_upload_63-77_crisp_v15."""


def _load_tool():
    spec = importlib.util.spec_from_file_location(
        "check_motion_clearance", DEPLOY_DIR / "tools/check_motion_clearance.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


tool = _load_tool()


def need(path: Path) -> Path:
    if not path.is_file():
        pytest.skip(f"not in this checkout: {path}")
    return path


def run(capsys, *argv) -> tuple[int, dict | None, str]:
    """Exit code, JSON report (None if nothing was printed) and error output of the tool."""
    code = tool.main([str(arg) for arg in argv])
    captured = capsys.readouterr()
    return code, json.loads(captured.out) if captured.out else None, captured.err


def test_clearance_of_the_shipped_reference(dance_dynamics, capsys):
    motion, robot_model = tool.read_reference(need(SHIPPED_REFERENCE))
    assert robot_model is None
    distances, pairs = tool.clearance(motion, dance_dynamics, tool.robot_joint_names("m"))
    assert len(distances) == len(pairs) == 1311
    nearest = int(np.argmin(distances))
    assert nearest == 200
    assert distances[nearest] == pytest.approx(0.0398, abs=2e-4)
    assert pairs[nearest] == ("link_torso_5", "link_right_arm_5")

    # the default gate: its retargeting --min-distance (4 cm) less the barrier tolerance
    code, report, _ = run(capsys, SHIPPED_REFERENCE)
    assert code == 0
    assert report["threshold_source"] == "motion metadata"
    assert report["threshold_m"] == pytest.approx(0.038)
    assert report["frames_below_threshold"] == 0 and report["pairs_below_threshold"] == []
    assert report["min_distance_m"] == pytest.approx(0.0398)
    assert report["min_at_frame"] == 200 and report["min_at_time_s"] == pytest.approx(2.0)
    assert report["min_pair"] == "link_torso_5-link_right_arm_5"
    assert report["retarget_min_distance_m"] == pytest.approx(0.04)
    assert report["retarget_reported_min_m"] == pytest.approx(0.0398)
    assert report["runtime_stop_m"] == DanceSafetyConfig().min_link_distance

    # the former default, 4 cm, is still there as an option and fails it as before
    code, report, _ = run(capsys, SHIPPED_REFERENCE, "--threshold", "0.04")
    assert code == 1
    assert report["threshold_source"] == "option"
    assert report["frames"] == 1311 and report["frames_below_threshold"] == 56
    assert dict(report["pairs_below_threshold"]) == {
        "link_torso_5-link_right_arm_5": 42,
        "link_torso_5-link_left_arm_5": 14,
    }


def test_old_crisp_reference_fails_its_gate(dance_dynamics, capsys):
    code, report, _ = run(capsys, need(OLD_CRISP_REFERENCE))
    assert code == 1
    assert report["min_distance_m"] == pytest.approx(0.036, abs=2e-4)
    assert report["min_at_frame"] == 17 and report["min_pair"] == "link_torso_4-link_right_arm_5"
    # retargeted for 4 cm like crisp_v6, so the same gate
    assert report["threshold_source"] == "motion metadata"
    assert report["threshold_m"] == pytest.approx(0.038)
    assert report["frames_below_threshold"] > 0


def test_a_smaller_retarget_clearance_gets_the_floor(dance_dynamics, dance_files, tmp_path, capsys):
    metadata = {"args": {"min_distance": "0.03"}, "min_link_distance_m": float("nan")}
    motion = dance_files.write_motion(tmp_path / "motion.npz", dance_files.motion_arrays(frames=3, metadata=metadata))
    _, report, _ = run(capsys, motion)
    assert report["threshold_source"] == "floor"
    assert report["threshold_m"] == pytest.approx(tool.MIN_REFERENCE_CLEARANCE)
    assert report["retarget_min_distance_m"] == pytest.approx(0.03)
    assert report["retarget_reported_min_m"] is None  # NaN is not JSON


@pytest.mark.parametrize(
    ("metadata", "expected", "source"),
    [
        ({"args": {"min_distance": "0.08"}}, 0.078, "motion metadata"),
        ({"args": {"min_distance": "0.04"}}, 0.038, "motion metadata"),
        ({"args": {"min_distance": 0.045}}, 0.043, "motion metadata"),
        ({"args": {"min_distance": "0.03"}}, 0.038, "floor"),
        ({"args": {"min_distance": "four"}}, 0.038, "floor"),
        ({"args": {"min_distance": "nan"}}, 0.038, "floor"),
        ({"args": {"min_distance": None}}, 0.038, "floor"),
        ({"args": ["0.08"]}, 0.038, "floor"),
        ({"args": {}}, 0.038, "floor"),
        ({}, 0.038, "floor"),
    ],
)
def test_gate_is_the_retarget_clearance_less_the_barrier_tolerance(metadata, expected, source):
    threshold, threshold_source = tool.gate(metadata)
    assert threshold == pytest.approx(expected) and threshold_source == source
    assert tool.gate(metadata, 0.05) == (0.05, "option")


def test_clearance_maps_joints_by_name(dance_dynamics, dance_files, tmp_path):
    arrays = dance_files.motion_arrays(frames=3)
    names = [str(name) for name in arrays["dof_names"]]
    order = np.random.default_rng(3).permutation(len(names))
    assert not np.array_equal(order, np.arange(len(names)))
    shuffled = dict(arrays)
    shuffled["dof_names"] = arrays["dof_names"][order]
    shuffled["dof_positions"] = arrays["dof_positions"][:, order]
    shuffled["dof_velocities"] = arrays["dof_velocities"][:, order]
    path = dance_files.write_motion(tmp_path / "shuffled.npz", shuffled)

    robot_joints = tool.robot_joint_names("m")
    motion, _ = tool.read_reference(path)
    distances, pairs = tool.clearance(motion, dance_dynamics, robot_joints)

    kinematics = dance_kinematics(dance_dynamics, robot_joints)
    assert len(distances) == 3
    for k in range(3):
        q = np.zeros(len(robot_joints))
        for name in dance_files.joint_names:
            q[robot_joints.index(name)] = arrays["dof_positions"][k, names.index(name)]
        distance, a, b = kinematics.nearest_links(q)
        assert distances[k] == pytest.approx(distance, abs=1e-12) and pairs[k] == (a, b)


def test_bundle_in_policy_order_is_read_in_robot_order(dance_dynamics, dance_files, tmp_path, capsys):
    bundle = dance_files.write_playback_bundle(tmp_path / "bundle")
    raw = json.loads((bundle / "contract.json").read_text())
    control = raw["control"]
    old = control.pop("joint_names")
    to_policy = [old.index(name) for name in POLICY_JOINT_ORDER]
    for key, value in control.items():
        if isinstance(value, list) and len(value) == len(old):  # the per-joint arrays
            control[key] = [value[i] for i in to_policy]
    control["joint_names"] = list(POLICY_JOINT_ORDER)
    (bundle / "contract.json").write_text(json.dumps(raw, indent=2))
    contract = load_dance_contract(bundle)
    assert contract.joint_names == POLICY_JOINT_ORDER

    robot_joints = tool.robot_joint_names("m")
    from_bundle, robot_model = tool.read_reference(bundle)
    alone, _ = tool.read_reference(bundle / "motion.npz")
    assert robot_model == "m"
    # the contract's own copy is in policy order: taken as robot order it would put other joints in place
    assert not np.array_equal(contract.load_motion().joint_pos, from_bundle.joint_pos)
    np.testing.assert_array_equal(from_bundle.joint_pos, alone.joint_pos)
    distances, pairs = tool.clearance(from_bundle, dance_dynamics, robot_joints)
    expected, expected_pairs = tool.clearance(alone, dance_dynamics, robot_joints)
    np.testing.assert_array_equal(distances, expected)
    assert pairs == expected_pairs

    # the synthetic motion swings about the zero posture, where the arm_5 capsules overlap the torso
    code, report, _ = run(capsys, bundle)
    assert code == 1 and report["frames"] == report["frames_below_threshold"] == len(expected)
    assert report["min_distance_m"] == pytest.approx(expected.min(), abs=1e-4)


def test_cannot_check_returns_2(dance_files, tmp_path, capsys, monkeypatch):
    motion = dance_files.write_motion(tmp_path / "motion.npz")

    code, report, error = run(capsys, motion, "--urdf", tmp_path / "nowhere.urdf")
    assert code == 2 and report is None and "nowhere.urdf" in error

    code, report, error = run(capsys, tmp_path / "missing.npz")
    assert code == 2 and report is None and "missing.npz" in error

    # a NaN gate would pass any motion; 0 and below are accepted as before (the URDF check is the next to refuse)
    with pytest.raises(SystemExit) as exit_info:
        tool.main([str(motion), "--threshold", "nan"])
    assert exit_info.value.code == 2 and "--threshold" in capsys.readouterr().err
    for threshold in ("0", "-0.01"):
        code, report, error = run(capsys, motion, "--threshold", threshold, "--urdf", tmp_path / "nowhere.urdf")
        assert code == 2 and report is None and "nowhere.urdf" in error

    bundle = dance_files.write_playback_bundle(tmp_path / "bundle")
    with open(bundle / "motion.npz", "ab") as file:
        file.write(b"\0")
    code, report, error = run(capsys, bundle)
    assert code == 2 and report is None and "checksum" in error

    bundle = dance_files.write_playback_bundle(tmp_path / "bundle_x")
    raw = json.loads((bundle / "contract.json").read_text())
    raw["robot"]["model"] = "x"
    (bundle / "contract.json").write_text(json.dumps(raw, indent=2))
    code, report, error = run(capsys, bundle)
    assert code == 2 and report is None and "'x'" in error and "--robot-model" in error

    # without rby1-sdk (the URDF check comes first, so give it a file)
    monkeypatch.setitem(sys.modules, "rby1_sdk", None)
    code, report, error = run(capsys, motion, "--urdf", motion)
    assert code == 2 and report is None and "rby1-sdk" in error


def test_cannot_check_a_description_of_another_model(dance_files, tmp_path, capsys):
    pytest.importorskip("rby1_sdk")
    urdf_a = need(tool.URDF_DIR / "rby1_a_v1.2.urdf")
    motion = dance_files.write_motion(tmp_path / "motion.npz")
    code, report, error = run(capsys, motion, "--urdf", urdf_a)  # a Model A description for the default Model M
    assert code == 2 and report is None and str(urdf_a) in error and "--robot-model" in error


def test_cannot_check_a_description_without_collision_shapes(dance_dynamics, dance_files, tmp_path, capsys):
    # a visual-only description gives no link pair at all, which must not read as clearance
    urdf = tmp_path / "no_collision.urdf"
    text = need(tool.URDF_DIR / "rby1_m_v1.2.urdf").read_text()
    urdf.write_text(re.sub(r"<collision\b.*?</collision>", "", text, flags=re.DOTALL))
    assert "<collision" not in urdf.read_text()
    motion = dance_files.write_motion(tmp_path / "motion.npz")
    code, report, error = run(capsys, motion, "--urdf", urdf)
    assert code == 2 and report is None and str(urdf) in error and "has no collision shapes" in error


def test_model_a_is_supported(dance_dynamics_a, dance_files, tmp_path, capsys):
    motion_path = dance_files.write_motion(tmp_path / "motion.npz")
    robot_joints = tool.robot_joint_names("a")
    assert len(robot_joints) == 24
    motion, _ = tool.read_reference(motion_path)
    distances, _ = tool.clearance(motion, dance_dynamics_a, robot_joints)

    code, report, _ = run(capsys, motion_path, "--robot-model", "a")
    assert report["frames"] == len(motion.joint_pos) == len(distances)
    assert report["min_distance_m"] == pytest.approx(distances.min(), abs=1e-4)
    assert report["threshold_source"] == "floor"  # no retargeting metadata
    # about the zero posture the arm_5 capsules overlap the torso
    assert code == 1 and report["frames_below_threshold"] == len(distances)


def test_robot_joint_order_is_the_sdk_models():
    rby1_sdk = pytest.importorskip("rby1_sdk")
    for model in tool.WHEELS:
        assert tool.robot_joint_names(model) == tuple(getattr(rby1_sdk, f"Model_{model.upper()}")().robot_joint_names)


def test_clearance_tool_uses_the_runtime_link_set(dance_bundle, dance_dynamics, tmp_path, monkeypatch):
    # every pair of the v1.2 collision model has an arm link, so distances alone would not show two link sets
    # drifting apart: both sides must build their model with the one function
    built = []

    def spy(dynamics, robot_joint_names):
        built.append(tuple(robot_joint_names))
        return dance_kinematics(dynamics, robot_joint_names)

    monkeypatch.setattr(dance_io, "dance_kinematics", spy)
    monkeypatch.setattr(tool, "dance_kinematics", spy)

    rig = make_rig(dance_bundle, dance_dynamics, tmp_path)
    runtime = rig.session.kinematics
    assert runtime is not None
    motion, _ = tool.read_reference(dance_bundle)
    step = 300  # five frames of the 1201 of the test motion
    distances, pairs = tool.clearance(motion, dance_dynamics, tool.robot_joint_names("m"), step=step)
    assert len(distances) == 5
    assert built == [tuple(rig.io.robot_joint_names), tool.robot_joint_names("m")]

    reference = rig.contract.load_motion().joint_pos
    q = np.zeros(len(rig.io.robot_joint_names))
    for i, k in enumerate(range(0, len(reference), step)):
        q[rig.io.dance_ids] = reference[k]
        distance, a, b = runtime.nearest_links(q)
        assert distances[i] == pytest.approx(distance, abs=1e-12) and pairs[i] == (a, b)
