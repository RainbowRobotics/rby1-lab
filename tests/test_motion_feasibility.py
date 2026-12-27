# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The feasibility verdict where users meet it: ``tools/dance/motion_feasibility.py``, the retargeter's ``--strict``,
the playback bundle tool's summary line, and the verdict of the shipped crisp_v6 reference.

The crisp_v6 figures are pinned here on purpose: a change of the drive tables, the URDF or the torque formula moves
them, and that change updates them and says so.
"""

import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DANCE_DIR = PROJECT_ROOT / "tools" / "dance"
DEPLOY_DIR = PROJECT_ROOT / "deploy"
MOTIONS = PROJECT_ROOT / "src" / "rby1_lab" / "assets" / "data" / "motions"
CRISP_V6 = MOTIONS / "upload_63-77_crisp_v6.npz"
V15_CONTRACT = DEPLOY_DIR / "bundles" / "dance_upload_63-77_crisp_v15" / "contract.json"

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(TOOLS_DANCE_DIR))

import motion_feasibility  # noqa: E402
import motion_io  # noqa: E402


def _stance(frames: int) -> np.ndarray:
    return np.tile([motion_io.DANCE_STANCE.get(name, 0.0) for name in motion_io.JOINT_NAMES], (frames, 1))


def _write_elbow_motion(path: Path, amplitude: float) -> Path:
    """A 1 s motion at 250 fps: the dance stance with right_arm_3 swinging about -1 rad at 40 rad/s; amplitude 0.075
    rad is 1.2 of its drive's current-limit torque, 0.055 rad 0.9 of it, 0 the still stance."""
    fps, frames = 250.0, 250
    joint_pos = _stance(frames)
    joint_pos[:, motion_io.JOINT_NAMES.index("right_arm_3")] += amplitude * np.sin(40.0 * np.arange(frames) / fps)
    motion_io.write_motion(path, fps, joint_pos, np.zeros((frames, 3)), {"source": "test"})
    return path


def _check(capsys, *argv) -> tuple[int, str, str]:
    """Run the tool's ``main`` in this process; its exit status, stdout and stderr."""
    code = motion_feasibility.main([str(arg) for arg in argv])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


@pytest.mark.unit
def test_tool_reports_the_shipped_crisp_v6_over_its_drive_limit(tmp_path, capsys):
    before = CRISP_V6.read_bytes()
    out_json = tmp_path / "crisp_v6_feasibility.json"
    code, out, _ = _check(capsys, CRISP_V6, "--json", out_json)
    assert code == 1
    assert "verdict: failed: torque_ratings; warnings: torque_margin, runtime_range" in out
    # the file's stored check has no torque judgement: it was written before there was one
    assert "stored check (metadata of the file): not checked: torque_ratings" in out
    assert CRISP_V6.read_bytes() == before

    result = json.loads(out_json.read_text())
    # the motion the v15 policy bundle plays
    assert result["sha256"] == json.loads(V15_CONTRACT.read_text())["sha256"]["motion.npz"]
    block = result["feasibility"]
    assert block["verdict"] == {
        "passed": False,
        "failed": ["torque_ratings"],
        "warnings": ["torque_margin", "runtime_range"],
        "not_checked": [],
    }
    post, step = block["torque"]["post_check"], block["torque"]["one_step"]
    assert list(post["over_ratings"]) == ["left_arm_0", "right_arm_3", "left_arm_3"]
    assert post["over_ratings"]["left_arm_0"] == {
        "gear": pytest.approx(1.005, abs=0.003),
        "drive": pytest.approx(1.202, abs=0.005),
    }
    assert post["over_ratings"]["right_arm_3"] == {"drive": pytest.approx(1.071, abs=0.005)}
    assert post["over_ratings"]["left_arm_3"] == {"drive": pytest.approx(1.030, abs=0.005)}
    # arm_6 in the corrected core units is no longer near its limit (S4); left_arm_2 is the joint inside the margin
    assert post["over_margin"] == ["left_arm_2"]
    assert post["time_above_current_limit_s"] == {"left_arm_0": 0.03, "right_arm_3": 0.02, "left_arm_3": 0.01}
    # the frame steps the robot is commanded ask more than the post-check estimate counts
    assert set(step["over_ratings"]) == set(post["over_ratings"])
    assert step["max_drive_joint"] == "left_arm_0" and step["max_drive_ratio"] == pytest.approx(1.381, abs=0.005)
    assert step["over_margin"] == ["left_arm_2", "right_arm_0", "right_arm_1", "right_arm_2"]
    # the judgement of the worse estimate names the estimate behind each joint's figures
    assert block["torque"]["over_ratings"]["left_arm_0"] == {
        **step["over_ratings"]["left_arm_0"],
        "estimate": "one_step",
    }
    outside = block["limits"]["outside_runtime_range_rad"]
    assert list(outside) == ["right_arm_1", "left_arm_1", "right_arm_3"]
    assert [outside[name] for name in outside] == pytest.approx([0.029, 0.019, 0.016], abs=0.001)
    assert block["support"]["within_tolerance"] and block["support"]["min_support_margin_cm"] == pytest.approx(-3.31)
    assert block["limit_violations"] == [] and block["speed"]["within"]
    assert result["stored_verdict"]["not_checked"] == ["torque_ratings"]


@pytest.mark.unit
def test_tool_exit_status_and_json(tmp_path, capsys):
    still = _write_elbow_motion(tmp_path / "still.npz", 0.0)
    over = _write_elbow_motion(tmp_path / "over.npz", 0.075)
    margin = _write_elbow_motion(tmp_path / "margin.npz", 0.055)
    assert _check(capsys, still)[0] == 0
    assert _check(capsys, still, "--strict")[0] == 0
    code, out, _ = _check(capsys, over)
    assert code == 1 and "failed [torque_ratings]" in out and "right_arm_3 drive 1.2" in out
    code, out, _ = _check(capsys, margin)
    assert code == 0 and "warning [torque_margin]" in out

    # the command line, as scripts chain on it: --strict fails on the warning
    before = margin.read_bytes()
    out_json = tmp_path / "out" / "margin.json"
    result = subprocess.run(
        [sys.executable, str(TOOLS_DANCE_DIR / "motion_feasibility.py"), str(margin), "--strict", "--json", out_json],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 1, result.stderr
    written = json.loads(out_json.read_text())
    assert written["sha256"] == hashlib.sha256(before).hexdigest()
    assert written["feasibility"]["verdict"]["warnings"] == ["torque_margin"]
    assert written["margin"] == motion_io.TORQUE_MARGIN
    assert margin.read_bytes() == before

    # a wider margin warns earlier
    assert "warning [torque_margin]" in _check(capsys, still, "--margin", "0.8")[1]


@pytest.mark.unit
def test_tool_refuses_what_it_cannot_check(tmp_path, capsys):
    motion = _write_elbow_motion(tmp_path / "motion.npz", 0.0)
    with np.load(motion) as data:
        arrays = {key: data[key] for key in data.files}
    keep = [i for i, name in enumerate(arrays["dof_names"]) if name != "head_1"]
    no_head = tmp_path / "no_head.npz"
    np.savez(
        no_head, **{**arrays, "dof_names": arrays["dof_names"][keep], "dof_positions": arrays["dof_positions"][:, keep]}
    )
    code, _, err = _check(capsys, no_head)
    assert code == 2 and "head_1" in err
    code, _, err = _check(capsys, tmp_path / "nowhere.npz")
    assert code == 2 and "nowhere.npz" in err
    code, _, err = _check(capsys, motion, "--urdf", tmp_path / "nowhere.urdf")
    assert code == 2 and "nowhere.urdf" in err
    with pytest.raises(SystemExit) as raised:
        motion_feasibility.main([str(motion), "--margin", "nan"])
    assert raised.value.code == 2


@pytest.mark.unit
def test_runtime_range_factor_is_the_task_and_runtime_factor(monkeypatch):
    from rby1_lab.tasks.dance.config.rby1.dance_env_cfg import RBY1MDanceEnvCfg

    monkeypatch.syspath_prepend(str(DEPLOY_DIR))
    from rby1_reach_runtime.dance_session import DanceSafetyConfig

    assert motion_io.JOINT_LIMIT_FACTOR == 0.95
    assert RBY1MDanceEnvCfg().scene.robot.soft_joint_pos_limit_factor == motion_io.JOINT_LIMIT_FACTOR
    assert DanceSafetyConfig().joint_limit_factor == motion_io.JOINT_LIMIT_FACTOR


@pytest.mark.unit
def test_retarget_torque_margin_starts_at_the_check_margin():
    import retarget_dance

    parser = retarget_dance.build_parser()
    assert parser.get_default("torque_margin") == motion_io.TORQUE_MARGIN
    # the metadata args store the options as text
    assert str(parser.get_default("torque_margin")) == "0.15"
    assert parser.get_default("strict") is False


def _playback_tool(monkeypatch):
    monkeypatch.syspath_prepend(str(DEPLOY_DIR))
    spec = importlib.util.spec_from_file_location("_playback_tool_s5", DEPLOY_DIR / "tools" / "make_playback_bundle.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.unit
def test_playback_bundle_prints_the_verdict_where_the_dance_tools_import(monkeypatch, tmp_path, capfd):
    tool = _playback_tool(monkeypatch)
    path = list(sys.path)
    # a fresh motion_io, whose model cache is empty: the URDF is parsed in this call
    monkeypatch.delitem(sys.modules, "motion_io")
    # run from deploy/, as its manual says: the hint names the dance tool from there
    monkeypatch.chdir(DEPLOY_DIR)
    line = tool.feasibility_line(CRISP_V6)
    assert line.startswith("  feasibility: failed: torque_ratings; warnings: torque_margin, runtime_range")
    assert f"details: ../tools/dance/motion_feasibility.py {CRISP_V6})" in line
    # urdfdom's complaints about the capsule collisions do not follow a bundle that was written
    assert "capsule" not in capfd.readouterr().err
    # the tool imported the dance tools without leaving their directory on the path
    assert sys.path == path

    # deploy installed alone (UPC): no Pinocchio, so no verdict, and the bundle is still written
    monkeypatch.setitem(sys.modules, "pinocchio", None)
    monkeypatch.delitem(sys.modules, "motion_io")
    monkeypatch.delitem(sys.modules, "motion_feasibility", raising=False)
    line = tool.feasibility_line(CRISP_V6)
    assert line.startswith("  feasibility: not computed (") and "pinocchio" in line
    assert sys.path == path
    assert tool.main(["--motion", str(CRISP_V6), "--output", str(tmp_path / "bundle")]) == 0
    assert (tmp_path / "bundle" / "motion.npz").is_file()


@pytest.mark.unit
def test_playback_bundle_summary_survives_a_broken_pinocchio(monkeypatch, tmp_path):
    tool = _playback_tool(monkeypatch)
    # a Pinocchio whose native library does not load fails with OSError, not ImportError
    fake = tmp_path / "fake_modules"
    fake.mkdir()
    (fake / "pinocchio.py").write_text("raise OSError('libpinocchio_default.so: cannot open shared object file')\n")
    monkeypatch.syspath_prepend(str(fake))
    monkeypatch.delitem(sys.modules, "pinocchio")
    monkeypatch.delitem(sys.modules, "motion_io")
    line = tool.feasibility_line(CRISP_V6)
    assert line.startswith("  feasibility: not computed (OSError: libpinocchio_default.so")


@pytest.mark.slow
def test_retarget_strict_exits_1_on_a_warning_and_writes_the_motion_either_way(tmp_path):
    import shutil

    from golden_retarget import dancer_keypoints, run_retarget

    keypoints = dancer_keypoints(tmp_path / "keypoints.npz", seconds=0.5)
    # a URDF copy without the core's ranges next to it: the core_limits warning, nothing else
    urdf = tmp_path / "urdf" / motion_io.DEFAULT_URDF.name
    urdf.parent.mkdir()
    shutil.copy(motion_io.DEFAULT_URDF, urdf)
    argv = ["--keypoints", str(keypoints), "--urdf", str(urdf)]
    with pytest.warns(UserWarning, match="no core joint ranges"):
        strict = run_retarget([*argv, "--strict"], tmp_path / "strict.npz")
        default = run_retarget(argv, tmp_path / "default.npz")
    for run in (strict, default):
        assert run.metadata["feasibility"]["verdict"] == {
            "passed": True,
            "failed": [],
            "warnings": ["core_limits"],
            "not_checked": [],
        }
    assert strict.exit_code == 1 and default.exit_code == 0
    np.testing.assert_array_equal(strict.arrays["dof_positions"], default.arrays["dof_positions"])


@pytest.mark.unit
def test_motion_is_checked_against_the_hardware_version_it_was_made_for(tmp_path, capsys):
    from rby1_lab.assets import rby1_models

    v13_urdf = rby1_models.M_V13.urdf
    # right_arm_5 at 55 deg: inside the v1.2 range, outside the v1.3 one (50 deg)
    joint_pos = _stance(50)
    joint_pos[:, motion_io.JOINT_NAMES.index("right_arm_5")] = np.radians(55.0)
    files = {}
    for key, urdf in (("m_v1.2", motion_io.DEFAULT_URDF), ("m_v1.3", v13_urdf)):
        files[key] = tmp_path / f"{key}.npz"
        motion_io.write_motion(files[key], 100.0, joint_pos, np.zeros((50, 3)), {"source": "test"}, urdf=urdf)

    def violations(path, *urdf) -> tuple[str, list[str]]:
        result = motion_feasibility.recheck(path, *urdf)
        entries = result["feasibility"]["limit_violations"]
        return Path(result["urdf"]).name, [name for name in motion_io.JOINT_NAMES if any(name in e for e in entries)]

    assert violations(files["m_v1.2"]) == (motion_io.DEFAULT_URDF.name, [])
    assert violations(files["m_v1.3"]) == (v13_urdf.name, ["right_arm_5"])
    # a URDF that is named is the one used, whatever the motion says
    assert violations(files["m_v1.3"], motion_io.DEFAULT_URDF) == (motion_io.DEFAULT_URDF.name, [])
    assert violations(files["m_v1.2"], v13_urdf) == (v13_urdf.name, ["right_arm_5"])
    code, out, _ = _check(capsys, files["m_v1.3"])
    assert code == 1 and f"robot description {v13_urdf.name}" in out.splitlines()[0]
    code, out, _ = _check(capsys, files["m_v1.2"])
    assert code == 0 and f"robot description {motion_io.DEFAULT_URDF.name}" in out.splitlines()[0]
    # a motion of a model that is not known cannot be checked
    metadata = {"source": "test", "robot_model": {"key": "m_v9"}}
    unknown = tmp_path / "unknown.npz"
    with np.load(files["m_v1.2"], allow_pickle=False) as data:
        np.savez(unknown, **{k: data[k] for k in data.files if k != "metadata"}, metadata=json.dumps(metadata))
    code, _, err = _check(capsys, unknown)
    assert code == 2 and "m_v9" in err
