# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""What a dance bundle must hold before anything connects to the robot: checksums, settings, policy layout, motion.

Every refusal is a ContractError naming the file and the key; ``run_dance.py`` prints it as one ``error:`` line.
Every dance bundle under ``bundles/`` must keep loading: the rules may only refuse bundles no tool wrote.
"""

import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pytest

import run_dance
from rby1_reach_runtime.contract import ContractError
from rby1_reach_runtime.dance_contract import check_dance_policy, load_dance_contract
from rby1_reach_runtime.policy import load_policy

DEPLOY_DIR = Path(__file__).resolve().parents[1]
V15_TERMS = (
    ("phase", 3),
    ("reference_joints", 88),
    ("base_pose_error", 4),
    ("base_velocity", 3),
    ("reference_base_velocity", 12),
)
"""Observation layout of the bundles exported since 2026-11-11 (v9 to v15): 22 joints, offsets 0, 0.1, 0.2, 0.5 s."""


def repository_dance_bundles() -> list:
    """Dance bundles under ``bundles/`` (schema 4, a Dance task), without the tools' work directories."""
    bundles = []
    for path in sorted((DEPLOY_DIR / "bundles").glob("*")):
        if path.name.endswith((".staging", ".previous")) or not (path / "contract.json").is_file():
            continue
        raw = json.loads((path / "contract.json").read_text())
        if raw.get("schema_version") == 4 and "Dance" in str(raw.get("task", "")):
            bundles.append(pytest.param(path, id=path.name))
    return bundles or [pytest.param(None, id="none", marks=pytest.mark.skip(reason="no dance bundle under bundles/"))]


def rewritten(bundle: Path, change) -> Path:
    """The bundle with ``change(raw)`` applied to its contract.json (checksums of the other files untouched)."""
    raw = json.loads((bundle / "contract.json").read_text())
    change(raw)
    (bundle / "contract.json").write_text(json.dumps(raw))
    return bundle


def removed(*keys):
    def change(raw):
        for key in keys[:-1]:
            raw = raw[key]
        del raw[keys[-1]]

    return change


def replaced(value, *keys):
    def change(raw):
        for key in keys[:-1]:
            raw = raw[key]
        raw[keys[-1]] = value

    return change


def export_shaped_bundle(directory: Path, dance_files, observation_size: int = 110, action_size: int = 25) -> Path:
    """A policy bundle laid out as ``scripts/export_dance_policy.py`` writes it (v15): four checksummed files, smooth
    interpolation, no ``actions`` term, the wheel limit null. The policy has the sizes given."""
    bundle = dance_files.write_playback_bundle(directory)
    dance_files.write_policy_npz(bundle / "policy.npz", observation_size, action_size)
    (bundle / "policy.onnx").write_bytes(b"not read by these tests")
    with open(bundle / "trace.npz", "wb") as file:
        np.savez(file, time=np.zeros(3))

    def as_exported(raw):
        raw["task"] = "Rby1Lab-Dance-RBY1-M"
        raw["checkpoint"] = "logs/rsl_rl/dance_rby1_m/run/model_900.pt"
        raw["parity"] = {"numpy_action_max_error": 2.5e-7}
        raw["control"]["target_interpolation"] = "smooth"
        se2 = raw["control"]["se2"]
        se2["reference_interpolation"] = "smooth"
        se2["wheel_speed_limit"] = None
        raw["policy"] = {
            "default_backend": "numpy",
            "files": {"numpy": "policy.npz", "onnxruntime": "policy.onnx"},
            "observation": {
                "terms": [{"name": name, "size": size} for name, size in V15_TERMS],
                "reference_offsets": [0.0, 0.1, 0.2, 0.5],
            },
            "action": {"joint_scale": 0.25, "base_scale": [0.3, 0.3, 0.5]},
        }
        raw["sha256"] = dict.fromkeys(("policy.npz", "policy.onnx", "motion.npz", "trace.npz"), "")

    rewritten(bundle, as_exported)
    dance_files.rewrite_checksums(bundle)
    return bundle


def refusal(bundle: Path) -> str:
    with pytest.raises(ContractError) as error:
        load_dance_contract(bundle)
    return str(error.value)


@pytest.mark.parametrize("bundle", repository_dance_bundles())
def test_every_dance_bundle_in_the_repository_loads(bundle):
    contract = load_dance_contract(bundle)
    assert contract.load_motion() is contract.motion
    assert contract.policy is None or contract.policy.base_velocity_source == "pose_difference"
    if contract.policy is not None and contract.policy.files:
        check_dance_policy(contract, load_policy(contract.directory, "numpy", contract.policy.files))


def wheel_limit_without_radius(raw):
    se2 = raw["control"]["se2"]
    se2["wheel_speed_limit"] = 18.8
    del se2["wheel_radius"]


BAD_CONTRACTS = {
    "no checksums": (removed("sha256"), "sha256 has no checksum for motion.npz"),
    "no motion checksum": (removed("sha256", "motion.npz"), "sha256 has no checksum for motion.npz"),
    "misspelled interpolation": (
        replaced("smoth", "control", "target_interpolation"),
        "control.target_interpolation is 'smoth'",
    ),
    "unknown base interpolation": (
        replaced("linear", "control", "se2", "reference_interpolation"),
        "control.se2.reference_interpolation is 'linear'",
    ),
    "zero rate": (replaced(0.0, "control", "rate"), "control.rate must be > 0"),
    "decision rate not dividing the rate": (
        replaced(30.0, "control", "decision_rate"),
        "control.decision_rate 30 Hz does not divide control.rate 100 Hz",
    ),
    "decision rate above the rate": (replaced(200.0, "control", "decision_rate"), "control.decision_rate 200 Hz"),
    "zero acceleration limit": (
        lambda raw: raw["control"]["acceleration_limit"].__setitem__(9, 0.0),
        "control.acceleration_limit must be > 0",
    ),
    "nan velocity limit": (
        lambda raw: raw["control"]["velocity_limit"].__setitem__(9, math.nan),
        "control.velocity_limit must be finite",
    ),
    "negative cutoff": (replaced(-1.0, "control", "cutoff_frequency"), "control.cutoff_frequency must be > 0"),
    "short base velocity limit": (
        replaced([1.5, 1.5], "control", "se2", "velocity_limit"),
        "control.se2.velocity_limit needs 3 values",
    ),
    "zero base hold time": (replaced(0, "control", "se2", "hold_time"), "control.se2.hold_time must be > 0"),
    "no minimum time": (removed("control", "minimum_time"), "control.minimum_time is missing"),
    "text minimum time": (replaced("0.05", "control", "minimum_time"), "control.minimum_time must be a finite number"),
    "zero target lead": (replaced(0.0, "control", "max_target_lead"), "control.max_target_lead must be > 0"),
    "no motion": (removed("motion"), "motion is missing"),
    "no base block": (removed("control", "se2"), "control.se2 is missing"),
    "wheel limit without wheel radius": (wheel_limit_without_radius, "control.se2.wheel_radius is missing"),
    "repeated joint": (
        lambda raw: raw["control"]["joint_names"].__setitem__(1, "torso_0"),
        "control.joint_names repeats ['torso_0']",
    ),
    "nan in the default posture": (
        lambda raw: raw["control"]["default_joint_position"].__setitem__(2, math.nan),
        "control.default_joint_position must be finite",
    ),
    "short torque limits": (
        replaced({"gear_peak": [100.0] * 21}, "control", "joint_torque_limits"),
        "control.joint_torque_limits.gear_peak needs 22 values",
    ),
    "numbers as text in a list": (
        replaced(["20.0"] * 22, "control", "acceleration_limit"),
        "control.acceleration_limit must be a list of numbers",
    ),
    "integer beyond the float range": (
        replaced(10**400, "control", "minimum_time"),
        "control.minimum_time must be a finite number",
    ),
    "integer beyond the float range in a list": (
        lambda raw: raw["control"]["acceleration_limit"].__setitem__(9, 10**400),
        "control.acceleration_limit must be finite",
    ),
}


@pytest.mark.parametrize("change, message", BAD_CONTRACTS.values(), ids=BAD_CONTRACTS)
def test_contract_rejects_bad_bundles(change, message, dance_files, tmp_path):
    bundle = rewritten(dance_files.write_playback_bundle(tmp_path / "bundle"), change)
    reason = refusal(bundle)
    assert reason.startswith(f"{bundle / 'contract.json'}: ") and message in reason


def test_contract_that_is_not_json_is_refused(dance_files, tmp_path):
    bundle = dance_files.write_playback_bundle(tmp_path / "bundle")
    (bundle / "contract.json").write_text('{"schema_version": 4,')
    assert "is not valid JSON" in refusal(bundle)


def without_wheel_keys(raw):
    for key in ("wheel_speed_limit", "wheel_radius", "mecanum_lever"):
        del raw["control"]["se2"][key]


@pytest.mark.parametrize(
    "change, cutoff",
    [
        (replaced(None, "control", "se2", "wheel_speed_limit"), 10.0),
        (replaced(0, "control", "se2", "wheel_speed_limit"), 10.0),
        # what export_dance_policy.py writes for a task without a wheel limit
        (lambda raw: raw["control"]["se2"].update(wheel_speed_limit=None, wheel_radius=None, mecanum_lever=None), 10.0),
        (replaced(None, "control", "cutoff_frequency"), None),
        # bundles/dance_test_groove_playback
        (without_wheel_keys, 10.0),
    ],
    ids=["wheel limit null", "wheel limit 0", "wheel geometry null", "cutoff null", "no wheel keys"],
)
def test_null_wheel_limit_and_cutoff_are_accepted(change, cutoff, dance_files, tmp_path):
    contract = load_dance_contract(rewritten(dance_files.write_playback_bundle(tmp_path / "bundle"), change))
    assert contract.cutoff_frequency == cutoff


def test_export_shaped_contract_loads(dance_files, tmp_path):
    bundle = export_shaped_bundle(tmp_path / "bundle", dance_files)
    contract = load_dance_contract(bundle)
    assert contract.target_interpolation == contract.se2_reference_interpolation == "smooth"
    assert contract.policy.observation_terms == V15_TERMS and contract.policy.observation_size == 110
    assert contract.policy.base_velocity_source == "pose_difference"
    check_dance_policy(contract, load_policy(bundle, "numpy", contract.policy.files))


def test_keys_of_later_tools_are_accepted(dance_files, tmp_path):
    """Optional keys the exporter and the bundle tools add; a runtime that does not use one ignores it."""
    bundle = export_shaped_bundle(tmp_path / "bundle", dance_files)
    torque = {"gear_peak": [100.0] * 22, "drive_peak": [80.0] * 22}

    def later(raw):
        raw["training"] = {"checkpoint_sha256": "0" * 64, "isaaclab": "3.0.0"}
        raw["assets"] = {"usd_sha256": "1" * 64}
        raw["control_source"] = {"bundle": "bundles/other", "contract_sha256": "2" * 64}
        raw["policy"]["observation"]["base_velocity_source"] = "instantaneous"
        raw["control"]["joint_torque_limits"] = torque

    contract = load_dance_contract(rewritten(bundle, later))
    assert contract.policy.base_velocity_source == "instantaneous"
    assert set(contract.joint_torque_limits) == set(torque)
    np.testing.assert_array_equal(contract.joint_torque_limits["gear_peak"], torque["gear_peak"])
    assert contract.raw["control_source"]["bundle"] == "bundles/other"
    # the source matters to a control run only; the loader carries any name
    contract = load_dance_contract(
        rewritten(bundle, replaced("wheel_velocity", "policy", "observation", "base_velocity_source"))
    )
    assert contract.policy.base_velocity_source == "wheel_velocity"


def test_contract_with_training_and_assets_blocks_loads(dance_files, tmp_path):
    """The provenance an export writes since S7 (scripts/export_dance_policy.py): relative ``checkpoint`` and
    ``motion.source``, and the ``training`` and ``assets`` blocks; the runtime reads none of it."""
    before = load_dance_contract(export_shaped_bundle(tmp_path / "before", dance_files))
    difference = {"key": "scene.robot.actuators.arm_wrist.joint_effort_limit", "trained": 70.0, "now": 36.5}

    def with_provenance(raw):
        raw["checkpoint"] = "logs/rsl_rl/dance_rby1_m/2026-11-19_16-46-25_upload_63-77_crisp_v15/model_900.pt"
        raw["motion"]["source"] = "src/rby1_lab/assets/data/motions/upload_63-77_crisp_v6.npz"
        raw["training"] = {
            "checkpoint": raw["checkpoint"],
            "checkpoint_sha256": "0" * 64,
            "run_created_at": "2026-11-19T07:46:25.323837+00:00",
            "config_sha256": {"env.yaml": "1" * 64, "agent.yaml": "2" * 64},
            "motion": raw["motion"]["source"],
            "motion_sha256": "3" * 64,
            "motion_source": "run",
            "config_differences": [],
            "observation_differences": [],
            "plant_differences": [difference],
            "warnings": ["a warning"],
            "isaaclab": "27.0.4",
            "rsl_rl": "5.5.1",
        }
        raw["assets"] = {
            "usd": "src/rby1_lab/assets/data/robots/rby1/rby1_m_planar.usd",
            "usd_sha256": "4" * 64,
            "usd_layers_sha256": {"src/rby1_lab/assets/data/robots/rby1/rby1_m.usd": "5" * 64},
            "urdf": "src/rby1_lab/assets/data/robots/rby1/urdf/rby1_m_v1.2.urdf",
            "urdf_sha256": "6" * 64,
            "provenance": "src/rby1_lab/assets/data/robots/rby1/PROVENANCE.md",
            "provenance_sha256": "7" * 64,
        }

    after = load_dance_contract(rewritten(export_shaped_bundle(tmp_path / "after", dance_files), with_provenance))
    for name in ("joint_names", "rate", "decision_rate", "minimum_time", "max_target_lead", "target_interpolation"):
        assert getattr(after, name) == getattr(before, name), name
    for name in ("default_joint_position", "velocity_limit", "urdf_velocity_limit", "acceleration_limit"):
        np.testing.assert_array_equal(getattr(after, name), getattr(before, name), err_msg=name)
    assert after.policy.observation_terms == before.policy.observation_terms
    assert after.raw["training"]["plant_differences"] == [difference]


def test_nan_torque_limit_is_refused(dance_files, tmp_path):
    limits = [100.0] * 22
    limits[4] = math.nan
    bundle = rewritten(
        dance_files.write_playback_bundle(tmp_path / "bundle"),
        replaced({"gear_peak": limits}, "control", "joint_torque_limits"),
    )
    assert "control.joint_torque_limits.gear_peak must be finite" in refusal(bundle)


def without_offsets(policy):
    """No reference offsets, the reference terms sized to match (0 values each)."""
    policy["observation"]["reference_offsets"] = []
    for term in policy["observation"]["terms"]:
        if term["name"].startswith("reference_"):
            term["size"] = 0


POLICY_LAYOUTS = {
    "unknown term": (
        lambda policy: policy["observation"]["terms"].append({"name": "joint_pos", "size": 22}),
        "terms[5].name is 'joint_pos'",
    ),
    "repeated term": (
        lambda policy: policy["observation"]["terms"].append({"name": "phase", "size": 3}),
        "terms[5].name repeats 'phase'",
    ),
    "wrong term size": (
        lambda policy: policy["observation"]["terms"][1].update(size=87),
        "terms[1].size is 87; reference_joints has 88 values",
    ),
    "short base scale": (
        lambda policy: policy["action"].update(base_scale=[0.3, 0.3]),
        "policy.action.base_scale needs 3 values",
    ),
    "nan offset": (
        lambda policy: policy["observation"]["reference_offsets"].__setitem__(1, math.nan),
        "policy.observation.reference_offsets must be finite",
    ),
    "nan joint scale": (lambda policy: policy["action"].update(joint_scale=math.nan), "policy.action.joint_scale"),
    "file list": (lambda policy: policy.update(files=["policy.npz"]), "policy.files must map backend names"),
    "unchecked policy file": (
        lambda policy: policy["files"].update(numpy="other.npz"),
        "sha256 has no checksum for other.npz",
    ),
    # the policy.npz beside it has a checksum entry but is not the listed file of any backend
    "default backend without a file": (
        lambda policy: policy.update(files={"onnxruntime": "policy.onnx"}),
        "policy.default_backend is 'numpy'; policy.files has no file for it",
    ),
    "no files": (lambda policy: policy.pop("files"), "policy.files is missing"),
    "no reference offsets": (
        without_offsets,
        "policy.observation.reference_offsets is empty; ['reference_joints', 'reference_base_velocity'] need at least"
        " one offset",
    ),
}


@pytest.mark.parametrize("change, message", POLICY_LAYOUTS.values(), ids=POLICY_LAYOUTS)
def test_policy_layout_is_checked(change, message, dance_files, tmp_path):
    bundle = export_shaped_bundle(tmp_path / "bundle", dance_files)
    assert message in refusal(rewritten(bundle, lambda raw: change(raw["policy"])))


def without_column(arrays: dict, name: str) -> dict:
    keep = [i for i, column in enumerate(arrays["dof_names"]) if column != name]
    changed = dict(arrays)
    for key in ("dof_names", "dof_positions", "dof_velocities"):
        changed[key] = arrays[key][..., keep]
    return changed


def with_nan(arrays: dict, key: str, column: str, frame: int = 7) -> dict:
    changed = dict(arrays, **{key: arrays[key].copy()})
    changed[key][frame, list(arrays["dof_names"]).index(column)] = math.nan
    return changed


def first_frames(arrays: dict, frames: int) -> dict:
    return {
        **arrays,
        "dof_positions": arrays["dof_positions"][:frames],
        "dof_velocities": arrays["dof_velocities"][:frames],
    }


BAD_MOTIONS = {
    "one frame": (lambda arrays: first_frames(arrays, 1), "1 frame(s)"),
    "nan position": (
        lambda arrays: with_nan(arrays, "dof_positions", "right_arm_3"),
        "non-finite positions of right_arm_3 from frame 7",
    ),
    "nan base velocity": (
        lambda arrays: with_nan(arrays, "dof_velocities", "base_x"),
        "non-finite velocities of base_x from frame 7",
    ),
    "no base yaw": (lambda arrays: without_column(arrays, "base_yaw"), "lacks ['base_yaw']"),
    "no fps": (lambda arrays: {k: v for k, v in arrays.items() if k != "fps"}, "cannot be read: KeyError"),
    "zero fps": (lambda arrays: {**arrays, "fps": np.array(0.0)}, "needs one finite fps > 0"),
    "fewer columns than names": (
        lambda arrays: {**arrays, "dof_positions": arrays["dof_positions"][:, :-1]},
        "dof_positions of shape (50, 24) for 25 dof_names",
    ),
    "velocities of another shape": (
        lambda arrays: {**arrays, "dof_velocities": arrays["dof_velocities"][:-1]},
        "dof_velocities of shape (49, 25)",
    ),
}


@pytest.mark.parametrize("change, message", BAD_MOTIONS.values(), ids=BAD_MOTIONS)
def test_motion_file_is_checked(change, message, dance_files, tmp_path):
    motion = dance_files.write_motion(tmp_path / "motion.npz", change(dance_files.motion_arrays()))
    bundle = dance_files.write_playback_bundle(tmp_path / "bundle", motion=motion)
    reason = refusal(bundle)
    assert reason.startswith(f"The motion {bundle / 'motion.npz'}") and message in reason


@pytest.mark.parametrize(
    "content, error", [(b"frame,right_arm_3\n0,0.1\n", "ValueError"), (b"", "EOFError")], ids=["text", "empty"]
)
def test_unreadable_motion_is_refused(content, error, dance_files, tmp_path):
    """Also when the checksum matches, as for a bundle made from a failed copy."""
    motion = tmp_path / "motion.npz"
    motion.write_bytes(content)
    bundle = dance_files.write_playback_bundle(tmp_path / "bundle", motion=motion)
    assert refusal(bundle).startswith(f"The motion {bundle / 'motion.npz'} cannot be read: {error}")


def test_recorded_motion_without_velocities_loads_and_is_shared_read_only(dance_files, tmp_path):
    arrays = {k: v for k, v in dance_files.motion_arrays().items() if k != "dof_velocities"}
    motion = dance_files.write_motion(tmp_path / "motion.npz", arrays)
    contract = load_dance_contract(dance_files.write_playback_bundle(tmp_path / "bundle", motion=motion))
    assert contract.load_motion() is contract.motion
    assert np.isfinite(contract.motion.joint_vel).all()
    with pytest.raises(ValueError, match="read-only"):
        contract.motion.joint_pos[0, 0] = 1.0


def test_changed_or_missing_file_is_rejected(dance_files, tmp_path):
    bundle = dance_files.write_playback_bundle(tmp_path / "bundle")
    with open(bundle / "motion.npz", "ab") as file:
        file.write(b"\0")
    assert refusal(bundle) == f"Bundle file does not match its checksum: {bundle / 'motion.npz'}"
    (bundle / "motion.npz").unlink()
    assert refusal(bundle) == f"Bundle file is missing: {bundle / 'motion.npz'}"


def test_policy_checks_need_a_policy_section(dance_files, tmp_path):
    contract = load_dance_contract(dance_files.write_playback_bundle(tmp_path / "bundle"))
    with pytest.raises(ContractError, match="no policy section"):
        check_dance_policy(contract, object())
    with pytest.raises(ContractError, match="no policy section"):
        contract.policy_file("numpy")


class NoRobotSdk:
    """An SDK that fails the test when the runtime touches it: the bundle must be refused before connecting."""

    def __getattr__(self, name):
        pytest.fail(f"the runtime used the SDK ({name}) before refusing the bundle")


@pytest.mark.parametrize(
    "sizes, message",
    [((110, 24), "has 24 action values"), ((135, 25), "has 135 observation values")],
    ids=["action", "observation"],
)
def test_policy_size_mismatch_is_reported_before_connecting(sizes, message, dance_files, tmp_path, capsys):
    bundle = export_shaped_bundle(tmp_path / "bundle", dance_files, *sizes)
    arguments = ["--bundle", str(bundle), "--address", "fake:50051", "--log-dir", str(tmp_path / "runs")]
    assert run_dance.main(arguments, sdk=NoRobotSdk()) == 1
    out, err = capsys.readouterr()
    assert out.startswith("error:") and message in out
    assert "Traceback" not in out + err


def test_missing_key_and_missing_backend_give_an_error_line(dance_files, tmp_path, capsys, monkeypatch):
    arguments = ["--address", "fake:50051", "--log-dir", str(tmp_path / "runs")]
    no_base = rewritten(dance_files.write_playback_bundle(tmp_path / "no_base"), removed("control", "se2"))
    assert run_dance.main(["--bundle", str(no_base), *arguments], sdk=NoRobotSdk()) == 1
    out, err = capsys.readouterr()
    assert re.fullmatch(r"error: .*contract\.json: control\.se2 is missing\.\n", out) and not err

    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    bundle = export_shaped_bundle(tmp_path / "bundle", dance_files)
    assert run_dance.main(["--bundle", str(bundle), "--backend", "onnxruntime", *arguments], sdk=NoRobotSdk()) == 1
    out, err = capsys.readouterr()
    assert out.startswith("error: cannot load the policy: ModuleNotFoundError") and len(out.splitlines()) == 1
    assert "Traceback" not in out + err


def test_backend_without_a_listed_file_is_refused(dance_files, tmp_path, capsys, monkeypatch):
    """--backend onnxruntime on a bundle that lists only the numpy file must not run the policy.onnx beside it."""
    # loading the unchecked file would fail with ModuleNotFoundError instead
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    bundle = rewritten(
        export_shaped_bundle(tmp_path / "bundle", dance_files), replaced({"numpy": "policy.npz"}, "policy", "files")
    )
    arguments = ["--bundle", str(bundle), "--backend", "onnxruntime", "--address", "fake:50051"]
    assert run_dance.main([*arguments, "--log-dir", str(tmp_path / "runs")], sdk=NoRobotSdk()) == 1
    out, err = capsys.readouterr()
    contract_path = bundle / "contract.json"
    assert out == f"error: {contract_path}: policy.files has no file for the onnxruntime backend; it lists ['numpy'].\n"
    assert not err


def policy_without_activation(path: Path) -> None:
    np.savez(path, weight_0=np.zeros((25, 110), dtype=np.float32), bias_0=np.zeros(25, dtype=np.float32))


@pytest.mark.parametrize(
    "spoil, error",
    [
        (policy_without_activation, "KeyError"),
        (lambda path: path.write_bytes(b""), "EOFError"),
        (lambda path: path.write_bytes(path.read_bytes()[:200]), "BadZipFile"),
    ],
    ids=["no activation", "empty", "cut short"],
)
def test_unreadable_policy_file_gives_an_error_line(spoil, error, dance_files, tmp_path, capsys):
    """A checksummed policy.npz the numpy backend cannot read, as a broken export would leave it."""
    bundle = export_shaped_bundle(tmp_path / "bundle", dance_files)
    spoil(bundle / "policy.npz")
    dance_files.rewrite_checksums(bundle)
    arguments = ["--bundle", str(bundle), "--address", "fake:50051", "--log-dir", str(tmp_path / "runs")]
    assert run_dance.main(arguments, sdk=NoRobotSdk()) == 1
    out, err = capsys.readouterr()
    assert out.startswith(f"error: cannot load the policy: {error}: ") and len(out.splitlines()) == 1
    assert not err
