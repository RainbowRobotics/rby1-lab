# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""``tools/make_playback_bundle.py``: what it writes, what it refuses to replace, and that a refusal changes nothing.

The bundle is built in ``<output>.staging`` and checked with the runtime's loader before it replaces anything;
``--overwrite`` replaces only an empty directory or an exact playback bundle.
"""

import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

from rby1_reach_runtime.dance_contract import load_dance_contract

DEPLOY_DIR = Path(__file__).resolve().parents[1]
if str(DEPLOY_DIR / "tools") not in sys.path:
    sys.path.insert(0, str(DEPLOY_DIR / "tools"))

import make_playback_bundle as tool  # noqa: E402

TEST_MOTION = DEPLOY_DIR.parent / "src/rby1_lab/assets/data/motions/test_groove.npz"
CRISP_V6_PLAYBACK = DEPLOY_DIR / "bundles/dance_upload_63-77_crisp_v6_playback"


def snapshot(directory: Path) -> dict[str, bytes]:
    """Every file under ``directory`` with its bytes."""
    return {str(path.relative_to(directory)): path.read_bytes() for path in directory.rglob("*") if path.is_file()}


def make(capsys, *args) -> tuple[int, str, str]:
    """Run the tool's ``main`` with ``args``; the exit code, stdout and stderr."""
    code = tool.main([str(arg) for arg in args])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def contract_of(bundle: Path) -> dict:
    return json.loads((bundle / "contract.json").read_text())


def no_work_directories(output: Path) -> bool:
    return not any(output.with_name(output.name + suffix).exists() for suffix in (".staging", ".previous"))


@pytest.fixture()
def motion(dance_files, tmp_path) -> Path:
    return dance_files.write_motion(tmp_path / "groove.npz")


@pytest.fixture()
def bundle(motion, tmp_path, capsys) -> Path:
    """A playback bundle the tool made of :func:`motion`."""
    output = tmp_path / "bundles" / "dance"
    assert make(capsys, "--motion", motion, "--output", output)[0] == 0
    return output


def test_playback_bundle_loads(motion, tmp_path, capsys):
    output = tmp_path / "bundles" / "dance"
    code, out, err = make(capsys, "--motion", motion, "--output", output)
    assert code == 0 and err == ""
    contract = load_dance_contract(output)
    assert contract.policy is None and contract.robot_model == "m"
    assert (output / "motion.npz").read_bytes() == motion.read_bytes()
    raw = contract_of(output)
    assert raw["control"] == tool.control_block() and "control_source" not in raw
    assert raw["motion"]["source"] == str(motion)
    assert sorted(path.name for path in output.iterdir()) == ["contract.json", "motion.npz"]
    assert no_work_directories(output)
    assert out.startswith(f"wrote {output}\n") and "warning" not in out


def test_default_control_block_is_the_crisp_v6_playback_block():
    """The block every playback bundle has carried since 2026-11-19, but for arm_3's acceleration limit (60 since
    2026-12-09, 80 before); a change must be meant (and remade bundles compared)."""
    if not CRISP_V6_PLAYBACK.is_dir():
        pytest.skip(f"no {CRISP_V6_PLAYBACK}")
    shipped = contract_of(CRISP_V6_PLAYBACK)["control"]
    assert tool.control_block((20.0, 80.0, 80.0)) == shipped
    block = tool.control_block()
    changed = {name: limit for name, limit in zip(block["joint_names"], block["acceleration_limit"], strict=True)}
    before = dict(zip(shipped["joint_names"], shipped["acceleration_limit"], strict=True))
    assert {name for name in changed if changed[name] != before[name]} == {"right_arm_3", "left_arm_3"}
    assert changed["right_arm_3"] == changed["left_arm_3"] == 60.0
    assert {**block, "acceleration_limit": None} == {**shipped, "acceleration_limit": None}


def newest_dance_policy_bundle() -> Path | None:
    """The dance policy bundle under ``bundles/`` exported last (contract ``created``) with today's command limits.

    Bundles exported before 2026-11-19 (crisp_v14 and older) carry no ``urdf_velocity_limit`` and the arms' older
    velocity limit; a bundle set that has nothing newer, like an older UPC copy, has nothing to compare with.
    """
    found = []
    for path in (DEPLOY_DIR / "bundles").glob("*/contract.json"):
        raw = json.loads(path.read_text())
        if raw.get("schema_version") != 4 or "Dance" not in str(raw.get("task", "")) or not raw.get("policy"):
            continue
        if "urdf_velocity_limit" in raw.get("control", {}):
            found.append((str(raw.get("created", "")), path.parent))
    return max(found)[1] if found else None


def test_default_control_block_is_the_newest_policy_bundles_by_joint_name():
    """A playback of a policy's motion sends what that policy's control runs send, apart from the joint order and the
    interpolation flags, which only a control run reads."""
    bundle = newest_dance_policy_bundle()
    if bundle is None:
        pytest.skip("no dance policy bundle with urdf_velocity_limit under bundles/")
    exported, block = contract_of(bundle)["control"], tool.control_block()
    exported_se2 = {key: value for key, value in exported.pop("se2").items() if key != "reference_interpolation"}
    exported.pop("target_interpolation", None)
    block_se2 = block.pop("se2")
    assert set(exported) == set(block) and exported_se2 == pytest.approx(block_se2)
    names = exported["joint_names"]
    assert sorted(names) == sorted(block["joint_names"])
    for key, values in block.items():
        if key == "joint_names":
            continue
        if isinstance(values, list):
            # the exporter writes the float32 values of the simulation, rounded to 6 digits
            by_name = dict(zip(block["joint_names"], values, strict=True))
            assert exported[key] == pytest.approx([by_name[name] for name in names], abs=1e-6), (bundle.name, key)
        else:
            assert exported[key] == pytest.approx(values), (bundle.name, key)


def test_crisp_v6_playback_bundle_can_be_remade(tmp_path, capsys):
    """Remade from its own motion, the bundle is the same but for the time it was made."""
    if not CRISP_V6_PLAYBACK.is_dir():
        pytest.skip(f"no {CRISP_V6_PLAYBACK}")
    output = tmp_path / CRISP_V6_PLAYBACK.name
    shutil.copytree(CRISP_V6_PLAYBACK, output)
    # crisp_v6 was retargeted and bundled with 80 rad/s^2 on every arm joint; the default sends arm_3 60 since
    code, out, _ = make(
        capsys, "--motion", output / "motion.npz", "--output", output, "--overwrite", "--acceleration", "20", "80", "80"
    )
    assert code == 0
    original, remade = contract_of(CRISP_V6_PLAYBACK), contract_of(output)
    assert remade.pop("created") and original.pop("created")
    # the tool names the hardware version since 2026-12-27; the shipped bundle, without the entry, reads as the same
    assert remade["robot"].pop("model_version") == load_dance_contract(CRISP_V6_PLAYBACK).robot_model_version == "v1.2"
    assert remade == original
    assert (output / "motion.npz").read_bytes() == (CRISP_V6_PLAYBACK / "motion.npz").read_bytes()
    assert load_dance_contract(output).motion.duration == pytest.approx(13.1)
    assert no_work_directories(output)
    # the retargeting's acceleration limits are the ones the bundle sends
    assert "retargeted with" not in out


def test_bad_motion_leaves_the_existing_bundle(bundle, dance_files, tmp_path, capsys):
    arrays = dance_files.motion_arrays()
    keep = [i for i, name in enumerate(arrays["dof_names"]) if name != "base_yaw"]
    for key in ("dof_positions", "dof_velocities"):
        arrays[key] = arrays[key][:, keep]
    arrays["dof_names"] = arrays["dof_names"][keep]
    bad = dance_files.write_motion(tmp_path / "no_yaw.npz", arrays)
    before = snapshot(bundle)
    code, out, err = make(capsys, "--motion", bad, "--output", bundle, "--overwrite")
    assert code == 1 and out == ""
    assert err.startswith("error: the runtime would refuse the bundle:") and "lacks ['base_yaw']" in err
    assert err.rstrip().endswith("; nothing changed")
    assert snapshot(bundle) == before
    assert no_work_directories(bundle)


def test_wrong_motion_path_leaves_the_existing_bundle(bundle, tmp_path, capsys):
    before = snapshot(bundle)
    code, _, err = make(capsys, "--motion", tmp_path / "nowhere.npz", "--output", bundle, "--overwrite")
    assert code == 1 and "nowhere.npz is not a file; nothing changed" in err
    assert snapshot(bundle) == before


def test_bundle_can_be_remade_from_its_own_motion(bundle, motion, capsys):
    before = contract_of(bundle)
    code, out, _ = make(
        capsys, "--motion", bundle / "motion.npz", "--output", bundle, "--overwrite", "--acceleration", 20, 40, 40
    )
    assert code == 0
    assert (bundle / "motion.npz").read_bytes() == motion.read_bytes()
    after = contract_of(bundle)
    # named after where the motion came from, not after the bundle it was remade from
    assert after["motion"]["source"] == before["motion"]["source"] == str(motion)
    assert after["control"] == tool.control_block((20.0, 40.0, 40.0)) != before["control"]
    limits = dict(zip(after["control"]["joint_names"], after["control"]["acceleration_limit"], strict=True))
    assert (limits["torso_2"], limits["right_arm_3"], limits["head_1"]) == (20.0, 40.0, 40.0)
    assert after["sha256"] == before["sha256"]
    assert "acceleration limits (torso, arm, head) (20.0, 40.0, 40.0)" in out
    assert no_work_directories(bundle)


def test_empty_directory_is_replaced(motion, tmp_path, capsys):
    output = tmp_path / "empty"
    output.mkdir()
    assert make(capsys, "--motion", motion, "--output", output)[0] == 1
    assert make(capsys, "--motion", motion, "--output", output, "--overwrite")[0] == 0
    load_dance_contract(output)


def with_song(bundle: Path, tmp_path: Path) -> tuple[Path, str]:
    (bundle / "song.mp3").write_bytes(b"ID3")
    return bundle, "files its contract does not list: ['song.mp3']"


def with_policy(bundle: Path, tmp_path: Path) -> tuple[Path, str]:
    (bundle / "policy.npz").write_bytes(b"weights")
    raw = contract_of(bundle)
    raw["policy"] = {"default_backend": "numpy", "files": {"numpy": "policy.npz"}}
    raw["sha256"]["policy.npz"] = hashlib.sha256(b"weights").hexdigest()
    (bundle / "contract.json").write_text(json.dumps(raw))
    return bundle, "holds a policy"


def link_to(bundle: Path, tmp_path: Path) -> tuple[Path, str]:
    link = tmp_path / "link"
    link.symlink_to(bundle, target_is_directory=True)
    return link, "is a symbolic link"


def with_staging(bundle: Path, tmp_path: Path) -> tuple[Path, str]:
    staging = bundle.with_name(bundle.name + ".staging")
    staging.mkdir()
    (staging / "contract.json").write_text("{}")
    return bundle, f"{staging} is left by an earlier run; check and remove it"


def with_previous(bundle: Path, tmp_path: Path) -> tuple[Path, str]:
    previous = bundle.with_name(bundle.name + ".previous")
    previous.mkdir()
    (previous / "contract.json").write_text("{}")
    return bundle, f"{previous} is left by an earlier run"


def without_contract(bundle: Path, tmp_path: Path) -> tuple[Path, str]:
    (bundle / "contract.json").unlink()
    return bundle, "has no contract.json but ['motion.npz']"


def a_file(bundle: Path, tmp_path: Path) -> tuple[Path, str]:
    path = tmp_path / "notes.txt"
    path.write_text("not a bundle")
    return path, "is not a directory"


def other_schema(bundle: Path, tmp_path: Path) -> tuple[Path, str]:
    raw = contract_of(bundle)
    raw["schema_version"] = 3
    (bundle / "contract.json").write_text(json.dumps(raw))
    return bundle, "is not a schema 4 dance contract"


NOT_PLAYBACK_BUNDLES = {
    "added song": with_song,
    "policy bundle": with_policy,
    "symlink to a bundle": link_to,
    "staging left": with_staging,
    "previous left": with_previous,
    "no contract": without_contract,
    "a file": a_file,
    "other schema": other_schema,
}


@pytest.mark.parametrize("prepare", NOT_PLAYBACK_BUNDLES.values(), ids=NOT_PLAYBACK_BUNDLES)
def test_overwrite_refuses_what_is_not_an_exact_playback_bundle(prepare, bundle, motion, tmp_path, capsys):
    output, message = prepare(bundle, tmp_path)
    before = snapshot(tmp_path)
    code, out, err = make(capsys, "--motion", motion, "--output", output, "--overwrite")
    assert code == 1 and out == ""
    assert message in err and err.rstrip().endswith("; nothing changed")
    assert snapshot(tmp_path) == before
    assert output.is_symlink() == (prepare is link_to)


def test_existing_output_needs_overwrite(bundle, motion, capsys):
    before = snapshot(bundle)
    code, _, err = make(capsys, "--motion", motion, "--output", bundle)
    assert code == 1 and "exists; pass --overwrite to replace it; nothing changed" in err
    assert snapshot(bundle) == before


def test_failed_run_leaves_no_directories(dance_files, tmp_path, capsys):
    """Directories made for the output are taken away again with the staging directory."""
    arrays = dance_files.motion_arrays()
    arrays["dof_positions"] = arrays["dof_positions"].copy()
    arrays["dof_positions"][3, 0] = np.nan
    bad = dance_files.write_motion(tmp_path / "nan.npz", arrays)
    code, _, err = make(capsys, "--motion", bad, "--output", tmp_path / "new" / "deeper" / "dance")
    assert code == 1 and "non-finite positions of torso_0" in err
    assert not (tmp_path / "new").exists()


def test_bad_acceleration_is_refused(motion, tmp_path, capsys):
    output = tmp_path / "dance"
    code, _, err = make(capsys, "--motion", motion, "--output", output, "--acceleration", 20, 0, 80)
    assert code == 1 and "control.acceleration_limit must be > 0" in err
    assert not output.exists() and no_work_directories(output)


@pytest.mark.parametrize("existing", [True, False], ids=["existing bundle", "new output"])
def test_failed_swap_puts_the_old_bundle_back(existing, motion, tmp_path, capsys, monkeypatch):
    """The new bundle cannot take the old one's place once the old one is out of the way: the old one goes back."""
    output = tmp_path / "bundles" / "dance"
    if existing:
        assert make(capsys, "--motion", motion, "--output", output)[0] == 0
    before = snapshot(tmp_path)
    staging = output.with_name(output.name + ".staging")
    rename = Path.rename

    def staging_cannot_move(self, target):
        if self == staging:
            raise OSError("no room")
        return rename(self, target)

    monkeypatch.setattr(Path, "rename", staging_cannot_move)
    code, out, err = make(capsys, "--motion", motion, "--output", output, *(("--overwrite",) if existing else ()))
    assert code == 1 and out == ""
    assert f"cannot replace {output}: no room; nothing changed" in err
    assert snapshot(tmp_path) == before and no_work_directories(output)
    # the directories made for a new output go again
    assert (tmp_path / "bundles").exists() == existing


def test_interrupted_run_leaves_no_staging_directory(bundle, motion, monkeypatch):
    """A staging directory left behind would refuse every later run."""
    before = snapshot(bundle)

    def interrupt(directory):
        raise KeyboardInterrupt

    monkeypatch.setattr(tool, "load_dance_contract", interrupt)
    with pytest.raises(KeyboardInterrupt):
        tool.build_bundle(motion, bundle, overwrite=True)
    assert snapshot(bundle) == before and no_work_directories(bundle)


def test_staging_made_by_another_run_is_left_alone(motion, tmp_path, capsys, monkeypatch):
    output = tmp_path / "dance"
    staging = output.with_name(output.name + ".staging")
    mkdir = Path.mkdir

    def other_run_first(self, *args, **kwargs):
        if self == staging:
            # the other run gets there between the tool's check for leftovers and its own mkdir
            mkdir(self)
            (self / "contract.json").write_text("{}")
        return mkdir(self, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", other_run_first)
    code, _, err = make(capsys, "--motion", motion, "--output", output)
    assert code == 1 and f"{staging} was made by another run meanwhile" in err
    assert (staging / "contract.json").read_text() == "{}" and not output.exists()


def test_a_failing_summary_still_reports_the_written_bundle(motion, tmp_path, capsys, monkeypatch):
    """Exit 1 means that nothing changed; after the swap the bundle is in place."""

    def broken(contract):
        raise ValueError("unexpected")

    monkeypatch.setattr(tool, "summary_lines", broken)
    output = tmp_path / "dance"
    code, out, _ = make(capsys, "--motion", motion, "--output", output)
    assert code == 0 and load_dance_contract(output).policy is None
    assert out.splitlines() == [f"wrote {output}", "warning: cannot summarise it (ValueError: unexpected)"]


def source_bundle(dance_files, directory: Path) -> Path:
    """A dance bundle whose control block differs from the tool's: other limits and joint order, smooth
    interpolation, a key the runtime does not read."""
    control = tool.control_block()
    order = sorted(range(len(control["joint_names"])), key=lambda i: control["joint_names"][i][::-1])
    for key in ("joint_names", "default_joint_position", "velocity_limit", "urdf_velocity_limit"):
        control[key] = [control[key][i] for i in order]
    control["acceleration_limit"] = [10.0 + i for i in range(len(order))]
    control["target_interpolation"] = "smooth"
    control["se2"]["reference_interpolation"] = "smooth"
    control["se2"]["acceleration_limit"] = [2.0, 2.0, 6.0]
    control["later_key"] = {"kept": True}
    return dance_files.write_playback_bundle(directory, control=control)


def test_control_from_copies_the_block(dance_files, motion, tmp_path, capsys):
    source = source_bundle(dance_files, tmp_path / "policy_bundle")
    output = tmp_path / "dance"
    code, out, _ = make(capsys, "--motion", motion, "--output", output, "--control-from", source)
    assert code == 0
    raw, source_raw = contract_of(output), contract_of(source)
    assert raw["control"] == source_raw["control"]
    assert raw["control_source"] == {
        "bundle": str(source),
        "contract_sha256": hashlib.sha256((source / "contract.json").read_bytes()).hexdigest(),
    }
    contract = load_dance_contract(output)
    assert contract.target_interpolation == contract.se2_reference_interpolation == "smooth"
    assert f"control: copied from {source}" in out


def test_control_from_with_acceleration_sets_the_limits_by_joint_name(dance_files, motion, tmp_path, capsys):
    source = source_bundle(dance_files, tmp_path / "policy_bundle")
    output = tmp_path / "dance"
    code, _, _ = make(
        capsys, "--motion", motion, "--output", output, "--control-from", source, "--acceleration", 15, 60, 70
    )
    assert code == 0
    raw = contract_of(output)
    limits = dict(zip(raw["control"]["joint_names"], raw["control"]["acceleration_limit"], strict=True))
    for name, limit in limits.items():
        assert limit == (15.0 if name.startswith("torso") else 70.0 if name.startswith("head") else 60.0), name
    assert raw["control"]["joint_names"] == contract_of(source)["control"]["joint_names"]
    assert raw["control_source"]["acceleration"] == [15.0, 60.0, 70.0]


def test_control_from_a_directory_that_is_no_bundle_is_refused(motion, tmp_path, capsys):
    output = tmp_path / "dance"
    code, _, err = make(capsys, "--motion", motion, "--output", output, "--control-from", tmp_path)
    assert code == 1 and "is not a bundle the runtime loads: No contract.json" in err
    assert not output.exists() and no_work_directories(output)


def test_control_from_another_robot_model_is_refused(dance_files, motion, tmp_path, capsys):
    """Model A has the same joint names, so its limits would pass the loader in a bundle that says Model M."""
    source = dance_files.write_playback_bundle(tmp_path / "model_a")
    raw = contract_of(source)
    raw["robot"]["model"] = "a"
    (source / "contract.json").write_text(json.dumps(raw))
    assert load_dance_contract(source).robot_model == "a"
    output = tmp_path / "dance"
    code, _, err = make(capsys, "--motion", motion, "--output", output, "--control-from", source)
    assert code == 1 and "is a bundle of robot model 'a'; this tool writes Model M ('m') bundles" in err
    assert not output.exists() and no_work_directories(output)


@pytest.mark.parametrize(
    "metadata, warning",
    [
        ({"args": {"acceleration": "(20.0, 40.0, 40.0)"}}, "(20.0, 40.0, 40.0)"),
        # the arms of crisp_v6: arm_3 at 80, where the bundle sends 60 today
        ({"args": {"acceleration": "[20.0, 80.0, 80.0]"}}, "(20.0, 80.0, 80.0)"),
        ({"args": {"acceleration": [20.0, 80.0, 80.0], "joint_acceleration": "['.*_arm_3=60']"}}, None),
        (
            {"args": {"acceleration": [20.0, 80.0, 80.0], "joint_acceleration": [".*_arm_3=55"]}},
            "(20.0, 55.0-80.0, 80.0)",
        ),
        ({"args": {"acceleration": [20.0, 80.0, 80.0], "joint_acceleration": "['(=60']"}}, None),
        ({"args": {"acceleration": "garbled"}}, None),
    ],
    ids=["older tuple", "crisp_v6 list", "crisp_v7 override", "another override", "unreadable override", "unreadable"],
)
def test_acceleration_mismatch_is_reported(metadata, warning, dance_files, tmp_path, capsys):
    arrays = dance_files.motion_arrays(metadata=metadata)
    motion = dance_files.write_motion(tmp_path / "motion.npz", arrays)
    code, out, _ = make(capsys, "--motion", motion, "--output", tmp_path / "dance")
    assert code == 0
    expected = (
        f"warning: the motion was retargeted with acceleration limits (torso, arm, head) {warning} rad/s^2;"
        " the bundle sends (20.0, 60.0-80.0, 80.0)"
    )
    assert (expected in out.splitlines()) == (warning is not None)
    assert ("retargeted with" in out) == (warning is not None)


def test_per_joint_metadata_of_the_retargeter_is_compared_joint_by_joint(dance_files, tmp_path, capsys):
    """A motion that stores ``joint_acceleration_limit`` is compared with it, whatever its ``args`` say."""
    limits = {
        name: 60.0 if name.endswith("arm_3") else 20.0 if name.startswith("torso") else 80.0
        for name in tool.JOINT_NAMES
    }
    metadata = {"args": {"acceleration": "[20.0, 80.0, 80.0]"}, "joint_acceleration_limit": limits}
    motion = dance_files.write_motion(tmp_path / "motion.npz", dance_files.motion_arrays(metadata=metadata))
    code, out, _ = make(capsys, "--motion", motion, "--output", tmp_path / "dance")
    assert code == 0 and "retargeted with" not in out
    limits["head_0"] = 40.0
    motion = dance_files.write_motion(tmp_path / "other.npz", dance_files.motion_arrays(metadata=metadata))
    code, out, _ = make(capsys, "--motion", motion, "--output", tmp_path / "other")
    assert code == 0 and "(20.0, 60.0-80.0, 40.0-80.0) rad/s^2; the bundle sends (20.0, 60.0-80.0, 80.0)" in out


@pytest.mark.parametrize("metadata", [[20.0, 40.0, 40.0], "(20.0, 40.0, 40.0)", 3], ids=["list", "text", "number"])
def test_metadata_that_is_no_object_is_not_read(metadata, dance_files, tmp_path, capsys):
    """The runtime's loader accepts any JSON as metadata; the tool reads only an object."""
    motion = dance_files.write_motion(tmp_path / "motion.npz", dance_files.motion_arrays(metadata=metadata))
    code, out, _ = make(capsys, "--motion", motion, "--output", tmp_path / "dance")
    assert code == 0 and "warning" not in out


def test_frame_to_frame_acceleration_is_checked(dance_files, tmp_path, capsys):
    """right_arm_3 changes speed by 1 rad/s every frame at 100 fps, 100 rad/s^2 per step: a central difference of
    the velocities reads zero inside that stretch and half the step at its ends."""
    arrays = dance_files.motion_arrays(frames=50, fps=100.0)
    column = [str(name) for name in arrays["dof_names"]].index("right_arm_3")
    velocity = np.zeros(50)
    velocity[11:40:2] = 1.0
    arrays["dof_velocities"][:, column] = velocity
    arrays["dof_positions"][:, column] = -1.0 + np.concatenate(([0.0], np.cumsum(velocity[:-1]) * 0.01))
    assert np.abs(np.gradient(velocity, 0.01)).max() < 60.0
    motion = dance_files.write_motion(tmp_path / "chatter.npz", arrays)
    code, out, _ = make(capsys, "--motion", motion, "--output", tmp_path / "dance")
    assert code == 0
    # arm_3 is commanded 60 rad/s^2
    assert "warning: the motion's joint acceleration is 1.67 x the bundle's acceleration_limit at right_arm_3" in out


def test_existing_fixture_still_works(dance_bundle, tmp_path, capsys):
    """The repository's test motion, as the session tests' fixture makes it: its torso goes beyond the task's
    acceleration limit, which the tool reports without refusing."""
    assert load_dance_contract(dance_bundle).policy is None
    output = tmp_path / "dance"
    code, out, _ = make(capsys, "--motion", TEST_MOTION, "--output", output)
    assert code == 0
    line = next(line for line in out.splitlines() if line.lstrip().startswith("joint acceleration:"))
    match = re.search(r"peak (\d+\.\d+) x acceleration_limit at (\w+)", line)
    # 23.6 rad/s^2: the lab's check of the training motion test_groove_stance uses the same second differences
    # and finds the same torso_2 peak there
    assert match and match[2] == "torso_2" and float(match[1]) == pytest.approx(1.18, abs=0.01)
    assert "warning: the motion's joint acceleration is 1.18 x the bundle's acceleration_limit at torso_2" in out
    assert contract_of(output)["control"] == contract_of(dance_bundle)["control"]
