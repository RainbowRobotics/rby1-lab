# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The hardware version of a dance bundle: what the contract says, what the runtime refuses when it connects, and
which robot description the tools take.

A bundle made for one hardware version (Model M v1.2, v1.3) has the joint names of the other, so nothing but this
check keeps it off a robot whose wrist axes, joint ranges and link lengths differ.
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from fake_sdk import FakeClock, FakeRobot, FakeSdk
from test_dance_contract import replaced, repository_dance_bundles, rewritten

import run_dance
from rby1_reach_runtime.contract import ContractError
from rby1_reach_runtime.dance_contract import (
    LEGACY_ROBOT_MODEL_VERSION,
    hardware_version,
    load_dance_contract,
    motion_hardware_version,
)
from rby1_reach_runtime.dance_io import DanceRobotIO

DEPLOY_DIR = Path(__file__).resolve().parents[1]
LAB_DATA = DEPLOY_DIR.parent / "src/rby1_lab/assets/data"
M_V13_URDF = LAB_DATA / "robots/rby1/urdf/rby1_m_v1.3.urdf"
M_V13_MOTION = LAB_DATA / "motions/test_groove_stance_m_v1.3.npz"
"""The lab's default motion of the v1.3 dance task, whose metadata names the hardware version."""

if str(DEPLOY_DIR / "tools") not in sys.path:
    sys.path.insert(0, str(DEPLOY_DIR / "tools"))

import make_playback_bundle  # noqa: E402


def _tool(name: str):
    spec = importlib.util.spec_from_file_location(f"{name}_for_versions", DEPLOY_DIR / "tools" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def bundle(dance_files, tmp_path) -> Path:
    """A playback bundle as the tool wrote it before it named a hardware version."""
    return dance_files.write_playback_bundle(tmp_path / "bundle")


@pytest.fixture(scope="module")
def v13_bundle(tmp_path_factory) -> Path:
    """Playback bundle of the lab's v1.3 test motion, made by the tool users run."""
    if not M_V13_MOTION.is_file():
        pytest.skip(f"no v1.3 test motion: {M_V13_MOTION}")
    return make_playback_bundle.build_bundle(M_V13_MOTION, tmp_path_factory.mktemp("v13") / "dance")


def connect(bundle: Path, reported: str, stated: str | None = None, model: str = "M") -> DanceRobotIO:
    """Connect the runtime to a fake robot that reports ``reported`` as its hardware version."""
    contract = load_dance_contract(bundle)
    wheels = 4 if model == "M" else 2
    robot = FakeRobot(FakeClock(), None, np.zeros(wheels + 22), model_name=model, model_version=reported)
    io = DanceRobotIO(FakeSdk(robot), "fake:50051", contract, robot_model=model.lower(), robot_model_version=stated)
    io.connect()
    return io


def refused(*args, **kwargs) -> str:
    with pytest.raises(ContractError) as error:
        connect(*args, **kwargs)
    return str(error.value)


@pytest.mark.parametrize(
    "text, version",
    [("v1.2", (1, 2)), ("v1.3", (1, 3)), ("1.3", (1, 3)), ("V1.2.1", (1, 2)), (" v1.10 ", (1, 10))]
    + [(text, None) for text in ("", "fake", "v1", "1.x", "v1.3b", "model 1.3")],
)
def test_hardware_version_reads_major_and_minor(text, version):
    assert hardware_version(text) == version


def test_motion_names_its_hardware_version_or_none():
    assert motion_hardware_version({"robot_model": {"key": "m_v1.3", "version": "v1.3"}}) == "v1.3"
    # the loader accepts any JSON as metadata
    for metadata in ({}, None, [], "v1.3", {"robot_model": "v1.3"}, {"robot_model": {"version": 1.3}}):
        assert motion_hardware_version(metadata) is None
    assert motion_hardware_version({"robot_model": {"version": "new"}}) is None


def test_bundle_without_the_entry_is_a_v12_bundle(bundle):
    assert "model_version" not in json.loads((bundle / "contract.json").read_text())["robot"]
    assert load_dance_contract(bundle).robot_model_version == LEGACY_ROBOT_MODEL_VERSION == "v1.2"
    assert (
        load_dance_contract(rewritten(bundle, replaced("v1.3", "robot", "model_version"))).robot_model_version == "v1.3"
    )


@pytest.mark.parametrize("value", ["", "new", "1.x", 1.3, None, ["v1.3"]])
def test_contract_refuses_what_is_no_hardware_version(bundle, value):
    with pytest.raises(ContractError, match=r"contract\.json: robot\.model_version "):
        load_dance_contract(rewritten(bundle, replaced(value, "robot", "model_version")))


@pytest.mark.parametrize("path", repository_dance_bundles())
def test_repository_bundles_run_on_their_own_version_only(path):
    # a bundle exported before the entry loads as before and is a v1.2 one; one exported since names its version
    contract = load_dance_contract(path)
    named = json.loads((path / "contract.json").read_text())["robot"].get("model_version")
    assert contract.robot_model_version == (named or "v1.2")
    own = contract.robot_model_version
    other = "v1.3" if own == "v1.2" else "v1.2"
    assert connect(path, own).robot_model_version == own
    assert f"The bundle is for hardware version {own}, the robot at fake:50051 is {other}" in refused(path, other)


def test_robot_of_the_bundles_version_connects(bundle):
    io = connect(bundle, "v1.2")
    assert (io.robot_model_version, io.reported_model_version, io.stated_model_version) == ("v1.2", "v1.2", None)
    # a patch number is the same hardware; Model A shares the torso, arms and head of its version
    assert connect(bundle, "v1.2.1").robot_model_version == "v1.2.1"
    assert connect(bundle, "v1.2", model="A").robot_model == "A"


def test_robot_of_another_version_is_refused(bundle):
    message = refused(bundle, "v1.3")
    assert "The bundle is for hardware version v1.2, the robot at fake:50051 is v1.3" in message
    assert "Use a bundle made for v1.3" in message
    assert "is v1.1" in refused(bundle, "v1.1", model="A")
    v13 = rewritten(bundle, replaced("v1.3", "robot", "model_version"))
    assert connect(v13, "v1.3").robot_model_version == "v1.3"
    assert "The bundle is for hardware version v1.3, the robot at fake:50051 is v1.2" in refused(v13, "v1.2")
    # there is no Model A of v1.3: a v1.3 bundle does not run on a Model A, whose wrists are the v1.2 ones
    assert "is v1.2" in refused(v13, "v1.2", model="A")


@pytest.mark.parametrize("reported", ["", "v1.0", " "])
def test_robot_without_a_version_needs_the_operators_statement(bundle, reported):
    message = refused(bundle, reported)
    assert "reports no hardware version" in message and "--robot-model-version" in message
    io = connect(bundle, reported, stated="v1.2")
    assert (io.robot_model_version, io.reported_model_version, io.stated_model_version) == ("v1.2", reported, "v1.2")
    # the statement is compared like a report
    assert "the robot at fake:50051 is v1.3" in refused(bundle, reported, stated="v1.3")
    assert "'latest' is not a hardware version" in refused(bundle, reported, stated="latest")


def test_statement_does_not_overrule_the_robots_report(bundle):
    message = refused(bundle, "v1.3", stated="v1.2")
    assert "reports hardware version v1.3; --robot-model-version says v1.2" in message
    # one that agrees is accepted, one that the robot cannot be compared with is not
    assert connect(bundle, "v1.2", stated="v1.2").robot_model_version == "v1.2"
    assert "reports the hardware version 'prototype'" in refused(bundle, "prototype")
    assert "reports the hardware version 'prototype'" in refused(bundle, "prototype", stated="v1.2")


def test_motion_made_for_another_version_than_the_contract_is_refused(v13_bundle, tmp_path):
    assert load_dance_contract(v13_bundle).robot_model_version == "v1.3"
    # the contract of a v1.2 bundle around the v1.3 motion, as a bundle put together by hand would be
    raw = json.loads((v13_bundle / "contract.json").read_text())
    for value, said in (("v1.2", "'v1.2'"), (None, "'v1.2' (a contract without it is v1.2)")):
        mixed = tmp_path / f"mixed_{value}"
        mixed.mkdir()
        (mixed / "motion.npz").write_bytes((v13_bundle / "motion.npz").read_bytes())
        robot = {"model": "m"} | ({} if value is None else {"model_version": value})
        (mixed / "contract.json").write_text(json.dumps(raw | {"robot": robot}))
        with pytest.raises(ContractError) as error:
            load_dance_contract(mixed)
        assert "robot.model_version is 'v1.2'" in str(error.value) and said.split(" (")[-1] in str(error.value)
        assert "the motion motion.npz was retargeted for v1.3" in str(error.value)


def test_playback_tool_names_the_version_of_the_motion(v13_bundle, bundle, dance_files, tmp_path):
    raw = json.loads((v13_bundle / "contract.json").read_text())
    assert raw["robot"] == {"model": "m", "model_version": "v1.3"}
    assert raw["task"] == "Rby1Lab-Dance-RBY1-M-v1.3 (playback)"
    # a motion from before the retargeter named a version is a v1.2 one
    plain = make_playback_bundle.build_bundle(dance_files.write_motion(tmp_path / "plain.npz"), tmp_path / "plain")
    raw = json.loads((plain / "contract.json").read_text())
    assert (raw["robot"], raw["task"]) == ({"model": "m", "model_version": "v1.2"}, "Rby1Lab-Dance-RBY1-M (playback)")
    # the control block of a v1.2 bundle is not copied around a v1.3 motion
    with pytest.raises(make_playback_bundle.BundleError, match="is a bundle for hardware v1.2, the motion .* v1.3"):
        make_playback_bundle.build_bundle(M_V13_MOTION, tmp_path / "copied", control_from=bundle)
    assert not (tmp_path / "copied").exists()
    copied = make_playback_bundle.build_bundle(M_V13_MOTION, tmp_path / "copied", control_from=v13_bundle)
    assert load_dance_contract(copied).robot_model_version == "v1.3"


def test_run_dance_takes_the_operators_statement(bundle, tmp_path, capsys):
    def run(reported: str, *options: str) -> str:
        robot = FakeRobot(FakeClock(), None, np.zeros(26), model_version=reported)
        arguments = ["--bundle", str(bundle), "--address", "fake:50051", "--log-dir", str(tmp_path / "runs")]
        arguments += options
        assert run_dance.main(arguments, sdk=FakeSdk(robot)) == 1
        return capsys.readouterr().out

    out = run("")
    assert "hardware v1.2, contract" in out.splitlines()[0]
    assert "error: The robot at fake:50051 reports no hardware version ('')" in out
    assert "pass it with --robot-model-version" in out
    out = run("", "--robot-model-version", "v1.3")
    assert "error: The bundle is for hardware version v1.2, the robot at fake:50051 is v1.3" in out
    assert "error: The robot at fake:50051 reports hardware version v1.3; --robot-model-version says v1.2" in run(
        "v1.3", "--robot-model-version", "v1.2"
    )
    # refused when connecting: no run was recorded
    assert not (tmp_path / "runs").exists()


def test_v13_bundle_is_rehearsed_on_a_v13_robot_and_records_the_versions(v13_bundle, tmp_path, capfd):
    pytest.importorskip("rby1_sdk")
    if not M_V13_URDF.is_file():
        pytest.skip(f"robot description not found: {M_V13_URDF}")
    rehearsal = _tool("fake_rehearsal")
    assert rehearsal.main([str(v13_bundle), "--log-dir", str(tmp_path)]) == 0
    printed = capfd.readouterr().out
    assert "playback only, hardware v1.3" in printed
    assert "no Model A runs: there is no Model A of hardware v1.3" in printed
    assert "model M playback 1x: completed" in printed and printed.rstrip().endswith("2 of 2 runs completed")
    records = [json.loads(path.read_text()) for path in sorted(tmp_path.rglob("run.json"))]
    assert len(records) == 2
    for record in records:
        assert record["robot_model_version"] == {"bundle": "v1.3", "robot": "v1.3", "reported": "v1.3", "stated": None}
    # the descriptions are those of the bundle's version
    assert set(rehearsal.load_dynamics(rehearsal.URDF_DIR, "v1.3")) == {"M"}
    assert set(rehearsal.load_dynamics(rehearsal.URDF_DIR)) == {"M", "A"}
    with pytest.raises(ValueError, match="no robot description for hardware version v1.4"):
        rehearsal.load_dynamics(rehearsal.URDF_DIR, "v1.4")


def test_clearance_is_checked_with_the_description_of_the_motions_version(v13_bundle, dance_bundle, capsys):
    pytest.importorskip("rby1_sdk")
    if not M_V13_URDF.is_file():
        pytest.skip(f"robot description not found: {M_V13_URDF}")
    clearance = _tool("check_motion_clearance")

    def description(source: Path) -> str:
        assert clearance.main([str(source), "--threshold", "0.0"]) == 0
        return json.loads(capsys.readouterr().out)["robot_description"]

    assert description(v13_bundle) == description(M_V13_MOTION) == "rby1_m_v1.3.urdf"
    assert description(dance_bundle) == description(dance_bundle / "motion.npz") == "rby1_m_v1.2.urdf"
