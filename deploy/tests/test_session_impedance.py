# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Joint impedance bundles: what the contract accepts and what an impedance run sends and checks.

An impedance bundle is made from the position bundle under test by rewriting its ``contract.json``
(the checksums cover the other files only), so these tests run before an impedance policy exists.
"""

import json
import shutil

import numpy as np
import pytest
from test_session import make_rig, schedule_factory, streamed_arm_targets

from rby1_reach_runtime.contract import ContractError, load_contract
from rby1_reach_runtime.robot_io import CUTOFF_FREQUENCY_PARAMETER
from rby1_reach_runtime.session import RunOptions

STIFFNESS = [900.0, 900.0, 900.0, 500.0, 500.0, 500.0, 1000.0]
TORQUE_LIMIT = [70.0, 70.0, 70.0, 40.0, 15.0, 15.0, 20.0]


def impedance_raw(raw: dict) -> dict:
    raw = json.loads(json.dumps(raw))
    # impedance bundles exist from version 3 on; a newer bundle keeps its version (and its commanded point)
    raw["schema_version"] = max(raw["schema_version"], 3)
    raw["control"]["mode"] = "impedance"
    raw["control"]["cutoff_frequency"] = None
    raw["impedance"] = {
        "joint_names": raw["action"]["joint_names"],
        "stiffness": STIFFNESS,
        "damping_ratio": 1.0,
        "torque_limit": TORQUE_LIMIT,
        "training": {"stiffness_in_training": [1302.0] * 3 + [689.0, 670.0, 670.0, 1063.0]},
    }
    return raw


def write_bundle(bundle_dir, tmp_path, raw):
    copy = tmp_path / "bundle"
    if copy.exists():
        shutil.rmtree(copy)
    shutil.copytree(bundle_dir, copy)
    (copy / "contract.json").write_text(json.dumps(raw))
    return copy


@pytest.fixture()
def impedance_contract(bundle_dir, tmp_path):
    raw = json.loads((bundle_dir / "contract.json").read_text())
    return load_contract(write_bundle(bundle_dir, tmp_path, impedance_raw(raw)))


@pytest.fixture()
def irig(impedance_contract, policy, workspace, dynamics, tmp_path):
    rig = make_rig(impedance_contract, policy, workspace, dynamics, tmp_path / "runs")
    rig.session.open(200.0)
    return rig


@pytest.mark.usefixtures("position_bundle")
def test_contract_reads_both_versions_and_controller_modes(contract, impedance_contract):
    assert contract.controller == "position" and contract.cutoff_frequency is not None
    assert contract.impedance is None
    assert impedance_contract.controller == "impedance" and impedance_contract.cutoff_frequency is None
    np.testing.assert_allclose(impedance_contract.impedance.stiffness, STIFFNESS)
    assert impedance_contract.impedance.damping_ratio == 1.0


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda raw: raw["impedance"].update(stiffness=STIFFNESS[:-1]), "one value per"),
        (lambda raw: raw["impedance"].update(damping_ratio=0.0), "damping ratio"),
        (lambda raw: raw["impedance"].update(torque_limit=[150.0] * 7), "torque limits"),
        (lambda raw: raw["control"].update(cutoff_frequency=5.0), "reference filter"),
        (lambda raw: raw.pop("impedance"), "impedance' block"),
        (lambda raw: raw["control"].update(mode="torque"), "controller mode"),
    ],
)
def test_contract_rejects_bad_impedance_settings(bundle_dir, tmp_path, change, message):
    raw = impedance_raw(json.loads((bundle_dir / "contract.json").read_text()))
    change(raw)
    with pytest.raises(ContractError, match=message):
        load_contract(write_bundle(bundle_dir, tmp_path, raw))


def test_hold_sends_impedance_for_the_arm_and_leaves_the_filter_alone(irig, workspace):
    result = irig.session.run(RunOptions(mode="hold", duration=1.0, settle_time=0.0), schedule_factory(workspace))
    assert result.outcome == "completed", result.reason
    streamed = [command for command in irig.robot.commands if command["streamed"]]
    assert streamed
    first = streamed[0]
    assert "right_arm_command_impedance" in first
    assert "torso_command_impedance" not in first and "left_arm_command_impedance" not in first
    np.testing.assert_allclose(first["right_arm_command_impedance"]["stiffness"], STIFFNESS)
    np.testing.assert_allclose(first["right_arm_command_impedance"]["torque_limit"], TORQUE_LIMIT)
    # no reference filter parameter is touched in impedance mode
    assert irig.robot.parameters[CUTOFF_FREQUENCY_PARAMETER] == irig.robot.stored_parameters[CUTOFF_FREQUENCY_PARAMETER]
    # the stream ends with a position command, so the arm is held by the position servo
    assert "right_arm_command_impedance" not in irig.robot.commands[-1]


def test_control_moves_the_arm_and_logs_the_impedance_reference(irig, workspace):
    result = irig.session.run(
        RunOptions(mode="control", duration=4.0, settle_time=1.0),
        schedule_factory(workspace, kind="offset", offset=(0.0, 0.0, 0.03)),
    )
    assert result.outcome == "completed", result.reason
    targets = streamed_arm_targets(irig)
    assert np.abs(np.diff(targets, axis=0)).max() > 0.0
    steps = np.genfromtxt(result.log_directory / "steps.csv", delimiter=",", names=True)
    reference = np.stack([steps[f"reference_right_arm_{i}"] for i in range(7)], axis=1)
    measured = np.stack([steps[f"q_right_arm_{i}"] for i in range(7)], axis=1)
    # the first feedback carries no reference yet (as on the robot); from then on it is logged
    assert not np.isfinite(reference[1]).any()
    assert np.all(np.isfinite(reference[2:]))
    # the logged reference is the generated one, not the measured position the state reports
    assert np.abs(reference[2:] - measured[2:]).max() > 1.0e-5
    # the commanded point may be the gripper's fingertips, 0.26 m beyond the wrist: there the policy's orientation
    # error adds to its position error (about 1.2 cm in simulation against 0.6 cm at the wrist)
    assert result.summary["final_position_error_m"] < 0.02


@pytest.mark.parametrize("value, feedbacks", [(0.0, 3), (5.8e300, 3)])
def test_uninitialized_feedback_is_not_taken_for_a_reference(irig, workspace, value, feedbacks):
    # the vendor core reports zeros, the robot garbage, before the controller has generated a reference
    irig.robot.uninitialized_value = value
    irig.robot.uninitialized_feedback = feedbacks
    result = irig.session.run(RunOptions(mode="hold", duration=1.0, settle_time=0.0), schedule_factory(workspace))
    assert result.outcome == "completed", result.reason


def test_a_reference_that_never_starts_stops_the_run(irig, workspace):
    irig.robot.uninitialized_value = 0.0
    irig.robot.uninitialized_feedback = 10_000
    result = irig.session.run(RunOptions(mode="hold", duration=2.0, settle_time=0.0), schedule_factory(workspace))
    assert result.outcome == "stopped"
    assert "impedance_feedback" in result.reason


def test_external_push_stops_the_run_and_holds_the_arm(irig, workspace):
    irig.robot.external_torque[irig.robot.model_instance.right_arm_idx[3]] = 30.0
    result = irig.session.run(RunOptions(mode="hold", duration=3.0, settle_time=0.0), schedule_factory(workspace))
    assert result.outcome == "stopped"
    assert "impedance_tracking" in result.reason or "torque_saturation" in result.reason
    assert "right_arm_command_impedance" not in irig.robot.commands[-1]


def test_torque_saturation_stops_the_run(irig, workspace):
    # a push just above the roll joint's 20 N*m limit: the joint saturates and drifts slowly
    irig.robot.external_torque[irig.robot.model_instance.right_arm_idx[6]] = 21.0
    result = irig.session.run(RunOptions(mode="hold", duration=3.0, settle_time=0.0), schedule_factory(workspace))
    assert result.outcome == "stopped"
    assert "torque_saturation" in result.reason


def test_analyze_run_reports_the_impedance_reference(irig, workspace, impedance_contract, monkeypatch, capfd):
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    import analyze_run

    result = irig.session.run(
        RunOptions(mode="control", duration=3.0, settle_time=1.0),
        schedule_factory(workspace, kind="offset", offset=(0.0, 0.0, 0.03)),
    )
    assert result.outcome == "completed", result.reason
    monkeypatch.setattr(
        sys, "argv", ["analyze_run", "--bundle", str(impedance_contract.directory), "--run", str(result.log_directory)]
    )
    assert analyze_run.main() == 0
    output = capfd.readouterr().out
    assert "joint impedance: stiffness" in output
    assert "generated reference against the controller model" in output
