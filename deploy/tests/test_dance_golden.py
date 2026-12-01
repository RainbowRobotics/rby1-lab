# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Golden record of the dance command law: five fake runs step by step against a stored record.

What a dance streams (joint targets, base velocity) follows from the reference motion, the policy's actions, the
speed scale, the correction ramp, the interpolation between decisions and the clipping. These runs pin all of it,
with what the fake robot measured and the policy answered, so that a restructuring of ``DanceSession.run`` keeps
the numbers and a change of the law (including of the base velocity the policy observes) shows up here.

The policy is elementwise, so the numbers do not depend on a BLAS library. Rewrite the record only for an intended
change of the law and review it with that change::

    RBY1_DANCE_GOLDEN_UPDATE=1 .venv/bin/python -m pytest -p no:cacheprovider tests/test_dance_golden.py
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest
from test_dance import make_rig, policy_bundle

from rby1_reach_runtime.dance_contract import BASE_DOF_NAMES, load_dance_contract
from rby1_reach_runtime.dance_session import DanceOptions

GOLDEN = Path(__file__).resolve().parent / "data/dance_commands_golden.npz"
UPDATE = os.environ.get("RBY1_DANCE_GOLDEN_UPDATE") == "1"
TOLERANCE = 1e-5
"""Absolute tolerance, sized to what the record can hold rather than to float64. ``steps.csv`` keeps 7 significant
digits, so a value between 1 and 10 reads 1e-6 off when an ulp moves its last digit, and the fake robot's trajectory
generator turns a 1e-15 relative change of the policy output into a few 1e-9 rad. Such ulp changes come from tanh on
another CPU (aarch64 on the robot's UPC, AVX-512 on x86) and must not invite a rewrite of the record; a 1 % change of
the observed base velocity or a 0.1 ms shift of the command time still fails."""

CASES = {
    "playback_half": {"mode": "playback", "speed_scale": 0.5, "duration": 2.0},
    "playback_full": {"mode": "playback", "speed_scale": 1.0, "duration": 2.0},
    "control_hold": {"mode": "control", "speed_scale": 1.0, "duration": 2.0, "interpolation": "hold"},
    "control_smooth_half": {"mode": "control", "speed_scale": 0.5, "duration": 2.0, "interpolation": "smooth"},
    "control_no_base": {
        "mode": "control",
        "speed_scale": 1.0,
        "duration": 1.0,
        "use_base": False,
        "interpolation": "hold",
    },
}


def compared_columns(joint_names) -> list[str]:
    """Columns of ``steps.csv`` the record keeps: the command law's inputs and outputs, not timing or diagnostics."""
    return [
        "motion_time",
        *(f"target_{name}" for name in joint_names),
        *(f"se2_{axis}" for axis in ("vx", "vy", "wz")),
        *(f"q_{name}" for name in joint_names),
        *(f"controller_{name}" for name in joint_names),
        *(f"reference_{name}" for name in BASE_DOF_NAMES),
        *(f"action_{i}" for i in range(len(joint_names) + 3)),
    ]


def golden_policy(terms):
    """Joint actions from the reference joints, base actions from the observed base velocity (measured, or the
    reference with ``use_base=False``), 0.3 tanh of each."""
    starts, offset = {}, 0
    for term in terms:
        starts[term["name"]] = offset
        offset += term["size"]
    n_joints = next(term["size"] for term in terms if term["name"] == "actions") - 3
    joints = slice(starts["reference_joints"], starts["reference_joints"] + n_joints)
    base_velocity = slice(starts["base_velocity"], starts["base_velocity"] + 3)

    def policy(observation):
        observed = np.concatenate([observation[joints], observation[base_velocity]]).astype(np.float64)
        return 0.3 * np.tanh(observed)

    return policy


def run_case(name: str, bundle: Path, dynamics, tmp_path: Path) -> tuple[list[str], np.ndarray]:
    options = dict(CASES[name])
    interpolation = options.pop("interpolation", None)
    policy = None
    if options["mode"] == "control":
        bundle, terms = policy_bundle(bundle, tmp_path)
        # written even where it equals the loader's default, so a bundle tool that starts writing it keeps the case
        raw = json.loads((bundle / "contract.json").read_text())
        raw["control"]["target_interpolation"] = interpolation
        raw["control"]["se2"]["reference_interpolation"] = interpolation
        (bundle / "contract.json").write_text(json.dumps(raw))
        policy = golden_policy(terms)
    rig = make_rig(bundle, dynamics, tmp_path / "runs", policy=policy)
    result = rig.session.run(DanceOptions(posture_duration=2.0, **options))
    assert result.outcome == "completed", result.reason
    path = result.log_directory / "steps.csv"
    header = path.read_text().splitlines()[0].split(",")
    rows = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    columns = compared_columns(rig.contract.joint_names)
    return columns, rows[:, [header.index(column) for column in columns]]


def write_case(name: str, columns: list[str], values: np.ndarray) -> None:
    record = {}
    if GOLDEN.is_file():
        with np.load(GOLDEN) as data:
            record = {key: data[key] for key in data.files}
    record["columns"] = np.array(columns)
    record[name] = values.astype(np.float64)
    GOLDEN.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(GOLDEN, **record)


@pytest.mark.parametrize("name", list(CASES))
def test_dance_commands_match_the_golden_record(name, dance_bundle, dance_dynamics, tmp_path):
    columns, values = run_case(name, dance_bundle, dance_dynamics, tmp_path)
    if UPDATE:
        write_case(name, columns, values)
        pytest.skip(f"rewrote '{name}' in {GOLDEN}")
    with np.load(GOLDEN) as data:
        assert [str(column) for column in data["columns"]] == columns
        expected = data[name]
    assert values.shape == expected.shape, "another number of steps"
    # playback has no actions: NaN in both
    different = ~((np.abs(values - expected) <= TOLERANCE) | (np.isnan(values) & np.isnan(expected)))
    if different.any():
        step, column = np.argwhere(different)[0]
        pytest.fail(
            f"{different.sum()} values differ from the golden record; the first at step {step}, '{columns[column]}':"
            f" {values[step, column]:.10g} instead of {expected[step, column]:.10g}"
        )


def test_golden_record_has_every_case(dance_bundle):
    contract = load_dance_contract(dance_bundle)
    columns = compared_columns(contract.joint_names)
    with np.load(GOLDEN) as data:
        assert set(CASES) <= set(data.files)
        assert [str(column) for column in data["columns"]] == columns
        for name, options in CASES.items():
            assert data[name].dtype == np.float64
            assert data[name].shape == (round(options["duration"] * contract.rate), len(columns)), name
