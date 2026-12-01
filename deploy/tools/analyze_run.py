#!/usr/bin/env python3
# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Compare a recorded run with the controller model the policy was trained with.

The joint targets of the run are fed to the model of the robot's joint position controller. The
predicted joint motion is compared with the measured one. A second pass searches for the filter
cutoff frequency and command delay that explain the measurement best; if they differ clearly from
the trained values, the training environment should be changed to them and the policy retrained.

Use it on ``hold``, ``replay`` and ``control`` runs. Needs no robot.

.. code-block:: bash

    python3 tools/analyze_run.py --bundle bundles/<name> --run runs/<run>
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rby1_reach_runtime.contract import load_contract  # noqa: E402
from rby1_reach_runtime.reference_model import simulate_core_reference, simulate_reference  # noqa: E402

IMPEDANCE_DELAY_CANDIDATES = tuple(round(0.002 * i, 3) for i in range(21))
"""Command delays tried when matching the controller's generated reference [s] (0-40 ms)."""

IMPEDANCE_START_TRANSIENT = 0.3
"""Start of an impedance stream left out of the reference comparison [s]: the controller blends into it."""
"""Command delays tried for the joint impedance controller [s]."""

CUTOFF_CANDIDATES = (2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 15.0)
"""Filter cutoff frequencies tried when fitting the model to the run [Hz]."""

DELAY_CANDIDATES = (0.0, 0.004, 0.008, 0.012, 0.016, 0.02, 0.03, 0.04, 0.06)
"""Command delays tried when fitting the model to the run [s]."""


def load_run(directory: Path) -> tuple[dict[str, np.ndarray], dict]:
    """Return the columns of ``steps.csv`` by name and the content of ``run.json``."""
    header = (directory / "steps.csv").read_text().splitlines()[0].split(",")
    rows = np.atleast_2d(np.loadtxt(directory / "steps.csv", delimiter=",", skiprows=1))
    with open(directory / "run.json") as file:
        metadata = json.load(file)
    return {name: rows[:, i] for i, name in enumerate(header)}, metadata


def block(columns: dict[str, np.ndarray], prefix: str, joint_names: tuple[str, ...]) -> np.ndarray:
    """Return the columns of one quantity for all commanded joints. Shape is (steps, joints)."""
    return np.stack([columns[f"{prefix}_{name}"] for name in joint_names], axis=1)


def main() -> int:
    """Analyze one run and print the result."""
    parser = argparse.ArgumentParser(description="Compare a recorded run with the trained controller model.")
    parser.add_argument("--bundle", required=True, help="Directory of the policy bundle the run used.")
    parser.add_argument("--run", required=True, help="Directory of the run record.")
    parser.add_argument(
        "--time-scale",
        type=float,
        default=1.0,
        help="Controller seconds per wall-clock second (1 on the robot; the vendor simulator reports its"
        " real-time factor, about 0.75). Joint impedance runs only.",
    )
    args = parser.parse_args()

    contract = load_contract(args.bundle)
    columns, metadata = load_run(Path(args.run))
    if metadata["bundle"]["contract_sha256"] != contract.sha256:
        print("error: the run was recorded with another bundle.")
        return 1
    names = contract.arm_joint_names
    measured = block(columns, "q", names)
    targets = block(columns, "target", names)
    robot_reference = block(columns, "reference", names)
    mode = metadata["mode"]
    print(f"run: {args.run} ({mode}, {metadata['outcome']['result']}, {len(measured)} steps)")
    if metadata["outcome"]["reason"]:
        print(f"  stopped: {metadata['outcome']['reason']}")
    for key, value in metadata["summary"].items():
        print(f"  {key}: {value}")
    if mode == "dry-run":
        print("\nNothing was sent in a dry run, so there is no motion to compare with the model.")
        return 0

    period_ms = np.diff(columns["time"]) * 1000.0
    late = int((period_ms > 1.5e3 / contract.rate).sum())
    print(f"\ncontrol steps longer than 1.5 periods: {late} of {len(period_ms)}")
    if contract.controller == "impedance":
        return analyze_impedance(contract, columns, measured, targets, robot_reference, args.time_scale)

    model = dict(
        rate=contract.rate,
        controller_period=contract.controller_period,
        velocity_limit=contract.velocity_limit,
        acceleration_limit=contract.acceleration_limit,
        minimum_time=contract.minimum_time,
    )
    travel = np.abs(measured - measured[0]).max(axis=0)
    predicted = simulate_reference(targets, measured[0], cutoff_frequency=contract.cutoff_frequency, **model)
    error = predicted - measured
    print(f"\nmeasured motion against the trained model (cutoff {contract.cutoff_frequency:g} Hz, no delay)")
    print(f"  {'joint':<14}{'travel [rad]':>14}{'rms error [rad]':>18}{'max error [rad]':>18}")
    for i, name in enumerate(names):
        rms, peak = np.sqrt(np.mean(error[:, i] ** 2)), np.abs(error[:, i]).max()
        print(f"  {name:<14}{travel[i]:>14.4f}{rms:>18.5f}{peak:>18.5f}")
    if np.isfinite(robot_reference).all():
        difference = np.abs(robot_reference - predicted).max()
        tracking = np.abs(robot_reference - measured).max()
        print(f"  largest difference between the model and the reference the robot reports: {difference:.5f} rad")
        print(f"  largest difference between that reference and the measured position: {tracking:.5f} rad")

    if travel.max() < 0.02:
        print("\nThe joints moved less than 0.02 rad: too little motion to fit the model.")
        return 0
    best = None
    for cutoff in CUTOFF_CANDIDATES:
        for delay in DELAY_CANDIDATES:
            fitted = simulate_reference(targets, measured[0], cutoff_frequency=cutoff, delay=delay, **model)
            rms = float(np.sqrt(np.mean((fitted - measured) ** 2)))
            if best is None or rms < best[0]:
                best = (rms, cutoff, delay)
    trained_rms = float(np.sqrt(np.mean(error**2)))
    print("\nbest fit of the model to the measured motion")
    print(f"  cutoff {best[1]:g} Hz, delay {best[2] * 1000:.0f} ms: rms error {best[0]:.5f} rad")
    print(f"  trained values (cutoff {contract.cutoff_frequency:g} Hz, no delay): rms error {trained_rms:.5f} rad")
    print("  Training randomized the cutoff by a factor of 0.8 to 1.25. A best fit outside that range,")
    print("  or a delay above one control period, is a reason to change the training environment.")
    return 0


def analyze_impedance(contract, columns, measured, targets, robot_reference, time_scale: float = 1.0) -> int:
    """Joint impedance runs: the generated reference against the controller model, and the tracking.

    The logged reference is the controller's (command feedback of the previous step). It is compared
    with the exact trapezoidal generator re-planned by the sent targets, over a grid of command
    delays. The tracking error and the steady-state error per target show how the arm followed it.
    """
    # the controller's clock, which a simulator slower than real time runs behind the wall clock
    times = columns["time"] * time_scale
    valid = np.isfinite(robot_reference).all(axis=1)
    if valid.sum() < 10:
        print("\nThe run has no impedance reference (command feedback); nothing to compare.")
        return 0
    print(
        f"\njoint impedance: stiffness {contract.impedance.stiffness.tolist()}, damping ratio"
        f" {contract.impedance.damping_ratio:g}, torque limit {contract.impedance.torque_limit.tolist()}"
    )
    # the feedback logged in a row came back with the previous row's command: it describes the controller
    # one step earlier
    step = float(np.median(np.diff(times)))
    sample_times = times - times[0] - step
    later = valid & (times - times[0] >= IMPEDANCE_START_TRANSIENT)
    compared = later if later.sum() >= 10 else valid
    best = None
    for delay in IMPEDANCE_DELAY_CANDIDATES:
        model_t, model_p, _ = simulate_core_reference(
            targets,
            times,
            measured[0],
            controller_period=contract.controller_period,
            velocity_limit=contract.velocity_limit,
            acceleration_limit=contract.acceleration_limit,
            minimum_time=contract.minimum_time,
            cutoff_frequency=None,
            delay=delay,
            duration=float(times[-1] - times[0] + 0.05),
        )
        index = np.clip(np.searchsorted(model_t, sample_times, side="right") - 1, 0, len(model_t) - 1)
        difference = model_p[index] - robot_reference
        rms = float(np.sqrt(np.mean(difference[compared] ** 2)))
        if best is None or rms < best[0]:
            start = difference[valid & ~compared]
            start_max = float(np.abs(start).max()) if start.size else 0.0
            best = (rms, delay, float(np.abs(difference[compared]).max()), start_max)
    span = "after the first" if compared is later else "including the first"
    print(f"  generated reference against the controller model ({span} {IMPEDANCE_START_TRANSIENT:g} s):")
    print(f"    best delay {best[1] * 1000:.0f} ms, rms {best[0]:.5f} rad, max {best[2]:.5f} rad")
    if compared is later:
        print(f"    largest difference in the first {IMPEDANCE_START_TRANSIENT:g} s: {best[3]:.5f} rad")
    print("    (training assumed the exact generator; within 0.002 rad rms it matches)")
    tracking = robot_reference[valid] - measured[valid]
    print(f"  {'joint':<14}{'rms tracking [rad]':>20}{'p99.9 [rad]':>14}{'final error [deg]':>20}")
    final = np.degrees(robot_reference[valid][-50:] - measured[valid][-50:]).mean(axis=0)
    for i, name in enumerate(contract.arm_joint_names):
        p999 = float(np.percentile(np.abs(tracking[:, i]), 99.9))
        print(f"  {name:<14}{np.sqrt(np.mean(tracking[:, i] ** 2)):>20.5f}{p999:>14.5f}{final[i]:>20.3f}")
    expected = contract.impedance.training.get("expected_tracking_p999")
    if expected is not None:
        print(f"  simulation p99.9 tracking error per joint: {expected}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
