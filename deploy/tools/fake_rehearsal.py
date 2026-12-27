#!/usr/bin/env python3
# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Rehearse a dance bundle on the fake robot of the tests: no robot connection, nothing moves.

Runs the runtime's own session (``DanceSession``, the code ``run_dance.py`` runs) against ``tests/fake_sdk.py``, a
robot that follows its joint commands exactly, on a simulated clock. For a policy bundle: the policy's parity with
its exported trace, a dry run, then control at each ``--speed`` on Model M with the base and on Model A in place,
then playback at 1x. The fake robot is of the bundle's hardware version; a version without a Model A (v1.3) is
rehearsed on Model M only. For a playback bundle: the dry run and the playback. One line per run: outcome, steps, the
smallest link distance and when, base and tracking error.

What it shows: the bundle loads, the contract, the policy and the command path agree, the session's stops do not
trip on a robot that tracks perfectly, and how close the links come when the commands are followed exactly. What it
does not show: the real robot's tracking lag, speed and current limits, balance. The fake robot has no dynamics.

Exit code 0: every run completed; 1: a run stopped or raised; 2: it cannot run (no rby1-sdk, no robot description,
a bundle the runtime refuses).

.. code-block:: bash

    cd deploy
    .venv/bin/python tools/fake_rehearsal.py bundles/dance_upload_63-77_crisp_v17
    python3 tools/fake_rehearsal.py bundles/<name> --urdf-dir <folder with the robot descriptions>  # UPC
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

import numpy as np

DEPLOY_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DEPLOY_DIR))
sys.path.insert(0, str(DEPLOY_DIR / "tests"))
sys.path.insert(0, str(DEPLOY_DIR / "tools"))

from analyze_dance_run import load_steps  # noqa: E402
from fake_sdk import FakeClock, FakeRobot, FakeSdk  # noqa: E402

from rby1_reach_runtime.contract import ContractError  # noqa: E402
from rby1_reach_runtime.dance_contract import check_dance_policy, load_dance_contract  # noqa: E402
from rby1_reach_runtime.dance_io import DanceRobotIO  # noqa: E402
from rby1_reach_runtime.dance_session import DanceOptions, DanceSession  # noqa: E402
from rby1_reach_runtime.policy import load_policy  # noqa: E402

URDF_DIR = DEPLOY_DIR.parent / "src/rby1_lab/assets/data/robots/rby1/urdf"
"""Robot descriptions of the rby1_lab repository; a deploy directory copied alone (UPC) has none, hence
``--urdf-dir``."""

TRACE_FILE = "trace.npz"
"""Observations and actions the export recorded from the trained policy (policy bundles)."""

URDF_FILES = {
    "v1.2": {"M": "rby1_m_v1.2.urdf", "A": "rby1_a_v1.2.urdf"},
    "v1.3": {"M": "rby1_m_v1.3.urdf"},
}
"""Robot descriptions of the fake robot per hardware version of the bundle. A version without a Model A description
is rehearsed on Model M only: the runtime refuses a robot of another version than the bundle's."""
WHEELS = {"M": ("wheel_fr", "wheel_fl", "wheel_rr", "wheel_rl"), "A": ("right_wheel", "left_wheel")}
UPPER_BODY = (
    *(f"torso_{i}" for i in range(6)),
    *(f"right_arm_{i}" for i in range(7)),
    *(f"left_arm_{i}" for i in range(7)),
    "head_0",
    "head_1",
)

DRY_RUN_DURATION = 5.0
"""Length of the dry run [s]: it sends nothing, a few seconds show that the loop runs."""

STREAM_OPEN_TIMEOUT = 200.0
"""Simulated time the session may wait for the fake robot [s]."""


def load_dynamics(urdf_dir: Path, version: str = "v1.2") -> dict:
    """rby1-sdk dynamics models of the robots of hardware ``version`` from ``urdf_dir`` (the fake robot's kinematics),
    by model: ``"M"`` and, where the version has one, ``"A"``."""
    import rby1_sdk

    if version not in URDF_FILES:
        raise ValueError(f"no robot description for hardware version {version}; known: {', '.join(URDF_FILES)}")
    files = URDF_FILES[version]
    missing = [name for name in files.values() if not (urdf_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"{urdf_dir} has no {', '.join(missing)} (--urdf-dir)")
    load = rby1_sdk.dynamics.load_robot_from_urdf
    robot_classes = {"M": rby1_sdk.dynamics.Robot_26, "A": rby1_sdk.dynamics.Robot_24}
    return {model: robot_classes[model](load(str(urdf_dir / name), "base")) for model, name in files.items()}


def trace_parity(contract, policy) -> float | None:
    """Largest difference between the policy's actions and those its export recorded, None without a trace."""
    path = contract.path(TRACE_FILE)
    if not path.is_file():
        return None
    with np.load(path) as trace:
        observations, actions = trace["observation"].astype(np.float32), trace["action"]
    return max(float(np.abs(policy(o) - a).max()) for o, a in zip(observations, actions, strict=True))


def link_distance_report(log_directory: Path, speed_scale: float) -> str:
    """When the links were closest and for how long of the motion they were under 3 cm, from the run's step log."""
    steps = load_steps(log_directory / "steps.csv")
    moving = steps["motion_time"] > 0
    distance, motion_time = steps["link_distance"][moving], steps["motion_time"][moving]
    if not np.isfinite(distance).any():
        return "no link distance in the step log"
    step = float(np.median(np.diff(steps["time"]))) * speed_scale  # motion time per control step [s]
    closest, under = motion_time[np.nanargmin(distance)], (distance < 0.03).sum() * step
    return f"closest at motion {closest:.2f} s, under 3 cm for {under:.2f} s"


def rehearse(contract, policy, dynamics, model: str, log_dir: Path, **options) -> bool:
    """One session on a fresh fake robot of ``model``; prints its line and returns whether it completed."""
    clock = FakeClock()
    joint_names = [*WHEELS[model], *UPPER_BODY]
    start = np.zeros(len(joint_names))
    for name, value in zip(contract.joint_names, contract.default_joint_position, strict=True):
        start[joint_names.index(name)] = value
    robot = FakeRobot(clock, dynamics, start, model_name=model, model_version=contract.robot_model_version)
    io = DanceRobotIO(
        FakeSdk(robot),
        "fake:50051",
        contract,
        now=clock.now,
        sleep=clock.sleep,
        robot_model="A" if model == "A" else None,
    )
    lines: list[str] = []
    session = DanceSession(
        io,
        contract,
        policy,
        log_dir,
        now=clock.now,
        sleep=clock.sleep,
        report=lines.append,
        confirm=lambda question: True,
    )
    label = f"model {model} {options['mode']:8s} {options.get('speed_scale', 1.0):g}x" + (
        "" if options.get("use_base", True) else " in place"
    )
    session.open(STREAM_OPEN_TIMEOUT)
    try:
        result = session.run(DanceOptions(**options))
    except Exception as error:  # noqa: BLE001  (a rehearsal reports whatever the session raises)
        print(f"{label}: EXCEPTION {type(error).__name__}: {error} | last lines: {lines[-3:]}")
        return False
    finally:
        session.close()
    summary = result.summary
    print(
        f"{label}: {result.outcome}{' (' + result.reason + ')' if result.reason else ''}, {summary.get('steps')} steps,"
        f" min link distance {summary.get('min_link_distance_m')} m, base error {summary.get('base_error_m')},"
        f" tracking error [deg] {summary.get('reference_tracking_error_deg')}"
    )
    if options["mode"] != "dry-run":
        print(f"    {link_distance_report(result.log_directory, options.get('speed_scale', 1.0))}")
    return result.outcome == "completed"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bundle", type=Path, help="Dance bundle directory (policy or playback).")
    parser.add_argument(
        "--urdf-dir",
        type=Path,
        default=URDF_DIR,
        help="Folder with the robot descriptions of the bundle's hardware version (v1.2: rby1_m_v1.2.urdf and"
        " rby1_a_v1.2.urdf; v1.3: rby1_m_v1.3.urdf).",
    )
    parser.add_argument(
        "--speed", type=float, nargs="+", default=[0.5, 1.0], help="Speeds of the control runs (policy bundles)."
    )
    parser.add_argument(
        "--log-dir", type=Path, default=None, help="Where the run logs go (default: a temporary folder)."
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        contract = load_dance_contract(args.bundle)
        policy = None
        if contract.policy is not None and contract.policy.files:
            policy = load_policy(contract.directory, "numpy", {"numpy": contract.policy_file("numpy")})
            check_dance_policy(contract, policy)
        dynamics = load_dynamics(args.urdf_dir, contract.robot_model_version)
    except (ContractError, OSError, ImportError, ValueError, KeyError) as error:
        print(f"error: cannot rehearse {args.bundle}: {type(error).__name__}: {error}")
        return 2
    log_dir = args.log_dir or Path(tempfile.mkdtemp(prefix="fake_rehearsal_"))
    print(
        f"bundle {args.bundle.name}: {'policy' if policy is not None else 'playback only'}, hardware"
        f" {contract.robot_model_version}, logs in {log_dir}"
    )
    if "A" not in dynamics:
        print(f"no Model A runs: there is no Model A of hardware {contract.robot_model_version}")
    if policy is not None:
        parity = trace_parity(contract, policy)
        print(
            "policy trace parity (numpy backend): "
            + ("no trace" if parity is None else f"max |action error| {parity:.3g}")
        )

    def run(model: str, **options) -> bool:
        return rehearse(contract, policy, dynamics[model], model, log_dir, **options)

    completed = [run("M", mode="dry-run", duration=DRY_RUN_DURATION)]
    if policy is not None:
        for speed in args.speed:
            completed.append(run("M", mode="control", speed_scale=speed))
            if "A" in dynamics:
                completed.append(run("A", mode="control", speed_scale=speed, use_base=False))
    completed.append(run("M", mode="playback", speed_scale=1.0))
    print(f"{sum(completed)} of {len(completed)} runs completed")
    return 0 if all(completed) else 1


if __name__ == "__main__":
    raise SystemExit(main())
