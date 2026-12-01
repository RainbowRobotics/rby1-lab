#!/usr/bin/env python3
# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Measure what one control step costs on this machine, without a robot.

Times every available inference backend on the bundle's recorded observations and, if rby1-sdk is
installed and a robot description is given, the forward kinematics and link clearance checks. Run
it on the machine that will run the policy, in the power mode it will run in.

.. code-block:: bash

    python3 tools/benchmark_policy.py --bundle bundles/<name>
    python3 tools/benchmark_policy.py --bundle bundles/<name> --urdf <rby1_m.urdf> --output benchmark.json
"""

import os

for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_variable, "1")

import argparse  # noqa: E402
import gc  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rby1_reach_runtime.contract import load_contract  # noqa: E402
from rby1_reach_runtime.kinematics import RobotKinematics  # noqa: E402
from rby1_reach_runtime.policy import BACKENDS, load_policy  # noqa: E402


def time_calls(function, inputs: np.ndarray, repeats: int) -> np.ndarray:
    """Return the duration of each call of ``function`` over the inputs, in microseconds."""
    durations = np.zeros(repeats)
    gc.collect()
    gc.disable()
    try:
        for i in range(repeats):
            value = inputs[i % len(inputs)]
            start = time.perf_counter_ns()
            function(value)
            durations[i] = time.perf_counter_ns() - start
    finally:
        gc.enable()
    return durations / 1000.0


def describe(durations: np.ndarray) -> dict:
    """Return the percentiles of a set of durations."""
    return {
        "median_us": round(float(np.median(durations)), 1),
        "p99_us": round(float(np.percentile(durations, 99)), 1),
        "p99.9_us": round(float(np.percentile(durations, 99.9)), 1),
        "max_us": round(float(durations.max()), 1),
    }


def main() -> int:
    """Run the benchmark and print the result."""
    parser = argparse.ArgumentParser(description="Measure what one control step costs on this machine.")
    parser.add_argument("--bundle", required=True, help="Directory of the policy bundle.")
    parser.add_argument("--repeats", type=int, default=20000, help="Number of timed calls per item.")
    parser.add_argument("--urdf", default=None, help="Robot description to time kinematics with. Needs rby1-sdk.")
    parser.add_argument("--output", default=None, help="File to write the result to as JSON.")
    args = parser.parse_args()

    contract = load_contract(args.bundle)
    with np.load(contract.path("trace.npz")) as trace:
        observations = trace["observation"].astype(np.float32)
        actions = trace["action"]
        joint_positions = trace["joint_position"].astype(np.float64)

    result = {
        "machine": platform.machine(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "period_us": round(1.0e6 / contract.rate, 1),
        "backends": {},
    }
    print(f"{result['platform']}, Python {result['python']}, NumPy {result['numpy']}")
    print(f"control period: {result['period_us']:.0f} us ({contract.rate:.0f} Hz), {args.repeats} calls per item\n")
    for backend in BACKENDS:
        try:
            policy = load_policy(contract.directory, backend, contract.policy_files)
        except ImportError as error:
            print(f"  {backend:12s} not available ({error})")
            continue
        sample = zip(observations[:200], actions[:200], strict=True)
        difference = max(float(np.abs(policy(obs) - act).max()) for obs, act in sample)
        time_calls(policy, observations, 2000)  # warm up
        stats = describe(time_calls(policy, observations, args.repeats))
        stats["max_difference_to_training"] = difference
        result["backends"][backend] = stats
        print(
            f"  {backend:12s} median {stats['median_us']:7.1f} us   p99 {stats['p99_us']:7.1f} us   "
            f"p99.9 {stats['p99.9_us']:7.1f} us   max {stats['max_us']:8.1f} us   (difference {difference:.1e})"
        )

    if args.urdf is not None:
        import rby1_sdk

        dynamics_class = getattr(rby1_sdk.dynamics, f"Robot_{len(contract.joint_names)}")
        dynamics = dynamics_class(rby1_sdk.dynamics.load_robot_from_urdf(args.urdf, contract.command_frame))
        kinematics = RobotKinematics(
            dynamics,
            contract.joint_names,
            contract.command_frame,
            contract.command_body,
            contract.policy_frame,
            body_offset=contract.command_body_offset,
        )
        result["kinematics"] = {}
        for name, function in (("body pose", kinematics.pose), ("link clearance", kinematics.nearest_links)):
            time_calls(function, joint_positions, 2000)
            stats = describe(time_calls(function, joint_positions, args.repeats))
            result["kinematics"][name] = stats
            print(
                f"  {name:14s} median {stats['median_us']:7.1f} us   p99 {stats['p99_us']:7.1f} us   "
                f"p99.9 {stats['p99.9_us']:7.1f} us   max {stats['max_us']:8.1f} us"
            )

    if result["backends"]:
        fastest = min(result["backends"], key=lambda name: result["backends"][name]["p99_us"])
        result["fastest_backend_by_p99"] = fastest
        print(f"\nfastest by p99: {fastest}. Pass it to run_reach.py with --backend {fastest}.")
    if args.output:
        with open(args.output, "w") as file:
            json.dump(result, file, indent=2)
            file.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
