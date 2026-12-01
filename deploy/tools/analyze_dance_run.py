#!/usr/bin/env python3
# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Summarize a dance run recorded by ``run_dance.py`` and export what the robot did as a motion file.

Reads ``run.json``, ``steps.csv`` (one row per control step) and ``state.npz`` (every robot state). Needs only
NumPy, so it runs on the robot's UPC.

.. code-block:: bash

    python3 tools/analyze_dance_run.py runs/<run>                    # summary
    python3 tools/analyze_dance_run.py runs/<run> --json summary.json
    python3 tools/analyze_dance_run.py runs/<run> --export-motion measured.npz   # for tools/dance/render_motion.py

The summary covers the dance phase (from the first streamed command to the stop): per joint the peak speed
against the URDF limit (the runtime stops at 1.15), the largest distance between the controller's reference
and the joint (the controller faults at 0.2 rad), peak torque and motor current, temperature rise; the smallest
link distance (the runtime stops at 2 cm) and how long it stayed under 3 cm; loop timing; base path error.
"""

from __future__ import annotations

import argparse
import json
import math
import warnings
from pathlib import Path

import numpy as np

BASE_DOF_NAMES = ("base_x", "base_y", "base_yaw")


def load_steps(path: Path) -> dict[str, np.ndarray]:
    with path.open() as f:
        header = f.readline().strip().split(",")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # a run stopped before its first step has no rows
        rows = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    if rows.shape[1] != len(header):
        rows = np.zeros((0, len(header)))
    return {name: rows[:, i] for i, name in enumerate(header)}


def top(values: dict[str, float], count: int = 5, digits: int = 3) -> dict[str, float]:
    finite = {k: v for k, v in values.items() if np.isfinite(v)}
    return {k: round(float(v), digits) for k, v in sorted(finite.items(), key=lambda kv: -kv[1])[:count]}


def longest_run(mask: np.ndarray, dt: float) -> float:
    best = run = 0
    for value in mask:
        run = run + 1 if value else 0
        best = max(best, run)
    return best * dt


def summarize(run_dir: Path) -> dict:
    # quantities the robot does not report (e.g. the simulator's currents) are NaN throughout
    warnings.filterwarnings("ignore", "All-NaN slice", RuntimeWarning)
    run = json.loads((run_dir / "run.json").read_text())
    options = run.get("options", {})
    summary: dict = {
        "run": str(run_dir),
        "mode": run.get("mode"),
        "robot_model": run.get("robot_model"),
        "speed_scale": options.get("speed_scale"),
        "use_base": options.get("use_base", True),
        "outcome": run.get("outcome"),
    }
    steps_path = run_dir / "steps.csv"
    if steps_path.is_file() and steps_path.stat().st_size > 0:
        steps = load_steps(steps_path)
        if len(steps.get("time", [])):
            dt = float(np.median(np.diff(steps["time"]))) if len(steps["time"]) > 1 else 0.01
            link = steps["link_distance"]
            finite = np.isfinite(link)
            summary["steps"] = {
                "count": int(len(steps["time"])),
                "duration_s": round(float(steps["time"][-1]), 2),
                "motion_time_s": [round(float(steps["motion_time"][0]), 2), round(float(steps["motion_time"][-1]), 2)],
                "step_lateness_ms_p99": round(1000 * float(np.nanpercentile(steps["step_lateness"], 99)), 2),
                "state_age_ms_max": round(1000 * float(np.nanmax(steps["state_age"])), 1),
            }
            if finite.any():
                k = int(np.nanargmin(link))
                summary["link_distance"] = {
                    "min_cm": round(100 * float(link[k]), 2),
                    "at_motion_time_s": round(float(steps["motion_time"][k]), 2),
                    "time_under_3cm_s": round(float((link[finite] < 0.03).sum() * dt), 2),
                    "longest_under_3cm_s": round(longest_run(link < 0.03, dt), 2),
                }
            base_error = steps["base_error"][np.isfinite(steps["base_error"])]
            if base_error.size:
                summary["base_path_error_m"] = {
                    "mean": round(float(base_error.mean()), 3),
                    "max": round(float(base_error.max()), 3),
                }
            odometry = np.stack([steps["odometry_x"], steps["odometry_y"]], axis=1)
            if np.isfinite(odometry).any():
                summary["base_travel_m"] = round(float(np.nanmax(np.linalg.norm(odometry, axis=1))), 3)
            names = [c[2:] for c in steps if c.startswith("q_")]
            follow = {n: np.nanmax(np.abs(steps[f"target_{n}"] - steps[f"q_{n}"])) for n in names}
            summary["target_minus_joint_rad_max"] = top(follow)

    state_path = run_dir / "state.npz"
    if state_path.is_file():
        s = np.load(state_path)
        phases = [str(p) for p in s["phases"]]
        phase = s["phase"]
        received = s["received"]
        summary["states"] = {
            "count": int(len(received)),
            "dropped": int(s["dropped"]),
            "rate_hz": round(float(1.0 / np.median(np.diff(received))), 1) if len(received) > 2 else None,
            "phase_seconds": {
                p: round(float(np.sum(np.diff(received, append=received[-1])[phase == i])), 2)
                for i, p in enumerate(phases)
                if (phase == i).any()
            },
        }
        dance = phase == phases.index("dance")
        if dance.any():
            ids = s["dance_ids"]
            names = [str(n) for n in s["dance_joint_names"]]
            sel = lambda key: s[key][dance][:, ids].astype(np.float64)  # noqa: E731
            speed = np.nanmax(np.abs(sel("velocity")), axis=0) / s["urdf_velocity_limit"]
            follow = np.nanmax(np.abs(sel("target_position") - sel("position")), axis=0)
            summary["dance_phase"] = {
                "peak_speed_over_urdf_limit": top(dict(zip(names, speed, strict=True))),
                "controller_reference_error_rad_max": top(dict(zip(names, follow, strict=True))),
                "peak_torque_nm": top(dict(zip(names, np.nanmax(np.abs(sel("torque")), axis=0), strict=True)), 5, 1),
                "peak_current_a": top(dict(zip(names, np.nanmax(np.abs(sel("current")), axis=0), strict=True)), 5, 2),
            }
            temperature = s["temperature"][:, ids].astype(np.float64)
            if np.isfinite(temperature).any():
                rise = np.nanmax(temperature, axis=0) - temperature[np.argmax(np.isfinite(temperature).all(axis=1))]
                summary["dance_phase"]["temperature_rise_c"] = top(dict(zip(names, rise, strict=True)), 5, 1)
                summary["dance_phase"]["temperature_max_c"] = round(float(np.nanmax(temperature)), 1)
        battery = s["battery"].astype(np.float64)
        if np.isfinite(battery[:, 0]).any():
            summary["battery"] = {
                "voltage_min_v": round(float(np.nanmin(battery[:, 0])), 2),
                "current_max_a": round(float(np.nanmax(np.abs(battery[:, 1]))), 2),
            }
    return summary


def export_motion(run_dir: Path, output: Path, rate: float = 100.0) -> Path:
    """Write the dance phase of the measured states as a motion file (``tools/dance/render_motion.py`` reads it)."""
    s = np.load(run_dir / "state.npz")
    phases = [str(p) for p in s["phases"]]
    dance = s["phase"] == phases.index("dance")
    if not dance.any():
        raise SystemExit("No dance phase in this run.")
    t = s["received"][dance]
    t = t - t[0]
    grid = np.arange(0.0, t[-1], 1.0 / rate)
    ids = s["dance_ids"]
    joints = s["position"][dance][:, ids].astype(np.float64)
    odometry = s["odometry"][dance].astype(np.float64)
    odometry = np.where(np.isfinite(odometry), odometry, 0.0)
    odometry[:, 2] = np.unwrap(odometry[:, 2])
    columns = [*odometry.T, *joints.T]
    positions = np.stack([np.interp(grid, t, c) for c in columns], axis=1)
    np.savez(
        output,
        fps=np.array(rate),
        dof_names=np.array([*BASE_DOF_NAMES, *(str(n) for n in s["dance_joint_names"])]),
        dof_positions=positions,
        dof_velocities=np.gradient(positions, 1.0 / rate, axis=0),
        metadata=np.array(json.dumps({"source": str(run_dir), "kind": "measured"})),
    )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="+", type=Path, help="Run directories (runs/<date>_dance-<mode>).")
    parser.add_argument("--json", type=Path, default=None, help="Write the summaries to this file.")
    parser.add_argument("--export-motion", type=Path, default=None, help="Motion file of the measured dance phase.")
    args = parser.parse_args()
    summaries = [summarize(run) for run in args.runs]
    for item in summaries:
        print(json.dumps(item, indent=1, default=lambda v: None if isinstance(v, float) and math.isnan(v) else v))
    if args.json:
        args.json.write_text(json.dumps(summaries, indent=1) + "\n")
    if args.export_motion:
        if len(args.runs) != 1:
            raise SystemExit("--export-motion takes one run.")
        print(f"wrote {export_motion(args.runs[0], args.export_motion)}")


if __name__ == "__main__":
    main()
