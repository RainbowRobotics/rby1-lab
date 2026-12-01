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

The summary (``summary_version`` 2) covers the dance phase (from the first streamed command to the stop): per joint
the peak speed against the URDF limit, the largest distance between the controller's reference and the joint, peak
torque and motor current, the temperature rise over the dance phase; the smallest link distance and how long it
stayed under 3 cm; loop timing; the base path error of runs that drive the base.

``safety`` holds the stop lines the run was started with (``options.safety`` of ``run.json``; by default the runtime
stops at 1.15 times the URDF speed, 0.15 rad from the controller's reference and 2 cm between links) and
``closest_to_stop`` how near the run came to each (``fraction`` is 1 at the stop line). They are what the runtime
checked at its control steps, except the joint speed, which comes from every robot state: a completed run can show a
speed fraction above 1. The runtime stops before it logs the step that crossed a line, so the line that stopped a run
(``stopped_the_run``) can show a fraction below 1; ``outcome.reason`` holds the value it stopped at.
``closest_to_stop`` describes one run, not a guarantee for the next.

Model M records also give the measured motor current against the drive's firmware current limit
(``peak_current_over_firmware_limit``, ``time_at_current_limit_s``). For a record, that measured current decides
whether a drive reached its limit; the model ratio of ``tools/dance/motion_torques.py`` on an exported record is only
indicative.

Cores before rby1 core dev 4cea75c converted the arm_6 motor current to torque with 0.0837 N*m/A instead of 0.0414,
so the arm_6 torques of their records are 2.02 times too large. ``arm6_torque_scale`` says whether the record's own
arm_6 torque/current ratio shows such a core and the factor every arm_6 torque figure was multiplied by.

``warnings`` names what cut the record short (states not kept when the buffer was full, no stop phase, a dance phase
shorter than the steps); the tool also prints each to stderr as ``warning:``. The output is strict JSON: values that
are not finite are ``null``.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import warnings
from pathlib import Path

import numpy as np

SUMMARY_VERSION = 2
"""2: temperatures under ``dance_phase`` cover the dance phase only (1: the whole run)."""
BASE_DOF_NAMES = ("base_x", "base_y", "base_yaw")

DRIVE_CURRENT_LIMIT = {
    "torso_[0-2]": 46.0,
    "torso_[3-5]": 23.0,
    "arm_[0-2]": 14.0,
    "arm_3": 9.0,
    "arm_[4-5]": 7.0,
    "arm_6": 4.0,
    "head": 7.0,
}
"""Firmware current limit of each Model M joint's drive [A], by joint name pattern (first match; owner-confirmed
table). A copy of the lab's drive table: deploy is installed on the UPC without the lab."""
AT_CURRENT_LIMIT = 0.95
"""Fraction of the current limit from which a drive counts as at its limit: measured peaks at the limit scatter by
about 3 %."""

ARM6_TORQUE_CONSTANT = 0.0414
"""Torque constant of the arm_6 motor [N*m/A], as rby1 core dev 4cea75c and later convert its current."""
ARM6_LEGACY_TORQUE_CONSTANT = 0.0837
"""What cores before 4cea75c used for arm_6: their arm_6 torques are 0.0837 / 0.0414 = 2.02 times too large."""
ARM6_LEGACY_TORQUE_PER_AMPERE = 12.5
"""arm_6 torque/current ratio [N*m/A] above which a record is from such a core: with the gear the ratio is about
16.7 there and 8.3 with the right constant."""
ARM6_MIN_CURRENT = 0.1
"""Smallest |current| [A] of an arm_6 sample used for the ratio: near zero both values are mostly rounding."""
ARM6_JOINTS = ("right_arm_6", "left_arm_6")
DANCE_SHORTER_THAN_STEPS = 0.5
"""Time [s] by which the dance phase of the states may fall short of the steps before the record counts as cut."""
STOP_CODE_CHECKS = {
    "joint_speed": "joint_speed",
    "tracking": "tracking",
    "self_collision": "link_distance",
    "stage": "stage",
    "stale_state": "state_age",
    "posture": "start_posture",
}
"""The ``closest_to_stop`` entry of each runtime stop code (the ``[code]`` of ``outcome.reason``) that has one;
``base_tracking`` and ``loop_delay`` each cover two entries (:func:`stopping_check`)."""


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


def strict(value):
    """``value`` as plain JSON values: NumPy scalars and arrays become Python ones, numbers that are not finite None."""
    if isinstance(value, dict):
        return {str(key): strict(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [strict(item) for item in value]
    if isinstance(value, np.ndarray):
        return strict(value.tolist())
    if isinstance(value, np.generic):
        return strict(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def drive_current_limit(name: str) -> float:
    """Firmware current limit of a Model M joint's drive [A] (:data:`DRIVE_CURRENT_LIMIT`), NaN for other joints."""
    return next((limit for pattern, limit in DRIVE_CURRENT_LIMIT.items() if re.search(pattern, name)), math.nan)


def load_state(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as data:
        return {key: data[key] for key in data.files}


def dance_rows(state: dict[str, np.ndarray]) -> np.ndarray:
    phases = [str(p) for p in state["phases"]]
    return state["phase"] == phases.index("dance") if "dance" in phases else np.zeros(len(state["phase"]), bool)


def state_intervals(state: dict[str, np.ndarray]) -> np.ndarray:
    """Time from each state to the next [s] (0 for the last): what each state stands for."""
    received = state["received"]
    return np.diff(received, append=received[-1]) if len(received) else received


def dance_speed_ratio(state: dict[str, np.ndarray]) -> np.ndarray:
    """Peak speed of each dance joint over its URDF limit, in the dance phase (which must have states): the runtime
    checks the speed in the dance loop only, so the posture move before it does not count."""
    speed = np.abs(state["velocity"][dance_rows(state)][:, state["dance_ids"]].astype(np.float64))
    return np.nanmax(speed, axis=0) / state["urdf_velocity_limit"]


def arm6_torque_scale(state: dict[str, np.ndarray]) -> dict:
    """Whether the record is from a core that converted the arm_6 current with the legacy torque constant, from its
    median arm_6 |torque|/|current|, and the factor that brings its arm_6 torques to the right constant.

    Without arm_6 samples above :data:`ARM6_MIN_CURRENT` (e.g. a simulator that reports no current) the ratio is
    None, and the torques are taken as recorded.
    """
    names = [str(n) for n in state["dance_joint_names"]]
    columns = [int(state["dance_ids"][names.index(name)]) for name in ARM6_JOINTS if name in names]
    torque = np.abs(state["torque"][:, columns].astype(np.float64)).ravel()
    current = np.abs(state["current"][:, columns].astype(np.float64)).ravel()
    used = np.isfinite(torque) & np.isfinite(current) & (current > ARM6_MIN_CURRENT)
    ratio = float(np.median(torque[used] / current[used])) if used.any() else None
    legacy = ratio is not None and ratio > ARM6_LEGACY_TORQUE_PER_AMPERE
    return {
        "factor": ARM6_TORQUE_CONSTANT / ARM6_LEGACY_TORQUE_CONSTANT if legacy else 1.0,
        "measured_torque_per_ampere": None if ratio is None else round(ratio, 3),
        "legacy_core": legacy,
    }


def scaled_torque(state: dict[str, np.ndarray], factor: float) -> np.ndarray:
    """The recorded torques (states, robot joints) with the arm_6 columns multiplied by ``factor``."""
    torque = state["torque"].astype(np.float64)
    if factor != 1.0:
        names = [str(n) for n in state["dance_joint_names"]]
        for name in ARM6_JOINTS:
            if name in names:
                torque[:, int(state["dance_ids"][names.index(name)])] *= factor
    return torque


def record_warnings(state: dict[str, np.ndarray], steps_duration: float | None, outcome: str | None) -> list[str]:
    """What cut the state record short of the run: states not kept, no stop phase, a dance phase shorter than the
    steps (``steps_duration``, the time of the last step; None without steps).

    Runtimes before 2026-12 wrote the record of a declined run before its stop phase, so a declined run without one
    is complete.
    """
    found = []
    dropped = int(state["dropped"])
    phases = [str(p) for p in state["phases"]]
    if dropped > 0:
        found.append(f"{dropped} robot states were not kept: the state buffer was full and the record ends early")
    has_stop = "stop" in phases and (state["phase"] == phases.index("stop")).any()
    if not has_stop and outcome != "declined":
        found.append("the record has no stop phase: it ends before the run did")
    if steps_duration is not None:
        recorded = float(np.sum(state_intervals(state)[dance_rows(state)]))
        if recorded < steps_duration - DANCE_SHORTER_THAN_STEPS:
            found.append(f"the states cover {recorded:.1f} s of the dance, the steps {steps_duration:.1f} s")
    return found


def _upper_line(value: float, stop_at: float, unit: str, digits: int = 4, **where) -> dict:
    return {
        "value": round(value, digits),
        "stop_at": stop_at,
        "fraction": round(value / stop_at, 3),
        "unit": unit,
        **where,
    }


def _stop_line(value) -> float | None:
    """A stop line that is set: a finite number above zero (a missing or infinite one turns its check off)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        return None
    return float(value)


def stopping_check(run: dict) -> str | None:
    """The ``closest_to_stop`` entry of the check that stopped the run, from the ``[code]`` that starts
    ``outcome.reason``; None for a run that was not stopped or was stopped by a check without an entry (e.g.
    ``[control_manager]``, ``[not_finite]``)."""
    outcome = run.get("outcome") or {}
    reason = str(outcome.get("reason") or "")
    match = re.match(r"\[(\w+)\]", reason)
    if outcome.get("result") != "stopped" or match is None:
        return None
    code = match.group(1)
    # the runtime gives the base path and heading one code, and the step lateness and the schedule slip another
    if code == "base_tracking":
        return "base_yaw" if "heading" in reason else "base_path"
    if code == "loop_delay":
        return "schedule_slip" if "behind its clock" in reason else "loop_delay"
    return STOP_CODE_CHECKS.get(code)


def closest_to_stop(run: dict, steps: dict[str, np.ndarray] | None, state: dict[str, np.ndarray] | None) -> dict:
    """How near the run came to each of its stop lines (``options.safety``), on what the runtime checked.

    Each entry has ``value`` (the run's worst), ``stop_at``, ``fraction`` (1 at the stop line; for the link distance,
    a lower bound, the stop line over the value), ``unit`` and ``stopped_the_run``, with the joint or the motion time
    where it applies. A stop line that is not set and a check the run did not make (no tracking in a dry run, no base
    checks in hold) have no entry.

    The runtime stops before it logs the step that crossed a line, so on the entry that stopped the run ``value`` is
    the last logged one and ``fraction`` can stay below 1; ``outcome.reason`` holds the value it stopped at. A run
    stopped before its first logged step (e.g. in the posture move) has no step entry to mark.
    """
    options = run.get("options") or {}
    safety = options.get("safety") or {}
    mode = run.get("mode")
    sends, moves = mode != "dry-run", mode in ("playback", "control")
    use_base = options.get("use_base", True)
    stops: dict = {}

    limit = _stop_line(safety.get("joint_speed_factor"))
    if limit and state is not None and dance_rows(state).any():
        names = [str(n) for n in state["dance_joint_names"]]
        ratio = dance_speed_ratio(state)
        if np.isfinite(ratio).any():
            k = int(np.nanargmax(ratio))
            stops["joint_speed"] = _upper_line(float(ratio[k]), limit, "x URDF limit", 3, joint=names[k])

    if steps is not None:
        motion_time = steps["motion_time"]
        names = [c[2:] for c in steps if c.startswith("q_") and f"controller_{c[2:]}" in steps]
        limit = _stop_line(safety.get("max_tracking_error"))
        if limit and sends and names:
            controller = np.stack([steps[f"controller_{n}"] for n in names], axis=1)
            error = np.abs(controller - np.stack([steps[f"q_{n}"] for n in names], axis=1))
            # as the runtime: a step whose controller reference reads 100 or more carries none
            error[~np.all(np.abs(controller) < 100.0, axis=1)] = np.nan
            if np.isfinite(error).any():
                row, column = np.unravel_index(int(np.nanargmax(error)), error.shape)
                stops["tracking"] = _upper_line(
                    float(error[row, column]),
                    limit,
                    "rad",
                    joint=names[column],
                    at_motion_time_s=round(float(motion_time[row]), 2),
                )
        limit = _stop_line(safety.get("min_link_distance"))
        link = steps["link_distance"]
        if limit and np.isfinite(link).any():
            k = int(np.nanargmin(link))
            stops["link_distance"] = {
                "value": round(float(link[k]), 4),
                "stop_at": limit,
                "fraction": round(limit / float(link[k]), 3) if link[k] > 0 else math.inf,
                "unit": "m",
                "margin_cm": round(100.0 * (float(link[k]) - limit), 2),
                "at_motion_time_s": round(float(motion_time[k]), 2),
            }
        if moves and use_base:
            limit = _stop_line(safety.get("max_base_position_error"))
            base_error = steps["base_error"]
            if limit and np.isfinite(base_error).any():
                k = int(np.nanargmax(base_error))
                stops["base_path"] = _upper_line(
                    float(base_error[k]), limit, "m", at_motion_time_s=round(float(motion_time[k]), 2)
                )
            limit = _stop_line(safety.get("max_base_yaw_error"))
            if limit and "reference_base_yaw" in steps:
                delta = steps["reference_base_yaw"] - steps["odometry_yaw"]
                heading = np.abs(np.arctan2(np.sin(delta), np.cos(delta)))
                if np.isfinite(heading).any():
                    k = int(np.nanargmax(heading))
                    stops["base_yaw"] = _upper_line(
                        float(heading[k]), limit, "rad", at_motion_time_s=round(float(motion_time[k]), 2)
                    )
        half = safety.get("stage_half_size")
        if moves and isinstance(half, (list, tuple)) and len(half) == 2:
            reach = [float(np.nanmax(np.abs(steps[f"odometry_{axis}"]))) for axis in ("x", "y")]
            ratios = [r / h for r, h in zip(reach, map(_stop_line, half), strict=True) if h and math.isfinite(r)]
            if ratios:
                stops["stage"] = {
                    "value": [round(r, 3) for r in reach],
                    "stop_at": list(half),
                    "fraction": round(max(ratios), 3),
                    "unit": "m",
                }
        limit = _stop_line(safety.get("max_state_age"))
        if limit and np.isfinite(steps["state_age"]).any():
            stops["state_age"] = _upper_line(float(np.nanmax(steps["state_age"])), limit, "s")
        limit = _stop_line(safety.get("max_loop_delay"))
        # the runtime does not hold the first step against the clock
        lateness = steps["step_lateness"][1:]
        if limit and np.isfinite(lateness).any():
            stops["loop_delay"] = _upper_line(float(np.nanmax(lateness)), limit, "s")
        limit = _stop_line(run.get("schedule_slip_limit_s"))
        if limit and "schedule_slip" in steps and np.isfinite(steps["schedule_slip"]).any():
            stops["schedule_slip"] = _upper_line(float(np.nanmax(steps["schedule_slip"])), limit, "s")

    limit = _stop_line(safety.get("max_start_posture_error"))
    error = run.get("start_posture_error_rad")
    if limit and sends and isinstance(error, (int, float)) and math.isfinite(error):
        stops["start_posture"] = _upper_line(float(error), limit, "rad")

    stopped = stopping_check(run)
    for name, entry in stops.items():
        entry["stopped_the_run"] = name == stopped
    return stops


def _steps_block(steps: dict[str, np.ndarray], use_base: bool) -> dict:
    summary: dict = {}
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
    # a run that keeps the base still follows no path: older records compare the odometry with itself (0 throughout)
    base_error = steps["base_error"][np.isfinite(steps["base_error"])]
    if use_base and base_error.size:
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
    return summary


def _dance_block(state: dict[str, np.ndarray], torque: np.ndarray, model_m: bool) -> dict | None:
    dance = dance_rows(state)
    if not dance.any():
        return None
    ids = state["dance_ids"]
    names = [str(n) for n in state["dance_joint_names"]]

    def sel(values: np.ndarray) -> np.ndarray:
        return values[dance][:, ids].astype(np.float64)

    def by_name(values: np.ndarray) -> dict[str, float]:
        return dict(zip(names, values, strict=True))

    current = np.abs(sel(state["current"]))
    block = {
        "peak_speed_over_urdf_limit": top(by_name(dance_speed_ratio(state))),
        "controller_reference_error_rad_max": top(
            by_name(np.nanmax(np.abs(sel(state["target_position"]) - sel(state["position"])), axis=0))
        ),
        "peak_torque_nm": top(by_name(np.nanmax(np.abs(sel(torque)), axis=0)), 5, 1),
        "peak_current_a": top(by_name(np.nanmax(current, axis=0)), 5, 2),
    }
    temperature = sel(state["temperature"])
    finite = np.isfinite(temperature)
    if finite.any():
        # per joint from its first reading in the dance: the posture move and the wait before it are not the dance's
        first = temperature[np.argmax(finite, axis=0), np.arange(temperature.shape[1])]
        rise = np.nanmax(temperature, axis=0) - np.where(finite.any(axis=0), first, np.nan)
        block["temperature_rise_c"] = top(by_name(rise), 5, 1)
        block["temperature_max_c"] = round(float(np.nanmax(temperature)), 1)
    if model_m:
        limit = np.array([drive_current_limit(name) for name in names])
        at_limit = current >= AT_CURRENT_LIMIT * limit
        seconds = state_intervals(state)[dance] @ at_limit
        block["peak_current_over_firmware_limit"] = top(by_name(np.nanmax(current, axis=0) / limit))
        block["time_at_current_limit_s"] = {
            name: round(float(s), 3) for name, s in sorted(by_name(seconds).items(), key=lambda kv: -kv[1]) if s > 0
        }
    return block


def _states_block(state: dict[str, np.ndarray]) -> dict:
    phases = [str(p) for p in state["phases"]]
    phase = state["phase"]
    received = state["received"]
    intervals = state_intervals(state)
    temperature = state["temperature"][:, state["dance_ids"]].astype(np.float64)
    return {
        "count": int(len(received)),
        "dropped": int(state["dropped"]),
        "rate_hz": round(float(1.0 / np.median(np.diff(received))), 1) if len(received) > 2 else None,
        "phase_seconds": {
            p: round(float(np.sum(intervals[phase == i])), 2) for i, p in enumerate(phases) if (phase == i).any()
        },
        "dance_recorded_s": round(float(np.sum(intervals[dance_rows(state)])), 2),
        "temperature_max_c": round(float(np.nanmax(temperature)), 1) if np.isfinite(temperature).any() else None,
    }


def summarize(run_dir: Path) -> dict:
    """Summary of one recorded run (see the module docstring), in plain JSON values."""
    with warnings.catch_warnings():
        # quantities the robot does not report (e.g. the simulator's currents) are NaN throughout
        warnings.filterwarnings("ignore", "All-NaN slice", RuntimeWarning)
        return strict(_summarize(Path(run_dir)))


def _read_steps(run_dir: Path) -> dict[str, np.ndarray] | None:
    path = run_dir / "steps.csv"
    if not path.is_file() or path.stat().st_size == 0:
        return None
    steps = load_steps(path)
    return steps if len(steps.get("time", [])) else None


def _steps_duration(steps: dict[str, np.ndarray] | None) -> float | None:
    return float(steps["time"][-1]) if steps is not None else None


def _outcome(run: dict) -> str | None:
    return (run.get("outcome") or {}).get("result")


def _summarize(run_dir: Path) -> dict:
    run = json.loads((run_dir / "run.json").read_text())
    options = run.get("options", {})
    use_base = options.get("use_base", True)
    summary: dict = {
        "summary_version": SUMMARY_VERSION,
        "run": str(run_dir),
        "mode": run.get("mode"),
        "robot_model": run.get("robot_model"),
        "speed_scale": options.get("speed_scale"),
        "use_base": use_base,
        "outcome": run.get("outcome"),
        "safety": options.get("safety"),
    }
    steps = _read_steps(run_dir)
    state = load_state(run_dir / "state.npz") if (run_dir / "state.npz").is_file() else None
    if summary["safety"] is not None:
        summary["closest_to_stop"] = closest_to_stop(run, steps, state)
    if steps is not None:
        summary.update(_steps_block(steps, use_base))
    found: list[str] = []
    if state is not None:
        scale = arm6_torque_scale(state)
        summary["states"] = _states_block(state)
        model_m = str(run.get("robot_model") or "").upper() == "M"
        dance = _dance_block(state, scaled_torque(state, scale["factor"]), model_m)
        if dance is not None:
            summary["dance_phase"] = dance
        battery = state["battery"].astype(np.float64)
        if np.isfinite(battery[:, 0]).any():
            summary["battery"] = {
                "voltage_min_v": round(float(np.nanmin(battery[:, 0])), 2),
                "current_max_a": round(float(np.nanmax(np.abs(battery[:, 1]))), 2),
            }
        summary["arm6_torque_scale"] = {**scale, "factor": round(scale["factor"], 4)}
        found = record_warnings(state, _steps_duration(steps), _outcome(run))
    summary["warnings"] = found
    return summary


def export_motion(run_dir: Path, output: Path, rate: float = 100.0) -> Path:
    """Write the dance phase of the measured states as a motion file and return the file written.

    The layout is the motion format (``fps``, ``dof_names``: the base DOFs then the dance joints, ``dof_positions``,
    ``dof_velocities``, ``metadata`` with ``kind`` "measured"), which ``tools/dance/render_motion.py`` reads;
    ``tools/dance/motion_torques.py`` needs a version that reads ``dof_positions``. ``.npz`` is added to a name
    without it, as NumPy does.

    The states are resampled at ``rate`` on the robot's own clock (``robot_time``) when it is finite and increasing,
    else on the receive time: states the robot stamps 4 and 6 ms apart arrive about 5 ms apart, so speeds taken
    between consecutive states on the receive time are 38-45 % off. ``metadata`` names the clock (``time_base``) and
    whether the record covers the whole run (``complete``, ``warnings``).
    """
    run_dir = Path(run_dir)
    state = load_state(run_dir / "state.npz")
    dance = dance_rows(state)
    if not dance.any():
        raise SystemExit("No dance phase in this run.")
    t, time_base = state["received"][dance], "received"
    robot_time = state.get("robot_time")
    if robot_time is not None:
        stamped = robot_time[dance]
        if np.isfinite(stamped).all() and np.all(np.diff(stamped) > 0):
            t, time_base = stamped, "robot_time"
    t = t - t[0]
    grid = np.arange(0.0, t[-1], 1.0 / rate)
    # the velocities are differences of frames
    if len(grid) < 2:
        raise SystemExit("The dance phase of this run is shorter than two motion frames.")
    ids = state["dance_ids"]
    joints = state["position"][dance][:, ids].astype(np.float64)
    odometry = state["odometry"][dance].astype(np.float64)
    odometry = np.where(np.isfinite(odometry), odometry, 0.0)
    odometry[:, 2] = np.unwrap(odometry[:, 2])
    columns = [*odometry.T, *joints.T]
    positions = np.stack([np.interp(grid, t, c) for c in columns], axis=1)
    run_file = run_dir / "run.json"
    outcome = _outcome(json.loads(run_file.read_text())) if run_file.is_file() else None
    found = record_warnings(state, _steps_duration(_read_steps(run_dir)), outcome)
    # NumPy adds the suffix itself; naming it here returns the file that is written
    path = Path(output) if Path(output).name.endswith(".npz") else Path(f"{output}.npz")
    np.savez(
        path,
        fps=np.array(rate),
        dof_names=np.array([*BASE_DOF_NAMES, *(str(n) for n in state["dance_joint_names"])]),
        dof_positions=positions,
        dof_velocities=np.gradient(positions, 1.0 / rate, axis=0),
        metadata=np.array(
            json.dumps(
                {
                    "source": str(run_dir),
                    "kind": "measured",
                    "time_base": time_base,
                    "complete": not found,
                    "warnings": found,
                }
            )
        ),
    )
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="+", type=Path, help="Run directories (runs/<date>_dance-<mode>).")
    parser.add_argument("--json", type=Path, default=None, help="Write the summaries to this file.")
    parser.add_argument("--export-motion", type=Path, default=None, help="Motion file of the measured dance phase.")
    args = parser.parse_args(argv)
    if args.export_motion and len(args.runs) != 1:
        raise SystemExit("--export-motion takes one run.")
    summaries = [summarize(run) for run in args.runs]
    for item in summaries:
        print(json.dumps(item, indent=1, allow_nan=False))
        for line in item["warnings"]:
            print(f"warning: {item['run']}: {line}", file=sys.stderr)
    if args.json:
        args.json.write_text(json.dumps(summaries, indent=1, allow_nan=False) + "\n")
    if args.export_motion:
        print(f"wrote {export_motion(args.runs[0], args.export_motion)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
