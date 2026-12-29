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
    python3 tools/analyze_dance_run.py runs/<run> --limits-from rby1_m_limits.json   # torque and current ratios

The summary (``summary_version`` 2) covers the dance phase (from the first streamed command to the stop): per joint
the peak speed against the URDF limit, the largest distance between the controller's reference and the joint, peak
torque and motor current, the temperature rise over the dance phase; the smallest link distance and how long it
stayed under 3 cm; loop timing; the base path error of runs that drive the base.

A run with a scheduled start (a show: ``schedule`` in ``run.json``) has the dance phase from its start time, like a
run that starts at once from its first command; the wait from the start signal to that time is a phase of its own,
``countdown`` (``states.phase_seconds``), which records made before 2026-12-28 do not have. The phase names are read
from each record.

``safety`` holds the stop lines the run was started with (``options.safety`` of ``run.json``; by default the runtime
stops at 1.15 times the URDF speed, 0.15 rad from the controller's reference and 2 cm between links) and
``closest_to_stop`` how near the run came to each (``fraction`` is 1 at the stop line). They are what the runtime
checked at its control steps, except the joint speed, which comes from every robot state: a completed run can show a
speed fraction above 1. The runtime stops before it logs the step that crossed a line, so the line that stopped a run
(``stopped_the_run``) can show a fraction below 1; ``outcome.reason`` holds the value it stopped at.
``closest_to_stop`` describes one run, not a guarantee for the next. A run with a scheduled start has the entry
``start_delay`` as well: how long after its start time control step 0 began (``schedule.step0_delay_s``), against
``max_start_delay``; it is there also when that delay stopped the run before any step was logged.

Model M records also give the measured motor current against the drive's firmware current limit
(``peak_current_over_firmware_limit``, ``time_at_current_limit_s``). For a record, that measured current decides
whether a drive reached its limit; the model ratio of ``tools/dance/motion_torques.py`` on an exported record is only
indicative.

Cores before rby1 core dev 4cea75c converted the arm_6 motor current to torque with 0.0837 N*m/A instead of 0.0414,
so the arm_6 torques of their records are 2.02 times too large. ``arm6_torque_scale`` says whether the record's own
arm_6 torque/current ratio shows such a core and the factor every arm_6 torque figure was multiplied by.

``--limits-from FILE`` reads per-joint limits (:func:`load_limits`), which ``tools/dance/write_limits_file.py`` of
rby1_lab writes from its drive data and URDF efforts, and adds to ``dance_phase``, for any robot model: the peak torque
over the gear's momentary rating (``peak_torque_over_gear_rating``), the time above its repeated rating
(``time_above_repeated_rating_s``) and the peak current over the file's current limit (``peak_current_over_limit``).
The torques are those after the arm_6 correction. A joint the file does not list gets no figure; ``limits_from``
names the file. Without the option the summary is as before. The file is written on the development PC
(``.venv/bin/python tools/dance/write_limits_file.py rby1_m_limits.json``) and kept on the robot PC in the deploy
directory, next to ``tools/``, where the example above reads it; it is written again when the drive data or the URDF
changes (its ``source`` holds their sha256).

``warnings`` names what cut the record short (states not kept when the buffer was full, no stop phase, a dance phase
shorter than the steps) and, with ``--limits-from``, a file written for another robot model than the record's
(``source.robot_model``) or one that leaves out dance joints of the record; the tool also prints each to stderr as
``warning:``. The output is strict JSON: values that are not finite are ``null``.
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
``base_tracking`` covers two entries and ``loop_delay`` three (:func:`stopping_check`)."""
LIMIT_TABLES = ("gear_peak_torque", "gear_repeated_torque", "drive_peak_torque", "current_limit")
"""Tables of a ``--limits-from`` file, each a JSON object joint name -> limit: the gear's momentary peak rating (the
URDF effort) and repeated peak rating [N*m], the joint torque the drive delivers at its current limit [N*m] and the
drive's firmware current limit [A].

The summary reports no ratio to ``drive_peak_torque``: the robot reports the torque as its motor current times the
torque constant and the gear ratio, so that ratio repeats ``peak_current_over_limit`` (robot 1.60's records of
2026-11-23/24: within 0.001 on every joint once arm_6 is corrected). The file carries it for a reader that compares
model torques."""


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


def _limit_value(value) -> float | None:
    """A limit of a ``--limits-from`` file as a float: a finite number above zero, else None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except OverflowError:  # a JSON integer too large for a float
        return None
    return number if math.isfinite(number) and number > 0 else None


def load_limits(path: Path) -> dict[str, dict[str, float]]:
    """The per-joint limits of a ``--limits-from`` file: every table of :data:`LIMIT_TABLES`, other keys (e.g. the
    writer's ``source``) left out.

    Raises:
        OSError: The file cannot be read.
        ValueError: It is not a JSON object with every table, a table is empty or names other joints than the first,
            or a limit is not a finite number above zero.
    """
    try:
        data = json.loads(Path(path).read_text())
    except json.JSONDecodeError as error:
        raise ValueError(f"'{path}' is not JSON: {error}") from None
    if not isinstance(data, dict):
        raise ValueError(f"'{path}' holds a {type(data).__name__}, not a JSON object of limit tables.")
    missing = [key for key in LIMIT_TABLES if key not in data]
    if missing:
        raise ValueError(f"'{path}' has no table {missing}; it needs {list(LIMIT_TABLES)}.")
    limits = {}
    for key in LIMIT_TABLES:
        table = data[key]
        if not isinstance(table, dict) or not table:
            raise ValueError(f"'{path}': '{key}' is not a non-empty object of joint name -> limit.")
        limits[key] = {}
        for name, value in table.items():
            limit = _limit_value(value)
            # a zero, negative or missing limit would make every ratio of the joint meaningless, not just large
            if limit is None:
                raise ValueError(f"'{path}': {key}['{name}'] is {value!r}, not a finite number above zero.")
            limits[key][str(name)] = limit
    joints = set(limits[LIMIT_TABLES[0]])
    for key in LIMIT_TABLES[1:]:
        if set(limits[key]) != joints:
            differ = sorted(joints.symmetric_difference(limits[key]))
            raise ValueError(f"'{path}': '{key}' and '{LIMIT_TABLES[0]}' name different joints: {differ}.")
    return limits


def limits_robot_model(path: Path) -> str | None:
    """The robot model a ``--limits-from`` file was written for (``source.robot_model``), None when it names none."""
    data = json.loads(Path(path).read_text())
    source = data.get("source") if isinstance(data, dict) else None
    model = source.get("robot_model") if isinstance(source, dict) else None
    return model if isinstance(model, str) and model else None


def limits_warnings(
    limits: dict[str, dict[str, float]], limits_model: str | None, record_model: str | None, names: list[str]
) -> list[str]:
    """What keeps the ``--limits-from`` figures of a record from being its own: a file written for another robot
    model than the record's, dance joints (``names``) the file does not list."""
    found = []
    # the figures are still given: the file holds limits another robot may share, the reader decides
    if limits_model and record_model and limits_model.upper() != str(record_model).upper():
        found.append(
            f"the limits file is for Model {limits_model}, the record is Model {record_model}: its torque and current"
            f" ratios use Model {limits_model}'s limits"
        )
    unlisted = [name for name in names if name not in limits[LIMIT_TABLES[0]]]
    # without this, an empty ratio list reads as "no joint near its limit"
    if unlisted and len(unlisted) == len(names):
        found.append("the limits file lists none of the record's dance joints: no torque or current ratio")
    elif unlisted:
        found.append(f"the limits file does not list {', '.join(unlisted)}: no torque or current ratio")
    return found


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
    # the runtime gives the base path and heading one code, and the step lateness, the schedule slip and the late
    # step 0 of a scheduled start another
    if code == "base_tracking":
        return "base_yaw" if "heading" in reason else "base_path"
    if code == "loop_delay":
        if "after its start time" in reason:
            return "start_delay"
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

    ``start_delay`` (a scheduled start only) is the exception: the runtime records the delay of step 0 before it
    judges it, so a run that step 0's late begin stopped has the entry, with the value it stopped at.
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

    limit = _stop_line(safety.get("max_start_delay"))
    delay = (run.get("schedule") or {}).get("step0_delay_s")
    # from run.json alone: a step 0 that began too late stopped the run before any step was logged
    if limit and not isinstance(delay, bool) and isinstance(delay, (int, float)) and math.isfinite(delay):
        stops["start_delay"] = _upper_line(float(delay), limit, "s")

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


def _positive_seconds(seconds: dict[str, float]) -> dict[str, float]:
    """The joints with a time above zero, longest first [s]."""
    return {name: round(float(s), 3) for name, s in sorted(seconds.items(), key=lambda kv: -kv[1]) if s > 0}


def _dance_block(
    state: dict[str, np.ndarray],
    torque: np.ndarray,
    model_m: bool,
    limits: dict[str, dict[str, float]] | None = None,
) -> dict | None:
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
    dance_torque = np.abs(sel(torque))
    peak_torque = np.nanmax(dance_torque, axis=0)
    block = {
        "peak_speed_over_urdf_limit": top(by_name(dance_speed_ratio(state))),
        "controller_reference_error_rad_max": top(
            by_name(np.nanmax(np.abs(sel(state["target_position"]) - sel(state["position"])), axis=0))
        ),
        "peak_torque_nm": top(by_name(peak_torque), 5, 1),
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
        block["time_at_current_limit_s"] = _positive_seconds(by_name(seconds))
    if limits is not None:
        # a joint the file does not list compares with NaN: no ratio, and never above a rating
        gear, repeated, current_limit = (
            np.array([limits[key].get(name, math.nan) for name in names])
            for key in ("gear_peak_torque", "gear_repeated_torque", "current_limit")
        )
        above = state_intervals(state)[dance] @ (dance_torque > repeated)
        block["peak_torque_over_gear_rating"] = top(by_name(peak_torque / gear))
        block["time_above_repeated_rating_s"] = _positive_seconds(by_name(above))
        block["peak_current_over_limit"] = top(by_name(np.nanmax(current, axis=0) / current_limit))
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


def summarize(run_dir: Path, limits_from: Path | None = None) -> dict:
    """Summary of one recorded run (see the module docstring), in plain JSON values; ``limits_from`` adds the
    ratios to the per-joint limits of that file (:func:`load_limits`, whose errors it raises)."""
    limits = load_limits(limits_from) if limits_from is not None else None
    limits_model = limits_robot_model(limits_from) if limits_from is not None else None
    with warnings.catch_warnings():
        # quantities the robot does not report (e.g. the simulator's currents) are NaN throughout
        warnings.filterwarnings("ignore", "All-NaN slice", RuntimeWarning)
        summary = _summarize(Path(run_dir), limits, limits_model)
    if limits_from is not None:
        summary["limits_from"] = str(limits_from)
    return strict(summary)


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


def _summarize(
    run_dir: Path, limits: dict[str, dict[str, float]] | None = None, limits_model: str | None = None
) -> dict:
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
        dance = _dance_block(state, scaled_torque(state, scale["factor"]), model_m, limits)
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
        if limits is not None and dance is not None:
            names = [str(n) for n in state["dance_joint_names"]]
            found += limits_warnings(limits, limits_model, run.get("robot_model"), names)
    summary["warnings"] = found
    return summary


_HARDWARE_VERSION = re.compile(r"[vV]?(\d+)\.(\d+)(?:\.\d+)?")
"""A hardware version such as ``v1.3``: major and minor number, as ``rby1_reach_runtime.dance_contract`` reads it
(this tool imports nothing of the runtime, so that it runs on a record alone)."""

MOTION_ROBOT_MODELS = ("M",)
"""Robot models whose exported motion names its hardware version: those ``tools/dance`` of rby1_lab has descriptions
for. The key it is named by is ``<model>_v<major>.<minor>`` in lower case, the keys of
``rby1_lab.assets.rby1_models`` (a test of rby1_lab holds the two together)."""


def motion_model_record(run: dict) -> dict[str, str] | None:
    """What an exported motion says about the robot a run was recorded on: the entry ``robot_model`` of the motion
    format (key and version), by which ``tools/dance`` of rby1_lab picks the robot description.

    None when the run does not say: a record written before the runtime checked the hardware version (2026-12-27), a
    version it could not read, or a model outside :data:`MOTION_ROBOT_MODELS`. A motion without the entry is read as
    Model M v1.2, as before; with it a Model M v1.3 record is no longer judged with the v1.2 wrist and its ratings.
    """
    model = str(run.get("robot_model") or "").upper()
    versions = run.get("robot_model_version")
    # the hardware the run went ahead on: what the robot reported, or what the operator stated for a core that
    # reports none
    version = versions.get("robot") if isinstance(versions, dict) else None
    match = _HARDWARE_VERSION.fullmatch(version.strip()) if isinstance(version, str) else None
    if model not in MOTION_ROBOT_MODELS or match is None:
        return None
    version = f"v{int(match.group(1))}.{int(match.group(2))}"
    return {"key": f"{model.lower()}_{version}", "version": version}


def export_motion(run_dir: Path, output: Path, rate: float = 100.0) -> Path:
    """Write the dance phase of the measured states as a motion file and return the file written.

    The layout is the motion format (``fps``, ``dof_names``: the base DOFs then the dance joints, ``dof_positions``,
    ``dof_velocities``, ``metadata`` with ``kind`` "measured" and, when the run names its hardware version,
    ``robot_model``: :func:`motion_model_record`), which ``tools/dance/render_motion.py`` and
    ``tools/dance/motion_torques.py`` read. ``.npz`` is added to a name without it, as NumPy does.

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
    run = json.loads(run_file.read_text()) if run_file.is_file() else {}
    found = record_warnings(state, _steps_duration(_read_steps(run_dir)), _outcome(run))
    robot_model = motion_model_record(run)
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
                    **({} if robot_model is None else {"robot_model": robot_model}),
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
    parser.add_argument(
        "--limits-from",
        type=Path,
        default=None,
        metavar="FILE",
        help=(
            "Per-joint torque and current limits (JSON, written by rby1_lab's tools/dance/write_limits_file.py): adds"
            " the dance phase's torque and current ratios to them."
        ),
    )
    args = parser.parse_args(argv)
    if args.export_motion and len(args.runs) != 1:
        raise SystemExit("--export-motion takes one run.")
    if args.limits_from is not None:
        # a bad file is a usage error, found before any run is read
        try:
            load_limits(args.limits_from)
        except (OSError, ValueError) as error:
            parser.error(f"--limits-from: {error}")
    summaries = [summarize(run, args.limits_from) for run in args.runs]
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
