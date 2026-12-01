# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Loop timing of a dance against the fake clock: what it records, and the stop when the dance falls behind.

The loop starts the next step at once after an overrun, so the step lateness never sees time lost inside a step
(a slow inference, a slow send) or steps that each take longer than the period. The schedule slip, counted from the
clock of step 1, does: past ``DanceSafetyConfig.schedule_slip_limit()`` the dance stops on ``[loop_delay]``.
Delays are injected with ``FakeClock.sleep`` inside the policy, the send (``FakeRobot.send_latency``) or the state
read; every other step takes exactly its period on the fake clock.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from test_dance import make_rig, policy_bundle
from test_dance_stops import after_stream, assert_stopped_cleanly, records, steps

import run_dance
from rby1_reach_runtime import dance_session
from rby1_reach_runtime.dance_contract import BASE_DOF_NAMES
from rby1_reach_runtime.dance_io import DanceRobotIO
from rby1_reach_runtime.dance_session import DanceOptions, DanceSafetyConfig

DEPLOY_DIR = Path(__file__).resolve().parents[1]
TIMING = ["wall_time", "compute_time", "send_time", "schedule_slip"]
UPC_RECORD = DEPLOY_DIR / "runs/upc_1.60/20261124_112103_dance-control"
"""A control run of v15 on the Model M robot 1.60 (2026-11-24), written before the timing columns."""
STALL = 0.3
"""A delay inside one step [s]: three times the default slip limit."""


@pytest.fixture()
def bundle(dance_bundle):
    return dance_bundle


@pytest.fixture()
def dynamics(dance_dynamics):
    return dance_dynamics


def stalling_policy(stalls: set[int], rig_of):
    """A policy of zero actions whose calls numbered in ``stalls`` (1 is the first) take ``STALL`` of fake time.

    ``rig_of()`` returns the rig, made after the policy.
    """
    calls = []

    def policy(observation):
        calls.append(len(calls) + 1)
        if calls[-1] in stalls:
            rig_of().clock.sleep(STALL)
        return np.zeros(25)

    return policy, calls


def control_rig(bundle, dynamics, tmp_path, stalls: set[int]):
    controlled, _ = policy_bundle(bundle, tmp_path)
    rig = None
    policy, calls = stalling_policy(stalls, lambda: rig)
    rig = make_rig(controlled, dynamics, tmp_path, policy=policy)
    return rig, calls


def run_record(result) -> dict:
    return json.loads((result.log_directory / "run.json").read_text())


def record_files(directory: Path) -> dict[str, tuple[int, int]]:
    """Size and modification time of every file under ``directory``, by relative path."""
    return {
        str(path.relative_to(directory)): (path.stat().st_size, path.stat().st_mtime_ns)
        for path in directory.rglob("*")
        if path.is_file()
    }


def test_slow_policy_call_stops_the_dance(bundle, dynamics, tmp_path):
    # decisions at 10 Hz: the fifth one is step 40
    rig, calls = control_rig(bundle, dynamics, tmp_path, stalls={5})
    result = rig.session.run(DanceOptions(mode="control", duration=2.0, posture_duration=2.0))
    assert_stopped_cleanly(rig, result, "loop_delay")
    assert "behind" in result.reason and "(allowed: 100 ms)" in result.reason
    assert len(calls) == 5
    run = steps(result)
    # step 41 stops before it is logged; the step lateness never saw the stall
    assert len(run) == 41
    assert run["compute_time"][40] == pytest.approx(STALL, abs=0.002)
    assert np.all(run["step_lateness"] < 0.005)
    assert np.nanmax(run["schedule_slip"]) < 0.003


def test_slow_send_stops_the_dance(bundle, dynamics, tmp_path):
    rig = make_rig(bundle, dynamics, tmp_path)
    fired = after_stream(rig, 1.0, lambda: setattr(rig.robot, "send_latency", STALL))
    result = rig.session.run(DanceOptions(mode="playback", duration=4.0, posture_duration=2.0))
    assert fired
    assert_stopped_cleanly(rig, result, "loop_delay")
    assert "behind" in result.reason
    run = steps(result)
    assert run["send_time"][-1] == pytest.approx(STALL, abs=0.002)
    assert np.all(run["send_time"][:-1] < 0.005)
    assert len(run) < 110


def test_steps_that_stay_late_stop_the_dance(bundle, dynamics, tmp_path):
    rig = make_rig(bundle, dynamics, tmp_path)
    read = rig.io.snapshot

    def slow_read():
        # every step takes 24 ms of a 10 ms period; each one starts at once, so none is late by the lateness
        rig.clock.sleep(0.024)
        return read()

    rig.io.snapshot = slow_read
    result = rig.session.run(DanceOptions(mode="dry-run", duration=2.0))
    assert result.outcome == "stopped"
    assert "[loop_delay]" in result.reason and "behind" in result.reason
    assert run_record(result)["outcome"]["reason"] == result.reason
    run = steps(result)
    assert len(run) < 12
    assert np.all(run["step_lateness"] < 0.005)
    slip = run["schedule_slip"]
    assert np.isnan(slip[0]) and slip[1] == pytest.approx(0.0, abs=1e-9)
    np.testing.assert_allclose(np.diff(slip[1:]), 0.014, atol=1e-6)


def test_long_first_step_is_exempt(bundle, dynamics, tmp_path):
    # the first step opens the stream and makes the first inference: its time is not held against the clock
    rig, calls = control_rig(bundle, dynamics, tmp_path, stalls={1})
    result = rig.session.run(DanceOptions(mode="control", duration=1.0, posture_duration=2.0))
    assert result.outcome == "completed", result.reason
    run = steps(result)
    assert run["compute_time"][0] == pytest.approx(STALL, abs=0.002)
    assert np.isnan(run["schedule_slip"][0])
    assert result.summary["schedule_slip_ms_max"] < 3.0


@pytest.mark.parametrize(
    ("max_loop_delay", "limit", "outcome"),
    [(DanceSafetyConfig().max_loop_delay, 0.1, "stopped"), (0.2, 0.4, "completed")],
)
def test_lan_recipe_raises_the_slip_limit(max_loop_delay, limit, outcome, bundle, dynamics, tmp_path):
    rig, _ = control_rig(bundle, dynamics, tmp_path, stalls={5})
    safety = DanceSafetyConfig(max_loop_delay=max_loop_delay)
    result = rig.session.run(DanceOptions(mode="control", duration=2.0, posture_duration=2.0, safety=safety))
    assert result.outcome == outcome, result.reason
    record = run_record(result)
    assert record["schedule_slip_limit_s"] == pytest.approx(limit)
    assert record["options"]["safety"]["max_schedule_slip"] is None
    if outcome == "stopped":
        # the derived limit fired, not another stop
        assert_stopped_cleanly(rig, result, "loop_delay")
        assert "behind" in result.reason and f"(allowed: {limit * 1000:.0f} ms)" in result.reason
    else:
        # one stall leaves the rest of the dance that far behind; the clock does not catch up
        assert result.summary["steps"] == 200
        assert 250.0 < result.summary["schedule_slip_ms_max"] < limit * 1000.0


def test_max_schedule_slip_overrides_the_default(bundle, dynamics, tmp_path):
    rig, _ = control_rig(bundle, dynamics, tmp_path, stalls={5})
    safety = DanceSafetyConfig(max_schedule_slip=0.35)
    result = rig.session.run(DanceOptions(mode="control", duration=2.0, posture_duration=2.0, safety=safety))
    assert result.outcome == "completed", result.reason
    assert run_record(result)["schedule_slip_limit_s"] == pytest.approx(0.35)


def test_infinite_loop_delay_says_the_schedule_stop_is_off(bundle, dynamics, tmp_path):
    # --max-loop-delay inf stays accepted; the schedule stop it turns off is said, not silent
    rig, _ = control_rig(bundle, dynamics, tmp_path, stalls={5})
    safety = DanceSafetyConfig(max_loop_delay=float("inf"))
    result = rig.session.run(DanceOptions(mode="control", duration=2.0, posture_duration=2.0, safety=safety))
    assert result.outcome == "completed", result.reason
    assert any(line.startswith("warning: no schedule stop") for line in rig.lines)
    assert run_record(result)["schedule_slip_limit_s"] == float("inf")


def test_healthy_run_has_no_slip(bundle, dynamics, tmp_path):
    rig = make_rig(bundle, dynamics, tmp_path)
    result = rig.session.run(DanceOptions(mode="playback", duration=4.0, posture_duration=2.0))
    assert result.outcome == "completed", result.reason
    assert not any(line.startswith("warning: no schedule stop") for line in rig.lines)
    summary = result.summary
    assert summary["schedule_slip_ms_max"] < 3.0
    assert summary["step_period_ms"]["median"] == pytest.approx(10.0, abs=0.01)
    assert summary["step_period_ms"]["max"] == pytest.approx(10.0, abs=0.01)
    # the fake robot's send takes 4 ms
    assert summary["send_time_ms"]["max"] == pytest.approx(4.0, abs=0.01)
    assert summary["compute_time_ms"]["max"] < 1.0
    assert run_record(result)["summary"] == summary


def test_dry_run_logs_no_send_time(bundle, dynamics, tmp_path):
    rig = make_rig(bundle, dynamics, tmp_path)
    result = rig.session.run(DanceOptions(mode="dry-run", duration=0.5))
    assert result.outcome == "completed", result.reason
    run = steps(result)
    assert np.isnan(run["send_time"]).all() and np.isfinite(run["compute_time"]).all()
    assert result.summary["send_time_ms"] is None
    np.testing.assert_allclose(run["wall_time"], run["time"], atol=1e-9)


def test_timing_columns_come_last(bundle, dynamics, tmp_path):
    rig = make_rig(bundle, dynamics, tmp_path)
    result = rig.session.run(DanceOptions(mode="dry-run", duration=0.5))
    header = (result.log_directory / "steps.csv").read_text().splitlines()[0].split(",")
    names = rig.contract.joint_names
    before = [
        "time",
        "step_lateness",
        "state_age",
        "motion_time",
        "link_distance",
        "base_error",
        *(f"odometry_{axis}" for axis in ("x", "y", "yaw")),
        *(f"reference_{name}" for name in BASE_DOF_NAMES),
        *(f"se2_{axis}" for axis in ("vx", "vy", "wz")),
        *(f"q_{name}" for name in names),
        *(f"controller_{name}" for name in names),
        *(f"target_{name}" for name in names),
        *(f"qref_{name}" for name in names),
        *(f"action_{i}" for i in range(len(names) + 3)),
    ]
    assert header == before + TIMING
    if (UPC_RECORD / "steps.csv").is_file():
        # a record of before has exactly the columns that come before the timing ones (its own joint order)
        old = (UPC_RECORD / "steps.csv").read_text().split("\n", 1)[0].split(",")
        assert len(old) == len(before) and not set(TIMING) & set(old)


def test_analyze_reads_records_with_and_without_timing_columns(bundle, dynamics, tmp_path):
    sys.path.insert(0, str(DEPLOY_DIR / "tools"))
    from analyze_dance_run import summarize

    rig = make_rig(bundle, dynamics, tmp_path)
    result = rig.session.run(DanceOptions(mode="playback", duration=1.0, posture_duration=2.0))
    assert result.outcome == "completed", result.reason
    new = summarize(result.log_directory)
    assert new["steps"]["count"] == 100 and new["dance_phase"]["peak_speed_over_urdf_limit"]
    if not (UPC_RECORD / "steps.csv").is_file():
        pytest.skip(f"no record of before the timing columns: {UPC_RECORD}")
    files_before = record_files(UPC_RECORD)
    old = summarize(UPC_RECORD)
    assert old["steps"]["count"] == 1310 and old["dance_phase"]["peak_speed_over_urdf_limit"]
    # the robot's record is evidence: summarize only reads it
    assert record_files(UPC_RECORD) == files_before


@pytest.mark.parametrize(
    ("value", "message"),
    [(float("nan"), "is not a number"), (0.0, "must be more than 0 and finite"), (float("inf"), "must be more")],
)
def test_slip_limit_that_turns_the_stop_off_is_refused(value, message, bundle, dynamics, tmp_path):
    rig = make_rig(bundle, dynamics, tmp_path)
    safety = DanceSafetyConfig(max_schedule_slip=value)
    with pytest.raises(ValueError, match=f"--max-schedule-slip {message}"):
        rig.session.run(DanceOptions(mode="playback", duration=1.0, posture_duration=2.0, safety=safety))
    assert rig.robot.commands == [] and records(tmp_path) == []


def test_run_dance_passes_the_slip_limit(bundle, dynamics, tmp_path, monkeypatch):
    rig = make_rig(bundle, dynamics, tmp_path / "rig")

    def io_on_the_fake_clock(sdk, address, contract, robot_model=None):
        return DanceRobotIO(sdk, address, contract, now=rig.clock.now, sleep=rig.clock.sleep, robot_model=robot_model)

    def session_on_the_fake_clock(*args, **kwargs):
        return dance_session.DanceSession(*args, now=rig.clock.now, sleep=rig.clock.sleep, **kwargs)

    monkeypatch.setattr(run_dance, "DanceRobotIO", io_on_the_fake_clock)
    monkeypatch.setattr(run_dance, "DanceSession", session_on_the_fake_clock)
    arguments = ["--bundle", str(bundle), "--address", "127.0.0.1:50051", "--log-dir", str(tmp_path / "runs")]
    arguments += ["--duration", "0.2", "--no-state-record"]
    assert run_dance.main([*arguments, "--max-schedule-slip", "0.25"], sdk=rig.sdk) == 0
    assert run_dance.main([*arguments, "--max-loop-delay", "0.2"], sdk=rig.sdk) == 0
    first, second = (json.loads((record / "run.json").read_text()) for record in records(tmp_path / "runs"))
    assert first["options"]["safety"]["max_schedule_slip"] == 0.25 and first["schedule_slip_limit_s"] == 0.25
    assert second["options"]["safety"]["max_schedule_slip"] is None
    assert second["schedule_slip_limit_s"] == pytest.approx(0.4)
    assert run_dance.main([*arguments, "--max-schedule-slip", "inf"], sdk=rig.sdk) == 2
