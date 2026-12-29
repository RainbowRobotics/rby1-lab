# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The analysis tool (``tools/analyze_dance_run.py``) on records of a scheduled start, and on records without one.

The scheduled records are written by the runtime itself on the fake robot (the rig of ``test_dance_scheduled_start``),
so the tool is held against what a show leaves on the robot's PC: the dance phase from the start time, the wait for it
as the phase ``countdown``, and the ``schedule`` block of run.json. Records of before (four phase names, no
``schedule`` block) must read as they did.
"""

import json

import numpy as np
import pytest
from test_analyze_dance_run import phased_states, plain_steps, rewrite_run, stop_line_record, tool, write_record
from test_dance import make_rig
from test_dance_scheduled_start import LEAD, Gate, scheduled_rig

from rby1_reach_runtime.dance_session import DanceOptions, DanceSafetyConfig

LATE_START = "[loop_delay] The dance would start 14 ms after its start time (allowed: 10 ms)."
"""The reason of a run whose step 0 began too late, as the runtime words it."""


@pytest.fixture()
def bundle(dance_bundle):
    return dance_bundle


@pytest.fixture()
def dynamics(dance_dynamics):
    return dance_dynamics


def late_by(seconds: float):
    """A session sleep whose every wait ends ``seconds`` late, as on a busy PC."""
    return lambda rig: lambda wait: rig.clock.sleep(wait + seconds)


def slow_stream_open(rig, seconds: float) -> None:
    open_stream = rig.io.open_stream

    def slow_open():
        open_stream()
        rig.clock.sleep(seconds)

    rig.io.open_stream = slow_open


# -- the start delay among the stop lines


def test_start_delay_of_a_scheduled_run_is_held_against_its_stop_line(bundle, dynamics, tmp_path):
    rig = scheduled_rig(bundle, dynamics, tmp_path, gate=Gate(), sleep=late_by(0.004))
    safety = DanceSafetyConfig(max_start_delay=0.02)
    result = rig.session.run(DanceOptions(mode="playback", duration=0.5, posture_duration=2.0, safety=safety))
    assert result.outcome == "completed", result.reason
    stops = tool().summarize(result.log_directory)["closest_to_stop"]
    # the run's own stop line, not the default of 10 ms
    assert stops["start_delay"] == {
        "value": 0.004,
        "stop_at": 0.02,
        "fraction": 0.2,
        "unit": "s",
        "stopped_the_run": False,
    }
    assert not any(entry["stopped_the_run"] for entry in stops.values())


def test_late_step_0_is_named_as_what_stopped_the_run(bundle, dynamics, tmp_path):
    rig = scheduled_rig(bundle, dynamics, tmp_path, gate=Gate())
    slow_stream_open(rig, 0.034)  # the open returns 14 ms after the start time
    result = rig.session.run(DanceOptions(mode="playback", duration=0.5, posture_duration=2.0))
    assert result.outcome == "stopped" and result.reason == LATE_START
    summary = tool().summarize(result.log_directory)
    stops = summary["closest_to_stop"]
    # no step was logged: the entry comes from the record's schedule block alone
    assert "steps" not in summary
    assert stops["start_delay"] == {
        "value": 0.014,
        "stop_at": 0.01,
        "fraction": 1.4,
        "unit": "s",
        "stopped_the_run": True,
    }
    assert [name for name, entry in stops.items() if entry["stopped_the_run"]] == ["start_delay"]


def test_start_delay_entry_needs_a_start_time_and_a_step_0(tmp_path, bundle, dynamics):
    # a run that starts at once has no start time to be late for
    plain = make_rig(bundle, dynamics, tmp_path / "plain")
    result = plain.session.run(DanceOptions(mode="playback", duration=0.5, posture_duration=2.0))
    assert "start_delay" not in tool().summarize(result.log_directory)["closest_to_stop"]

    directory = stop_line_record(tmp_path / "synthetic")
    entries = set(tool().summarize(directory)["closest_to_stop"])
    schedule = {"start_time_s": 12.0, "step0_delay_s": 0.003, "first_command_delay_s": 0.008}
    blocks = {
        "no schedule block (a record of before)": None,
        "schedule: null": {"schedule": None},
        "the run ended before step 0": {"schedule": {**schedule, "step0_delay_s": None}},
        "not a number": {"schedule": {**schedule, "step0_delay_s": "soon"}},
    }
    for case, block in blocks.items():
        rewrite_run(
            directory, lambda run, block=block: run.pop("schedule", None) if block is None else run.update(block)
        )
        assert set(tool().summarize(directory)["closest_to_stop"]) == entries, case
    # with a delay the entry is added, and no other entry changes
    rewrite_run(directory, lambda run: run.update(schedule=schedule))
    stops = tool().summarize(directory)["closest_to_stop"]
    assert set(stops) == entries | {"start_delay"}
    assert (stops["start_delay"]["value"], stops["start_delay"]["stop_at"]) == (0.003, 0.01)
    # a record whose options name no such stop line: nothing to hold the delay against
    rewrite_run(directory, lambda run: run["options"]["safety"].pop("max_start_delay"))
    assert set(tool().summarize(directory)["closest_to_stop"]) == entries


@pytest.mark.parametrize(
    ("reason", "check"),
    [
        (LATE_START, "start_delay"),
        ("[loop_delay] The dance is 104 ms behind its clock (allowed: 100 ms).", "schedule_slip"),
        ("[loop_delay] The control step is 52 ms late.", "loop_delay"),
    ],
)
def test_each_loop_delay_stop_marks_its_own_entry(reason, check, tmp_path):
    directory = stop_line_record(tmp_path)
    schedule = {"start_time_s": 12.0, "step0_delay_s": 0.014}
    rewrite_run(directory, lambda run: run.update(schedule=schedule, outcome={"result": "stopped", "reason": reason}))
    stops = tool().summarize(directory)["closest_to_stop"]
    assert [name for name, entry in stops.items() if entry["stopped_the_run"]] == [check]


# -- the phases of the state record


def test_summary_of_a_scheduled_run_counts_the_countdown_apart(bundle, dynamics, tmp_path):
    rig = scheduled_rig(bundle, dynamics, tmp_path, gate=Gate())
    result = rig.session.run(DanceOptions(mode="playback", duration=1.0, posture_duration=2.0))
    assert result.outcome == "completed", result.reason
    summary = tool().summarize(result.log_directory)
    states = summary["states"]
    assert list(states["phase_seconds"]) == ["posture", "dance", "stop", "countdown"]
    assert states["phase_seconds"]["posture"] == pytest.approx(2.0, abs=0.02)
    assert states["phase_seconds"]["countdown"] == pytest.approx(LEAD, abs=0.011)
    # the dance phase is the dance: as long as its steps, not 50 ms longer
    assert states["phase_seconds"]["dance"] == pytest.approx(1.0, abs=0.011)
    assert states["dance_recorded_s"] == states["phase_seconds"]["dance"]
    assert summary["steps"]["duration_s"] == 0.99
    assert summary["warnings"] == []


def moved_at(motion_file, threshold: float = 1.0e-3) -> int:
    """The first frame of a motion file in which a joint is ``threshold`` [rad] from where it started."""
    with np.load(motion_file) as motion:
        joints = motion["dof_positions"][:, 3:]
    return int(np.argmax(np.abs(joints - joints[0]).max(axis=1) > threshold))


def test_exported_motion_of_a_scheduled_run_begins_with_the_dance(bundle, dynamics, tmp_path):
    options = DanceOptions(mode="playback", duration=1.0, posture_duration=2.0)
    plain = make_rig(bundle, dynamics, tmp_path / "plain")
    scheduled = scheduled_rig(bundle, dynamics, tmp_path / "scheduled", gate=Gate())
    exported = {}
    for name, rig in (("plain", plain), ("scheduled", scheduled)):
        result = rig.session.run(options)
        assert result.outcome == "completed", result.reason
        exported[name] = tool().export_motion(result.log_directory, tmp_path / f"{name}.npz")
    with np.load(exported["plain"]) as a, np.load(exported["scheduled"]) as b:
        assert len(a["dof_positions"]) == pytest.approx(len(b["dof_positions"]), abs=1)
        assert json.loads(str(b["metadata"]))["complete"] is True
    # motion time 0 is the first command in both: the wait for the start time is not part of the measured motion
    assert moved_at(exported["plain"]) > 0
    assert moved_at(exported["scheduled"]) == pytest.approx(moved_at(exported["plain"]), abs=1)


# -- records of before


def as_recorded_before(directory) -> None:
    """Rewrite a record's state.npz with the four phase names recorders wrote before the phase ``countdown``."""
    with np.load(directory / "state.npz") as data:
        arrays = {key: data[key] for key in data.files}
    assert [str(name) for name in arrays["phases"][:4]] == ["idle", "posture", "dance", "stop"]
    assert arrays["phase"].max() <= 3
    arrays["phases"] = arrays["phases"][:4]
    np.savez_compressed(directory / "state.npz", **arrays)


def test_record_with_the_four_phase_names_of_before_reads_the_same(tmp_path):
    states = phased_states({"idle": 4, "posture": 40, "dance": 100, "stop": 20})
    directory = write_record(tmp_path, states, plain_steps(50))
    new = tool().summarize(directory)
    motion = tool().export_motion(directory, tmp_path / "new.npz")
    as_recorded_before(directory)
    old = tool().summarize(directory)
    assert old == new
    # each state stands for the 5 ms to the next one; the last for none
    assert old["states"]["phase_seconds"] == {
        "idle": 0.02,
        "posture": 0.2,
        "dance": 0.5,
        "stop": pytest.approx(0.095, abs=0.006),
    }
    with np.load(motion) as a, np.load(tool().export_motion(directory, tmp_path / "old.npz")) as b:
        np.testing.assert_array_equal(a["dof_positions"], b["dof_positions"])
