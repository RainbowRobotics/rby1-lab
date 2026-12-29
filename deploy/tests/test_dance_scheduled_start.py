# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""A scheduled start against the fake robot: step 0 begins at the start time or the run does not start, and nothing
else changed.

A start gate names the time control step 0 begins (``ScheduledStart``). The tests check that the first dance command
goes out at that time, that the dance is held against a clock that starts there, that a start which cannot be made is
refused before any stream command, what the record says of the time the first command left and of time lost later
(it is not regained; the run stops at the slip limit only), the phases of the state record, what ``on_phase`` is
told, the ``schedule`` block of run.json, what ``run_dance.main`` hands its operator, and that a run without a start
time (no gate, or a gate that names none) sends command for command what it sends without the gate.

Times are fake (``FakeClock``: 2 ms steps), so a start time a whole number of steps ahead is met exactly; delays are
injected with ``FakeClock.sleep`` in the session's sleep, the state read or the stream's open.
"""

import builtins
import io
import json
import math
import signal
import sys
import time

import numpy as np
import pytest
from fake_sdk import ControlManagerState
from test_dance import make_rig, policy_bundle, streamed
from test_dance_stops import RECORDS, raise_handled, records, steps

import run_dance
from rby1_reach_runtime import dance_session
from rby1_reach_runtime.dance_contract import load_dance_contract
from rby1_reach_runtime.dance_io import DanceRobotIO
from rby1_reach_runtime.dance_session import (
    MIN_START_LEAD,
    STREAM_OPEN_LEAD,
    DanceOptions,
    DanceSafetyConfig,
    DanceSafetyMonitor,
    DanceSession,
    ScheduledStart,
    StartCancelled,
)
from rby1_reach_runtime.robot_io import CUTOFF_FREQUENCY_PARAMETER, RobotError
from rby1_reach_runtime.safety import SafetyViolation
from rby1_reach_runtime.state_recorder import PHASES as RECORD_PHASES

LEAD = 1.0
"""Time from the gate's answer to the start time it names [s]: a whole number of fake clock steps."""
RECORD_KEYS = [
    "mode",
    "options",
    "bundle",
    "robot_model",
    "robot_model_version",
    "motion",
    "started",
    "controller_idle_after_cancel",
    "parameters_not_restored",
    "schedule",
    "outcome",
    "state_record",
    "cleanup_errors",
    "disabled_checks",
    "base_origin",
    "start_posture_error_rad",
    "schedule_slip_limit_s",
    "summary",
]
"""Keys of the run.json of a playback or control run with a state record, in order: the keys of a record without the
``schedule`` block, and the block before the outcome, so that the keys written when a run finishes stay the last ones
(``test_dance_stops`` reads them from the end)."""
PHASES = [
    "bring_up_question",
    "posture_question",
    "posture",
    "start_question",
    "waiting",
    "countdown",
    "dance",
    "stop",
]
"""Every phase ``on_phase`` is told, in the order of a run that asks every question and schedules its start."""


@pytest.fixture()
def bundle(dance_bundle):
    return dance_bundle


@pytest.fixture()
def dynamics(dance_dynamics):
    return dance_dynamics


@pytest.fixture()
def stop_signal_guard():
    """Record SIGTERM instead of letting it end pytest; the handler of before comes back afterwards."""
    received = []
    previous = signal.signal(signal.SIGTERM, lambda signum, frame: received.append(signum))
    yield received
    signal.signal(signal.SIGTERM, previous)


class Gate:
    """A start gate on the rig's clock: names the time ``lead`` after it is asked, or none (``lead`` None).

    ``wait`` is the fake time the gate blocks first [s]; ``error`` is raised instead of an answer.
    """

    def __init__(self, lead: float | None = LEAD, info: dict | None = None, wait: float = 0.0, error=None):
        self.lead, self.info, self.wait, self.error = lead, info or {}, wait, error
        self.clock = None
        self.asked: list[float] = []
        self.time = math.nan
        """The start time named [s on the fake clock]."""

    def __call__(self) -> ScheduledStart | None:
        self.asked.append(self.clock.now())
        if self.wait:
            self.clock.sleep(self.wait)
        if self.error is not None:
            raise self.error
        if self.lead is None:
            return None
        self.time = self.clock.now() + self.lead
        return ScheduledStart(self.time, self.info)


def scheduled_rig(bundle, dynamics, tmp_path, gate=None, on_phase=None, policy=None, confirm=True, sleep=None, **rig):
    """``make_rig`` with a session that has the start gate and the phase listener.

    ``make_rig`` knows neither, so a second session takes over the rig's open connection and robot model.
    ``sleep(rig)`` returns the session's sleep (default: the fake clock's).
    """
    rig = make_rig(bundle, dynamics, tmp_path, policy=policy, confirm=confirm, **rig)
    if isinstance(gate, Gate):
        gate.clock = rig.clock
    session = DanceSession(
        rig.io,
        rig.contract,
        policy,
        tmp_path,
        now=rig.clock.now,
        sleep=rig.clock.sleep if sleep is None else sleep(rig),
        report=rig.lines.append,
        confirm=confirm if callable(confirm) else lambda question: confirm,
        start_gate=gate,
        on_phase=on_phase,
    )
    session.kinematics, session.kinematics_error = rig.session.kinematics, rig.session.kinematics_error
    rig.session = session
    return rig


def zero_policy(observation):
    return np.zeros(25)


def rig_for(mode: str, bundle, dynamics, tmp_path, **options):
    """A scheduled rig for ``mode``: control runs the playback bundle with a policy section and zero actions."""
    if mode != "control":
        return scheduled_rig(bundle, dynamics, tmp_path, **options)
    tmp_path.mkdir(parents=True, exist_ok=True)
    controlled, _ = policy_bundle(bundle, tmp_path)
    return scheduled_rig(controlled, dynamics, tmp_path, policy=zero_policy, **options)


def run_record(result) -> dict:
    return json.loads((result.log_directory / "run.json").read_text())


def stream_open_times(rig) -> list[float]:
    """Fake times at which the runtime opens a command stream, filled as it does."""
    opened, create = [], rig.robot.create_command_stream

    def create_and_note(priority=1):
        opened.append(rig.clock.now())
        return create(priority)

    rig.robot.create_command_stream = create_and_note
    return opened


def assert_nothing_streamed(rig, result, reason: str) -> None:
    """The run was declined for ``reason`` without a stream, with the robot's parameters back and a record."""
    assert result.outcome == "declined", result.reason
    assert result.reason == reason
    assert streamed(rig) == [] and rig.robot.streams == []
    assert rig.robot.parameters[CUTOFF_FREQUENCY_PARAMETER] == "3"
    assert result.summary == {"steps": 0}
    for name in RECORDS:
        assert (result.log_directory / name).is_file(), name
    assert run_record(result)["outcome"] == {"result": "declined", "reason": reason}


# -- step 0 at the start time


@pytest.mark.parametrize("mode", ["playback", "control"])
def test_first_dance_command_is_sent_at_the_start_time(mode, bundle, dynamics, tmp_path):
    gate = Gate()
    rig = rig_for(mode, bundle, dynamics, tmp_path, gate=gate)
    opened = stream_open_times(rig)
    result = rig.session.run(DanceOptions(mode=mode, duration=1.0, posture_duration=2.0))
    assert result.outcome == "completed", result.reason
    assert len(gate.asked) == 1
    commands = streamed(rig)
    assert len(commands) == 101  # 100 steps and the command that stops the base
    assert commands[0]["time"] == pytest.approx(gate.time, abs=1e-6)
    np.testing.assert_allclose([c["time"] for c in commands[:100]], gate.time + 0.01 * np.arange(100), atol=1e-6)
    # the stream is opened shortly before, so that step 0 only sends
    assert opened == [pytest.approx(gate.time - STREAM_OPEN_LEAD, abs=1e-6)]
    run = steps(result)
    assert run["step_lateness"][0] == pytest.approx(0.0, abs=1e-6)
    assert run["wall_time"][0] == pytest.approx(0.0, abs=1e-6)
    # the slip is counted from the start time, in step 0 too
    np.testing.assert_allclose(run["schedule_slip"], 0.0, atol=1e-6)
    assert result.summary["schedule_slip_ms_max"] == pytest.approx(0.0, abs=1e-3)


def test_time_lost_in_step_0_counts_against_the_start_time(bundle, dynamics, tmp_path):
    # without a start time step 0 is exempt (test_dance_timing.test_long_first_step_is_exempt): its clock is step 1
    tmp_path.mkdir(exist_ok=True)
    controlled, _ = policy_bundle(bundle, tmp_path)
    rig = None
    calls = []

    def policy(observation):
        calls.append(rig.clock.now())
        if len(calls) == 1:
            rig.clock.sleep(0.03)  # the first inference takes 30 ms of a 10 ms period
        return np.zeros(25)

    gate = Gate()
    rig = scheduled_rig(controlled, dynamics, tmp_path, gate=gate, policy=policy)
    result = rig.session.run(DanceOptions(mode="control", duration=1.0, posture_duration=2.0))
    assert result.outcome == "completed", result.reason
    run = steps(result)
    assert calls[0] == pytest.approx(gate.time, abs=1e-6)
    assert run["schedule_slip"][0] == pytest.approx(0.0, abs=1e-6)
    # 30 ms of inference and the 4 ms send of the fake robot: step 1 starts 24 ms behind the start time's clock
    assert run["schedule_slip"][1] == pytest.approx(0.024, abs=1e-6)
    assert run["wall_time"][1] == pytest.approx(0.034, abs=1e-6)
    assert result.summary["schedule_slip_ms_max"] == pytest.approx(24.0, abs=0.01)


def test_long_step_0_stops_a_scheduled_dance(bundle, dynamics, tmp_path):
    tmp_path.mkdir(exist_ok=True)
    controlled, _ = policy_bundle(bundle, tmp_path)
    rig = None
    calls = []

    def policy(observation):
        calls.append(len(calls))
        if len(calls) == 1:
            rig.clock.sleep(0.3)
        return np.zeros(25)

    rig = scheduled_rig(controlled, dynamics, tmp_path, gate=Gate(), policy=policy)
    result = rig.session.run(DanceOptions(mode="control", duration=1.0, posture_duration=2.0))
    assert result.outcome == "stopped"
    assert "[loop_delay]" in result.reason
    assert len(steps(result)["time"].reshape(-1)) == 1  # step 0 was sent; step 1 stopped before its send
    assert len(streamed(rig)) == 2 and np.allclose(streamed(rig)[-1]["mobility_command"], 0.0)
    assert rig.robot.streams[0].cancelled


def test_sleep_that_ends_a_few_ms_late_still_starts(bundle, dynamics, tmp_path):
    def late_sleep(rig):
        return lambda seconds: rig.clock.sleep(seconds + 0.004)  # every sleep overshoots by 4 ms, as a busy PC's

    gate = Gate()
    rig = scheduled_rig(bundle, dynamics, tmp_path, gate=gate, sleep=late_sleep)
    result = rig.session.run(DanceOptions(mode="playback", duration=1.0, posture_duration=2.0))
    assert result.outcome == "completed", result.reason
    assert streamed(rig)[0]["time"] == pytest.approx(gate.time + 0.004, abs=1e-6)
    run = steps(result)
    assert run["step_lateness"][0] == pytest.approx(0.004, abs=1e-6)
    assert run["schedule_slip"][0] == pytest.approx(0.004, abs=1e-6)
    schedule = run_record(result)["schedule"]
    assert schedule["step0_delay_s"] == pytest.approx(0.004, abs=1e-6)
    # counted from the start time, not from the late begin of step 0: 4 ms late and the 4 ms of the send
    assert schedule["first_command_delay_s"] == pytest.approx(0.004 + rig.robot.send_latency, abs=1e-6)
    # the stream opened 4 ms after its time too, still before the start time
    assert schedule["stream_opened_before_s"] == pytest.approx(STREAM_OPEN_LEAD - 0.004, abs=1e-6)


def test_start_time_between_two_clock_steps_is_never_started_early(bundle, dynamics, tmp_path):
    # 1.001 s is not a whole number of 2 ms steps: the wait ends on the first step after the start time
    gate = Gate(lead=1.001)
    rig = scheduled_rig(bundle, dynamics, tmp_path, gate=gate)
    result = rig.session.run(DanceOptions(mode="playback", duration=0.5, posture_duration=2.0))
    assert result.outcome == "completed", result.reason
    delay = streamed(rig)[0]["time"] - gate.time
    assert 0.0 <= delay <= 0.002 + 1e-9
    assert run_record(result)["schedule"]["step0_delay_s"] == pytest.approx(delay, abs=1e-6)


def test_wait_for_an_instant_never_ends_early_on_the_real_clock(bundle, dynamics, tmp_path):
    # the session of run_dance: time.monotonic and time.sleep
    rig = make_rig(bundle, dynamics, tmp_path)
    session = DanceSession(rig.io, rig.contract, None, tmp_path)
    for wait in (0.03, 0.0101, 0.0):
        instant = time.monotonic() + wait
        session._sleep_until(instant)
        assert -1e-6 <= time.monotonic() - instant < 0.5
    # an instant that has passed is not waited for
    begin = time.monotonic()
    session._sleep_until(begin - 5.0)
    assert time.monotonic() - begin < 0.5


def test_wait_for_an_instant_sleeps_again_after_a_sleep_that_returns_early(bundle, dynamics, tmp_path):
    rig = make_rig(bundle, dynamics, tmp_path)
    sleeps = []

    def short_sleep(seconds):
        sleeps.append(seconds)
        rig.clock.sleep(seconds / 2)  # returns after half the time asked for

    session = DanceSession(rig.io, rig.contract, None, tmp_path, now=rig.clock.now, sleep=short_sleep)
    instant = rig.clock.now() + 0.064
    session._sleep_until(instant)
    assert len(sleeps) > 3
    assert 0.0 <= rig.clock.now() - instant + 1e-6 <= 0.002 + 1e-6


# -- when the first command leaves, and time that is lost afterwards


def send_end_times(rig) -> list[float]:
    """Fake times at which the sends of the dance's commands return, filled as they do."""
    ended, send = [], rig.io.send_dance

    def send_and_note(targets, se2):
        send(targets, se2)
        ended.append(rig.clock.now())

    rig.io.send_dance = send_and_note
    return ended


def stall_in_send(rig, step: int, seconds: float) -> None:
    """Let the send of control step ``step`` take ``seconds`` longer, once: a slow send, a scheduler stall."""
    send, count = rig.io.send_dance, [0]

    def send_with_one_stall(targets, se2):
        if count[0] == step:
            rig.clock.sleep(seconds)
        count[0] += 1
        send(targets, se2)

    rig.io.send_dance = send_with_one_stall


def test_record_says_when_the_first_command_left(bundle, dynamics, tmp_path):
    gate = Gate()
    rig = scheduled_rig(bundle, dynamics, tmp_path, gate=gate)
    ended = send_end_times(rig)
    result = rig.session.run(DanceOptions(mode="playback", duration=0.5, posture_duration=2.0))
    assert result.outcome == "completed", result.reason
    schedule = run_record(result)["schedule"]
    # step 0 began on time; its command had left once the fake robot's send (4 ms) returned
    assert schedule["step0_delay_s"] == pytest.approx(0.0, abs=1e-6)
    assert ended[0] - gate.time == pytest.approx(rig.robot.send_latency, abs=1e-6)
    assert schedule["first_command_delay_s"] == pytest.approx(ended[0] - gate.time, abs=1e-6)
    # the three times of step 0 the log holds anyway: nothing is measured for it in the loop
    run = steps(result)
    logged = run["wall_time"][0] + run["compute_time"][0] + run["send_time"][0]
    assert schedule["first_command_delay_s"] == pytest.approx(logged, abs=2e-6)


def test_slow_step_0_shows_in_the_first_command_delay_and_is_not_regained(bundle, dynamics, tmp_path):
    # step 0 begins on time, so the start check passes; what its inference and send take is not limited by it
    tmp_path.mkdir(exist_ok=True)
    controlled, _ = policy_bundle(bundle, tmp_path)
    rig = None
    calls = []

    def policy(observation):
        calls.append(len(calls))
        if len(calls) == 1:
            rig.clock.sleep(0.044)  # the first inference takes 44 ms of a 10 ms period
        return np.zeros(25)

    gate = Gate()
    rig = scheduled_rig(controlled, dynamics, tmp_path, gate=gate, policy=policy)
    ended = send_end_times(rig)
    result = rig.session.run(DanceOptions(mode="control", duration=2.0, posture_duration=2.0))
    assert result.outcome == "completed", result.reason
    schedule = run_record(result)["schedule"]
    assert schedule["step0_delay_s"] == pytest.approx(0.0, abs=1e-6)
    assert schedule["first_command_delay_s"] == pytest.approx(0.048, abs=1e-6)
    assert schedule["first_command_delay_s"] == pytest.approx(ended[0] - gate.time, abs=1e-6)
    # the loop goes on from where step 0 ended: every later step stays 38 ms behind the start time's clock
    run = steps(result)
    np.testing.assert_allclose(run["schedule_slip"][1:], 0.038, atol=1e-6)
    late = np.array([command["time"] for command in streamed(rig)[1:200]]) - (gate.time + 0.01 * np.arange(1, 200))
    np.testing.assert_allclose(late, 0.038, atol=1e-6)
    assert result.summary["schedule_slip_ms_max"] == pytest.approx(38.0, abs=0.01)


def test_time_lost_in_a_later_step_is_not_regained(bundle, dynamics, tmp_path):
    gate = Gate()
    rig = scheduled_rig(bundle, dynamics, tmp_path, gate=gate)
    stall_in_send(rig, step=30, seconds=0.036)
    result = rig.session.run(DanceOptions(mode="playback", duration=2.0, posture_duration=2.0))
    # below the slip limit (100 ms by default) the dance goes on, behind the music by what it lost
    assert result.outcome == "completed", result.reason
    slip = steps(result)["schedule_slip"]
    np.testing.assert_allclose(slip[:31], 0.0, atol=1e-6)
    np.testing.assert_allclose(slip[31:], 0.03, atol=1e-6)
    late = np.array([command["time"] for command in streamed(rig)[:200]]) - (gate.time + 0.01 * np.arange(200))
    np.testing.assert_allclose(late[31:], 0.03, atol=1e-6)
    schedule = run_record(result)["schedule"]
    assert schedule["first_command_delay_s"] == pytest.approx(rig.robot.send_latency, abs=1e-6)


def test_time_lost_is_made_up_while_the_next_step_is_not_a_period_late(bundle, dynamics, tmp_path):
    # a step that ends before the step after next is due: the next steps start at once until the clock is met
    gate = Gate()
    rig = scheduled_rig(bundle, dynamics, tmp_path, gate=gate)
    stall_in_send(rig, step=30, seconds=0.012)
    result = rig.session.run(DanceOptions(mode="playback", duration=1.0, posture_duration=2.0))
    assert result.outcome == "completed", result.reason
    slip = steps(result)["schedule_slip"]
    assert slip[31] == pytest.approx(0.006, abs=1e-6)
    np.testing.assert_allclose(slip[34:], 0.0, atol=1e-6)


def test_time_lost_beyond_the_slip_limit_stops_the_dance(bundle, dynamics, tmp_path):
    gate = Gate()
    rig = scheduled_rig(bundle, dynamics, tmp_path, gate=gate)
    stall_in_send(rig, step=30, seconds=0.11)
    result = rig.session.run(DanceOptions(mode="playback", duration=2.0, posture_duration=2.0))
    assert result.outcome == "stopped"
    assert result.reason == "[loop_delay] The dance is 104 ms behind its clock (allowed: 100 ms)."
    assert len(steps(result)["time"]) == 31
    assert rig.robot.streams[0].cancelled


@pytest.mark.parametrize("mode", ["dry-run", "playback"])
def test_first_command_delay_of_a_run_that_sent_no_dance_command(mode, bundle, dynamics, tmp_path):
    gate = Gate()
    rig = scheduled_rig(bundle, dynamics, tmp_path, gate=gate)
    if mode == "playback":
        open_stream = rig.io.open_stream

        def slow_open():
            open_stream()
            rig.clock.sleep(0.034)  # step 0 would begin 14 ms late: the run stops before it sends

        rig.io.open_stream = slow_open
    result = rig.session.run(DanceOptions(mode=mode, duration=0.5, posture_duration=2.0))
    assert result.outcome == ("completed" if mode == "dry-run" else "stopped"), result.reason
    schedule = run_record(result)["schedule"]
    assert schedule["step0_delay_s"] is not None and schedule["first_command_delay_s"] is None


# -- a start that cannot be made is refused before any stream command


@pytest.mark.parametrize("lead", [-1.0, 0.0, 0.1, MIN_START_LEAD - 0.002, math.nan, math.inf])
def test_start_time_past_or_too_close_is_declined(lead, bundle, dynamics, tmp_path):
    gate = Gate(lead=lead)
    rig = scheduled_rig(bundle, dynamics, tmp_path, gate=gate)
    before = len(rig.robot.commands)
    result = rig.session.run(DanceOptions(mode="playback", duration=1.0, posture_duration=2.0))
    assert_nothing_streamed(rig, result, "start time missed")
    assert len(rig.robot.commands) == before + 1  # the move to the start posture, nothing after it
    schedule = run_record(result)["schedule"]
    assert schedule["step0_delay_s"] is None and schedule["stream_opened_before_s"] is None
    if math.isfinite(lead):
        assert schedule["start_time_s"] == pytest.approx(gate.time)


def test_start_time_at_the_least_lead_is_accepted(bundle, dynamics, tmp_path):
    gate = Gate(lead=MIN_START_LEAD + 0.002)
    rig = scheduled_rig(bundle, dynamics, tmp_path, gate=gate)
    result = rig.session.run(DanceOptions(mode="playback", duration=0.5, posture_duration=2.0))
    assert result.outcome == "completed", result.reason
    assert streamed(rig)[0]["time"] == pytest.approx(gate.time, abs=1e-6)


@pytest.mark.parametrize(("text", "reason"), [("called off by the console", "called off by the console"), ("", None)])
def test_cancelled_start_is_declined(text, reason, bundle, dynamics, tmp_path):
    gate = Gate(error=StartCancelled(text))
    rig = scheduled_rig(bundle, dynamics, tmp_path, gate=gate)
    result = rig.session.run(DanceOptions(mode="playback", duration=1.0, posture_duration=2.0))
    assert_nothing_streamed(rig, result, reason or "start cancelled")
    assert run_record(result)["schedule"] is None


def test_states_arriving_late_before_the_stream_opens_decline_the_start(bundle, dynamics, tmp_path):
    gate = Gate()
    rig = scheduled_rig(bundle, dynamics, tmp_path, gate=gate)
    wait_for_state = rig.io.wait_for_state

    def slow_wait(timeout=3.0):
        # the state the stream opens from takes 60 ms: the stream could only open after the start time
        if rig.clock.now() > gate.time - 0.1:
            rig.clock.sleep(0.06)
        return wait_for_state(timeout)

    rig.io.wait_for_state = slow_wait
    result = rig.session.run(DanceOptions(mode="playback", duration=1.0, posture_duration=2.0))
    assert_nothing_streamed(rig, result, "start time missed")
    assert run_record(result)["schedule"]["start_time_s"] == pytest.approx(gate.time)


def test_late_step_0_stops_before_the_first_dance_command(bundle, dynamics, tmp_path):
    gate = Gate()
    rig = scheduled_rig(bundle, dynamics, tmp_path, gate=gate)
    open_stream = rig.io.open_stream

    def slow_open():
        open_stream()
        rig.clock.sleep(0.034)  # the open returns 14 ms after the start time

    rig.io.open_stream = slow_open
    result = rig.session.run(DanceOptions(mode="playback", duration=1.0, posture_duration=2.0))
    assert result.outcome == "stopped"
    assert result.reason == "[loop_delay] The dance would start 14 ms after its start time (allowed: 10 ms)."
    # no step ran: the only stream command is the shutdown's, which holds the joints where they are with the base still
    assert result.summary == {"steps": 0}
    [stop] = streamed(rig)
    assert np.allclose(stop["mobility_command"], 0.0)
    assert stop["time"] == pytest.approx(gate.time + 0.014, abs=1e-6)
    assert np.allclose(stop["torso_command"], rig.robot.position[rig.robot.model_instance.torso_idx], atol=1e-6)
    assert rig.robot.streams[0].cancelled
    assert rig.robot.parameters[CUTOFF_FREQUENCY_PARAMETER] == "3"
    schedule = run_record(result)["schedule"]
    assert schedule["step0_delay_s"] == pytest.approx(0.014, abs=1e-6)
    assert schedule["stream_opened_before_s"] == pytest.approx(-0.014, abs=1e-6)


def test_max_start_delay_sets_how_late_step_0_may_be(bundle, dynamics, tmp_path):
    gate = Gate()
    rig = scheduled_rig(bundle, dynamics, tmp_path, gate=gate)
    open_stream = rig.io.open_stream

    def slow_open():
        open_stream()
        rig.clock.sleep(0.034)

    rig.io.open_stream = slow_open
    safety = DanceSafetyConfig(max_start_delay=0.02)
    result = rig.session.run(DanceOptions(mode="playback", duration=0.5, posture_duration=2.0, safety=safety))
    assert result.outcome == "completed", result.reason
    assert streamed(rig)[0]["time"] == pytest.approx(gate.time + 0.014, abs=1e-6)
    assert run_record(result)["options"]["safety"]["max_start_delay"] == 0.02


@pytest.mark.parametrize(
    ("value", "message"),
    [(math.nan, "is not a number"), (0.0, "must be more than 0 and finite"), (math.inf, "must be more")],
)
def test_start_delay_that_turns_the_refusal_off_is_refused(value, message, bundle, dynamics, tmp_path):
    rig = scheduled_rig(bundle, dynamics, tmp_path, gate=Gate())
    safety = DanceSafetyConfig(max_start_delay=value)
    with pytest.raises(ValueError, match=f"--max-start-delay {message}"):
        rig.session.run(DanceOptions(mode="playback", duration=1.0, posture_duration=2.0, safety=safety))
    assert rig.robot.commands == [] and records(tmp_path) == []


def test_monitor_holds_a_scheduled_run_against_its_start_time(bundle):
    contract = load_dance_contract(bundle)

    def monitor(**thresholds):
        ids = np.arange(len(contract.joint_names))
        return DanceSafetyMonitor(DanceSafetyConfig(**thresholds), contract, ids, None, lambda: 0.0)

    unscheduled = monitor()
    # step 0 is not held against a clock, however late; the clock is the tick of step 1
    assert math.isnan(unscheduled.check_loop(0, 100.4, 0.4))
    assert unscheduled.check_loop(1, 100.5, 0.0) == pytest.approx(0.0)
    assert unscheduled.check_loop(2, 100.53, 0.0) == pytest.approx(0.02)
    assert math.isnan(unscheduled.start_delay)

    scheduled = monitor()
    scheduled.schedule_start(100.0)
    assert scheduled.check_loop(0, 100.004, 0.004) == pytest.approx(0.004)
    assert scheduled.start_delay == pytest.approx(0.004)
    assert scheduled.check_loop(1, 100.03, 0.02) == pytest.approx(0.02)
    assert scheduled.check_loop(7, 100.07, 0.0) == pytest.approx(0.0)
    with pytest.raises(SafetyViolation, match=r"\[loop_delay\] The dance is 150 ms behind its clock"):
        scheduled.check_loop(8, 100.23, 0.0)

    late = monitor(max_start_delay=0.005)
    late.schedule_start(100.0)
    with pytest.raises(SafetyViolation, match=r"\[loop_delay\] The dance would start 6 ms after its start time"):
        late.check_loop(0, 100.006, 0.006)
    assert late.start_delay == pytest.approx(0.006)


# -- every mode asks the gate


def test_dry_run_waits_for_its_start_time_and_sends_nothing(bundle, dynamics, tmp_path):
    gate = Gate(info={"show_id": "rehearsal"})
    rig = scheduled_rig(bundle, dynamics, tmp_path, gate=gate)
    result = rig.session.run(DanceOptions(mode="dry-run", duration=0.5))
    assert result.outcome == "completed", result.reason
    assert len(gate.asked) == 1
    assert rig.robot.commands == [] and rig.robot.streams == []
    assert result.summary["steps"] == 50
    run = steps(result)
    np.testing.assert_allclose(run["schedule_slip"], 0.0, atol=1e-6)
    # 50 steps from the start time, then the half second the record waits for the robot to come to rest
    assert rig.clock.now() == pytest.approx(gate.time + 0.5 + 0.5, abs=1e-6)
    schedule = run_record(result)["schedule"]
    assert schedule == {
        "start_time_s": pytest.approx(gate.time),
        "step0_delay_s": pytest.approx(0.0, abs=1e-6),
        # a dry run sends nothing
        "first_command_delay_s": None,
        "stream_opened_before_s": None,
        "show_id": "rehearsal",
    }


def test_hold_starts_at_its_start_time(bundle, dynamics, tmp_path):
    gate = Gate()
    questions = []
    rig = scheduled_rig(bundle, dynamics, tmp_path, gate=gate, confirm=lambda q: questions.append(q) or True)
    result = rig.session.run(DanceOptions(mode="hold", duration=0.5, posture_duration=2.0))
    assert result.outcome == "completed", result.reason
    # hold asks no start question: the gate alone decides when it starts
    assert len(questions) == 1 and questions[0].startswith("Move torso")
    commands = streamed(rig)
    assert len(commands) == 51
    assert commands[0]["time"] == pytest.approx(gate.time, abs=1e-6)
    assert all(np.allclose(command["mobility_command"], 0.0) for command in commands)


# -- a run without a start time is the run of before


def assert_same_commands(first: list[dict], second: list[dict]) -> None:
    """Both lists hold the same commands at the same fake times: every key and every value of every command."""
    assert len(first) == len(second)
    for a, b in zip(first, second, strict=True):
        assert list(a) == list(b)
        for key in a:
            np.testing.assert_array_equal(a[key], b[key], err_msg=key)


@pytest.mark.parametrize("mode", ["playback", "control"])
def test_gate_that_names_no_time_changes_no_command(mode, bundle, dynamics, tmp_path):
    options = DanceOptions(mode=mode, duration=1.5, posture_duration=2.0)
    # the session as it is made without the start gate and the phase listener
    if mode == "control":
        (tmp_path / "plain").mkdir()
        controlled, _ = policy_bundle(bundle, tmp_path / "plain")
        plain = make_rig(controlled, dynamics, tmp_path / "plain", policy=zero_policy)
    else:
        plain = make_rig(bundle, dynamics, tmp_path / "plain")
    plain_result = plain.session.run(options)
    gate, phases = Gate(lead=None), []
    gated = rig_for(mode, bundle, dynamics, tmp_path / "gated", gate=gate, on_phase=phases.append)
    gated_result = gated.session.run(options)
    assert plain_result.outcome == gated_result.outcome == "completed"
    assert len(gate.asked) == 1 and "waiting" in phases and "countdown" not in phases

    assert len(plain.robot.commands) == 152  # the posture move, 150 steps and the command that stops the base
    assert_same_commands(plain.robot.commands, gated.robot.commands)
    np.testing.assert_array_equal(plain.robot.position, gated.robot.position)
    np.testing.assert_array_equal(plain.robot.base_pose, gated.robot.base_pose)
    assert plain.clock.now() == gated.clock.now()
    # the same steps to the digit, step 0 without a slip as before
    assert (plain_result.log_directory / "steps.csv").read_text() == (
        gated_result.log_directory / "steps.csv"
    ).read_text()
    assert np.isnan(steps(gated_result)["schedule_slip"][0])
    assert plain_result.summary == gated_result.summary
    for result in (plain_result, gated_result):
        record = run_record(result)
        assert list(record) == RECORD_KEYS
        assert record["schedule"] is None


def test_scheduled_start_sends_the_commands_of_an_unscheduled_one(bundle, dynamics, tmp_path):
    # the wait moves the dance in time and nothing else: the fake robot stands still while it waits
    options = DanceOptions(mode="playback", duration=1.5, posture_duration=2.0)
    plain = make_rig(bundle, dynamics, tmp_path / "plain")
    assert plain.session.run(options).outcome == "completed"
    gate = Gate()
    scheduled = scheduled_rig(bundle, dynamics, tmp_path / "scheduled", gate=gate)
    assert scheduled.session.run(options).outcome == "completed"
    first, second = streamed(plain), streamed(scheduled)
    assert len(first) == len(second) == 151
    shift = second[0]["time"] - first[0]["time"]
    assert shift > LEAD - 0.01
    for a, b in zip(first, second, strict=True):
        assert b["time"] - a["time"] == pytest.approx(shift, abs=1e-6)
        for key in ("torso_command", "right_arm_command", "left_arm_command", "head_command"):
            np.testing.assert_allclose(a[key], b[key], atol=1e-9, err_msg=key)
        # the odometry is published every 5 ms and the start time lies elsewhere in that pattern
        np.testing.assert_allclose(a["mobility_command"], b["mobility_command"], atol=2e-3)


# -- the record


def test_schedule_block_of_the_record(bundle, dynamics, tmp_path):
    info = {"show_id": "expo-1", "clock_offset_s": 0.0012, 7: "seven", "start_time_s": -1.0, "step0_delay_s": 9.0}
    info["first_command_delay_s"] = 9.0
    gate = Gate(info=info)
    rig = scheduled_rig(bundle, dynamics, tmp_path, gate=gate)
    result = rig.session.run(DanceOptions(mode="playback", duration=0.5, posture_duration=2.0))
    assert result.outcome == "completed", result.reason
    record = run_record(result)
    assert list(record) == RECORD_KEYS
    # what the run measured first, then the scheduler's notes; a note cannot replace a measurement
    assert list(record["schedule"]) == [
        "start_time_s",
        "step0_delay_s",
        "first_command_delay_s",
        "stream_opened_before_s",
        "show_id",
        "clock_offset_s",
        "7",
    ]
    assert record["schedule"] == {
        "start_time_s": pytest.approx(gate.time),
        "step0_delay_s": pytest.approx(0.0, abs=1e-6),
        "first_command_delay_s": pytest.approx(rig.robot.send_latency, abs=1e-6),
        "stream_opened_before_s": pytest.approx(STREAM_OPEN_LEAD, abs=1e-6),
        "show_id": "expo-1",
        "clock_offset_s": 0.0012,
        "7": "seven",
    }
    assert info["start_time_s"] == -1.0  # the gate's dict is left as it was


def test_waiting_in_the_gate_does_not_use_up_the_state_record(bundle, dynamics, tmp_path):
    # the operator's go comes a minute after the robot is ready; the robot sends 12000 states meanwhile
    gate = Gate(wait=60.0)
    rig = scheduled_rig(bundle, dynamics, tmp_path, gate=gate)
    result = rig.session.run(DanceOptions(mode="playback", duration=1.0, posture_duration=2.0))
    assert result.outcome == "completed", result.reason
    state = np.load(result.log_directory / "state.npz")
    phases = [str(phase) for phase in state["phases"]]
    assert {"posture", "dance", "stop"} <= {phases[i] for i in np.unique(state["phase"])}
    assert int(state["dropped"]) == 0
    # the wait shows as a gap in the arrival times; the countdown after it is recorded
    assert np.diff(state["received"]).max() > 59.0
    assert (state["received"] > gate.time - LEAD).sum() > 200 * (LEAD + 1.0)


def phase_times(result) -> dict[str, np.ndarray]:
    """Arrival times of the states of a run's record, by the phase they were recorded in."""
    state = np.load(result.log_directory / "state.npz")
    phases = [str(phase) for phase in state["phases"]]
    return {name: state["received"][state["phase"] == code] for code, name in enumerate(phases)}


def test_state_record_of_a_scheduled_start_has_the_dance_phase_from_the_start_time(bundle, dynamics, tmp_path):
    options = DanceOptions(mode="playback", duration=1.0, posture_duration=2.0)
    plain = make_rig(bundle, dynamics, tmp_path / "plain")
    plain_result = plain.session.run(options)
    gate = Gate()
    rig = scheduled_rig(bundle, dynamics, tmp_path / "scheduled", gate=gate)
    result = rig.session.run(options)
    assert plain_result.outcome == result.outcome == "completed"
    times, plain_times = phase_times(result), phase_times(plain_result)
    # the dance phase is the dance: from the start time, not from the state the stream opens from 50 ms before it
    # (the fake robot's states arrive 4 and 6 ms apart)
    assert gate.time <= times["dance"].min() <= gate.time + 0.006 + 1e-9
    assert len(times["dance"]) == pytest.approx(200, abs=2)
    assert len(times["dance"]) == pytest.approx(len(plain_times["dance"]), abs=1)
    # the wait from the gate's answer to the start time has a phase of its own, and the posture move keeps its own
    assert gate.asked[0] <= times["countdown"].min() <= gate.asked[0] + 0.006 + 1e-9
    assert gate.time - 0.006 - 1e-9 <= times["countdown"].max() <= gate.time
    assert len(times["countdown"]) == pytest.approx(200 * LEAD, abs=2)
    assert times["posture"].max() <= gate.asked[0]
    assert len(times["posture"]) == pytest.approx(len(plain_times["posture"]), abs=2)
    # a run that starts at once has no countdown
    assert len(plain_times["countdown"]) == 0 and len(plain_times["dance"]) > 0


def test_phase_codes_of_older_state_records_keep_their_meaning():
    # state.npz stores the code of each state's phase and the list of names: a new phase goes to the end
    assert RECORD_PHASES[:4] == ("idle", "posture", "dance", "stop")
    assert RECORD_PHASES[4:] == ("countdown",)


def test_run_that_ends_before_its_start_time_has_no_dance_phase(bundle, dynamics, tmp_path, stop_signal_guard):
    gate = Gate()

    def sleep_with_a_stop(rig):
        def sleep(seconds):
            # the stream is open (20 ms before the start time): the stop comes halfway through the wait that is left
            if rig.robot.streams and not streamed(rig):
                rig.clock.sleep(seconds / 2)
                raise_handled(signal.SIGTERM)
            rig.clock.sleep(seconds)

        return sleep

    phases = []
    rig = scheduled_rig(bundle, dynamics, tmp_path, gate=gate, sleep=sleep_with_a_stop, on_phase=phases.append)
    result = rig.session.run(DanceOptions(mode="playback", duration=1.0, posture_duration=2.0))
    assert result.outcome == "interrupted"
    # the agent was told of the dance before the stream opened; the record has no state of a dance that never began
    assert phases[-2:] == ["dance", "stop"]
    times = phase_times(result)
    assert len(times["dance"]) == 0 and len(times["countdown"]) > 0
    assert gate.time - STREAM_OPEN_LEAD < times["stop"].min() < gate.time
    # the stream was opened, so the shutdown stopped it: one command, the base still
    [stop] = streamed(rig)
    assert np.allclose(stop["mobility_command"], 0.0) and rig.robot.streams[0].cancelled


# -- on_phase


def test_on_phase_is_told_every_phase_in_order(bundle, dynamics, tmp_path):
    events = []
    gate = Gate()

    def idle(robot, sdk):
        robot.manager_state = ControlManagerState.State.Idle  # the bring-up question is asked

    def confirm(question):
        events.append(("question", question.split()[0]))
        return True

    def on_phase(name):
        events.append(("phase", name, gate.clock.now()))

    rig = scheduled_rig(bundle, dynamics, tmp_path, gate=gate, on_phase=on_phase, confirm=confirm, before_open=idle)
    result = rig.session.run(DanceOptions(mode="playback", duration=0.5, posture_duration=2.0, bring_up=True))
    assert result.outcome == "completed", result.reason
    assert [event[1] for event in events if event[0] == "phase"] == PHASES
    # a question's phase comes right before its question
    kinds = [event[:2] for event in events]
    for phase, word in (("bring_up_question", "Power"), ("posture_question", "Move"), ("start_question", "Start")):
        assert kinds[kinds.index(("phase", phase)) + 1] == ("question", word)
    times = {event[1]: event[2] for event in events if event[0] == "phase"}
    assert times["waiting"] == gate.asked[0] == times["countdown"]
    # the dance phase is told once the state the stream opens from is in, before the stream opens
    assert gate.time - 0.05 <= times["dance"] <= gate.time - STREAM_OPEN_LEAD
    assert times["stop"] == pytest.approx(gate.time + 0.5, abs=1e-6)


@pytest.mark.parametrize(
    ("mode", "gate", "confirm", "expected"),
    [
        ("dry-run", Gate, True, ["waiting", "countdown", "dance", "stop"]),
        ("hold", lambda: Gate(lead=None), True, ["posture_question", "posture", "waiting", "dance", "stop"]),
        ("playback", lambda: None, True, ["posture_question", "posture", "start_question", "dance", "stop"]),
        ("playback", Gate, lambda q: not q.startswith("Start"), ["posture_question", "posture", "start_question"]),
        ("playback", lambda: Gate(lead=0.0), True, PHASES[1:5]),
        ("playback", lambda: Gate(error=StartCancelled("no")), True, PHASES[1:5]),
    ],
)
def test_on_phase_follows_the_run(mode, gate, confirm, expected, bundle, dynamics, tmp_path):
    phases = []
    rig = scheduled_rig(bundle, dynamics, tmp_path, gate=gate(), on_phase=phases.append, confirm=confirm)
    rig.session.run(DanceOptions(mode=mode, duration=0.5, posture_duration=2.0))
    # a run that ends before the dance goes from where it got to the stop
    assert phases == (expected if expected[-1] == "stop" else [*expected, "stop"])


def test_raising_on_phase_changes_neither_the_run_nor_its_shutdown(bundle, dynamics, tmp_path):
    phases = []

    def on_phase(name):
        phases.append(name)
        raise RuntimeError(f"the listener broke in {name}")

    gate = Gate()
    rig = scheduled_rig(bundle, dynamics, tmp_path, gate=gate, on_phase=on_phase)
    result = rig.session.run(DanceOptions(mode="playback", duration=0.5, posture_duration=2.0))
    assert result.outcome == "completed", result.reason
    assert phases == PHASES[1:]
    commands = streamed(rig)
    assert len(commands) == 51 and commands[0]["time"] == pytest.approx(gate.time, abs=1e-6)
    assert np.allclose(commands[-1]["mobility_command"], 0.0)
    assert rig.robot.streams[0].cancelled
    assert rig.robot.parameters[CUTOFF_FREQUENCY_PARAMETER] == "3"
    assert result.cleanup_errors == [] and run_record(result)["cleanup_errors"] == []


def test_on_phase_cannot_keep_the_shutdown_from_stopping_the_robot(bundle, dynamics, tmp_path):
    def on_phase(name):
        if name == "stop":
            raise KeyboardInterrupt  # not a signal: those are swallowed once the shutdown began

    rig = scheduled_rig(bundle, dynamics, tmp_path, gate=Gate(), on_phase=on_phase)
    try:
        result = rig.session.run(DanceOptions(mode="playback", duration=0.5, posture_duration=2.0))
    except KeyboardInterrupt:
        pytest.fail("what on_phase raised cut the shutdown short")
    assert result.outcome == "completed", result.reason
    assert np.allclose(streamed(rig)[-1]["mobility_command"], 0.0)
    assert rig.robot.streams[0].cancelled
    assert rig.robot.parameters[CUTOFF_FREQUENCY_PARAMETER] == "3"


# -- stop signals while the run waits


def assert_interrupted_before_the_stream(rig, result, stop_signal_guard) -> None:
    assert result.outcome == "interrupted"
    assert streamed(rig) == [] and rig.robot.streams == []
    assert rig.robot.parameters[CUTOFF_FREQUENCY_PARAMETER] == "3"
    for name in RECORDS:
        assert (result.log_directory / name).is_file(), name
    assert run_record(result)["outcome"]["result"] == "interrupted"
    assert rig.io.recorder is None
    # the run took the signal, and the handler of before is back
    assert stop_signal_guard == []
    signal.raise_signal(signal.SIGTERM)
    assert stop_signal_guard == [signal.SIGTERM]


def test_stop_signal_while_the_gate_waits_ends_the_run(bundle, dynamics, tmp_path, stop_signal_guard):
    def gate():
        raise_handled(signal.SIGTERM)  # the agent stops the child while it waits for the go
        raise AssertionError("the signal did not end the wait")

    rig = scheduled_rig(bundle, dynamics, tmp_path, gate=gate)
    result = rig.session.run(DanceOptions(mode="playback", duration=1.0, posture_duration=2.0))
    assert_interrupted_before_the_stream(rig, result, stop_signal_guard)
    assert run_record(result)["schedule"] is None


def test_stop_signal_during_the_countdown_ends_the_run(bundle, dynamics, tmp_path, stop_signal_guard):
    gate = Gate(lead=5.0)

    def sleep_with_a_stop(rig):
        def sleep(seconds):
            if seconds > 1.0:  # the countdown's long sleep: the stop comes a second into it
                rig.clock.sleep(1.0)
                raise_handled(signal.SIGTERM)
            rig.clock.sleep(seconds)

        return sleep

    rig = scheduled_rig(bundle, dynamics, tmp_path, gate=gate, sleep=sleep_with_a_stop)
    result = rig.session.run(DanceOptions(mode="playback", duration=1.0, posture_duration=2.0))
    assert_interrupted_before_the_stream(rig, result, stop_signal_guard)
    assert rig.clock.now() < gate.time - 3.0
    schedule = run_record(result)["schedule"]
    assert schedule["start_time_s"] == pytest.approx(gate.time) and schedule["step0_delay_s"] is None


def test_stop_signal_inside_on_phase_ends_the_run(bundle, dynamics, tmp_path, stop_signal_guard):
    def on_phase(name):
        if name == "countdown":
            raise_handled(signal.SIGTERM)

    rig = scheduled_rig(bundle, dynamics, tmp_path, gate=Gate(), on_phase=on_phase)
    result = rig.session.run(DanceOptions(mode="playback", duration=1.0, posture_duration=2.0))
    assert_interrupted_before_the_stream(rig, result, stop_signal_guard)


# -- options


def test_audio_with_a_start_gate_is_refused(bundle, dynamics, tmp_path):
    gate = Gate()
    rig = scheduled_rig(bundle, dynamics, tmp_path, gate=gate)
    for mode in ("playback", "dry-run"):
        with pytest.raises(ValueError, match="leave out --audio"):
            rig.session.run(DanceOptions(mode=mode, audio="song.mp3", duration=1.0, posture_duration=2.0))
    assert gate.asked == [] and rig.robot.commands == [] and records(tmp_path) == []
    # without a gate the music is the run's own
    make_rig(bundle, dynamics, tmp_path / "plain").session.check_options(DanceOptions(mode="playback", audio="s.mp3"))


# -- run_dance with an operator


class Operator:
    """What ``run_dance.main`` is given in place of the person at the terminal; keeps what it is told."""

    def __init__(self, clock, lead: float | None = LEAD):
        self.clock, self.lead = clock, lead
        self.questions, self.phases, self.lines, self.results = [], [], [], []

    def confirm(self, question: str) -> bool:
        self.questions.append(question)
        return True

    def start_gate(self) -> ScheduledStart | None:
        return None if self.lead is None else ScheduledStart(self.clock.now() + self.lead, {"show_id": "main"})

    def on_phase(self, name: str) -> None:
        self.phases.append(name)

    def report(self, line: str) -> None:
        self.lines.append(line)

    def on_result(self, result, exit_code: int) -> None:
        self.results.append((result, exit_code))


@pytest.fixture()
def main_rig(bundle, dynamics, tmp_path, monkeypatch):
    """A fake robot for ``run_dance.main(..., sdk=rig.sdk)``, whose connection and session run on its fake clock."""
    rig = make_rig(bundle, dynamics, tmp_path / "rig")

    def io_on_the_fake_clock(sdk, address, contract, **robot):
        return DanceRobotIO(sdk, address, contract, now=rig.clock.now, sleep=rig.clock.sleep, **robot)

    def session_on_the_fake_clock(*args, **kwargs):
        return dance_session.DanceSession(*args, now=rig.clock.now, sleep=rig.clock.sleep, **kwargs)

    monkeypatch.setattr(run_dance, "DanceRobotIO", io_on_the_fake_clock)
    monkeypatch.setattr(run_dance, "DanceSession", session_on_the_fake_clock)
    # the tests read the output with capfd: the loop's hang watch needs a stderr with a file descriptor
    rig.arguments = ["--bundle", str(bundle), "--address", "fake:50051", "--log-dir", str(tmp_path / "runs")]
    rig.runs = tmp_path / "runs"
    return rig


def test_run_dance_with_an_operator_runs_a_scheduled_start(main_rig, capfd):
    operator = Operator(main_rig.clock)
    arguments = [*main_rig.arguments, "--mode", "playback", "--enable-motion", "--duration", "0.5"]
    arguments += ["--posture-duration", "2", "--max-start-delay", "0.02"]
    before = len(streamed(main_rig))
    assert run_dance.main(arguments, sdk=main_rig.sdk, operator=operator) == 0
    assert len(streamed(main_rig)) == before + 51
    [(result, exit_code)] = operator.results
    assert exit_code == 0 and result.outcome == "completed"
    [record] = records(main_rig.runs)
    assert result.log_directory == record
    run = json.loads((record / "run.json").read_text())
    assert run["schedule"]["show_id"] == "main" and run["schedule"]["step0_delay_s"] == pytest.approx(0.0, abs=1e-6)
    assert run["options"]["safety"]["max_start_delay"] == 0.02
    # the operator answered the questions, heard the phases and got every line; nothing went to the terminal
    assert [question.split()[0] for question in operator.questions] == ["Move", "Start"]
    assert operator.phases == PHASES[1:]
    assert operator.lines[0].startswith("bundle: ")
    assert any(line.startswith("completed; record: ") for line in operator.lines)
    assert operator.lines[-1] == str(result.summary)
    assert capfd.readouterr().out == ""


def test_run_dance_refuses_yes_with_an_operator(main_rig, capfd):
    operator = Operator(main_rig.clock)
    requests = len(main_rig.sdk.requests)
    # a dry run and a loopback address keep --yes without an operator; with one it is refused everywhere
    arguments = ["--bundle", "x", "--address", "127.0.0.1:50063", "--yes"]
    assert run_dance.main(arguments, sdk=main_rig.sdk, operator=operator) == 2
    assert operator.results == [(None, 2)]
    assert len(operator.lines) == 1 and operator.lines[0].startswith("error: --yes skips every confirmation")
    assert len(main_rig.sdk.requests) == requests and records(main_rig.runs) == []
    assert capfd.readouterr().out == ""


def test_run_dance_tells_the_operator_of_every_end(main_rig, tmp_path, capfd):
    # a bundle that does not exist: no session, no result
    operator = Operator(main_rig.clock)
    missing = ["--bundle", str(tmp_path / "missing"), "--address", "fake:50051"]
    assert run_dance.main(missing, sdk=main_rig.sdk, operator=operator) == 1
    assert operator.results == [(None, 1)] and operator.lines[0].startswith("error: ")
    # a usage error found by the session's option check: --audio with an operator's start gate
    operator = Operator(main_rig.clock)
    assert run_dance.main([*main_rig.arguments, "--audio", "song.mp3"], sdk=main_rig.sdk, operator=operator) == 2
    assert operator.results == [(None, 2)] and "leave out --audio" in operator.lines[-1]
    # a start that is called off: the record's result and exit code 1
    operator = Operator(main_rig.clock, lead=0.0)
    assert run_dance.main([*main_rig.arguments, "--duration", "0.5"], sdk=main_rig.sdk, operator=operator) == 1
    [(result, exit_code)] = operator.results
    assert exit_code == 1 and result.outcome == "declined" and result.reason == "start time missed"
    assert capfd.readouterr().out == ""


NO_RECORD = {
    "missing_bundle": (["--bundle", "no-such-bundle"], 1, "error: "),
    "motion_not_enabled": (["--mode", "playback"], 2, "error: mode 'playback' sends commands"),
    "yes": (["--yes"], 2, "error: --yes skips every confirmation"),
    "option_check": (["--speed-scale", "3"], 2, "error: --speed-scale must be between 0.05 and 1."),
    "unreachable": (["--duration", "0.5"], 1, "error: Could not connect to the robot at fake:50051."),
    "connection_lost": (["--duration", "0.5"], 1, "error: RuntimeError: the connection dropped"),
    "no_robot_model": (["--mode", "hold", "--enable-motion"], 1, "error: The robot's model could not be loaded"),
}
"""Ways a stage ends without a record, each as (options after the rig's own, exit code, start of the line that says
why)."""


@pytest.mark.parametrize("case", list(NO_RECORD))
def test_run_without_a_record_tells_the_operator_why_in_one_error_line(case, main_rig, monkeypatch, capfd):
    options, exit_code, text = NO_RECORD[case]

    def fail(error):
        def method(self, *args, **kwargs):
            raise error

        return method

    if case == "unreachable":
        monkeypatch.setattr(DanceRobotIO, "connect", fail(RobotError("Could not connect to the robot at fake:50051.")))
    if case == "connection_lost":
        monkeypatch.setattr(DanceRobotIO, "start_state_updates", fail(RuntimeError("the connection dropped")))
    if case == "no_robot_model":
        monkeypatch.setattr(DanceRobotIO, "kinematics", fail(RuntimeError("no model")))
    operator = Operator(main_rig.clock)
    assert run_dance.main([*main_rig.arguments, *options], sdk=main_rig.sdk, operator=operator) == exit_code
    # no result to take the reason from: the operator has it as the one line that starts with "error:"
    assert operator.results == [(None, exit_code)]
    [line] = [line for line in operator.lines if line.startswith("error:")]
    assert line.startswith(text), line
    assert records(main_rig.runs) == []
    assert capfd.readouterr().out == ""


def test_stop_signal_before_the_run_reports_exit_code_130(main_rig, monkeypatch, capfd):
    # how a stop ends a dance process that is still loading or connecting: its handler raises KeyboardInterrupt
    def interrupted(self):
        raise KeyboardInterrupt

    monkeypatch.setattr(DanceRobotIO, "connect", interrupted)
    operator = Operator(main_rig.clock)
    with pytest.raises(KeyboardInterrupt):
        run_dance.main([*main_rig.arguments, "--duration", "0.5"], sdk=main_rig.sdk, operator=operator)
    # the code the process ends with, and no line that could be taken for the reason of an error
    assert operator.results == [(None, 130)]
    assert [line for line in operator.lines if not line.startswith("bundle: ")] == []
    assert records(main_rig.runs) == []


def test_stop_signal_after_the_record_reports_the_record_and_exit_code_130(main_rig, capfd):
    class StoppedAtTheSummary(Operator):
        def report(self, line: str) -> None:
            super().report(line)
            if line.startswith("{"):  # the summary, the stage's last line: the run and its record are done
                raise KeyboardInterrupt

    operator = StoppedAtTheSummary(main_rig.clock)
    with pytest.raises(KeyboardInterrupt):
        run_dance.main([*main_rig.arguments, "--duration", "0.2"], sdk=main_rig.sdk, operator=operator)
    [(result, exit_code)] = operator.results
    assert exit_code == 130 and result.outcome == "completed"
    assert [result.log_directory] == records(main_rig.runs)


def test_error_that_leaves_the_stage_is_told_to_the_operator_before_it_is_raised(main_rig, monkeypatch, capfd):
    def broken(*args, **kwargs):
        raise TypeError("no such robot")

    monkeypatch.setattr(run_dance, "DanceRobotIO", broken)
    operator = Operator(main_rig.clock)
    with pytest.raises(TypeError, match="no such robot"):
        run_dance.main([*main_rig.arguments, "--duration", "0.5"], sdk=main_rig.sdk, operator=operator)
    assert operator.results == [(None, 1)]
    assert operator.lines[-1] == "error: TypeError: no such robot"
    # without an operator the error leaves as before, with nothing printed for it
    with pytest.raises(TypeError, match="no such robot"):
        run_dance.main([*main_rig.arguments, "--duration", "0.5"], sdk=main_rig.sdk)
    assert "error:" not in capfd.readouterr().out


def test_run_dance_operator_without_report_and_with_a_failing_on_result(main_rig, capfd):
    class Quiet:
        confirm = staticmethod(lambda question: True)
        start_gate = staticmethod(lambda: None)
        on_phase = staticmethod(lambda name: None)

        @staticmethod
        def on_result(result, exit_code):
            raise BrokenPipeError("the agent is gone")

    arguments = [*main_rig.arguments, "--duration", "0.2", "--no-state-record"]
    # the lines go to the terminal, and the operator's failure does not replace the exit code
    assert run_dance.main(arguments, sdk=main_rig.sdk, operator=Quiet()) == 0
    out = capfd.readouterr().out
    assert out.startswith("bundle: ") and "completed; record: " in out
    assert "warning: could not hand the result to the operator: BrokenPipeError: the agent is gone" in out


def test_run_dance_without_an_operator_starts_at_once(main_rig, capfd):
    arguments = [*main_rig.arguments, "--duration", "0.2", "--no-state-record"]
    assert run_dance.main([*arguments, "--max-start-delay", "0.03"], sdk=main_rig.sdk) == 0
    [record] = records(main_rig.runs)
    run = json.loads((record / "run.json").read_text())
    assert run["schedule"] is None and run["options"]["safety"]["max_start_delay"] == 0.03
    out = capfd.readouterr().out
    assert out.startswith("bundle: ") and "completed; record: " in out
    assert run_dance.main([*arguments, "--max-start-delay", "inf"], sdk=main_rig.sdk) == 2
    assert "error: --max-start-delay must be more than 0 and finite." in capfd.readouterr().out
    assert run_dance.build_parser().parse_args(arguments).max_start_delay == DanceSafetyConfig().max_start_delay


# -- the question at the terminal


@pytest.mark.parametrize(
    "error", [EOFError(), RuntimeError("input(): lost sys.stdin"), OSError(9, "Bad file descriptor")], ids=repr
)
def test_question_nobody_can_answer_is_a_no(error, monkeypatch):
    def no_input(prompt):
        raise error

    monkeypatch.setattr(builtins, "input", no_input)
    assert run_dance.confirm("Move to the start posture?") is False


def test_question_on_a_closed_stdin_is_a_no(monkeypatch, capsys):
    monkeypatch.setattr(sys, "stdin", None)  # what Python has for a stdin that was closed when it started (`<&-`)
    assert run_dance.confirm("Move to the start posture?") is False


@pytest.mark.parametrize(("typed", "answer"), [("yes\n", True), (" yes \n", True), ("y\n", False), ("", False)])
def test_only_a_yes_is_a_yes_also_from_a_pipe(typed, answer, monkeypatch, capsys):
    monkeypatch.setattr(sys, "stdin", io.StringIO(typed))
    assert run_dance.confirm("Move to the start posture?") is answer
