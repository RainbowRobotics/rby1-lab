# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The dance process's operator on the agent's pipes: questions and their answers, the start time, what is told to
the agent, and that a full pipe, a silent agent or a missing record never hold the dance process up.

The pipes are real ones; the agent's side is played by the test. Waits are bounded by small timeouts of the
operator, not by sleeps of the test.
"""

import contextlib
import fcntl
import json
import os
import select
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from rby1_reach_runtime import show_operator
from rby1_reach_runtime.dance_session import ScheduledStart, StartCancelled
from rby1_reach_runtime.show_operator import PipeOperator, record_details

DEPLOY_DIR = Path(__file__).resolve().parents[1]
SHORT = 0.15
"""Timeout of a wait that is expected to end unanswered [s]."""


class Agent:
    """The agent's end of the two pipes, with an operator on the other end."""

    def __init__(self, **options):
        self.to_child_read, self.to_child_write = os.pipe()
        self.from_child_read, self.from_child_write = os.pipe()
        os.set_blocking(self.from_child_read, False)
        self._buffer = bytearray()
        options.setdefault("ready_timeout", SHORT)
        options.setdefault("answer_timeout", SHORT)
        self.operator = PipeOperator(self.to_child_read, self.from_child_write, **options)

    def send(self, message: dict) -> None:
        os.write(self.to_child_write, show_operator.encode_line(message))

    def events(self, wait: float = 0.0) -> list[dict]:
        """What the operator wrote so far; waits up to ``wait`` [s] for the first byte."""
        select.select([self.from_child_read], [], [], wait)
        while True:
            try:
                chunk = os.read(self.from_child_read, 65536)
            except BlockingIOError:
                break
            if not chunk:
                break
            self._buffer += chunk
        return show_operator.split_lines(self._buffer)

    def answer_next(self, reply_for, count: int = 1) -> threading.Thread:
        """Answer the next ``count`` questions from a thread: ``reply_for(question)`` returns the messages to send."""

        def run():
            answered = 0
            deadline = time.monotonic() + 5.0
            while answered < count and time.monotonic() < deadline:
                for event in self.events(0.05):
                    self.seen.append(event)
                    if show_operator.EVENT_QUESTION in event:
                        for message in reply_for(event):
                            self.send(message)
                        answered += 1

        self.seen: list[dict] = []
        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        return thread

    def close(self) -> None:
        for descriptor in (self.to_child_read, self.to_child_write, self.from_child_read, self.from_child_write):
            with contextlib.suppress(OSError):
                os.close(descriptor)


@pytest.fixture()
def agent():
    made = []

    def make(**options) -> Agent:
        made.append(Agent(**options))
        return made[-1]

    yield make
    for one in made:
        one.close()


def yes(question: dict) -> list[dict]:
    return [{"answer": True, "id": question["id"]}]


def go(start_time=100.0, info=None):
    def reply(question: dict) -> list[dict]:
        return [{"go": {"time": start_time, "info": info or {}}, "id": question["id"]}]

    return reply


# -- questions


@pytest.mark.parametrize(
    "phase, kind", [("bring_up_question", "bring_up"), ("posture_question", "posture"), ("posture", "other")]
)
def test_question_is_passed_on_with_its_kind_and_answered(agent, phase, kind):
    one = agent(answer_timeout=5.0)
    one.operator.on_phase(phase)
    thread = one.answer_next(yes)
    assert one.operator.confirm("Move there?") is True
    thread.join(5.0)
    assert {"phase": phase} in one.seen
    assert {"question": kind, "text": "Move there?", "id": 1} in one.seen


def test_no_and_anything_but_a_plain_yes_is_a_no(agent):
    one = agent(answer_timeout=5.0)
    one.operator.on_phase("posture_question")
    for answer in (False, "yes", 1, None):
        thread = one.answer_next(lambda question, answer=answer: [{"answer": answer, "id": question["id"]}])
        assert one.operator.confirm("Move?") is False
        thread.join(5.0)
    # a start time is not a yes to a posture move
    thread = one.answer_next(go())
    assert one.operator.confirm("Move?") is False
    thread.join(5.0)


def test_question_without_an_answer_in_time_is_a_no(agent):
    one = agent()
    one.operator.on_phase("posture_question")
    started = time.monotonic()
    assert one.operator.confirm("Move?") is False
    assert SHORT <= time.monotonic() - started < SHORT + 2.0


def test_question_is_a_no_when_the_agent_is_gone(agent):
    one = agent(answer_timeout=30.0)
    one.operator.on_phase("posture_question")
    os.close(one.to_child_write)
    one.to_child_write = os.open(os.devnull, os.O_WRONLY)
    started = time.monotonic()
    assert one.operator.confirm("Move?") is False
    assert time.monotonic() - started < 5.0


def test_answer_to_another_question_is_dropped(agent):
    one = agent(answer_timeout=5.0)
    one.operator.on_phase("posture_question")
    # a late yes to an earlier question, garbage, then the no that belongs to this one
    one.send({"answer": True, "id": 0})
    one.send({"answer": True})
    os.write(one.to_child_write, b"not json\n[1, 2]\n")
    one.send({"answer": False, "id": 1})
    assert one.operator.confirm("Move?") is False
    one.operator.on_phase("bring_up_question")
    one.send({"answer": True, "id": 1})
    one.send({"answer": True, "id": 2})
    assert one.operator.confirm("Power on?") is True


def test_answer_that_arrives_in_pieces_is_put_together(agent):
    one = agent(answer_timeout=5.0)
    one.operator.on_phase("posture_question")
    line = show_operator.encode_line({"answer": True, "id": 1})

    def trickle():
        for index in range(len(line)):
            os.write(one.to_child_write, line[index : index + 1])
            time.sleep(0.002)

    threading.Thread(target=trickle, daemon=True).start()
    assert one.operator.confirm("Move?") is True


# -- the start time


def test_start_question_is_answered_by_the_go_and_the_gate_hands_its_time_on(agent):
    one = agent(ready_timeout=5.0)
    one.operator.on_phase("start_question")
    thread = one.answer_next(go(123.5, {"show_id": "expo"}))
    assert one.operator.confirm("Start the playback?") is True
    thread.join(5.0)
    assert {"question": "start", "text": "Start the playback?", "id": 1} in one.seen
    one.operator.on_phase("waiting")
    assert one.operator.start_gate() == ScheduledStart(123.5, {"show_id": "expo"})
    # the gate asked nothing: the time came with the answer
    assert all("question" not in event for event in one.events())


@pytest.mark.parametrize(
    "reply",
    [
        lambda question: [{"cancel": "cancelled by the console", "id": question["id"]}],
        lambda question: [{"answer": False, "id": question["id"]}],
        # a yes without a time: a dance of a show never starts unscheduled
        yes,
        lambda question: [{"go": {"time": "soon"}, "id": question["id"]}],
        lambda question: [{"go": {"time": float("nan")}, "id": question["id"]}],
        lambda question: [{"go": {"time": True}, "id": question["id"]}],
        lambda question: [{"go": 12.0, "id": question["id"]}],
    ],
)
def test_start_question_without_a_start_time_is_a_no(agent, reply):
    one = agent(ready_timeout=5.0)
    one.operator.on_phase("start_question")
    thread = one.answer_next(reply)
    assert one.operator.confirm("Start?") is False
    thread.join(5.0)


def test_start_question_waits_the_ready_timeout_not_the_answer_timeout(agent):
    one = agent(ready_timeout=5.0, answer_timeout=0.01)
    one.operator.on_phase("start_question")

    def late_go(question):
        time.sleep(0.2)
        return go(7.0)(question)

    thread = one.answer_next(late_go)
    assert one.operator.confirm("Start?") is True
    thread.join(5.0)


def test_gate_of_a_run_without_a_start_question_waits_for_the_go(agent):
    one = agent(ready_timeout=5.0)
    one.operator.on_phase("waiting")
    thread = one.answer_next(go(55.0, {"offset": 0.002}))
    assert one.operator.start_gate() == ScheduledStart(55.0, {"offset": 0.002})
    thread.join(5.0)
    assert {"question": "go", "text": "Waiting for the start time.", "id": 1} in one.seen


@pytest.mark.parametrize(
    "messages, reason",
    [
        ([{"cancel": "no GO within 300 s"}], "no GO within 300 s"),
        ([{"cancel": ""}], "start cancelled"),
        ([{"answer": True}], "the agent named no start time"),
        ([{"go": {"time": None}}], "the agent named no start time"),
    ],
)
def test_gate_is_cancelled_by_the_agent(agent, messages, reason):
    one = agent(ready_timeout=5.0)
    thread = one.answer_next(lambda question: [{**message, "id": question["id"]} for message in messages])
    with pytest.raises(StartCancelled, match=reason):
        one.operator.start_gate()
    thread.join(5.0)


def test_gate_is_cancelled_without_a_go_in_time_and_without_an_agent(agent):
    one = agent()
    with pytest.raises(StartCancelled, match=f"no start time within {SHORT:g} s"):
        one.operator.start_gate()
    gone = agent(ready_timeout=30.0)
    os.close(gone.to_child_write)
    gone.to_child_write = os.open(os.devnull, os.O_WRONLY)
    with pytest.raises(StartCancelled, match="the agent is gone"):
        gone.operator.start_gate()


def test_check_starts_at_once(agent):
    one = agent(scheduled=False, ready_timeout=30.0)
    one.operator.on_phase("waiting")
    assert one.operator.start_gate() is None
    assert one.events() == [{"phase": "waiting"}]


# -- what the agent is told


def test_phases_and_lines_reach_the_agent_in_order(agent):
    one = agent()
    assert one.operator.stopping is False
    one.operator.on_phase("posture")
    one.operator.report("bundle: test")
    one.operator.report("completed; 한글 record")
    one.operator.on_phase("stop")
    assert one.operator.stopping is True
    assert one.events() == [
        {"phase": "posture"},
        {"report": "bundle: test"},
        {"report": "completed; 한글 record"},
        {"phase": "stop"},
    ]


def test_long_line_is_cut_to_fit_one_write(agent):
    one = agent()
    one.operator.report("가" * 5000)
    [event] = one.events()
    assert len(event["report"]) == show_operator.MAX_TEXT and event["report"].endswith("...")
    assert len(show_operator.encode_line(event)) <= show_operator.PIPE_BUF


def fill(descriptor: int) -> int:
    """Fill a non-blocking pipe to the last byte; returns the bytes written."""
    written = 0
    for size in (65536, 4096, 1):
        while True:
            try:
                written += os.write(descriptor, b"x" * size)
            except BlockingIOError:
                break
    return written


def test_full_pipe_drops_lines_without_waiting(agent, capfd):
    one = agent()
    filled = fill(one.from_child_write)
    started = time.monotonic()
    for index in range(200):
        one.operator.on_phase("dance")
        one.operator.report(f"line {index}")
    assert time.monotonic() - started < 1.0
    # a line that could not be told is at least printed
    assert "line 199" in capfd.readouterr().err
    assert len(os.read(one.from_child_read, filled + 1)) == filled
    # nothing of the dropped lines got in, and the pipe works again
    one.operator.report("after")
    assert one.events() == [{"report": "after"}]


def read_available(descriptor: int) -> bytes:
    data = bytearray()
    while True:
        try:
            chunk = os.read(descriptor, 65536)
        except BlockingIOError:
            return bytes(data)
        if not chunk:
            return bytes(data)
        data += chunk


@pytest.mark.parametrize("pipe_pages", [None, 2, 1])
def test_line_the_pipe_took_in_part_is_finished_before_the_next(agent, monkeypatch, capfd, pipe_pages):
    """The result is longer than a pipe takes at once, so it reaches the agent in parts, as the agent reads. A
    pipe usually holds 16 pages; the kernel gives a user who holds many pipes smaller ones (two pages, or one:
    ``pipe-user-pages-soft`` in pipe(7)), and then not even the rest of the result fits into the empty pipe.
    Whatever the pipe holds: the parts arrive in order, and nothing else gets between them."""
    monkeypatch.setattr(show_operator, "RESULT_SEND_TIMEOUT", 0.0)
    one = agent()
    page = os.sysconf("SC_PAGESIZE")
    if pipe_pages is not None:
        # only ever smaller than what the kernel gave: that is allowed whatever the user holds
        fcntl.fcntl(one.from_child_write, fcntl.F_SETPIPE_SZ, pipe_pages * page)
    filled = fill(one.from_child_write)
    # room for a part of the result only: a pipe frees its room page by page
    freed = len(os.read(one.from_child_read, page + page // 2))
    summary = {"text": "s" * (5 * page)}
    result = SimpleNamespace(outcome="completed", reason="", summary=summary, log_directory="none", cleanup_errors=[])
    one.operator.on_result(result, 0)
    # the rest of the result is owed: a line told now is dropped whole, never mixed into it
    one.operator.report("dropped")
    assert "dropped" in capfd.readouterr().err
    received = read_available(one.from_child_read)[filled - freed :]
    assert 0 < len(received) < 5 * page and b"\n" not in received
    # every line told from now on brings as much of the rest as the pipe takes, and is itself dropped until the
    # rest is through: the agent reads, and the first line that follows the whole result is the next one it gets
    told = 0
    while received.count(b"\n") < 2:
        assert told < 20, "the rest of the result did not get through"
        one.operator.on_phase("after")
        told += 1
        received += read_available(one.from_child_read)
    lines = received.split(b"\n")
    assert len(lines) == 3 and lines[2] == b""
    assert json.loads(lines[0])["result"]["summary"] == summary
    assert json.loads(lines[1]) == {"phase": "after"}
    # the very next line arrives unless the pipe is too small for the rest of the result, as the small ones are
    pipe_size = fcntl.fcntl(one.from_child_write, fcntl.F_GETPIPE_SZ)
    assert told == 1 or pipe_size < len(received), (told, pipe_size)
    assert pipe_pages is None or told > 1


def test_result_is_dropped_after_a_bounded_wait_when_nobody_reads(agent, monkeypatch):
    monkeypatch.setattr(show_operator, "RESULT_SEND_TIMEOUT", 0.2)
    one = agent()
    fill(one.from_child_write)
    started = time.monotonic()
    one.operator.on_result(None, 1)
    assert 0.2 <= time.monotonic() - started < 2.0


def test_operator_survives_an_agent_that_closed_its_pipes(agent):
    one = agent()
    os.close(one.from_child_read)
    one.from_child_read = os.open(os.devnull, os.O_RDONLY)
    one.operator.on_phase("dance")
    one.operator.report("nobody hears this")
    one.operator.on_result(None, 1)
    one.operator.on_phase("stop")
    assert one.operator.stopping is True


# -- the result


def write_record(directory: Path, schedule=None, states: int = 5) -> Path:
    directory.mkdir(parents=True)
    run = {"mode": "playback", "schedule": schedule, "parameters_not_restored": [], "state_record": {"states": states}}
    (directory / "run.json").write_text(json.dumps(run))
    joints = ("wheel_fr", "torso_0", "right_arm_3", "head_1")
    temperature = np.full((states, len(joints)), 30.0, dtype=np.float32)
    temperature[:, 0] = np.nan
    odometry = np.full((states, 3), np.nan, dtype=np.float32)
    if states:
        temperature[2, 2] = 61.25
        odometry[:3] = [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.25, -0.5, 0.125]]
    battery = np.column_stack([np.linspace(51.5, 50.25, states), np.zeros(states)]).astype(np.float32)
    arrays = {"joint_names": np.array(joints), "temperature": temperature, "odometry": odometry, "battery": battery}
    np.savez(directory / "state.npz", **arrays)
    return directory


def test_result_carries_the_run_and_what_its_record_says(agent, tmp_path):
    schedule = {"start_time_s": 12.5, "step0_delay_s": 0.0004, "stream_opened_before_s": 0.0199, "show_id": "expo"}
    record = write_record(tmp_path / "record", schedule)
    summary = {"steps": 100, "schedule_slip_ms_max": 1.5, "base_error_m": None}
    result = SimpleNamespace(
        outcome="interrupted", reason="interrupted", summary=summary, log_directory=record, cleanup_errors=["x: y"]
    )
    one = agent()
    one.operator.on_result(result, 130)
    [event] = one.events()
    assert event["result"] == {
        "exit_code": 130,
        "outcome": "interrupted",
        "reason": "interrupted",
        "summary": summary,
        "record": str(record),
        "cleanup_errors": ["x: y"],
        "schedule": schedule,
        "mode": "playback",
        "parameters_not_restored": [],
        "state_record": {"states": 5},
        "last_odometry": [0.25, -0.5, 0.125],
        "hottest_joint": {"name": "right_arm_3", "temperature": 61.2},
        "battery_voltage": {"min": 50.25, "max": 51.5},
    }


def test_result_of_a_run_without_a_record(agent):
    one = agent()
    one.operator.on_result(None, 2)
    assert one.events() == [{"result": {"exit_code": 2, "outcome": None, "reason": ""}}]


@pytest.mark.parametrize("exit_code", [1, 2])
def test_run_without_a_record_gets_its_reason_from_the_last_error_line(agent, exit_code):
    """runtime/RT-3: a missing bundle, a robot that does not answer, another hardware version: the runtime says
    why in a line that starts with "error:", and the result had no reason."""
    one = agent()
    one.operator.report("bundle: dance (v1.2)")
    one.operator.report("error: an earlier problem")
    one.operator.report("error:  The bundle is for hardware version v1.2, the robot at 192.168.30.1:50051 is v1.3 ")
    one.operator.report("warning: not the reason")
    one.operator.on_result(None, exit_code)
    assert one.events()[-1] == {
        "result": {
            "exit_code": exit_code,
            "outcome": None,
            "reason": "The bundle is for hardware version v1.2, the robot at 192.168.30.1:50051 is v1.3",
        }
    }


def test_run_stopped_before_it_left_a_record_says_so(agent):
    """A stop signal while the process loads or connects: exit code 130, no record and no error line."""
    one = agent()
    one.operator.report("bundle: dance (v1.2)")
    one.operator.on_result(None, 130)
    assert one.events()[-1] == {
        "result": {"exit_code": 130, "outcome": None, "reason": "interrupted outside the run; no record was written"}
    }
    # an error line of before is not what stopped it
    two = agent()
    two.operator.report("error: something else")
    two.operator.on_result(None, 130)
    assert two.events()[-1]["result"]["reason"] == show_operator.REASON_INTERRUPTED_NO_RECORD


def test_error_line_is_not_the_reason_of_a_run_that_left_a_record(agent, tmp_path):
    record = write_record(tmp_path / "record")
    result = SimpleNamespace(outcome="completed", reason="", summary={}, log_directory=record, cleanup_errors=[])
    one = agent()
    one.operator.report("error: could not play the sound")
    one.operator.on_result(result, 0)
    events = one.events()
    assert events[0] == {"report": "error: could not play the sound"} and events[-1]["result"]["reason"] == ""


def test_reason_of_a_long_error_line_still_fits_the_pipe(agent):
    one = agent()
    one.operator.report("error: " + "x" * 5000)
    one.operator.on_result(None, 1)
    events = one.events()
    assert len(events) == 2 and len(events[1]["result"]["reason"]) <= show_operator.MAX_TEXT
    assert events[1]["result"]["reason"].startswith("xxx") and events[1]["result"]["reason"].endswith("...")


def test_error_text_is_the_line_without_its_first_word():
    assert show_operator.error_text("error: no such bundle") == "no such bundle"
    assert show_operator.error_text("error:no such bundle ") == "no such bundle"
    assert show_operator.error_text("warning: slow") == "warning: slow"


def test_runtime_tells_the_operator_why_a_stage_left_no_record(agent, tmp_path, monkeypatch):
    """The real ``run_dance.main`` with the operator on its pipes: the two ways out without a record."""
    import run_dance

    one = agent()
    arguments = ["--bundle", str(tmp_path / "no_bundle"), "--address", "192.0.2.1:50051"]
    assert run_dance.main(arguments, sdk=SimpleNamespace(), operator=one.operator) == 1
    events = one.events()
    [line] = [event["report"] for event in events if event.get("report", "").startswith("error:")]
    assert events[-1] == {"result": {"exit_code": 1, "outcome": None, "reason": show_operator.error_text(line)}}
    assert "no_bundle" in events[-1]["result"]["reason"]

    def stopped(bundle):
        raise KeyboardInterrupt

    two = agent()
    monkeypatch.setattr(run_dance, "load_dance_contract", stopped)
    with pytest.raises(KeyboardInterrupt):
        run_dance.main(arguments, sdk=SimpleNamespace(), operator=two.operator)
    assert two.events()[-1] == {
        "result": {"exit_code": 130, "outcome": None, "reason": show_operator.REASON_INTERRUPTED_NO_RECORD}
    }


def test_record_without_states_or_values_reports_none(tmp_path):
    record = write_record(tmp_path / "empty", states=0)
    details = record_details(record)
    assert (details["last_odometry"], details["hottest_joint"], details["battery_voltage"]) == (None, None, None)
    (record / "state.npz").unlink()
    details = record_details(record)
    assert "last_odometry" not in details and "record_problems" not in details and details["mode"] == "playback"


def test_damaged_record_does_not_cost_the_result(agent, tmp_path):
    record = write_record(tmp_path / "record")
    (record / "state.npz").write_bytes(b"not a zip file")
    (record / "run.json").write_text("{ cut short")
    result = SimpleNamespace(outcome="completed", reason="", summary={}, log_directory=record, cleanup_errors=[])
    one = agent()
    one.operator.on_result(result, 0)
    [event] = one.events()
    assert event["result"]["outcome"] == "completed"
    problems = event["result"]["record_problems"]
    assert len(problems) == 2 and problems[0].startswith("run.json: ") and problems[1].startswith("state.npz: ")
    missing = record_details(tmp_path / "no such record")
    assert list(missing) == ["record_problems"]


# -- signals and the parent


WAITING_CHILD = """
import os, sys
sys.path.insert(0, {deploy!r})
from rby1_reach_runtime.show_operator import PipeOperator
from rby1_reach_runtime.stop_signals import StopSignals

operator = PipeOperator(int(sys.argv[1]), int(sys.argv[2]), ready_timeout=60.0, answer_timeout=60.0)
with StopSignals() as signals:
    try:
        operator.on_phase(sys.argv[3])
        answer = operator.confirm("Move?") if sys.argv[3] != "waiting" else operator.start_gate()
        print("answered", answer, flush=True)
    except KeyboardInterrupt:
        signals.begin_shutdown()
        print("interrupted", flush=True)
"""


@pytest.mark.parametrize("phase", ["posture_question", "start_question", "waiting"])
def test_stop_signal_ends_a_wait_for_an_answer(phase):
    """The runtime's handler raises KeyboardInterrupt through the blocked read: the run ends as interrupted."""
    to_child_read, to_child_write = os.pipe()
    from_child_read, from_child_write = os.pipe()
    process = subprocess.Popen(
        [sys.executable, "-c", WAITING_CHILD.format(deploy=str(DEPLOY_DIR)), str(to_child_read), str(from_child_write)]
        + [phase],
        pass_fds=(to_child_read, from_child_write),
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        os.close(to_child_read)
        os.close(from_child_write)
        # the question is out: the process waits in its read
        buffer = bytearray()
        deadline = time.monotonic() + 20.0
        while b'"question"' not in buffer and time.monotonic() < deadline:
            select.select([from_child_read], [], [], 0.5)
            buffer += os.read(from_child_read, 65536)
        assert b'"question"' in buffer
        started = time.monotonic()
        process.send_signal(signal.SIGTERM)
        output, _ = process.communicate(timeout=20.0)
        assert output.strip() == "interrupted" and process.returncode == 0
        assert time.monotonic() - started < 10.0
    finally:
        process.kill()
        process.wait()
        os.close(to_child_write)
        os.close(from_child_read)


PARENT = """
import os, subprocess, sys
ready_read, ready_write = os.pipe()
subprocess.Popen(
    [sys.executable, "-c", sys.argv[2], sys.argv[1], str(ready_write)], pass_fds=(int(sys.argv[1]), ready_write)
)
os.close(ready_write)
# the child asked for the signal: end without telling it
os.read(ready_read, 1)
os._exit(0)
"""

ORPHAN = """
import os, sys, time
sys.path.insert(0, {deploy!r})
from rby1_reach_runtime.show_operator import die_with_parent
alive = die_with_parent(os.getppid())
os.write(int(sys.argv[1]), b"1" if alive else b"0")
os.write(int(sys.argv[2]), b"x")
time.sleep(60)
"""


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the parent-death signal is a Linux mechanism")
def test_process_is_ended_when_its_parent_ends():
    read_end, write_end = os.pipe()
    orphan = ORPHAN.format(deploy=str(DEPLOY_DIR))
    parent = subprocess.Popen([sys.executable, "-c", PARENT, str(write_end), orphan], pass_fds=(write_end,))
    os.close(write_end)
    try:
        # the child tells that it asked for the signal while its parent lived
        assert select.select([read_end], [], [], 20.0)[0]
        assert os.read(read_end, 1) == b"1"
        assert parent.wait(20.0) == 0
        # the child held the pipe's other end: the end of the pipe is the end of the child, long before its sleep
        assert select.select([read_end], [], [], 20.0)[0]
        assert os.read(read_end, 1) == b""
    finally:
        parent.kill()
        parent.wait()
        os.close(read_end)


def test_parent_that_is_gone_is_noticed():
    assert show_operator.die_with_parent(os.getppid()) is True
    try:
        assert show_operator.die_with_parent(os.getppid() + 1) is False
    finally:
        # the test runner must not be signalled when the process that started it ends
        if sys.platform.startswith("linux"):
            import ctypes

            ctypes.CDLL(None).prctl(1, 0, 0, 0, 0)


def test_operator_module_needs_the_standard_library_only():
    """The agent's supervisor shares the message names: importing them must not load NumPy or the runtime."""
    code = (
        "import sys; sys.path.insert(0, sys.argv[1])\n"
        "import rby1_reach_runtime.show_operator\n"
        "loaded = [name for name in ('numpy', 'rby1_sdk', 'rby1_reach_runtime.dance_session', 'http.server')"
        " if name in sys.modules]\n"
        "print(loaded)"
    )
    done = subprocess.run([sys.executable, "-c", code, str(DEPLOY_DIR)], capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "[]"
