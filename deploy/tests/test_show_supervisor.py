# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The show agent's state machine: every transition, what it refuses, its deadlines and how it stops a dance process.

Most tests drive the supervisor on one thread with a clock of their own and a dance process played by the test
(:class:`ScriptedChild`), so every deadline is met to the tick. The tests at the end use real threads (commands
from request threads) and a real process on real pipes (:class:`~rby1_reach_runtime.show_supervisor.PipeChild`).
"""

import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from rby1_reach_runtime import show_operator, show_supervisor
from rby1_reach_runtime import show_protocol as protocol
from rby1_reach_runtime.show_conductor import ConductorTiming
from rby1_reach_runtime.show_supervisor import AgentSettings, PipeChild, Reply, Supervisor

DEPLOY_DIR = Path(__file__).resolve().parents[1]
START_QUESTION = "Start the playback of 20.0 s at speed 1? The base stays still."
POSTURE_QUESTION = "Move torso, arms and head to the start posture in 6 s?"
TICK = 0.0625
"""Step of the test clock when time passes [s]: a power of two, so that every sum of steps is exact and a deadline
is met at its step, not one step later."""


class Clock:
    def __init__(self):
        self.time = 1000.0

    def now(self) -> float:
        return self.time


class ScriptedChild:
    """A dance process played by the test: it says what the test makes it say and keeps what it is sent."""

    def __init__(self, pid: int, obeys_sigterm: bool = True, takes_messages: bool = True):
        self.pid = pid
        self.obeys_sigterm, self.takes_messages = obeys_sigterm, takes_messages
        self.events: list[dict] = []
        self.sent: list[dict] = []
        self.exit_code: int | None = None
        self.signals: list[str] = []
        self.closed = False
        self._questions = 0

    # -- what the supervisor calls

    def poll(self) -> int | None:
        return self.exit_code

    def read_events(self) -> list[dict]:
        events, self.events = self.events, []
        return events

    def send(self, message: dict) -> bool:
        if self.takes_messages:
            self.sent.append(message)
        return self.takes_messages

    def terminate(self) -> None:
        self.signals.append("SIGTERM")
        if self.obeys_sigterm and self.exit_code is None:
            self.end(130, outcome="interrupted", reason="interrupted")

    def kill(self) -> None:
        self.signals.append("SIGKILL")
        self.exit_code = -signal.SIGKILL

    def close(self) -> None:
        self.closed = True

    # -- what the test makes it do

    def ask(self, kind: str, text: str = "?") -> int:
        self._questions += 1
        self.events.append({"question": kind, "text": text, "id": self._questions})
        return self._questions

    def phase(self, name: str) -> None:
        self.events.append({"phase": name})

    def report(self, line: str) -> None:
        self.events.append({"report": line})

    def end(self, code: int = 0, **result) -> None:
        """Leave with ``code``; with keywords, after writing them as the result."""
        if result:
            self.events.append({"result": {"exit_code": code, **result}})
        self.exit_code = code


class Rig:
    """A supervisor on the test's clock; the controller's heartbeat is as old as the test last made it."""

    def __init__(self, child_options: dict | None = None, **settings):
        self.clock = Clock()
        self.children: list[ScriptedChild] = []
        self.kinds: list[str] = []
        self.lines: list[str] = []
        self.child_options = child_options or {}
        self.last_heartbeat: float | None = self.clock.time
        self.spawn_error: Exception | None = None
        self.supervisor = Supervisor(
            AgentSettings(name="left", **settings),
            self.spawn,
            now=self.clock.now,
            heartbeat_age=lambda: None if self.last_heartbeat is None else self.clock.time - self.last_heartbeat,
            log=self.lines.append,
        )

    def spawn(self, kind: str) -> ScriptedChild:
        if self.spawn_error is not None:
            raise self.spawn_error
        self.kinds.append(kind)
        self.children.append(ScriptedChild(4000 + len(self.children), **self.child_options))
        return self.children[-1]

    @property
    def child(self) -> ScriptedChild:
        return self.children[-1]

    @property
    def status(self) -> dict:
        return self.supervisor.status()

    @property
    def state(self) -> str:
        return self.status["state"]

    def step(self) -> str:
        self.supervisor.step()
        return self.state

    def wait(self, seconds: float, beat: bool = True) -> str:
        """Let ``seconds`` pass in clock steps; the controller sends its heartbeats meanwhile unless ``beat`` is
        False."""
        for _ in range(round(seconds / TICK)):
            self.clock.time += TICK
            if beat:
                self.last_heartbeat = self.clock.time
            self.supervisor.step()
        return self.state

    def to_ready(self, kind: str = "start") -> "Rig":
        assert self.supervisor.prepare(confirmed=True).ok
        self.child.ask("posture", POSTURE_QUESTION)
        self.step()
        self.child.phase("posture")
        self.child.ask(kind, START_QUESTION)
        assert self.step() == "READY"
        return self

    def to_armed(self, show_id: str = "show-1") -> "Rig":
        self.to_ready()
        assert self.supervisor.arm(show_id).ok
        return self

    def to_countdown(self, lead: float = 10.0) -> "Rig":
        self.to_armed()
        assert self.supervisor.go("show-1", self.clock.time + lead, {}).ok
        assert self.state == "COUNTDOWN"
        return self

    def to_dancing(self) -> "Rig":
        self.to_countdown()
        self.child.phase("countdown")
        self.child.phase("dance")
        assert self.step() == "DANCING"
        return self


def refused(reply: Reply, code: str) -> bool:
    return reply.ok is False and reply.code == code and bool(reply.message)


# -- a check


def test_check_is_a_dance_process_of_its_own_and_returns_to_idle():
    rig = Rig()
    assert rig.state == "IDLE" and rig.status["last_result"] is None
    assert rig.supervisor.check() == Reply(True)
    assert rig.state == "CHECKING" and rig.kinds == ["check"]
    assert rig.status["child"] == {
        "alive": True,
        "pid": 4000,
        "kind": "check",
        "stop_cause": None,
        "stuck": False,
        "cancelling": False,
    }
    rig.child.phase("dance")
    assert rig.step() == "CHECKING" and rig.status["phase"] == "dance"
    rig.child.end(0, outcome="completed", reason="", summary={"steps": 200})
    assert rig.step() == "IDLE"
    result = rig.status["last_result"]
    assert (result["kind"], result["outcome"], result["exit_code"]) == ("check", "completed", 0)
    assert result["summary"] == {"steps": 200} and result["killed"] is False and result["stop_cause"] is None
    assert rig.child.closed and rig.status["child"]["alive"] is False and rig.status["phase"] is None


def test_check_answers_every_question_with_no():
    """A check is a dry run that asks nothing; whatever it asks anyway is not what the operator agreed to."""
    rig = Rig(allow_bring_up=True)
    rig.supervisor.check()
    for kind in ("bring_up", "posture", "start", "go", "other"):
        number = rig.child.ask(kind)
        assert rig.step() == "CHECKING"
        assert rig.child.sent[-1] == {"answer": False, "id": number}


# -- a show, state by state


def test_prepare_needs_the_operators_confirmation():
    rig = Rig()
    for confirmed in (False, None, "yes", 1):
        assert refused(rig.supervisor.prepare(confirmed=confirmed), "not_confirmed")
    assert refused(rig.supervisor.prepare(), "not_confirmed")
    assert rig.state == "IDLE" and rig.children == []
    assert rig.supervisor.prepare(confirmed=True).ok and rig.state == "PREPARING" and rig.kinds == ["show"]


def test_show_runs_through_every_state():
    rig = Rig()
    assert rig.supervisor.prepare(confirmed=True).ok
    assert rig.state == "PREPARING"
    # the posture move is what the Prepare asked for
    rig.child.phase("posture_question")
    posture = rig.child.ask("posture", POSTURE_QUESTION)
    assert rig.step() == "PREPARING"
    assert rig.child.sent == [{"answer": True, "id": posture}] and rig.status["question"] is None
    rig.child.phase("posture")
    rig.child.phase("start_question")
    start = rig.child.ask("start", START_QUESTION)
    assert rig.step() == "READY"
    assert rig.status["question"] == {"kind": "start", "text": START_QUESTION}
    assert rig.status["ready_remaining"] == pytest.approx(protocol.READY_TIMEOUT_DEFAULT)
    assert len(rig.child.sent) == 1
    assert rig.supervisor.arm("show-1").ok
    assert rig.state == "ARMED" and rig.status["show_id"] == "show-1"
    assert rig.status["arm_remaining"] == pytest.approx(protocol.ARM_LIFETIME)
    start_time = rig.clock.time + 10.0
    assert rig.supervisor.go("show-1", start_time, {"offset": 0.002}).ok
    assert rig.state == "COUNTDOWN" and rig.status["start_time"] == start_time
    assert rig.status["question"] is None and rig.status["arm_remaining"] is None
    assert rig.child.sent[-1] == {
        "go": {"time": start_time, "info": {"offset": 0.002, "show_id": "show-1", "agent": "left"}},
        "id": start,
    }
    rig.child.phase("waiting")
    rig.child.phase("countdown")
    assert rig.wait(9.0) == "COUNTDOWN" and rig.status["phase"] == "countdown"
    rig.child.phase("dance")
    assert rig.step() == "DANCING"
    assert rig.wait(20.0) == "DANCING"
    rig.child.phase("stop")
    rig.child.end(0, outcome="completed", reason="", schedule={"start_time_s": start_time, "step0_delay_s": 0.0002})
    assert rig.step() == "DONE"
    result = rig.status["last_result"]
    assert (result["kind"], result["outcome"], result["state_at_end"]) == ("show", "completed", "DANCING")
    assert result["schedule"]["step0_delay_s"] == 0.0002 and result["show_id"] == "show-1"
    assert rig.status["start_time"] is None and rig.status["show_id"] is None
    # DONE keeps the result until the next Prepare or Check leaves it
    assert rig.wait(5.0) == "DONE"
    assert rig.supervisor.prepare(confirmed=True).ok and rig.state == "PREPARING" and len(rig.children) == 2
    assert rig.status["last_result"]["outcome"] == "completed"


def test_run_without_a_start_question_is_ready_when_its_gate_waits():
    """Dry run and hold ask no start question: the dance process waits in its start gate."""
    rig = Rig()
    rig.supervisor.prepare(confirmed=True)
    rig.child.phase("waiting")
    number = rig.child.ask("go", "Waiting for the start time.")
    assert rig.step() == "READY"
    assert rig.status["question"] == {"kind": "go", "text": "Waiting for the start time."}
    rig.supervisor.arm("show-1")
    assert rig.supervisor.go("show-1", rig.clock.time + 5.0, None).ok
    assert rig.child.sent[-1]["id"] == number and rig.child.sent[-1]["go"]["info"]["show_id"] == "show-1"


@pytest.mark.parametrize("allowed", [False, True])
def test_bring_up_is_answered_by_the_flag_given_at_the_robot(allowed):
    rig = Rig(allow_bring_up=allowed)
    rig.supervisor.prepare(confirmed=True)
    number = rig.child.ask("bring_up", "Power on, servo on and enable the control manager?")
    assert rig.step() == "PREPARING"
    assert rig.child.sent == [{"answer": allowed, "id": number}]
    assert any(f"-> {'yes' if allowed else 'no'}" in line for line in rig.lines)


def test_question_nobody_agreed_to_is_answered_no():
    rig = Rig(allow_bring_up=True)
    rig.supervisor.prepare(confirmed=True)
    number = rig.child.ask("other", "Run without the link distance check?")
    rig.step()
    assert rig.child.sent == [{"answer": False, "id": number}] and rig.state == "PREPARING"


@pytest.mark.parametrize("kind", ["bring_up", "posture", "start", "go", "other"])
def test_question_of_a_dance_process_that_was_told_to_stop_is_answered_no(kind):
    """A dance process reads its stop signal between two steps of its start: a question it wrote just before (or
    writes while it ignores the signal) arrives at an agent that already stopped it. No such question may be
    agreed to, and a wait for the start time must not make the stopped robot READY."""
    rig = Rig(child_options={"obeys_sigterm": False}, allow_bring_up=True)
    rig.supervisor.prepare(confirmed=True)
    assert rig.supervisor.stop("operator_stop").ok
    number = rig.child.ask(kind, "?")
    assert rig.step() == "PREPARING" and rig.status["question"] is None
    assert rig.child.sent == [{"answer": False, "id": number}]
    assert any(line == f"question ({kind}): ? -> no" for line in rig.lines)
    # and the robot cannot be armed through it
    assert refused(rig.supervisor.arm("show-1"), "stopping")
    rig.child.end(130, outcome="interrupted", reason="interrupted")
    assert rig.step() == "DONE" and rig.status["last_result"]["state_at_end"] == "PREPARING"


def test_declined_run_ends_in_done_with_its_reason():
    rig = Rig()
    rig.supervisor.prepare(confirmed=True)
    rig.child.ask("bring_up")
    rig.step()
    rig.child.end(1, outcome="declined", reason="bring-up declined")
    assert rig.step() == "DONE"
    assert rig.status["last_result"]["reason"] == "bring-up declined"
    assert rig.status["last_result"]["state_at_end"] == "PREPARING"


def test_dance_process_that_ends_without_a_result_leaves_its_error_lines():
    rig = Rig()
    rig.supervisor.prepare(confirmed=True)
    rig.child.report("bundle: dance (v1.2)")
    rig.child.report("error: The bundle is for hardware version v1.2, the robot at 192.168.30.1:50051 is v1.3")
    rig.child.end(1)
    assert rig.step() == "DONE"
    result = rig.status["last_result"]
    assert result["outcome"] is None and result["exit_code"] == 1
    assert result["errors"] == [
        "error: The bundle is for hardware version v1.2, the robot at 192.168.30.1:50051 is v1.3"
    ]
    assert result["message"] == "The dance process ended without a result (exit code 1)."
    # no result line arrived to say why there is no record: the error line does
    assert result["reason"] == "The bundle is for hardware version v1.2, the robot at 192.168.30.1:50051 is v1.3"
    assert any("dance: bundle: dance (v1.2)" in line for line in rig.status["log"])
    assert any(line.endswith("ended (exit code 1): no record: " + result["reason"]) for line in rig.lines)
    rig.supervisor.check()
    rig.child.exit_code = -signal.SIGSEGV
    assert rig.step() == "IDLE"
    assert rig.status["last_result"]["message"] == "The dance process ended without a result (signal 11)."


def test_error_line_of_a_run_with_a_result_is_its_message():
    rig = Rig()
    rig.supervisor.check()
    rig.child.report("error: --start-time must be at least 0 and less than the motion's 24 s.")
    rig.child.end(2, outcome=None)
    rig.step()
    assert rig.status["last_result"]["message"].startswith("error: --start-time must be")


def test_run_without_a_record_has_the_reason_its_result_gives():
    """runtime/RT-3: the dance process says why it left no record (the runtime's last error line); the agent keeps
    that and falls back on the error lines it read only when the result names no reason."""
    rig = Rig()
    rig.supervisor.prepare(confirmed=True)
    rig.child.report("error: The robot at 192.168.30.1:50051 does not answer.")
    rig.child.end(1, outcome=None, reason="The robot at 192.168.30.1:50051 does not answer.")
    assert rig.step() == "DONE"
    result = rig.status["last_result"]
    assert (result["outcome"], result["reason"]) == (None, "The robot at 192.168.30.1:50051 does not answer.")
    assert result["message"] == "error: The robot at 192.168.30.1:50051 does not answer."
    # a result without a reason: the last of the error lines, also beyond those kept for the result
    rig.supervisor.check()
    for index in range(8):
        rig.child.report(f"error: problem {index}")
    rig.child.report("not an error: the last line")
    rig.child.end(1, outcome=None, reason="")
    assert rig.step() == "IDLE"
    result = rig.status["last_result"]
    assert result["reason"] == "problem 7" and result["errors"] == [f"error: problem {index}" for index in range(5)]
    # the error lines of one dance process are not the reason of the next
    rig.supervisor.check()
    rig.child.end(1, outcome=None, reason="")
    rig.step()
    assert rig.status["last_result"]["reason"] == ""


def test_error_line_is_never_the_reason_of_a_run_with_a_record():
    rig = Rig().to_dancing()
    rig.child.report("error: cleanup: could not restore joint_position_command.cutoff_frequency")
    rig.child.end(0, outcome="completed", reason="")
    assert rig.step() == "DONE"
    assert (rig.status["last_result"]["outcome"], rig.status["last_result"]["reason"]) == ("completed", "")


def test_stop_before_the_run_is_reported_with_exit_code_130_and_a_reason():
    """runtime/RT-3: a Prepare stopped while its process still loads or connects leaves no record; the result used
    to say exit code 1 with no outcome and no reason."""
    rig = Rig(child_options={"obeys_sigterm": False})
    rig.supervisor.prepare(confirmed=True)
    assert rig.supervisor.stop("operator_stop").ok
    rig.child.end(130, outcome=None, reason=show_operator.REASON_INTERRUPTED_NO_RECORD)
    assert rig.step() == "DONE"
    result = rig.status["last_result"]
    assert (result["outcome"], result["exit_code"], result["stop_cause"]) == (None, 130, "operator_stop")
    assert result["reason"] == "interrupted outside the run; no record was written" and "message" not in result
    assert any(
        line.endswith("ended (exit code 130, stopped by operator_stop): no record: " + result["reason"])
        for line in rig.lines
    )


def test_exit_code_of_a_result_is_the_one_the_process_ended_with():
    rig = Rig()
    rig.supervisor.check()
    rig.child.events.append({"result": {"exit_code": 1, "outcome": None, "reason": ""}})
    rig.child.exit_code = 130
    assert rig.step() == "IDLE" and rig.status["last_result"]["exit_code"] == 130


def test_dance_process_that_cannot_be_started_is_refused():
    rig = Rig()
    rig.spawn_error = OSError("no such file")
    reply = rig.supervisor.prepare(confirmed=True)
    assert refused(reply, "dance_process") and "no such file" in reply.message
    assert rig.state == "IDLE" and rig.status["child"]["alive"] is False
    rig.spawn_error = None
    assert rig.supervisor.check().ok


@pytest.mark.parametrize(
    "arrive, state, refusals",
    [
        (lambda rig: None, "IDLE", {"arm": "wrong_state", "go": "wrong_state", "cancel": "wrong_state"}),
        (
            lambda rig: rig.supervisor.check(),
            "CHECKING",
            {"check": "wrong_state", "prepare": "wrong_state", "arm": "wrong_state", "go": "wrong_state"},
        ),
        (
            lambda rig: rig.supervisor.prepare(confirmed=True),
            "PREPARING",
            {
                "check": "wrong_state",
                "prepare": "wrong_state",
                "arm": "wrong_state",
                "go": "wrong_state",
                "cancel": "wrong_state",
            },
        ),
        (Rig.to_ready, "READY", {"check": "wrong_state", "prepare": "wrong_state", "go": "wrong_state"}),
        (Rig.to_armed, "ARMED", {"check": "wrong_state", "prepare": "wrong_state", "arm": "wrong_state"}),
        (
            Rig.to_countdown,
            "COUNTDOWN",
            {
                "check": "wrong_state",
                "prepare": "wrong_state",
                "arm": "wrong_state",
                "go": "wrong_state",
                "cancel": "wrong_state",
            },
        ),
        (
            Rig.to_dancing,
            "DANCING",
            {
                "check": "wrong_state",
                "prepare": "wrong_state",
                "arm": "wrong_state",
                "go": "wrong_state",
                "cancel": "wrong_state",
            },
        ),
    ],
)
def test_commands_that_do_not_fit_the_state_are_refused(arrive, state, refusals):
    arguments = {
        "prepare": {"confirmed": True},
        "arm": {"show_id": "show-1"},
        "go": {"show_id": "show-1", "start_time": 1010.0, "info": {}},
    }
    for command, code in refusals.items():
        rig = Rig()
        arrive(rig)
        assert rig.state == state
        children = len(rig.children)
        sent = list(rig.child.sent) if rig.children else []
        reply = getattr(rig.supervisor, command)(**arguments.get(command, {}))
        assert refused(reply, code), command
        assert rig.state == state and len(rig.children) == children
        assert (list(rig.child.sent) if rig.children else []) == sent
        assert any(f"refused ({code})" in line for line in rig.lines)


# -- arm


@pytest.mark.parametrize("show_id", ["", None, 5, "x" * 129])
def test_arm_names_its_show(show_id):
    rig = Rig().to_ready()
    assert refused(rig.supervisor.arm(show_id), "malformed") and rig.state == "READY"


def test_arm_expires():
    rig = Rig().to_armed()
    assert rig.wait(protocol.ARM_LIFETIME - 2 * TICK) == "ARMED"
    assert rig.status["arm_remaining"] == pytest.approx(2 * TICK)
    assert rig.wait(2 * TICK) == "READY"
    assert rig.status["show_id"] is None and rig.status["arm_remaining"] is None
    # the GO it waited for is refused; the dance process was told nothing and still waits
    assert refused(rig.supervisor.go("show-1", rig.clock.time + 10.0, {}), "wrong_state")
    assert rig.child.sent == [{"answer": True, "id": 1}] and rig.status["question"]["kind"] == "start"
    assert rig.supervisor.arm("show-2").ok and rig.state == "ARMED"


def test_disarm_returns_to_ready_and_is_harmless_elsewhere():
    rig = Rig().to_armed()
    assert rig.supervisor.disarm().ok and rig.state == "READY" and rig.status["show_id"] is None
    assert rig.supervisor.disarm().ok and rig.state == "READY"
    assert Rig().supervisor.disarm().ok
    dancing = Rig().to_dancing()
    assert dancing.supervisor.disarm().ok and dancing.state == "DANCING" and dancing.child.signals == []


# -- GO


@pytest.mark.parametrize(
    "lead, accepted",
    [(2.99, False), (3.0, True), (10.0, True), (20.0, True), (20.01, False), (0.0, False), (-5.0, False)],
)
def test_go_is_accepted_for_a_start_time_inside_the_window_only(lead, accepted):
    rig = Rig().to_armed()
    reply = rig.supervisor.go("show-1", rig.clock.time + lead, {})
    if accepted:
        assert reply.ok and rig.state == "COUNTDOWN" and "go" in rig.child.sent[-1]
    else:
        assert refused(reply, "go_window") and rig.state == "READY"
        assert all("go" not in message for message in rig.child.sent)


@pytest.mark.parametrize("start_time", [float("nan"), float("inf"), None, "1010", True])
def test_go_names_a_start_time(start_time):
    rig = Rig().to_armed()
    assert refused(rig.supervisor.go("show-1", start_time, {}), "malformed")
    assert rig.state == "READY" and all("go" not in message for message in rig.child.sent)


def test_go_with_an_info_that_is_no_object_is_refused():
    rig = Rig().to_armed()
    assert refused(rig.supervisor.go("show-1", rig.clock.time + 10.0, ["offset"]), "malformed")
    assert rig.state == "READY"


def test_go_is_valid_once_per_arm():
    rig = Rig().to_armed()
    start_time = rig.clock.time + 10.0
    assert rig.supervisor.go("show-1", start_time, {}).ok
    # the same GO again, and a GO with another time: the dance process holds the first one
    assert refused(rig.supervisor.go("show-1", start_time, {}), "wrong_state")
    assert refused(rig.supervisor.go("show-1", start_time + 5.0, {}), "wrong_state")
    assert rig.state == "COUNTDOWN" and rig.status["start_time"] == start_time
    assert sum("go" in message for message in rig.child.sent) == 1


def test_refused_go_uses_the_arm_up():
    rig = Rig().to_armed()
    assert refused(rig.supervisor.go("show-1", rig.clock.time + 1.0, {}), "go_window")
    assert rig.state == "READY"
    # a corrected GO does not get through on the old arm
    assert refused(rig.supervisor.go("show-1", rig.clock.time + 10.0, {}), "wrong_state")
    assert rig.supervisor.arm("show-1").ok
    assert rig.supervisor.go("show-1", rig.clock.time + 10.0, {}).ok and rig.state == "COUNTDOWN"


def test_go_for_another_show_is_refused():
    rig = Rig().to_armed("show-1")
    reply = rig.supervisor.go("show-2", rig.clock.time + 10.0, {})
    assert refused(reply, "show_mismatch") and "'show-1'" in reply.message
    assert rig.state == "READY" and all("go" not in message for message in rig.child.sent)


def test_go_the_dance_process_does_not_take_is_refused():
    rig = Rig(child_options={"takes_messages": False}).to_armed()
    assert refused(rig.supervisor.go("show-1", rig.clock.time + 10.0, {}), "dance_process")
    assert rig.state == "READY" and rig.status["start_time"] is None


def test_go_repeated_by_a_heartbeat_starts_a_robot_that_missed_it():
    rig = Rig().to_armed()
    start_time = rig.clock.time + 8.0
    # for another show: nothing
    assert rig.supervisor.rebroadcast("show-9", start_time, {}).ok and rig.state == "ARMED"
    assert rig.supervisor.rebroadcast("show-1", start_time, {"offset": 0.001}).ok
    assert rig.state == "COUNTDOWN" and rig.child.sent[-1]["go"]["time"] == start_time
    # repeated until the start time: the robot has it already
    assert rig.supervisor.rebroadcast("show-1", start_time, {}).ok
    assert rig.supervisor.rebroadcast("show-1", start_time + 3.0, {}).ok
    assert rig.state == "COUNTDOWN" and rig.status["start_time"] == start_time
    assert sum("go" in message for message in rig.child.sent) == 1


def test_repeated_go_does_not_arm_a_robot_and_obeys_the_window():
    ready = Rig().to_ready()
    assert ready.supervisor.rebroadcast("show-1", ready.clock.time + 8.0, {}).ok
    assert ready.state == "READY" and len(ready.child.sent) == 1
    late = Rig().to_armed()
    assert refused(late.supervisor.rebroadcast("show-1", late.clock.time + 1.0, {}), "go_window")
    assert late.state == "READY"


def test_countdown_turns_to_dancing_at_the_start_time_without_the_message():
    """The dance process drops its messages when the pipe is full; the clock tells the same."""
    rig = Rig().to_countdown(lead=5.0)
    assert rig.wait(5.0 - TICK) == "COUNTDOWN"
    assert rig.wait(TICK) == "DANCING"


# -- no GO: the ready timeout and cancel


def test_no_go_within_the_ready_timeout_calls_the_start_off():
    rig = Rig(ready_timeout=30.0).to_ready()
    assert rig.wait(30.0 - TICK) == "READY" and len(rig.child.sent) == 1
    assert rig.wait(TICK) == "READY"
    assert rig.child.sent[-1] == {"cancel": "no GO within 30 s", "id": 2}
    assert rig.status["child"]["cancelling"] is True and rig.status["ready_remaining"] == 0.0
    # the start is off: no arm any more, and the no is sent once
    assert refused(rig.supervisor.arm("show-1"), "stopping")
    assert refused(rig.supervisor.cancel(), "stopping")
    rig.wait(1.0)
    assert len(rig.child.sent) == 2 and rig.child.signals == []
    rig.child.end(1, outcome="declined", reason="playback declined")
    assert rig.step() == "DONE"
    assert rig.status["last_result"]["outcome"] == "declined" and rig.status["last_result"]["stop_cause"] is None


def test_ready_timeout_counts_from_ready_also_while_armed():
    rig = Rig(ready_timeout=30.0).to_ready()
    rig.wait(20.0)
    assert rig.supervisor.arm("show-1").ok
    assert rig.wait(10.0 - TICK) == "ARMED"
    assert rig.wait(TICK) == "READY"
    assert rig.child.sent[-1]["cancel"] == "no GO within 30 s" and rig.status["show_id"] is None
    assert refused(rig.supervisor.go("show-1", rig.clock.time + 10.0, {}), "stopping")


@pytest.mark.parametrize("arrive", [Rig.to_ready, Rig.to_armed])
def test_cancel_answers_the_wait_for_the_start_with_no(arrive):
    rig = arrive(Rig())
    assert rig.supervisor.cancel().ok
    assert rig.state == "READY" and rig.status["child"]["cancelling"] is True
    assert rig.child.sent[-1] == {"cancel": "cancelled by the console", "id": 2}
    assert rig.child.signals == []
    rig.child.end(1, outcome="declined", reason="playback declined")
    assert rig.step() == "DONE"


def test_dance_process_that_ignores_its_cancelled_start_is_stopped():
    rig = Rig().to_ready()
    rig.supervisor.cancel()
    assert rig.wait(show_supervisor.CANCEL_GRACE - TICK) == "READY" and rig.child.signals == []
    rig.wait(TICK)
    assert rig.child.signals == ["SIGTERM"]
    assert rig.step() == "DONE" and rig.status["last_result"]["stop_cause"] == "disarm_timeout"


# -- a controller that falls silent


def test_silent_controller_disarms_an_armed_robot():
    rig = Rig().to_armed()
    assert rig.wait(protocol.PRE_START_SILENCE_LIMIT, beat=False) == "ARMED"
    assert rig.wait(TICK, beat=False) == "READY"
    assert rig.child.signals == [] and len(rig.child.sent) == 1
    assert any("the controller is silent" in line for line in rig.lines)
    # the robot stays prepared: the console can arm again when it is back
    rig.last_heartbeat = rig.clock.time
    assert rig.supervisor.arm("show-1").ok and rig.wait(5.0) == "ARMED"


def test_silent_controller_stops_a_countdown():
    rig = Rig(on_link_loss="continue").to_countdown(lead=10.0)
    assert rig.wait(protocol.PRE_START_SILENCE_LIMIT, beat=False) == "COUNTDOWN"
    assert rig.child.signals == []
    rig.wait(TICK, beat=False)
    assert rig.child.signals == ["SIGTERM"]
    assert rig.step() == "DONE"
    result = rig.status["last_result"]
    assert (result["stop_cause"], result["outcome"], result["state_at_end"]) == (
        "link_loss",
        "interrupted",
        "COUNTDOWN",
    )


def test_silent_controller_stops_a_dance_after_the_link_loss_timeout():
    rig = Rig(link_loss_timeout=3.0).to_dancing()
    assert rig.wait(3.0, beat=False) == "DANCING" and rig.child.signals == []
    rig.wait(TICK, beat=False)
    assert rig.child.signals == ["SIGTERM"]
    assert rig.step() == "DONE" and rig.status["last_result"]["stop_cause"] == "link_loss"
    assert rig.status["last_result"]["state_at_end"] == "DANCING"


def test_heartbeats_keep_a_dance_going():
    rig = Rig(link_loss_timeout=2.0).to_dancing()
    for _ in range(10):
        rig.wait(1.9, beat=False)
        rig.last_heartbeat = rig.clock.time
    assert rig.state == "DANCING" and rig.child.signals == []


def test_dance_goes_on_without_its_controller_when_started_that_way():
    rig = Rig(on_link_loss="continue", link_loss_timeout=2.0).to_dancing()
    assert rig.wait(60.0, beat=False) == "DANCING"
    assert rig.child.signals == []
    # said once, not at every look
    assert sum("the dance continues" in line for line in rig.lines) == 1
    # a stop still stops it
    assert rig.supervisor.stop().ok and rig.child.signals == ["SIGTERM"]


def test_agent_without_a_controller_counts_as_silence():
    armed = Rig().to_armed()
    armed.last_heartbeat = None
    assert armed.step() == "READY"
    dancing = Rig().to_dancing()
    dancing.last_heartbeat = None
    dancing.step()
    assert dancing.child.signals == ["SIGTERM"]
    assert dancing.step() == "DONE" and dancing.status["last_result"]["stop_cause"] == "link_loss"


def preparing(rig: Rig) -> Rig:
    """A Prepare whose dance process is at its posture move."""
    assert rig.supervisor.prepare(confirmed=True).ok
    rig.child.phase("posture_question")
    rig.child.ask("posture", POSTURE_QUESTION)
    rig.step()
    rig.child.phase("posture")
    assert rig.step() == "PREPARING" and rig.child.sent == [{"answer": True, "id": 1}]
    return rig


def test_silent_controller_stops_a_prepare_after_the_link_loss_timeout():
    """agent/SUP-2: a Prepare moves the robot on the console's word (bring-up, posture move); with that console
    gone, the move used to run to its end with nobody at the page able to stop it."""
    rig = preparing(Rig(link_loss_timeout=3.0))
    assert rig.wait(3.0, beat=False) == "PREPARING" and rig.child.signals == []
    rig.wait(TICK, beat=False)
    assert rig.child.signals == ["SIGTERM"]
    assert rig.step() == "DONE"
    result = rig.status["last_result"]
    assert (result["stop_cause"], result["outcome"], result["state_at_end"]) == (
        "link_loss",
        "interrupted",
        "PREPARING",
    )
    assert any("the controller is silent for 3.1 s during the Prepare" in line for line in rig.lines)
    # the robot is free again: the console that comes back prepares anew
    rig.last_heartbeat = rig.clock.time
    assert rig.supervisor.prepare(confirmed=True).ok and rig.state == "PREPARING"


@pytest.mark.parametrize("on_link_loss", ["stop", "continue"])
def test_prepare_is_stopped_whatever_the_dance_does_about_a_silent_controller(on_link_loss):
    """``--on-link-loss`` is about the dance only."""
    rig = preparing(Rig(on_link_loss=on_link_loss))
    assert rig.wait(protocol.LINK_LOSS_TIMEOUT_DEFAULT, beat=False) == "PREPARING" and rig.child.signals == []
    rig.wait(TICK, beat=False)
    assert rig.child.signals == ["SIGTERM"]
    assert rig.step() == "DONE" and rig.status["last_result"]["stop_cause"] == "link_loss"


def test_prepare_is_watched_from_its_first_moment():
    """Also before the dance process has asked anything: while it loads and connects, and during a bring-up."""
    rig = Rig()
    assert rig.supervisor.prepare(confirmed=True).ok
    assert rig.wait(protocol.LINK_LOSS_TIMEOUT_DEFAULT + TICK, beat=False) == "PREPARING"
    assert rig.child.signals == ["SIGTERM"]
    bring_up = Rig(allow_bring_up=True)
    bring_up.supervisor.prepare(confirmed=True)
    bring_up.child.ask("bring_up", "Power on, servo on and enable the control manager?")
    assert bring_up.step() == "PREPARING" and bring_up.child.sent == [{"answer": True, "id": 1}]
    bring_up.wait(protocol.LINK_LOSS_TIMEOUT_DEFAULT + TICK, beat=False)
    assert bring_up.child.signals == ["SIGTERM"]


def test_heartbeats_keep_a_prepare_going():
    rig = preparing(Rig(link_loss_timeout=2.0))
    for _ in range(10):
        rig.wait(1.9, beat=False)
        rig.last_heartbeat = rig.clock.time
    assert rig.state == "PREPARING" and rig.child.signals == []
    rig.child.ask("start", START_QUESTION)
    assert rig.step() == "READY"


def test_prepare_without_a_controller_counts_as_silence():
    rig = preparing(Rig())
    rig.last_heartbeat = None
    rig.step()
    assert rig.child.signals == ["SIGTERM"]
    assert rig.step() == "DONE" and rig.status["last_result"]["stop_cause"] == "link_loss"


def test_silence_stops_a_prepare_once_and_does_not_replace_a_stop_that_was_asked_for():
    rig = preparing(Rig(child_options={"obeys_sigterm": False}))
    rig.wait(protocol.LINK_LOSS_TIMEOUT_DEFAULT + 1.0, beat=False)
    assert rig.child.signals == ["SIGTERM"] and rig.status["child"]["stop_cause"] == "link_loss"
    assert sum("during the Prepare" in line for line in rig.lines) == 1
    stopped = preparing(Rig(child_options={"obeys_sigterm": False}))
    stopped.supervisor.stop("operator_stop")
    stopped.wait(protocol.LINK_LOSS_TIMEOUT_DEFAULT + 1.0, beat=False)
    assert stopped.child.signals == ["SIGTERM"] and stopped.status["child"]["stop_cause"] == "operator_stop"


def test_silence_ends_neither_a_check_nor_the_wait_of_a_ready_robot():
    """A check sends nothing to the robot. A ready robot stands still: its start is called off by the ready
    timeout, and it cannot be started by a console that is silent (an arm is taken back after 1 s)."""
    check = Rig()
    check.supervisor.check()
    assert check.wait(30.0, beat=False) == "CHECKING" and check.child.signals == []
    check.last_heartbeat = None
    assert check.step() == "CHECKING" and check.child.signals == []
    ready = Rig().to_ready()
    assert ready.wait(30.0, beat=False) == "READY" and ready.child.signals == []
    ready.last_heartbeat = None
    assert ready.step() == "READY" and ready.child.signals == [] and len(ready.child.sent) == 1


# -- stop


@pytest.mark.parametrize(
    "arrive, state",
    [
        (lambda rig: rig.supervisor.check(), "CHECKING"),
        (lambda rig: rig.supervisor.prepare(confirmed=True), "PREPARING"),
        (Rig.to_ready, "READY"),
        (Rig.to_armed, "ARMED"),
        (Rig.to_countdown, "COUNTDOWN"),
        (Rig.to_dancing, "DANCING"),
    ],
)
def test_stop_is_sigterm_to_the_dance_process_in_every_state(arrive, state):
    rig = Rig(child_options={"obeys_sigterm": False})
    arrive(rig)
    sent = list(rig.child.sent)
    assert rig.supervisor.stop("operator_stop") == Reply(True)
    assert rig.child.signals == ["SIGTERM"] and rig.child.sent == sent
    assert rig.status["child"]["stop_cause"] == "operator_stop" and rig.state == state
    # a second stop sends nothing more, and nothing else is taken while the process shuts down
    assert rig.supervisor.stop("link_loss").ok and rig.child.signals == ["SIGTERM"]
    assert rig.status["child"]["stop_cause"] == "operator_stop"
    for command, arguments in (("arm", ("show-1",)), ("go", ("show-1", rig.clock.time + 10.0, {})), ("cancel", ())):
        reply = getattr(rig.supervisor, command)(*arguments)
        assert reply.ok is False and reply.code in ("stopping", "wrong_state")
    assert rig.wait(3.0, beat=False) == state and rig.child.signals == ["SIGTERM"]
    rig.child.end(130, outcome="interrupted", reason="interrupted")
    assert rig.step() == ("IDLE" if state == "CHECKING" else "DONE")
    result = rig.status["last_result"]
    assert (result["outcome"], result["stop_cause"], result["state_at_end"]) == ("interrupted", "operator_stop", state)
    assert rig.status["child"]["stop_cause"] is None


def test_stop_without_a_dance_process_does_nothing():
    rig = Rig()
    reply = rig.supervisor.stop()
    assert reply.ok and "No dance process" in reply.message and rig.state == "IDLE"
    done = Rig().to_dancing()
    done.child.end(0, outcome="completed")
    done.step()
    assert done.supervisor.stop().ok and done.child.signals == [] and done.state == "DONE"


def test_dance_process_that_ignores_its_stop_is_reported_and_then_killed():
    rig = Rig(child_options={"obeys_sigterm": False}).to_dancing()
    rig.supervisor.stop("operator_stop")
    assert rig.wait(protocol.STOP_REPORT_AFTER - TICK) == "DANCING"
    assert rig.status["child"]["stuck"] is False
    rig.wait(TICK)
    assert rig.status["child"]["stuck"] is True and rig.child.signals == ["SIGTERM"]
    assert any("still running 8 s after its stop" in line for line in rig.lines)
    rig.wait(protocol.STOP_KILL_AFTER - protocol.STOP_REPORT_AFTER - 2 * TICK)
    assert rig.child.signals == ["SIGTERM"]
    rig.wait(2 * TICK)
    assert rig.child.signals == ["SIGTERM", "SIGKILL"]
    assert rig.step() == "DONE"
    result = rig.status["last_result"]
    assert result["killed"] is True and result["exit_code"] == -signal.SIGKILL and result["outcome"] is None
    assert "parameters were not restored" in result["message"] and "hold times" in result["message"]
    assert rig.status["child"] == {
        "alive": False,
        "pid": None,
        "kind": None,
        "stop_cause": None,
        "stuck": False,
        "cancelling": False,
    }


def test_dance_process_killed_after_it_reported_its_result_is_not_said_to_have_left_the_parameters_changed():
    """agent/SUP-6: the result is handed over after the run's shutdown (stop command, parameters restored, record
    written). A process that hangs on its way out after that can only be ended by the kill, and the message used
    to contradict the result it stood next to."""
    rig = Rig(child_options={"obeys_sigterm": False}).to_dancing()
    rig.child.phase("stop")
    reported = {"exit_code": 0, "outcome": "completed", "reason": "", "parameters_not_restored": []}
    rig.child.events.append({"result": reported})
    assert rig.wait(5.0) == "DANCING"
    rig.supervisor.stop("operator_stop")
    rig.wait(protocol.STOP_KILL_AFTER)
    assert rig.child.signals == ["SIGTERM", "SIGKILL"] and rig.step() == "DONE"
    result = rig.status["last_result"]
    assert (result["outcome"], result["killed"], result["exit_code"]) == ("completed", True, -signal.SIGKILL)
    assert result["parameters_not_restored"] == []
    assert "were not restored" not in result["message"] and "hold times" not in result["message"]
    assert "killed, after its run had ended and reported this result" in result["message"]
    # what the run itself could not restore is still told, by the result
    lost = Rig(child_options={"obeys_sigterm": False}).to_dancing()
    lost.child.events.append({"result": {**reported, "parameters_not_restored": ["cutoff_frequency"]}})
    lost.supervisor.stop("operator_stop")
    lost.wait(protocol.STOP_KILL_AFTER)
    assert lost.step() == "DONE" and lost.status["last_result"]["parameters_not_restored"] == ["cutoff_frequency"]
    assert "parameters_not_restored are those of the run" in lost.status["last_result"]["message"]


def test_shutdown_stops_the_dance_process_and_waits_for_its_end():
    rig = Rig().to_dancing()
    rig.supervisor.shutdown()
    assert rig.child.signals == ["SIGTERM"] and rig.child.closed
    assert rig.state == "DONE" and rig.status["last_result"]["stop_cause"] == "agent_exit"
    # nothing is started any more
    assert refused(rig.supervisor.prepare(confirmed=True), "agent_exit")
    assert refused(rig.supervisor.check(), "agent_exit") and len(rig.children) == 1
    idle = Rig()
    idle.supervisor.shutdown()
    assert idle.state == "IDLE"


def test_abandon_kills_the_dance_process_at_once():
    rig = Rig(child_options={"obeys_sigterm": False}).to_dancing()
    rig.supervisor.abandon()
    assert rig.child.signals == ["SIGKILL"]
    Rig().supervisor.abandon()


# -- the status


def test_status_has_what_the_console_shows():
    config = {"bundle": "dance", "contract_sha256": "ab" * 32, "mode": "playback", "stage_half_size": [2.0, 3.0]}
    rig = Rig(enable_motion=True, on_link_loss="continue", link_loss_timeout=4.0, ready_timeout=120.0, config=config)
    rig.last_heartbeat = rig.clock.time - 0.25
    rig.supervisor.step()
    status = rig.status
    assert list(status) == [
        "name",
        "state",
        "enable_motion",
        "allow_bring_up",
        "on_link_loss",
        "link_loss_timeout",
        "ready_timeout",
        "config",
        "question",
        "phase",
        "show_id",
        "start_time",
        "time",
        "arm_remaining",
        "ready_remaining",
        "heartbeat_age",
        "child",
        "last_result",
        "log",
    ]
    assert (status["name"], status["state"], status["enable_motion"], status["allow_bring_up"]) == (
        "left",
        "IDLE",
        True,
        False,
    )
    assert (status["on_link_loss"], status["link_loss_timeout"], status["ready_timeout"]) == ("continue", 4.0, 120.0)
    assert status["config"] == config and status["heartbeat_age"] == pytest.approx(0.25)
    assert status["time"] == rig.clock.time and status["log"] == []
    rig.to_ready()
    assert len(rig.status["log"]) >= 3 and all(line[2] == ":" for line in rig.status["log"])


def test_log_of_the_status_keeps_the_last_lines_only():
    rig = Rig()
    rig.supervisor.check()
    for index in range(200):
        rig.child.report(f"line {index}")
    rig.step()
    log = rig.status["log"]
    assert len(log) == show_supervisor.LOG_LINES and log[-1].endswith("dance: line 199")
    assert len(rig.lines) == 201


def test_failing_log_does_not_stop_the_supervisor():
    def broken(line):
        raise OSError("the terminal is gone")

    supervisor = Supervisor(AgentSettings(name="left"), lambda kind: ScriptedChild(1), log=broken)
    assert supervisor.check().ok and supervisor.stop().ok
    supervisor.step()
    assert supervisor.status()["state"] == "IDLE"


# -- commands from other threads


class Served:
    """A supervisor that serves on a thread of its own, as the agent's main thread does."""

    def __init__(self, now=time.monotonic, **child_options):
        self.children: list[ScriptedChild] = []
        self.spawned_on: list[int] = []
        self.child_options = child_options
        self._stop = threading.Event()
        self.supervisor = Supervisor(
            AgentSettings(name="left"), self.spawn, now=now, heartbeat_age=lambda: 0.0, log=lambda line: None
        )
        self.thread = threading.Thread(target=self.supervisor.serve, args=(self._stop.is_set,), daemon=True)

    def spawn(self, kind: str) -> ScriptedChild:
        self.spawned_on.append(threading.get_ident())
        self.children.append(ScriptedChild(5000 + len(self.children), **self.child_options))
        return self.children[-1]

    def __enter__(self) -> "Served":
        self.thread.start()
        return self

    def __exit__(self, *exc_info) -> None:
        self._stop.set()
        self.thread.join(5.0)

    def wait_for(self, state: str, timeout: float = 5.0) -> dict:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            status = self.supervisor.status()
            if status["state"] == state:
                return status
            time.sleep(0.005)
        raise AssertionError(f"not {state} within {timeout} s: {self.supervisor.status()}")


def test_command_of_a_request_thread_runs_on_the_serving_thread():
    with Served() as served:
        replies = []
        thread = threading.Thread(target=lambda: replies.append(served.supervisor.submit("prepare", confirmed=True)))
        thread.start()
        thread.join(5.0)
        assert replies == [Reply(True)]
        # the status a request reads right after its command already shows it
        assert served.supervisor.status()["state"] == "PREPARING"
        # the thread that starts the dance process is the one that outlives it, not the request's
        assert served.spawned_on == [served.thread.ident] and served.thread.ident != thread.ident
        served.children[0].ask("start", START_QUESTION)
        served.wait_for("READY")
        assert served.supervisor.submit("arm", show_id="show-1").ok
        assert refused(served.supervisor.submit("arm", show_id="show-1"), "wrong_state")
        assert served.supervisor.submit("go", show_id="show-1", start_time=time.monotonic() + 5.0, info={}).ok
        assert served.supervisor.submit("stop", cause="operator_stop").ok
        status = served.wait_for("DONE")
        assert status["last_result"]["stop_cause"] == "operator_stop"


def test_many_request_threads_get_their_own_replies():
    with Served() as served:
        replies: list[Reply] = []
        threads = [
            threading.Thread(target=lambda: replies.append(served.supervisor.submit("prepare", confirmed=True)))
            for _ in range(16)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(5.0)
        # one Prepare started the dance process; every other one was told that the robot is busy
        assert sorted(reply.ok for reply in replies) == [False] * 15 + [True]
        assert all(reply.code == "wrong_state" for reply in replies if not reply.ok)
        assert len(served.children) == 1


def test_unknown_command_is_refused():
    supervisor = Supervisor(AgentSettings(name="left"), lambda kind: ScriptedChild(1))
    assert refused(supervisor.submit("shutdown"), "malformed")
    assert refused(supervisor.submit("_reset_run"), "malformed")


def test_command_the_main_thread_does_not_take_is_withdrawn():
    """Told that nothing was done, the console must not find the command done later."""
    children = []
    supervisor = Supervisor(AgentSettings(name="left"), lambda kind: children.append(ScriptedChild(1)) or children[-1])
    started = time.monotonic()
    assert refused(supervisor.submit("prepare", timeout=0.1, confirmed=True), "agent_busy")
    assert 0.1 <= time.monotonic() - started < 2.0
    # the main thread comes back: the withdrawn command is not run
    stop = threading.Event()
    thread = threading.Thread(target=supervisor.serve, args=(stop.is_set,), daemon=True)
    thread.start()
    assert supervisor.submit("disarm").ok
    stop.set()
    thread.join(5.0)
    assert children == [] and supervisor.status()["state"] == "IDLE"


def test_stop_reaches_the_dance_process_without_the_main_thread():
    """A stop must not depend on the thread that may be the one that hangs."""
    rig = Rig(child_options={"obeys_sigterm": False}).to_dancing()
    started = time.monotonic()
    reply = rig.supervisor.submit("stop", timeout=0.1, cause="operator_stop")
    assert reply.ok and "directly" in reply.message
    assert time.monotonic() - started < 2.0
    assert rig.child.signals == ["SIGTERM"]
    # back at work, the main thread takes the stop over: its cause and the escalation
    rig.step()
    assert rig.status["child"]["stop_cause"] == "operator_stop"
    rig.wait(protocol.STOP_KILL_AFTER)
    assert rig.child.signals[-1] == "SIGKILL"
    assert rig.step() == "DONE" and rig.status["last_result"]["killed"] is True


def test_stop_waits_for_the_main_thread_half_as_long_as_a_console_waits_for_its_answer():
    """A console waits ``ConductorTiming.stop_timeout`` for the answer to a stop. An agent whose main thread is
    held up must have sent the signal and answered well inside that time: an answer that leaves the agent when
    the console's wait runs out is no answer there, although the stop was carried out."""
    rig = Rig(child_options={"obeys_sigterm": False}).to_dancing()
    console_waits = ConductorTiming().stop_timeout
    assert console_waits >= 2 * show_supervisor.STOP_COMMAND_TIMEOUT
    started = time.monotonic()
    reply = rig.supervisor.submit("stop", cause="operator_stop")
    waited = time.monotonic() - started
    assert reply.ok and "directly" in reply.message and rig.child.signals == ["SIGTERM"]
    # not at once either: the main thread, which knows the state, gets its chance first
    assert show_supervisor.STOP_COMMAND_TIMEOUT <= waited < console_waits - 0.25, waited


def test_main_thread_that_was_only_slow_takes_a_direct_stop_over_and_signals_a_second_time():
    """The main thread a stop did not wait for may be slow, not hung: back at work it stops the process itself,
    which gets the signal twice then. For the supervisor that is one stop (its cause, one time the escalation
    counts from); that the runtime swallows the second signal in every phase of a run is shown with real
    processes in test_show_agent.py."""
    rig = Rig(child_options={"obeys_sigterm": False}).to_dancing()
    assert rig.supervisor.submit("stop", timeout=0.05, cause="link_loss").ok
    assert rig.child.signals == ["SIGTERM"] and rig.status["child"]["stop_cause"] is None
    stopped_at = rig.clock.time
    rig.step()
    assert rig.child.signals == ["SIGTERM", "SIGTERM"] and rig.status["child"]["stop_cause"] == "link_loss"
    assert sum("stop (link_loss): SIGTERM to the dance process" in line for line in rig.lines) == 1
    # one stop from here on: a later one changes neither the cause nor the signals, and no step repeats it
    assert rig.supervisor.stop("operator_stop").ok
    rig.wait(1.0)
    assert rig.child.signals == ["SIGTERM", "SIGTERM"] and rig.status["child"]["stop_cause"] == "link_loss"
    # the escalation counts from the main thread's stop
    rig.wait(protocol.STOP_KILL_AFTER - 1.0 - TICK)
    assert rig.child.signals == ["SIGTERM", "SIGTERM"] and rig.clock.time < stopped_at + protocol.STOP_KILL_AFTER
    rig.wait(TICK)
    assert rig.child.signals == ["SIGTERM", "SIGTERM", "SIGKILL"]
    assert rig.step() == "DONE"
    result = rig.status["last_result"]
    assert (result["stop_cause"], result["state_at_end"], result["killed"]) == ("link_loss", "DANCING", True)


def test_direct_stop_of_a_dance_process_that_obeys_ends_the_run_as_stopped():
    """The usual case behind a slow main thread: the first signal ends the process, the second finds it gone or
    going, and the result names the stop's cause."""
    rig = Rig().to_dancing()
    assert rig.supervisor.submit("stop", timeout=0.05, cause="operator_stop").ok
    assert rig.child.signals == ["SIGTERM"] and rig.child.exit_code == 130
    assert rig.step() == "DONE"
    result = rig.status["last_result"]
    assert (result["outcome"], result["stop_cause"], result["killed"]) == ("interrupted", "operator_stop", False)
    # the main thread sent its own signal before it saw the end: harmless for a process that has ended
    assert rig.child.signals == ["SIGTERM", "SIGTERM"]


def test_direct_stop_says_whether_it_signalled_a_dance_process():
    """Whoever reads the answer to a stop the main thread did not take must not read "sent" when nothing was:
    with no dance process, or one the signal could not be given to, the stop is kept for the main thread, which
    applies it to what it started when it is back."""
    rig = Rig()
    reply = rig.supervisor.submit("stop", timeout=0.05, cause="operator_stop")
    assert reply.ok and "sent directly" not in reply.message
    assert "no signal was sent" in reply.message and "kept" in reply.message
    # the main thread was held up in the start of a Prepare: back at work, it stops what it started
    assert rig.supervisor.prepare(confirmed=True).ok and rig.child.signals == []
    assert rig.step() == "DONE" and rig.child.signals == ["SIGTERM"]
    assert rig.status["last_result"]["stop_cause"] == "operator_stop"
    # kept once: the next run is not stopped by it
    assert rig.supervisor.prepare(confirmed=True).ok
    rig.wait(1.0)
    assert rig.child.signals == [] and rig.state == "PREPARING"

    def no_such_process():
        raise ProcessLookupError("no such process")

    rig.child.terminate = no_such_process
    reply = rig.supervisor.submit("stop", timeout=0.05, cause="operator_stop")
    assert reply.ok and "no signal was sent" in reply.message
    del rig.child.terminate
    reply = rig.supervisor.submit("stop", timeout=0.05, cause="operator_stop")
    assert reply.ok and "sent directly" in reply.message and "kept" not in reply.message
    assert rig.child.signals == ["SIGTERM"]


def test_serving_supervisor_escalates_by_itself(monkeypatch):
    monkeypatch.setattr(show_supervisor, "STOP_REPORT_AFTER", 0.1)
    monkeypatch.setattr(show_supervisor, "STOP_KILL_AFTER", 0.25)
    with Served(obeys_sigterm=False) as served:
        assert served.supervisor.submit("check").ok
        assert served.supervisor.submit("stop").ok
        status = served.wait_for("IDLE")
        assert served.children[0].signals == ["SIGTERM", "SIGKILL"] and status["last_result"]["killed"] is True


# -- a real process on real pipes


ECHO_CHILD = """
import json, os, signal, sys, time
read_fd, write_fd = int(sys.argv[1]), int(sys.argv[2])
if "ignore" in sys.argv:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
def say(message):
    os.write(write_fd, (json.dumps(message) + "\\n").encode())
say({"phase": "posture"})
os.write(write_fd, b'{"question": "start", "text": "Start?", ')
time.sleep(0.05)
os.write(write_fd, b'"id": 7}\\nnot json\\n')
line = b""
while not line.endswith(b"\\n"):
    chunk = os.read(read_fd, 1)
    if not chunk:
        sys.exit(3)
    line += chunk
say({"report": "got " + line.decode().strip()})
if "ignore" in sys.argv:
    time.sleep(60)
say({"result": {"outcome": "completed", "reason": "", "exit_code": 0}})
"""


def spawn_echo(*flags: str) -> PipeChild:
    return PipeChild.spawn(
        lambda read_fd, write_fd: [sys.executable, "-c", ECHO_CHILD, str(read_fd), str(write_fd), *flags]
    )


def collect(child: PipeChild, count: int, timeout: float = 20.0) -> list[dict]:
    events: list[dict] = []
    deadline = time.monotonic() + timeout
    while len(events) < count and time.monotonic() < deadline:
        events += child.read_events()
        time.sleep(0.01)
    return events


def test_pipe_child_passes_messages_both_ways_and_never_waits():
    child = spawn_echo()
    try:
        assert child.poll() is None and child.pid > 0
        started = time.monotonic()
        assert isinstance(child.read_events(), list)
        assert time.monotonic() - started < 0.5
        # a line that arrives in two pieces is one message; a line that is no JSON is dropped
        assert collect(child, 2) == [{"phase": "posture"}, {"question": "start", "text": "Start?", "id": 7}]
        # a message too long to be written in one piece is refused, not cut
        assert child.send({"go": {"time": 1.0, "info": {"note": "x" * 5000}}, "id": 7}) is False
        assert child.send({"go": {"time": 1.0, "info": {}}, "id": 7}) is True
        events = collect(child, 2)
        assert events[0] == {"report": 'got {"go":{"time":1.0,"info":{}},"id":7}'}
        assert events[1] == {"result": {"outcome": "completed", "reason": "", "exit_code": 0}}
        deadline = time.monotonic() + 20.0
        while child.poll() is None and time.monotonic() < deadline:
            time.sleep(0.01)
        assert child.poll() == 0
        # after its end: nothing to read, nothing taken, and signals are harmless
        assert child.read_events() == [] and child.send({"answer": True}) is False
        child.terminate()
        child.kill()
    finally:
        child.kill()
        child.close()
    assert child.read_events() == [] and child.send({"answer": True}) is False
    child.close()


def test_supervisor_kills_a_real_process_that_ignores_sigterm():
    clock = Clock()
    children: list[PipeChild] = []

    def spawn(kind: str) -> PipeChild:
        children.append(spawn_echo("ignore"))
        return children[-1]

    supervisor = Supervisor(AgentSettings(name="left"), spawn, now=clock.now, heartbeat_age=lambda: 0.0)
    try:
        assert supervisor.prepare(confirmed=True).ok
        deadline = time.monotonic() + 20.0
        while supervisor.status()["state"] != "READY" and time.monotonic() < deadline:
            supervisor.step()
            time.sleep(0.01)
        assert supervisor.status()["question"] == {"kind": "start", "text": "Start?"}
        pid = supervisor.status()["child"]["pid"]
        assert supervisor.stop("operator_stop").ok
        # the process got the signal and ignores it
        time.sleep(0.2)
        supervisor.step()
        assert supervisor.status()["child"]["alive"] is True
        clock.time += protocol.STOP_REPORT_AFTER
        supervisor.step()
        assert supervisor.status()["child"]["stuck"] is True and children[0].poll() is None
        clock.time += protocol.STOP_KILL_AFTER - protocol.STOP_REPORT_AFTER
        deadline = time.monotonic() + 20.0
        while supervisor.status()["state"] != "DONE" and time.monotonic() < deadline:
            supervisor.step()
            time.sleep(0.01)
        result = supervisor.status()["last_result"]
        assert result["killed"] is True and result["exit_code"] == -signal.SIGKILL
        assert result["stop_cause"] == "operator_stop"
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
    finally:
        for child in children:
            child.kill()
            child.close()


def test_supervisor_module_needs_the_standard_library_only():
    code = (
        "import sys; sys.path.insert(0, sys.argv[1])\n"
        "before = set(sys.modules)\n"
        "import rby1_reach_runtime.show_supervisor\n"
        "loaded = set(sys.modules) - before\n"
        "ours = sorted(name for name in loaded if name.startswith('rby1_reach_runtime'))\n"
        "foreign = sorted(name for name in loaded if getattr(sys.modules[name], '__file__', None)"
        " and 'site-packages' in sys.modules[name].__file__)\n"
        "print(ours, foreign, 'http.server' in sys.modules)"
    )
    done = subprocess.run([sys.executable, "-c", code, str(DEPLOY_DIR)], capture_output=True, text=True, check=True)
    expected = ["rby1_reach_runtime", "rby1_reach_runtime.show_operator", "rby1_reach_runtime.show_protocol"]
    assert done.stdout.strip() == f"{expected + ['rby1_reach_runtime.show_supervisor']} [] False"


# -- a start command that a stop of its console overtook

CONSOLE = "0123456789abcdef0123456789abcdef"
OTHER_CONSOLE = "fedcba9876543210fedcba9876543210"


def made_at(stops: int, console: str = CONSOLE) -> protocol.StopMark:
    return protocol.StopMark(console, stops)


def test_start_command_made_before_a_followed_stop_of_its_console_is_refused():
    """A link held the Prepare and let the stop pass: the agent answered the stop with no process to end, and
    the Prepare that arrives now must not start one."""
    with Served() as served:
        submit = served.supervisor.submit
        assert submit("stop", cause="operator_stop", mark=made_at(3)).ok
        for name, arguments in (
            ("check", {}),
            ("prepare", {"confirmed": True}),
            ("arm", {"show_id": "show-1"}),
            ("go", {"show_id": "show-1", "start_time": time.monotonic() + 5.0}),
            ("rebroadcast", {"show_id": "show-1", "start_time": time.monotonic() + 5.0}),
        ):
            reply = submit(name, mark=made_at(2), **arguments)
            assert refused(reply, "stopped") and "asked for a stop after" in reply.message, name
        assert served.children == [] and served.supervisor.status()["state"] == "IDLE"
        # the person at the robot PC reads each refusal, but not one line for every heartbeat that repeats a GO
        told = [line.split(" ", 1)[1] for line in served.supervisor.status()["log"] if "refused (stopped)" in line]
        assert told == [f"refused (stopped): {name}: {reply.message}" for name in ("check", "prepare", "arm", "go")]
        # what ends or calls off is never held back
        assert submit("disarm", mark=made_at(0)).ok
        assert refused(submit("cancel", mark=made_at(0)), "wrong_state")
        # the operator's next word: a command made after that stop
        assert submit("prepare", mark=made_at(3), confirmed=True).ok
        assert len(served.children) == 1 and served.supervisor.status()["state"] == "PREPARING"


def test_stop_holds_back_no_command_of_another_console_and_none_without_a_mark():
    with Served() as served:
        submit = served.supervisor.submit
        assert submit("stop", cause="operator_stop", mark=made_at(5)).ok
        assert submit("check", mark=made_at(0, OTHER_CONSOLE)).ok
        served.children[0].end(0, outcome="completed", reason="", summary={})
        served.wait_for("IDLE")
        # a console that counts no stops, and a stop that carries no count
        assert submit("check").ok
        served.children[1].end(0, outcome="completed", reason="", summary={})
        served.wait_for("IDLE")
        assert submit("stop", cause="operator_stop").ok
        assert submit("check", mark=made_at(5)).ok


def test_count_a_start_command_carries_is_not_taken_for_a_stop():
    """Only a stop the agent has followed holds a command back. The count of a start command says how many stops
    its console had asked for, not that this agent was sent them."""
    with Served() as served:
        submit = served.supervisor.submit
        assert submit("check", mark=made_at(5)).ok
        served.children[0].end(0, outcome="completed", reason="", summary={})
        served.wait_for("IDLE")
        assert submit("check", mark=made_at(3)).ok


def test_an_older_stop_that_arrives_late_does_not_lower_the_count():
    with Served() as served:
        submit = served.supervisor.submit
        assert submit("stop", cause="operator_stop", mark=made_at(4)).ok
        assert submit("stop", cause="operator_stop", mark=made_at(2)).ok
        assert refused(submit("check", mark=made_at(3)), "stopped")
        assert served.children == []


def test_stop_that_did_not_wait_for_the_main_thread_holds_back_what_is_queued_behind_it():
    """The main thread is held up: a Prepare of before the stop waits in the queue, the stop is carried out
    from its request thread. Back at work, the main thread must not run that Prepare."""
    rig = Rig()
    replies = []
    waiting = threading.Thread(
        target=lambda: replies.append(rig.supervisor.submit("prepare", timeout=5.0, mark=made_at(0), confirmed=True))
    )
    waiting.start()
    deadline = time.monotonic() + 5.0
    while rig.supervisor._commands.empty() and time.monotonic() < deadline:
        time.sleep(0.005)
    reply = rig.supervisor.submit("stop", timeout=0.05, cause="operator_stop", mark=made_at(1))
    assert reply.ok and "no signal was sent" in reply.message
    rig.supervisor._take_commands(0.0)
    waiting.join(5.0)
    assert len(replies) == 1 and refused(replies[0], "stopped")
    assert rig.children == [] and rig.step() == "IDLE"


def test_count_of_a_stop_is_noted_before_the_stop_is_queued():
    """The main thread may carry out a stop, and the command the link delivers right behind it, before the
    request thread of the stop runs on. A count that is noted only after the stop was queued, or when it was
    answered, comes too late for that command."""
    rig = Rig()
    put = rig.supervisor._commands.put
    replies = []

    def put_and_let_the_main_thread_run(slot) -> None:
        put(slot)
        if slot.name != "stop":
            return
        # the stop is carried out, then the Prepare of before it arrives and has its turn
        rig.supervisor._take_commands(0.0)
        late = threading.Thread(
            target=lambda: replies.append(
                rig.supervisor.submit("prepare", timeout=5.0, mark=made_at(0), confirmed=True)
            )
        )
        late.start()
        deadline = time.monotonic() + 5.0
        while rig.supervisor._commands.empty() and time.monotonic() < deadline:
            time.sleep(0.005)
        rig.supervisor._take_commands(0.0)
        late.join(5.0)

    rig.supervisor._commands.put = put_and_let_the_main_thread_run
    assert rig.supervisor.submit("stop", cause="operator_stop", mark=made_at(1)).ok
    assert len(replies) == 1 and refused(replies[0], "stopped")
    assert rig.children == [] and rig.step() == "IDLE"


def test_console_that_stops_again_is_not_the_first_one_forgotten():
    """Which console is forgotten goes by its last stop, not by its first."""
    clock = Clock()
    with Served(now=clock.now) as served:
        submit = served.supervisor.submit
        consoles = [f"{number:032x}" for number in range(show_supervisor.MAX_STOP_CONSOLES + 1)]
        for console in consoles[:-1]:
            assert submit("stop", cause="operator_stop", mark=made_at(1, console)).ok
        clock.time += show_supervisor.STOP_COUNT_LIFETIME
        # the oldest one stops again, then one console more than the agent remembers
        assert submit("stop", cause="operator_stop", mark=made_at(2, consoles[0])).ok
        assert submit("stop", cause="operator_stop", mark=made_at(1, consoles[-1])).ok
        assert refused(submit("check", mark=made_at(1, consoles[0])), "stopped")
        assert submit("check", mark=made_at(0, consoles[1])).ok


def test_agent_remembers_the_stops_of_a_limited_number_of_consoles():
    clock = Clock()
    with Served(now=clock.now) as served:
        submit = served.supervisor.submit
        consoles = [f"{number:032x}" for number in range(show_supervisor.MAX_STOP_CONSOLES + 1)]
        for console in consoles[:-1]:
            assert submit("stop", cause="operator_stop", mark=made_at(1, console)).ok
        clock.time += show_supervisor.STOP_COUNT_LIFETIME
        assert submit("stop", cause="operator_stop", mark=made_at(1, consoles[-1])).ok
        # the one whose stop is the longest ago is forgotten, every other one is held to its stop
        assert refused(submit("check", mark=made_at(0, consoles[1])), "stopped")
        assert refused(submit("check", mark=made_at(0, consoles[-1])), "stopped")
        assert submit("check", mark=made_at(0, consoles[0])).ok


def test_no_number_of_other_consoles_stops_makes_the_agent_forget_a_stop_of_the_last_minute():
    """A device on the network holds a Prepare back, lets the console's stop pass and sends stops again that it
    recorded of earlier consoles (an agent that was started since takes each of them once more). However many
    they are, the stop count of the console stays for as long as the Prepare could still be taken."""
    assert show_supervisor.STOP_COUNT_LIFETIME >= 10 * protocol.CHALLENGE_LIFETIME
    clock = Clock()
    with Served(now=clock.now) as served:
        submit = served.supervisor.submit
        assert submit("stop", cause="operator_stop", mark=made_at(1)).ok
        recorded = [f"{number:032x}" for number in range(4 * show_supervisor.MAX_STOP_CONSOLES)]
        for console in recorded:
            assert submit("stop", cause="operator_stop", mark=made_at(7, console)).ok
        clock.time += show_supervisor.STOP_COUNT_LIFETIME - 0.5
        assert submit("stop", cause="operator_stop", mark=made_at(7, "f" * 32)).ok
        assert refused(submit("prepare", mark=made_at(0), confirmed=True), "stopped")
        assert served.children == []
        # what is kept beyond the limit goes with the first stop after its minute
        clock.time += 0.5
        assert submit("stop", cause="operator_stop", mark=made_at(8, "f" * 32)).ok
        assert len(served.supervisor._followed_stops._counts) == show_supervisor.MAX_STOP_CONSOLES
        assert submit("check", mark=made_at(0)).ok


def test_console_that_stops_again_is_remembered_for_a_minute_from_that_stop():
    """The console stopped more than a minute ago and stops again while its Prepare is held back: the minute
    counts from this stop, so no number of stops of other consoles sent again makes room for the Prepare."""
    clock = Clock()
    with Served(now=clock.now) as served:
        submit = served.supervisor.submit
        assert submit("stop", cause="operator_stop", mark=made_at(1)).ok
        clock.time += 2 * show_supervisor.STOP_COUNT_LIFETIME
        assert submit("stop", cause="operator_stop", mark=made_at(2)).ok
        for number in range(4 * show_supervisor.MAX_STOP_CONSOLES):
            assert submit("stop", cause="operator_stop", mark=made_at(7, f"{number:032x}")).ok
        assert refused(submit("prepare", mark=made_at(1), confirmed=True), "stopped")
        assert served.children == []
