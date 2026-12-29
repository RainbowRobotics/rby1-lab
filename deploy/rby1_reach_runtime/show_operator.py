# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The dance process's side of a show agent: the operator that ``run_dance.main`` is given, talking over two pipes.

A show agent (``show_agent.py``) starts each dance as a process of its own and stands in for the person at the
terminal: it answers the questions of the run and names the time the dance starts. :class:`PipeOperator` is the
object ``run_dance.main(argv, operator=...)`` takes for that. It talks to the agent in JSON lines:

* to the agent: ``{"phase": name}``, ``{"question": kind, "text": ..., "id": n}``, ``{"report": line}`` and, once,
  ``{"result": {...}}`` (a run that left no record says why in its ``reason``: the runtime's last ``error:`` line,
  or that a stop signal ended the process outside the run);
* from the agent, each naming the question it answers by ``id``: ``{"answer": true}``, ``{"go": {"time": t0,
  "info": {...}}}`` and ``{"cancel": reason}``.

Everything the process waits for is a question with a number, and an answer to another number is dropped, so an
answer that arrives late can never be taken for the answer to a later question. The bring-up and the posture move
are answered with yes or no. The start is answered with a time: the start question of playback and control, or,
in a dry run and in hold, which ask no start question, the start gate itself (question kind ``go``). A plain yes
to a start question counts as no, since a dance of a show never starts without its time.

Nothing is written from the control loop: the runtime calls :meth:`PipeOperator.on_phase` at phase changes only.
Writes never wait: a line that does not fit into the pipe is dropped (the result alone waits a moment), so an
agent that stopped reading cannot hold the dance up. The waits for an answer end at once when a stop signal
arrives, because the runtime's signal handler raises :class:`KeyboardInterrupt` through the blocked read; the
run then ends as ``interrupted`` with its normal shutdown.

:func:`die_with_parent` ties the process to the agent: a dance must not go on after the agent that can stop it
is gone. The pipes and the parent-death signal are Linux (POSIX) mechanisms, as the robot's user PC is.

This module needs the standard library only when it is imported, so the agent's supervisor can share the names of
the messages; the runtime's ``dance_session`` and NumPy are imported where the dance process needs them.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import select
import signal
import sys
import time
from collections.abc import Callable
from pathlib import Path

from .show_protocol import READY_TIMEOUT_DEFAULT

EVENT_PHASE = "phase"
"""Message to the agent: a phase of the run begins; the value is the phase's name."""
EVENT_QUESTION = "question"
"""Message to the agent: the process waits for an answer; the value is the question's kind."""
EVENT_REPORT = "report"
"""Message to the agent: a line the run would print on a terminal."""
EVENT_RESULT = "result"
"""Message to the agent: how the run ended (:meth:`PipeOperator.on_result`)."""
FIELD_TEXT = "text"
"""Key of a question's text."""
FIELD_ID = "id"
"""Key of a question's number, and of the number of the question a message from the agent answers."""
REPLY_ANSWER = "answer"
"""Message from the agent: yes (true) or no to a question."""
REPLY_GO = "go"
"""Message from the agent: the start time, as ``{"time": t0, "info": {...}}``."""
REPLY_CANCEL = "cancel"
"""Message from the agent: the start is called off; the value is the reason."""
GO_TIME = "time"
"""Key of the start time in a ``go`` message [s, ``time.monotonic`` of this machine]."""
GO_INFO = "info"
"""Key of what the scheduler wants kept in the record's ``schedule`` block."""

QUESTION_BRING_UP = "bring_up"
QUESTION_POSTURE = "posture"
QUESTION_START = "start"
QUESTION_GO = "go"
"""The start gate of a run that asks no start question (dry run, hold) waits for the start time."""
QUESTION_OTHER = "other"
"""A question this module does not know; an agent answers it with no."""
START_QUESTIONS = (QUESTION_START, QUESTION_GO)
"""Kinds of question that are answered with a start time: a process that asks one is ready for its GO."""

READY_TIMEOUT_MARGIN = 5.0
"""The process waits this much longer for its start time than the agent lets it [s]: the agent calls the start off
with its reason first, and the process's own limit only ends a wait on an agent that hangs."""
ANSWER_TIMEOUT = 10.0
"""Longest wait for the answer to a bring-up or posture question [s]; an agent answers those at once."""
RESULT_SEND_TIMEOUT = 2.0
"""Longest wait for room in the pipe when the result is written [s]; the run is over by then."""
ERROR_PREFIX = "error:"
"""Start of a report line in which the runtime says why a stage ends without a run (``run_dance.main``)."""
REASON_INTERRUPTED_NO_RECORD = "interrupted outside the run; no record was written"
"""Reason of a result without a record and with exit code 130: a stop signal ended the dance process where the
runtime writes no record and reports no line, which is while it loads the bundle or connects."""
MAX_TEXT = 900
"""Longest text of a question or a report line [characters]; a longer one is cut. Keeps a line below the size up
to which a pipe takes a write whole or not at all."""
EXIT_INTERRUPTED = 130
"""Exit code of a dance process that a stop signal ended, as ``run_dance.main`` reports it to ``on_result``."""
PIPE_BUF = getattr(select, "PIPE_BUF", 512)
"""Size up to which a write to a pipe is atomic [bytes]."""

_QUESTION_KINDS = {
    "bring_up_question": QUESTION_BRING_UP,
    "posture_question": QUESTION_POSTURE,
    "start_question": QUESTION_START,
}
# the runtime announces the phase of a question right before it asks it
_MAX_BUFFER = 1024 * 1024
# a sender that never ends its line is dropped beyond this [bytes]
_PR_SET_PDEATHSIG = 1


def die_with_parent(parent_pid: int) -> bool:
    """Ask the kernel to send this process SIGTERM when its parent ends, and return whether the parent is still
    the process ``parent_pid``.

    The request only covers a parent that ends afterwards, so the caller compares the parent with the one that
    started it and leaves when that one is gone already. The kernel ties the signal to the thread that started this
    process: an agent starts its dance processes from its main thread, which lives as long as the agent. On a
    system other than Linux nothing is requested and only the comparison is made.

    Raises ``OSError`` when Linux refuses the request: a dance that would outlive its agent must not start.
    """
    if sys.platform.startswith("linux"):
        import ctypes

        libc = ctypes.CDLL(None, use_errno=True)
        if libc.prctl(_PR_SET_PDEATHSIG, int(signal.SIGTERM), 0, 0, 0) != 0:
            error = ctypes.get_errno()
            raise OSError(error, f"prctl(PR_SET_PDEATHSIG) failed: {os.strerror(error)}")
    return os.getppid() == parent_pid


def error_text(line: str) -> str:
    """What an ``error:`` report line says, without that word: the reason of a run that left no record."""
    text = str(line)
    return text[len(ERROR_PREFIX) :].strip() if text.startswith(ERROR_PREFIX) else text.strip()


def encode_line(message: dict) -> bytes:
    """A message as one line of the pipe (compact JSON, UTF-8); values JSON does not know are written as text."""
    return (json.dumps(message, separators=(",", ":"), ensure_ascii=False, default=str) + "\n").encode("utf-8")


def split_lines(buffer: bytearray) -> list[dict]:
    """Take the complete lines out of ``buffer`` and return those that are JSON objects; the rest of an unfinished
    line stays in the buffer. A line that is no JSON object is dropped: the other side may have been cut off."""
    messages = []
    while (end := buffer.find(b"\n")) >= 0:
        line = bytes(buffer[:end])
        del buffer[: end + 1]
        try:
            message = json.loads(line)
        except ValueError:
            continue
        if isinstance(message, dict):
            messages.append(message)
    if len(buffer) > _MAX_BUFFER:
        buffer.clear()
    return messages


class PipeOperator:
    """Stands in for the person at the terminal of ``run_dance.py``, on two pipes to a show agent.

    .. code-block:: python

        operator = PipeOperator(read_fd, write_fd, ready_timeout=300.0)
        exit_code = run_dance.main(dance_arguments, operator=operator)

    Args:
        read_fd: File descriptor of the pipe from the agent.
        write_fd: File descriptor of the pipe to the agent; it is switched to non-blocking.
        scheduled: Whether the dance waits for a start time. False for a check: a dry run that starts at once.
        ready_timeout: Longest wait for the start time [s]; the start is called off then.
        answer_timeout: Longest wait for the answer to any other question [s]; no answer is a no.
        now: Clock of the waits [s].

    Every method runs on the main thread of the dance process. :attr:`stopping` turns true when the runtime
    announces its shutdown; the process then lets nothing interrupt what is left (stop the robot, write the
    record, report the result).
    """

    def __init__(
        self,
        read_fd: int,
        write_fd: int,
        *,
        scheduled: bool = True,
        ready_timeout: float = READY_TIMEOUT_DEFAULT,
        answer_timeout: float = ANSWER_TIMEOUT,
        now: Callable[[], float] = time.monotonic,
    ):
        self._read_fd = read_fd
        self._write_fd: int | None = write_fd
        os.set_blocking(write_fd, False)
        self._scheduled = scheduled
        self._ready_timeout = ready_timeout
        self._answer_timeout = answer_timeout
        self._now = now
        self._buffer = bytearray()
        self._inbox: list[dict] = []
        self._eof = False
        self._pending = b""
        # the rest of a line the pipe took only in part; it goes out before any other line
        self._question_id = 0
        self._phase: str | None = None
        self._start = None
        # the start time a start question was answered with, until the start gate hands it to the run
        self._last_error: str | None = None
        # the last "error:" line of the run: why it left no record, if it leaves none
        self.stopping = False
        """Whether the run announced its shutdown (phase ``stop``)."""

    # -- what run_dance.main and the session call

    def confirm(self, question: str) -> bool:
        """Pass a question of the run to the agent and wait for its answer; no answer in time is a no.

        The kind of the question is taken from the phase the runtime announced right before it. A start question
        is answered with the start time, which :meth:`start_gate` then returns.
        """
        kind = _QUESTION_KINDS.get(self._phase or "", QUESTION_OTHER)
        if kind == QUESTION_START:
            reply = self._ask(kind, question, self._ready_timeout)
            self._start = self._scheduled_start(reply)
            return self._start is not None
        reply = self._ask(kind, question, self._answer_timeout)
        return reply is not None and reply.get(REPLY_ANSWER) is True

    def start_gate(self):
        """The start time of the run (a ``ScheduledStart``), or None for a check, which starts at once.

        Returns the time a start question was answered with; a run without that question waits here for it.
        Raises ``StartCancelled`` when the agent calls the start off or names no time before the ready timeout.
        """
        from .dance_session import StartCancelled

        if not self._scheduled:
            return None
        if self._start is not None:
            start, self._start = self._start, None
            return start
        reply = self._ask(QUESTION_GO, "Waiting for the start time.", self._ready_timeout)
        if reply is None:
            raise StartCancelled(
                "the agent is gone" if self._eof else f"no start time within {self._ready_timeout:g} s"
            )
        if REPLY_CANCEL in reply:
            raise StartCancelled(str(reply[REPLY_CANCEL] or "start cancelled"))
        start = self._scheduled_start(reply)
        if start is None:
            raise StartCancelled("the agent named no start time")
        return start

    def on_phase(self, name: str) -> None:
        """Tell the agent that a phase of the run begins. Never waits and never raises."""
        self._phase = name
        if name == "stop":
            self.stopping = True
        self._send({EVENT_PHASE: name})

    def report(self, line: str) -> None:
        """Pass a line of the run to the agent, which shows it; without the agent it goes to stderr."""
        text = str(line)
        if text.startswith(ERROR_PREFIX):
            self._last_error = _cut(text)
        if not self._send({EVENT_REPORT: _cut(text)}):
            with contextlib.suppress(OSError, ValueError):
                print(text, file=sys.stderr)

    def on_result(self, result, exit_code: int) -> None:
        """Tell the agent how the run ended: outcome, reason, summary, record directory, and from the record the
        ``schedule`` block, the last odometry, the hottest joint and the battery voltage range
        (:func:`record_details`).

        ``result`` is None when the run left no record. Its reason is then what ``run_dance.main`` guarantees for
        that case: with exit code 130 a stop signal ended the process outside the run
        (:data:`REASON_INTERRUPTED_NO_RECORD`; nothing was reported for it), with any other code the last line
        given to :meth:`report` that starts with ``error:`` (a usage error, no connection, another hardware
        version). An error line is never the reason of a run that has a record.
        """
        message: dict = {"exit_code": int(exit_code), "outcome": None, "reason": ""}
        if result is None:
            if int(exit_code) == EXIT_INTERRUPTED:
                message["reason"] = REASON_INTERRUPTED_NO_RECORD
            elif self._last_error is not None:
                message["reason"] = error_text(self._last_error)
        else:
            message.update(
                outcome=result.outcome,
                reason=result.reason,
                summary=result.summary,
                record=str(result.log_directory),
                cleanup_errors=list(result.cleanup_errors),
            )
            message.update(record_details(Path(result.log_directory)))
        self._send({EVENT_RESULT: message}, wait=RESULT_SEND_TIMEOUT)

    # -- the pipes

    def _ask(self, kind: str, text: str, timeout: float) -> dict | None:
        """Send a question and return the agent's message for it, or None when none came within ``timeout`` [s]
        or the agent closed the pipe."""
        self._question_id += 1
        self._send({EVENT_QUESTION: kind, FIELD_TEXT: _cut(text), FIELD_ID: self._question_id})
        deadline = self._now() + timeout
        while (message := self._next_message(deadline)) is not None:
            if message.get(FIELD_ID) == self._question_id:
                return message
        return None

    def _next_message(self, deadline: float) -> dict | None:
        """The next message from the agent; None at ``deadline`` or when the agent closed the pipe.

        The wait is a ``select`` on the pipe: a stop signal's handler raises through it, which is how a run
        that waits for an answer is stopped.
        """
        while not self._inbox:
            if self._eof:
                return None
            remaining = deadline - self._now()
            if remaining <= 0.0:
                return None
            readable, _, _ = select.select([self._read_fd], [], [], remaining)
            if not readable:
                continue
            chunk = os.read(self._read_fd, 65536)
            if not chunk:
                self._eof = True
                continue
            self._buffer += chunk
            self._inbox = split_lines(self._buffer)
        return self._inbox.pop(0)

    def _scheduled_start(self, reply: dict | None):
        """The ``ScheduledStart`` of a ``go`` message, or None for any other message and for a time that is none."""
        from .dance_session import ScheduledStart

        go = reply.get(REPLY_GO) if reply is not None else None
        if not isinstance(go, dict):
            return None
        start_time, info = go.get(GO_TIME), go.get(GO_INFO)
        if isinstance(start_time, bool) or not isinstance(start_time, (int, float)) or not math.isfinite(start_time):
            return None
        return ScheduledStart(float(start_time), dict(info) if isinstance(info, dict) else {})

    def _send(self, message: dict, wait: float = 0.0) -> bool:
        """Write one message; returns False when it was dropped (a full pipe, no agent, a value JSON refuses)."""
        try:
            data = encode_line(message)
        except (TypeError, ValueError):
            return False
        return self._write(data, wait)

    def _write(self, data: bytes, wait: float) -> bool:
        """Write a line without blocking: all of it, or none of it when the pipe is full.

        A pipe takes a line of up to :data:`PIPE_BUF` bytes whole or not at all. Of a longer line (the result) it
        may take a part; the rest is kept and written before any later line, so the lines never mix. ``wait`` is
        how long to wait for room [s]: 0 drops the line at once.
        """
        if self._write_fd is None:
            return False
        deadline = self._now() + wait
        accepted = False
        while True:
            if self._pending:
                chunk = self._pending
            elif not accepted:
                chunk = data
            else:
                return True
            try:
                written = os.write(self._write_fd, chunk)
            except BlockingIOError:
                written = 0
            except OSError:
                # the agent closed its end: nothing can be told any more
                self._write_fd = None
                return False
            if not self._pending and written:
                accepted = True
            if self._pending or written:
                self._pending = chunk[written:]
            if written == len(chunk):
                continue
            remaining = deadline - self._now()
            if remaining <= 0.0:
                return accepted
            select.select([], [self._write_fd], [], remaining)


def _cut(text: str) -> str:
    return text if len(text) <= MAX_TEXT else text[: MAX_TEXT - 3] + "..."


def record_details(directory: Path) -> dict:
    """What a run's record adds to its result: the ``schedule`` block and ``parameters_not_restored`` of
    ``run.json``, and from the state record ``state.npz``, when the run kept one, the last odometry, the hottest
    joint and the range of the battery voltage.

    Read after the run, once. A file that is missing or cannot be read leaves its entries out and is named under
    ``record_problems``: the result must reach the agent whatever the record looks like.
    """
    details: dict = {}
    problems: list[str] = []
    try:
        run = json.loads((directory / "run.json").read_text())
        details["schedule"] = run.get("schedule")
        details["mode"] = run.get("mode")
        details["parameters_not_restored"] = run.get("parameters_not_restored")
        details["state_record"] = run.get("state_record")
    except (OSError, ValueError, AttributeError) as error:
        problems.append(f"run.json: {type(error).__name__}: {error}")
    state_file = directory / "state.npz"
    if state_file.is_file():
        try:
            details.update(_state_record_details(state_file))
        except Exception as error:  # noqa: BLE001 - whatever a damaged record raises must not cost the result
            problems.append(f"state.npz: {type(error).__name__}: {error}")
    if problems:
        details["record_problems"] = problems
    return details


def _state_record_details(state_file: Path) -> dict:
    """Last odometry [m, m, rad], hottest joint [deg C] and battery voltage range [V] of a state record; an entry
    is None when the robot reported no such values."""
    import numpy as np

    details: dict = {"last_odometry": None, "hottest_joint": None, "battery_voltage": None}
    with np.load(state_file) as record:
        odometry = record["odometry"]
        known = np.isfinite(odometry).all(axis=1)
        if known.any():
            details["last_odometry"] = [round(float(value), 4) for value in odometry[known][-1]]
        temperature = record["temperature"]
        if np.isfinite(temperature).any():
            # a joint that reported no temperature at all must not win, nor warn
            hottest = np.where(np.isfinite(temperature), temperature, -np.inf).max(axis=0)
            joint = int(hottest.argmax())
            details["hottest_joint"] = {
                "name": str(record["joint_names"][joint]),
                "temperature": round(float(hottest[joint]), 1),
            }
        voltage = record["battery"][:, 0]
        voltage = voltage[np.isfinite(voltage)]
        if voltage.size:
            details["battery_voltage"] = {
                "min": round(float(voltage.min()), 2),
                "max": round(float(voltage.max()), 2),
            }
    return details
