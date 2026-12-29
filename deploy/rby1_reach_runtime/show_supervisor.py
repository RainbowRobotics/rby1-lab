# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The state machine of a show agent and the supervision of its dance process. No network, standard library only.

A show agent (``show_agent.py``) runs one dance at a time as a process of its own (``run_dance.main`` with a
:class:`~.show_operator.PipeOperator`). :class:`Supervisor` starts that process, answers its questions, hands it
the start time and stops it, and it enforces the rules of a show by itself, whatever a console sends:

* ``IDLE -> CHECKING -> IDLE``: a check is a short dry run that starts at once.
* ``IDLE -> PREPARING -> READY -> ARMED -> COUNTDOWN -> DANCING -> DONE``: Prepare starts the process (the
  posture question is answered by that act, the bring-up question by the agent's own ``--allow-bring-up``);
  ``READY`` is the process waiting for its start time; an arm lasts :data:`~.show_protocol.ARM_LIFETIME` and one
  arm takes one GO, used up whether the GO is accepted or not; a GO is accepted only for the armed show and a
  start time :data:`~.show_protocol.GO_WINDOW_MIN` to :data:`~.show_protocol.GO_WINDOW_MAX` ahead.
* No GO within the ready timeout calls the start off. A controller that falls silent disarms an armed agent and
  stops a countdown after :data:`~.show_protocol.PRE_START_SILENCE_LIMIT`; it stops a Prepare (``PREPARING``: the
  bring-up and the posture move) after the link-loss timeout, always, and a dance after the same timeout unless
  the agent was started with ``--on-link-loss continue``, which is about the dance only. A check sends nothing
  and is not watched; a robot that waits in ``READY`` does not move and is left to the ready timeout.
* A stop is SIGTERM to the dance process, the signal path the runtime ends a run with (zero base velocity, the
  stream cancelled, the parameters restored, the record written). A process still alive
  :data:`~.show_protocol.STOP_REPORT_AFTER` later is reported as stuck and :data:`~.show_protocol.STOP_KILL_AFTER`
  later it is killed; if its run had not ended by then, the robot stops on the hold times of its last command and
  its parameters stay changed.

Threads: everything that changes the state runs on one thread, the agent's main thread (:meth:`Supervisor.serve`,
:meth:`Supervisor.step`, the command methods). That thread also starts the dance process, because the process
asks the kernel to end it when its parent is gone, and the kernel ties that to the thread that started it: a
process started from a request thread would be ended with that request. Other threads use
:meth:`Supervisor.submit`, which queues a command for the main thread and waits for its reply, and
:meth:`Supervisor.status`, which returns the last published snapshot.
"""

from __future__ import annotations

import contextlib
import functools
import math
import os
import queue
import subprocess
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Protocol

from . import show_operator as pipe
from .show_protocol import (
    AGENT_ARMED,
    AGENT_CHECKING,
    AGENT_COUNTDOWN,
    AGENT_DANCING,
    AGENT_DONE,
    AGENT_FREE_STATES,
    AGENT_IDLE,
    AGENT_PREPARING,
    AGENT_READY,
    ARM_LIFETIME,
    ERROR_MALFORMED,
    GO_WINDOW_MAX,
    GO_WINDOW_MIN,
    LINK_LOSS_TIMEOUT_DEFAULT,
    ON_LINK_LOSS_CONTINUE,
    ON_LINK_LOSS_STOP,
    PRE_START_SILENCE_LIMIT,
    READY_TIMEOUT_DEFAULT,
    STOP_AGENT_EXIT,
    STOP_DISARM_TIMEOUT,
    STOP_KILL_AFTER,
    STOP_LINK_LOSS,
    STOP_OPERATOR,
    STOP_REPORT_AFTER,
    StopMark,
)

KIND_CHECK = "check"
"""A dance process that checks: a short dry run that starts at once."""
KIND_SHOW = "show"
"""A dance process that waits for its start time."""

FIELD_CONFIRMED = "confirmed"
"""Key of the operator's confirmation in the body of ``POST /prepare``; must be true."""
FIELD_SHOW_ID = "show_id"
"""Key of the show's id in the bodies of ``POST /arm`` and ``POST /go``."""
FIELD_TIME = "time"
"""Key of the start time in the body of ``POST /go`` [s, the agent's ``time.monotonic``]."""
FIELD_INFO = "info"
"""Key of what the console wants kept in the record's ``schedule`` block, in the body of ``POST /go``."""
FIELD_GO = "go"
"""Key under which a heartbeat repeats the body of the GO until the start time, so that a lost GO request does not
leave a robot behind."""

REFUSED_STATE = "wrong_state"
"""The command does not fit the agent's state."""
REFUSED_STOPPING = "stopping"
"""The dance process is being stopped or its start is being called off."""
REFUSED_NOT_CONFIRMED = "not_confirmed"
"""A Prepare without the operator's confirmation."""
REFUSED_SHOW = "show_mismatch"
"""A GO for another show than the armed one."""
REFUSED_WINDOW = "go_window"
"""A GO whose start time is too soon or too far ahead on the agent's clock."""
REFUSED_PROCESS = "dance_process"
"""The dance process could not be started or did not take a message."""
REFUSED_BUSY = "agent_busy"
"""The agent's main thread did not take the command in time."""
REFUSED_EXIT = "agent_exit"
"""The agent is shutting down."""
REFUSED_INTERNAL = "internal"
"""The command raised; the agent's log has the error."""
REFUSED_STOPPED = "stopped"
"""A start command that its console made before a stop this agent has followed."""

CANCEL_GRACE = 10.0
"""Time a dance process has to leave after its start was called off [s]; it is stopped by signal then
(:data:`~.show_protocol.STOP_DISARM_TIMEOUT`)."""
COMMAND_TIMEOUT = 2.0
"""Longest wait of a request thread for the main thread to take its command [s]."""
STOP_COMMAND_TIMEOUT = 0.5
"""Longest wait of a stop for the main thread [s]; the stop signal is then sent from the request thread.

Half the time a console waits for the answer to a stop (``ConductorTiming.stop_timeout``): the answer of an agent
whose main thread is held up must be on its way well before the console gives that request up, or the console
shows a stop that was carried out as one nobody answered. A main thread that is only slow sends the signal a
second time when it takes the stop over; the runtime swallows every signal after the first.
"""
SERVE_TICK = 0.02
"""Longest time between two looks at the dance process and the deadlines [s]."""
LOG_LINES = 40
"""Lines of the agent's log a status carries."""
MAX_SHOW_ID = 128
"""Longest show id [characters]."""
MAX_STOP_CONSOLES = 32
"""Consoles whose stop count an agent remembers for good; beyond that the one whose stop is the longest ago is
forgotten, once that stop is older than :data:`STOP_COUNT_LIFETIME`."""
STOP_COUNT_LIFETIME = 60.0
"""Shortest time the stop count of a console is remembered [s].

A count is needed while a command its console made before the stop can still arrive. One request is taken with a
challenge of the last ``show_protocol.CHALLENGE_LIFETIME`` (2 s) only and waits at most ``COMMAND_TIMEOUT`` for its
turn, but a console signs the same command again, with the same count, after a ``stale`` refusal and after it opened
its session: with the console's default time limits the last of these requests can be carried out until about
11 s after the console's last look at its stop count. In that time no number of other consoles' stops pushes the
count out: stops recorded on the network and sent again (an agent that was started since takes them once more)
cannot make room for a command held back.
"""
_MAX_ERRORS = 5
# error lines of a dance process kept for its result


@dataclass(frozen=True)
class AgentSettings:
    """What the person at the robot's user PC fixed when the agent started; nothing of it changes over the network."""

    name: str
    enable_motion: bool = False
    """Whether dances may move the robot; without it every dance process is a dry run."""
    allow_bring_up: bool = False
    """Answer to a dance process's bring-up question (power, servo, control manager)."""
    on_link_loss: str = ON_LINK_LOSS_STOP
    link_loss_timeout: float = LINK_LOSS_TIMEOUT_DEFAULT
    """Silence of the controller after which a dancing robot (unless ``on_link_loss`` says continue) and a robot
    that is being prepared (always) are stopped [s]."""
    ready_timeout: float = READY_TIMEOUT_DEFAULT
    """Time a prepared robot waits for its GO [s]."""
    config: dict = field(default_factory=dict)
    """The ``config`` block of the status: bundle, mode, speed, stage, ... as resolved at the start."""


@dataclass(frozen=True)
class Reply:
    """Answer to a command: done, or refused with a code (one of ``REFUSED_*``) and a sentence for the operator."""

    ok: bool
    code: str = ""
    message: str = ""


class DanceChild(Protocol):
    """What a :class:`Supervisor` needs of a dance process; :class:`PipeChild` is the real one."""

    pid: int

    def poll(self) -> int | None:
        """The exit code, or None while the process runs."""

    def read_events(self) -> list[dict]:
        """The messages the process wrote since the last call; never waits."""

    def send(self, message: dict) -> bool:
        """Write one message to the process; False when it could not be written."""

    def terminate(self) -> None:
        """Send SIGTERM: the runtime's stop."""

    def kill(self) -> None:
        """Send SIGKILL."""

    def close(self) -> None:
        """Release the pipes of a process that ended."""


class PipeChild:
    """A dance process with the two pipes of :mod:`.show_operator`.

    Made by :meth:`spawn`, on the thread that must outlive the process (see the module's text).
    """

    def __init__(self, process: subprocess.Popen, read_fd: int, write_fd: int):
        self._process = process
        self._read_fd: int | None = read_fd
        self._write_fd: int | None = write_fd
        os.set_blocking(read_fd, False)
        os.set_blocking(write_fd, False)
        self._buffer = bytearray()
        self.pid = process.pid

    @classmethod
    def spawn(cls, command: Callable[[int, int], Sequence[str]], **popen_arguments) -> PipeChild:
        """Start a process and return it. ``command(read_fd, write_fd)`` returns its command line, given the
        numbers of the file descriptors the process reads the agent's messages from and writes its own to.

        The process keeps the agent's terminal for what it prints (tracebacks, the runtime's hang watch) and
        reads no keyboard.
        """
        to_child_read, to_child_write = os.pipe()
        try:
            from_child_read, from_child_write = os.pipe()
        except OSError:
            os.close(to_child_read)
            os.close(to_child_write)
            raise
        try:
            process = subprocess.Popen(
                list(command(to_child_read, from_child_write)),
                stdin=subprocess.DEVNULL,
                pass_fds=(to_child_read, from_child_write),
                **popen_arguments,
            )
        except BaseException:
            for descriptor in (to_child_read, to_child_write, from_child_read, from_child_write):
                os.close(descriptor)
            raise
        # the process holds its own copies; with these closed, its end is seen as the end of the pipe
        os.close(to_child_read)
        os.close(from_child_write)
        return cls(process, from_child_read, to_child_write)

    def poll(self) -> int | None:
        return self._process.poll()

    def read_events(self) -> list[dict]:
        if self._read_fd is None:
            return []
        while True:
            try:
                chunk = os.read(self._read_fd, 65536)
            except BlockingIOError:
                break
            except OSError:
                chunk = b""
            if not chunk:
                break
            self._buffer += chunk
        return pipe.split_lines(self._buffer)

    def send(self, message: dict) -> bool:
        if self._write_fd is None:
            return False
        try:
            data = pipe.encode_line(message)
            # up to this size the pipe takes a line whole or not at all: no half line can reach the process
            if len(data) > pipe.PIPE_BUF:
                return False
            return os.write(self._write_fd, data) == len(data)
        except (OSError, TypeError, ValueError):
            return False

    def terminate(self) -> None:
        with contextlib.suppress(OSError):
            self._process.terminate()

    def kill(self) -> None:
        with contextlib.suppress(OSError):
            self._process.kill()

    def close(self) -> None:
        for name in ("_read_fd", "_write_fd"):
            descriptor = getattr(self, name)
            if descriptor is not None:
                setattr(self, name, None)
                with contextlib.suppress(OSError):
                    os.close(descriptor)


class _FollowedStops:
    """The highest stop count this agent has followed, per console (``show_protocol.StopMark``).

    Request threads note the stops, the main thread asks before it runs a start command; a note is taken before
    the stop is queued, so a command the main thread runs after that note is refused and one it ran before is
    ended by the stop that follows.
    """

    def __init__(
        self,
        now: Callable[[], float] = time.monotonic,
        limit: int = MAX_STOP_CONSOLES,
        lifetime: float = STOP_COUNT_LIFETIME,
    ):
        self._now = now
        self._limit = limit
        self._lifetime = lifetime
        self._lock = threading.Lock()
        self._counts: OrderedDict[str, tuple[int, float]] = OrderedDict()
        # console -> its highest count and the time of its last stop; the stop that is the longest ago comes first

    def note(self, mark: StopMark) -> None:
        with self._lock:
            now = self._now()
            count, _ = self._counts.get(mark.console, (0, now))
            self._counts[mark.console] = (max(mark.stops, count), now)
            self._counts.move_to_end(mark.console)
            # Each entry took a stop signed with the key. After a stop, what is kept beyond the limit is as many as
            # the consoles that stopped within the lifetime; older entries stay until the next stop.
            while len(self._counts) > self._limit:
                _, noted = next(iter(self._counts.values()))
                if now - noted < self._lifetime:
                    break
                self._counts.popitem(last=False)

    def came_after(self, mark: StopMark) -> bool:
        """Whether a stop of the console of ``mark`` was followed that it asked for after it made ``mark``."""
        with self._lock:
            return mark.stops < self._counts.get(mark.console, (0, 0.0))[0]


class _Slot:
    """A command on its way from a request thread to the main thread. Either the main thread claims it or the
    request thread, tired of waiting, abandons it: never both, so no command runs after its sender was told that
    it did not."""

    def __init__(self, name: str, arguments: dict, mark: StopMark | None = None):
        self.name = name
        self.arguments = arguments
        self.mark = mark
        self.done = threading.Event()
        self.reply: Reply | None = None
        self._lock = threading.Lock()
        self._taken = False

    def take(self) -> bool:
        with self._lock:
            if self._taken:
                return False
            self._taken = True
            return True


def _command(method):
    """Mark a method of :class:`Supervisor` as a command: the status is published again when it returns, so
    whoever reads the status right after a command's reply finds the command in it."""

    @functools.wraps(method)
    def run(self, *arguments, **keywords):
        try:
            return method(self, *arguments, **keywords)
        finally:
            self._publish(self._now())

    return run


class Supervisor:
    """State machine of one show agent.

    .. code-block:: python

        supervisor = Supervisor(settings, spawn, heartbeat_age=verifier.heartbeat_age, log=print)
        server.start()                                # request threads call submit() and status()
        supervisor.serve(lambda: stop_requested)      # the main thread, until the agent is told to end
        supervisor.shutdown()                         # stops the dance process and waits for its end

    Args:
        settings: What was fixed when the agent started.
        spawn: ``spawn(kind)`` starts a dance process of :data:`KIND_CHECK` or :data:`KIND_SHOW` and returns its
            :class:`DanceChild`. Called on the main thread only.
        now: The clock of every deadline and of the start times [s]: the clock the dance process runs on.
        heartbeat_age: Time since the controller's last heartbeat [s], or None when there is no controller,
            which counts as silence (``RequestVerifier.heartbeat_age``).
        log: Gets every line of the agent's log.

    A test drives it without threads: the command methods and :meth:`step` on one thread, with its own clock.
    """

    COMMANDS = ("check", "prepare", "arm", "go", "rebroadcast", "disarm", "cancel", "stop")
    """Commands :meth:`submit` takes: the names of the methods the main thread runs for them."""
    START_COMMANDS = ("check", "prepare", "arm", "go", "rebroadcast")
    """The commands that start something or let it start: refused when their console made them before a stop
    this agent has followed."""

    def __init__(
        self,
        settings: AgentSettings,
        spawn: Callable[[str], DanceChild],
        *,
        now: Callable[[], float] = time.monotonic,
        heartbeat_age: Callable[[], float | None] | None = None,
        log: Callable[[str], None] | None = None,
    ):
        self.settings = settings
        self._spawn = spawn
        self._now = now
        self._heartbeat_age = heartbeat_age or (lambda: None)
        self._log_sink = log
        self._log: deque[str] = deque(maxlen=LOG_LINES)
        self._commands: queue.Queue[_Slot] = queue.Queue()
        self._followed_stops = _FollowedStops(now)
        self._lock = threading.Lock()
        self._closing = False
        self._late_stop: str | None = None
        # a stop cause a request thread left when it sent the stop signal itself
        self._state = AGENT_IDLE
        self._last_result: dict | None = None
        self._child: DanceChild | None = None
        self._reset_run()
        self._status: dict = {}
        self._publish(self._now())

    def _reset_run(self) -> None:
        """Forget everything that belongs to one dance process."""
        self._kind: str | None = None
        self._question: dict | None = None
        self._phase: str | None = None
        self._result: dict | None = None
        self._errors: list[str] = []
        self._last_error: str | None = None
        self._show_id: str | None = None
        self._start_time: float | None = None
        self._ready_since: float | None = None
        self._armed_at: float | None = None
        self._cancel_sent_at: float | None = None
        self._stop_requested_at: float | None = None
        self._stop_cause: str | None = None
        self._stuck = False
        self._killed = False
        self._silence_noted = False

    # -- any thread

    def status(self) -> dict:
        """The last published snapshot of the agent's state; read only (the same object goes to every caller)."""
        with self._lock:
            return self._status

    def submit(self, name: str, *, timeout: float | None = None, mark: StopMark | None = None, **arguments) -> Reply:
        """Queue a command for the main thread and wait for its reply.

        ``name`` is one of :attr:`COMMANDS`, ``arguments`` those of the method of that name. A command the main
        thread does not take within ``timeout`` [s] is withdrawn and refused; a stop is then sent to the dance
        process from the calling thread instead, because a stop must not depend on anything.

        ``mark`` is the stop mark the request carried, if any. That of a stop is remembered, and one of
        :attr:`START_COMMANDS` whose mark is older than a remembered stop of the same console is refused when
        its turn comes (:data:`REFUSED_STOPPED`): its console sent it before that stop, and the link delivered
        it after.
        """
        if name not in self.COMMANDS:
            return Reply(False, ERROR_MALFORMED, f"Unknown command {name!r}.")
        if timeout is None:
            timeout = STOP_COMMAND_TIMEOUT if name == "stop" else COMMAND_TIMEOUT
        self._remember_stop(name, mark)
        slot = _Slot(name, arguments, mark)
        self._commands.put(slot)
        if slot.done.wait(timeout):
            return slot.reply
        if slot.take():
            if name == "stop":
                return self._stop_directly(arguments.get("cause", STOP_OPERATOR))
            return Reply(False, REFUSED_BUSY, "The agent did not take the command in time; nothing was done.")
        # the main thread took it at the last moment and is at it
        if slot.done.wait(timeout):
            return slot.reply
        return Reply(False, REFUSED_BUSY, "The agent did not finish the command in time; read its status.")

    def _remember_stop(self, name: str, mark: StopMark | None) -> None:
        """Note the mark of a stop before the stop is queued: whatever the main thread runs from here on is held
        against it, and what it ran before is ended by the stop."""
        if name == "stop" and mark is not None:
            self._followed_stops.note(mark)

    def _stop_directly(self, cause: str) -> Reply:
        child = self._child
        self._late_stop = cause
        signalled = False
        if child is not None:
            with contextlib.suppress(Exception):
                child.terminate()
                signalled = True
        # the answer says what was done, so that nobody reads a signal out of a stop that found no process
        if signalled:
            return Reply(True, "", "The agent's main thread did not answer; the stop signal was sent directly.")
        return Reply(
            True,
            "",
            "The agent's main thread did not answer and no signal was sent: there is no dance process, or it took"
            " none. The stop is kept and applied to what the main thread has started when it is back.",
        )

    # -- the main thread: the loop

    def serve(self, stopping: Callable[[], bool]) -> None:
        """Run commands and watch the dance process until ``stopping()`` is true. Main thread only."""
        while not stopping():
            self._take_commands(SERVE_TICK)
            self.step()

    def shutdown(self, cause: str = STOP_AGENT_EXIT) -> None:
        """Stop the dance process, if any, and return when it is gone (killed, at the latest, after
        :data:`~.show_protocol.STOP_KILL_AFTER`). Commands other than a stop are refused from now on."""
        self._closing = True
        if self._child is not None:
            self.stop(cause)
        while self._child is not None:
            self._take_commands(SERVE_TICK)
            self.step()
        self._take_commands(0.0)
        self._publish(self._now())

    def abandon(self) -> None:
        """Kill the dance process at once, without its shutdown: the last resort of an agent that fails."""
        child = self._child
        if child is not None:
            child.kill()

    def _take_commands(self, wait: float) -> None:
        """Run the queued commands; wait up to ``wait`` [s] for the first one."""
        try:
            slot = self._commands.get(timeout=wait) if wait > 0.0 else self._commands.get_nowait()
            while True:
                if slot.take():
                    self._run(slot)
                slot = self._commands.get_nowait()
        except queue.Empty:
            return

    def _run(self, slot: _Slot) -> None:
        try:
            reply = self._carry_out(slot.name, slot.arguments, slot.mark)
        except Exception as error:  # noqa: BLE001 - a command's bug must not end the loop that can stop the robot
            self._say(f"error: command {slot.name}: {type(error).__name__}: {error}")
            reply = Reply(False, REFUSED_INTERNAL, f"{type(error).__name__}: {error}")
        slot.reply = reply
        slot.done.set()

    def _carry_out(self, name: str, arguments: dict, mark: StopMark | None) -> Reply:
        """Run the command ``name`` unless the agent is ending or the command is older than a stop of its
        console. Main thread only."""
        if self._closing and name != "stop":
            return Reply(False, REFUSED_EXIT, "The agent is shutting down.")
        if name in self.START_COMMANDS and mark is not None and self._followed_stops.came_after(mark):
            message = "This console asked for a stop after it made this command; the command was not carried out."
            if name != "rebroadcast":
                # not for the GO every heartbeat repeats: a line for each would bury the stop it follows
                self._say(f"refused ({REFUSED_STOPPED}): {name}: {message}")
            return Reply(False, REFUSED_STOPPED, message)
        return getattr(self, name)(**arguments)

    def step(self) -> None:
        """Read what the dance process wrote, notice its end and apply the deadlines. Main thread only."""
        now = self._now()
        if self._late_stop is not None:
            cause, self._late_stop = self._late_stop, None
            self.stop(cause)
        child = self._child
        if child is not None:
            for event in child.read_events():
                self._on_event(event, now)
            code = child.poll()
            if code is None:
                self._check_deadlines(now)
            else:
                # what it wrote between the read above and its end
                for event in child.read_events():
                    self._on_event(event, now)
                self._child_ended(code)
        self._publish(now)

    # -- the main thread: commands

    @_command
    def check(self) -> Reply:
        """Start a check: a short dry run that asks nothing, sends nothing and starts at once."""
        return self._start(KIND_CHECK, AGENT_CHECKING)

    @_command
    def prepare(self, confirmed: bool = False) -> Reply:
        """Start the dance process of a show: it connects, moves to the start posture and waits for its GO.

        ``confirmed`` is the operator's word that the robot is in sight, its area clear and it stands on its
        mark; this act answers the posture question.
        """
        if confirmed is not True:
            return self._refuse(REFUSED_NOT_CONFIRMED, "Prepare needs the operator's confirmation.")
        return self._start(KIND_SHOW, AGENT_PREPARING)

    @_command
    def arm(self, show_id: str = "") -> Reply:
        """Arm a ready robot for the show ``show_id``; the arm takes one GO and expires."""
        if not isinstance(show_id, str) or not 0 < len(show_id) <= MAX_SHOW_ID:
            return self._refuse(ERROR_MALFORMED, f"An arm names its show: a text of 1 to {MAX_SHOW_ID} characters.")
        if self._ending():
            return self._refuse(REFUSED_STOPPING, "The dance process is being stopped.")
        if self._state != AGENT_READY:
            return self._refuse(REFUSED_STATE, f"Arm needs a ready robot; this one is {self._state}.")
        self._state, self._show_id, self._armed_at = AGENT_ARMED, show_id, self._now()
        self._say(f"armed for show {show_id!r}")
        return Reply(True)

    @_command
    def disarm(self) -> Reply:
        """Take the arm back; without one there is nothing to do."""
        if self._state == AGENT_ARMED:
            self._disarm("disarmed by the console")
        return Reply(True)

    @_command
    def go(self, show_id: str = "", start_time: float = math.nan, info: dict | None = None) -> Reply:
        """Hand the dance process its start time ``start_time`` [s on the clock of ``now``]. Needs an arm for the
        same show and uses it up, accepted or not: every GO follows a new arm."""
        if self._ending():
            return self._refuse(REFUSED_STOPPING, "The dance process is being stopped.")
        if self._state != AGENT_ARMED:
            return self._refuse(REFUSED_STATE, f"GO needs an armed robot; this one is {self._state}.")
        armed_for, question = self._show_id, self._question
        # the arm is spent before anything is checked: whatever is wrong with this GO, the next one needs a new arm
        self._state, self._show_id, self._armed_at = AGENT_READY, None, None
        if isinstance(start_time, bool) or not isinstance(start_time, (int, float)) or not math.isfinite(start_time):
            return self._refuse_go(ERROR_MALFORMED, "A GO names its start time: a finite number of seconds.")
        if info is not None and not isinstance(info, dict):
            return self._refuse_go(ERROR_MALFORMED, "The info of a GO must be a JSON object.")
        if show_id != armed_for:
            return self._refuse_go(REFUSED_SHOW, f"The robot is armed for show {armed_for!r}, not {show_id!r}.")
        now = self._now()
        ahead = start_time - now
        if not GO_WINDOW_MIN <= ahead <= GO_WINDOW_MAX:
            return self._refuse_go(
                REFUSED_WINDOW,
                f"The start time is {ahead:.2f} s ahead on this robot's clock; it must be {GO_WINDOW_MIN:g} to"
                f" {GO_WINDOW_MAX:g} s ahead.",
            )
        message = {
            pipe.REPLY_GO: {
                pipe.GO_TIME: float(start_time),
                pipe.GO_INFO: {**(info or {}), FIELD_SHOW_ID: show_id, "agent": self.settings.name},
            },
            pipe.FIELD_ID: question.get(pipe.FIELD_ID) if question else None,
        }
        if self._child is None or not self._child.send(message):
            return self._refuse_go(
                REFUSED_PROCESS, "The dance process did not take the start time (is the info too large?)."
            )
        self._state, self._show_id, self._question = AGENT_COUNTDOWN, show_id, None
        self._start_time = float(start_time)
        self._say(f"GO for show {show_id!r}: the dance starts in {ahead:.2f} s")
        return Reply(True)

    @_command
    def rebroadcast(self, show_id: str = "", start_time: float = math.nan, info: dict | None = None) -> Reply:
        """The GO as a heartbeat repeats it: taken as the GO by a robot still armed for that show (its GO request
        was lost), nothing otherwise."""
        if self._state == AGENT_ARMED and show_id == self._show_id and not self._ending():
            return self.go(show_id, start_time, info)
        return Reply(True)

    @_command
    def cancel(self) -> Reply:
        """Call the start of a ready or armed robot off: its dance process ends as ``declined``."""
        if self._ending():
            return self._refuse(REFUSED_STOPPING, "The dance process is being stopped already.")
        if self._state not in (AGENT_READY, AGENT_ARMED):
            return self._refuse(REFUSED_STATE, f"Cancel needs a ready or armed robot; this one is {self._state}.")
        self._call_off("cancelled by the console")
        return Reply(True)

    @_command
    def stop(self, cause: str = STOP_OPERATOR) -> Reply:
        """Stop the dance process by signal, in any state; without a process there is nothing to do."""
        child = self._child
        if child is None:
            return Reply(True, "", "No dance process is running.")
        if self._stop_requested_at is None:
            self._stop_requested_at, self._stop_cause = self._now(), cause
            self._say(f"stop ({cause}): SIGTERM to the dance process {child.pid} in state {self._state}")
            child.terminate()
        return Reply(True)

    # -- the main thread: what happens by itself

    def _start(self, kind: str, state: str) -> Reply:
        if self._closing:
            return self._refuse(REFUSED_EXIT, "The agent is shutting down.")
        if self._state not in AGENT_FREE_STATES or self._child is not None:
            return self._refuse(REFUSED_STATE, f"The robot is busy ({self._state}).")
        self._reset_run()
        try:
            self._child = self._spawn(kind)
        except Exception as error:  # noqa: BLE001 - whatever keeps the process from starting is the answer
            self._say(f"error: could not start the dance process: {type(error).__name__}: {error}")
            return Reply(False, REFUSED_PROCESS, f"Could not start the dance process: {error}")
        self._kind, self._state = kind, state
        self._say(f"{kind}: dance process {self._child.pid} started")
        return Reply(True)

    def _ending(self) -> bool:
        """Whether the dance process was told to end: by a stop or by calling its start off."""
        return self._stop_requested_at is not None or self._cancel_sent_at is not None

    def _disarm(self, why: str) -> None:
        self._state, self._show_id, self._armed_at = AGENT_READY, None, None
        self._say(f"back to ready: {why}")

    def _call_off(self, reason: str) -> None:
        """Answer the dance process's wait for its start time with a no."""
        if self._state == AGENT_ARMED:
            self._disarm(reason)
        self._cancel_sent_at = self._now()
        self._say(f"start called off: {reason}")
        question = self._question or {}
        if self._child is not None:
            self._child.send({pipe.REPLY_CANCEL: reason, pipe.FIELD_ID: question.get(pipe.FIELD_ID)})

    def _on_event(self, event: dict, now: float) -> None:
        if pipe.EVENT_REPORT in event:
            line = str(event[pipe.EVENT_REPORT])
            if line.startswith(pipe.ERROR_PREFIX):
                self._last_error = line
                if len(self._errors) < _MAX_ERRORS:
                    self._errors.append(line)
            self._say(f"dance: {line}")
        elif pipe.EVENT_PHASE in event:
            self._phase = str(event[pipe.EVENT_PHASE])
            if self._phase == "dance" and self._state == AGENT_COUNTDOWN:
                self._state = AGENT_DANCING
                self._say("dancing")
        elif pipe.EVENT_QUESTION in event:
            self._on_question(event, now)
        elif isinstance(event.get(pipe.EVENT_RESULT), dict):
            self._result = event[pipe.EVENT_RESULT]

    def _on_question(self, event: dict, now: float) -> None:
        kind, text = str(event[pipe.EVENT_QUESTION]), str(event.get(pipe.FIELD_TEXT, ""))
        question = {"kind": kind, "text": text, pipe.FIELD_ID: event.get(pipe.FIELD_ID)}
        preparing = self._kind == KIND_SHOW and self._state == AGENT_PREPARING and not self._ending()
        if preparing and kind in pipe.START_QUESTIONS:
            # the process waits for its start time: that is what READY means
            self._question, self._state, self._ready_since = question, AGENT_READY, now
            self._say(f"ready: {text}")
            return
        # the posture move is what the operator's Prepare asked for; the bring-up is the local flag's to allow
        answer = preparing and (
            kind == pipe.QUESTION_POSTURE or (kind == pipe.QUESTION_BRING_UP and self.settings.allow_bring_up)
        )
        self._say(f"question ({kind}): {text} -> {'yes' if answer else 'no'}")
        if self._child is not None:
            self._child.send({pipe.REPLY_ANSWER: answer, pipe.FIELD_ID: question[pipe.FIELD_ID]})

    def _check_deadlines(self, now: float) -> None:
        child = self._child
        if self._stop_requested_at is not None:
            waited = now - self._stop_requested_at
            if waited >= STOP_KILL_AFTER and not self._killed:
                self._killed = True
                self._say(f"error: the dance process {child.pid} ignored its stop for {waited:.0f} s: SIGKILL")
                child.kill()
            elif waited >= STOP_REPORT_AFTER and not self._stuck:
                self._stuck = True
                self._say(f"warning: the dance process {child.pid} is still running {waited:.0f} s after its stop")
            return
        if self._cancel_sent_at is not None:
            if now - self._cancel_sent_at >= CANCEL_GRACE:
                self.stop(STOP_DISARM_TIMEOUT)
            return
        age = self._heartbeat_age()
        silence = math.inf if age is None else age
        if self._state == AGENT_ARMED:
            if silence > PRE_START_SILENCE_LIMIT:
                self._disarm(f"the controller is silent for {silence:.1f} s")
            elif now - self._armed_at >= ARM_LIFETIME:
                self._disarm(f"no GO within {ARM_LIFETIME:g} s of the arm")
        if self._state in (AGENT_READY, AGENT_ARMED) and now - self._ready_since >= self.settings.ready_timeout:
            self._call_off(f"no GO within {self.settings.ready_timeout:g} s")
        elif self._state == AGENT_PREPARING:
            # A Prepare moves the robot on the console's word (bring-up, posture move): without that console
            # nobody at the page can stop it. on_link_loss is not asked: it is about the dance only.
            if self._kind == KIND_SHOW and silence > self.settings.link_loss_timeout:
                self._say(f"the controller is silent for {silence:.1f} s during the Prepare")
                self.stop(STOP_LINK_LOSS)
        elif self._state == AGENT_COUNTDOWN:
            if silence > PRE_START_SILENCE_LIMIT:
                self._say(f"the controller is silent for {silence:.1f} s before the start")
                self.stop(STOP_LINK_LOSS)
            elif now >= self._start_time:
                # the process's "dance" message is dropped when the pipe is full; the clock says the same
                self._state = AGENT_DANCING
                self._say("dancing")
        elif self._state == AGENT_DANCING and silence > self.settings.link_loss_timeout:
            if self.settings.on_link_loss == ON_LINK_LOSS_CONTINUE:
                if not self._silence_noted:
                    self._silence_noted = True
                    self._say(f"warning: the controller is silent for {silence:.1f} s; the dance continues")
            else:
                self._say(f"the controller is silent for {silence:.1f} s")
                self.stop(STOP_LINK_LOSS)

    def _child_ended(self, code: int) -> None:
        child, self._child = self._child, None
        child.close()
        result = dict(self._result or {})
        ended = f"exit code {code}" if code >= 0 else f"signal {-code}"
        result.update(
            kind=self._kind,
            exit_code=code,
            state_at_end=self._state,
            show_id=self._show_id,
            stop_cause=self._stop_cause,
            killed=self._killed,
            errors=list(self._errors),
        )
        result.setdefault("outcome", None)
        result.setdefault("reason", "")
        if result["outcome"] is None and not result["reason"] and self._last_error is not None:
            # no record, and the result did not say why (it was lost, or never written): the runtime did, in its
            # last error line
            result["reason"] = pipe.error_text(self._last_error)
        if self._killed and self._result is None:
            result["message"] = (
                f"The dance process did not stop within {STOP_KILL_AFTER:g} s and was killed: the robot's"
                " parameters were not restored, and the robot stopped on the hold times of its last command."
            )
        elif self._killed:
            # the result is handed over after the run's shutdown: what it says of the parameters holds
            result["message"] = (
                f"The dance process did not leave within {STOP_KILL_AFTER:g} s of its stop and was killed, after"
                " its run had ended and reported this result: the outcome and parameters_not_restored are those"
                " of the run."
            )
        elif self._result is None:
            result["message"] = f"The dance process ended without a result ({ended})."
        elif self._errors:
            result["message"] = self._errors[0]
        self._last_result = result
        outcome = f"{result['outcome'] or 'no record'}{': ' + str(result['reason']) if result['reason'] else ''}"
        cause = f", stopped by {self._stop_cause}" if self._stop_cause else ""
        self._say(f"dance process {child.pid} ended ({ended}{cause}): {outcome}")
        self._state = AGENT_IDLE if self._kind == KIND_CHECK else AGENT_DONE
        self._reset_run()

    # -- the main thread: helpers

    def _refuse_go(self, code: str, message: str) -> Reply:
        """Refuse a GO that has used its arm up: the robot is ready again and says so."""
        reply = self._refuse(code, message)
        self._say("back to ready: the refused GO used the arm")
        return reply

    def _refuse(self, code: str, message: str) -> Reply:
        self._say(f"refused ({code}): {message}")
        return Reply(False, code, message)

    def _say(self, line: str) -> None:
        self._log.append(f"{time.strftime('%H:%M:%S')} {line}")
        if self._log_sink is not None:
            # a log that fails (a closed terminal, a full disk) must not stop the loop
            with contextlib.suppress(Exception):
                self._log_sink(line)

    def _publish(self, now: float) -> None:
        settings, child = self.settings, self._child
        waits_for_go = self._state in (AGENT_READY, AGENT_ARMED) and self._ready_since is not None
        status = {
            "name": settings.name,
            "state": self._state,
            "enable_motion": settings.enable_motion,
            "allow_bring_up": settings.allow_bring_up,
            "on_link_loss": settings.on_link_loss,
            "link_loss_timeout": settings.link_loss_timeout,
            "ready_timeout": settings.ready_timeout,
            "config": settings.config,
            "question": None
            if self._question is None
            else {"kind": self._question["kind"], "text": self._question["text"]},
            "phase": self._phase,
            "show_id": self._show_id,
            "start_time": self._start_time,
            "time": now,
            "arm_remaining": max(0.0, ARM_LIFETIME - (now - self._armed_at)) if self._armed_at is not None else None,
            "ready_remaining": max(0.0, settings.ready_timeout - (now - self._ready_since)) if waits_for_go else None,
            "heartbeat_age": self._heartbeat_age(),
            "child": {
                "alive": child is not None,
                "pid": child.pid if child is not None else None,
                "kind": self._kind if child is not None else None,
                "stop_cause": self._stop_cause,
                "stuck": self._stuck,
                "cancelling": self._cancel_sent_at is not None,
            },
            "last_result": self._last_result,
            "log": list(self._log),
        }
        with self._lock:
            self._status = status
