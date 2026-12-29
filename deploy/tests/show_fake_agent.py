# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""A stand-in for the show agent of one robot (``show_agent.py``), for tests of the console side.

:class:`FakeAgent` serves the agent's HTTP API on 127.0.0.1 with the real request verifier and the real HTTP
server, so the console under test signs, opens sessions and measures clocks exactly as it does with a robot: the
requests must be signed for the agent's name and state the protocol version, a request that starts something and
a heartbeat must carry a challenge of the last two seconds (every answer carries the newest one, and the refusal
of a stale heartbeat the status as well), the clock exchange ``GET /time?n=<nonce>`` is answered with a MAC, and
every answer to a signed request is signed for that request as an agent signs it. Behind the API there is no dance
process, only the agent's states with scripted durations:

``IDLE -> CHECKING -> IDLE`` and ``IDLE -> PREPARING -> READY -> ARMED -> COUNTDOWN -> DANCING -> DONE``

including the agent's own rules: an arm that expires, the silence limits of a preparing, armed, counting and dancing
agent, the window in which a GO is accepted, and a stop from any session in any state.

The states advance with the agent's clock, which is ``now() + clock_offset``. They are worked out whenever somebody
asks (a request, or :attr:`FakeAgent.state`), in the order in which a real agent would have met the events, so a test
may use real time (``now=time.monotonic``) or a :class:`FakeClock` it advances by hand; no thread runs either way.

What a test can script: how long a check, the preparation and the dance take, a command that is refused
(``fail``), a robot that stops by itself during the dance (``stop_after``) or does not start (``decline_start``),
an agent that goes silent (:meth:`FakeAgent.go_silent`), single requests that are held or refused before they
reach the agent (``hold`` and ``refuse``, e.g. a stop that hangs while the heartbeats are answered), requests that
arrive late (``delay``), commands that are carried out but whose answer is lost (``lost_answers``), heartbeats
that arrive but whose answer is lost (``heartbeat_answers_lost``), a device in
front of the agent that answers in its place with a body of its choice (``forge``) or with an answer the agent gave
before (``replay``, from :attr:`FakeAgent.sent`), an agent that signs no answer (``unsigned``), an agent that
states another protocol version (``protocol_version``), an agent that calls every challenge stale (``stale``), a
dance process that ignores the stop (``ignore_stop``), the hardware version and bundle the agent reports, a
dry-run agent, clock answers that were changed on the way (``time_shift``) and the travel times of the clock
exchange.
Every request is recorded with the agent's clock at its arrival (:attr:`FakeAgent.requests`).

:class:`FakeStage` puts fake agents, a preset that names them and a conductor on one simulated clock.
:class:`SlowDevice` is a device on the path to a fake agent that answers chosen requests itself, one byte at a
time and without end.
"""

from __future__ import annotations

import contextlib
import json
import socket
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from rby1_reach_runtime import show_protocol as protocol
from rby1_reach_runtime.show_conductor import ConductorTiming, ShowConductor, connect_agents
from rby1_reach_runtime.show_http import HttpError, JsonHttpServer, Request
from rby1_reach_runtime.show_preset import parse_show_preset

HOST = "127.0.0.1"
KEY = bytes(range(32))
"""The key the fake agents and consoles of the tests share."""


class FakeClock:
    """Simulated time [s] that a console under test and its fake agents share; threads may read and advance it."""

    def __init__(self, start: float = 1000.0):
        self._time = start
        self._lock = threading.Lock()

    def now(self) -> float:
        with self._lock:
            return self._time

    def advance(self, seconds: float) -> None:
        with self._lock:
            self._time += seconds


@dataclass
class SentAnswer:
    """One answer of the fake agent as it left: what a device on the path could record and send again."""

    method: str
    path: str
    status: int
    body: bytes
    headers: dict
    """Its protocol headers: the agent's version and the MAC that signs it (``X-Show-Answer-Mac``)."""


@dataclass
class RecordedRequest:
    """One request as the fake agent received it."""

    method: str
    path: str
    body: dict
    received: float
    """The agent's clock when the request arrived [s]."""
    status: int
    """HTTP status of the answer; 0 for a request that got none because the agent was silent."""
    session: str | None = None
    headers: dict = field(default_factory=dict)


class FakeAgent:
    """The HTTP API and the states of one show agent, without a robot.

    .. code-block:: python

        with FakeAgent(key, "left", clock_offset=150.0, dance_time=0.5) as agent:
            ...  # a console talks to agent.address
            assert agent.state == "DONE"
            assert agent.received("/go")[0].body["time"] > 0
    """

    def __init__(
        self,
        key: bytes,
        name: str = "robot",
        *,
        now: Callable[[], float] = time.monotonic,
        clock_offset: float = 0.0,
        advance: Callable[[float], None] | None = None,
        network_delay: tuple[float, float] = (0.0, 0.0),
        model_version: str = "v1.2",
        contract_sha256: str = "ab" * 32,
        mode: str = "playback",
        speed_scale: float = 1.0,
        start_time: float = 0.0,
        stage_half_size: tuple[float, float] = (1.0, 1.0),
        motion_duration: float = 20.0,
        enable_motion: bool = True,
        on_link_loss: str = protocol.ON_LINK_LOSS_STOP,
        link_loss_timeout: float = protocol.LINK_LOSS_TIMEOUT_DEFAULT,
        check_time: float = 0.0,
        prepare_time: float = 0.0,
        dance_time: float = 1.0,
        go_window: tuple[float, float] = (protocol.GO_WINDOW_MIN, protocol.GO_WINDOW_MAX),
        pre_start_silence_limit: float = protocol.PRE_START_SILENCE_LIMIT,
        arm_lifetime: float = protocol.ARM_LIFETIME,
        ready_timeout: float = protocol.READY_TIMEOUT_DEFAULT,
        stop_after: float | None = None,
        decline_start: str | None = None,
    ):
        self.name = name
        self.clock_offset = clock_offset
        """Agent clock minus the clock ``now`` reads [s]."""
        self.network_delay = network_delay
        """Simulated travel times of a clock exchange (request, answer) [s]; they need ``advance``, the function
        that moves the simulated time forward."""
        self.model_version = model_version
        self.contract_sha256 = contract_sha256
        self.mode = mode
        self.speed_scale = speed_scale
        self.start_time = start_time
        self.stage_half_size = stage_half_size
        self.motion_duration = motion_duration
        self.enable_motion = enable_motion
        self.on_link_loss = on_link_loss
        self.link_loss_timeout = link_loss_timeout
        self.check_time = check_time
        self.prepare_time = prepare_time
        self.dance_time = dance_time
        self.go_window = go_window
        self.pre_start_silence_limit = pre_start_silence_limit
        self.arm_lifetime = arm_lifetime
        self.ready_timeout = ready_timeout
        self.check_outcome: tuple[str, str] = ("completed", "")
        """Outcome and reason of a check."""
        self.fail: dict[str, tuple[int, str]] = {}
        """Commands that are refused whatever the state: path (e.g. ``/go``) -> HTTP status and message."""
        self.stop_after = stop_after
        """The robot stops by itself this long after its start [s] (outcome ``stopped``), or None."""
        self.decline_start = decline_start
        """Reason with which the dance process declines at its start time instead of dancing, or None."""
        self.ignore_stop = False
        """A dance process that does not end when it is stopped: the status reports it as stuck."""
        self.hang_time = 5.0
        """Longest time a request to a silent agent is held before it is dropped [s, real time]."""
        self.hold: dict[str, float] = {}
        """Requests that hang, as on a host that takes no such request any more: path (e.g. ``/stop``) -> time
        the request is held before it is dropped without having reached the agent [s, real time]."""
        self.keeps_stop_marks = True
        """False: an agent that holds no start command against the stops it has followed, so a command that a
        stop overtook is carried out when it arrives (what only the console's own look after the command
        catches)."""
        self.refuse: dict[str, tuple[int, str]] = {}
        """Requests that something in front of the agent answers in its place: path -> HTTP status and message.
        They do not reach the agent."""
        self.forge: dict[str, tuple[int, dict]] = {}
        """Requests that a device in front of the agent answers with a status and a JSON body of its choice,
        e.g. ``/stop`` -> ``(200, {})``. They do not reach the agent, and the answer carries no MAC: the device
        holds no key."""
        self.replay: dict[str, SentAnswer] = {}
        """Requests that a device in front of the agent answers with an answer the agent gave before (one of
        :attr:`sent`), body and signing headers as they were: path -> that answer. They do not reach the
        agent."""
        self.unsigned = False
        """An agent that signs no answer, as one that runs a version from before answers were signed."""
        self.protocol_version: int | None = None
        """The protocol version the agent states in its answers when it is not this software's: 0 for an agent
        from before the version header existed (it sends none). It signs its answers and its clock readings
        with that version, as an agent that speaks it does. Such an agent still follows what it is sent, as
        one does that knows no versions."""
        self.delay: dict[str, float] = {}
        """Requests that are slow on the way: path -> time before the request reaches the agent [s, real time].
        It is carried out and answered then."""
        self.lost_answers: dict[str, float] = {}
        """Commands whose answer does not come back: path -> time the answer is held before the connection is
        dropped [s, real time]. The agent carried the command out."""
        self.heartbeat_answers_lost: list[bool] = []
        """What becomes of the answers to the next heartbeats, in their order: True for one that is lost on the
        way (the agent took the heartbeat, the console gets nothing it can use, at once), False for one that
        arrives. Heartbeats beyond the list are answered."""
        self.stale: set[str] = set()
        """Paths whose requests the agent refuses as stale (409) whatever challenge they carry, as an agent
        does whose challenges reach the console too late."""
        self.reported_name: str | None = None
        """The name the agent's status carries when it is not the name it signs with, as with an agent that was
        built or set up wrongly (a name somebody rewrote on the way would not pass the answer's MAC); None: the
        agent's own."""
        self.time_shift = 0.0
        """Added to both readings of a clock answer after it was signed, as a device on the way would [s]."""
        self.step0_delay = 0.0002
        self.first_command_delay = 0.0011
        self.max_slip_ms = 0.4
        self.requests: list[RecordedRequest] = []
        """Every request, in the order of arrival."""
        self.sent: list[SentAnswer] = []
        """Every answer the agent signed, in the order it left."""

        self._key = key
        self._base_now = now
        self._advance_clock = advance
        self._lock = threading.RLock()
        self._silent = threading.Event()
        self._released = threading.Event()
        self._closed = threading.Event()
        self._verifier = protocol.RequestVerifier(key, now=self.now, agent=name)
        self._state = protocol.AGENT_IDLE
        self._since = self.now()
        self._show_id: str | None = None
        self._go: dict | None = None
        self._followed_stops: dict[str, int] = {}
        # highest stop count followed, per console id (protocol.StopMark)
        self._question: dict | None = None
        self._phase: str | None = None
        self._child = {"alive": False, "pid": None, "stop_cause": None, "stuck": False}
        self._last_result: dict | None = None
        self._log: list[str] = []
        self._runs = 0
        self._check_run = False

        self._in_front = threading.local()
        # .headers: the headers of the answer a device in front of the agent gives to the request this thread
        # serves ({} for an answer it made up); None when the agent itself answers
        self._server = JsonHttpServer(HOST, 0, answer_headers=self._answer_headers)
        self._server.route("GET", protocol.PATH_TIME, self._fronted(self._time))
        self._server.route("POST", protocol.PATH_SESSION, self._fronted(self._session))
        self._server.route("POST", protocol.PATH_HEARTBEAT, self._fronted(self._plain))
        self._server.route("GET", protocol.PATH_STATUS, self._fronted(self._plain))
        self._server.route("POST", protocol.PATH_STOP, self._fronted(self._stop_request))
        for path in (
            protocol.PATH_CHECK,
            protocol.PATH_PREPARE,
            protocol.PATH_ARM,
            protocol.PATH_GO,
            protocol.PATH_DISARM,
            protocol.PATH_CANCEL,
        ):
            self._server.route("POST", path, self._fronted(self._command))

    # ------------------------------------------------------------------ for the test

    @property
    def port(self) -> int:
        return self._server.port

    @property
    def address(self) -> str:
        """``HOST:PORT`` as a preset names the agent."""
        return f"{HOST}:{self.port}"

    def now(self) -> float:
        """The agent's clock [s]."""
        return self._base_now() + self.clock_offset

    def to_console(self, agent_time: float) -> float:
        """The reading of the clock ``now`` at the instant the agent's clock reads ``agent_time`` [s]."""
        return agent_time - self.clock_offset

    @property
    def state(self) -> str:
        """The agent's state now."""
        with self._lock:
            self._advance(self.now())
            return self._state

    @property
    def last_result(self) -> dict | None:
        with self._lock:
            self._advance(self.now())
            return self._last_result

    @property
    def stop_cause(self) -> str | None:
        """Why the dance process was stopped, as the agent's status names it."""
        with self._lock:
            self._advance(self.now())
            return self._child["stop_cause"]

    def received(self, path: str) -> list[RecordedRequest]:
        """The requests for ``path``, in the order of arrival."""
        with self._lock:
            return [request for request in self.requests if request.path == path]

    def heartbeat_age(self) -> float | None:
        """Time since the controller's last heartbeat on the agent's clock [s]."""
        return self._verifier.heartbeat_age()

    def start(self) -> FakeAgent:
        self._server.start()
        return self

    def close(self) -> None:
        self._released.set()
        self._closed.set()
        self._server.shutdown()

    def restart(self) -> None:
        """What a restart of the agent program does: the dance process is gone, the agent is idle and knows none
        of the old sessions."""
        with self._lock:
            self._verifier = protocol.RequestVerifier(self._key, now=self.now, agent=self.name)
            self._child = {"alive": False, "pid": None, "stop_cause": None, "stuck": False}
            self._question = self._phase = self._last_result = self._go = self._show_id = None
            self._enter(protocol.AGENT_IDLE, self.now())

    def go_silent(self) -> None:
        """From now on no request is answered: each is held, then dropped. The states go on by the clock."""
        self._released.clear()
        self._silent.set()

    def answer_again(self) -> None:
        """End :meth:`go_silent`."""
        self._silent.clear()
        self._released.set()

    def __enter__(self) -> FakeAgent:
        return self.start()

    def __exit__(self, *exc_info) -> None:
        self.close()

    # ------------------------------------------------------------------ the states

    def _enter(self, state: str, at: float) -> None:
        self._state, self._since = state, at
        self._log.append(f"{at:.3f} {state}")

    def _silence_start(self) -> float:
        """Agent clock of the controller's last heartbeat, or of the state's begin when there was none since."""
        age = self._verifier.heartbeat_age()
        return self._since if age is None else max(self._since, self.now() - age)

    def _result(self, outcome: str, reason: str, *, danced: bool, cause: str | None = None) -> dict:
        schedule = None
        if self._go is not None:
            schedule = {
                "start_time_s": self._go["time"],
                "step0_delay_s": self.step0_delay if danced else None,
                "first_command_delay_s": self.first_command_delay if danced and self.enable_motion else None,
                "stream_opened_before_s": 0.02 if danced else None,
                **self._go.get("info", {}),
            }
        summary = {"schedule_slip_ms_max": self.max_slip_ms, "step_lateness_ms_p99": 0.2} if danced else {}
        return {
            "outcome": outcome,
            "reason": reason,
            "summary": summary,
            "schedule": schedule,
            "record": f"runs/fake_{self.name}_{self._runs}",
            "last_odometry": [0.01, -0.02, 0.0] if danced else None,
            "hottest_joint": None,
            "battery_voltage": None,
            "stop_cause": cause,
        }

    def _finish(self, outcome: str, reason: str, at: float, *, danced: bool = False, cause: str | None = None) -> None:
        """End the dance process: the agent is ``DONE`` with a result (``IDLE`` after a check)."""
        self._last_result = self._result(outcome, reason, danced=danced, cause=cause)
        self._child = {"alive": False, "pid": None, "stop_cause": cause, "stuck": False}
        self._question = self._phase = None
        self._enter(protocol.AGENT_IDLE if self._check_run else protocol.AGENT_DONE, at)
        self._go = self._show_id = None

    def _spawn(self, state: str, at: float, *, check: bool) -> None:
        self._runs += 1
        self._check_run = check
        self._go = self._show_id = None
        self._child = {"alive": True, "pid": 4000 + self._runs, "stop_cause": None, "stuck": False}
        self._phase = "posture" if not check else None
        self._enter(state, at)

    def _advance(self, now: float) -> None:
        """Carry the state forward to ``now``, event by event in the order of their times."""
        while True:
            state, since = self._state, self._since
            if state == protocol.AGENT_CHECKING and now >= since + self.check_time:
                self._finish(*self.check_outcome, since + self.check_time)
            elif state == protocol.AGENT_PREPARING:
                # a console that fell silent stops the preparation, whatever on_link_loss says about the dance
                silent = self._silence_start() + self.link_loss_timeout
                ready = since + self.prepare_time
                if now < min(silent, ready):
                    return
                if silent < ready:
                    self._finish("interrupted", "interrupted", silent, cause=protocol.STOP_LINK_LOSS)
                else:
                    self._question = {"kind": "start", "text": "Start the dance?"}
                    self._phase = "start_question"
                    self._enter(protocol.AGENT_READY, ready)
            elif state == protocol.AGENT_READY and now >= since + self.ready_timeout:
                self._finish("declined", "no GO within the ready timeout", since + self.ready_timeout)
            elif state == protocol.AGENT_ARMED:
                back = min(since + self.arm_lifetime, self._silence_start() + self.pre_start_silence_limit)
                if now < back:
                    return
                self._show_id = None
                self._enter(protocol.AGENT_READY, back)
            elif state == protocol.AGENT_COUNTDOWN:
                start = self._go["time"]
                silent = self._silence_start() + self.pre_start_silence_limit
                if silent < start and now >= silent:
                    self._finish("interrupted", "interrupted", silent, cause=protocol.STOP_LINK_LOSS)
                elif now >= start:
                    if self.decline_start is not None:
                        self._finish("declined", self.decline_start, start)
                    else:
                        self._question, self._phase = None, "dance"
                        self._enter(protocol.AGENT_DANCING, start)
                else:
                    return
            elif state == protocol.AGENT_DANCING:
                events = [(since + self.dance_time, "end")]
                if self.stop_after is not None:
                    events.append((since + self.stop_after, "robot"))
                if self.on_link_loss == protocol.ON_LINK_LOSS_STOP:
                    events.append((self._silence_start() + self.link_loss_timeout, "link"))
                at, kind = min(events)
                if now < at:
                    return
                if kind == "end":
                    self._finish("completed", "", at, danced=True)
                elif kind == "robot":
                    self._finish("stopped", "[tracking] the robot left its reference", at, danced=True)
                else:
                    self._finish("interrupted", "interrupted", at, danced=True, cause=protocol.STOP_LINK_LOSS)
            else:
                return

    def _status(self, controller: bool) -> dict:
        return {
            protocol.FIELD_CHALLENGE: self._verifier.challenge(),
            "name": self.name if self.reported_name is None else self.reported_name,
            "state": self._state,
            protocol.FIELD_CONTROLLER: controller,
            "enable_motion": self.enable_motion,
            "on_link_loss": self.on_link_loss,
            "link_loss_timeout": self.link_loss_timeout,
            "config": {
                "bundle": f"dance_fake_{self.model_version}",
                "contract_sha256": self.contract_sha256,
                "task": "Rby1Lab-Dance-RBY1-M (playback)",
                "model_version": self.model_version,
                "mode": self.mode if self.enable_motion else "dry-run",
                "speed_scale": self.speed_scale,
                "start_time": self.start_time,
                "use_base": True,
                "stage_half_size": list(self.stage_half_size),
                "motion_duration_s": self.motion_duration,
                "robot_model_version_stated": None,
            },
            "question": self._question,
            "phase": self._phase,
            "show_id": self._show_id,
            "start_time": self._go["time"] if self._go is not None else None,
            "time": self.now(),
            "heartbeat_age": self._verifier.heartbeat_age(),
            "child": dict(self._child),
            "last_result": self._last_result,
            "log": self._log[-20:],
        }

    # ------------------------------------------------------------------ the HTTP API

    def _fronted(self, handler):
        """``handler`` behind the device a test may have put in front of the agent (``forge``, ``replay``)."""

        def handle(request: Request):
            self._in_front.headers = None
            if request.path in self.forge:
                status, body = self.forge[request.path]
                self._in_front.headers = {}
                with self._lock:
                    self.requests.append(RecordedRequest(request.method, request.path, {}, self.now(), status))
                return status, body, None
            if request.path in self.replay:
                old = self.replay[request.path]
                self._in_front.headers = dict(old.headers)
                with self._lock:
                    self.requests.append(RecordedRequest(request.method, request.path, {}, self.now(), old.status))
                return old.status, old.body, "application/json"
            return handler(request)

        return handle

    def _answer_headers(self, request: Request, status: int, body: bytes) -> dict:
        """Sign an answer as an agent does (``show_agent.AgentApi.answer_headers``), unless a device in front
        of the agent made the answer: that one leaves as the device has it."""
        headers = getattr(self._in_front, "headers", None)
        self._in_front.headers = None
        if headers is not None:
            return headers
        if self.unsigned:
            return {}
        with self._lock:
            verifier = self._verifier
        headers = verifier.answer_headers(request.method, request.target, request.headers, request.body, status, body)
        version = self.protocol_version
        if version is not None:
            if version == 0:
                del headers[protocol.HEADER_PROTOCOL]
            else:
                headers[protocol.HEADER_PROTOCOL] = str(version)
            if protocol.HEADER_ANSWER_MAC in headers:
                # the version an answer states is part of what its agent signs
                request_mac = request.header(protocol.HEADER_MAC)
                signature = protocol.answer_mac(self._key, verifier.agent, request_mac, status, body, version)
                headers[protocol.HEADER_ANSWER_MAC] = signature
        if protocol.HEADER_ANSWER_MAC in headers:
            with self._lock:
                self.sent.append(SentAnswer(request.method, request.path, status, bytes(body), dict(headers)))
        return headers

    def _hold_if_silent(self, request: Request) -> None:
        """Keep a request from the agent when the test scripted that: a silent agent, a path that hangs, a path
        that is answered by something else. What is answered in the agent's place is not signed."""
        held = self.hang_time if self._silent.is_set() else self.hold.get(request.path)
        if held is not None:
            with self._lock:
                self.requests.append(RecordedRequest(request.method, request.path, {}, self.now(), 0))
            self._released.wait(held)
            self._in_front.headers = {}
            raise HttpError(503, "the fake agent is silent")
        if request.path in self.refuse:
            status, message = self.refuse[request.path]
            with self._lock:
                self.requests.append(RecordedRequest(request.method, request.path, {}, self.now(), status))
            self._in_front.headers = {}
            raise HttpError(status, message)
        if request.path in self.delay:
            self._closed.wait(self.delay[request.path])

    def _record(self, request: Request, received: float, status: int, session: str | None = None) -> None:
        try:
            body = request.json()
        except HttpError:
            body = {}
        self.requests.append(
            RecordedRequest(request.method, request.path, body, received, status, session, dict(request.headers))
        )

    def _refuse(self, request: Request, received: float, error: protocol.ProtocolError):
        self._record(request, received, error.status)
        return error.status, error.reply(), None

    def _time(self, request: Request):
        self._hold_if_silent(request)
        inbound, outbound = self.network_delay
        if inbound and self._advance_clock is not None:
            self._advance_clock(inbound)
        t_receive = self.now()
        with self._lock:
            self._record(request, t_receive, 200)
        t_send = self.now()
        nonce = request.query.get(protocol.QUERY_TIME_NONCE)
        version = protocol.PROTOCOL_VERSION if self.protocol_version is None else self.protocol_version
        try:
            reply = protocol.signed_time_reply(self._key, self.name, nonce, t_receive, t_send, version=version)
        except protocol.ProtocolError as error:
            return error.status, error.reply(), None
        if outbound and self._advance_clock is not None:
            self._advance_clock(outbound)
        if self.time_shift:
            reply[protocol.FIELD_T_RECEIVE] += self.time_shift
            reply[protocol.FIELD_T_SEND] += self.time_shift
        return 200, reply, None

    def _session(self, request: Request):
        self._hold_if_silent(request)
        with self._lock:
            now = self.now()
            self._advance(now)
            try:
                verified = self._verifier.open_session(
                    request.method,
                    request.target,
                    request.headers,
                    request.body,
                    agent_idle=self._state in protocol.AGENT_FREE_STATES,
                )
            except protocol.ProtocolError as error:
                return self._refuse(request, now, error)
            self._record(request, now, 200, verified.session)
            return 200, {**self._status(verified.controller), protocol.FIELD_SESSION: verified.session}, None

    def _plain(self, request: Request):
        """A heartbeat or a status question: any session gets the status."""
        self._hold_if_silent(request)
        answer = self._plain_answer(request)
        if request.method == "POST" and self.heartbeat_answers_lost and self.heartbeat_answers_lost.pop(0):
            self._in_front.headers = {}
            raise HttpError(503, "the answer of the fake agent is lost")
        return answer

    def _plain_answer(self, request: Request):
        with self._lock:
            now = self.now()
            # the silence rules look at the heartbeats before this one
            self._advance(now)
            try:
                verified = self._verifier.verify(request.method, request.target, request.headers, request.body)
            except protocol.StaleChallengeError as error:
                if request.method != "POST" or error.sender is None:
                    return self._refuse(request, now, error)
                # as an agent answers a heartbeat whose challenge ran out: the refusal carries the status
                self._record(request, now, error.status, error.sender.session)
                status = self._status(error.sender.controller)
                del status[protocol.FIELD_CHALLENGE]
                return error.status, {**error.reply(), protocol.FIELD_STATUS: status}, None
            except protocol.ProtocolError as error:
                return self._refuse(request, now, error)
            self._record(request, now, 200, verified.session)
            if verified.controller and request.method == "POST":
                self._take_repeated_go(request, now)
            return 200, self._status(verified.controller), None

    def _take_repeated_go(self, request: Request, now: float) -> None:
        """A heartbeat that repeats the GO (under ``go``) is the GO for an agent that is still armed for that
        show, i.e. whose GO request was lost."""
        try:
            go = request.json().get("go")
        except HttpError:
            return
        if not isinstance(go, dict) or self._made_before_a_stop(protocol.PATH_GO, go):
            return
        if self._state == protocol.AGENT_ARMED and go.get("show_id") == self._show_id:
            self._apply(protocol.PATH_GO, go, now)

    def _made_before_a_stop(self, path: str, message: object) -> bool:
        """Whether a start command carries a stop mark that is older than a stop of the same console this agent
        has followed: the real agent refuses such a command (``Supervisor.submit``)."""
        mark = protocol.stop_mark(message)
        if (
            mark is None
            or not self.keeps_stop_marks
            or path
            not in (
                protocol.PATH_CHECK,
                protocol.PATH_PREPARE,
                protocol.PATH_ARM,
                protocol.PATH_GO,
            )
        ):
            return False
        return mark.stops < self._followed_stops.get(mark.console, 0)

    def _stop_request(self, request: Request):
        self._hold_if_silent(request)
        with self._lock:
            now = self.now()
            self._advance(now)
            try:
                verified = self._verifier.verify_stop(request.method, request.target, request.headers, request.body)
            except protocol.ProtocolError as error:
                return self._refuse(request, now, error)
            self._record(request, now, 200, verified.session)
            mark = protocol.stop_mark(request.body)
            if mark is not None:
                self._followed_stops[mark.console] = max(mark.stops, self._followed_stops.get(mark.console, 0))
            if self._child["alive"]:
                if self.ignore_stop:
                    self._child.update(stop_cause=protocol.STOP_OPERATOR, stuck=True)
                else:
                    danced = self._state == protocol.AGENT_DANCING
                    self._finish("interrupted", "interrupted", now, danced=danced, cause=protocol.STOP_OPERATOR)
            return 200, self._status(verified.controller), None

    def _command(self, request: Request):
        self._hold_if_silent(request)
        with self._lock:
            now = self.now()
            self._advance(now)
            try:
                verified = self._verifier.verify(
                    request.method, request.target, request.headers, request.body, controller_only=True
                )
                if request.path in self.stale:
                    raise protocol.StaleChallengeError(
                        "The fake agent calls this challenge stale.", challenge=self._verifier.challenge()
                    )
            except protocol.ProtocolError as error:
                return self._refuse(request, now, error)
            message = request.json()
            code = "refused"
            if self._made_before_a_stop(request.path, message):
                code, status = "stopped", 409
                problem = "This console asked for a stop after it made this command; the command was not carried out."
            else:
                status, problem = self._apply(request.path, message, now)
            self._record(request, now, status, verified.session)
            lost = self.lost_answers.get(request.path)
        if lost is not None:
            self._closed.wait(lost)
            self._in_front.headers = {}
            raise HttpError(503, "the answer of the fake agent is lost")
        with self._lock:
            if problem is not None:
                refusal = {protocol.FIELD_ERROR: code, protocol.FIELD_MESSAGE: problem}
                return status, {**refusal, protocol.FIELD_CHALLENGE: self._verifier.challenge()}, None
            return 200, self._status(verified.controller), None

    def _apply(self, path: str, message: dict, now: float) -> tuple[int, str | None]:
        """Carry out one controller command; returns the status and, for a refusal, its reason."""
        state = self._state
        free = state in protocol.AGENT_FREE_STATES
        if path in self.fail:
            return self.fail[path]
        if path == protocol.PATH_CHECK:
            if not free:
                return 409, f"The agent is {state}; a check needs IDLE or DONE."
            self._spawn(protocol.AGENT_CHECKING, now, check=True)
        elif path == protocol.PATH_PREPARE:
            if message.get("confirmed") is not True:
                return 400, "Prepare needs the operator's confirmation."
            if not free:
                return 409, f"The agent is {state}; Prepare needs IDLE or DONE."
            self._spawn(protocol.AGENT_PREPARING, now, check=False)
        elif path == protocol.PATH_ARM:
            if state != protocol.AGENT_READY or not isinstance(message.get("show_id"), str):
                return 409, f"The agent is {state}; Arm needs READY and a show id."
            self._show_id = message["show_id"]
            self._enter(protocol.AGENT_ARMED, now)
        elif path == protocol.PATH_DISARM:
            if state == protocol.AGENT_ARMED:
                self._show_id = None
                self._enter(protocol.AGENT_READY, now)
            # without an arm there is nothing to do, and that is no refusal
        elif path == protocol.PATH_CANCEL:
            if state not in (protocol.AGENT_READY, protocol.AGENT_ARMED):
                return 409, f"The agent is {state}; Cancel needs READY or ARMED."
            self._finish("declined", "start cancelled", now)
        elif path == protocol.PATH_GO:
            start = message.get("time")
            if state != protocol.AGENT_ARMED or message.get("show_id") != self._show_id:
                return 409, f"The agent is {state}; GO needs ARMED and the show id of the arm."
            if not isinstance(start, (int, float)) or not self.go_window[0] <= start - now <= self.go_window[1]:
                return 409, f"The start time is not {self.go_window[0]:g} to {self.go_window[1]:g} s ahead."
            self._go = {"time": float(start), "info": dict(message.get("info") or {})}
            self._phase = "countdown"
            self._enter(protocol.AGENT_COUNTDOWN, now)
        return 200, None


class SlowDevice:
    """A device on the network path to the fake agent at ``agent_port``; a console is given the device's
    :attr:`address` as the agent's. It holds no key.

    Every request is passed on to the agent and the agent's answer back, except the requests for a path in
    :attr:`trickle`: those do not reach the agent, and the device answers them itself with the beginning of an
    answer and then one byte every ``pause`` seconds [real time] for as long as the path is listed, so that
    the connection never falls silent for long and the answer never ends. When the path is taken off the list
    the device closes those connections. :attr:`seen` holds ``(time.monotonic(), path)`` of every request that
    arrived at the device.
    """

    def __init__(self, agent_port: int, pause: float = 0.05):
        self.agent_port = agent_port
        self.pause = pause
        self.trickle: set[str] = set()
        self.seen: list[tuple[float, str]] = []
        self._closed = threading.Event()
        self._sockets: list[socket.socket] = []
        self._listener = socket.socket()
        self._listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._listener.bind((HOST, 0))
        self._listener.listen(64)
        self.port = self._listener.getsockname()[1]
        threading.Thread(target=self._accept, name=f"show-http-device-{self.port}", daemon=True).start()

    @property
    def address(self) -> str:
        """``HOST:PORT`` as a preset names an agent."""
        return f"{HOST}:{self.port}"

    def requests(self, path: str) -> list[float]:
        """``time.monotonic()`` of every request for ``path`` that arrived at the device."""
        return [at for at, seen in list(self.seen) if seen == path]

    def close(self) -> None:
        self._closed.set()
        for connection in [self._listener, *self._sockets]:
            with contextlib.suppress(OSError):
                connection.close()

    def _accept(self) -> None:
        while not self._closed.is_set():
            try:
                console, _ = self._listener.accept()
            except OSError:
                return
            self._sockets.append(console)
            threading.Thread(
                target=self._serve, args=(console,), name=f"show-http-device-{self.port}", daemon=True
            ).start()

    @staticmethod
    def _message(connection: socket.socket, buffer: bytearray) -> bytes | None:
        """One HTTP message (head and ``Content-Length`` bytes of body) as it is on the wire; None when the
        other side closed."""
        while b"\r\n\r\n" not in buffer:
            chunk = connection.recv(65536)
            if not chunk:
                return None
            buffer += chunk
        end = buffer.index(b"\r\n\r\n") + 4
        for line in bytes(buffer[:end]).split(b"\r\n")[1:]:
            name, _, value = line.partition(b":")
            if name.strip().lower() == b"content-length":
                end += int(value.strip())
        while len(buffer) < end:
            chunk = connection.recv(65536)
            if not chunk:
                return None
            buffer += chunk
        message = bytes(buffer[:end])
        del buffer[:end]
        return message

    def _serve(self, console: socket.socket) -> None:
        agent = None
        from_console, from_agent = bytearray(), bytearray()
        try:
            console.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            while not self._closed.is_set():
                raw = self._message(console, from_console)
                if raw is None:
                    return
                path = raw.split(b"\r\n", 1)[0].decode().split(" ")[1].partition("?")[0]
                self.seen.append((time.monotonic(), path))
                if path in self.trickle:
                    console.sendall(b"HTTP/1.1 200 OK\r\nX-Pad: ")
                    while path in self.trickle and not self._closed.wait(self.pause):
                        console.sendall(b"a")
                    return
                if agent is None:
                    agent = socket.create_connection((HOST, self.agent_port), timeout=10.0)
                    agent.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    self._sockets.append(agent)
                agent.sendall(raw)
                answer = self._message(agent, from_agent)
                if answer is None:
                    return
                console.sendall(answer)
        except OSError:
            return
        finally:
            for connection in (console, agent):
                if connection is not None:
                    with contextlib.suppress(OSError):
                        connection.close()


class FakeStage:
    """Fake agents, a preset that names them and a conductor, on one simulated clock.

    ``agents`` maps each robot name to the options of its :class:`FakeAgent`; the keys ``expect`` (what the preset
    expects of the robot: ``model_version``, ``contract_sha256``), ``start_offset`` and ``position`` go into the
    robot's preset entry instead. ``agent_name`` is the agent's ``--name`` when it is not the robot's name in the
    preset (such an agent refuses every request of this console), and ``reported_name`` the name its status
    carries when that is not the name it signs with.
    Further keywords are keys of the preset. The conductor is driven by hand (``start(by_hand=True)``): it has
    the threads that send its stops, which run in real time, and no others; :meth:`run` lets time pass.
    """

    def __init__(self, tmp_path, agents: dict[str, dict], *, timing=None, with_audio=None, attach=True, **preset):
        self.clock = FakeClock()
        self.tmp_path = tmp_path
        self.conductors: list[ShowConductor] = []
        """Every conductor made for this stage; :meth:`close` closes them all."""
        self.agents: dict[str, FakeAgent] = {}
        robots = []
        for name, options in agents.items():
            options = dict(options)
            entry = {key: options.pop(key) for key in ("expect", "start_offset", "position") if key in options}
            agent_name = options.pop("agent_name", name)
            reported_name = options.pop("reported_name", None)
            agent = FakeAgent(KEY, agent_name, now=self.clock.now, advance=self.clock.advance, **options).start()
            agent.reported_name = reported_name
            self.agents[name] = agent
            robot = {"name": name, "agent": agent.address, **entry.pop("expect", {}), **entry}
            robots.append(robot)
        raw = {"schema_version": 1, "name": "expo", "audio": None, "lead_time": 10.0, "robots": robots, **preset}
        if raw["audio"] is not None:
            (tmp_path / raw["audio"]["file"]).write_bytes(b"RIFF fake wave")
        self.preset = parse_show_preset(raw, tmp_path / "expo.json")
        self.timing = timing or ConductorTiming()
        self.conductor = self.new_conductor(with_audio=with_audio)
        # False leaves the attaching to the pages of a console under test
        self.conductor.set_operator_attached(attach)
        self.conductor.poll_all()

    def new_conductor(self, key: bytes = KEY, with_audio=None, log_root=None) -> ShowConductor:
        """A further console for the same robots, e.g. one with another key or the second console of a test."""
        conductor = ShowConductor(
            self.preset,
            connect_agents(self.preset, key, self.timing, now=self.clock.now),
            with_audio=with_audio,
            now=self.clock.now,
            log_root=log_root or self.tmp_path / "shows_log",
            timing=self.timing,
        )
        self.conductors.append(conductor)
        conductor.start(by_hand=True)
        return conductor

    def run(self, seconds: float, step: float = 0.25) -> None:
        """Let ``seconds`` pass as the conductor's threads would see them: a status round and the rules each step."""
        for _ in range(int(round(seconds / step))):
            self.clock.advance(step)
            self.conductor.poll_all()
            self.conductor.tick()

    def prepare_all(self) -> None:
        for name in self.agents:
            self.conductor.prepare(name, confirmed=True)

    def to_countdown(self) -> float:
        self.prepare_all()
        self.conductor.arm()
        return self.conductor.go()

    def state(self) -> dict:
        return self.conductor.state()

    def row(self, name: str) -> dict:
        return next(robot for robot in self.state()["robots"] if robot["name"] == name)

    def show_log(self) -> dict:
        return json.loads(Path(self.state()["show"]["log"]).read_text())

    def close(self) -> None:
        for conductor in self.conductors:
            conductor.close()
        for agent in self.agents.values():
            agent.close()
