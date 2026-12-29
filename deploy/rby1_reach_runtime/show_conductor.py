# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The conductor of a dance show: the state machine of the show console on the operator PC.

A show is one or several robots that start a dance at the same instant, usually with music the operator PC plays.
Each robot has a show agent on its user PC (``show_agent.py``); the conductor talks to the agents and decides, for
all of them together, when the show may be armed, when it starts and when everything is stopped:

``SETUP`` (robots not all ready) -> ``READY`` -> ``ARMED`` -> ``COUNTDOWN`` -> ``RUNNING`` -> ``FINISHED``

* **Robot table.** Every robot is asked for its status four times a second. While an operator is attached (a page
  with an open event stream, or the text mode) the question is the signed heartbeat an agent needs to keep going;
  without an operator no heartbeat is sent, and an armed, counting or dancing agent acts on the silence by its own
  rules. A robot is ready when its agent answers, obeys this console, reports what the preset expects of it and
  waits for its start.
* **Arm.** The clock of every agent is measured (:mod:`.show_clock`); a clock that is not known well enough keeps
  the show from being armed. Armed agents fall back by themselves after a minute.
* **GO.** The clocks are measured again, the start is set to ``T0 = now + lead time`` on the console's clock, and
  every agent is given its own start ``T0 + start_offset`` converted to its clock. If one agent does not take the
  GO, all robots are stopped. With music, the page must confirm that the song is scheduled before
  ``T0 - 2 s``; otherwise all robots are stopped before the first of them starts.
* **During the show.** A robot that stops, or that cannot be reached any more, stops the others too, unless the
  preset says ``on_robot_stop: continue`` (accepted only for stages that do not overlap). A robot's silence is
  counted in the time the console itself ran: a console that was suspended has asked nothing meanwhile.
* **Stop.** :meth:`ShowConductor.stop_all` sends every agent a stop on connections and threads of its own: no
  slow or dead robot delays the stop of another one. The threads are there from :meth:`ShowConductor.start` on
  and wait; a stop starts none, because a process at the limit of its threads or memory could not. A stop that
  is not confirmed is never given up: it is sent again four times a second, on a new connection and on the
  session's, until the agent answers it or reports that no dance process is left. Until then that robot gets no
  heartbeat (its agent then stops it by its own link-loss rule), it takes no Check and no Prepare, and the show
  cannot be armed. Only an answer the agent signed for that very request confirms anything
  (:class:`AgentClient`); and a robot whose agent answered the stop but still reports the same dance process
  when that process must be gone has its stop opened again. A Check, Prepare, Arm or GO that was called before
  a stop and had not left by then is not sent after it.
* **After the show.** The clocks are measured once more (how far they drifted apart), and the show log
  ``shows_log/<time>_<name>/show.json`` is written with a table of how well the starts were kept.

Nothing in this module listens on a socket. The agents are reached through objects with the methods of
:class:`AgentLink`; :class:`AgentClient` is the one that speaks HTTP, and tests may give others. All times are read
from one injected clock, and the time-driven rules run in :meth:`ShowConductor.tick`, so the logic can be driven
step by step; :meth:`ShowConductor.start` starts the threads that do so in real time.

Standard library only: this module runs on the operator PC.
"""

from __future__ import annotations

import contextlib
import datetime
import json
import math
import os
import queue
import secrets
import tempfile
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from . import show_protocol as protocol
from .show_clock import ClockEstimate, local_clock, measure_offset
from .show_http import HttpClientError, JsonHttpClient, UnverifiedAnswerError, request_once
from .show_preset import (
    ON_ROBOT_STOP_CONTINUE,
    ShowPreset,
    ShowPresetError,
    Venue,
    calibration_time,
    continue_problems,
    expectation_problems,
    load_venue,
    parse_venue,
    save_venue,
)

SHOW_LOG_SCHEMA_VERSION = 1
SHOW_LOG_ROOT = "shows_log"
"""Default directory of the show logs, relative to where the console is started."""
SHOW_LOG_FILE = "show.json"

STOP_GO_FAILED = "go_failed"
"""Stop cause: an agent did not take the GO, so no robot may start."""
STOP_AUDIO_NOT_SCHEDULED = "audio_not_scheduled"
"""Stop cause: the page did not confirm the scheduled music in time."""
STOP_ROBOT_STOPPED = "robot_stopped"
"""Stop cause: one robot of the show stopped, and the preset stops the others then."""
STOP_ROBOT_LOST = "robot_lost"
"""Stop cause: one robot of the show does not answer any more, and the preset stops the others then."""
STOP_CONSOLE_EXIT = "console_exit"
"""Stop cause: the console itself is ending (Ctrl-C, a closed terminal)."""

STOP_NOT_CONFIRMED = (
    "its stop is not confirmed: the stop is sent again until its agent answers or reports no dance process, and"
    " the robot gets no heartbeat until then"
)
"""The problem of a robot whose stop no agent answered yet."""

STOP_OPEN_AGAIN = (
    "its stop is open again: its agent answered the stop but still reports the dance process that was to end;"
    " the stop is sent again until its agent reports that process gone, and the robot gets no heartbeat until then"
)
"""The problem of a robot whose stop was opened again. It is another text than :data:`STOP_NOT_CONFIRMED`,
because here an answer to the stop closes nothing: the answer is what the robot's status contradicted."""

STOPS_NOT_SENT = (
    "this console sends no stop: its conductor has ended or was not started. Use the robot's emergency stop if"
    " it still moves"
)
"""Why a stop asked of a conductor without its threads is not confirmed: nobody is there to send it."""

NOT_THIS_CONSOLES_ROBOT = (
    "this console cannot command or stop this robot: name mismatch or another key (its agent refuses what this"
    " console signs; the robot's name in the preset must be the agent's --name, and both must hold the same key"
    " file)"
)
"""What the operator is told of a robot whose agent answers 401. Every request is signed with the key for the
robot's name, a stop included, and the refusal does not say which of the two differs."""

STOP_RESULT_PENDING = "pending"
"""A robot's stop: the first attempt is under way."""
STOP_RESULT_STOPPED = "stopped"
"""A robot's stop: its agent answered the stop, or reported afterwards that no dance process is left."""
STOP_RESULT_UNCONFIRMED = "unconfirmed"
"""A robot's stop: no attempt was answered so far. The attempts go on, and the robot gets no heartbeat."""

OUTCOME_COMPLETED = "completed"
"""Outcome of a dance run that reached its end, as an agent reports it; every other outcome is a robot that
stopped."""

MAX_AUDIO_LOG_ENTRIES = 4000
"""Entries of the page's audio log kept per show; one a second covers a song of an hour."""
MAX_EVENT_LINES = 200
"""Lines of the conductor's own log kept in memory."""
STATE_LOG_LINES = 40
"""Lines of that log a state carries."""


class ConductorError(Exception):
    """A command of the operator that the conductor does not carry out, or a conductor that cannot start; the
    text says why, for the operator."""


class AgentError(Exception):
    """An agent gave no usable answer (``status`` None) or a request was refused (``status``).

    ``verified`` says whose refusal it is. True: the agent's own, signed for the request; ``code`` is its error
    code, ``reply`` its body and the message its words. False: an answer with that status came that the agent
    did not sign (a device on the network, or an agent that could not check the request, as with another key or
    robot name); nothing but the status is taken from it, so ``code`` and ``reply`` are None and the message is
    the console's (:func:`unsigned_refusal_text`). Nothing may be decided on such a refusal that would not be
    decided on no answer at all.

    ``sent`` is False when the request this error is about never left: what failed came before it (no session,
    no challenge, the connection busy with another request), so the agent cannot carry it out later.
    """

    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        code: str | None = None,
        sent: bool = True,
        verified: bool = False,
        reply: dict | None = None,
    ):
        super().__init__(message)
        self.status = status
        self.code = code
        self.sent = sent
        self.verified = verified
        self.reply = reply

    def not_sent(self) -> AgentError:
        """This error as the reason why a request that was to follow did not leave (``sent`` False)."""
        return AgentError(
            str(self), status=self.status, code=self.code, sent=False, verified=self.verified, reply=self.reply
        )


_UNREADABLE_ANSWER = (AgentError, ValueError, TypeError, LookupError, AttributeError, ArithmeticError, RecursionError)
"""What reading an agent's answer can raise: no answer or a refusal, and every way an answer that is not what
an agent sends fails (the errors ``show_protocol.parse_agent_answer`` knows). The agent's MAC on an answer says
who sent it, not that it is well formed."""

NOT_THE_AGENTS_ANSWER = (
    "an answer came that its agent did not sign: a device on the network answered in its place, or the agent"
    " runs a version of the show software from before agents signed their answers"
)
"""Why an answer with the status 200 counts as no answer: it lacks the MAC that ties it to the robot's agent and
to the request. An agent that signs and speaks another protocol version is told apart from this
(``show_protocol.version_mismatch_text``)."""


def _own_text(error: BaseException) -> str:
    """The text of ``error``; empty when it has none, and when making it fails."""
    try:
        return str(error)
    except Exception:  # noqa: BLE001 - whatever the error's __str__ raises
        return ""


def _error_text(error: BaseException) -> str:
    """``error`` with its kind, for a line of the log or a robot's row. An error whose own text cannot be made
    still has a name: what reports a failure must not fail on it."""
    text = _own_text(error)
    return f"{type(error).__name__}: {text}" if text else type(error).__name__


def _mark_fields(mark: protocol.StopMark | None) -> dict:
    """The keys a stop mark adds to a body; none without a mark."""
    return mark.fields() if mark is not None else {}


def unsigned_refusal_text(status: int) -> str:
    """The console's words for a refusal the agent did not sign. They are the same whatever the answer says:
    its sender may be anybody, and the operator must not read a stranger's sentence as the agent's."""
    return (
        f"HTTP status {status}, not signed by the agent (it came from a device on the network, or from an agent"
        " that could not read or check the request)"
    )


class AgentLink(Protocol):
    """What the conductor needs of the connection to one agent. Every method raises :class:`AgentError`.

    What a method returns is the agent's own answer to the request the method sent: a link checks that (an
    :class:`AgentClient` by the MAC of every answer) and raises :class:`AgentError` without a status, as for no
    answer, when it cannot tell. The conductor decides on what a link returns (a stop that is confirmed, a robot
    that is armed, a dance process that is gone) and has no second check.
    """

    @property
    def has_session(self) -> bool:
        """Whether a session with the agent is open."""

    def open_session(self) -> dict:
        """Open a new session (``POST /session``) and return the agent's answer."""

    def status(self) -> dict:
        """The agent's status (``GET /status``)."""

    def heartbeat(self, message: Mapping) -> dict:
        """Send a heartbeat (``POST /heartbeat``) with the newest challenge this link holds and return the
        agent's status. Nothing else is sent for it. The status is the agent's answer whether the heartbeat
        counted for the agent or was refused as stale (the challenge it carried had run out): the refusal is
        signed and carries the status too, and the next heartbeat carries the challenge of that refusal. For
        "does the agent answer" both are an answer."""

    def command(self, path: str, message: Mapping) -> dict:
        """Send a command of the controller (``POST`` to one of the ``PATH_*``) and return the answer. The
        message of a start command carries the conductor's stop mark (``show_protocol.StopMark.fields``) and is
        sent as it is, also when it is sent a second time."""

    def exchange_time(self) -> Any:
        """One clock exchange (``GET /time``): the agent's answer as it came, for :meth:`check_time`. Nothing but
        the request happens here: the conductor reads its clock right before and right after the call."""

    def check_time(self, answer: Any) -> tuple[float, float]:
        """The agent's clock when the request of an exchange arrived and when the answer left [s], from what
        :meth:`exchange_time` returned; ``ValueError`` for an answer that is not this agent's own (its MAC is
        missing or wrong) or holds no two readings."""

    def stop(self, reason: str, mark: protocol.StopMark | None = None) -> dict:
        """Stop the robot (``POST /stop``) on a connection of its own, without waiting behind any other request
        to this agent. ``mark`` goes into the body: the agent carries out no start command of this console that
        is older than it."""

    def stop_in_session(self, reason: str, mark: protocol.StopMark | None = None) -> dict:
        """The same stop on the session's connection, the one the heartbeats travel on: it still arrives when
        the agent's host takes no new connection. It may wait behind a request that is under way."""

    def close(self) -> None:
        """Close the connections, without waiting: a request that is under way on one of them ends at once, as
        one without an answer. The conductor closes its links first when it ends, and waits for no request."""


MAX_ANSWER_DEPTH = 16
"""Deepest nesting of an agent's answer the console reads; a real status has about five levels."""
MAX_ANSWER_INTEGER = 2**53
"""Largest integer of an agent's answer the console reads: beyond it a float no longer holds every integer, and
an integer of hundreds of digits can neither become a float nor be written into a state for the page."""
MAX_ANSWER_TEXT = 300
"""Characters of an agent's own words (an error message) that go into a message for the operator."""


def checked_answer(value: Any, depth: int = 0) -> Any:
    """``value`` of an agent's answer as the console keeps it; ``ValueError`` for what no agent sends.

    The agent's MAC says who answered, not that the answer is one this console can use: an agent of another
    version, or a link of a test, answers what it likes. What is kept must be safe to walk, to compare, to turn
    into floats and to write as JSON for the page and the show log: at most :data:`MAX_ANSWER_DEPTH` levels,
    integers up to :data:`MAX_ANSWER_INTEGER`, and a number that is not finite becomes None.
    """
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int):
        if abs(value) > MAX_ANSWER_INTEGER:
            raise ValueError("it holds an integer beyond what an agent reports")
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if depth >= MAX_ANSWER_DEPTH:
        raise ValueError(f"it is nested deeper than {MAX_ANSWER_DEPTH} levels")
    if isinstance(value, dict):
        return {str(key): checked_answer(item, depth + 1) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [checked_answer(item, depth + 1) for item in value]
    raise ValueError(f"it holds a {type(value).__name__}")


def _checked_object(answer: Any) -> dict:
    if not isinstance(answer, dict):
        raise ValueError(f"it is a {type(answer).__name__}, not a JSON object")
    return checked_answer(answer)


def _own_words(value: Any) -> str | None:
    """A text of an agent's answer for a message to the operator, cut to a line's length; None for no text."""
    if not isinstance(value, str) or not value:
        return None
    return value if len(value) <= MAX_ANSWER_TEXT else value[:MAX_ANSWER_TEXT] + "..."


class AgentClient:
    """:class:`AgentLink` over HTTP: one signed session with the show agent ``agent`` at ``host:port``.

    ``agent`` is the robot's name in the preset: every request is signed for it, and an agent of another name
    refuses them all, a stop included. The session's requests share one keep-alive connection and are signed at
    the moment they are sent, so their counters reach the agent in order. The clock exchanges have a connection
    of their own, so a measurement never waits behind a heartbeat, and :meth:`stop` opens a new connection each
    time.

    A request that starts something (a session, a check, Prepare, Arm, GO) carries the agent's newest challenge:
    the client keeps the last one of the agent's answers with the time it arrived (``now``, the console's
    clock), asks for the status first when that one is older than ``show_protocol.CHALLENGE_REFRESH``, and
    sends the request once more when the agent answers that the challenge is stale. An agent that got such a
    request without answering may therefore still carry it out for ``show_protocol.CHALLENGE_LIFETIME``, and
    never later. A heartbeat carries the held challenge too, whatever its age, and nothing is asked or sent
    again for it: the answer to each heartbeat brings the challenge of the next, also the agent's refusal of a
    stale one, which :meth:`heartbeat` returns the status of.

    Time limits. ``timeout`` (commands, a session), ``poll_timeout`` (status, heartbeat, clock exchange) and
    ``stop_timeout`` (a stop) each limit a whole request, from the call to the complete answer
    (``show_http.JsonHttpClient``): no method here returns or raises later than its limit, whatever the agent
    or a device on the way does with the connection.

    Answers. Every connection of the client asks the signer whether an answer is the agent's own
    (``RequestSigner.check_answer``: the answer MAC), before any method here sees it. An answer with the status
    200 that is not counts as no answer (:data:`NOT_THE_AGENTS_ANSWER`, an :class:`AgentError` without a
    status), so whatever follows from a missing answer follows: a stop stays unconfirmed and is sent again, a
    robot shows as not answering. A refusal that is not signed (an agent answers a wrong MAC with 401 before it
    can sign) is reported with its status and the console's own words (:func:`unsigned_refusal_text`), and
    nothing is taken from it: no error code, no challenge, no word that the session is gone or that a command
    should be sent again. The connection such an answer came on is closed.

    Version. An agent states its protocol version in every answer, and the answer's MAC covers it. The answer
    of an agent of another version than ``show_protocol.PROTOCOL_VERSION`` is not used: the method raises
    :class:`AgentError` with the code ``show_protocol.ERROR_PROTOCOL`` and the words of
    ``show_protocol.version_mismatch_text``, so such a robot never shows a status, is never ready and cannot be
    armed, and :meth:`check_time` takes no clock reading from it. The two stops are the exception: a stop the
    agent answered is answered, whatever version the agent speaks. Those words are only ever said of a version
    the agent signed: an answer whose version header was changed on the way fails the answer check like any
    answer the agent did not sign, and a request whose version header was changed is answered by the agent
    with its unsigned 401, a stop included (the other stop attempts go on).
    """

    def __init__(
        self,
        host: str,
        port: int,
        key: bytes,
        *,
        agent: str,
        timeout: float = 2.0,
        poll_timeout: float = 0.5,
        stop_timeout: float = 1.0,
        now: Callable[[], float] = local_clock,
    ):
        self.host = host
        self.port = port
        self._timeout = timeout
        self._poll_timeout = poll_timeout
        self._stop_timeout = stop_timeout
        self._signer = protocol.RequestSigner(key, agent=agent)
        self._challenges = protocol.ChallengeCache(now=now)
        self._client = JsonHttpClient(host, port, timeout=timeout, answer_check=self._is_the_agents)
        # a clock exchange is not a signed request: its answer carries its MAC in the body (check_time)
        self._clock_client = JsonHttpClient(host, port, timeout=poll_timeout)

    @property
    def has_session(self) -> bool:
        return self._signer.session is not None

    def open_session(self) -> dict:
        try:
            reply = self._session_request()
        except AgentError as error:
            if error.code != protocol.ERROR_STALE:
                raise
            # a console without a challenge, or with one of before the agent's last start, gets one to use with
            # this refusal: once more with it
            reply = self._session_request()
        try:
            self._signer.adopt(reply)
        except ValueError as error:
            raise AgentError("the agent's answer to a session request holds no session id") from error
        return reply

    def status(self) -> dict:
        return self._signed("GET", protocol.PATH_STATUS, b"", self._poll_timeout)

    def heartbeat(self, message: Mapping) -> dict:
        # The held challenge as it is, also an old one or none: asking for a newer one first would put a second
        # request, and its time limit, between two heartbeats. The agent's refusal of a stale one brings the next.
        body = protocol.encode_body(self._challenges.attach(message))
        try:
            return self._signed("POST", protocol.PATH_HEARTBEAT, body, self._poll_timeout)
        except AgentError as error:
            # The agent's signed refusal of a stale heartbeat is its answer all the same: on a link that loses
            # answers it may be the only one in seconds, and whoever counts the agent's answers must not count
            # it as silence. ``reply`` is None for everything the agent did not sign.
            status = protocol.stale_heartbeat_status(error.reply)
            if status is None:
                raise
            return status

    def command(self, path: str, message: Mapping) -> dict:
        if path not in protocol.CHALLENGE_PATHS:
            # what calls a start off needs no challenge, and must not wait for one either
            return self._signed("POST", path, protocol.encode_body(message), self._timeout)
        try:
            return self._signed("POST", path, self._with_challenge(message), self._timeout)
        except AgentError as error:
            # the code is the agent's signed word or None: "stale" from anybody else sends nothing again
            if error.code != protocol.ERROR_STALE:
                raise
        # refused as stale, so not carried out: once more, signed anew with the challenge of the refusal
        return self._signed("POST", path, self._with_challenge(message), self._timeout)

    def exchange_time(self) -> tuple[str, dict, Mapping]:
        nonce, path = self._signer.time_request()
        try:
            status, reply, answer_headers = self._clock_client.exchange("GET", path, None, protocol.unsigned_headers())
        except HttpClientError as error:
            raise AgentError(str(error), sent=error.sent) from error
        # No answer to this request is signed as one: its two readings carry their MAC themselves (check_time).
        # So nothing else is read out of it, least of all a challenge or the word that the session is gone.
        if status != 200:
            raise AgentError(unsigned_refusal_text(status), status=status)
        try:
            # the headers go along for the version they state, which the MAC of the readings covers
            return nonce, protocol.parse_agent_answer(_checked_object, reply), answer_headers
        except protocol.MalformedAnswerError as error:
            raise AgentError(str(error)) from error

    def check_time(self, answer: tuple[str, dict, Mapping]) -> tuple[float, float]:
        nonce, reply, answer_headers = answer
        return self._signer.check_time_reply(nonce, reply, answer_headers)

    def stop(self, reason: str, mark: protocol.StopMark | None = None) -> dict:
        headers, body = self._signer.stop_request({"reason": reason, **_mark_fields(mark)})

        def send() -> tuple[int, dict, Mapping]:
            status, reply = request_once(
                self.host,
                self.port,
                "POST",
                protocol.PATH_STOP,
                body,
                headers,
                timeout=self._stop_timeout,
                answer_check=self._is_the_agents,
            )
            return status, reply, {}

        return self._answer(send, any_version=True)

    def stop_in_session(self, reason: str, mark: protocol.StopMark | None = None) -> dict:
        # the nonce makes it a new stop for the agent even if a later request of the session overtook it
        body = protocol.encode_body(
            {"reason": reason, **_mark_fields(mark), protocol.FIELD_NONCE: protocol.new_nonce()}
        )
        return self._signed("POST", protocol.PATH_STOP, body, self._stop_timeout, any_version=True)

    def close(self) -> None:
        """Close the connections. Never waits for a request that is under way: it fails at once instead."""
        self._client.close()
        self._clock_client.close()

    def _session_request(self) -> dict:
        headers, body = self._signer.session_request(self._challenges.challenge)
        return self._answer(
            lambda: self._client.exchange("POST", protocol.PATH_SESSION, body, headers, timeout=self._timeout)
        )

    def _with_challenge(self, message: Mapping) -> bytes:
        """Body of a command with the agent's newest challenge; the status is asked first when the held one
        arrived too long ago to be accepted for sure."""
        if not self._challenges.is_fresh():
            try:
                self.status()
            except AgentError as error:
                raise error.not_sent() from error
        return protocol.encode_body(self._challenges.attach(message))

    def _signed(self, method: str, path: str, body: bytes, timeout: float, *, any_version: bool = False) -> dict:
        def headers() -> dict[str, str]:
            return self._signer.headers(method, path, body)

        send_body = body if method == "POST" else None
        try:
            return self._answer(
                lambda: self._client.exchange(method, path, send_body, headers, timeout=timeout),
                any_version=any_version,
            )
        except protocol.NoSessionError as error:
            raise AgentError("no session with the agent yet", sent=False) from error

    def _is_the_agents(self, method, path, headers, status, answer_headers, answer) -> bool:
        """The answer check of every connection that carries signed requests (``show_http.AnswerCheck``)."""
        return self._signer.check_answer(method, path, headers, status, answer_headers, answer)

    def _answer(self, send: Callable[[], tuple[int, dict, Mapping]], *, any_version: bool = False) -> dict:
        """The JSON object of the agent's own answer with status 200 to a signed request; :class:`AgentError`
        for everything else, also for an answer that is not what the console can read.

        ``send`` returns the status, the body and the headers of an answer the agent signed for the request it
        sent, and raises for any other. An unsigned answer is no answer when its status is 200 or any other
        success, and a refusal of which only the status is kept otherwise. ``any_version``: the answer is used
        whatever protocol version the agent states (a stop).
        """
        try:
            status, reply, answer_headers = send()
        except UnverifiedAnswerError as error:
            if 200 <= error.status < 300:
                raise AgentError(f"{NOT_THE_AGENTS_ANSWER} ({error})") from error
            raise AgentError(unsigned_refusal_text(error.status), status=error.status) from error
        except HttpClientError as error:
            raise AgentError(str(error), sent=error.sent) from error
        # from here on the answer is the agent's own word, the version it states included (its MAC covers it)
        version = protocol.protocol_version(answer_headers)
        if version != protocol.PROTOCOL_VERSION and not any_version:
            raise AgentError(
                protocol.version_mismatch_text(version), status=status, code=protocol.ERROR_PROTOCOL, verified=True
            )
        try:
            reply = protocol.parse_agent_answer(_checked_object, reply)
        except protocol.MalformedAnswerError as error:
            raise AgentError(str(error)) from error
        fresh = self._challenges.remember(reply)
        if status == 200:
            return reply
        code = reply.get(protocol.FIELD_ERROR)
        code = code if isinstance(code, str) else None
        if code == protocol.ERROR_UNKNOWN_SESSION:
            # the agent was started again: the next round opens a new session, with a challenge of the new agent
            self._signer.forget()
            self._challenges.forget()
        elif code == protocol.ERROR_STALE and not fresh:
            # a refusal that names no challenge to use: the held one is worth nothing, ask for the status
            self._challenges.forget()
        message = _own_words(reply.get(protocol.FIELD_MESSAGE)) or _own_words(code) or f"HTTP status {status}"
        raise AgentError(message, status=status, code=code, verified=True, reply=reply)


def connect_agents(
    preset: ShowPreset,
    key: bytes,
    timing: ConductorTiming | None = None,
    *,
    now: Callable[[], float] = local_clock,
) -> dict[str, AgentClient]:
    """An :class:`AgentClient` for every robot of ``preset``, each signing for its robot's name. Nothing is sent
    yet. ``now`` is the console's clock, the one given to the conductor."""
    timing = timing or ConductorTiming()
    return {
        robot.name: AgentClient(
            robot.host,
            robot.port,
            key,
            agent=robot.name,
            timeout=timing.request_timeout,
            poll_timeout=timing.poll_timeout,
            stop_timeout=timing.stop_timeout,
            now=now,
        )
        for robot in preset.robots
    }


@dataclass(frozen=True)
class ConductorTiming:
    """The times of the conductor [s]. The defaults are the values of the wire protocol; tests shorten them."""

    heartbeat_period: float = protocol.HEARTBEAT_PERIOD
    """Time between two heartbeats to each agent while an operator is attached."""
    status_period: float = 1.0
    """Time between two status questions to each agent while no operator is attached."""
    tick_period: float = 0.05
    """Time between two runs of the time-driven rules (:meth:`ShowConductor.tick`)."""
    request_timeout: float = 2.0
    """Longest wait for an agent's answer to a command."""
    poll_timeout: float = 0.5
    """Longest wait for an agent's answer to a heartbeat, a status question or a clock exchange. Together with the
    heartbeat period it stays below the silence an armed agent accepts, so one heartbeat without an answer is
    followed by the next one in time."""
    stop_timeout: float = 1.0
    """Longest wait for an agent's answer to one stop request. An attempt that is not answered by then has
    failed, whatever became of its requests."""
    stop_period: float = 0.25
    """Time between the begins of two stop attempts to an agent whose stop is not confirmed. The attempts are
    spaced by time and not counted: a refused connection fails at once, and a stop must outlast such an outage."""
    stop_wait: float = 1.0
    """Longest time :meth:`ShowConductor.stop_all` waits for the agents' answers before it returns; the requests
    to the agents that did not answer yet go on in the background."""
    stop_contradiction: float = protocol.STOP_KILL_AFTER + 2.0
    """A robot whose agent answered the stop and still reports a dance process this long afterwards has its stop
    opened again. An agent kills a dance process that did not end ``show_protocol.STOP_KILL_AFTER`` after its
    stop, so a later report of one contradicts the answer."""
    clock_exchanges: int = protocol.CLOCK_EXCHANGES
    """Clock exchanges per robot in one measurement."""
    audio_deadline: float = protocol.AUDIO_SCHEDULED_DEADLINE
    """The page must have confirmed the scheduled music this long before the first robot starts."""
    arm_lifetime: float = protocol.ARM_LIFETIME
    """Time a show stays armed without a GO."""
    robot_silence_limit: float = protocol.LINK_LOSS_TIMEOUT_DEFAULT + 1.0
    """A robot of an armed, counting or running show that has not answered for this long counts as lost. The
    silence is counted in the time the console itself was awake (:attr:`silence_step_limit`)."""
    silence_step_limit: float = 2.0 * protocol.HEARTBEAT_PERIOD
    """The most that one round of the rules adds to the silence of a robot that has not answered since the
    round before, however long ago that round was. Two heartbeat periods, which is also the wait for one
    answer (:attr:`poll_timeout`): in that time a console that runs has asked the robot again, whether it
    answered or not, and its rules have come by many times (:attr:`tick_period`). A longer gap between two
    rounds means that the console itself did not run (a suspended or starved operator PC). What a robot did
    not answer then was never asked, except for the one question that was under way, so the gap counts as
    this much and no more. It is small against :attr:`robot_silence_limit`, so that one pause, however long,
    makes no robot a lost one that answered until the pause began; and it is not zero, so that a console that
    stalls again and again still finds a robot that is gone, after ``robot_silence_limit /
    silence_step_limit`` stalls at the latest."""
    results_timeout: float = protocol.STOP_KILL_AFTER + 3.0
    """Longest wait for the robots' results after the show before the show log is written without them."""
    log_rewrite_period: float = 1.0
    """Shortest time between two writes of a show log that still receives entries."""

    def status_limit(self, attached: bool) -> float:
        """Age beyond which a robot's last status no longer counts as an answer [s]."""
        return 2.0 * (self.heartbeat_period if attached else self.status_period) + self.poll_timeout

    @property
    def go_timeout(self) -> float:
        """Longest wait for the agents' answers to the GO [s]: the limit of the command and of the status
        question that may go before it for a new challenge. A GO without an answer by then has failed."""
        return self.request_timeout + self.poll_timeout

    @property
    def stop_workers(self) -> int:
        """Threads per robot that send a stop on a new connection: as many as requests can be under way at once
        when one attempt begins every :attr:`stop_period` and each request ends by :attr:`stop_timeout`, and one
        more for a request that is a moment late or the first attempt of the stop after one that was confirmed.
        The count holds because nothing but the pace begins an attempt: a stop that is asked for again while
        the robot's stop is being repeated begins none."""
        return math.ceil(self.stop_timeout / max(self.stop_period, 0.01)) + 1


@dataclass
class _Robot:
    """What the conductor knows of one robot, whatever the show."""

    spec: Any
    link: AgentLink
    status: dict | None = None
    status_order: int = 0
    """Order number of the request that fetched ``status``; see ``ShowConductor._next_order``."""
    status_time: float = -math.inf
    """Console clock when ``status`` arrived [s]."""
    error: str | None = None
    """Why the last question got no status, or None when it got one."""
    error_status: int | None = None
    error_code: str | None = None
    """The agent's own error code of that refusal; None for no answer and for a refusal nobody signed."""
    answered: bool = False
    """A status of the agent arrived since the last round of the rules."""
    silence: float = 0.0
    """Time the console was awake since the round of the rules that last found the robot ``answered`` [s]; see
    ``ShowConductor._count_silence``."""
    estimate: ClockEstimate | None = None
    estimate_time: float = -math.inf
    signature: tuple = ()
    """The parts of the robot's row whose change is worth an event to the page at once."""
    commanded: bool = False
    """A Check or Prepare of the operator is on its way to the robot: what the robot reports meanwhile is not
    held against a stop its agent answered before (``ShowConductor._hold_stop_answer_to_the_status``)."""


@dataclass
class _StopAttempt:
    """One attempt of a stop loop that is neither answered nor over yet."""

    deadline: float
    """``time.monotonic()`` at which the attempt has failed if no answer came [s]."""
    left: int
    """Requests of the attempt that have not ended."""


@dataclass
class _StopLoop:
    """One robot's stop, from the first request until it is confirmed. A robot has one at a time, however often
    a stop is asked for meanwhile."""

    cause: str
    began: float
    """Console clock of the request that began it [s]."""
    order: int
    """Order number of that request: only a status asked for later tells that no dance process is left."""
    entry: dict
    """The robot's row in every stop event since the loop began: ``result``, ``detail``, ``latency_s``,
    ``attempts``."""
    attempts: int = 0
    next_attempt: float = -math.inf
    """``time.monotonic()`` at which the next attempt is due [s]."""
    open: dict[int, _StopAttempt] = field(default_factory=dict)
    """The attempts that may still be answered in time, by their number."""
    problem: str = ""
    """Why the last request on a new connection failed, or else the last one on the session's."""
    refused: bool = False
    """Whether ``problem`` is the agent's own refusal (signed) and not a missing answer."""
    held_up: str = ""
    """Why no attempt could begin when the last one was due; empty when it did."""
    noted: bool = False
    done: bool = False
    answered_at: float | None = None
    """Console clock when the agent's answer to a stop request ended the loop [s], for as long as that answer
    still waits to be borne out (``watched``). None for a loop that is not over and for one that ended in
    another way."""
    answered_order: int = 0
    """Order number taken with that answer: only a status asked for later says what became of the stop."""
    watched: int | None = None
    """Process id of the dance process the agent's answer to the stop showed: the process that answer said was
    being stopped, and the only one whose later presence contradicts it. None when the answer showed none (the
    robot was idle) and when the watch is over. In a loop that was opened again: the process whose absence
    closes it."""
    contradiction: str = ""
    """For a loop that was opened again: how the robot's status contradicted the answer to its stop. Such a
    loop is not ended by a further answer to a stop request, only by a status without that dance process."""


@dataclass
class _StopCrew:
    """The threads that send one robot its stops. All of them are started with the conductor and wait: a stop
    that had to start a thread would fail in a process that cannot start one."""

    wake: threading.Event = field(default_factory=threading.Event)
    """Set to make the loop thread look again (a stop that has just begun gets its first attempt then), and to
    end that thread with the conductor."""
    fresh: queue.SimpleQueue = field(default_factory=queue.SimpleQueue)
    """Requests for the threads that each send a stop on a new connection: ``(loop, attempt number, time it
    was handed out)``, or None to end one thread."""
    in_session: queue.SimpleQueue = field(default_factory=queue.SimpleQueue)
    """The same for the one thread that sends on the session's connection."""
    free: int = 0
    """Threads for a new connection that have no request."""
    session_free: bool = False
    """Whether the thread for the session's connection has no request; a second request there would only wait
    behind the first."""
    under_way: list[float] = field(default_factory=list)
    """``time.monotonic()`` at which each request that has not ended was handed to its thread [s]: what tells
    threads that are busy with a stop from threads that are caught in requests beyond their time limit."""
    loop: threading.Thread | None = None
    """The thread that begins the attempts and ends the ones that ran out of time."""
    workers: list[threading.Thread] = field(default_factory=list)


@dataclass
class _ShowRobot:
    """What the conductor keeps of one robot for one show."""

    armed_order: int = 0
    go_order: int | None = None
    """Order number taken when the agent's answer to the GO arrived; only a status fetched later tells how the
    robot fares in the show."""
    status_at_go: dict | None = None
    clock_arm: ClockEstimate | None = None
    clock_go: ClockEstimate | None = None
    clock_after: ClockEstimate | None = None
    clock_after_delay: float | None = None
    """Time between the GO measurement and the one after the show [s]."""
    start_console: float | None = None
    start_agent: float | None = None
    go_message: dict | None = None
    """Body of the GO that the agent accepted; the heartbeats repeat it until the start."""
    started: bool = False
    lost: bool = False
    outcome: str | None = None
    """None while the robot is in the show, then ``completed`` or ``stopped``."""
    reason: str = ""
    result: dict | None = None
    result_known: bool = False


@dataclass
class _Show:
    """One armed show, from the arm to the written log."""

    id: str
    armed_at: float
    armed_until: float
    robots: dict[str, _ShowRobot]
    venue: Venue
    wall_time: datetime.datetime | None = None
    go_pressed: float | None = None
    t0: float | None = None
    first_start: float | None = None
    song_position: float | None = None
    audio_target: float | None = None
    audio_deadline: float | None = None
    audio_scheduled: dict | None = None
    audio_log: list = field(default_factory=list)
    audio_log_dropped: int = 0
    stops: list = field(default_factory=list)
    stopped: bool = False
    finished_at: float | None = None
    outcome: str | None = None
    finalized: bool = False
    log_path: Path | None = None
    log_error: str | None = None
    log_dirty: bool = False
    log_written_at: float = -math.inf


def _estimate_json(estimate: ClockEstimate | None) -> dict | None:
    if estimate is None:
        return None
    return {
        "offset": estimate.offset,
        "uncertainty": estimate.uncertainty,
        "rtt": estimate.rtt,
        "samples": estimate.samples,
    }


def _json_safe(value: Any) -> Any:
    """``value`` as something every JSON parser reads: numbers that are not finite become null, and whatever
    JSON has no form for becomes its text."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return str(value)


def _number(value: Any) -> float | None:
    """``value`` as a float when it is a finite number, else None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except OverflowError:
        # an integer of hundreds of digits
        return None
    return number if math.isfinite(number) else None


def _usable_status(answer: Any) -> dict:
    """An agent's status as the conductor keeps it (:func:`checked_answer`); :class:`AgentError` for an answer
    that is no status, whatever link it came through."""
    try:
        status = protocol.parse_agent_answer(_checked_object, answer)
    except protocol.MalformedAnswerError as error:
        raise AgentError(f"the agent's status is not usable: {error}") from error
    state = status.get("state")
    if not isinstance(state, str) or state not in protocol.AGENT_STATES:
        raise AgentError(f"the agent's status is not usable: its state is {_own_words(state) or 'missing'}")
    return status


def _config(status: Mapping | None) -> dict:
    config = status.get("config") if isinstance(status, Mapping) else None
    return config if isinstance(config, dict) else {}


def _dance_process(status: Any) -> int | None:
    """The process id of the dance process an agent's status (or its answer to a stop, which is one) shows;
    None when it shows none, and for an answer that tells nothing of a process."""
    child = status.get("child") if isinstance(status, Mapping) else None
    if not isinstance(child, Mapping) or child.get("alive") is not True:
        return None
    pid = child.get("pid")
    return pid if isinstance(pid, int) and not isinstance(pid, bool) else None


def _last_failure(status: Mapping) -> str:
    """What went wrong in the last dance process of an agent that is free again, as the end of a sentence; empty
    when nothing did. An agent gives its last result a message only for a process that failed: the runtime's error
    (e.g. a bundle for another hardware version), a process that ended without a result or one that was killed."""
    result = status.get("last_result")
    message = result.get("message") if isinstance(result, dict) else None
    if not message or status.get("state") not in protocol.AGENT_FREE_STATES:
        return ""
    what = "check" if result.get("kind") == "check" else "dance process"
    return f" (its last {what} failed: {str(message).rstrip('.')})"


def _milliseconds(seconds: float) -> str:
    return f"{1000.0 * seconds:.1f} ms"


def audio_sync(
    scheduled: Mapping | None,
    entries: list,
    t0: float | None,
    target: float | None,
    show_id: str | None = None,
) -> dict:
    """The music's rows of a show log's ``sync`` table, from what the page reported.

    ``scheduled`` is the page's confirmation: its ``scheduled_console_time`` is the instant on the console's clock
    at which the page expects the first scheduled sample to leave the audio device; its ``carried_s`` is the
    output delay the page's clock pairs already contain and its ``output_latency`` the delay the browser reports
    for the device (a browser whose pairs carry about nothing while the device delays the sound needs a
    calibrated venue). ``entries`` is the page's audio log: of the entries that carry ``context_time`` [s] and
    ``performance_time`` [ms] (a ``getOutputTimestamp()`` pair) the first and the last give how far the audio
    clock ran away from the page's clock. With ``show_id`` only the pairs of that show's song count: the pairs
    of a test sound or of another show's song are on another audio timeline.
    """
    row: dict[str, Any] = {
        "scheduled_minus_t0_s": None,
        "scheduled_minus_target_s": None,
        "clock_drift_s": None,
        "clock_drift_span_s": None,
        "timestamp_pairs": 0,
        "carried_s": None,
        "output_latency_s": None,
    }
    if isinstance(scheduled, Mapping):
        row["carried_s"] = _number(scheduled.get("carried_s"))
        row["output_latency_s"] = _number(scheduled.get("output_latency"))
    at = _number(scheduled.get("scheduled_console_time")) if isinstance(scheduled, Mapping) else None
    if at is not None and t0 is not None:
        row["scheduled_minus_t0_s"] = at - t0
    if at is not None and target is not None:
        row["scheduled_minus_target_s"] = at - target
    pairs = []
    for entry in entries:
        if not isinstance(entry, Mapping) or (show_id is not None and entry.get("show_id") != show_id):
            continue
        context_time, performance_time = _number(entry.get("context_time")), _number(entry.get("performance_time"))
        # a context that is not running yet reports zero for both
        if context_time is not None and performance_time is not None and context_time > 0.0:
            pairs.append((context_time, performance_time / 1000.0))
    row["timestamp_pairs"] = len(pairs)
    if len(pairs) >= 2:
        (first_context, first_page), (last_context, last_page) = pairs[0], pairs[-1]
        row["clock_drift_s"] = (last_context - first_context) - (last_page - first_page)
        row["clock_drift_span_s"] = last_page - first_page
    return row


class ShowConductor:
    """The state machine of one show console.

    .. code-block:: python

        preset = load_show_preset("shows/expo.json")
        conductor = ShowConductor(preset, connect_agents(preset, load_key("show.key")))
        conductor.start()                       # its threads: the stops', the status rounds, the rules
        conductor.set_operator_attached(True)   # heartbeats flow
        conductor.prepare("left", confirmed=True)
        conductor.arm()
        conductor.go()
        conductor.stop_all()
        conductor.close()

    ``links`` maps every robot name of the preset to its :class:`AgentLink`. ``with_audio`` tells whether a page
    plays the preset's music (default: the preset has music); the text mode sets it False. ``now`` is the console's
    clock, the one ``T0`` is on. A command that cannot be carried out raises :class:`ConductorError` with the
    reason for the operator. Threads may call every method.
    """

    def __init__(
        self,
        preset: ShowPreset,
        links: Mapping[str, AgentLink],
        *,
        with_audio: bool | None = None,
        now: Callable[[], float] = local_clock,
        wall_clock: Callable[[], datetime.datetime] = datetime.datetime.now,
        log_root: str | Path = SHOW_LOG_ROOT,
        timing: ConductorTiming | None = None,
    ):
        missing = [name for name in preset.robot_names if name not in links]
        if missing:
            raise ValueError(f"no agent link for the robots {missing}")
        self.preset = preset
        self.with_audio = preset.audio is not None if with_audio is None else bool(with_audio and preset.audio)
        """Whether the show waits for a page to schedule the preset's music."""
        self.timing = timing or ConductorTiming()
        self._now = now
        self._wall_clock = wall_clock
        self._log_root = Path(log_root)
        self._lock = threading.RLock()
        self._changed = threading.Condition(self._lock)
        self._version = 0
        self._order = 0
        self._robots = {robot.name: _Robot(robot, links[robot.name]) for robot in preset.robots}
        self._phase: str | None = None
        # None: no show is armed or running, the state is SETUP or READY by what the robots report
        self._show: _Show | None = None
        self._attached = False
        self._stop_count = 0
        self._console_id = protocol.new_nonce()
        # what the agents tell this console's stop count from another console's by (protocol.StopMark)
        self._stop_order = 0
        # order number of the last stop: what a robot reported before it says nothing about the robot now
        self._last_stop: dict | None = None
        self._venue = Venue()
        self._venue_error: str | None = None
        try:
            self._venue = load_venue(preset.venue_path)
        except ShowPresetError as error:
            self._venue_error = str(error)
        self._audio_events: deque = deque(maxlen=200)
        self._events: deque = deque(maxlen=MAX_EVENT_LINES)
        self._event_count = 0
        self._command_lock = threading.Lock()
        self._tick_lock = threading.Lock()
        self._log_lock = threading.Lock()
        # held from the snapshot of a show log to its file, so that an older snapshot never replaces a newer file;
        # never taken with self._lock held
        self._started = False
        self._threads: list[threading.Thread] = []
        # the threads of the status rounds, the rules and the log; empty for a conductor that is driven by hand
        self._stop_loops: dict[str, _StopLoop] = {}
        self._stop_crews: dict[str, _StopCrew] = {}
        # the threads that send the stops, per robot: there from start() to close(), and only then
        self._closing = threading.Event()
        self._wake = threading.Condition()
        self._last_tick: float | None = None
        # console clock of the last round of the rules; see _count_silence

    # ------------------------------------------------------------------ threads

    def start(self, *, by_hand: bool = False) -> None:
        """Start the conductor's threads: per robot those that send its stops and one for its status rounds,
        one for the time-driven rules and one for the show log.

        Every thread a stop will ever need is started here and waits: per robot one that begins the attempts,
        one that sends on the session's connection and ``timing.stop_workers`` that each send on a new
        connection. A stop therefore starts no thread, and neither does anything else after this call except a
        GO (which fails as a whole, with every robot stopped, when it cannot). If one thread cannot be started,
        the ones that were are ended again and :class:`ConductorError` is raised: a console that might be
        unable to stop a robot must not come up. No robot is prepared or armed by a conductor without these
        threads.

        ``by_hand``: only the threads of the stops are started. The caller runs :meth:`poll` and :meth:`tick`
        itself, as a test on a simulated clock does.
        """
        if self._started:
            raise RuntimeError("the conductor was started already")
        self._started = True
        crews: dict[str, _StopCrew] = {}
        for name, robot in self._robots.items():
            crew = crews[name] = _StopCrew(free=self.timing.stop_workers, session_free=True)
            crew.loop = threading.Thread(target=self._stop_loop, args=(robot, crew), name=f"show-stop-{name}")
            for number in range(1, self.timing.stop_workers + 1):
                worker = threading.Thread(
                    target=self._stop_worker, args=(robot, crew, False), name=f"show-stop-{name}-{number}"
                )
                crew.workers.append(worker)
            crew.workers.append(
                threading.Thread(target=self._stop_worker, args=(robot, crew, True), name=f"show-stop-{name}-s")
            )
        rounds: list[threading.Thread] = []
        if not by_hand:
            for name in self._robots:
                rounds.append(threading.Thread(target=self._robot_loop, args=(name,), name=f"show-robot-{name}"))
            rounds.append(threading.Thread(target=self._tick_loop, name="show-tick"))
            # the show log has a thread of its own: a slow disk must not delay the rules, which stop the robots
            rounds.append(threading.Thread(target=self._log_loop, name="show-log"))
        with self._lock:
            self._stop_crews, self._threads = crews, rounds
        # the stops' threads first: no status round may find a robot that could not be stopped
        stops = [thread for crew in crews.values() for thread in (crew.loop, *crew.workers)]
        for thread in [*stops, *rounds]:
            thread.daemon = True
            try:
                thread.start()
            except Exception as error:  # noqa: BLE001 - whatever keeps a thread from starting, the console must not come up
                self.close()
                raise ConductorError(
                    f"The console cannot start: its thread {thread.name!r} could not be started"
                    f" ({_error_text(error)}). Without every one of its threads it could not be relied on to stop"
                    " a robot. Free memory or threads on this PC (close other programs, raise the limit of"
                    " processes of this user) and start the console again."
                ) from error

    def close(self, timeout: float = 3.0) -> None:
        """End the threads, write a show log that is still open, and close the connections.

        Nothing is stopped by this: a console that ends during a show calls :meth:`stop_all` first. A stop that
        is not confirmed by now is sent once more; after that this conductor sends nothing, and a
        :meth:`stop_all` that comes later reports every robot as unconfirmed (:data:`STOPS_NOT_SENT`).

        No request that is under way is waited for. The connections are closed first, which ends the requests
        on them at once; the threads of the status rounds, the rules, the log and the stop loops are then given
        ``timeout`` [s] together to end, and the threads that send the stop requests end by themselves: each
        with its request, which has its own time limit.
        """
        self._closing.set()
        with self._wake:
            self._wake.notify_all()
        with self._lock:
            crews, self._stop_crews = self._stop_crews, {}
            self._changed.notify_all()
        for crew in crews.values():
            crew.wake.set()
        self._close_links()
        deadline = time.monotonic() + timeout
        for thread in [*self._threads, *(crew.loop for crew in crews.values())]:
            # one that never started (a start that failed) cannot be joined
            if thread.ident is not None:
                thread.join(max(0.0, deadline - time.monotonic()))
        for crew in crews.values():
            # behind the requests of the last attempt, so that those still leave
            for _ in range(self.timing.stop_workers):
                crew.fresh.put(None)
            crew.in_session.put(None)
        with self._lock:
            show = self._show
            unwritten = show is not None and show.t0 is not None and (not show.finalized or show.log_dirty)
        if unwritten:
            self._write_log(show)
        # once more: a round that was about to ask when the connections were closed has opened one again
        self._close_links()

    def _close_links(self) -> None:
        for robot in self._robots.values():
            with contextlib.suppress(Exception):
                robot.link.close()

    def _robot_loop(self, name: str) -> None:
        while not self._closing.is_set():
            started = time.monotonic()
            try:
                self.poll(name)
            except Exception as error:  # noqa: BLE001 - the heartbeats of this robot must go on
                with self._lock:
                    self._note(f"internal error in the status round of {name}: {type(error).__name__}: {error}")
            with self._lock:
                period = self.timing.heartbeat_period if self._attached else self.timing.status_period
                attached = self._attached
            with self._wake:
                # an operator that attaches must not wait a status period for the first heartbeat
                if not self._closing.is_set() and attached == self._attached:
                    self._wake.wait(max(0.0, period - (time.monotonic() - started)))

    def _tick_loop(self) -> None:
        while not self._closing.wait(self.timing.tick_period):
            try:
                self.tick()
            except Exception as error:  # noqa: BLE001 - the rules must keep running whatever one round met
                with self._lock:
                    self._note(f"internal error in the conductor: {type(error).__name__}: {error}")

    def _log_loop(self) -> None:
        """Write the show log again whenever it got new entries, from the GO on: a console that is killed during
        the show leaves the music's confirmation, the stops and the results that had arrived."""
        while not self._closing.wait(self.timing.log_rewrite_period):
            with self._lock:
                show = self._show
                due = show is not None and show.t0 is not None and show.log_dirty
            if due:
                self._write_log(show)

    # ------------------------------------------------------------------ operator and state

    @property
    def robot_names(self) -> tuple[str, ...]:
        """Names of the robots, in the order of the preset."""
        return tuple(self._robots)

    @property
    def operator_attached(self) -> bool:
        """Whether an operator is attached, i.e. whether heartbeats are sent."""
        with self._lock:
            return self._attached

    def set_operator_attached(self, attached: bool) -> None:
        """Tell the conductor whether an operator is attached: the controlling page has an open event stream, or
        the text mode runs. Heartbeats are sent only while one is; without them an armed agent disarms and a
        counting or dancing one acts on its link-loss rule."""
        with self._lock:
            if attached == self._attached:
                return
            self._attached = bool(attached)
            self._note("operator attached: heartbeats on" if attached else "operator detached: heartbeats off")
        with self._wake:
            self._wake.notify_all()

    def wait_change(self, version: int, timeout: float) -> bool:
        """Wait up to ``timeout`` [s] for a state newer than ``version``; returns whether there is one."""
        with self._changed:
            if self._version == version:
                self._changed.wait(timeout)
            return self._version != version

    def events_since(self, count: int) -> tuple[int, list[str]]:
        """The lines of the conductor's log after the first ``count``, with the new count."""
        with self._lock:
            new = self._event_count - count
            lines = [event["text"] for event in list(self._events)[-new:]] if new > 0 else []
            return self._event_count, lines

    def show_state(self) -> str:
        """The conductor's state, one of ``show_protocol.CONDUCTOR_STATES``."""
        with self._lock:
            return self._state(self._now())

    def state(self) -> dict:
        """Everything a page shows, as one JSON object: the show, the music, the venue and a row per robot."""
        with self._lock:
            now = self._now()
            show = self._show
            state = self._state(now)
            in_show = state in (protocol.CONDUCTOR_COUNTDOWN, protocol.CONDUCTOR_RUNNING)
            audio = None
            if self.preset.audio is not None:
                scheduled = show.audio_scheduled if show is not None else None
                audio = {
                    "enabled": self.with_audio,
                    "file": self.preset.audio.file.name,
                    "song_time": self.preset.audio.song_time,
                    "song_position": show.song_position if show is not None else None,
                    "target": show.audio_target if show is not None else None,
                    "deadline": show.audio_deadline if show is not None else None,
                    "scheduled": scheduled is not None,
                    "stop": bool(show is not None and show.stopped),
                }
            return {
                "version": self._version,
                "time": now,
                "show": {
                    "name": self.preset.name,
                    "state": state,
                    "problems": self._show_problems(now),
                    "banners": self._banners(now),
                    "lead_time": self.preset.lead_time,
                    "max_clock_uncertainty": self.preset.max_clock_uncertainty,
                    "on_robot_stop": self.preset.on_robot_stop,
                    "id": show.id if show is not None else None,
                    "armed_until": show.armed_until if state == protocol.CONDUCTOR_ARMED else None,
                    "t0": show.t0 if show is not None else None,
                    "show_time": now - show.t0 if in_show and show.t0 is not None else None,
                    "outcome": show.outcome if show is not None else None,
                    # a copy: the stop's threads still write into the event
                    "stop": _json_safe(self._last_stop),
                    "log": str(show.log_path) if show is not None and show.log_path is not None else None,
                    "log_error": show.log_error if show is not None else None,
                },
                "audio": audio,
                "venue": {**self._venue.to_json(), "error": self._venue_error},
                "operator": {"attached": self._attached},
                "robots": [self._robot_state(robot, now) for robot in self._robots.values()],
                "log": list(self._events)[-STATE_LOG_LINES:],
            }

    # ------------------------------------------------------------------ status rounds

    def poll(self, name: str) -> None:
        """One status round with one robot: a heartbeat while an operator is attached, a status question
        otherwise and while the robot's stop is not confirmed. A session is opened first when there is none."""
        robot = self._robot(name)
        with self._lock:
            # a heartbeat tells an agent that its console is there and content; one whose stop did not arrive
            # must hear silence instead, so that its own link-loss rule stops the robot
            beat = self._attached and self._stop_loop_of(name) is None
            asked = self._now()
            message = self._heartbeat_message(name, asked)
            order = self._next_order()
        try:
            if not robot.link.has_session:
                robot.link.open_session()
            status = _usable_status(robot.link.heartbeat(message) if beat else robot.link.status())
        except AgentError as error:
            with self._lock:
                robot.error, robot.error_status, robot.error_code = str(error), error.status, error.code
                self._robot_changed(robot)
            return
        with self._lock:
            # the robot is there, whichever of two rounds that overlap this answer belongs to
            robot.answered = True
            # two rounds may overlap (a command asks again right away): the one that was sent later counts
            if order > robot.status_order:
                robot.status, robot.status_order, robot.status_time = status, order, self._now()
                robot.error = robot.error_status = robot.error_code = None
                self._robot_changed(robot)
            loop = self._stop_loop_of(name)
            if loop is not None and order > loop.order:
                state, process = status["state"], _dance_process(status)
                if state in protocol.AGENT_FREE_STATES:
                    self._stop_confirmed(robot, loop, f"its agent reports no dance process ({state})")
                elif loop.watched is not None and process is not None and process != loop.watched:
                    # a stop that was opened again for one process: that one is gone, and the one the robot
                    # shows now was started after it, by whoever controls the robot
                    self._stop_confirmed(robot, loop, f"its agent reports another dance process ({state})")
            self._hold_stop_answer_to_the_status(robot, status, order, asked)

    def poll_all(self) -> None:
        """One status round with every robot, one after the other."""
        for name in self._robots:
            self.poll(name)

    def _heartbeat_message(self, name: str, now: float) -> dict:
        """Body of a heartbeat: the show the console is in and, from the GO until the robot's start, the body of
        that GO under ``go``, so that a robot whose GO request was lost still gets its start time."""
        show = self._show
        if show is None or self._phase not in (
            protocol.CONDUCTOR_ARMED,
            protocol.CONDUCTOR_COUNTDOWN,
            protocol.CONDUCTOR_RUNNING,
        ):
            return {}
        message: dict[str, Any] = {"show_id": show.id}
        entry = show.robots.get(name)
        if entry is not None and entry.go_message is not None and now < entry.start_console:
            message["go"] = entry.go_message
        return message

    # ------------------------------------------------------------------ per-robot commands

    def check(self, name: str) -> None:
        """Ask a robot's agent for a check: a dry run that sends the robot nothing. Refused, as a Prepare is, for
        a robot whose stop is not confirmed: its stop is sent on, and nothing else is sent to it."""
        self._idle_command(name, protocol.PATH_CHECK, {})

    def prepare(self, name: str, confirmed: bool = False) -> None:
        """Ask a robot's agent to prepare: the dance process starts and moves the robot to its start posture.

        ``confirmed`` must be True: the operator's statement that the robot is in view, its area is clear and it
        stands on its floor mark. A robot whose agent does not report what the preset expects is not prepared,
        and none is without an attached operator: the agent stops a Prepare that no heartbeat accompanies.
        """
        if confirmed is not True:
            raise ConductorError(
                f"{name}: Prepare moves the robot; it needs the operator's confirmation that the robot is in view,"
                " its area is clear and it stands on its floor mark."
            )
        robot = self._robot(name)
        with self._lock:
            if not self._attached:
                # an agent stops a Prepare whose console is silent: without heartbeats the robot would begin its
                # posture move and be stopped in the middle of it
                raise ConductorError(
                    f"No operator is attached, so no heartbeat would keep the Prepare of {name} going."
                )
            if robot.status is None and robot.error_status == protocol.BadMacError.status:
                raise ConductorError(f"{name}: {NOT_THIS_CONSOLES_ROBOT}.")
            if robot.status is None:
                raise ConductorError(f"{name}: no status from its agent yet ({robot.error or 'not asked yet'}).")
            problems = self._identity_problems(robot)
        if problems:
            raise ConductorError(f"{name} is not prepared: {'; '.join(problems)}.")
        self._idle_command(name, protocol.PATH_PREPARE, {"confirmed": True})

    def cancel(self, name: str) -> None:
        """Call a prepared robot's start off: its dance process ends without having danced."""
        robot = self._robot(name)
        with self._lock:
            if self._phase in (protocol.CONDUCTOR_COUNTDOWN, protocol.CONDUCTOR_RUNNING):
                raise ConductorError("The show is counting down or running: use STOP.")
        with self._command_lock:
            self._send_command(robot, protocol.PATH_CANCEL, {})
        self.poll(name)

    def _stops_so_far(self) -> int:
        """The number of stops asked for up to now. A command that starts something takes it when it is called,
        before it waits for anything, and holds it against the number when its turn has come
        (:meth:`_refuse_after_stop`): the operator who pressed STOP ALL meanwhile wants nothing started that
        was asked for before."""
        with self._lock:
            return self._stop_count

    def _made_at(self, stops: int) -> dict:
        """The keys that mark a message as made when this console had asked for ``stops`` stops: for a start
        command the count its call took, so that an agent does not carry it out after a later stop that
        overtook it on the way."""
        return protocol.StopMark(self._console_id, stops).fields()

    def _refuse_after_stop(self, stops_before: int, what: str, name: str = "") -> None:
        """Refuse a command (``what``, of the robot ``name`` if it is one robot's) that was called when
        ``stops_before`` stops had been asked for, if one more was asked for since. Nothing was sent for it
        yet. Call with the lock held."""
        if self._stop_count != stops_before:
            subject = f"{name}: a stop arrived" if name else "A stop arrived"
            raise ConductorError(f"{subject}; the {what} was not sent.")

    def _idle_command(self, name: str, path: str, message: dict) -> None:
        robot = self._robot(name)
        what = "Check" if path == protocol.PATH_CHECK else "Prepare"
        stops_before = self._stops_so_far()
        with self._command_lock:
            with self._changed:
                if self._phase in (
                    protocol.CONDUCTOR_ARMED,
                    protocol.CONDUCTOR_COUNTDOWN,
                    protocol.CONDUCTOR_RUNNING,
                ):
                    raise ConductorError(f"The show is {self._phase}: disarm or stop it first.")
                self._need_stop_threads()
                self._wait_for_stop_requests(name)
                # after both waits, the one for its turn and the one for the last stop's requests
                self._refuse_after_stop(stops_before, what, name)
                loop = self._stop_loop_of(name)
                if loop is not None:
                    # A robot that may still dance takes no command, and its stop is not to wait for one: the
                    # attempts go on at their pace, and the operator is told why nothing was sent.
                    raise ConductorError(f"{name}: {self._stop_problem(loop)}. The {what} was not sent.")
                if self._phase == protocol.CONDUCTOR_FINISHED:
                    # the next show begins with its first check or prepare
                    self._phase = None
                    self._touch()
                robot.commanded = True
            failure: ConductorError | None = None
            accepted = stopped_meanwhile = False
            try:
                self._send_command(robot, path, {**message, **self._made_at(stops_before)})
                accepted = True
            except ConductorError as error:
                failure = error
            finally:
                with self._lock:
                    robot.commanded = False
                    # a stop that was sent while the command was on its way may have reached the agent first:
                    # it answered "stopped" there, and the command started a process after it
                    stopped_meanwhile = self._stop_count != stops_before
                    cause = self._last_stop["cause"] if stopped_meanwhile else ""
                    lost = failure.__cause__ if failure is not None else None
                    if accepted or (isinstance(lost, AgentError) and not lost.verified and lost.sent):
                        # taken, or without an answer of the agent and so possibly taken: either way a process
                        # may follow
                        self._expect_dance_process(name)
            if stopped_meanwhile:
                text = f"a stop arrived while the {what} of {name} was sent"
                self.stop_all(cause, text)
                raise ConductorError(f"{name}: {text}. Every robot was sent the stop again.") from failure
            if failure is not None:
                raise failure
        self.poll(name)

    def _send_command(self, robot: _Robot, path: str, message: dict) -> dict:
        """Send one controller command; take the control first when this console's session is only a viewer."""
        name = robot.spec.name
        try:
            with self._lock:
                viewer = robot.status is not None and robot.status.get(protocol.FIELD_CONTROLLER) is False
            if viewer or not robot.link.has_session:
                # an operator's command is the deliberate act that may take an idle or abandoned robot over
                try:
                    robot.link.open_session()
                except AgentError as error:
                    raise error.not_sent() from error
            return robot.link.command(path, message)
        except AgentError as error:
            if error.code == protocol.ERROR_REPLAY:
                raise ConductorError(
                    f"{name}: the connection broke while the command was sent; the agent may have carried it out."
                    " Look at the robot's state."
                ) from error
            if error.status == protocol.BadMacError.status:
                raise ConductorError(f"{name}: {NOT_THIS_CONSOLES_ROBOT}.") from error
            if error.verified:
                # the agent's own refusal, in its words: the command was not carried out
                raise ConductorError(f"{name}: {error}") from error
            # No answer, or one the agent did not sign: either way nothing is known of what the agent did, and
            # the text of an unsigned answer is the console's own (the status and that nobody signed it).
            if error.sent and path in protocol.CHALLENGE_PATHS:
                # the request left with a challenge the agent accepts for a while longer: until then it may
                # still arrive and be carried out
                raise ConductorError(
                    f"{name}: no answer; it may still be carried out within {protocol.CHALLENGE_LIFETIME:g} s"
                    f" ({error})."
                ) from error
            raise ConductorError(f"{name}: no answer from its agent ({error}).") from error

    def _need_stop_threads(self) -> None:
        """Refuse a command that makes a robot move, or lets it, while nobody could send its stop. Call with
        the lock held."""
        if not self._stop_crews:
            raise ConductorError(
                "This console has no threads to send a stop with (its conductor was not started, or it has"
                " ended): nothing is sent that a stop might have to follow."
            )

    # ------------------------------------------------------------------ arm, disarm, go

    def arm(self) -> None:
        """Arm the show: measure every agent's clock, then arm every agent.

        Refused unless the show is ``READY`` and an operator is attached, and when a clock is not known to
        within the preset's ``max_clock_uncertainty``. If one agent refuses, the ones armed before are disarmed.
        Nothing is armed after a stop that was asked for since this call: none is sent then, and an Arm that
        was on its way is taken back.
        """
        stops_before = self._stops_so_far()
        with self._command_lock:
            with self._lock:
                self._refuse_after_stop(stops_before, "Arm")
                now = self._now()
                if self._phase == protocol.CONDUCTOR_FINISHED:
                    self._phase = None
                    self._touch()
                state = self._state(now)
                self._need_stop_threads()
                if state != protocol.CONDUCTOR_READY:
                    raise ConductorError(self._not_ready_text(state, now))
                if not self._attached:
                    raise ConductorError("No operator is attached, so no heartbeat keeps the robots armed.")
            estimates = self._measure_all()
            self._check_clock_gate(estimates)
            show_id = secrets.token_hex(8)
            entries: dict[str, _ShowRobot] = {}
            for name, robot in self._robots.items():
                try:
                    with self._lock:
                        # the measurement took its time, and so did every Arm before this one
                        self._refuse_after_stop(stops_before, "Arm")
                    self._send_command(robot, protocol.PATH_ARM, {"show_id": show_id, **self._made_at(stops_before)})
                except ConductorError:
                    # the one that failed too: its agent may have taken the arm although no answer came back
                    self._disarm([*entries, name])
                    raise
                with self._lock:
                    entries[name] = _ShowRobot(armed_order=self._next_order(), clock_arm=estimates[name])
            with self._lock:
                # a stop that came while the last Arm was on its way may have reached its agent first
                stopped_meanwhile = self._stop_count != stops_before
                if not stopped_meanwhile:
                    now = self._now()
                    self._show = _Show(
                        id=show_id,
                        armed_at=now,
                        armed_until=now + self.timing.arm_lifetime,
                        robots=entries,
                        venue=self._venue,
                    )
                    self._phase = protocol.CONDUCTOR_ARMED
                    self._note(f"armed (show {show_id}); the GO must follow within {self.timing.arm_lifetime:g} s")
            if stopped_meanwhile:
                self._disarm(list(entries))
                raise ConductorError("A stop arrived while the Arm was sent: no show is armed.")
        self.poll_all()

    def disarm(self) -> None:
        """Take the arm back: every agent returns to ready.

        Accepted in every state, and every agent is sent the disarm: an agent may be armed although the console
        is not (an Arm whose answer was lost), and for an agent that is not armed a disarm changes nothing.
        """
        with self._command_lock:
            with self._lock:
                armed = self._phase == protocol.CONDUCTOR_ARMED
                if not armed:
                    self._note(f"disarm sent to every agent (the show is {self._state(self._now())})")
            if armed:
                self._end_arm("disarmed by the operator")
            else:
                self._disarm(list(self._robots))
        self.poll_all()

    def go(self) -> float:
        """Start the countdown: returns ``T0`` [s] on the console's clock.

        Needs an armed show whose agents all report ``ARMED``, the same motion start time, speed 1 with music
        and clocks known to within the gate. Every agent is given ``T0 + start_offset`` on its own clock. If
        one of them does not take it, every robot is sent a stop and the show is over.

        No GO leaves after a stop that was asked for since this call: the stop count is looked at when the
        GO's turn has come and once more when the clocks are measured, right before the requests are handed
        out. A stop that comes later than that meets a GO on its way, and the look after it decides: every
        robot is sent a stop again.
        """
        stops_before = self._stops_so_far()
        with self._command_lock:
            with self._lock:
                self._refuse_after_stop(stops_before, "GO")
                now = self._now()
                show = self._show
                if self._phase != protocol.CONDUCTOR_ARMED or show is None:
                    raise ConductorError("GO needs an armed show: arm it first.")
                if not self._attached:
                    raise ConductorError("No operator is attached, so no heartbeat would keep the robots going.")
                self._need_stop_threads()
                problems = self._show_problems(now)
                for name, robot in self._robots.items():
                    fresh = self._online(robot, now) and robot.status_order > show.robots[name].armed_order
                    if not fresh or robot.status.get("state") != protocol.AGENT_ARMED:
                        state = robot.status.get("state") if fresh else "no answer"
                        problems.append(f"{name} is not armed ({state})")
                    problems.extend(f"{name}: {problem}" for problem in self._robot_problems(robot, now))
                if problems:
                    raise ConductorError(f"GO refused: {'; '.join(problems)}.")
            estimates = self._measure_all()
            self._check_clock_gate(estimates)
            with self._lock:
                now = self._now()
                t0 = now + self.preset.lead_time
                statuses = {name: robot.status for name, robot in self._robots.items()}
                starts = {name: t0 + robot.spec.start_offset for name, robot in self._robots.items()}
            messages = {}
            for name, estimate in estimates.items():
                messages[name] = {
                    # the mark stays with the GO where a heartbeat repeats it
                    **self._made_at(stops_before),
                    "show_id": show.id,
                    "time": estimate.to_remote(starts[name]),
                    "info": {
                        "show_id": show.id,
                        "show": self.preset.name,
                        "robot": name,
                        "console_t0_s": t0,
                        "start_offset_s": self._robots[name].spec.start_offset,
                        "clock_offset_s": estimate.offset,
                        "clock_uncertainty_s": estimate.uncertainty,
                        "clock_rtt_s": estimate.rtt,
                    },
                }
            with self._lock:
                # the last look: the measurement took its time, and a stop pressed meanwhile has ended the arm
                self._refuse_after_stop(stops_before, "GO")
            problem: str | None = None
            try:
                failures = self._send_go(show, messages)
                with self._lock:
                    # a stop that arrived while the GO was sent has ended the arm: the show must not begin after it
                    stopped_meanwhile = self._stop_count != stops_before or self._show is not show
                    if failures:
                        problem = "; ".join(failures)
                    elif stopped_meanwhile:
                        problem = "a stop arrived while the GO was sent"
                    else:
                        start_time = _number(_config(next(iter(statuses.values()))).get("start_time")) or 0.0
                        show.go_pressed, show.t0, show.wall_time = now, t0, self._wall_clock()
                        show.first_start = min(t0, *starts.values())
                        for name, entry in show.robots.items():
                            entry.clock_go, entry.status_at_go = estimates[name], statuses[name]
                            entry.start_console, entry.start_agent = starts[name], messages[name]["time"]
                            entry.go_message = messages[name]
                        if self.with_audio:
                            show.song_position = self.preset.audio.song_time + start_time
                            show.audio_target = t0 + self._venue.late_bias - self._venue.output_trim
                            show.audio_deadline = show.first_start - self.timing.audio_deadline
                        show.venue = self._venue
                        # a GO that failed keeps them for the next try
                        show.audio_log = list(self._audio_events)
                        self._audio_events.clear()
                        self._phase = protocol.CONDUCTOR_COUNTDOWN
                        self._note(f"GO: the show starts in {self.preset.lead_time:g} s")
            except Exception as error:  # noqa: BLE001 - a GO may have left: whatever went wrong, the robots are stopped
                problem = f"this console failed while it sent the GO ({_error_text(error)})"
            if problem is not None:
                # some agents may hold a start time now: none of them may start alone
                self.stop_all(STOP_GO_FAILED, problem)
                raise ConductorError(f"GO failed ({problem}). Every robot was sent a stop.")
        self._write_log(show)
        return t0

    def _send_go(self, show: _Show, messages: dict[str, dict]) -> list[str]:
        """Send the GO to every agent at the same time; returns why it failed, per robot that did not take it.

        Each GO leaves from a thread of its own, so that all of them are on their way together. A robot has
        not taken the GO when its agent refused it or did not answer, when no thread could be started for its
        request (no further GO is sent then: the show is lost, and every robot without a start time is one
        that cannot start alone), and when no answer is here ``timing.go_timeout`` after the first GO left,
        whatever its request still does: the others' start times run meanwhile.
        """
        failures: dict[str, str] = {}
        taken: set[str] = set()
        closed = False

        def send(name: str) -> None:
            try:
                self._send_command(self._robots[name], protocol.PATH_GO, messages[name])
                problem = None
            except ConductorError as error:
                problem = str(error)
            except BaseException as error:  # noqa: BLE001 - whatever it was, this robot has not taken the GO
                problem = f"{name}: {_error_text(error)}"
            with self._lock:
                if closed:
                    # counted as failed already; the stop that followed is what holds
                    return
                if problem is None:
                    show.robots[name].go_order = self._next_order()
                    taken.add(name)
                else:
                    failures[name] = problem

        threads: dict[str, threading.Thread] = {}
        for name in messages:
            thread = threading.Thread(target=send, args=(name,), name=f"show-go-{name}", daemon=True)
            try:
                thread.start()
            except Exception as error:  # noqa: BLE001 - whatever keeps a thread from starting
                with self._lock:
                    failures[name] = (
                        f"{name}: its GO was not sent, because this console could not start a thread for it"
                        f" ({_error_text(error)})"
                    )
                break
            threads[name] = thread
        deadline = time.monotonic() + self.timing.go_timeout
        for thread in threads.values():
            thread.join(max(0.0, deadline - time.monotonic()))
        with self._lock:
            closed = True
            for name in threads:
                if name not in taken and name not in failures:
                    failures[name] = (
                        f"{name}: no answer; it may still be carried out within {protocol.CHALLENGE_LIFETIME:g} s"
                        f" (its GO was not answered within {self.timing.go_timeout:g} s)"
                    )
            return [failures[name] for name in sorted(failures)]

    def _measure_all(self) -> dict[str, ClockEstimate]:
        """Measure every agent's clock, one robot after the other; the estimates are shown in the robot table."""
        estimates = {}
        for name, robot in self._robots.items():
            estimates[name] = self._measure(robot)
        return estimates

    def _measure(self, robot: _Robot) -> ClockEstimate:
        """Measure one agent's clock with exchanges whose answers that agent signed. An answer that fails the
        check is dropped; with fewer valid ones than a measurement needs (half of them) there is no estimate,
        and what asked for it (Arm, GO) is refused as for a clock that is not known well enough."""
        link = robot.link
        try:
            estimate = measure_offset(
                link.exchange_time, self.timing.clock_exchanges, now=self._now, check=link.check_time
            )
        except _UNREADABLE_ANSWER as error:
            raise ConductorError(f"{robot.spec.name}: its agent's clock could not be measured ({error}).") from error
        with self._lock:
            robot.estimate, robot.estimate_time = estimate, self._now()
            self._touch()
        return estimate

    def _check_clock_gate(self, estimates: Mapping[str, ClockEstimate]) -> None:
        limit = self.preset.max_clock_uncertainty
        late = [
            f"{name} ({_milliseconds(estimate.uncertainty)})"
            for name, estimate in estimates.items()
            if estimate.uncertainty > limit
        ]
        if late:
            raise ConductorError(
                f"The clock offset is not known well enough for {', '.join(late)}; a show accepts"
                f" {_milliseconds(limit)}. Use a wired network, or raise max_clock_uncertainty in the preset."
            )

    def _disarm(self, names: list[str]) -> None:
        """Send a disarm to the named robots; an agent that does not take it falls back by itself."""
        for name in names:
            with contextlib.suppress(ConductorError):
                self._send_command(self._robots[name], protocol.PATH_DISARM, {})

    def _end_arm(self, reason: str) -> None:
        """Leave ``ARMED`` without a GO."""
        with self._lock:
            show = self._show
            if self._phase != protocol.CONDUCTOR_ARMED or show is None:
                return
            self._phase, self._show = None, None
            self._note(f"no longer armed: {reason}")
        self._disarm(list(show.robots))

    # ------------------------------------------------------------------ stop

    def stop_all(self, cause: str = protocol.STOP_OPERATOR, text: str = "") -> dict[str, str]:
        """Stop every robot of the preset, whatever its state, and end the show.

        Each agent gets its stop on threads and connections of its own. The call returns when every agent
        answered or after ``timing.stop_wait``, whichever comes first, with ``{robot: "stopped" | "pending" |
        "unconfirmed"}``. A robot whose stop is not confirmed is sent the stop again every
        ``timing.stop_period`` until its agent answers or reports that no dance process is left, and gets no
        heartbeat until then; a further call begins neither a second loop for it nor an attempt of its own:
        the attempts keep their pace, which is what leaves a thread free for each of them however often STOP
        is pressed. A web or typed stop is not an emergency stop: it needs this PC, the network and the
        robot's user PC.

        The call itself sends nothing and starts no thread: it notes the stop and wakes the threads that
        :meth:`start` made for it, so it does not depend on what the process can still get from the system, nor
        on any answer from the network. A conductor that was not started, or that has ended, has nobody to
        send a stop: every robot is then ``"unconfirmed"`` at once, with :data:`STOPS_NOT_SENT` as the reason.
        """
        with self._lock:
            now = self._now()
            show = self._show
            state = self._state(now)
            self._stop_count += 1
            self._stop_order = self._next_order()
            entries = {}
            for name in self._robots:
                loop = self._stop_loop_of(name)
                if loop is None:
                    entry = {"result": STOP_RESULT_PENDING, "detail": "", "latency_s": None, "attempts": 0}
                    loop = self._stop_loops[name] = _StopLoop(cause, now, self._stop_order, entry)
                entries[name] = loop.entry
                crew = self._stop_crews.get(name)
                if crew is not None:
                    # a new stop gets its first attempt now; one that is being repeated has its next attempt
                    # when that is due, and the round this wakes begins nothing before
                    crew.wake.set()
                else:
                    loop.entry.update(result=STOP_RESULT_UNCONFIRMED, detail=STOPS_NOT_SENT)
            event = {
                "cause": cause,
                "text": text,
                "time": now,
                "show_time": now - show.t0 if show is not None and show.t0 is not None else None,
                "state": state,
                "robots": entries,
            }
            self._last_stop = event
            if self._phase in (protocol.CONDUCTOR_COUNTDOWN, protocol.CONDUCTOR_RUNNING):
                show.stops.append(event)
                show.stopped, show.finished_at, show.outcome = True, now, "stopped"
                show.log_dirty = True
                self._phase = protocol.CONDUCTOR_FINISHED
            elif self._phase == protocol.CONDUCTOR_ARMED:
                self._phase, self._show = None, None
            elif show is not None and show.t0 is not None and show.finished_at is not None:
                # a stop after the show, e.g. for a robot the first one did not reach, also after the next Check
                # or Prepare: the page's music is this show's and must end with it
                show.stops.append(event)
                show.stopped = True
                show.log_dirty = True
            self._note(f"STOP ALL ({cause}{': ' + text if text else ''})")
            if not self._stop_crews:
                self._note(f"NO STOP WAS SENT: {STOPS_NOT_SENT}")
        deadline = time.monotonic() + self.timing.stop_wait
        with self._changed:
            while any(entry["result"] == STOP_RESULT_PENDING for entry in entries.values()):
                left = deadline - time.monotonic()
                if left <= 0.0:
                    break
                self._changed.wait(left)
            return {name: entry["result"] for name, entry in entries.items()}

    def _stop_loop_of(self, name: str) -> _StopLoop | None:
        """The stop loop of a robot whose stop is not confirmed yet, or None. Call with the lock held."""
        loop = self._stop_loops.get(name)
        return loop if loop is not None and not loop.done else None

    @staticmethod
    def _stop_detail(loop: _StopLoop) -> str:
        """Why a stop is not confirmed, for the robot's row: what the last attempt met and, when no further one
        could begin, why."""
        return "; ".join(part for part in (loop.problem, loop.held_up) if part)

    def _note_stop_error(self, robot: _Robot, error: BaseException) -> None:
        """Note an error nobody foresaw in a robot's stop; a log that fails too changes nothing."""
        with contextlib.suppress(Exception), self._lock:
            self._note(f"internal error in the stop of {robot.spec.name}: {_error_text(error)}")

    def _stop_loop(self, robot: _Robot, crew: _StopCrew) -> None:
        """The thread that sends one robot its stops until each is confirmed, from the conductor's start to
        its end.

        While the robot has no open stop the thread waits. While it has one, an attempt begins every
        ``timing.stop_period``, whether the ones before it have ended or not: the first one at once, and none
        in between, however often a stop is asked for again (the threads are counted for that pace, and a
        burst of attempts would leave none for the next one that is due). An attempt consists of two requests
        sent at the same time: one on a new connection, which waits behind nothing, and one on the session's
        connection, which still arrives when the agent's host takes no new connection. The stop is over when
        the agent answered one of them, or when a status asked for after the stop began shows no dance process
        (:meth:`poll`); never because of how often it was tried. Nothing a round raises ends the thread: no
        other one could be started in its place.

        When the conductor closes, an open stop gets one last attempt, due or not.
        """
        wait: float | None = None
        while True:
            crew.wake.wait(wait)
            crew.wake.clear()
            # read before the round: a stop asked for while the console ends still goes out
            closing = self._closing.is_set()
            try:
                wait = self._stop_round(robot, crew, closing)
            except BaseException as error:  # noqa: BLE001 - whatever one round met, the stop goes on being sent
                self._note_stop_error(robot, error)
                wait = self.timing.stop_period
            if closing:
                return

    def _stop_round(self, robot: _Robot, crew: _StopCrew, last: bool) -> float | None:
        """One round of a robot's stop thread: count the attempts that ran out of time as failed and begin the
        next one when it is due (a stop that has just begun: now), or whatever the pace when this round is the
        ``last`` one of a conductor that ends. Returns the time until the next round [s], None when the robot
        has no open stop. Sends nothing itself and waits for nothing."""
        now = time.monotonic()
        with self._lock:
            loop = self._stop_loop_of(robot.spec.name)
            if loop is None:
                return None
            begin = last or now >= loop.next_attempt
            if begin:
                # first what the pace counts on
                loop.next_attempt = now + self.timing.stop_period
            self._end_late_stop_attempts(robot, loop, now)
            if begin:
                self._begin_stop_attempt(robot, crew, loop, now)
            deadlines = [attempt.deadline for attempt in loop.open.values()]
            return max(0.0, min([loop.next_attempt, *deadlines]) - now)

    def _end_late_stop_attempts(self, robot: _Robot, loop: _StopLoop, now: float) -> None:
        """Count every attempt whose time limit has passed as failed, whatever its requests do: a request that
        is kept open, answered byte by byte or lost in a link that does not keep its limit leaves the stop as
        unanswered as one that failed. Call with the lock held."""
        late = [number for number, attempt in loop.open.items() if now >= attempt.deadline]
        if not late:
            return
        for number in late:
            del loop.open[number]
        if not loop.problem:
            loop.problem, loop.refused = f"no answer within {self.timing.stop_timeout:g} s", False
        self._stop_failed(robot, loop)

    def _begin_stop_attempt(self, robot: _Robot, crew: _StopCrew, loop: _StopLoop, now: float) -> None:
        """Hand the requests of the next attempt of a stop loop to the robot's threads that are free. Call with
        the lock held.

        With requests that keep their time limit a thread for a new connection is always free when an attempt
        is due (``ConductorTiming.stop_workers``). When none is, and none for the session's connection either,
        no attempt begins: a request that waited for a thread would leave late, perhaps after the stop was
        confirmed and the operator's next Prepare. The robot's row says so once a request has been under way
        beyond its time limit, which is what keeps a thread from the next attempt. Threads that are all busy
        with younger requests (stops that were confirmed and asked for again in quick succession) are the
        stop being sent, and nothing is wrong yet.
        """
        requests = 0
        number = loop.attempts + 1
        if crew.free > 0:
            crew.free -= 1
            crew.fresh.put((loop, number, now))
            requests += 1
        if crew.session_free:
            crew.session_free = False
            crew.in_session.put((loop, number, now))
            requests += 1
        if requests:
            crew.under_way.extend([now] * requests)
            loop.attempts = number
            loop.open[number] = _StopAttempt(now + self.timing.stop_timeout, requests)
            loop.entry["attempts"] = number
            loop.held_up = ""
        elif now - min(crew.under_way, default=now) >= self.timing.stop_timeout:
            loop.held_up = (
                "no further stop can be sent for now: every request sent so far is still under way, the oldest"
                f" beyond its time limit of {self.timing.stop_timeout:g} s"
            )
            self._stop_failed(robot, loop)

    def _stop_worker(self, robot: _Robot, crew: _StopCrew, on_session: bool) -> None:
        """A thread that sends stop requests to one robot, one after the other as they are handed to it, from
        the conductor's start to its end. Nothing a request raises ends it."""
        requests = crew.in_session if on_session else crew.fresh
        while True:
            request = requests.get()
            if request is None:
                return
            with contextlib.suppress(BaseException):
                self._stop_request(robot, crew, *request, on_session)

    def _stop_request(
        self, robot: _Robot, crew: _StopCrew, loop: _StopLoop, number: int, handed_out: float, on_session: bool
    ) -> None:
        """Send one request of the stop attempt ``number``, handed to this thread at ``handed_out``, and note
        how it went.

        The note is taken in a ``finally``: whatever the link raises (also what is no ``Exception``, and an
        error whose own text fails), the thread is free for the next request afterwards and the attempt is
        counted. A request that never ended in the books would be one thread less for every stop to come.
        """
        answer: Any = None
        problem: str | None = "the request ended without a result"
        refused = False
        try:
            if on_session and not robot.link.has_session:
                problem = "no session with the agent yet"
            else:
                # the count of now: this request carries out every stop asked for so far
                mark = protocol.StopMark(self._console_id, self._stops_so_far())
                answer = (robot.link.stop_in_session if on_session else robot.link.stop)(loop.cause, mark)
                # an answer the robot's status contradicted before does not confirm a second time
                problem = loop.contradiction or None
        except AgentError as error:
            # only the agent's own word is a refusal; an answer nobody signed is no answer of the agent
            refused = error.verified
            wrong_key = error.status == protocol.BadMacError.status
            problem = NOT_THIS_CONSOLES_ROBOT if wrong_key else _own_text(error) or "no answer"
        except BaseException as error:  # noqa: BLE001 - whatever happened, the stop is reported and sent again
            problem = _error_text(error)
        finally:
            with self._lock:
                # first what the next attempts count on, which cannot fail
                if on_session:
                    crew.session_free = True
                else:
                    crew.free += 1
                with contextlib.suppress(ValueError):
                    crew.under_way.remove(handed_out)
                attempt = loop.open.get(number)
                over = False
                if attempt is not None:
                    attempt.left -= 1
                    over = attempt.left <= 0
                    if over:
                        del loop.open[number]
                try:
                    if problem is None:
                        self._stop_confirmed(robot, loop, "", answer=answer)
                    elif not loop.done:
                        if not on_session or not loop.problem:
                            loop.problem, loop.refused = problem, refused
                        if over or attempt is None:
                            # none of this attempt's requests was answered, or its time had run out before
                            self._stop_failed(robot, loop)
                except Exception as error:  # noqa: BLE001 - the attempts go on, and the error is not lost with the thread
                    self._note_stop_error(robot, error)
                finally:
                    # a command that waits for the requests under way looks again
                    self._changed.notify_all()

    def _stop_failed(self, robot: _Robot, loop: _StopLoop) -> None:
        """Note that an attempt of a stop loop ended without an answer. Call with the lock held."""
        entry = loop.entry
        detail = self._stop_detail(loop)
        if entry["result"] == STOP_RESULT_UNCONFIRMED and entry["detail"] == detail:
            return
        entry["result"], entry["detail"] = STOP_RESULT_UNCONFIRMED, detail
        if not loop.noted:
            loop.noted = True
            # not "it did not reach the agent": an agent that is slow to answer may have carried the stop out
            what = "THE STOP WAS REFUSED" if loop.refused else "NO ANSWER TO THE STOP YET"
            self._note(
                f"{robot.spec.name}: {what} ({detail}); it is sent again until it is confirmed, and this"
                " robot gets no heartbeat until then"
            )
        if self._show is not None:
            self._show.log_dirty = True
        self._touch()

    def _stop_confirmed(self, robot: _Robot, loop: _StopLoop, detail: str, *, answer: Any = None) -> None:
        """End a stop loop: the robot is stopped, and its heartbeats may flow again. Call with the lock held.

        ``answer``: the agent's answer to a stop request, when that is what confirms the stop. A dance process
        the answer shows is then on its way out, not gone: the statuses that follow must bear the answer out
        (:meth:`_hold_stop_answer_to_the_status`). An answer that shows none leaves nothing to watch: whatever
        dances there later was started after this stop, by this console or by another one.
        """
        if loop.done:
            return
        loop.done = True
        loop.watched = _dance_process(answer)
        if loop.watched is not None:
            loop.answered_at, loop.answered_order = self._now(), self._next_order()
        latency = self._now() - loop.began
        loop.entry.update(result=STOP_RESULT_STOPPED, detail=detail, latency_s=latency)
        if loop.noted:
            how = f": {detail}" if detail else ""
            self._note(f"{robot.spec.name}: the stop is confirmed after {latency:.1f} s{how}")
        if self._show is not None:
            self._show.log_dirty = True
        self._touch()

    def _hold_stop_answer_to_the_status(self, robot: _Robot, status: Mapping, order: int, asked: float) -> None:
        """Compare a stop the agent answered with a status of the robot that was asked for (``asked``, ``order``)
        after that answer. Call with the lock held.

        Only the dance process the answer itself showed is watched, by its process id. A status without that
        process bears the answer out, and nothing is left to watch: no process, or another one (started after
        the stop, by whoever controls the robot now), or a status in which this console is not the controller
        any more (an agent changes its controller only while it has no dance process). A status that still
        shows that very process more than ``timing.stop_contradiction`` after the answer contradicts it,
        whatever the reason (the agent kills a process that long after its stop at the latest): the stop is
        opened again, so the robot's row is unconfirmed, it gets no heartbeat and the stop is sent until a
        status shows the process gone. A further answer to a stop request does not end that loop: the answer
        is what was contradicted.

        Nothing is compared while a Check or Prepare of the operator is on its way to the robot: a stop opened
        again in that moment could arrive after the command and end the process the operator just asked for.
        The command's answer decides what follows (:meth:`_expect_dance_process`), and the next status is held
        against the stop again when the agent refused it.
        """
        name = robot.spec.name
        loop = self._stop_loops.get(name)
        if loop is None or not loop.done or loop.watched is None or order <= loop.answered_order:
            return
        if robot.commanded:
            return
        if status.get(protocol.FIELD_CONTROLLER) is False or _dance_process(status) != loop.watched:
            loop.watched = loop.answered_at = None
            return
        waited = asked - loop.answered_at
        if waited <= self.timing.stop_contradiction:
            return
        state = status.get("state")
        detail = f"its agent answered the stop {waited:.0f} s ago and still reports the same dance process ({state})"
        loop.entry.update(result=STOP_RESULT_UNCONFIRMED, detail=detail, latency_s=None)
        again = _StopLoop(loop.cause, loop.began, self._next_order(), loop.entry, attempts=loop.attempts)
        again.problem, again.contradiction, again.noted, again.watched = detail, detail, True, loop.watched
        self._stop_loops[name] = again
        self._note(
            f"{name}: THE STOP IS OPEN AGAIN: {detail}; it is sent again until a status shows that process gone,"
            " and this robot gets no heartbeat until then"
        )
        if self._show is not None:
            self._show.log_dirty = True
        crew = self._stop_crews.get(name)
        if crew is not None:
            crew.wake.set()

    def _expect_dance_process(self, name: str) -> None:
        """A Prepare or Check went to a robot: a dance process it reports from now on is the operator's, not one
        that outlived an answered stop. Call with the lock held."""
        loop = self._stop_loops.get(name)
        if loop is not None and loop.done:
            loop.watched = loop.answered_at = None

    def _wait_for_stop_requests(self, name: str) -> None:
        """Before a Prepare or Check goes to a robot: wait for the stop requests to the robot that are still
        under way (one that hangs on a new connection, one that waits on the session's), whichever of its stops
        they belong to; each of them ends by its own time limit. One that arrived after the command would end
        the process the operator just asked for. Nothing is waited for while the robot's stop is not confirmed:
        its requests do not end, no attempt is ever kept back for a command, and the command is refused
        instead. Call with the lock held; it is released while this waits."""
        deadline = time.monotonic() + self.timing.stop_timeout + self.timing.poll_timeout
        while True:
            crew = self._stop_crews.get(name)
            if crew is None or self._stop_loop_of(name) is not None:
                return
            if crew.session_free and crew.free >= self.timing.stop_workers:
                return
            left = deadline - time.monotonic()
            if left <= 0.0:
                return
            self._changed.wait(left)

    # ------------------------------------------------------------------ music and venue

    def audio_scheduled(self, show_id: str, details: Mapping | None = None) -> None:
        """The page's confirmation that the music of show ``show_id`` is scheduled; ``details`` go into the show
        log. Without it by the deadline the robots are stopped."""
        with self._lock:
            show = self._show
            if show is None or self._phase != protocol.CONDUCTOR_COUNTDOWN or show.id != show_id:
                raise ConductorError("No show with this id is counting down; the music must not play.")
            if not self.with_audio:
                raise ConductorError("This show runs without music.")
            now = self._now()
            show.audio_scheduled = {**dict(details or {}), "received": now, "before_t0_s": show.t0 - now}
            show.log_dirty = True
            self._note(f"music scheduled {show.t0 - now:.1f} s before the start")

    def audio_log(self, entries: list) -> None:
        """Keep entries of the page's audio log (clock pairs during the song, state and device changes) for the
        show log.

        An entry that names its show (``show_id``: the song's clock pairs, its end, its stop) goes to that show
        as long as the console holds it, also when the song plays on after the show. Any other entry belongs to
        the show that counts down or runs; outside of one it is kept for the next show.
        """
        with self._lock:
            now = self._now()
            show = self._show if self._show is not None and self._show.t0 is not None else None
            in_show = self._phase in (protocol.CONDUCTOR_COUNTDOWN, protocol.CONDUCTOR_RUNNING)
            changed = False
            for entry in entries:
                if not isinstance(entry, dict):
                    continue
                entry = {**entry, "received": now}
                show_id = entry.get("show_id")
                if show_id is None and not (show is not None and in_show):
                    self._audio_events.append(entry)
                elif show is None or (show_id is not None and show_id != show.id):
                    # the song of a show whose log is closed (the console holds the next one by now)
                    continue
                elif len(show.audio_log) < MAX_AUDIO_LOG_ENTRIES:
                    show.audio_log.append(entry)
                    changed = True
                else:
                    show.audio_log_dropped += 1
                    changed = True
            if changed:
                show.log_dirty = True

    def set_venue(self, raw: Mapping) -> Venue:
        """Store the venue's sound delay: ``output_trim`` [s], ``late_bias`` [s], ``device`` and ``calibrated``
        (true: measured now; an ISO 8601 time: measured then; anything else: typed, not measured). Written to the
        venue file next to the preset."""
        with self._lock:
            if self._phase in (protocol.CONDUCTOR_COUNTDOWN, protocol.CONDUCTOR_RUNNING):
                raise ConductorError("The show is counting down or running; its music is scheduled already.")
        values = dict(raw)
        if values.get("calibrated") is True:
            values["calibrated"] = calibration_time(self._wall_clock().astimezone())
        elif not isinstance(values.get("calibrated"), str):
            values["calibrated"] = None
        try:
            venue = parse_venue(values, "the venue values")
            save_venue(self.preset.venue_path, venue)
        except ShowPresetError as error:
            raise ConductorError(str(error)) from error
        with self._lock:
            self._venue, self._venue_error = venue, None
            self._note(
                f"venue stored: output trim {_milliseconds(venue.output_trim)}, late bias"
                f" {_milliseconds(venue.late_bias)}{'' if venue.is_calibrated else ' (not calibrated)'}"
            )
        return venue

    # ------------------------------------------------------------------ time-driven rules

    def tick(self) -> None:
        """Apply the rules that depend on time and on what the robots report: the end of an arm, the music
        deadline, the start, a robot that stops or is lost, the end of the show and its log."""
        if not self._tick_lock.acquire(blocking=False):
            return
        try:
            self._tick()
        finally:
            self._tick_lock.release()

    def _tick(self) -> None:
        stop: tuple[str, str] | None = None
        end_arm: str | None = None
        finalize = rewrite = False
        with self._lock:
            now = self._now()
            self._count_silence(now)
            show = self._show
            if show is None:
                return
            if self._phase == protocol.CONDUCTOR_ARMED:
                end_arm = self._arm_lost(show, now)
            elif self._phase in (protocol.CONDUCTOR_COUNTDOWN, protocol.CONDUCTOR_RUNNING):
                stop = self._follow_show(show, now)
            if show.t0 is not None and show.finished_at is not None:
                self._collect_results(show)
                waited_out = now - show.finished_at > self.timing.results_timeout
                if not show.finalized and (waited_out or all(entry.result_known for entry in show.robots.values())):
                    finalize = True
            if not finalize and not self._threads and show.t0 is not None and show.log_dirty:
                # driven by hand there is no log thread (:meth:`_log_loop`); with threads the log is never
                # written from the one that carries out the automatic stops
                rewrite = now - show.log_written_at >= self.timing.log_rewrite_period
        if end_arm is not None and self._command_lock.acquire(blocking=False):
            # a command that runs right now (a GO) decides by itself; the next round looks again
            try:
                self._end_arm(end_arm)
            finally:
                self._command_lock.release()
        if stop is not None:
            self.stop_all(*stop)
        if finalize:
            self._finalize(show)
        elif rewrite:
            self._write_log(show)

    def _count_silence(self, now: float) -> None:
        """Count for every robot how long it has not answered, in the time this console was awake. Call once
        in every round of the rules, with the lock held.

        A robot that answered since the last round starts again at zero. For every other one the round adds
        the time since the round before, but no more than ``timing.silence_step_limit``: a longer gap is time
        in which the console did not run (the operator PC was suspended, or starved), and what a robot did
        not answer then was never asked. One pause, however long, therefore makes no robot a lost one. What
        counts is the time alone, not what became of the questions: a status round that fails, one that hangs
        somewhere and one that is never begun leave the robot equally unheard, and a console that stalls
        again and again still adds a step with every round it gets to.
        """
        gap = now - self._last_tick if self._last_tick is not None else 0.0
        step = min(max(gap, 0.0), self.timing.silence_step_limit)
        self._last_tick = now
        for robot in self._robots.values():
            if robot.answered:
                robot.answered, robot.silence = False, 0.0
            else:
                robot.silence += step

    def _arm_lost(self, show: _Show, now: float) -> str | None:
        """Why an armed show is no longer armed, or None while it is."""
        if now >= show.armed_until:
            return f"no GO within {self.timing.arm_lifetime:g} s"
        if not self._attached:
            return "the operator is gone"
        for name, robot in self._robots.items():
            entry = show.robots[name]
            fresh = robot.status is not None and robot.status_order > entry.armed_order
            if fresh and robot.status.get("state") != protocol.AGENT_ARMED:
                return f"{name} left the armed state ({robot.status.get('state')})"
            if robot.silence > self.timing.robot_silence_limit:
                return f"{name} does not answer"
        return None

    def _follow_show(self, show: _Show, now: float) -> tuple[str, str] | None:
        """Follow a counting or running show; returns the stop to carry out, if a rule asks for one."""
        stopped, lost = [], []
        for name, robot in self._robots.items():
            entry = show.robots[name]
            if entry.outcome is not None or entry.go_order is None:
                continue
            # the silence of the time this console was awake: a pause of the console itself is no silence of a
            # robot, and no question has to fail for a robot to be unheard (:meth:`_count_silence`)
            if robot.silence > self.timing.robot_silence_limit:
                if not entry.lost:
                    entry.lost = True
                    lost.append(name)
                    self._note(f"{name}: no answer for {self.timing.robot_silence_limit:g} s")
            elif robot.status is not None and robot.status_order > entry.go_order:
                entry.lost = False
                state = robot.status.get("state")
                if state == protocol.AGENT_DANCING:
                    entry.started = True
                elif state != protocol.AGENT_COUNTDOWN:
                    self._take_result(entry, robot.status)
                    show.log_dirty = True
                    if entry.outcome != OUTCOME_COMPLETED:
                        stopped.append(f"{name} ({entry.reason})")
                    self._note(f"{name}: {entry.outcome}{' - ' + entry.reason if entry.reason else ''}")
        if self._phase == protocol.CONDUCTOR_COUNTDOWN and now >= show.first_start:
            self._phase = protocol.CONDUCTOR_RUNNING
            self._note("the show runs")
        if (stopped or lost) and self.preset.on_robot_stop != ON_ROBOT_STOP_CONTINUE:
            if stopped:
                return STOP_ROBOT_STOPPED, f"{', '.join(stopped)} stopped"
            return STOP_ROBOT_LOST, f"{', '.join(lost)} does not answer"
        if (
            self.with_audio
            and self._phase == protocol.CONDUCTOR_COUNTDOWN
            and show.audio_scheduled is None
            and now >= show.audio_deadline
        ):
            return (
                STOP_AUDIO_NOT_SCHEDULED,
                f"the page did not confirm the music {self.timing.audio_deadline:g} s before the start",
            )
        if all(entry.outcome is not None or self._given_up(entry, now) for entry in show.robots.values()):
            completed = all(entry.outcome == OUTCOME_COMPLETED for entry in show.robots.values())
            show.finished_at, show.outcome = now, OUTCOME_COMPLETED if completed else "incomplete"
            show.log_dirty = True
            self._phase = protocol.CONDUCTOR_FINISHED
            self._note(f"the show is over ({show.outcome})")
        return None

    def _given_up(self, entry: _ShowRobot, now: float) -> bool:
        """Whether a lost robot is no longer waited for: its dance, if it still runs, must be over by now. A
        robot whose agent did not report the length of its motion is given up as soon as it is lost."""
        if not entry.lost:
            return False
        config = _config(entry.status_at_go)
        duration, start_time = _number(config.get("motion_duration_s")), _number(config.get("start_time")) or 0.0
        speed = _number(config.get("speed_scale")) or 1.0
        if duration is None or entry.start_console is None:
            return True
        return now > entry.start_console + (duration - start_time) / speed + self.timing.robot_silence_limit

    def _take_result(self, entry: _ShowRobot, status: Mapping) -> None:
        """Note how a robot left the show, from the first status that shows it outside countdown and dance."""
        state = status.get("state")
        result = status.get("last_result") if isinstance(status.get("last_result"), dict) else None
        if state == protocol.AGENT_DONE and result is not None:
            entry.result, entry.result_known = result, True
            outcome = result.get("outcome")
            if outcome == OUTCOME_COMPLETED:
                entry.outcome, entry.reason = OUTCOME_COMPLETED, ""
            else:
                # a dance process that crashed or was killed left no outcome: the agent's message says what happened
                reason = result.get("reason") or result.get("message") or "no reason given"
                entry.outcome, entry.reason = "stopped", f"{outcome}: {reason}" if outcome else str(reason)
        else:
            # e.g. an agent that was started again: nothing dances there, and no result will come
            entry.outcome, entry.reason, entry.result_known = "stopped", f"its agent is {state}", True

    def _collect_results(self, show: _Show) -> None:
        """After the end of a show, take the results of the robots that were still dancing when it ended."""
        for name, robot in self._robots.items():
            entry = show.robots[name]
            if entry.result_known or entry.go_order is None:
                entry.result_known = True
                continue
            fresh = robot.status is not None and robot.status_order > entry.go_order
            if fresh and robot.status.get("state") in protocol.AGENT_FREE_STATES:
                self._take_result(entry, robot.status)
                show.log_dirty = True
                self._touch()

    def _finalize(self, show: _Show) -> None:
        """Measure the clocks once more and write the show log."""
        try:
            for name, robot in self._robots.items():
                entry = show.robots[name]
                if entry.clock_go is None:
                    continue
                try:
                    estimate = self._measure(robot)
                except ConductorError as error:
                    with self._lock:
                        self._note(f"clock after the show: {error}")
                    continue
                with self._lock:
                    entry.clock_after, entry.clock_after_delay = estimate, self._now() - show.go_pressed
        finally:
            # whatever the measurement met: the show is closed once, not again with every round of the rules
            with self._lock:
                show.finalized = True
            self._write_log(show)

    # ------------------------------------------------------------------ show log

    def show_log(self, show: _Show | None = None) -> dict | None:
        """The show log of the last show as it would be written now, or None before the first GO."""
        with self._lock:
            show = show or self._show
            if show is None or show.t0 is None:
                return None
            robots, sync_robots = {}, {}
            for name, entry in show.robots.items():
                spec = self._robots[name].spec
                result = entry.result or {}
                schedule = result.get("schedule") if isinstance(result.get("schedule"), dict) else None
                summary = result.get("summary") if isinstance(result.get("summary"), dict) else {}
                robots[name] = {
                    "agent": spec.agent,
                    "start_offset_s": spec.start_offset,
                    "status_at_go": entry.status_at_go,
                    "clock": {
                        "arm": _estimate_json(entry.clock_arm),
                        "go": _estimate_json(entry.clock_go),
                        "after": _estimate_json(entry.clock_after),
                        "after_delay_s": entry.clock_after_delay,
                    },
                    "start_time": {"console_s": entry.start_console, "agent_s": entry.start_agent},
                    "outcome": entry.outcome,
                    "reason": entry.reason,
                    "lost": entry.lost,
                    "result": entry.result,
                    "schedule": schedule,
                }
                slip_ms = _number(summary.get("schedule_slip_ms_max"))
                drift = None
                if entry.clock_after is not None and entry.clock_go is not None:
                    drift = entry.clock_after.offset - entry.clock_go.offset
                sync_robots[name] = {
                    "step0_delay_s": _number(schedule.get("step0_delay_s")) if schedule else None,
                    "first_command_delay_s": _number(schedule.get("first_command_delay_s")) if schedule else None,
                    "max_slip_s": slip_ms / 1000.0 if slip_ms is not None else None,
                    "clock_drift_s": drift,
                    "clock_uncertainty_s": entry.clock_go.uncertainty if entry.clock_go is not None else None,
                }
            audio = None
            if self.preset.audio is not None:
                audio = {
                    "enabled": self.with_audio,
                    "file": str(self.preset.audio.file),
                    "song_time_s": self.preset.audio.song_time,
                    "song_position_s": show.song_position,
                    "target_console_s": show.audio_target,
                    "deadline_console_s": show.audio_deadline,
                    "scheduled": show.audio_scheduled,
                    "log": list(show.audio_log),
                    "log_dropped": show.audio_log_dropped,
                }
            wall_time = show.wall_time or self._wall_clock()
            return {
                "schema_version": SHOW_LOG_SCHEMA_VERSION,
                "show_id": show.id,
                "name": self.preset.name,
                "go_wall_time": wall_time.replace(microsecond=0).isoformat(),
                "preset_file": str(self.preset.path),
                "preset": self.preset.raw,
                "venue": show.venue.to_json(),
                "lead_time_s": self.preset.lead_time,
                "t0_console_s": show.t0,
                "go_console_s": show.go_pressed,
                "finished_console_s": show.finished_at,
                "outcome": show.outcome,
                "complete": show.finalized,
                "robots": robots,
                "audio": audio,
                "sync": {
                    "robots": sync_robots,
                    "audio": audio_sync(show.audio_scheduled, show.audio_log, show.t0, show.audio_target, show.id)
                    if self.with_audio
                    else None,
                },
                "stops": _json_safe(show.stops),
                "events": list(self._events),
            }

    def _write_log(self, show: _Show) -> None:
        """Write the show log so that a reader finds the old file or the whole new one; a failure is noted in
        the state and never raised, because the show does not depend on its log."""
        with self._log_lock:
            self._write_log_once(show)

    def _write_log_once(self, show: _Show) -> None:
        with self._lock:
            content = self.show_log(show)
            if content is None:
                return
            if show.log_path is None:
                stamp = (show.wall_time or self._wall_clock()).strftime("%Y%m%d_%H%M%S")
                directory = self._log_root / f"{stamp}_{self.preset.name}"
                if directory.exists():
                    # a second show within the same second
                    directory = directory.with_name(f"{directory.name}_{show.id[:6]}")
                show.log_path = directory / SHOW_LOG_FILE
            path = show.log_path
            show.log_dirty = False
            show.log_written_at = self._now()
        temporary = None
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            text = json.dumps(_json_safe(content), indent=2, ensure_ascii=False, allow_nan=False) + "\n"
            descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
            with os.fdopen(descriptor, "w", encoding="utf-8") as file:
                file.write(text)
            os.replace(temporary, path)
            error = None
        except (OSError, ValueError, TypeError) as failure:
            error = f"The show log {path} could not be written: {failure}"
            if temporary is not None:
                with contextlib.suppress(OSError):
                    os.unlink(temporary)
        with self._lock:
            if error != show.log_error:
                show.log_error = error
                if error:
                    self._note(error)
            self._touch()

    # ------------------------------------------------------------------ derived state (call with the lock held)

    def _robot(self, name: str) -> _Robot:
        try:
            return self._robots[name]
        except KeyError:
            raise ConductorError(f"The show has no robot {name!r}; it has {list(self._robots)}.") from None

    def _next_order(self) -> int:
        """A number that grows with every status round and every command answer. Comparing two of them tells
        whether a status was fetched after a command was answered, which clock readings cannot when the clock
        is coarse or simulated."""
        self._order += 1
        return self._order

    def _touch(self) -> None:
        self._version += 1
        self._changed.notify_all()

    def _note(self, text: str) -> None:
        self._event_count += 1
        self._events.append({"time": self._now(), "text": text})
        self._touch()

    def _online(self, robot: _Robot, now: float) -> bool:
        return robot.status is not None and now - robot.status_time <= self.timing.status_limit(self._attached)

    def _identity_problems(self, robot: _Robot) -> list[str]:
        """Why the agent behind a robot's address is not the robot the preset means."""
        status = robot.status or {}
        problems = []
        if status.get("name") != robot.spec.name:
            problems.append(
                f"the agent at {robot.spec.agent} calls itself {status.get('name')!r}, not {robot.spec.name!r}"
            )
        config = _config(status)
        problems.extend(expectation_problems(robot.spec, config.get("model_version"), config.get("contract_sha256")))
        return problems

    def _robot_problems(self, robot: _Robot, now: float) -> list[str]:
        """Why a robot cannot take part in a show, apart from not being prepared yet."""
        problems = []
        loop = self._stop_loop_of(robot.spec.name)
        if loop is not None:
            # also what keeps the show from being armed: an armed agent without heartbeats would only disarm
            problems.append(self._stop_problem(loop))
        if not self._online(robot, now):
            if robot.error_status == protocol.BadMacError.status:
                return [*problems, NOT_THIS_CONSOLES_ROBOT]
            if robot.error_code == protocol.ERROR_PROTOCOL:
                # its agent does answer, and signs: the text names both versions and is the whole problem
                return [*problems, robot.error]
            return [*problems, f"no answer from its agent at {robot.spec.agent} ({robot.error or 'not asked yet'})"]
        status = robot.status
        problems.extend(self._identity_problems(robot))
        if status.get(protocol.FIELD_CONTROLLER) is False:
            problems.append("another console controls this robot; this one can watch and stop")
        child = status.get("child") if isinstance(status.get("child"), dict) else {}
        if child.get("stuck"):
            problems.append("its dance process did not end after a stop")
        speed = _number(_config(status).get("speed_scale"))
        if self.with_audio and speed is not None and speed != 1.0:
            problems.append(f"its agent runs at speed {speed:g}; with music the speed must be 1")
        return problems

    @staticmethod
    def _stop_problem(loop: _StopLoop) -> str:
        """The problem of a robot with an open stop, by what will close it."""
        return STOP_OPEN_AGAIN if loop.contradiction else STOP_NOT_CONFIRMED

    def _show_problems(self, now: float) -> list[str]:
        """Why the robots cannot dance together, although each of them may be fine."""
        problems = []
        known = {name: robot.status for name, robot in self._robots.items() if self._online(robot, now)}
        start_times = {name: _config(status).get("start_time") for name, status in known.items()}
        if len({json.dumps(value) for value in start_times.values()}) > 1:
            listed = ", ".join(f"{name}: {value}" for name, value in start_times.items())
            problems.append(f"the agents start their motions at different motion times ({listed})")
        if self.preset.on_robot_stop == ON_ROBOT_STOP_CONTINUE and len(known) == len(self._robots):
            sizes = {name: _config(status).get("stage_half_size") for name, status in known.items()}
            reasons = continue_problems(self.preset, sizes)
            if reasons:
                problems.append(
                    f"on_robot_stop is {ON_ROBOT_STOP_CONTINUE!r}, but {'; '.join(reasons)}: move the floor marks"
                    " apart or use 'stop_all'"
                )
        return problems

    def _ready(self, robot: _Robot, now: float) -> bool:
        return (
            self._online(robot, now)
            and robot.status_order > self._stop_order
            and robot.status.get("state") in (protocol.AGENT_READY, protocol.AGENT_ARMED)
            and not self._robot_problems(robot, now)
        )

    def _state(self, now: float) -> str:
        if self._phase is not None:
            return self._phase
        if all(self._ready(robot, now) for robot in self._robots.values()) and not self._show_problems(now):
            return protocol.CONDUCTOR_READY
        return protocol.CONDUCTOR_SETUP

    def _not_ready_text(self, state: str, now: float) -> str:
        if state != protocol.CONDUCTOR_SETUP:
            return f"The show is {state}; it can be armed when it is {protocol.CONDUCTOR_READY}."
        reasons = list(self._show_problems(now))
        for name, robot in self._robots.items():
            problems = self._robot_problems(robot, now)
            if problems:
                reasons.extend(f"{name}: {problem}" for problem in problems)
            elif robot.status_order <= self._stop_order:
                reasons.append(f"{name} has not reported since the stop")
            elif not self._ready(robot, now):
                reasons.append(f"{name} is {robot.status.get('state')}, not prepared{_last_failure(robot.status)}")
        return f"The show is not ready: {'; '.join(reasons)}."

    def _banners(self, now: float) -> list[dict]:
        """What the operator must see although nothing is refused because of it."""
        banners = []

        def add(kind: str, text: str, robots: list[str] | None = None) -> None:
            banners.append({"kind": kind, "text": text, "robots": robots or []})

        known = {name: robot.status for name, robot in self._robots.items() if robot.status is not None}
        dry = [name for name, status in known.items() if status.get("enable_motion") is False]
        if dry:
            add("dry_run", f"Dry-run agents (the robot will not move): {', '.join(dry)}.", dry)
        go_on = [name for name, status in known.items() if status.get("on_link_loss") == protocol.ON_LINK_LOSS_CONTINUE]
        if go_on:
            add(
                "link_loss_continue",
                f"These robots dance on when the console cannot reach them, and a web STOP cannot reach them then:"
                f" {', '.join(go_on)}.",
                go_on,
            )
        limit = self.preset.max_clock_uncertainty
        unsure = [
            name
            for name, robot in self._robots.items()
            if robot.estimate is not None and robot.estimate.uncertainty > limit
        ]
        if unsure:
            add(
                "clock_uncertainty",
                f"Clock offset above the gate of {_milliseconds(limit)}: {', '.join(unsure)}.",
                unsure,
            )
        if self.with_audio and self._venue_error:
            add("venue_error", self._venue_error)
        elif self.with_audio and not self._venue.is_calibrated:
            add("not_calibrated", "The sound delay of this venue is not calibrated.")
        durations = {name: _config(status).get("motion_duration_s") for name, status in known.items()}
        if len({json.dumps(value) for value in durations.values()}) > 1:
            listed = ", ".join(f"{name}: {value} s" for name, value in durations.items())
            add("durations_differ", f"The motions are not equally long ({listed}).", list(durations))
        unconfirmed = [
            name
            for name, loop in self._stop_loops.items()
            if not loop.done and loop.entry["result"] == STOP_RESULT_UNCONFIRMED
        ]
        if unconfirmed:
            text = (
                f"THE STOP IS NOT CONFIRMED for {', '.join(unconfirmed)}: use the emergency stop if a robot still"
                " moves. The stop is sent again until it is confirmed; these robots get no heartbeat until"
                " then, so an agent that has not answered the stop and was not started with --on-link-loss"
                " continue stops its robot by itself."
            )
            # what a silent console makes the agent do is the very stop that did not end this process
            reopened = [name for name in unconfirmed if self._stop_loops[name].contradiction]
            if reopened:
                text += (
                    f" Do not wait for that with {', '.join(reopened)}: the agent answered the stop and still"
                    " reported the dance process."
                )
            add("stop_unconfirmed", text, unconfirmed)
        show = self._show
        if show is not None and self._phase in (protocol.CONDUCTOR_COUNTDOWN, protocol.CONDUCTOR_RUNNING):
            out = [name for name, entry in show.robots.items() if entry.outcome == "stopped" or entry.lost]
            if out:
                add("robot_stopped", f"Out of the show; the others go on: {', '.join(out)}.", out)
        return banners

    def _robot_state(self, robot: _Robot, now: float) -> dict:
        spec = robot.spec
        status = robot.status
        online = self._online(robot, now)
        problems = self._robot_problems(robot, now)
        clock = None
        if robot.estimate is not None:
            clock = {
                **_estimate_json(robot.estimate),
                "age": now - robot.estimate_time,
                "within_gate": robot.estimate.uncertainty <= self.preset.max_clock_uncertainty,
            }
        entry = self._show.robots.get(spec.name) if self._show is not None else None
        in_show = None
        if entry is not None and entry.start_console is not None:
            in_show = {
                "start_console": entry.start_console,
                "start_agent": entry.start_agent,
                "started": entry.started,
                "lost": entry.lost,
                "outcome": entry.outcome,
                "reason": entry.reason,
            }
        loop = self._stop_loop_of(spec.name)
        return {
            "name": spec.name,
            "agent": spec.agent,
            "expected": {"model_version": spec.model_version, "contract_sha256": spec.contract_sha256},
            "start_offset": spec.start_offset,
            "position": list(spec.position) if spec.position is not None else None,
            "online": online,
            "state": status.get("state") if online else None,
            "controller": status.get(protocol.FIELD_CONTROLLER) if online else None,
            "ready": self._ready(robot, now),
            "problems": problems,
            "error": robot.error,
            "status": status,
            "status_age": now - robot.status_time if status is not None else None,
            "clock": clock,
            "show": in_show,
            "result": status.get("last_result") if status is not None else None,
            # a copy: the stop's threads still write into the entry
            "stop": {**loop.entry, "since": loop.began} if loop is not None else None,
        }

    def _robot_changed(self, robot: _Robot) -> None:
        """Note a robot's state change in the log, and wake the pages when its row changed in a way that matters
        at once; everything else reaches them with the next regular state."""
        status = robot.status or {}
        question = status.get("question") if isinstance(status.get("question"), dict) else None
        result = status.get("last_result") if isinstance(status.get("last_result"), dict) else None
        signature = (
            self._online(robot, self._now()),
            status.get("state"),
            status.get(protocol.FIELD_CONTROLLER),
            status.get("phase"),
            question.get("text") if question else None,
            result.get("outcome") if result else None,
            robot.error is None,
        )
        previous = robot.signature
        if signature == previous:
            return
        robot.signature = signature
        name = robot.spec.name
        was_online = bool(previous) and previous[0]
        if was_online and not signature[0] and robot.error_code == protocol.ERROR_PROTOCOL:
            self._note(f"{name}: {robot.error}")
        elif was_online and not signature[0]:
            self._note(f"{name}: no answer from its agent ({robot.error})")
        elif signature[0] and (not was_online or signature[1] != previous[1]):
            self._note(f"{name}: {signature[1]}")
        elif signature[0] and signature[4] and signature[4] != previous[4]:
            self._note(f"{name} asks: {signature[4]}")
        else:
            self._touch()
