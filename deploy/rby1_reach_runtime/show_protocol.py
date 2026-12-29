# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Wire protocol between the show console (operator PC) and the show agents (one per robot): names, limits, signing.

Both sides say which version of this protocol they speak: every request and every answer carries
``X-Show-Protocol: 1`` (:data:`PROTOCOL_VERSION`), and a peer that sends no such header counts as version 0. An
agent refuses a request of another version with 426 and the code ``protocol`` (:class:`ProtocolVersionError`),
naming its own; a console takes no answer of an agent of another version (:func:`protocol_version`). A stop is
the exception on both sides: it is followed and confirmed whatever version its sender speaks.

The version a message states is part of what its MAC signs: it is the last line of each of the three signed
texts below, and whoever checks a MAC computes it with the version the message carries (0 without the header).
A peer that really speaks another version therefore still passes the check, and gets the refusal or the words
that name both versions. A message whose header was removed or changed on the way has a wrong MAC, like one
whose body was changed: an agent answers such a request with its unsigned 401 and follows nothing of it, a
stop included, and a console takes such an answer for no answer. So a version that is named is the sender's
own word, and nobody without the key gets a signed refusal for a request an agent carries out.

The console and every agent hold the same key file (32 random bytes, written as hex). The key never travels: each
request to an agent, except the clock exchange ``GET /time``, carries

``X-Show-Mac: hex(HMAC-SHA256(key, canonical))`` with
``canonical = "\\n".join([method, path, agent name, session id, str(counter), sha256hex(body), str(version)])``

together with ``X-Show-Session`` and ``X-Show-Counter``. The agent name is the robot's name: the console signs with
the name its preset gives the robot, the agent checks with its ``--name``. All robots share the key, so the name is
what ties a request to one of them: a request that reaches an agent of another name has a wrong MAC there (401),
a stop included. A console whose preset names a robot differently than its agent does can therefore neither command
nor stop that robot.

A console first opens a session (``POST /session``, signed with the session id ``"-"``, the counter 0 and a body
that carries a random ``console_nonce``); the agent answers with a random session id, and every later request of
that console uses the id and a counter that grows with each request. The agent refuses a wrong MAC with 401 and a
repeated or older counter or an unknown session with 409. An agent keeps its sessions in memory only, so a
restarted agent knows none of the old ones.

The counter says that a request is new, not that it is recent. For the requests that start something
(``POST /session``, ``/check``, ``/prepare``, ``/arm``, ``/go``, see :data:`CHALLENGE_PATHS`) the agent also
wants to know that the console signed them a moment ago: its answers carry a random ``challenge``
(:class:`ChallengeIssuer`, a new one every 0.25 s), the console puts the newest one it has into the signed body
(:class:`ChallengeCache`), and the agent refuses a body whose challenge it did not issue within the last 2 s with
409 and the code ``stale``. That refusal carries a challenge too, which is how a console without a session gets
its first one. ``POST /stop``, ``/disarm`` and ``/cancel`` take no challenge: nothing new stands in the way of a
stop.

The challenge says that a command is recent, not that it is the console's last word. A stop may overtake a command
that was sent before it, and the agent would carry that command out after the stop it has answered. So every
start command and every stop carries the console's id and its stop count (:class:`StopMark`), and the agent
refuses a start command that was made before a stop of the same console it has followed (409, code ``stopped``).

A heartbeat carries a challenge as well, as a chain: every heartbeat carries the newest challenge the console
holds, and the answer to it brings the next. The console never asks for one on behalf of a heartbeat. A heartbeat
shows that its console was alive when the challenge it carries was issued, so the agent takes it as a sign of
life for the 2 s after that issue and no longer (:meth:`RequestVerifier.heartbeat_age`): one with a current
challenge counts from its arrival, one whose challenge ran out counts from the moment it ran out, is answered
with 409 ``stale`` and a challenge, and delivers nothing; the next heartbeat carries the challenge of that
refusal. So no heartbeat is worth anything 2 s after its console signed it, and the heartbeats a device on the
path collected cannot stand in for a console that fell silent, while a console that hears its agent only now and
then loses no more than the time it did not hear it. The refusal of a stale heartbeat is the agent's signed
answer like any other and carries the agent's status (:data:`FIELD_STATUS`), as the answer to a heartbeat that
counted does: for the console it is the sign that its agent is there (:func:`stale_heartbeat_status`).

The agent signs its answers. Every answer to a request whose MAC was right, a refusal included, carries

``X-Show-Answer-Mac: hex(HMAC-SHA256(key, "\\n".join(["answer", agent name, request MAC, str(status),
sha256hex(answer body), str(version)])))``

(:func:`answer_mac`). The MAC of a request differs from that of every other request (the session and its counter,
or the nonce of a session or stop request, are part of what it signs), so an answer fits the one request it was
given to, of the one robot. A console takes an answer for the agent's own only with that MAC
(:meth:`RequestSigner.check_answer`): an answer with the status 200 that lacks it counts as no answer at all. The
status question ``GET /status`` is a request of a session like any other, so the status it brings is tied to its
question by the same MAC: a status somebody made up, recorded earlier or took from another robot is not an
answer to it. What an agent answers before it has checked a MAC (401 for a wrong one, a request the server could
not read) is not signed; a console treats such an answer as a failure and takes nothing from it but its status
code: not its error code, not its words.

One session at a time is the controller, the only one whose commands (prepare, arm, go, ...) an agent follows; every
other session is a viewer. ``POST /stop`` is the exception: an agent follows it from any session, and also without
one (:meth:`RequestSigner.stop_request`), so that a console that lost its session, or whose requests arrive out of
order, can still stop the robot.

The clock exchange has no session and no counter, but its answer is signed: ``GET /time?n=<random text>`` is
answered with the two clock readings and a MAC over the agent name, that text, the readings and the version
the answer states (:func:`signed_time_reply`, :func:`check_time_reply`), so the console measures with the
readings of its robot's agent, of its own protocol version, or not at all.

What this gives against a device on the network path that does not hold the key: it cannot forge a request, cannot
make a robot follow a request that was signed for another robot, cannot hold a start command (session, check,
prepare, arm, go) or a heartbeat back and have it count more than 2 s after its challenge was issued, cannot make
an agent follow the same request twice, cannot shift a clock measurement by more than the uncertainty the
measurement states, and cannot answer in an agent's place: not confirm a stop the agent did not take, not show
the console a state the agent did not report, not hand it the answer to another request or of another robot.
What it can still do: block or slow traffic (the console then shows the robot as not answering and its stop as
not confirmed, and the robots stop by their link-loss rules), send a recorded stop once more to the same robot
after that robot's agent was started again or took ``MAX_NONCES`` newer session and stop requests (the memory of
stops is bounded and does not outlive the agent process; the effect is a stop), replace an agent's answer by a
refusal (a failure for the console, which takes nothing else from an answer without the agent's MAC), and read
everything (nothing is encrypted). A wired network for the show alone therefore stays a requirement.

:class:`RequestSigner` is the console side, :class:`RequestVerifier` the agent side. This module uses the standard
library only, because it also runs on the operator PC.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import re
import secrets
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

_Parsed = TypeVar("_Parsed")

AGENT_PORT = 8770
"""TCP port an agent listens on by default (``show_agent.py --listen``)."""
CONSOLE_PORT = 8760
"""TCP port of the console's page and page API, on the loopback interface only."""

HEARTBEAT_PERIOD = 0.25
"""Time between two heartbeats of the controlling console to each agent [s]."""
CONTROLLER_TIMEOUT = 5.0
"""Age of the controller's last heartbeat beyond which a new session takes control of a busy agent [s]."""
PRE_START_SILENCE_LIMIT = 1.0
"""Longest silence of the controller an armed or counting-down agent accepts [s]: it disarms or stops then."""
LINK_LOSS_TIMEOUT_DEFAULT = 2.0
"""Default silence of the controller after which a dancing robot is stopped [s] (``--link-loss-timeout``)."""
ARM_LIFETIME = 60.0
"""Time an agent stays armed without a GO [s]; it falls back to ready then."""
READY_TIMEOUT_DEFAULT = 300.0
"""Default time a prepared robot waits for its GO [s] (``--ready-timeout``); the start is called off then."""
LEAD_TIME_DEFAULT = 10.0
"""Default time between the GO and the start of the show [s]."""
LEAD_TIME_MIN = 5.0
"""Shortest lead time a preset may ask for [s]."""
LEAD_TIME_MAX = 15.0
"""Longest lead time a preset may ask for [s]."""
GO_WINDOW_MIN = 3.0
"""An agent refuses a GO whose start time is sooner than this after it arrives [s]."""
GO_WINDOW_MAX = 20.0
"""An agent refuses a GO whose start time is later than this after it arrives [s]."""
MAX_CLOCK_UNCERTAINTY_DEFAULT = 0.010
"""Default largest uncertainty of a robot's clock offset with which the console sends a GO [s]."""
CLOCK_EXCHANGES = 16
"""Clock exchanges per robot in one offset measurement (at arm, at GO and after the show)."""
CLOCK_MIN_VALID = 8
"""Exchanges of one measurement whose answer must carry the right MAC and usable readings; with fewer the clock
counts as not measured, as with an uncertainty above the gate."""
CHALLENGE_PERIOD = 0.25
"""An agent issues a new challenge when it builds an answer and its newest one is older than this [s]."""
CHALLENGE_LIFETIME = 2.0
"""An agent follows a start command only when it issued the command's challenge at most this long ago [s]; this
is the longest a device on the path can hold such a command back."""
CHALLENGE_REFRESH = 1.0
"""A console asks for the agent's status first when the challenge it holds arrived longer ago than this [s]."""
AUDIO_SCHEDULED_DEADLINE = 2.0
"""The page must have confirmed the scheduled music this long before the start [s], else every robot is stopped."""
STOP_REPORT_AFTER = 8.0
"""A dance process still alive this long after its stop request is reported as stuck [s]."""
STOP_KILL_AFTER = 12.0
"""A dance process still alive this long after its stop request is killed [s]."""
MAX_REQUEST_BYTES = 65536
"""Largest request body an agent reads [bytes]; every message of this protocol is far smaller."""

PROTOCOL_VERSION = 1
"""Version of this protocol: what :data:`HEADER_PROTOCOL` carries in every request and every answer. It grows
when a console and an agent of different versions would misread each other."""

HEADER_PROTOCOL = "X-Show-Protocol"
"""Header of every request and every answer: the protocol version of its sender as a decimal number. A message
without it comes from a version before the header existed, which counts as 0 (:func:`protocol_version`). The
version is part of what the message's MAC signs."""
HEADER_MAC = "X-Show-Mac"
HEADER_SESSION = "X-Show-Session"
HEADER_COUNTER = "X-Show-Counter"
HEADER_ANSWER_MAC = "X-Show-Answer-Mac"
"""Header of an agent's answer to a request whose MAC was right: the MAC that ties the answer to that request
(:func:`answer_mac`)."""
SESSIONLESS = "-"
"""Session id of a request that belongs to no session: ``POST /session`` and a stop without a session."""

PATH_TIME = "/time"
PATH_SESSION = "/session"
PATH_HEARTBEAT = "/heartbeat"
PATH_STATUS = "/status"
PATH_CHECK = "/check"
PATH_PREPARE = "/prepare"
PATH_ARM = "/arm"
PATH_GO = "/go"
PATH_DISARM = "/disarm"
PATH_CANCEL = "/cancel"
PATH_STOP = "/stop"
CHALLENGE_PATHS = (PATH_SESSION, PATH_CHECK, PATH_PREPARE, PATH_ARM, PATH_GO)
"""Paths of the requests that start something: their signed JSON body must carry a challenge the agent issued
within :data:`CHALLENGE_LIFETIME`, and a console asks for a new one first when the one it holds is old. The paths
that stop or call off (stop, disarm, cancel) are left out on purpose. A heartbeat carries a challenge too, but a
console never asks for one on its behalf: see :meth:`RequestVerifier.verify`."""
QUERY_TIME_NONCE = "n"
"""Query key of the random text of a clock exchange: ``GET /time?n=<32 hexadecimal digits>``."""

FIELD_SESSION = "session"
"""Key of the session id in an agent's answer to ``POST /session``."""
FIELD_CONTROLLER = "controller"
"""Key of the flag "the asking session is the controller" in an agent's answers."""
FIELD_CONSOLE_NONCE = "console_nonce"
"""Key of the random text in the body of ``POST /session``."""
FIELD_NONCE = "nonce"
"""Key of the random text in the body of ``POST /stop``."""
FIELD_ERROR = "error"
"""Key of the error code (one of the ``ERROR_*`` values) in the body of a refusal."""
FIELD_MESSAGE = "message"
"""Key of the sentence for the operator in the body of a refusal."""
FIELD_T_RECEIVE = "t_receive"
"""Key of the agent's clock reading when a ``GET /time`` request arrived [s]."""
FIELD_T_SEND = "t_send"
"""Key of the agent's clock reading when it sent the answer to ``GET /time`` [s]."""
FIELD_MAC = "mac"
"""Key of the MAC in an agent's answer to ``GET /time`` (:func:`time_mac`)."""
FIELD_CHALLENGE = "challenge"
"""Key of the challenge: in an agent's answers its newest one, in the body of a start command the one the console
holds."""
FIELD_STATUS = "status"
"""Key of the agent's status in the body of a refusal: of a command that did not fit the agent's state, and of a
heartbeat whose challenge ran out."""
FIELD_PROTOCOL = "protocol"
"""Key of the agent's own protocol version in the body of its refusal of another version."""
FIELD_CONSOLE = "console"
"""Key of the console's id in the body of a start command and of a stop: a random text a console makes once and
keeps for as long as it runs (:class:`StopMark`)."""
FIELD_STOPS = "stops"
"""Key of the console's stop count in the body of a start command (the stops it had asked for when the command
was made) and of a stop (the stops it has asked for, this one included)."""

ERROR_BAD_MAC = "bad_mac"
ERROR_UNKNOWN_SESSION = "unknown_session"
ERROR_REPLAY = "replay"
ERROR_NOT_CONTROLLER = "not_controller"
ERROR_MALFORMED = "malformed"
ERROR_STALE = "stale"
ERROR_PROTOCOL = "protocol"
"""Error code of an agent's refusal of a request of another protocol version, and of what a console raises for
an answer of an agent of another version."""

AGENT_IDLE = "IDLE"
AGENT_CHECKING = "CHECKING"
AGENT_PREPARING = "PREPARING"
AGENT_READY = "READY"
AGENT_ARMED = "ARMED"
AGENT_COUNTDOWN = "COUNTDOWN"
AGENT_DANCING = "DANCING"
AGENT_DONE = "DONE"
AGENT_STATES = (
    AGENT_IDLE,
    AGENT_CHECKING,
    AGENT_PREPARING,
    AGENT_READY,
    AGENT_ARMED,
    AGENT_COUNTDOWN,
    AGENT_DANCING,
    AGENT_DONE,
)
"""States of an agent, as its status reports them."""
AGENT_FREE_STATES = (AGENT_IDLE, AGENT_DONE)
"""Agent states without a dance process: a new session takes control at once in these."""

CONDUCTOR_SETUP = "SETUP"
CONDUCTOR_READY = "READY"
CONDUCTOR_ARMED = "ARMED"
CONDUCTOR_COUNTDOWN = "COUNTDOWN"
CONDUCTOR_RUNNING = "RUNNING"
CONDUCTOR_FINISHED = "FINISHED"
CONDUCTOR_STATES = (
    CONDUCTOR_SETUP,
    CONDUCTOR_READY,
    CONDUCTOR_ARMED,
    CONDUCTOR_COUNTDOWN,
    CONDUCTOR_RUNNING,
    CONDUCTOR_FINISHED,
)
"""States of the console's conductor, in the order of a show."""

STOP_OPERATOR = "operator_stop"
STOP_LINK_LOSS = "link_loss"
STOP_DISARM_TIMEOUT = "disarm_timeout"
STOP_AGENT_EXIT = "agent_exit"
STOP_CAUSES = (STOP_OPERATOR, STOP_LINK_LOSS, STOP_DISARM_TIMEOUT, STOP_AGENT_EXIT)
"""Why an agent stopped its dance process, as its log and status name it."""

ON_LINK_LOSS_STOP = "stop"
ON_LINK_LOSS_CONTINUE = "continue"
ON_LINK_LOSS_CHOICES = (ON_LINK_LOSS_STOP, ON_LINK_LOSS_CONTINUE)
"""What a dancing robot does when its controller falls silent (``--on-link-loss``)."""

KEY_BYTES = 32
"""Length of the shared key [bytes]; the key file holds it as twice as many hexadecimal digits."""
MAX_SESSIONS = 32
"""Sessions an agent remembers; the viewer that was silent the longest is forgotten beyond that."""
MAX_NONCES = 4096
"""Random texts of session and stop requests an agent remembers to refuse their repetition."""

_HEX_KEY = re.compile(r"[0-9a-fA-F]+")
_SESSION_ID = re.compile(r"[0-9a-f]{16,64}|-")
_NONCE = re.compile(r"[0-9A-Za-z_-]{16,128}")
_MAX_STOPS = 2**53
# largest stop count read from a body: what every JSON reader keeps exact
_MAC = re.compile(r"[0-9a-f]{64}")
_CHALLENGE = re.compile(r"[0-9a-f]{32}")
_TIME_NONCE = re.compile(r"[0-9a-f]{32}")
_VERSION = re.compile(r"0|[1-9][0-9]{0,8}")
# a protocol version as str(int) writes it; anything else in the header is no version
_AGENT_NAME = re.compile(r"\w[\w.-]{0,63}")
# the names a show preset and show_agent.py --name accept; in particular a name holds no line break, which would
# let it stand for two fields of a signed text
_MAX_COUNTER_DIGITS = 18


class KeyFileError(RuntimeError):
    """Raised when a key file cannot be written, cannot be read or does not hold a key."""


class ProtocolError(Exception):
    """A request an agent does not follow. ``status`` is the HTTP status of the refusal and ``code`` the value of
    its ``error`` field (:meth:`reply`)."""

    status = 400
    code = ERROR_MALFORMED

    def reply(self) -> dict:
        """Body of the refusal: the code for the console and the sentence for its operator."""
        return {FIELD_ERROR: self.code, FIELD_MESSAGE: str(self)}


class BadMacError(ProtocolError):
    """The request is not signed with this agent's key, or one of its three signature headers is missing or is
    not written as the signer writes it (401)."""

    status = 401
    code = ERROR_BAD_MAC


class ReplayError(ProtocolError):
    """The request is signed with the key, but it was seen before: its counter is not above the last one of its
    session, or its nonce was used already (409)."""

    status = 409
    code = ERROR_REPLAY


class UnknownSessionError(ReplayError):
    """The request is signed with the key, but for a session this agent does not know, as after a restart of the
    agent (409). The console opens a new session then."""

    code = ERROR_UNKNOWN_SESSION


class NotControllerError(ProtocolError):
    """The request is valid, but only the controller may send it and its session is a viewer (403)."""

    status = 403
    code = ERROR_NOT_CONTROLLER


class MalformedRequestError(ProtocolError):
    """The request is signed with the key, but it is not what its path needs, e.g. a session request without a
    nonce (400)."""


class StaleChallengeError(ProtocolError):
    """The request is signed with the key and new, but its body carries no challenge that this agent issued within
    :data:`CHALLENGE_LIFETIME` (409): it was signed too long ago, for another run of the agent, or without asking
    first. ``challenge`` is the agent's newest one; the refusal carries it, so the console can sign the request
    again at once."""

    status = 409
    code = ERROR_STALE

    def __init__(self, message: str, *, challenge: str | None = None, sender: Verified | None = None):
        super().__init__(message)
        self.challenge = challenge
        self.sender = sender
        """Who sent the request, when :meth:`RequestVerifier.verify` refused it for its challenge alone (the
        session is known and the counter was new); None for a session request. An agent needs it to put its
        status into the refusal of a heartbeat."""

    def reply(self) -> dict:
        reply = super().reply()
        if self.challenge is not None:
            reply[FIELD_CHALLENGE] = self.challenge
        return reply


class ProtocolVersionError(ProtocolError):
    """The request is signed with the key, for another version of this protocol than this agent speaks (426).
    Nothing of the request is followed. ``version`` is the sender's: the one the request states and its MAC
    signs, so only a console that speaks that version gets this refusal."""

    status = 426
    code = ERROR_PROTOCOL

    def __init__(self, version: int):
        super().__init__(
            f"This agent speaks protocol {PROTOCOL_VERSION}, the console that sent this request protocol"
            f" {version}: update both to the same version of the show software."
        )
        self.version = version

    def reply(self) -> dict:
        reply = super().reply()
        reply[FIELD_PROTOCOL] = PROTOCOL_VERSION
        return reply


class TimeMacError(ValueError):
    """An answer to ``GET /time`` whose MAC is missing or is not the one of this agent, this request and these
    readings."""


class MalformedAnswerError(ValueError):
    """An agent's answer that is not what the console can read (:func:`parse_agent_answer`)."""


class NoSessionError(RuntimeError):
    """Raised by a :class:`RequestSigner` asked to sign a session request before it has a session."""


def new_key_text() -> str:
    """A new random key as the text of a key file: 64 hexadecimal digits."""
    return secrets.token_hex(KEY_BYTES)


def parse_key(text: str, source: str = "the key") -> bytes:
    """The key a key file's text holds. ``source`` names the file in the refusal.

    The text must be exactly 64 hexadecimal digits (white space around them is ignored). A shorter, longer or
    otherwise different text is refused instead of being used as a weaker key, and so is one byte repeated 32
    times, which no random generator writes.
    """
    digits = text.strip()
    if len(digits) != 2 * KEY_BYTES or not _HEX_KEY.fullmatch(digits):
        raise KeyFileError(
            f"{source} must hold {2 * KEY_BYTES} hexadecimal digits ({KEY_BYTES} random bytes); it holds"
            f" {len(digits)} characters{'' if _HEX_KEY.fullmatch(digits) else ' that are not all hexadecimal'}."
            " Make one with: show_console.py --new-key <file>."
        )
    key = bytes.fromhex(digits)
    if len(set(key)) == 1:
        raise KeyFileError(f"{source} repeats one byte; make a random one with: show_console.py --new-key <file>.")
    return key


def write_key_file(path: str | Path) -> Path:
    """Write a new random key to ``path``, readable by its owner only, and return the path.

    An existing file is never replaced: a console and agents that hold the old key would silently stop
    understanding each other.
    """
    path = Path(path)
    try:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError as error:
        raise KeyFileError(f"{path} exists already; remove it first or choose another name.") from error
    except OSError as error:
        raise KeyFileError(f"The key file {path} cannot be written: {error}") from error
    with os.fdopen(descriptor, "w", encoding="ascii") as file:
        file.write(new_key_text() + "\n")
    return path


def load_key(path: str | Path) -> bytes:
    """Read the key of a key file; raise :class:`KeyFileError` naming the file when it holds none."""
    path = Path(path)
    try:
        text = path.read_text(encoding="ascii")
    except (OSError, ValueError) as error:
        raise KeyFileError(f"The key file {path} cannot be read: {error}") from error
    return parse_key(text, source=f"The key file {path}")


def body_digest(body: bytes) -> str:
    """SHA-256 of a request body as hexadecimal digits (of ``b""`` for a request without a body)."""
    return hashlib.sha256(body).hexdigest()


def check_agent_name(agent: object) -> str:
    """``agent`` when it can be the name in a signed text, else ``ValueError``: 1 to 64 letters, digits, ``_``,
    ``-`` or ``.``, as a show preset and ``show_agent.py --name`` take them."""
    if not isinstance(agent, str) or not _AGENT_NAME.fullmatch(agent):
        raise ValueError(f"the agent name must be 1 to 64 letters, digits, '_', '-' or '.', not {agent!r}")
    return agent


def canonical_string(
    method: str,
    path: str,
    agent: str,
    session_id: str,
    counter: int,
    body: bytes = b"",
    *,
    version: int = PROTOCOL_VERSION,
) -> str:
    """The text a request's MAC is computed over.

    ``path`` is the request target exactly as it is sent, a query included; ``method`` is upper case. ``agent``
    is the name of the robot the request is for: every robot holds the same key, and without the name a request
    for one robot would be a valid request at every other. The body enters as its digest, so the signed bytes
    must be the sent bytes. ``version`` is the protocol version the request states in :data:`HEADER_PROTOCOL`
    (:func:`protocol_version` of its headers; this side's own when it signs): signed, the header cannot be taken
    out or changed on the way without the MAC turning wrong.
    """
    return "\n".join([method.upper(), path, agent, session_id, str(counter), body_digest(body), str(int(version))])


def sign(
    key: bytes,
    method: str,
    path: str,
    agent: str,
    session_id: str,
    counter: int,
    body: bytes = b"",
    *,
    version: int = PROTOCOL_VERSION,
) -> str:
    """Value of the ``X-Show-Mac`` header of a request: HMAC-SHA256 of its canonical string, hexadecimal."""
    canonical = canonical_string(method, path, agent, session_id, counter, body, version=version)
    return hmac.new(key, canonical.encode("utf-8"), hashlib.sha256).hexdigest()


def new_nonce() -> str:
    """A random text for a session or stop request (32 hexadecimal digits)."""
    return secrets.token_hex(16)


def encode_body(message: Mapping) -> bytes:
    """A JSON message as the bytes to sign and send (compact, keys sorted, UTF-8)."""
    return json.dumps(message, separators=(",", ":"), sort_keys=True).encode("utf-8")


def time_reply(t_receive: float, t_send: float) -> dict:
    """The two clock readings of an answer to a clock exchange [s]: when the request arrived and when the answer
    leaves. Without a MAC this is the answer of the console to its own page; an agent answers with
    :func:`signed_time_reply`."""
    return {FIELD_T_RECEIVE: t_receive, FIELD_T_SEND: t_send}


def parse_time_reply(reply: Mapping) -> tuple[float, float]:
    """``(t_receive, t_send)`` of an answer to a clock exchange; ``ValueError`` for anything else.

    Anything else includes readings that are no finite numbers: an answer is not signed before its MAC is
    checked, and an integer of hundreds of digits would leave ``float()`` as an ``OverflowError``.
    """
    try:
        t_receive, t_send = reply[FIELD_T_RECEIVE], reply[FIELD_T_SEND]
        for value in (t_receive, t_send):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError("a reading is not a finite number")
        return float(t_receive), float(t_send)
    except (LookupError, TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"not an answer to {PATH_TIME}: {_shortened(reply)}") from error


def time_request_path(nonce: str) -> str:
    """Request target of one clock exchange: ``/time?n=<nonce>``, with a new :func:`new_nonce` for each."""
    return f"{PATH_TIME}?{QUERY_TIME_NONCE}={nonce}"


def time_nonce(query: Mapping) -> str:
    """The random text of a clock exchange, from the query of its request; :class:`MalformedRequestError` (400)
    unless it is 32 lower-case hexadecimal digits.

    The agent signs this text for whoever asks, so it must not be able to hold anything but a random number.
    """
    nonce = query.get(QUERY_TIME_NONCE) if isinstance(query, Mapping) else None
    if not isinstance(nonce, str) or not _TIME_NONCE.fullmatch(nonce):
        raise MalformedRequestError(
            f"A clock exchange is GET {PATH_TIME}?{QUERY_TIME_NONCE}=<32 hexadecimal digits, lower case>."
        )
    return nonce


def time_mac(
    key: bytes, agent: str, nonce: str, t_receive: float, t_send: float, *, version: int = PROTOCOL_VERSION
) -> str:
    """MAC of an agent's answer to ``GET /time?n=<nonce>``, hexadecimal: HMAC-SHA256 with the key over
    ``"\\n".join(["time", agent, nonce, repr(t_receive), repr(t_send), str(version)])``.

    The readings enter as ``repr(float(...))``, the text that JSON carries without loss, so both sides compute
    over the same digits. ``version`` is the protocol version the answer states in :data:`HEADER_PROTOCOL`. The
    text starts with a word no request method is, so this MAC is never one of a request.
    """
    text = "\n".join(["time", agent, nonce, repr(float(t_receive)), repr(float(t_send)), str(int(version))])
    return hmac.new(key, text.encode("utf-8"), hashlib.sha256).hexdigest()


def signed_time_reply(
    key: bytes, agent: str, nonce: str, t_receive: float, t_send: float, *, version: int = PROTOCOL_VERSION
) -> dict:
    """An agent's answer to ``GET /time?n=<nonce>``: its clock when the request arrived and when the answer
    leaves [s], and the MAC that ties the two to this agent, this request and the protocol version the answer
    states in its header (``version``: the agent's own).

    Read ``t_send`` right before the call: the time the MAC takes then counts as travel time of the answer,
    which the uncertainty of the measurement covers, instead of shifting the reading. ``nonce`` is checked as
    :func:`time_nonce` checks it (:class:`MalformedRequestError`), since it comes from whoever asked.
    """
    nonce = time_nonce({QUERY_TIME_NONCE: nonce})
    return {
        FIELD_T_RECEIVE: t_receive,
        FIELD_T_SEND: t_send,
        FIELD_MAC: time_mac(key, agent, nonce, t_receive, t_send, version=version),
    }


def check_time_reply(key: bytes, agent: str, nonce: str, reply: Mapping, version: int) -> tuple[float, float]:
    """``(t_receive, t_send)`` of an agent's answer to ``GET /time?n=<nonce>`` whose MAC is right and which is
    of this protocol version. ``version`` is the one the answer states (:func:`protocol_version` of its headers).

    Raises ``ValueError`` for an answer without two finite readings, :class:`TimeMacError` (a ``ValueError``)
    for a missing or wrong MAC: the answer of another robot, of another exchange, or one whose readings or
    version header were changed on the way, and ``ValueError`` with the words of :func:`version_mismatch_text`
    for the signed answer of an agent of another version. No such exchange must be measured with
    (``show_clock.measure_offset(check=...)``).
    """
    t_receive, t_send = parse_time_reply(reply)
    mac = reply.get(FIELD_MAC)
    if not isinstance(mac, str) or not _MAC.fullmatch(mac):
        raise TimeMacError(f"the answer to {PATH_TIME} carries no MAC")
    expected = time_mac(key, agent, nonce, t_receive, t_send, version=version)
    if not hmac.compare_digest(expected.encode("ascii"), mac.encode("ascii")):
        raise TimeMacError(f"the answer to {PATH_TIME} is not signed by the agent {agent!r} for this exchange")
    if version != PROTOCOL_VERSION:
        raise ValueError(f"the answer to {PATH_TIME} is not used: {version_mismatch_text(version)}")
    return t_receive, t_send


def answer_mac(
    key: bytes, agent: str, request_mac: str, status: int, body: bytes, version: int = PROTOCOL_VERSION
) -> str:
    """Value of the ``X-Show-Answer-Mac`` header of an agent's answer, hexadecimal: HMAC-SHA256 with the key over
    ``"\\n".join(["answer", agent, request_mac, str(status), sha256hex(body), str(version)])``.

    ``request_mac`` is the ``X-Show-Mac`` of the request that is answered, as it was sent. It stands for
    everything that request signed (method, path with its query, agent name, session, counter, body, version),
    and no two requests of a console share it, so the answer fits that request only. ``status`` is the HTTP
    status of the answer and ``body`` its bytes as they are sent: a refusal cannot be turned into an acceptance,
    nor one status report into another. ``version`` is the protocol version the answer states in
    :data:`HEADER_PROTOCOL`: the version a console reads there is the agent's word, or the MAC is wrong. The
    text starts with a word no request method is (a request's canonical text starts with its method in upper
    case), so this MAC is never one of a request or of a clock answer.
    """
    text = "\n".join(["answer", agent, request_mac, str(int(status)), body_digest(body), str(int(version))])
    return hmac.new(key, text.encode("utf-8"), hashlib.sha256).hexdigest()


def protocol_version(headers: Mapping) -> int:
    """The protocol version the sender of a message states in its headers (:data:`HEADER_PROTOCOL`); 0 for a
    message without the header and for a value that is no version: neither is written by a sender that knows
    the header. This reading is also the version a MAC of the message is checked with, so whatever is done to
    the header of a signed message of version 1 or later either leaves the version or spoils the MAC."""
    text = _header(headers, HEADER_PROTOCOL)
    return int(text) if text is not None and _VERSION.fullmatch(text) else 0


def unsigned_headers() -> dict[str, str]:
    """The headers of a request that carries no signature (the clock exchange): this side's protocol version."""
    return {HEADER_PROTOCOL: str(PROTOCOL_VERSION)}


def version_mismatch_text(agent_version: int, console_version: int = PROTOCOL_VERSION) -> str:
    """The console's words for a robot whose agent speaks another protocol version than the console."""
    return f"agent speaks protocol {agent_version}, this console {console_version}: update both"


@dataclass(frozen=True)
class StopMark:
    """How many stops a console had asked for when it made a message.

    A command that left the console before a stop can reach the agent after it: a link may hold one request
    and let the next one pass. The counter of the session does not tell (a stop needs none), and the challenge
    of the command is good for :data:`CHALLENGE_LIFETIME`. So the console counts the stops it asks for, writes
    the count into every start command when the command is made and into every stop, and the agent carries out
    no start command that is older than a stop it has followed (``show_supervisor.Supervisor.submit``).

    Attributes:
        console: Id of the console: counts of different consoles are not compared.
        stops: The console's stop count when the message was made.
    """

    console: str
    stops: int

    def fields(self) -> dict:
        """The mark as the two keys of a JSON body."""
        return {FIELD_CONSOLE: self.console, FIELD_STOPS: self.stops}


def stop_mark(message: object) -> StopMark | None:
    """The stop mark a JSON body (as bytes or parsed) carries, or None for a body without a well-formed one.

    A message without a mark is one of a console that does not count its stops: a command of it is held
    against no stop, and a stop of it holds no command back.
    """
    if isinstance(message, (bytes, bytearray)):
        try:
            message = json.loads(message) if message else None
        except (ValueError, RecursionError):
            return None
    if not isinstance(message, Mapping):
        return None
    console, stops = message.get(FIELD_CONSOLE), message.get(FIELD_STOPS)
    if not isinstance(console, str) or not _NONCE.fullmatch(console):
        return None
    if isinstance(stops, bool) or not isinstance(stops, int) or not 0 <= stops <= _MAX_STOPS:
        return None
    return StopMark(console, stops)


def stale_heartbeat_status(reply: object) -> dict | None:
    """The agent's status from the body of its refusal of a heartbeat as stale, or None when the body is not
    that refusal or carries no status.

    Give it the body of an answer whose MAC was right and no other. The heartbeat did not count for the agent,
    but its answer is the agent's own and says what the answer to a heartbeat says.
    """
    if not isinstance(reply, Mapping) or reply.get(FIELD_ERROR) != ERROR_STALE:
        return None
    status = reply.get(FIELD_STATUS)
    return status if isinstance(status, dict) else None


def _same_mac(expected: str, given: object) -> bool:
    """Whether ``given`` is the MAC ``expected``, compared in constant time; anything that is not written as a
    MAC is not."""
    if not isinstance(given, str) or not _MAC.fullmatch(given):
        return False
    return hmac.compare_digest(expected.encode("ascii"), given.encode("ascii"))


def parse_agent_answer(parse: Callable[[Any], _Parsed], answer: Any) -> _Parsed:
    """``parse(answer)`` for an agent's answer, with every way a hostile answer can fail turned into one error.

    A refusal may not be signed at all, and a signed answer says who sent it, not that it is well formed (an
    agent of another version, a fault). So its content may be anything: a missing key, a list where a number
    belongs, an integer too large for a
    float, a zero where a divisor belongs, a nesting deeper than the interpreter recurses. Whatever ``parse``
    raises for those (``ValueError``, ``TypeError``, ``LookupError``, ``AttributeError``, ``ArithmeticError``,
    which includes ``OverflowError``, and ``RecursionError``) leaves as :class:`MalformedAnswerError`, a
    ``ValueError``, so that no such answer ends a thread of the console.
    """
    try:
        return parse(answer)
    except (ValueError, TypeError, LookupError, AttributeError, ArithmeticError, RecursionError) as error:
        raise MalformedAnswerError(
            f"the agent's answer is malformed ({type(error).__name__}: {_shortened(error)})"
        ) from error


def _shortened(value: object, limit: int = 200) -> str:
    """``value`` as text for a message, cut to ``limit`` characters: an answer may be megabytes long."""
    try:
        text = str(value) if isinstance(value, (str, Exception)) else repr(value)
    except (RecursionError, ValueError):
        # a nesting too deep to print, or an integer of more digits than Python turns into text
        text = f"<{type(value).__name__}>"
    return text if len(text) <= limit else text[:limit] + "..."


def parse_host_port(text: str, default_port: int | None = None) -> tuple[str, int]:
    """``(host, port)`` of an address written as ``HOST:PORT`` or, with a default port, as ``HOST``.

    Raises ``ValueError`` with the reason. An address with a scheme or a path (``http://...``) is refused: the
    protocol is fixed, and silently cutting a URL apart would hide a typing mistake.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("must be HOST:PORT, not empty")
    host, separator, port_text = text.strip().rpartition(":")
    if not separator:
        host, port_text = port_text, ""
    if not host or not re.fullmatch(r"[0-9A-Za-z.-]+", host):
        raise ValueError(f"must be HOST:PORT with a host name or an IPv4 address, not {text!r}")
    if not separator and default_port is not None:
        return host, default_port
    if not port_text.isascii() or not port_text.isdigit() or not 0 < int(port_text) < 65536:
        raise ValueError(f"must be HOST:PORT with a port between 1 and 65535, not {text!r}")
    return host, int(port_text)


@dataclass(frozen=True)
class Verified:
    """Who sent a request that passed :class:`RequestVerifier`."""

    session: str | None
    """Id of the session, or None for a stop that came without one."""
    controller: bool
    """Whether that session is the controller now."""
    counter: int
    """Counter of the request."""


class _Session:
    """What a verifier keeps of one session."""

    __slots__ = ("counter", "last_heartbeat", "last_seen")

    def __init__(self, now: float):
        self.counter = 0
        self.last_seen = now
        self.last_heartbeat = now


def _header(headers: Mapping, name: str) -> str | None:
    """Value of a header, whatever the case of its name (a plain dict is not case-insensitive by itself)."""
    value = headers.get(name)
    if value is None:
        lowered = name.lower()
        value = next((headers[key] for key in headers if isinstance(key, str) and key.lower() == lowered), None)
    return value if isinstance(value, str) else None


def _path_only(path: str) -> str:
    return path.partition("?")[0]


def _body_text(body: bytes, field: str, pattern: re.Pattern) -> str | None:
    """The text a JSON body carries under ``field`` when it matches ``pattern``, else None."""
    try:
        message = json.loads(body)
    except (ValueError, RecursionError):
        return None
    text = message.get(field) if isinstance(message, dict) else None
    return text if isinstance(text, str) and pattern.fullmatch(text) else None


class ChallengeIssuer:
    """Agent side: issues the challenges of its answers and tells whether a request carries a recent one.

    .. code-block:: python

        challenges = ChallengeIssuer()
        answer["challenge"] = challenges.current()      # in every status, heartbeat, session and command answer
        challenges.check(message.get("challenge"))      # StaleChallengeError (409) unless issued within 2 s

    A challenge is 16 random bytes as 32 hexadecimal digits. :meth:`current` issues a new one when the newest is
    older than ``period``; one is accepted for ``lifetime`` after it was issued, any number of times (the
    counters are what makes a request single-use). A request that carries a recent challenge was signed after
    that challenge left the agent, which bounds the time it can have spent on the way. :meth:`vouches_until`
    tells when a challenge ran or runs out, for the heartbeats; for that the issue times are kept twice the
    lifetime, so the memory holds about ``2 * lifetime / period`` of them. :class:`RequestVerifier` owns one and
    checks the paths of :data:`CHALLENGE_PATHS` and the heartbeats with it. The request threads of an HTTP
    server may call it at the same time; ``now`` is the agent's monotonic clock.
    """

    def __init__(
        self,
        now: Callable[[], float] = time.monotonic,
        *,
        period: float = CHALLENGE_PERIOD,
        lifetime: float = CHALLENGE_LIFETIME,
    ):
        self._now = now
        self._period = period
        self._lifetime = lifetime
        self._lock = threading.Lock()
        # insertion order is the age: the last one is the newest
        self._issued: OrderedDict[str, float] = OrderedDict()

    def current(self) -> str:
        """The newest challenge, for an answer; a new one when there is none or it is older than the period."""
        with self._lock:
            return self._current(self._now())

    def is_current(self, challenge: object) -> bool:
        """Whether this issuer issued ``challenge`` at most the lifetime ago."""
        with self._lock:
            return self._is_current(challenge, self._now())

    def vouches_until(self, challenge: object) -> float | None:
        """The time on the issuer's clock up to which a request that carries ``challenge`` shows its sender
        alive: the issue time plus the lifetime. None for a text this issuer did not issue or has forgotten."""
        with self._lock:
            issued = self._issued.get(challenge) if isinstance(challenge, str) else None
            return None if issued is None else issued + self._lifetime

    def check(self, challenge: object) -> None:
        """Raise :class:`StaleChallengeError` unless this issuer issued ``challenge`` at most the lifetime ago;
        None (a body without one) and a text it never issued are refused the same way."""
        if not self.is_current(challenge):
            raise self.refusal()

    def refusal(self, sender: Verified | None = None) -> StaleChallengeError:
        """The refusal of a request without a current challenge; it carries the newest one, for the console to
        sign the next request with. ``sender``: who sent the request, when that is known."""
        return StaleChallengeError(
            f"The request carries no challenge this agent issued in the last {self._lifetime:g} s; it was signed"
            " too long ago or before the agent was last started. Sign it again with the challenge of this answer.",
            challenge=self.current(),
            sender=sender,
        )

    def _is_current(self, challenge: object, now: float) -> bool:
        issued = self._issued.get(challenge) if isinstance(challenge, str) else None
        return issued is not None and now - issued <= self._lifetime

    def _current(self, now: float) -> str:
        """The newest challenge, issued now when it is due. Call with the lock held."""
        # one that ran out less than a lifetime ago still dates a heartbeat (vouches_until)
        while self._issued and now - next(iter(self._issued.values())) > 2.0 * self._lifetime:
            self._issued.popitem(last=False)
        if self._issued:
            newest = next(reversed(self._issued))
            if now - self._issued[newest] <= self._period:
                return newest
        newest = secrets.token_hex(16)
        self._issued[newest] = now
        return newest


class ChallengeCache:
    """Console side: the last challenge of one agent and the local time it arrived.

    .. code-block:: python

        challenges = ChallengeCache(now=local_clock)
        challenges.remember(reply)                      # every answer the agent signed, a refusal too
        if not challenges.is_fresh():                   # none yet, or it arrived more than 1 s ago
            challenges.remember(get_status())
        body = encode_body(challenges.attach({"show_id": show_id}))     # a start command
        body = encode_body(challenges.attach(heartbeat))                # a heartbeat: whatever is held, no asking

    Give it the answers whose MAC was right (:meth:`RequestSigner.check_answer`) and no others. A text that is
    not the agent's challenge would do no more than have the agent refuse the next command as stale and not
    count the next heartbeat, which is the safe direction; but it is somebody else's choice of when. An answer
    that repeats the challenge the cache holds does not make it younger: its age counts from the first answer
    that carried it. Threads may share a cache.
    """

    def __init__(self, now: Callable[[], float] = time.monotonic, *, refresh: float = CHALLENGE_REFRESH):
        self._now = now
        self._refresh = refresh
        self._lock = threading.Lock()
        self._challenge: str | None = None
        self._arrived = 0.0

    @property
    def challenge(self) -> str | None:
        """The challenge of the last answer that carried one, or None."""
        with self._lock:
            return self._challenge

    def remember(self, reply: object) -> bool:
        """Take the challenge of an agent's answer (status, heartbeat, session, command or a refusal); returns
        whether the answer carried a well-formed one. Anything else leaves the cache as it was."""
        challenge = reply.get(FIELD_CHALLENGE) if isinstance(reply, Mapping) else None
        if not isinstance(challenge, str) or not _CHALLENGE.fullmatch(challenge):
            return False
        with self._lock:
            if challenge != self._challenge:
                self._challenge, self._arrived = challenge, self._now()
        return True

    def age(self) -> float | None:
        """Time since the held challenge first arrived [s], or None without one."""
        with self._lock:
            return None if self._challenge is None else self._now() - self._arrived

    def is_fresh(self) -> bool:
        """Whether a challenge is held that arrived at most ``refresh`` ago; if not, ask for the agent's status
        before a request that must carry one."""
        age = self.age()
        return age is not None and age <= self._refresh

    def attach(self, message: Mapping | None = None) -> dict:
        """A copy of ``message`` with the held challenge under :data:`FIELD_CHALLENGE`; without one the copy
        carries none, and the agent answers ``stale`` together with a challenge to use."""
        attached = dict(message or {})
        attached.pop(FIELD_CHALLENGE, None)
        challenge = self.challenge
        if challenge is not None:
            attached[FIELD_CHALLENGE] = challenge
        return attached

    def forget(self) -> None:
        """Drop the challenge, e.g. together with the session of an agent that was started again."""
        with self._lock:
            self._challenge = None


class RequestVerifier:
    """Agent side: checks the signature of every request and owns the sessions.

    .. code-block:: python

        verifier = RequestVerifier(load_key("show.key"), agent="left")      # the agent's --name
        try:
            who = verifier.verify(request.method, request.target, request.headers, request.body)
        except ProtocolError as error:
            return error.status, error.reply(), None
        answer["challenge"] = verifier.challenge()

    Every method takes the request as it arrived: the method, the request target (the path with its query), the
    headers (any mapping; names are matched whatever their case) and the body bytes. The MAC is compared in
    constant time and checked before anything else, so somebody without the key learns nothing about sessions and
    cannot use up a counter. It covers ``agent``, this agent's name: a request signed for another robot is a
    wrong MAC here. The request threads of an HTTP server may call it at the same time.

    Version: the MAC of a request is checked with the version the request states, so a request passes that
    check only with the version header its sender signed. :meth:`open_session` and :meth:`verify` then refuse a
    request of another version than :data:`PROTOCOL_VERSION` (:class:`ProtocolVersionError`, 426), before
    anything of it is used. :meth:`verify_stop` has no such rule: a stop that a console of any version signed
    is followed.

    Freshness: :meth:`open_session`, and :meth:`verify` for the other paths of :data:`CHALLENGE_PATHS` and for
    a heartbeat, refuse a request whose JSON body carries no challenge of ``challenges`` that is still current
    (:class:`StaleChallengeError`, 409); put :meth:`challenge` into every answer. :meth:`verify_stop` never
    looks at a challenge, and neither does :meth:`verify` for a status question, a disarm or a cancel.

    Answers: :meth:`answer_headers` gives the headers of an answer: this agent's protocol version, and for a
    request whose MAC was right the MAC that signs the answer for it. Ask it for every answer, whatever the
    handler did (``show_http.JsonHttpServer.answer_headers`` is the place): there is nothing to decide per
    answer.

    The controller rule: a new session becomes the controller when there is none, when the agent has no dance
    process (``agent_idle``), or when the controller's last heartbeat is older than ``controller_timeout``;
    otherwise it is a viewer. The session it replaces becomes a viewer. A heartbeat is a verified
    ``POST /heartbeat`` of the controller, dated by the challenge it carries (:meth:`verify`); opening the
    session counts as its first one.
    """

    def __init__(
        self,
        key: bytes,
        now: Callable[[], float] = time.monotonic,
        *,
        agent: str,
        controller_timeout: float = CONTROLLER_TIMEOUT,
        max_sessions: int = MAX_SESSIONS,
        max_nonces: int = MAX_NONCES,
        challenges: ChallengeIssuer | None = None,
    ):
        if len(key) != KEY_BYTES:
            raise ValueError(f"the key must be {KEY_BYTES} bytes, not {len(key)}")
        self._key = key
        self._agent = check_agent_name(agent)
        self._now = now
        self._challenges = challenges if challenges is not None else ChallengeIssuer(now)
        self._controller_timeout = controller_timeout
        self._max_sessions = max(1, max_sessions)
        self._max_nonces = max(1, max_nonces)
        self._lock = threading.Lock()
        self._sessions: dict[str, _Session] = {}
        self._controller: str | None = None
        # insertion order is the age: the oldest nonce is the one forgotten when the memory is full
        self._nonces: OrderedDict[str, None] = OrderedDict()

    @property
    def agent(self) -> str:
        """Name of this agent, which every request must be signed for."""
        return self._agent

    def challenge(self) -> str:
        """The newest challenge, for the answer that is being built (key :data:`FIELD_CHALLENGE`)."""
        return self._challenges.current()

    def signed_time_reply(self, nonce: str | None, t_receive: float, t_send: float) -> dict:
        """This agent's answer to ``GET /time?n=<nonce>`` (:func:`signed_time_reply` with its key, its name and
        its protocol version, the one :meth:`answer_headers` writes into the answer's header);
        :class:`MalformedRequestError` (400) for a missing or malformed nonce. The request itself needs no
        signature, no session and no challenge."""
        return signed_time_reply(self._key, self._agent, nonce, t_receive, t_send, version=PROTOCOL_VERSION)

    def answer_headers(
        self, method: str, path: str, headers: Mapping, body: bytes, status: int, answer: bytes
    ) -> dict[str, str]:
        """The protocol headers of this agent's answer to a request: ``status`` and the body bytes ``answer``
        as they are sent, for the request as it arrived (``method``, ``path``, ``headers``, ``body``).

        Every answer: :data:`HEADER_PROTOCOL`, this agent's protocol version. For a request whose MAC is right,
        whatever became of it (carried out, refused as a replay, as stale, as a viewer's, as malformed, as of
        another version) also :data:`HEADER_ANSWER_MAC` (:func:`answer_mac`), which signs the answer together
        with that version; for any other request no MAC. Somebody without the key has no request with a right
        MAC but the ones a console sent, version header included, so a signed answer always says what this
        agent did with a request of a console. Nothing is remembered here and no counter is used: call it once
        per answer, after the handler.
        """
        version = PROTOCOL_VERSION
        answered = {HEADER_PROTOCOL: str(version)}
        try:
            self._authenticate(method, path, headers, body)
        except BadMacError:
            return answered
        request_mac = _header(headers, HEADER_MAC)
        answered[HEADER_ANSWER_MAC] = answer_mac(self._key, self._agent, request_mac, status, answer, version)
        return answered

    def open_session(self, method: str, path: str, headers: Mapping, body: bytes, *, agent_idle: bool) -> Verified:
        """Check a ``POST /session`` request and create its session; the answer carries ``Verified.session``.

        ``agent_idle``: whether the agent is in one of :data:`AGENT_FREE_STATES` now. A session request that is
        sent a second time is refused (:class:`ReplayError`): accepted, a recorded one would take the control
        away from the console that runs the show. One that was held back is refused as well
        (:class:`StaleChallengeError`, before its nonce is used up): its body must carry a current challenge.
        One of a console of another protocol version is refused before either (:class:`ProtocolVersionError`).
        """
        session_id, counter, version = self._authenticate(method, path, headers, body)
        self._check_version(version)
        nonce = _body_text(body, FIELD_CONSOLE_NONCE, _NONCE)
        if session_id != SESSIONLESS or counter != 0 or nonce is None:
            raise MalformedRequestError(
                f"A session request is signed with the session {SESSIONLESS!r} and the counter 0 and carries a"
                f" {FIELD_CONSOLE_NONCE} of 16 to 128 letters, digits, '-' or '_'."
            )
        self._challenges.check(_body_text(body, FIELD_CHALLENGE, _CHALLENGE))
        with self._lock:
            self._use_nonce(f"session:{nonce}")
            now = self._now()
            current = self._sessions.get(self._controller) if self._controller is not None else None
            takes_control = current is None or agent_idle or now - current.last_heartbeat > self._controller_timeout
            new_id = secrets.token_hex(16)
            self._sessions[new_id] = _Session(now)
            if takes_control:
                self._controller = new_id
            self._forget_silent_viewers()
            return Verified(session=new_id, controller=takes_control, counter=0)

    def verify(
        self, method: str, path: str, headers: Mapping, body: bytes = b"", *, controller_only: bool = False
    ) -> Verified:
        """Check a request of a session: the MAC, that the session is known, that its counter grew.

        Raises :class:`BadMacError` (401), :class:`ProtocolVersionError` (426) for a sender of another protocol
        version, :class:`UnknownSessionError` or :class:`ReplayError` (409), with ``controller_only``
        :class:`NotControllerError` (403) for a viewer, and last, for a path of :data:`CHALLENGE_PATHS` and for
        a heartbeat, :class:`StaleChallengeError` (409) for a body without a current challenge. A stale request
        has used up its counter: the console signs the next one anew. Its refusal names the sender
        (``StaleChallengeError.sender``), for an agent that answers a stale heartbeat with its status.

        A verified ``POST /heartbeat`` of the controller renews its heartbeat (:meth:`heartbeat_age`) up to the
        moment its challenge runs out: to now with a current challenge, to that moment in the past with one that
        ran out, not at all without one of this agent. A challenge shows that the console signed after it was
        issued and nothing about how long ago, so this is the longest a heartbeat can vouch for its console
        whatever kept it on the way, and a console whose challenge is old only because answers got lost is not
        taken for silent before it was. The stale one is refused all the same: the refusal brings the challenge
        for the next heartbeat.
        """
        session_id, counter, version = self._authenticate(method, path, headers, body)
        self._check_version(version)
        heartbeat = method.upper() == "POST" and _path_only(path) == PATH_HEARTBEAT
        needs_challenge = heartbeat or _path_only(path) in CHALLENGE_PATHS
        challenge = _body_text(body, FIELD_CHALLENGE, _CHALLENGE) if needs_challenge else None
        current = needs_challenge and self._challenges.is_current(challenge)
        vouched_until = self._challenges.vouches_until(challenge) if heartbeat else None
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                raise UnknownSessionError("This agent does not know the session; open a new one.")
            if counter <= session.counter:
                raise ReplayError(f"The counter {counter} is not above the session's last one, {session.counter}.")
            now = self._now()
            session.counter = counter
            session.last_seen = now
            controller = session_id == self._controller
            if controller and vouched_until is not None:
                session.last_heartbeat = max(session.last_heartbeat, min(now, vouched_until))
            if controller_only and not controller:
                raise NotControllerError("Another console controls this robot; this one can watch and stop.")
        sender = Verified(session=session_id, controller=controller, counter=counter)
        if needs_challenge and not current:
            raise self._challenges.refusal(sender)
        return sender

    def verify_stop(self, method: str, path: str, headers: Mapping, body: bytes = b"") -> Verified:
        """Check a ``POST /stop`` request, which any holder of the key may send in any state.

        The MAC must be right, and the request must be new in one of two ways: its session is known and its
        counter grew, or its body carries a ``nonce`` this agent has not seen. The second way needs no session
        and no order (:meth:`RequestSigner.stop_request`): a stop is followed although the agent restarted, the
        console lost its session, or a later request overtook it. A recorded stop that is sent again is new in
        neither way and is refused (:class:`ReplayError`, or :class:`UnknownSessionError` without a nonce).
        The nonces are kept in memory, so the protection does not outlive the agent process. A stop needs no
        challenge and no protocol version: a stop that arrives late, or from a console of another version, is
        still a stop. Its MAC covers the version it states like that of every request, so a stop whose version
        header was taken out or changed on the way is refused as one nobody signed (401), and nothing of it is
        used up.
        """
        session_id, counter, _ = self._authenticate(method, path, headers, body)
        nonce = _body_text(body, FIELD_NONCE, _NONCE)
        with self._lock:
            session = self._sessions.get(session_id)
            counter_grew = session is not None and counter > session.counter
            nonce_is_new = nonce is not None and f"stop:{nonce}" not in self._nonces
            if not counter_grew and not nonce_is_new:
                if session is None and nonce is None:
                    raise UnknownSessionError("This agent does not know the session, and the stop carries no nonce.")
                raise ReplayError("This stop request was received before.")
            if nonce_is_new:
                self._use_nonce(f"stop:{nonce}")
            if session is None:
                return Verified(session=None, controller=False, counter=counter)
            if counter_grew:
                session.counter = counter
            session.last_seen = self._now()
            return Verified(session=session_id, controller=session_id == self._controller, counter=counter)

    def is_controller(self, session_id: str | None) -> bool:
        """Whether ``session_id`` is the controller now."""
        with self._lock:
            return session_id is not None and session_id == self._controller

    def has_controller(self) -> bool:
        """Whether any session is the controller."""
        with self._lock:
            return self._controller is not None

    def heartbeat_age(self) -> float | None:
        """Time since the controller's last heartbeat [s], or None while no session is the controller."""
        with self._lock:
            session = self._sessions.get(self._controller) if self._controller is not None else None
            return None if session is None else self._now() - session.last_heartbeat

    def session_count(self) -> int:
        """Number of sessions this verifier knows."""
        with self._lock:
            return len(self._sessions)

    def _authenticate(self, method: str, path: str, headers: Mapping, body: bytes) -> tuple[str, int, int]:
        """Session id, counter and protocol version of a request whose MAC is right; :class:`BadMacError`
        otherwise. The version is the one the request states, and the MAC is checked with it: a console of
        another version is known as such, and a version header that is not the signed one is a wrong MAC."""
        session_id = _header(headers, HEADER_SESSION)
        counter_text = _header(headers, HEADER_COUNTER)
        mac = _header(headers, HEADER_MAC)
        if session_id is None or counter_text is None or mac is None:
            raise BadMacError(f"The request lacks {HEADER_MAC}, {HEADER_SESSION} or {HEADER_COUNTER}.")
        # the signer writes the counter as str(int): another spelling of the same number is not its request
        well_formed = (
            _SESSION_ID.fullmatch(session_id)
            and _MAC.fullmatch(mac)
            and counter_text.isascii()
            and counter_text.isdigit()
            and len(counter_text) <= _MAX_COUNTER_DIGITS
            and str(int(counter_text)) == counter_text
        )
        if not well_formed:
            raise BadMacError("The signature headers of the request are not written as the console writes them.")
        counter = int(counter_text)
        version = protocol_version(headers)
        expected = sign(self._key, method, path, self._agent, session_id, counter, body, version=version)
        if not hmac.compare_digest(expected.encode("ascii"), mac.encode("ascii")):
            raise BadMacError(
                "The request is not signed with this agent's key for this agent's name; the key file and the"
                " robot's name must be the same on the console and on the robot."
            )
        return session_id, counter, version

    @staticmethod
    def _check_version(version: int) -> None:
        """:class:`ProtocolVersionError` unless ``version``, the one a request was signed for, is this agent's."""
        if version != PROTOCOL_VERSION:
            raise ProtocolVersionError(version)

    def _use_nonce(self, nonce: str) -> None:
        """Remember a nonce; :class:`ReplayError` when it was used before. Call with the lock held."""
        if nonce in self._nonces:
            raise ReplayError("This request was received before.")
        self._nonces[nonce] = None
        while len(self._nonces) > self._max_nonces:
            self._nonces.popitem(last=False)

    def _forget_silent_viewers(self) -> None:
        """Keep at most ``max_sessions`` sessions, never dropping the controller. Call with the lock held."""
        while len(self._sessions) > self._max_sessions:
            viewers = [name for name in self._sessions if name != self._controller]
            if not viewers:
                return
            del self._sessions[min(viewers, key=lambda name: self._sessions[name].last_seen)]


class RequestSigner:
    """Console side: holds the session of one agent and writes the signature headers of each request.

    .. code-block:: python

        signer = RequestSigner(load_key("show.key"), agent="left")     # the robot's name in the preset
        headers, body = signer.session_request(challenge)   # POST /session
        signer.adopt(reply)                                 # the agent's answer: {"session": ...}
        body = encode_body({"show_id": show_id, "challenge": challenge})
        headers = signer.headers("POST", PATH_ARM, body)    # counter 1, 2, 3, ...
        headers = signer.headers("GET", PATH_STATUS)        # a status question is a request of the session
        headers, body = signer.stop_request()               # POST /stop, with or without a session
        signer.check_answer(method, path, headers, status, answer_headers, answer_body)    # every answer
        nonce, path = signer.time_request()                 # GET /time?n=..., with unsigned_headers()
        t_receive, t_send = signer.check_time_reply(nonce, reply, answer_headers)

    Every request is signed for ``agent``; an agent of another name refuses it with 401, a stop included. Every
    request states this console's protocol version (:data:`HEADER_PROTOCOL`) and is signed with it. What the
    agent states in its answer is the caller's to compare (:func:`protocol_version`); :meth:`check_answer`
    checks the answer's MAC with that version, so after the check it is the agent's own word. The
    challenge of a session request, of the commands of :data:`CHALLENGE_PATHS` and of a heartbeat is the newest
    one of the agent's answers (:class:`ChallengeCache`); a stop, a disarm and a cancel carry none.

    An answer is the agent's own only when :meth:`check_answer` says so. Give that method to the client that
    sends the requests (``show_http.JsonHttpClient(answer_check=...)``), so that no caller reads an answer it
    did not pass.

    The counter is taken when the headers are written, and an agent refuses a request that arrives after one
    with a higher counter. So send the requests of one signer over one connection, one at a time, in the order
    they were signed (``show_http.JsonHttpClient`` takes the headers as a function and calls it at the moment
    it sends). A stop is free of that rule: it is signed without the session and told apart by a random nonce,
    so it may go out on its own connection at any moment. Threads may share a signer.
    """

    def __init__(self, key: bytes, *, agent: str):
        if len(key) != KEY_BYTES:
            raise ValueError(f"the key must be {KEY_BYTES} bytes, not {len(key)}")
        self._key = key
        self._agent = check_agent_name(agent)
        self._lock = threading.Lock()
        self._session: str | None = None
        self._counter = 0

    @property
    def agent(self) -> str:
        """Name of the agent the requests are signed for."""
        return self._agent

    @property
    def session(self) -> str | None:
        """Id of the session in use, or None before :meth:`adopt` and after :meth:`forget`."""
        with self._lock:
            return self._session

    def session_request(self, challenge: str | None = None) -> tuple[dict[str, str], bytes]:
        """Headers and body of a ``POST /session`` request. Each call makes a new one: an agent refuses the same
        one twice.

        ``challenge`` is the agent's newest one (``ChallengeCache.challenge``). Without one, or with an old one,
        the agent answers 409 ``stale`` and that answer carries a challenge: ask once more with it.
        """
        message = {FIELD_CONSOLE_NONCE: new_nonce()}
        if challenge is not None:
            message[FIELD_CHALLENGE] = challenge
        body = encode_body(message)
        return self._headers("POST", PATH_SESSION, SESSIONLESS, 0, body), body

    def adopt(self, reply: Mapping) -> str:
        """Take the session of an agent's answer to ``POST /session`` and start its counter; returns the id.

        Raises ``ValueError`` for an answer without a session id, and leaves the signer as it was then.
        """
        session = reply.get(FIELD_SESSION) if isinstance(reply, Mapping) else None
        if not isinstance(session, str) or session == SESSIONLESS or not _SESSION_ID.fullmatch(session):
            raise ValueError(f"not an answer to {PATH_SESSION} with a session id: {reply!r}")
        with self._lock:
            self._session = session
            self._counter = 0
        return session

    def forget(self) -> None:
        """Drop the session, e.g. after an agent answered :data:`ERROR_UNKNOWN_SESSION`."""
        with self._lock:
            self._session = None
            self._counter = 0

    def headers(self, method: str, path: str, body: bytes = b"") -> dict[str, str]:
        """Signature headers of the session's next request; :class:`NoSessionError` without a session.

        ``path`` and ``body`` must be exactly what is sent.
        """
        with self._lock:
            if self._session is None:
                raise NoSessionError("No session: send session_request() and adopt() the answer first.")
            self._counter += 1
            session, counter = self._session, self._counter
        return self._headers(method, path, session, counter, body)

    def stop_request(self, extra: Mapping | None = None) -> tuple[dict[str, str], bytes]:
        """Headers and body of a ``POST /stop`` request that needs no session and no order.

        It is signed with the session id ``"-"`` and the counter 0, and its body carries a random ``nonce``
        (and ``extra``, e.g. a reason for the agent's log), which is what makes each stop a new request for the
        agent and a second sending of the same one a refused replay.
        """
        message = dict(extra or {})
        message[FIELD_NONCE] = new_nonce()
        body = encode_body(message)
        return self._headers("POST", PATH_STOP, SESSIONLESS, 0, body), body

    def check_answer(
        self, method: str, path: str, headers: Mapping, status: int, answer_headers: Mapping, answer: bytes
    ) -> bool:
        """Whether an answer is this signer's agent's own answer to the request it was given to.

        ``method``, ``path`` and ``headers`` are the request as it was sent, ``status``, ``answer_headers`` and
        ``answer`` (the body bytes) what came back. True needs :data:`HEADER_ANSWER_MAC` to be the
        :func:`answer_mac` of this agent, this request's MAC, this status, these bytes and the protocol version
        the answer states. False therefore for the answer of whoever does not hold the key, of another robot,
        to another request (an earlier status for a later status question, say), with another status, with a
        changed body or a changed version header, and for what an agent answers before it checked the
        request's MAC. The answer of an agent of another version, version header as that agent wrote it, is
        that agent's answer (True): whether it can be used is for the caller to say. The comparison takes
        constant time.

        A request that carries no :data:`HEADER_MAC` is not judged (True): nothing ties an answer to it. The
        clock exchange is the one such request, and its answer is checked by :meth:`check_time_reply`.
        """
        request_mac = _header(headers, HEADER_MAC)
        if request_mac is None:
            return True
        expected = answer_mac(self._key, self._agent, request_mac, status, answer, protocol_version(answer_headers))
        return _same_mac(expected, _header(answer_headers, HEADER_ANSWER_MAC))

    def time_request(self) -> tuple[str, str]:
        """``(nonce, request target)`` of one clock exchange: a new random nonce and ``/time?n=<nonce>``. The
        request carries no signature headers (send it with :func:`unsigned_headers`); its answer is what is
        signed."""
        nonce = new_nonce()
        return nonce, time_request_path(nonce)

    def check_time_reply(self, nonce: str, reply: Mapping, answer_headers: Mapping) -> tuple[float, float]:
        """``(t_receive, t_send)`` of the agent's answer to the exchange asked with ``nonce``
        (:func:`check_time_reply` with this signer's key and agent name and the protocol version the answer
        states in ``answer_headers``); ``ValueError`` for an answer that is malformed, not signed by that agent
        for that exchange with that version header, or of another protocol version than this console's."""
        return check_time_reply(self._key, self._agent, nonce, reply, protocol_version(answer_headers))

    def _headers(self, method: str, path: str, session: str, counter: int, body: bytes) -> dict[str, str]:
        version = PROTOCOL_VERSION
        return {
            HEADER_PROTOCOL: str(version),
            HEADER_SESSION: session,
            HEADER_COUNTER: str(counter),
            HEADER_MAC: sign(self._key, method, path, self._agent, session, counter, body, version=version),
        }
