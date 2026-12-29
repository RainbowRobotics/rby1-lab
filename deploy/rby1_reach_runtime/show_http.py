# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Small JSON-over-HTTP helpers of the dance show, on ``http.server`` and ``http.client`` of the standard library.

Three parts, shared by the show agent on a robot's user PC and the show console on the operator PC:

* :class:`JsonHttpServer`: a threaded HTTP/1.1 server with a routing table ``(method, path) -> handler``, limits
  on what one peer and all peers together can take of it (open connections, the time and the size of a request),
  optional static files from one directory and a clean shutdown. Connections stay open between requests
  (keep-alive), and each answer leaves in one piece with the Nagle algorithm off: the clock exchange measures
  the round trip of a request, and a connection set-up or a delayed segment in it would be measured as clock
  uncertainty.
* :class:`EventStream` and :class:`SseWriter`: a ``text/event-stream`` answer (server-sent events) for the page,
  with heartbeat comments and a way to notice that the page is gone.
* :class:`JsonHttpClient`: a keep-alive client that returns ``(status, dict)``, with one time limit for each
  request from the call to the complete answer, and that connects again once when a connection it reused turns
  out to be closed.

An answer can be signed without a handler or a caller having to think of it: a server asks one function for the
headers that sign each answer (:attr:`JsonHttpServer.answer_headers`), and a client asks one function whether an
answer is its server's own before it returns it (``JsonHttpClient(answer_check=...)``). What is signed and how is
the business of those functions (``show_protocol``); this module only makes sure that no answer gets around them.

:class:`LoopbackGuard` holds the checks of the listener a browser talks to: the ``Host`` header (a page of another
site whose name resolves to 127.0.0.1 must not reach the API), the ``Origin`` header and a token.

Nothing here keeps module-level state, and nothing here is meant for the open internet: ``http.server`` does only
basic checks, so the listeners belong on the loopback interface or the robot network. The limits of the server
keep a device on that network from using up the memory, the threads or the open files of the process; they do
not keep it from filling the connection limit itself, so whoever must get through (a stop) cannot rely on a new
connection alone.
"""

from __future__ import annotations

import contextlib
import hmac
import http.client
import io
import json
import math
import os
import re
import secrets
import select
import socket
import socketserver
import sys
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote

JSON_CONTENT_TYPE = "application/json"
MAX_BODY_BYTES = 65536
"""Default limit of a request body [bytes]."""
IDLE_TIMEOUT = 30.0
"""Default time a server keeps a connection open that sends no request, and the longest it waits on a peer that
does not take an answer [s]."""
HEAD_TIMEOUT = 5.0
"""Default time a server gives a request from its first byte to the end of its head [s], whatever the number of
pieces it arrives in; the body then has the same time again."""
MAX_CONNECTIONS = 64
"""Default number of connections a server keeps open at a time; one more is closed as soon as it is accepted."""
MAX_CONNECTIONS_PER_PEER = 16
"""Default number of those connections that may come from one address."""
MAX_HEADER_COUNT = 64
"""Default number of header lines a server reads of one request."""
MAX_HEAD_BYTES = 16384
"""Default size of the request line and the header lines of one request together [bytes]."""
OPEN_FILE_LIMIT = 65536
"""Number of open files :func:`raise_open_file_limit` asks for at most."""
SSE_HEARTBEAT = 10.0
"""Default time without an event after which an event stream writes a comment line [s], so that neither side
takes the silent connection for a dead one."""
SSE_SEND_TIMEOUT = 5.0
"""Default time an event stream waits on a page that does not read what it is sent [s] before it gives the page
up; a browser's ``EventSource`` connects again by itself."""
MAX_RESPONSE_BYTES = 8 * 1024 * 1024
"""Largest answer a :class:`JsonHttpClient` reads [bytes]."""
TOKEN_HEADER = "X-Show-Token"
"""Header in which the page sends the token of the printed URL."""
TOKEN_QUERY = "token"
"""Query key of the token, for the event stream: a browser's ``EventSource`` cannot set a header."""
STATIC_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
}
"""File name extensions the static file service answers, with their content types; any other file is "not found"."""
STATIC_INDEX = "index.html"
"""File served for the path ``/``."""

_EVENT_LINE_END = re.compile(r"\r\n|\n|\r")
# the three line ends of an event stream; str.splitlines would also cut at characters a page keeps
_SINGLE_WRITE_BYTES = 65536
# up to this size head and body leave in one send call, so that no answer waits for a second segment [bytes]
_DISCARD_BYTES = 1024 * 1024
_DISCARD_TIMEOUT = 1.0
# how much of a refused body is read and dropped before the connection is closed [bytes], [s]
_ROUTED_METHODS = ("GET", "POST", "PUT", "DELETE", "HEAD", "OPTIONS", "PATCH")
_REFUSAL_LOG_PERIOD = 5.0
# at most one log line in this time for the connections refused at the limit: they can come by the thousand [s]
_HEADER_NAME = re.compile(r"[A-Za-z0-9-]+")
_HEADER_VALUE = re.compile(r"[\x20-\x7e]*")
# what a header of answer_headers may be: a line break in either would begin a header of its own


class HttpError(Exception):
    """Raised by a handler or a guard to answer with ``status`` and ``{"error": message}``."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = int(status)
        self.message = message


class HttpClientError(Exception):
    """Raised by :class:`JsonHttpClient` when a request got no usable answer: no connection, a time limit that
    passed (``timed_out``), a dropped connection, or an answer that is not a JSON object. ``sent`` is False when
    the request never left this program, so its server cannot carry it out later: the client was busy with
    another request until the time limit passed."""

    def __init__(self, message: str, *, timed_out: bool = False, sent: bool = True):
        super().__init__(message)
        self.timed_out = timed_out
        self.sent = sent


class UnverifiedAnswerError(HttpClientError):
    """Raised by a :class:`JsonHttpClient` whose ``answer_check`` did not accept an answer: it is not known to
    be the server's own, whatever it says.

    ``status`` and ``reply`` are what came back (``reply`` is ``{}`` when the body is no JSON object), for a
    caller that wants to tell the operator. Nothing in them may be acted on as the server's word: an answer
    with the status 200 that raised this is to be handled like no answer at all.
    """

    def __init__(self, message: str, *, status: int, reply: dict):
        super().__init__(message)
        self.status = int(status)
        self.reply = reply


def _finite(value: Any) -> Any:
    """``value`` with every float that is not finite replaced by None, through lists and dicts."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: _finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(item) for item in value]
    return value


def encode_json(payload: Any) -> bytes:
    """``payload`` as compact UTF-8 JSON that every parser reads.

    Python writes infinity and not-a-number as ``Infinity`` and ``NaN``, which a browser's ``JSON.parse``
    refuses; such values (a status may carry them) are written as ``null`` instead.
    """
    try:
        text = json.dumps(payload, separators=(",", ":"), allow_nan=False)
    except ValueError:
        text = json.dumps(_finite(payload), separators=(",", ":"), allow_nan=False)
    return text.encode("utf-8")


def decode_json_object(raw: bytes | str) -> dict:
    """The JSON object that ``raw`` holds (``{}`` for nothing but white space); ``ValueError`` for anything else.

    Anything else includes a text nested deeper than the interpreter recurses, which leaves ``json.loads`` as a
    ``RecursionError``: the text comes from the network, and whoever reads it expects one kind of error.
    """
    try:
        value = json.loads(raw) if raw.strip() else {}
    except RecursionError as error:
        raise ValueError("the JSON text is nested too deeply") from error
    if not isinstance(value, dict):
        raise ValueError(f"not a JSON object: {raw[:80]!r}")
    return value


def raise_open_file_limit(ceiling: int = OPEN_FILE_LIMIT) -> int | None:
    """Raise this process's soft limit of open files to its hard limit, at most to ``ceiling``; returns the soft
    limit that holds then, or None on a system without one (Windows).

    A login shell usually starts a process with 1024, which a dance process's pipes, the log files and the
    connections of a busy network share. The limit is never lowered, and a system that refuses the change keeps
    what it had.
    """
    try:
        import resource  # not on Windows, and this module also runs on the operator PC
    except ImportError:
        return None
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    except (OSError, ValueError):
        return None
    target = ceiling if hard == resource.RLIM_INFINITY else min(hard, ceiling)
    if soft == resource.RLIM_INFINITY or soft >= target:
        return soft
    try:
        resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
    except (OSError, ValueError):
        return soft
    return target


def header_value(headers: Mapping, name: str) -> str | None:
    """Value of a header whatever the case of its name, or None (a plain dict is not case-insensitive)."""
    value = headers.get(name)
    if value is None:
        lowered = name.lower()
        value = next((headers[key] for key in headers if isinstance(key, str) and key.lower() == lowered), None)
    return value


@dataclass
class Request:
    """One request as a handler gets it."""

    method: str
    """Upper case, e.g. ``POST``."""
    target: str
    """Request target as it was sent, with its query; this is the ``path`` a signature covers."""
    path: str
    """The target without its query; what the routing table is looked up with."""
    query: dict[str, str] = field(default_factory=dict)
    """Query parameters (the last value of a repeated key)."""
    headers: Mapping = field(default_factory=dict)
    body: bytes = b""
    client: tuple[str, int] = ("", 0)
    """Address and port of the peer."""

    def header(self, name: str) -> str | None:
        """Value of a header whatever the case of its name, or None."""
        return header_value(self.headers, name)

    def json(self) -> dict:
        """The body as a JSON object (an empty body is ``{}``); :class:`HttpError` 400 for anything else."""
        try:
            return decode_json_object(self.body)
        except ValueError as error:
            raise HttpError(400, f"The request body is not a JSON object: {error}") from error


class SseWriter:
    """Writes server-sent events to one client and notices when that client is gone.

    A handler gets it through :class:`EventStream`. Every method returns whether the client is still there, so
    the usual loop is ``while writer.wait(0.25): writer.send(state)``. The writer has no thread of its own:
    heartbeat comments are written from :meth:`wait`.
    """

    def __init__(
        self,
        connection: socket.socket,
        *,
        heartbeat: float = SSE_HEARTBEAT,
        now: Callable[[], float] = time.monotonic,
    ):
        self._connection = connection
        self._heartbeat = heartbeat
        self._now = now
        self._lock = threading.Lock()
        self._closed = False
        self._last_write = now()

    @property
    def closed(self) -> bool:
        """Whether the client was found gone (by a write that failed or by its closed connection)."""
        return self._closed

    def send(self, data: Any, event: str | None = None, event_id: str | None = None) -> bool:
        """Write one event; returns False when the client is gone.

        ``data`` is sent as it is when it is text, and as JSON otherwise. ``event`` is the event type the
        page listens for (``message`` when None).
        """
        text = data if isinstance(data, str) else encode_json(data).decode("utf-8")
        lines = []
        for name, value in (("event", event), ("id", event_id)):
            if value is not None:
                if "\n" in value or "\r" in value:
                    raise ValueError(f"the {name} of an event must be one line, not {value!r}")
                lines.append(f"{name}: {value}")
        lines.extend(f"data: {line}" for line in _EVENT_LINE_END.split(text))
        return self._write("\n".join(lines) + "\n\n")

    def comment(self, text: str = "keep-alive") -> bool:
        """Write a comment line, which a page ignores; returns False when the client is gone."""
        return self._write(f": {_EVENT_LINE_END.split(text)[0]}\n\n")

    def alive(self) -> bool:
        """Whether the client is still connected, without waiting."""
        return self.wait(0.0)

    def wait(self, timeout: float) -> bool:
        """Wait up to ``timeout`` [s]; returns False as soon as the client is gone, else True at the end.

        While it waits it writes a heartbeat comment whenever nothing was written for the heartbeat time.
        """
        deadline = self._now() + max(0.0, timeout)
        while not self._closed:
            now = self._now()
            until_heartbeat = self._last_write + self._heartbeat - now
            if until_heartbeat <= 0.0:
                self.comment()
                continue
            remaining = deadline - now
            if self._peer_closed(max(0.0, min(remaining, until_heartbeat))):
                self._closed = True
            elif remaining <= 0.0:
                return True
        return False

    def close(self) -> None:
        """Mark the stream as ended; later writes do nothing."""
        self._closed = True

    def _write(self, text: str) -> bool:
        with self._lock:
            if self._closed:
                return False
            try:
                self._connection.sendall(text.encode("utf-8"))
            except (OSError, ValueError):
                # a reset, a closed socket, or a client that stopped reading until the send timed out
                self._closed = True
                return False
            self._last_write = self._now()
            return True

    def _peer_closed(self, timeout: float) -> bool:
        """Whether the client closed its side, waiting up to ``timeout`` [s] for that."""
        try:
            readable, _, _ = select.select([self._connection], [], [], timeout)
            if not readable:
                return False
            # a page sends nothing on an event stream: readable means closed, or stray bytes to drop
            return self._connection.recv(4096) == b""
        except (OSError, ValueError):
            return True


@dataclass(frozen=True)
class EventStream:
    """What a handler returns instead of ``(status, body, content type)`` to answer with an event stream.

    ``serve(writer)`` runs on the request's thread and owns the connection until it returns; the server closes
    the connection then. It should return soon after a writer method returned False.

    .. code-block:: python

        def events(request):
            def serve(writer):
                while writer.wait(0.25):
                    writer.send(conductor.state(), event="state")
            return EventStream(serve)
    """

    serve: Callable[[SseWriter], None]
    heartbeat: float = SSE_HEARTBEAT
    """Time without an event after which :meth:`SseWriter.wait` writes a comment line [s]."""
    send_timeout: float = SSE_SEND_TIMEOUT
    """Longest wait on a client that does not read [s]; the writer reports such a client gone."""


Response = tuple[int, Any, str | None]
"""What a handler returns: the status, the body (a dict or list is sent as JSON, text as UTF-8, bytes as they
are) and the content type (None: JSON for a dict or list, plain text for text, ``application/octet-stream`` for
bytes)."""
Handler = Callable[[Request], Response | EventStream]
AnswerHeaders = Callable[[Request, int, bytes], Mapping[str, str] | None]
"""What a server asks for the headers that sign an answer: the request, the answer's status and its body bytes."""
AnswerCheck = Callable[[str, str, Mapping[str, str], int, Mapping[str, str], bytes], bool]
"""What a client asks whether an answer is its server's own: the request's method, target and headers as they
were sent, then the answer's status, headers and body bytes."""


def resolve_static(root: Path, url_path: str) -> Path | None:
    """The file under ``root`` that the URL path names, or None when the service must not answer it.

    Answered are regular files with an extension of :data:`STATIC_TYPES` whose real location is inside ``root``.
    A path with ``..``, ``.``, an empty or hidden segment, a backslash, a colon or a NUL names nothing, and
    neither does a link that leads out of the directory: the path comes from the network.
    """
    try:
        decoded = unquote(url_path, errors="strict")
    except ValueError:
        return None
    if not decoded.startswith("/") or any(character in decoded for character in "\\:\x00"):
        return None
    segments = (decoded[1:] or STATIC_INDEX).split("/")
    if any(not segment or segment.startswith(".") for segment in segments):
        return None
    if Path(segments[-1]).suffix.lower() not in STATIC_TYPES:
        return None
    try:
        real_root = root.resolve(strict=True)
        real_file = real_root.joinpath(*segments).resolve(strict=True)
        real_file.relative_to(real_root)
    except (OSError, ValueError):
        return None
    return real_file if real_file.is_file() else None


class _RequestReader(io.RawIOBase):
    """The read side of a connection, whose reads together can be given one time limit.

    A socket's timeout is the wait of each ``recv``, so a peer that sends one byte now and then is never timed
    out by it and keeps a thread and a connection for as long as it likes. Under :meth:`limit` each ``recv``
    waits only for what is left of the limit.
    """

    def __init__(self, connection: socket.socket, now: Callable[[], float] = time.monotonic):
        super().__init__()
        self._connection = connection
        self._now = now
        self._deadline: float | None = None

    def limit(self, seconds: float | None) -> None:
        """Give all reads from now on ``seconds`` together; None: each read waits the socket's own timeout."""
        self._deadline = None if seconds is None else self._now() + seconds

    def readable(self) -> bool:
        return True

    def readinto(self, buffer) -> int:
        if self._deadline is not None:
            remaining = self._deadline - self._now()
            if remaining <= 0.0:
                raise TimeoutError("the request took too long")
            self._connection.settimeout(remaining)
        return self._connection.recv_into(buffer)


class _Handler(BaseHTTPRequestHandler):
    """Request handler of :class:`JsonHttpServer`: reads one request, asks the owner's tables, writes one answer."""

    protocol_version = "HTTP/1.1"
    server_version = "rby1-show"
    sys_version = ""
    disable_nagle_algorithm = True

    def setup(self):
        # http.server applies this to the connection: a peer that sends no request or does not take an answer
        # frees its thread after that time
        self.timeout = self.server.owner.idle_timeout
        super().setup()
        self.rfile.close()
        self._reader = _RequestReader(self.connection)
        self.rfile = io.BufferedReader(self._reader)

    def finish(self):
        # the peer may be gone already: there is nobody left to tell
        with contextlib.suppress(OSError):
            super().finish()

    def handle_one_request(self):
        """One request: the idle time for its first byte, then one limit for the whole head."""
        owner = self.server.owner
        try:
            self._reader.limit(None)
            self.connection.settimeout(owner.idle_timeout)
            if not self.rfile.peek(1):
                self.close_connection = True
                return
        except (OSError, ValueError):
            # no request within the idle time, or the peer reset the connection
            self.close_connection = True
            return
        self._reader.limit(owner.head_timeout)
        super().handle_one_request()

    def parse_request(self):
        """Parse the head as ``http.server`` does, after reading it within this server's limits.

        ``http.server`` reads up to 100 header lines of 64 KiB each from whoever connects, and the two numbers
        are globals of ``http.client`` that every client in the process shares. So the header lines are read
        here, counted, and handed to the parser from memory.
        """
        owner = self.server.owner
        head = self._read_header_lines(owner.max_head - len(self.raw_requestline), owner.max_headers)
        if head is None:
            self.command = ""
            self._send(
                431,
                {"error": f"The request head exceeds {owner.max_headers} lines or {owner.max_head} bytes."},
                None,
                close=True,
            )
            self._discard(_DISCARD_BYTES)
            return False
        connection_reader, self.rfile = self.rfile, io.BytesIO(head)
        try:
            return super().parse_request()
        finally:
            self.rfile = connection_reader

    def _read_header_lines(self, budget: int, max_count: int) -> bytes | None:
        """The header lines up to and with the empty line, or None when they exceed ``budget`` bytes or
        ``max_count`` lines."""
        lines: list[bytes] = []
        while True:
            if budget <= 0:
                return None
            line = self.rfile.readline(budget + 1)
            if len(line) > budget:
                return None
            budget -= len(line)
            lines.append(line)
            if line in (b"\r\n", b"\n", b""):
                return b"".join(lines)
            if len(lines) > max_count:
                return None

    def log_message(self, format, *args):
        self.server.owner._log(f"{self.address_string()} {format % args}")

    def log_request(self, code="-", size="-"):
        """Requests are not logged: a console sends four heartbeats a second to every agent."""

    def log_error(self, format, *args):
        # http.server reports every kept-alive connection that it closes after the idle time as an error
        if not format.startswith("Request timed out"):
            super().log_error(format, *args)

    def _dispatch(self) -> None:
        owner = self.server.owner
        try:
            request = self._read_request(owner)
            if request is None:
                return
            # the answer, and an event stream after it, wait on the peer for the idle time again, not for what
            # the limit of the request left
            self._reader.limit(None)
            self.connection.settimeout(owner.idle_timeout)
            try:
                result = owner._respond(request)
            except HttpError as error:
                result = (error.status, {"error": error.message}, None)
            except Exception as error:  # a handler's bug must not end the server
                owner._log(f"{request.method} {request.path}: {type(error).__name__}: {error}")
                result = (500, {"error": "internal error"}, None)
            if isinstance(result, EventStream):
                self._serve_stream(owner, request, result)
            else:
                self._send(*result, request=request)
        except (OSError, ValueError):
            # the peer went away or stalled in the middle of a request or an answer
            self.close_connection = True

    def _read_request(self, owner: JsonHttpServer) -> Request | None:
        """The request with its body, or None after a refusal was sent."""
        method = self.command.upper()
        if not self.path.startswith("/"):
            self._send(400, {"error": "The request target must be a path."}, None, close=True)
            return None
        path, _, query_text = self.path.partition("?")
        lengths = self.headers.get_all("Content-Length") or []
        if self.headers.get("Transfer-Encoding") or len(lengths) > 1:
            self._send(400, {"error": "Send the body with one Content-Length."}, None, close=True)
            return None
        if not lengths:
            if method in ("POST", "PUT", "PATCH"):
                self._send(411, {"error": "Content-Length is required."}, None, close=True)
                return None
            length = 0
        elif not (lengths[0].isascii() and lengths[0].isdigit()):
            self._send(400, {"error": "Content-Length is not a number."}, None, close=True)
            return None
        else:
            length = int(lengths[0])
        if length > owner.max_body:
            self._send(413, {"error": f"The body exceeds {owner.max_body} bytes."}, None, close=True)
            self._discard(length)
            return None
        self._reader.limit(owner.head_timeout)
        body = self.rfile.read(length) if length else b""
        if len(body) != length:
            self.close_connection = True
            return None
        query = {key: values[-1] for key, values in parse_qs(query_text, keep_blank_values=True).items()}
        return Request(
            method=method,
            target=self.path,
            path=path,
            query=query,
            headers=self.headers,
            body=body,
            client=(self.client_address[0], self.client_address[1]),
        )

    def _discard(self, length: int) -> None:
        """Read and drop a refused body, within limits, before the connection is closed.

        Closing a socket that still holds unread bytes resets the connection, and the sender may then lose
        the refusal it was just sent.
        """
        remaining = min(length, _DISCARD_BYTES)
        try:
            self._reader.limit(_DISCARD_TIMEOUT)
            while remaining > 0:
                chunk = self.rfile.read1(min(remaining, 65536))
                if not chunk:
                    return
                remaining -= len(chunk)
        except (OSError, ValueError):
            return

    def _send(
        self,
        status: int,
        payload: Any,
        content_type: str | None = None,
        *,
        close: bool = False,
        request: Request | None = None,
    ) -> None:
        """Write one answer. ``request`` is the request it answers, once that was read: the owner's
        ``answer_headers`` then gets to sign the answer, whichever handler or refusal made it."""
        if isinstance(payload, (dict, list)):
            data, default_type = encode_json(payload), JSON_CONTENT_TYPE
        elif isinstance(payload, str):
            data, default_type = payload.encode("utf-8"), "text/plain; charset=utf-8"
        else:
            data, default_type = bytes(payload or b""), "application/octet-stream"
        try:
            reason = HTTPStatus(status).phrase
        except ValueError:
            reason = ""
        lines = [
            f"HTTP/1.1 {int(status)} {reason}",
            f"Server: {self.server_version}",
            f"Date: {self.date_time_string()}",
            f"Content-Type: {content_type or default_type}",
            f"Content-Length: {len(data)}",
            # the page and the states change between runs; a cached copy would show an old one
            "Cache-Control: no-store",
            "X-Content-Type-Options: nosniff",
        ]
        if request is not None:
            # over the bytes that leave, after everything that could still change them
            lines.extend(self.server.owner._signature_lines(request, int(status), data))
        if close or self.close_connection:
            self.close_connection = True
            lines.append("Connection: close")
        head = ("\r\n".join(lines) + "\r\n\r\n").encode("latin-1")
        if self.command == "HEAD":
            data = b""
        if len(data) <= _SINGLE_WRITE_BYTES:
            self.wfile.write(head + data)
        else:
            self.wfile.write(head)
            self.wfile.write(data)

    def _serve_stream(self, owner: JsonHttpServer, request: Request, stream: EventStream) -> None:
        self.close_connection = True
        head = (
            "HTTP/1.1 200 OK\r\n"
            f"Server: {self.server_version}\r\n"
            f"Date: {self.date_time_string()}\r\n"
            "Content-Type: text/event-stream; charset=utf-8\r\n"
            "Cache-Control: no-store\r\n"
            "X-Content-Type-Options: nosniff\r\n"
            "Connection: close\r\n\r\n"
        )
        self.wfile.write(head.encode("latin-1"))
        self.connection.settimeout(stream.send_timeout)
        writer = SseWriter(self.connection, heartbeat=stream.heartbeat)
        try:
            stream.serve(writer)
        except Exception as error:  # as for a handler: the stream's bug ends this stream only
            owner._log(f"{request.method} {request.path}: {type(error).__name__}: {error}")
        finally:
            writer.close()

    # http.server looks up do_<METHOD>: one dispatcher serves every method the routing table can hold
    do_GET = do_POST = do_PUT = do_DELETE = do_HEAD = do_OPTIONS = do_PATCH = _dispatch


class _Server(ThreadingHTTPServer):
    """The listening socket of a :class:`JsonHttpServer`."""

    daemon_threads = True
    request_queue_size = 16
    # on Windows SO_REUSEADDR lets a second process bind a port that is in use, and requests would go to either
    allow_reuse_address = os.name != "nt"

    def __init__(self, address: tuple[str, int], owner: JsonHttpServer):
        self.owner = owner
        super().__init__(address, _Handler)

    def server_bind(self):
        """Bind without http.server's look-up of the host's full name, which nothing here uses: on a user PC
        without a reachable name server that look-up can hold the start for many seconds."""
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]

    def verify_request(self, request, client_address):
        """Whether a connection that was just accepted gets a thread; one beyond the limits is closed at once,
        before it costs more than the accept."""
        return self.owner._admit(request, client_address[0])

    def shutdown_request(self, request):
        try:
            super().shutdown_request(request)
        finally:
            self.owner._release(request)

    def handle_error(self, request, client_address):
        """Errors of a connection are one log line, not a traceback on the terminal of a show."""
        error = sys.exc_info()[1]
        self.owner._log(f"{client_address[0]}: {type(error).__name__}: {error}")


class JsonHttpServer:
    """Threaded HTTP/1.1 server with a routing table.

    .. code-block:: python

        server = JsonHttpServer("127.0.0.1", 0, log=print)      # port 0: the system picks a free one
        server.route("GET", "/time", lambda request: (200, {"t": time.monotonic()}, None))
        server.start()                                           # serves on a background thread
        ... server.port ...
        server.shutdown()

    The socket is bound when the object is made (``OSError`` when the address is taken), so :attr:`port` is
    known before the first request. A handler gets a :class:`Request` and returns ``(status, body, content
    type)`` or an :class:`EventStream`; it may raise :class:`HttpError`. Handlers run on one thread per
    connection, several at a time: what they share needs its own lock. ``guard(request)``, when given, runs
    before every handler and every static file and refuses a request by raising :class:`HttpError`. A path
    without a route is looked up in ``static_dir`` (``GET`` and ``HEAD``, see :func:`resolve_static`), else it
    is 404 (405 when the path has a route for another method). ``answer_headers``, when given, adds headers to
    every one of those answers (see :attr:`answer_headers`).

    Limits, so that no peer takes the server from the others: at most ``max_connections`` connections are open at
    a time and ``max_connections_per_peer`` of them from one address (one more is closed as soon as it is
    accepted, without an answer); a request has ``head_timeout`` from its first byte to the end of its head and
    the same again for its body; its head is at most ``max_headers`` header lines and ``max_head`` bytes (431)
    and its body ``max_body`` bytes (413). A connection without a request is closed after ``idle_timeout``.

    ``log`` gets one line per problem (never per request); without it the server is silent.
    """

    def __init__(
        self,
        host: str,
        port: int,
        *,
        log: Callable[[str], None] | None = None,
        max_body: int = MAX_BODY_BYTES,
        static_dir: str | Path | None = None,
        guard: Callable[[Request], None] | None = None,
        answer_headers: AnswerHeaders | None = None,
        idle_timeout: float = IDLE_TIMEOUT,
        head_timeout: float = HEAD_TIMEOUT,
        max_connections: int = MAX_CONNECTIONS,
        max_connections_per_peer: int = MAX_CONNECTIONS_PER_PEER,
        max_headers: int = MAX_HEADER_COUNT,
        max_head: int = MAX_HEAD_BYTES,
    ):
        self.max_body = max_body
        """Largest request body the server reads [bytes]; a longer one is answered with 413."""
        self.idle_timeout = idle_timeout
        """Time a connection without a request stays open, and the longest wait on a peer that does not take
        an answer [s]."""
        self.head_timeout = head_timeout
        """Time a request has from its first byte to the end of its head, and again for its body [s]."""
        self.max_connections = max_connections
        """Connections that are open at a time; one more is closed as soon as it is accepted."""
        self.max_connections_per_peer = max_connections_per_peer
        """Connections of one address among them."""
        self.max_headers = max_headers
        """Header lines the server reads of one request; more are answered with 431."""
        self.max_head = max_head
        """Largest request line and header lines together [bytes]; more is answered with 431."""
        self.guard = guard
        """Check that runs before every handler and static file, or None."""
        self.answer_headers = answer_headers
        """``answer_headers(request, status, body) -> {name: value}``, or None: further headers for the answer
        to ``request``, from its status and its body bytes as they are sent. It is asked for every answer to a
        request the server could read, whoever made the answer (a handler, the guard, a refusal such as 404 or
        an internal error), and not for an event stream. This is where a server signs its answers."""
        self._log_sink = log
        self._static_dir = Path(static_dir) if static_dir is not None else None
        self._routes: dict[tuple[str, str], Handler] = {}
        self._lock = threading.Lock()
        # every open connection with the address of its peer
        self._connections: dict[socket.socket, str] = {}
        self._refused = 0
        self._refusal_logged: float | None = None
        self._thread: threading.Thread | None = None
        self._serving = threading.Event()
        self._closed = False
        self._server = _Server((host, port), self)

    @property
    def host(self) -> str:
        """Address the server is bound to."""
        return self._server.server_address[0]

    @property
    def port(self) -> int:
        """Port the server is bound to: the real one when it was made with port 0."""
        return self._server.server_address[1]

    def connection_count(self, peer: str | None = None) -> int:
        """Number of connections that are open now: of all peers, or of the address ``peer``."""
        with self._lock:
            if peer is None:
                return len(self._connections)
            return sum(1 for address in self._connections.values() if address == peer)

    def route(self, method: str, path: str, handler: Handler) -> None:
        """Answer ``method`` requests for exactly ``path`` (no query, no pattern) with ``handler``."""
        if method.upper() not in _ROUTED_METHODS:
            raise ValueError(f"unknown method {method!r}")
        with self._lock:
            self._routes[(method.upper(), path)] = handler

    def start(self) -> None:
        """Serve on a background thread until :meth:`shutdown`."""
        if self._thread is not None or self._closed:
            raise RuntimeError("the server was started or shut down already")
        self._thread = threading.Thread(target=self.serve_forever, name=f"show-http-{self.port}", daemon=True)
        self._thread.start()
        self._serving.wait()

    def serve_forever(self) -> None:
        """Serve on the calling thread until :meth:`shutdown` is called from another one."""
        with self._lock:
            if self._closed:
                raise RuntimeError("the server was shut down already")
            self._serving.set()
        try:
            self._server.serve_forever(poll_interval=0.05)
        finally:
            self._serving.clear()

    def shutdown(self, timeout: float = 2.0) -> None:
        """Stop serving, close the listening socket and every open connection; safe to call twice.

        Waits up to ``timeout`` [s] for the background thread of :meth:`start`. Handlers that still run find
        their connection closed (an event stream's writer reports the client gone).
        """
        with self._lock:
            if self._closed:
                return
            self._closed = True
            connections = list(self._connections)
            serving = self._serving.is_set()
        # without a serving loop socketserver's shutdown() would wait for ever
        if serving:
            self._server.shutdown()
        self._server.server_close()
        for connection in connections:
            with contextlib.suppress(OSError):
                connection.shutdown(socket.SHUT_RDWR)
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout)

    def __enter__(self) -> JsonHttpServer:
        return self

    def __exit__(self, *exc_info) -> None:
        self.shutdown()

    def _respond(self, request: Request) -> Response | EventStream:
        if self.guard is not None:
            self.guard(request)
        with self._lock:
            handler = self._routes.get((request.method, request.path))
            other_methods = any(path == request.path for _, path in self._routes)
        if handler is not None:
            return handler(request)
        if other_methods:
            return 405, {"error": f"{request.method} is not allowed for {request.path}."}, None
        if self._static_dir is not None and request.method in ("GET", "HEAD"):
            file = resolve_static(self._static_dir, request.path)
            if file is not None:
                return 200, file.read_bytes(), STATIC_TYPES[file.suffix.lower()]
        return 404, {"error": f"Nothing at {request.path}."}, None

    def _log(self, line: str) -> None:
        if self._log_sink is not None:
            # a log sink that fails (a closed terminal) must not end a request thread
            with contextlib.suppress(Exception):
                self._log_sink(line)

    def _signature_lines(self, request: Request, status: int, body: bytes) -> list[str]:
        """The header lines :attr:`answer_headers` adds to one answer. A function that fails adds none: the
        answer then leaves unsigned, which its reader takes for no answer, and the server goes on."""
        if self.answer_headers is None:
            return []
        try:
            headers = dict(self.answer_headers(request, status, body) or {})
            for name, value in headers.items():
                if not _HEADER_NAME.fullmatch(name) or not _HEADER_VALUE.fullmatch(value):
                    raise ValueError(f"not a header: {name!r}: {value!r}")
        except Exception as error:  # noqa: BLE001 - as for a handler: its bug must not end the server
            self._log(f"{request.method} {request.path}: answer headers: {type(error).__name__}: {error}")
            return []
        return [f"{name}: {value}" for name, value in headers.items()]

    def _admit(self, connection: socket.socket, peer: str) -> bool:
        """Count a connection that was just accepted; False when it is one too many, or the server is closing.

        Runs on the serving thread before the connection gets a thread of its own, so the count can never be
        passed by connections that arrive together.
        """
        line = None
        with self._lock:
            if self._closed:
                return False
            of_peer = sum(1 for address in self._connections.values() if address == peer)
            if len(self._connections) < self.max_connections and of_peer < self.max_connections_per_peer:
                self._connections[connection] = peer
                return True
            self._refused += 1
            now = time.monotonic()
            if self._refusal_logged is None or now - self._refusal_logged >= _REFUSAL_LOG_PERIOD:
                line = (
                    f"closed {self._refused} new connection(s), the last one from {peer}: {len(self._connections)}"
                    f" are open, {of_peer} of them from that address (limits: {self.max_connections} and"
                    f" {self.max_connections_per_peer})"
                )
                self._refused, self._refusal_logged = 0, now
        if line is not None:
            self._log(line)
        return False

    def _release(self, connection: socket.socket) -> None:
        with self._lock:
            self._connections.pop(connection, None)


def new_token() -> str:
    """A random token for the page URL the console prints (32 hexadecimal digits)."""
    return secrets.token_hex(16)


def host_allowed(host_header: str | None, port: int) -> bool:
    """Whether a ``Host`` header names the loopback listener on ``port``: ``127.0.0.1:port`` or ``localhost:port``.

    A browser sends the name the page was opened with. Any other name means the request was aimed at this
    listener through a foreign name that resolves to 127.0.0.1 (DNS rebinding), and is refused.
    """
    if not isinstance(host_header, str):
        return False
    return host_header.strip().lower() in (f"127.0.0.1:{port}", f"localhost:{port}")


def origin_allowed(origin_header: str | None, port: int) -> bool:
    """Whether a request's ``Origin`` header, when it has one, is the page of this listener.

    A browser adds the header to every request a script of another site makes; such a request (and one with the
    origin ``null``) is refused. A request without the header passes: the token is what authenticates.
    """
    if origin_header is None:
        return True
    return origin_header.strip().lower() in (f"http://127.0.0.1:{port}", f"http://localhost:{port}")


def token_matches(expected: str, given: str | None) -> bool:
    """Whether ``given`` is the token, compared in constant time; a missing or empty one never is."""
    if not expected or not isinstance(given, str) or not given:
        return False
    return hmac.compare_digest(expected.encode("utf-8"), given.encode("utf-8"))


class LoopbackGuard:
    """The checks of the console's page listener, for use as a server's ``guard`` and inside its handlers.

    .. code-block:: python

        server = JsonHttpServer("127.0.0.1", CONSOLE_PORT, static_dir=ui_dir)
        guard = LoopbackGuard(server.port, new_token())
        server.guard = guard                       # Host and Origin, for every request, the page's files too
        ...
        def arm(request):
            guard.check_token(request)             # the API also needs the token of the printed URL
            ...

    Host and Origin can be forged by a program that is not a browser, so they only keep other web pages out;
    the token is what a request must know.
    """

    def __init__(self, port: int, token: str):
        if not token:
            raise ValueError("the token must not be empty")
        self.port = port
        self.token = token

    def __call__(self, request: Request) -> None:
        self.check_origin(request)

    def check_origin(self, request: Request) -> None:
        """Raise :class:`HttpError` 403 unless Host names this listener and Origin, if present, is its page."""
        if not host_allowed(request.header("Host"), self.port):
            raise HttpError(403, f"Open the page as http://127.0.0.1:{self.port}/ or http://localhost:{self.port}/.")
        if not origin_allowed(request.header("Origin"), self.port):
            raise HttpError(403, "Requests from other pages are refused.")

    def check_token(self, request: Request, *, allow_query: bool = False) -> None:
        """Raise :class:`HttpError` 401 unless the request carries the token in :data:`TOKEN_HEADER`, or, with
        ``allow_query`` (the event stream), in the query."""
        given = request.header(TOKEN_HEADER)
        if given is None and allow_query:
            given = request.query.get(TOKEN_QUERY)
        if not token_matches(self.token, given):
            raise HttpError(401, "The token of the page URL is missing or wrong.")


Headers = Mapping[str, str] | Callable[[], Mapping[str, str]] | None
"""Headers of a client request: a mapping, or a function that makes them at the moment the request is sent."""

_DROPPED = (ConnectionResetError, BrokenPipeError, ConnectionAbortedError, http.client.BadStatusLine)
"""How a keep-alive connection that the server closed in the meantime shows up at the next request."""


class _TimedReads(io.RawIOBase):
    """The read side of a client's connection for one answer: each read waits for what is left of the exchange."""

    def __init__(self, connection: socket.socket, remaining: Callable[[], float]):
        super().__init__()
        self._connection = connection
        self._remaining = remaining
        # http.client closes the socket of an answer that ends its connection before it reads the body, and
        # counts on the answer's file to keep the socket open until it is read: this file is what does
        self._raw = connection.makefile("rb", buffering=0)

    def readable(self) -> bool:
        return True

    def readinto(self, buffer) -> int:
        self._connection.settimeout(self._remaining())
        return self._raw.readinto(buffer)

    def close(self) -> None:
        self._raw.close()
        super().close()


class _AnswerSource:
    """What ``http.client.HTTPResponse`` asks its socket for: the file it reads the answer from."""

    def __init__(self, connection: socket.socket, remaining: Callable[[], float]):
        self._connection = connection
        self._remaining = remaining

    def makefile(self, mode: str = "rb", *args, **kwargs) -> io.BufferedReader:
        return io.BufferedReader(_TimedReads(self._connection, self._remaining))


class _TimedConnection(http.client.HTTPConnection):
    """An ``http.client`` connection whose waits of one exchange share one deadline.

    ``http.client`` gives a connection one timeout, and a socket applies its timeout to each wait: every read
    of an answer may take that long, so a peer that sends one byte now and then keeps a request open for as
    long as it likes (a header line alone may be 64 KiB). Here :meth:`limit` sets the instant by which the
    exchange must be over; the connect, the send and every read of the answer wait for what is left until then,
    and none of them begins after it (``TimeoutError``).
    """

    def __init__(self, host: str, port: int, now: Callable[[], float] = time.monotonic):
        super().__init__(host, port)
        self._now = now
        self._deadline = math.inf

    def limit(self, deadline: float) -> None:
        """The exchange that begins now must be over when the clock reads ``deadline``."""
        self._deadline = deadline

    def remaining(self) -> float:
        """Time left of the exchange [s]; ``TimeoutError`` when none is."""
        left = self._deadline - self._now()
        if left <= 0.0:
            raise TimeoutError("the time limit of the request passed")
        return left

    def connect(self) -> None:
        """Connect as ``socket.create_connection`` does, with one limit for all addresses of the host together
        instead of the timeout for each."""
        problem: OSError | None = None
        for family, kind, protocol, _, address in socket.getaddrinfo(self.host, self.port, type=socket.SOCK_STREAM):
            candidate = socket.socket(family, kind, protocol)
            try:
                candidate.settimeout(self.remaining())
                candidate.connect(address)
                candidate.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError as error:
                candidate.close()
                problem = error
                continue
            self.sock = candidate
            return
        raise problem if problem is not None else OSError(f"{self.host} has no address")

    def send(self, data) -> None:
        if self.sock is None:
            self.connect()
        # sendall counts its timeout over the whole send
        self.sock.settimeout(self.remaining())
        super().send(data)

    def response_class(self, connection: socket.socket, *args, **kwargs) -> http.client.HTTPResponse:
        return http.client.HTTPResponse(_AnswerSource(connection, self.remaining), *args, **kwargs)


class JsonHttpClient:
    """Keep-alive HTTP client for one server that returns ``(status, dict)``.

    .. code-block:: python

        client = JsonHttpClient("192.168.1.30", 8770, timeout=1.0)
        status, reply = client.request("POST", "/arm", body, headers)
        client.close()

    The connection is opened by the first request and reused by the next ones (with the Nagle algorithm off).
    A body given as bytes is sent as it is, which a signed request needs; a dict is sent as JSON. An answer with
    any status is returned when its body is a JSON object (an empty body is ``{}``); everything else raises
    :class:`HttpClientError`: no connection, a time limit that passed, a dropped connection, an answer that is no
    JSON object or is nested too deeply to read. The content of the object is the peer's: read numbers and texts
    out of it with care (``show_protocol.parse_agent_answer``). When a reused connection turns out to be closed
    (a server closes a silent one after its idle time) the request is sent once more on a new connection; a
    request on a new connection and a request whose time limit passed are never repeated.

    The time limit of a request is one limit for all of it: from the call, through the wait for another request
    of this client, the connect and the send, to the last byte of the answer (and through the second sending on
    a new connection). A server, or a device in front of it, that answers a byte now and then therefore gets no
    more time than one that does not answer; no request returns or raises later than its limit. No thread is
    started for that: each wait on the socket is given what is left. Not covered is the time the system takes to
    look up a host name; name the server by its address.

    ``answer_check(method, path, request headers, status, answer headers, answer body)`` is asked about every
    answer before it is returned. An answer it does not accept is never returned: the request raises
    :class:`UnverifiedAnswerError` (an :class:`HttpClientError`, so a caller that only knows "no usable answer"
    is right), whatever the status, and the connection is closed: what else its stream holds cannot be trusted
    either, and the next request opens a new one. A client whose server signs its answers is made with the
    check, and then no caller can read an answer that was not checked.

    Requests of several threads are sent one after the other. ``headers`` may be a function: it is called once,
    right before the request is sent and while no other request of this client can get in between. A signed
    request needs that, because its counter must reach the agent in the order it was taken:
    ``client.post(path, body, lambda: signer.headers("POST", path, body))``.
    """

    def __init__(
        self,
        host: str,
        port: int,
        *,
        timeout: float = 2.0,
        max_response: int = MAX_RESPONSE_BYTES,
        answer_check: AnswerCheck | None = None,
        now: Callable[[], float] = time.monotonic,
    ):
        self.host = host
        self.port = port
        self.timeout = timeout
        """Default time limit of a request, from the call to its complete answer [s]."""
        self._max_response = max_response
        self._answer_check = answer_check
        self._now = now
        self._lock = threading.Lock()
        self._connection: _TimedConnection | None = None
        # replaced by every close(): a request that finds another one than it began with was closed under way
        self._closes = object()

    def request(
        self,
        method: str,
        path: str,
        body: bytes | Mapping | None = None,
        headers: Headers = None,
        *,
        timeout: float | None = None,
    ) -> tuple[int, dict]:
        """Send one request and return the status and the JSON object of the answer."""
        status, reply, _ = self.exchange(method, path, body, headers, timeout=timeout)
        return status, reply

    def exchange(
        self,
        method: str,
        path: str,
        body: bytes | Mapping | None = None,
        headers: Headers = None,
        *,
        timeout: float | None = None,
    ) -> tuple[int, dict, Mapping[str, str]]:
        """:meth:`request` that also returns the headers of the answer (names matched whatever their case)."""
        data = None
        if body is not None:
            data = bytes(body) if isinstance(body, (bytes, bytearray)) else encode_json(body)
        limit = self.timeout if timeout is None else timeout
        deadline = self._now() + limit
        if not self._lock.acquire(timeout=max(0.0, limit)):
            raise HttpClientError(
                f"{method} http://{self.host}:{self.port}{path}: not sent: another request of this client was"
                f" under way for the whole time limit ({limit:g} s)",
                timed_out=True,
                sent=False,
            )
        try:
            closes = self._closes
            send_headers = dict((headers() if callable(headers) else headers) or {})
            if data is not None:
                send_headers.setdefault("Content-Type", JSON_CONTENT_TYPE)
            reused = self._connection is not None and self._connection.sock is not None
            try:
                return self._exchange(method, path, data, send_headers, deadline, closes)
            except _DROPPED as error:
                self._drop()
                if not reused or self._closes is not closes:
                    raise HttpClientError(self._problem(method, path, error)) from error
            except (OSError, http.client.HTTPException, ValueError) as error:
                self._drop()
                raise HttpClientError(
                    self._problem(method, path, error), timed_out=isinstance(error, TimeoutError)
                ) from error
            try:
                return self._exchange(method, path, data, send_headers, deadline, closes)
            except (OSError, http.client.HTTPException, ValueError) as error:
                self._drop()
                raise HttpClientError(
                    self._problem(method, path, error), timed_out=isinstance(error, TimeoutError)
                ) from error
        finally:
            self._lock.release()

    def get(self, path: str, headers: Headers = None, *, timeout: float | None = None) -> tuple[int, dict]:
        """``request("GET", ...)``."""
        return self.request("GET", path, None, headers, timeout=timeout)

    def post(
        self,
        path: str,
        body: bytes | Mapping | None = b"",
        headers: Headers = None,
        *,
        timeout: float | None = None,
    ) -> tuple[int, dict]:
        """``request("POST", ...)``; without a body an empty one is sent."""
        return self.request("POST", path, b"" if body is None else body, headers, timeout=timeout)

    def close(self) -> None:
        """Close the connection; the next request opens a new one.

        Never waits. A request that another thread has under way is not waited for: its connection is shut
        down under it, so it raises :class:`HttpClientError` at once and is not sent a second time.
        """
        self._closes = object()
        if self._lock.acquire(blocking=False):
            try:
                self._drop()
            finally:
                self._lock.release()
            return
        connection = self._connection
        sock = connection.sock if connection is not None else None
        if sock is not None:
            # the thread whose request this ends drops the connection; a socket closed here could be read there
            with contextlib.suppress(OSError):
                sock.shutdown(socket.SHUT_RDWR)

    def __enter__(self) -> JsonHttpClient:
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    def _exchange(
        self, method: str, path: str, data: bytes | None, headers: dict, deadline: float, closes: object
    ) -> tuple[int, dict, Mapping[str, str]]:
        if self._connection is None:
            self._connection = _TimedConnection(self.host, self.port, self._now)
        connection = self._connection
        connection.limit(deadline)
        if connection.sock is None:
            connection.connect()
            if self._closes is not closes:
                # close() found no socket to shut down while this one was being opened
                raise ConnectionAbortedError("the client was closed while it connected")
        connection.request(method, path, body=data, headers=headers)
        response = connection.getresponse()
        raw = response.read(self._max_response + 1)
        if len(raw) > self._max_response:
            raise ValueError(f"the answer exceeds {self._max_response} bytes")
        if not response.isclosed():
            # an answer cut at the limit above, or one without a length: the connection cannot be reused
            self._drop()
        if self._answer_check is not None and not self._accepted(method, path, headers, response, raw):
            # An answer that is not the server's own says that something else writes into this stream. A second
            # answer it put there would be read as the answer to the next request, and so on for ever.
            self._drop()
            try:
                reply = decode_json_object(raw)
            except ValueError:
                reply = {}
            raise UnverifiedAnswerError(
                f"{method} http://{self.host}:{self.port}{path}: the answer (HTTP status {response.status}) is not"
                " signed by the server it was asked of",
                status=response.status,
                reply=reply,
            )
        return response.status, decode_json_object(raw), response.headers

    def _accepted(self, method: str, path: str, headers: dict, response: http.client.HTTPResponse, raw: bytes) -> bool:
        """Whether the answer check takes the answer. A check that fails on an answer has not accepted it."""
        try:
            return bool(self._answer_check(method, path, headers, response.status, response.headers, raw))
        except Exception:  # noqa: BLE001 - the answer is the peer's: whatever it made the check raise, it is not accepted
            return False

    def _drop(self) -> None:
        if self._connection is not None:
            with contextlib.suppress(OSError):
                self._connection.close()
            self._connection = None

    def _problem(self, method: str, path: str, error: BaseException) -> str:
        return f"{method} http://{self.host}:{self.port}{path}: {type(error).__name__}: {error}"


def request_once(
    host: str,
    port: int,
    method: str,
    path: str,
    body: bytes | Mapping | None = None,
    headers: Headers = None,
    *,
    timeout: float = 2.0,
    answer_check: AnswerCheck | None = None,
) -> tuple[int, dict]:
    """One request on a connection of its own, e.g. a stop that must not wait behind another request.
    ``timeout`` is the limit of the whole exchange and ``answer_check`` the check of the answer, both as for
    :class:`JsonHttpClient`."""
    with JsonHttpClient(host, port, timeout=timeout, answer_check=answer_check) as client:
        return client.request(method, path, body, headers)
