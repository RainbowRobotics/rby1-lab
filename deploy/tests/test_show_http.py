# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The HTTP helpers of the show: the server, the event stream, the client and the checks of the page listener.

Everything runs on 127.0.0.1 with a port the system picks. The tests speak to the server through the client,
through ``http.client`` where the answer is not JSON, and through a bare socket where the request itself is the
subject (a missing length, a body that is too long, a path that climbs out of the static directory) or where the
peer is one that means harm (connections by the hundred, a request that never ends, an answer no parser likes).
"""

import contextlib
import http.client
import json
import os
import select
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from rby1_reach_runtime import show_clock, show_http, show_protocol
from rby1_reach_runtime.show_http import (
    TOKEN_HEADER,
    EventStream,
    HttpClientError,
    HttpError,
    JsonHttpClient,
    JsonHttpServer,
    LoopbackGuard,
    Request,
    SseWriter,
    UnverifiedAnswerError,
    decode_json_object,
    encode_json,
    host_allowed,
    new_token,
    origin_allowed,
    raise_open_file_limit,
    request_once,
    resolve_static,
    token_matches,
)

HOST = "127.0.0.1"
DEPLOY_DIR = Path(__file__).resolve().parents[1]
KEY = bytes(range(32))
AGENT = "left"


@pytest.fixture()
def server():
    lines: list[str] = []
    server = JsonHttpServer(HOST, 0, log=lines.append)
    server.lines = lines
    yield server
    server.shutdown()


@pytest.fixture()
def client(server):
    with JsonHttpClient(HOST, server.port, timeout=5.0) as client:
        yield client


def echo(request: Request):
    """Answers with what the server understood of the request."""
    return (
        200,
        {
            "method": request.method,
            "target": request.target,
            "path": request.path,
            "query": request.query,
            "body": request.body.decode("utf-8"),
            "client_port": request.client[1],
            "content_type": request.header("content-type"),
        },
        None,
    )


def read_answer(file) -> tuple[int, dict[str, str], bytes]:
    """One HTTP answer from a socket file: status, headers (lower-case names) and exactly the announced body."""
    status_line = file.readline().decode("latin-1")
    status = int(status_line.split()[1])
    headers = {}
    while True:
        line = file.readline().decode("latin-1").strip()
        if not line:
            break
        name, _, value = line.partition(":")
        headers[name.strip().lower()] = value.strip()
    return status, headers, file.read(int(headers.get("content-length", "0")))


def raw_answer(port: int, request: bytes) -> tuple[int, dict[str, str], bytes]:
    """Send bytes on a new connection and read one answer."""
    with socket.create_connection((HOST, port), timeout=5.0) as connection, connection.makefile("rb") as file:
        connection.sendall(request)
        return read_answer(file)


# --- server: routing, keep-alive, limits ----------------------------------------------------------------------------


def test_the_real_port_is_known_before_the_server_starts(server):
    assert server.host == HOST
    assert 0 < server.port < 65536
    other = JsonHttpServer(HOST, 0)
    try:
        assert other.port != server.port
    finally:
        other.shutdown()


def test_binding_asks_no_name_server(monkeypatch):
    """A user PC on a robot network often has no name server to answer."""

    def no_lookup(*args):
        raise AssertionError("name look-up")

    monkeypatch.setattr(socket, "getfqdn", no_lookup)
    monkeypatch.setattr(socket, "gethostbyaddr", no_lookup)
    with JsonHttpServer("0.0.0.0", 0) as server, JsonHttpClient(HOST, server.port, timeout=5.0) as client:
        server.route("GET", "/status", echo)
        server.start()
        assert client.get("/status")[0] == 200


def test_a_taken_address_is_an_os_error(server):
    with pytest.raises(OSError):
        JsonHttpServer(HOST, server.port)


def test_a_json_round_trip_through_the_routing_table(server, client):
    server.route("GET", "/status", echo)
    server.route("POST", "/arm", echo)
    server.start()
    status, reply = client.get("/status?verbose=1&x=a&x=b")
    assert status == 200
    assert (reply["method"], reply["path"], reply["target"]) == ("GET", "/status", "/status?verbose=1&x=a&x=b")
    assert reply["query"] == {"verbose": "1", "x": "b"} and reply["body"] == ""
    status, reply = client.post("/arm", {"show_id": "s1"})
    assert status == 200 and json.loads(reply["body"]) == {"show_id": "s1"}
    assert reply["content_type"] == "application/json"
    # bytes are sent as they are, which a signed request needs
    status, reply = client.post("/arm", b'{"show_id":  "s1"}')
    assert reply["body"] == '{"show_id":  "s1"}'
    status, reply = client.post("/arm")
    assert status == 200 and reply["body"] == ""
    assert server.lines == []


def test_requests_of_one_client_share_one_connection(server, client):
    server.route("GET", "/status", echo)
    server.route("POST", "/arm", echo)
    server.start()
    ports = {client.get("/status")[1]["client_port"] for _ in range(5)}
    ports.add(client.post("/arm", {"a": 1})[1]["client_port"])
    assert len(ports) == 1
    with JsonHttpClient(HOST, server.port) as other:
        assert other.get("/status")[1]["client_port"] not in ports


def test_two_requests_on_one_socket_get_two_answers_of_the_announced_length(server):
    server.route("GET", "/status", echo)
    server.route("POST", "/arm", echo)
    server.start()
    with socket.create_connection((HOST, server.port), timeout=5.0) as connection, connection.makefile("rb") as file:
        connection.sendall(b"GET /status HTTP/1.1\r\nHost: x\r\n\r\n")
        status, headers, body = read_answer(file)
        assert status == 200 and headers["content-type"] == "application/json"
        assert "connection" not in headers and headers["cache-control"] == "no-store"
        first = json.loads(body)
        # two requests in one segment: the second one must not be lost with the first one's body
        connection.sendall(
            b'POST /arm HTTP/1.1\r\nHost: x\r\nContent-Length: 7\r\n\r\n{"a":1}GET /status HTTP/1.1\r\nHost: x\r\n\r\n'
        )
        second = json.loads(read_answer(file)[2])
        third = json.loads(read_answer(file)[2])
        assert (second["body"], third["method"]) == ('{"a":1}', "GET")
        assert first["client_port"] == second["client_port"] == third["client_port"]


def test_no_answer_waits_for_a_delayed_segment(server, client):
    """With head and body in two segments and the Nagle algorithm on, each answer would stall about 40 ms."""
    server.route("GET", "/time", lambda request: (200, {"t": time.monotonic()}, None))
    server.start()
    client.get("/time")
    durations = []
    for _ in range(20):
        start = time.monotonic()
        client.get("/time")
        durations.append(time.monotonic() - start)
    assert min(durations) < 0.02


def time_route(
    server, offset: float, shift_on_the_way: float = 0.0, name: str = AGENT, restated: str | None = None
) -> None:
    """Answer ``GET /time`` as the agent ``name`` whose clock is ``offset`` ahead; ``shift_on_the_way`` is what
    somebody between agent and console adds to both readings of the signed answer, and ``restated`` the
    protocol version that somebody writes over the one the answer states in its header."""
    verifier = show_protocol.RequestVerifier(KEY, agent=name)

    def answer_headers(request, status, body):
        headers = verifier.answer_headers(request.method, request.target, request.headers, request.body, status, body)
        return headers if restated is None else {**headers, show_protocol.HEADER_PROTOCOL: restated}

    server.answer_headers = answer_headers

    def remote_time(request):
        t_receive = show_clock.local_clock() + offset
        try:
            reply = verifier.signed_time_reply(
                request.query.get(show_protocol.QUERY_TIME_NONCE), t_receive, show_clock.local_clock() + offset
            )
        except show_protocol.ProtocolError as error:
            return error.status, error.reply(), None
        reply["t_receive"] += shift_on_the_way
        reply["t_send"] += shift_on_the_way
        return 200, reply, None

    server.route("GET", show_protocol.PATH_TIME, remote_time)
    server.start()


def measure(client, signer) -> show_clock.ClockEstimate:
    """A clock measurement as the console makes it: a nonce per exchange, the answer checked after the clock
    was read."""

    def exchange():
        nonce, path = signer.time_request()
        _, reply, answer_headers = client.exchange("GET", path)
        return nonce, reply, answer_headers

    return show_clock.measure_offset(
        exchange, show_protocol.CLOCK_EXCHANGES, check=lambda answer: signer.check_time_reply(*answer)
    )


def test_a_clock_measurement_over_http_finds_the_offset_within_its_uncertainty(server, client):
    time_route(server, offset=150.0)
    estimate = measure(client, show_protocol.RequestSigner(KEY, agent=AGENT))
    assert estimate.samples == 16
    assert abs(estimate.offset - 150.0) <= estimate.uncertainty + 1e-6
    assert estimate.uncertainty < 0.02


def test_clock_readings_that_were_shifted_on_the_way_are_no_measurement(server, client):
    """Unsigned, the shifted answers gave an offset five seconds off with an uncertainty far below the gate."""
    time_route(server, offset=150.0, shift_on_the_way=5.0)
    unchecked = show_clock.measure_offset(
        lambda: show_protocol.parse_time_reply(client.get(show_protocol.time_request_path("0" * 32))[1]), 16
    )
    assert abs(unchecked.offset - 155.0) < 0.02 and unchecked.uncertainty < 0.02
    with pytest.raises(ValueError, match="only 0 of the 16 .*16 answers failed the check"):
        measure(client, show_protocol.RequestSigner(KEY, agent=AGENT))


@pytest.mark.parametrize("restated", ["0", "2", "01"])
def test_clock_answers_whose_version_header_was_changed_on_the_way_are_no_measurement(server, client, restated):
    """The readings are signed together with the version their answer states in its header."""
    time_route(server, offset=150.0, restated=restated)
    with pytest.raises(ValueError, match="only 0 of the 16 .*16 answers failed the check"):
        measure(client, show_protocol.RequestSigner(KEY, agent=AGENT))


def test_the_clock_of_another_robot_is_no_measurement_and_a_time_request_needs_its_nonce(server, client):
    time_route(server, offset=150.0, name="right")
    with pytest.raises(ValueError, match="failed the check"):
        measure(client, show_protocol.RequestSigner(KEY, agent=AGENT))
    assert measure(client, show_protocol.RequestSigner(KEY, agent="right")).samples == 16
    for path in ("/time", "/time?n=", "/time?n=" + "A" * 32, "/time?nonce=" + "a" * 32):
        status, reply = client.get(path)
        assert status == 400 and reply["error"] == show_protocol.ERROR_MALFORMED


def test_an_unknown_path_is_404_and_a_known_path_with_another_method_is_405(server, client):
    server.route("POST", "/arm", echo)
    server.start()
    assert client.get("/nothing")[0] == 404
    status, reply = client.get("/arm")
    assert status == 405 and "GET" in reply["error"]
    assert client.request("DELETE", "/arm")[0] == 405
    # a route is its exact path: no prefix, no trailing slash, no encoded twin
    assert client.post("/arm/")[0] == 404
    assert client.post("/%61rm")[0] == 404
    assert client.post("/arm", {"a": 1})[0] == 200


def test_a_body_beyond_the_limit_is_refused_with_413_and_the_connection_is_closed(server):
    server.max_body = 1024
    calls = []
    server.route("POST", "/arm", lambda request: (calls.append(1), (200, {}, None))[1])
    server.start()
    with JsonHttpClient(HOST, server.port, timeout=5.0) as client:
        assert client.post("/arm", b"x" * 1024)[0] == 200
        status, reply = client.post("/arm", b"x" * 1025)
        assert status == 413 and "1024" in reply["error"]
        # the client finds its connection closed and opens a new one by itself
        assert client.post("/arm", b"{}")[0] == 200
    assert len(calls) == 2
    status, headers, _ = raw_answer(
        server.port, b"POST /arm HTTP/1.1\r\nHost: x\r\nContent-Length: 99999999999\r\n\r\n"
    )
    assert status == 413 and headers["connection"] == "close"


@pytest.mark.parametrize(
    "request_bytes, status",
    [
        (b"POST /arm HTTP/1.1\r\nHost: x\r\n\r\n", 411),
        (b"POST /arm HTTP/1.1\r\nHost: x\r\nContent-Length: abc\r\n\r\n", 400),
        (b"POST /arm HTTP/1.1\r\nHost: x\r\nContent-Length: -1\r\n\r\n", 400),
        (b"POST /arm HTTP/1.1\r\nHost: x\r\nContent-Length: 2\r\nContent-Length: 3\r\n\r\n{}", 400),
        (b"POST /arm HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n2\r\n{}\r\n0\r\n\r\n", 400),
        (b"GET http://other.example/arm HTTP/1.1\r\nHost: x\r\n\r\n", 400),
    ],
)
def test_a_request_whose_body_length_is_unclear_is_refused_and_never_reaches_a_handler(server, request_bytes, status):
    calls = []
    server.route("POST", "/arm", lambda request: (calls.append(1), (200, {}, None))[1])
    server.route("GET", "/arm", lambda request: (calls.append(1), (200, {}, None))[1])
    server.start()
    answered, headers, body = raw_answer(server.port, request_bytes)
    assert answered == status and headers["connection"] == "close" and "error" in json.loads(body)
    assert calls == []


def test_a_handler_refuses_with_http_error_and_a_broken_handler_is_a_logged_500(server, client):
    def refuse(request):
        raise HttpError(409, "not now")

    def broken(request):
        raise RuntimeError("bug")

    server.route("POST", "/refuse", refuse)
    server.route("POST", "/broken", broken)
    server.route("POST", "/json", lambda request: (200, request.json(), None))
    server.start()
    assert client.post("/refuse") == (409, {"error": "not now"})
    assert client.post("/broken") == (500, {"error": "internal error"})
    assert any("RuntimeError: bug" in line and "/broken" in line for line in server.lines)
    # the server and the connection live on
    assert client.post("/json", {"a": [1, 2]}) == (200, {"a": [1, 2]})
    assert client.post("/json") == (200, {})
    assert client.post("/json", b"{not json")[0] == 400
    assert client.post("/json", b"[1]")[0] == 400


def test_a_log_function_that_fails_does_not_end_the_server():
    def log(line):
        raise OSError("terminal closed")

    with JsonHttpServer(HOST, 0, log=log) as server, JsonHttpClient(HOST, server.port) as client:
        server.route("GET", "/broken", lambda request: 1 / 0)
        server.start()
        assert client.get("/broken")[0] == 500
        assert client.get("/broken")[0] == 500


def test_numbers_a_browser_cannot_parse_are_sent_as_null(server, client):
    server.route("GET", "/status", lambda request: (200, {"a": float("nan"), "b": [float("inf"), 1.5]}, None))
    server.start()
    assert client.get("/status") == (200, {"a": None, "b": [None, 1.5]})
    assert encode_json({"x": (1, float("-inf"))}) == b'{"x":[1,null]}'
    assert json.loads(encode_json({"name": "왼쪽"})) == {"name": "왼쪽"}


def test_bytes_and_text_answers_keep_their_content_type_and_a_long_one_arrives_whole(server):
    song = bytes(range(256)) * 1024
    server.route("GET", "/api/audio", lambda request: (200, song, "audio/wav"))
    server.route("GET", "/text", lambda request: (200, "héllo", None))
    server.start()
    connection = http.client.HTTPConnection(HOST, server.port, timeout=5.0)
    try:
        connection.request("GET", "/api/audio")
        answer = connection.getresponse()
        assert answer.getheader("Content-Type") == "audio/wav" and answer.read() == song
        connection.request("GET", "/text")
        answer = connection.getresponse()
        assert answer.getheader("Content-Type") == "text/plain; charset=utf-8"
        assert answer.read().decode("utf-8") == "héllo"
        assert answer.getheader("Access-Control-Allow-Origin") is None
        assert answer.getheader("X-Content-Type-Options") == "nosniff"
    finally:
        connection.close()


def test_a_guard_refuses_before_any_handler(server, client):
    calls = []

    def guard(request):
        if request.header("X-Allowed") != "yes":
            raise HttpError(403, "no")

    server.guard = guard
    server.route("GET", "/status", lambda request: (calls.append(1), (200, {}, None))[1])
    server.start()
    assert client.get("/status") == (403, {"error": "no"})
    assert client.get("/nothing")[0] == 403
    assert calls == []
    assert client.get("/status", {"x-allowed": "yes"})[0] == 200


# --- server: what one peer can take of it ---------------------------------------------------------------------------


def limited_server(**limits) -> JsonHttpServer:
    """A started server with one route and a list of its log lines."""
    lines: list[str] = []
    server = JsonHttpServer(HOST, 0, log=lines.append, **limits)
    server.lines = lines
    server.calls = []
    server.route("GET", "/status", lambda request: (server.calls.append(1), echo(request))[1])
    server.route("POST", "/arm", lambda request: (server.calls.append(1), echo(request))[1])
    server.start()
    return server


def connect(port: int) -> socket.socket:
    return socket.create_connection((HOST, port), timeout=5.0)


def answers(connection: socket.socket) -> bool:
    """Whether the server answers a request on this connection; False when it closed the connection instead."""
    try:
        connection.sendall(b"GET /status HTTP/1.1\r\nHost: x\r\n\r\n")
        return connection.recv(65536).startswith(b"HTTP/1.1 200 ")
    except OSError:
        return False


def closed_by_peer(connection: socket.socket, timeout: float = 0.0) -> bool:
    """Whether the peer closed the connection, waiting up to ``timeout`` [s] for that."""
    if not select.select([connection], [], [], timeout)[0]:
        return False
    try:
        return connection.recv(65536) == b""
    except OSError:
        return True


def wait_until(condition, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.01)
    return True


def test_the_limits_are_those_of_the_design(server):
    assert (show_http.MAX_CONNECTIONS, show_http.MAX_CONNECTIONS_PER_PEER) == (64, 16)
    assert (show_http.HEAD_TIMEOUT, show_http.IDLE_TIMEOUT) == (5.0, 30.0)
    assert (show_http.MAX_HEADER_COUNT, show_http.MAX_HEAD_BYTES, show_http.OPEN_FILE_LIMIT) == (64, 16384, 65536)
    assert (server.max_connections, server.max_connections_per_peer) == (64, 16)
    assert (server.head_timeout, server.idle_timeout) == (5.0, 30.0)
    assert (server.max_headers, server.max_head) == (64, 16384)


def test_a_connection_beyond_the_limit_is_closed_at_once_and_the_others_stay_served():
    server = limited_server(max_connections=3, max_connections_per_peer=10)
    held = [connect(server.port) for _ in range(3)]
    try:
        assert all(answers(connection) for connection in held)
        assert server.connection_count() == 3
        start = time.monotonic()
        with connect(server.port) as extra:
            assert not answers(extra)
        assert time.monotonic() - start < 2.0
        assert len(server.calls) == 3 and server.connection_count() == 3
        assert all(answers(connection) for connection in held)
        # a place that becomes free is given to the next one
        held.pop().close()
        assert wait_until(lambda: server.connection_count() == 2)
        held.append(connect(server.port))
        assert answers(held[-1])
        assert len(server.lines) == 1 and "closed 1 new connection" in server.lines[0] and HOST in server.lines[0]
    finally:
        for connection in held:
            connection.close()
        server.shutdown()


def test_one_address_gets_only_its_share_of_the_connections():
    server = limited_server(max_connections=10, max_connections_per_peer=2)
    held = [connect(server.port) for _ in range(2)]
    try:
        assert all(answers(connection) for connection in held)
        with connect(server.port) as extra:
            assert not answers(extra)
        assert server.connection_count() == server.connection_count(HOST) == 2
        assert all(answers(connection) for connection in held)
    finally:
        for connection in held:
            connection.close()
        server.shutdown()


def test_the_share_of_one_address_leaves_room_for_the_others():
    """The count itself, with addresses a test cannot connect from; the sockets only stand for connections."""
    server = JsonHttpServer(HOST, 0, max_connections=5, max_connections_per_peer=2)
    sockets = [socket.socket() for _ in range(10)]
    try:
        robot_net, console, others = sockets[:3], sockets[3:6], sockets[6:]
        assert [server._admit(connection, "192.168.1.66") for connection in robot_net] == [True, True, False]
        assert [server._admit(connection, "192.168.1.10") for connection in console] == [True, True, False]
        assert server._admit(others[0], "192.168.1.11")
        assert not server._admit(others[1], "192.168.1.12")
        assert (server.connection_count(), server.connection_count("192.168.1.66")) == (5, 2)
        server._release(robot_net[0])
        server._release(robot_net[2])
        assert (server.connection_count(), server.connection_count("192.168.1.66")) == (4, 1)
        assert server._admit(others[2], "192.168.1.12")
        server.shutdown()
        assert not server._admit(others[3], "192.168.1.10")
    finally:
        server.shutdown()
        for connection in sockets:
            connection.close()


def test_a_flood_of_idle_connections_takes_neither_the_threads_nor_the_connection_that_was_open():
    """A thousand idle connections once used up the open files of an agent: no new connection was served, a stop
    on a new connection included, while the heartbeats on the console's open connection kept the robot dancing.
    The limit keeps the files; the connection that was open before is the one that still gets through."""

    def request_threads() -> int:
        return sum("process_request_thread" in thread.name for thread in threading.enumerate())

    server = limited_server()
    threads_before = request_threads()
    flood: list[socket.socket] = []
    try:
        with JsonHttpClient(HOST, server.port, timeout=5.0) as console:
            first_port = console.get("/status")[1]["client_port"]
            for _ in range(200):
                flood.append(connect(server.port))
            assert wait_until(lambda: sum(closed_by_peer(connection) for connection in flood) >= 185)
            assert server.connection_count() == 16
            assert request_threads() - threads_before <= 16
            status, reply = console.get("/status")
            assert status == 200 and reply["client_port"] == first_port
            # the log says so once, not two hundred times
            assert 1 <= len(server.lines) <= 2 and "limits: 64 and 16" in server.lines[0]
            for connection in flood:
                connection.close()
            flood.clear()
            assert wait_until(lambda: server.connection_count() == 1)
            assert request_once(HOST, server.port, "GET", "/status", timeout=5.0)[0] == 200
    finally:
        for connection in flood:
            connection.close()
        server.shutdown()


def trickle(connection: socket.socket, data: bytes, pause: float, give_up_after: float) -> float | None:
    """Send ``data`` one byte every ``pause`` [s]; returns after how long the peer closed the connection, or None
    when it took every byte or was still there after ``give_up_after`` [s]."""
    start = time.monotonic()
    for index in range(len(data)):
        try:
            connection.sendall(data[index : index + 1])
        except OSError:
            return time.monotonic() - start
        if closed_by_peer(connection, pause):
            return time.monotonic() - start
        if time.monotonic() - start > give_up_after:
            return None
    return None


def test_a_request_head_that_trickles_in_is_given_up_after_one_deadline():
    """With a time limit for each read only, a byte now and then keeps a connection and its thread for ever."""
    server = limited_server(head_timeout=0.4)
    try:
        with connect(server.port) as connection:
            head = b"GET /status HTTP/1.1\r\nHost: x\r\nX-Padding: " + b"a" * 400
            closed_after = trickle(connection, head, pause=0.05, give_up_after=3.0)
        assert closed_after is not None and 0.3 < closed_after < 2.5
        assert server.calls == [] and server.lines == []
        assert wait_until(lambda: server.connection_count() == 0)
    finally:
        server.shutdown()


def test_a_request_body_that_trickles_in_is_given_up_too():
    server = limited_server(head_timeout=0.4)
    try:
        with connect(server.port) as connection:
            connection.sendall(b"POST /arm HTTP/1.1\r\nHost: x\r\nContent-Length: 400\r\n\r\n")
            closed_after = trickle(connection, b"a" * 400, pause=0.05, give_up_after=3.0)
        assert closed_after is not None and 0.3 < closed_after < 2.5
        assert server.calls == []
    finally:
        server.shutdown()


def test_a_head_in_pieces_within_the_deadline_is_a_request_and_a_slow_handler_still_answers():
    server = limited_server(head_timeout=1.0)
    server.route("GET", "/slow", lambda request: (time.sleep(1.3), (200, {"slow": True}, None))[1])
    try:
        with connect(server.port) as connection, connection.makefile("rb") as file:
            for piece in (b"GET /sta", b"tus HTTP/1.1\r\nHo", b"st: x\r\n", b"\r\n"):
                connection.sendall(piece)
                time.sleep(0.1)
            assert read_answer(file)[0] == 200
            # the deadline is for reading a request, not for the handler that answers it
            connection.sendall(b"GET /slow HTTP/1.1\r\nHost: x\r\n\r\n")
            status, _, body = read_answer(file)
            assert status == 200 and json.loads(body) == {"slow": True}
    finally:
        server.shutdown()


def test_a_connection_between_two_requests_is_kept_for_the_idle_time_not_the_head_deadline():
    """The console's clock connection is used at Arm, at GO and after the show, with a long silence between."""
    server = limited_server(head_timeout=0.2)
    try:
        with JsonHttpClient(HOST, server.port, timeout=5.0) as client:
            first = client.get("/status")[1]["client_port"]
            time.sleep(0.7)
            assert client.get("/status")[1]["client_port"] == first
    finally:
        server.shutdown()


def request_with_headers(count: int, value: bytes = b"x") -> bytes:
    lines = [b"GET /status HTTP/1.1", b"Host: x"] + [b"X-%d: %s" % (index, value) for index in range(count - 1)]
    return b"\r\n".join(lines) + b"\r\n\r\n"


def test_a_request_with_more_header_lines_than_the_limit_is_refused_with_431():
    server = limited_server()
    try:
        assert raw_answer(server.port, request_with_headers(64))[0] == 200
        status, headers, body = raw_answer(server.port, request_with_headers(65))
        assert status == 431 and headers["connection"] == "close" and "64 lines" in json.loads(body)["error"]
        assert raw_answer(server.port, request_with_headers(5000))[0] == 431
        assert len(server.calls) == 1
    finally:
        server.shutdown()


def test_a_request_head_beyond_the_size_limit_is_refused_with_431():
    server = limited_server(max_head=300)
    try:
        fits = b"GET /status HTTP/1.1\r\nHost: x\r\nX-Padding: %s\r\n\r\n"
        fits = fits % (b"a" * (300 - len(fits) + 2))
        assert len(fits) == 300 and raw_answer(server.port, fits)[0] == 200
        one_more = fits.replace(b"X-Padding: ", b"X-Padding: a")
        status, headers, body = raw_answer(server.port, one_more)
        assert status == 431 and headers["connection"] == "close" and "300 bytes" in json.loads(body)["error"]
        long_line = b"GET /status?" + b"a" * 400 + b" HTTP/1.1\r\nHost: x\r\n\r\n"
        assert raw_answer(server.port, long_line)[0] == 431
        many_small = request_with_headers(40, b"a" * 20)
        assert raw_answer(server.port, many_small)[0] == 431
        assert len(server.calls) == 1
    finally:
        server.shutdown()


def test_the_default_head_is_far_smaller_than_what_http_server_reads_and_the_library_is_left_alone():
    """``http.server`` reads 100 header lines of 64 KiB for whoever connects; its two limits are globals that the
    console's client shares, so the server must not turn them down."""
    server = limited_server()
    try:
        big = b"GET /status HTTP/1.1\r\nHost: x\r\n" + b"".join(
            b"X-%d: %s\r\n" % (index, b"a" * 60000) for index in range(99)
        )
        with connect(server.port) as connection, connection.makefile("rb") as file:
            with contextlib.suppress(OSError):
                connection.sendall(big)
            assert read_answer(file)[0] == 431
        assert server.calls == []
    finally:
        server.shutdown()
    assert (http.client._MAXHEADERS, http.client._MAXLINE) == (100, 65536)


def test_the_open_file_limit_is_raised_to_the_hard_limit_and_never_lowered():
    pytest.importorskip("resource")
    code = (
        "import json, resource, sys; sys.path.insert(0, sys.argv[1]);"
        "from rby1_reach_runtime.show_http import raise_open_file_limit;"
        "limit = lambda: resource.getrlimit(resource.RLIMIT_NOFILE);"
        "hard = limit()[1];"
        "resource.setrlimit(resource.RLIMIT_NOFILE, (256, hard));"
        "small = (raise_open_file_limit(300), limit()[0]);"
        "kept = (raise_open_file_limit(100), limit()[0]);"
        "full = (raise_open_file_limit(), limit()[0]);"
        "print(json.dumps([hard, resource.RLIM_INFINITY, small, kept, full, limit()[1]]))"
    )
    result = subprocess.run(
        [sys.executable, "-I", "-c", code, str(DEPLOY_DIR)], capture_output=True, text=True, timeout=60, check=True
    )
    hard, infinity, small, kept, full, hard_after = json.loads(result.stdout)
    if hard != infinity and hard < 300:
        pytest.skip(f"the hard limit of open files here is {hard}")
    expected = 65536 if hard == infinity else min(hard, 65536)
    assert small == [300, 300] and kept == [300, 300]
    assert full == [expected, expected] and hard_after == hard
    assert isinstance(raise_open_file_limit(0), int)


# --- answers and bodies no parser likes -----------------------------------------------------------------------------

DEEP = b'{"a":' + b"[" * 100_000 + b"]" * 100_000 + b"}"
"""JSON that is valid and small, and nested deeper than the interpreter recurses."""


def test_decoding_a_json_object_knows_one_kind_of_error():
    assert decode_json_object(b'{"a": [1, 2]}') == {"a": [1, 2]}
    assert decode_json_object(b"") == decode_json_object(b" \r\n") == decode_json_object("") == {}
    for text in (DEEP, b"[1]", b"7", b'"text"', b"null", b"{", b"\xff\xfe", b'{"a": 1' + b"0" * 5000 + b"}"):
        with pytest.raises(ValueError) as failure:
            decode_json_object(text)
        assert len(str(failure.value)) < 400


def test_an_answer_nested_too_deeply_is_a_client_error_not_a_recursion_error(server):
    """Whoever answers in an agent's place chooses the answer; it must not leave the client as an error that no
    caller of the console expects."""
    server.route("GET", "/time", lambda request: (200, DEEP, "application/json"))
    server.route("GET", "/huge", lambda request: (200, b'{"t_receive": 1' + b"0" * 400 + b"}", "application/json"))
    server.start()
    with JsonHttpClient(HOST, server.port, timeout=5.0) as client:
        with pytest.raises(HttpClientError, match="nested too deeply"):
            client.get("/time")
        # a number of 400 digits is JSON; the one who reads the field has to mind it
        status, reply = client.get("/huge")
        assert status == 200
        with pytest.raises(ValueError):
            show_protocol.parse_time_reply({**reply, "t_send": 1.0})


def test_a_request_body_nested_too_deeply_is_refused_with_400_not_500(server, client):
    server.max_body = len(DEEP)
    server.route("POST", "/arm", lambda request: (200, request.json(), None))
    server.start()
    status, reply = client.post("/arm", DEEP)
    assert status == 400 and "nested too deeply" in reply["error"]
    assert client.post("/arm", b"[1]")[0] == 400
    assert client.post("/arm", b"") == (200, {})
    assert server.lines == []


# --- server: shutdown -----------------------------------------------------------------------------------------------


def test_shutdown_closes_the_listener_and_the_open_connections():
    server = JsonHttpServer(HOST, 0)
    server.route("GET", "/status", echo)
    server.start()
    port = server.port
    client = JsonHttpClient(HOST, port, timeout=2.0)
    assert client.get("/status")[0] == 200
    server.shutdown()
    server.shutdown()
    with pytest.raises(HttpClientError):
        client.get("/status")
    with pytest.raises(HttpClientError):
        request_once(HOST, port, "GET", "/status", timeout=1.0)
    with pytest.raises(RuntimeError):
        server.start()
    with pytest.raises(RuntimeError):
        server.serve_forever()
    client.close()


def test_a_server_that_never_served_shuts_down_at_once():
    server = JsonHttpServer(HOST, 0)
    start = time.monotonic()
    server.shutdown()
    assert time.monotonic() - start < 1.0


def test_serve_forever_runs_on_the_calling_thread_until_shutdown():
    server = JsonHttpServer(HOST, 0)
    server.route("GET", "/status", echo)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    try:
        assert request_once(HOST, server.port, "GET", "/status", timeout=5.0)[0] == 200
    finally:
        server.shutdown()
        thread.join(5.0)
    assert not thread.is_alive()


def test_the_server_closes_a_silent_connection_and_the_client_connects_again(server):
    quiet = JsonHttpServer(HOST, 0, log=server.lines.append, idle_timeout=0.15)
    quiet.route("GET", "/status", echo)
    quiet.start()
    try:
        with JsonHttpClient(HOST, quiet.port, timeout=5.0) as client:
            first = client.get("/status")[1]["client_port"]
            time.sleep(0.4)
            status, reply = client.get("/status")
            assert status == 200 and reply["client_port"] != first
    finally:
        quiet.shutdown()
    # closing an idle connection is the normal end of one, not a problem to report
    assert server.lines == []


# --- static files ---------------------------------------------------------------------------------------------------


@pytest.fixture()
def site(tmp_path):
    root = tmp_path / "show_ui"
    (root / "sub").mkdir(parents=True)
    (root / "index.html").write_text("<html>show</html>")
    (root / "show.js").write_text("let a = 1;")
    (root / "show.css").write_text("body {}")
    (root / "sub" / "part.js").write_text("let b = 2;")
    (root / "notes.txt").write_text(PRIVATE)
    (root / "show.key").write_text(PRIVATE)
    (root / ".hidden.js").write_text(PRIVATE)
    (tmp_path / "secret.js").write_text(PRIVATE)
    # where links cannot be made (Windows without the right), the case of the link reads as a missing file
    with contextlib.suppress(OSError, AttributeError):
        os.symlink(tmp_path / "secret.js", root / "link.js")
    return root


PRIVATE = "content the network must never get"
"""What every file holds that the static service must not answer."""

TRAVERSALS = [
    "/../secret.js",
    "/%2e%2e/secret.js",
    "/..%2fsecret.js",
    "/%2e%2e%2fsecret.js",
    "/sub/../../secret.js",
    "/sub/%2e%2e/%2e%2e/secret.js",
    "/..\\secret.js",
    "/%5c..%5csecret.js",
    "//secret.js",
    "/sub//part.js",
    "/./show.js",
    "/sub/../show.js",
    "/show.js%00.html",
    "/C:/show.js",
    "/%ff%fe.js",
    "/.hidden.js",
    "/link.js",
    "/notes.txt",
    "/show.key",
    "/sub",
    "/sub/",
    "/missing.js",
    "/show.JS.bak",
]


def get(port: int, target: str, method: str = "GET"):
    connection = http.client.HTTPConnection(HOST, port, timeout=5.0)
    try:
        connection.request(method, target)
        answer = connection.getresponse()
        return answer.status, answer.getheader("Content-Type"), answer.read()
    finally:
        connection.close()


def test_static_files_are_served_with_their_types(site):
    with JsonHttpServer(HOST, 0, static_dir=site) as server:
        server.route("GET", "/api/time", lambda request: (200, {"t": 1.0}, None))
        server.start()
        assert get(server.port, "/") == (200, "text/html; charset=utf-8", b"<html>show</html>")
        assert get(server.port, "/?token=abc")[2] == b"<html>show</html>"
        assert get(server.port, "/index.html")[2] == b"<html>show</html>"
        assert get(server.port, "/show.js") == (200, "text/javascript; charset=utf-8", b"let a = 1;")
        assert get(server.port, "/show.css") == (200, "text/css; charset=utf-8", b"body {}")
        assert get(server.port, "/sub/part.js")[2] == b"let b = 2;"
        assert get(server.port, "/sub/p%61rt.js")[2] == b"let b = 2;"
        status, content_type, body = get(server.port, "/show.js", "HEAD")
        assert (status, content_type, body) == (200, "text/javascript; charset=utf-8", b"")
        # a route wins over a file, and files are read-only
        assert json.loads(get(server.port, "/api/time")[2]) == {"t": 1.0}
        assert get(server.port, "/show.js", "POST")[0] == 404
        assert get(server.port, "/show.js", "DELETE")[0] == 404


@pytest.mark.parametrize("target", TRAVERSALS)
def test_the_static_service_answers_nothing_outside_its_directory_or_its_types(site, target):
    assert resolve_static(site, target.partition("?")[0]) is None
    with JsonHttpServer(HOST, 0, static_dir=site) as server:
        server.start()
        status, _, body = raw_answer(server.port, f"GET {target} HTTP/1.1\r\nHost: x\r\n\r\n".encode("latin-1"))
        assert status == 404
        assert PRIVATE.encode() not in body


def test_resolve_static_names_only_files_inside_the_directory(site):
    assert resolve_static(site, "/") == (site / "index.html").resolve()
    assert resolve_static(site, "/sub/part.js") == (site / "sub" / "part.js").resolve()
    assert resolve_static(site, "show.js") is None
    assert resolve_static(site / "missing", "/show.js") is None


def test_without_a_static_directory_nothing_is_served(server):
    server.start()
    assert get(server.port, "/")[0] == 404
    assert get(server.port, "/index.html")[0] == 404


# --- event stream ---------------------------------------------------------------------------------------------------


def open_stream(port: int, target: str = "/api/events") -> tuple[socket.socket, bytes]:
    """Open an event stream and return the socket and the head of the answer."""
    connection = socket.create_connection((HOST, port), timeout=5.0)
    connection.sendall(f"GET {target} HTTP/1.1\r\nHost: x\r\nAccept: text/event-stream\r\n\r\n".encode())
    head = b""
    while b"\r\n\r\n" not in head:
        head += connection.recv(1)
    return connection, head


def read_until(connection: socket.socket, marker: bytes) -> bytes:
    data = b""
    while marker not in data:
        chunk = connection.recv(4096)
        if not chunk:
            break
        data += chunk
    return data


def test_an_event_stream_sends_events_and_notices_the_page_closing(server):
    result = {}
    done = threading.Event()

    def events(request):
        def serve(writer):
            result["token"] = request.query.get("token")
            result["sent"] = writer.send({"state": "READY"}, event="state", event_id="7")
            result["text"] = writer.send("two\nlines")
            start = time.monotonic()
            while writer.wait(0.05):
                pass
            result["waited"] = time.monotonic() - start
            result["closed"] = writer.closed
            result["after"] = (writer.send("late"), writer.comment(), writer.alive())
            done.set()

        return EventStream(serve)

    server.route("GET", "/api/events", events)
    server.start()
    connection, head = open_stream(server.port, "/api/events?token=abc")
    try:
        assert head.startswith(b"HTTP/1.1 200 OK\r\n")
        assert b"Content-Type: text/event-stream" in head and b"Connection: close" in head
        assert b"Content-Length" not in head and b"Cache-Control: no-store" in head
        data = read_until(connection, b"lines\n\n")
        assert data == b'event: state\nid: 7\ndata: {"state":"READY"}\n\ndata: two\ndata: lines\n\n'
    finally:
        connection.close()
    assert done.wait(5.0)
    assert result["token"] == "abc" and result["sent"] and result["text"]
    assert result["closed"] and result["after"] == (False, False, False)
    assert result["waited"] < 2.0
    assert server.lines == []


def test_a_quiet_event_stream_writes_heartbeat_comments(server):
    done = threading.Event()

    def events(request):
        def serve(writer):
            writer.wait(0.3)
            writer.send("end")
            done.set()

        return EventStream(serve, heartbeat=0.05)

    server.route("GET", "/api/events", events)
    server.start()
    connection, _ = open_stream(server.port)
    try:
        data = read_until(connection, b"data: end\n\n")
        # the handler returned: the server closes the stream
        assert connection.recv(4096) == b""
    finally:
        connection.close()
    assert done.wait(5.0)
    assert 3 <= data.count(b": keep-alive\n\n") <= 7


def test_shutdown_ends_an_open_event_stream(server):
    started, done = threading.Event(), threading.Event()

    def events(request):
        def serve(writer):
            writer.send("first")
            started.set()
            while writer.wait(10.0):
                pass
            done.set()

        return EventStream(serve)

    server.route("GET", "/api/events", events)
    server.start()
    connection, _ = open_stream(server.port)
    try:
        assert started.wait(5.0)
        read_until(connection, b"first\n\n")
        server.shutdown()
        assert done.wait(5.0)
        assert connection.recv(4096) == b""
    finally:
        connection.close()


def test_a_stream_function_that_fails_is_logged_and_ends_only_its_stream(server, client):
    def events(request):
        def serve(writer):
            writer.send("first")
            raise RuntimeError("stream bug")

        return EventStream(serve)

    server.route("GET", "/api/events", events)
    server.route("GET", "/status", echo)
    server.start()
    connection, _ = open_stream(server.port)
    try:
        assert read_until(connection, b"\x00") == b"data: first\n\n"
    finally:
        connection.close()
    assert client.get("/status")[0] == 200
    assert any("RuntimeError: stream bug" in line for line in server.lines)


def test_a_page_that_stops_reading_is_given_up_after_the_send_timeout(server):
    result = {}
    done = threading.Event()

    def events(request):
        def serve(writer):
            chunk = "x" * 65536
            start = time.monotonic()
            sent = 0
            # nobody reads: the socket buffers fill, then a send waits for the timeout
            while writer.send(chunk) and sent < 4096:
                sent += 1
            result["sent"], result["waited"], result["closed"] = sent, time.monotonic() - start, writer.closed
            done.set()

        return EventStream(serve, send_timeout=0.2)

    server.route("GET", "/api/events", events)
    server.start()
    connection, _ = open_stream(server.port)
    try:
        assert done.wait(10.0)
    finally:
        connection.close()
    assert result["closed"] and result["sent"] < 4096
    assert 0.15 < result["waited"] < 5.0


def test_the_writer_formats_events_and_stops_at_a_closed_peer():
    ours, theirs = socket.socketpair()
    try:
        writer = SseWriter(ours, heartbeat=60.0)
        assert writer.send("") and writer.send({"a": 1}, event="state") and writer.comment("note\nmore")
        assert theirs.recv(4096) == b'data: \n\nevent: state\ndata: {"a":1}\n\n: note\n\n'
        # only the line ends of an event stream cut the data, and each of them once
        assert writer.send("a\r\nb\rc\x0bd\u2028e\n")
        assert theirs.recv(4096) == "data: a\ndata: b\ndata: c\x0bd\u2028e\ndata: \n\n".encode()
        with pytest.raises(ValueError):
            writer.send("x", event="a\nb")
        assert writer.alive() and writer.wait(0.01) and not writer.closed
        # stray bytes from the page are dropped, they are not the end of the stream
        theirs.sendall(b"hello")
        assert writer.alive() and writer.alive()
        theirs.close()
        start = time.monotonic()
        assert not writer.wait(5.0)
        assert time.monotonic() - start < 1.0
        assert writer.closed and not writer.send("late") and not writer.alive()
    finally:
        ours.close()
        theirs.close()


def test_a_writer_whose_own_socket_is_closed_reports_the_client_gone():
    ours, theirs = socket.socketpair()
    writer = SseWriter(ours)
    ours.close()
    theirs.close()
    assert not writer.send("x")
    assert writer.closed and not writer.wait(1.0)


# --- client ---------------------------------------------------------------------------------------------------------


class ScriptedServer(threading.Thread):
    """A listener that serves one request per connection as scripted, then closes that connection.

    ``answer``: a keep-alive answer (which makes the client keep a connection the server has closed);
    ``drop``: read the request and close without an answer; ``text``: an answer that is no JSON.
    """

    def __init__(self, script):
        super().__init__(daemon=True)
        self.script = list(script)
        self.listener = socket.create_server((HOST, 0))
        self.listener.settimeout(5.0)
        self.port = self.listener.getsockname()[1]
        self.requests: list[bytes] = []
        self.handled = threading.Semaphore(0)

    def run(self):
        try:
            for behaviour in self.script:
                connection, _ = self.listener.accept()
                with connection:
                    connection.settimeout(5.0)
                    request = b""
                    while b"\r\n\r\n" not in request:
                        chunk = connection.recv(4096)
                        if not chunk:
                            break
                        request += chunk
                    self.requests.append(request)
                    body = b"hello" if behaviour == "text" else b'{"n":%d}' % len(self.requests)
                    if behaviour != "drop":
                        connection.sendall(
                            b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                            b"Content-Length: %d\r\n\r\n%s" % (len(body), body)
                        )
                self.handled.release()
        except OSError:
            pass
        finally:
            self.listener.close()

    def pending_connection(self, timeout: float = 0.2) -> bool:
        """Whether somebody connects within ``timeout`` [s] without being served."""
        return bool(select.select([self.listener], [], [], timeout)[0])


def test_the_client_connects_again_once_when_its_kept_connection_was_closed():
    remote = ScriptedServer(["answer", "answer"])
    remote.start()
    with JsonHttpClient(HOST, remote.port, timeout=5.0) as client:
        assert client.get("/status") == (200, {"n": 1})
        assert remote.handled.acquire(timeout=5.0)
        # the server closed the connection after its answer; the client only finds out by using it
        assert client.post("/arm", b'{"a":1}') == (200, {"n": 2})
    remote.join(5.0)
    assert len(remote.requests) == 2 and remote.requests[1].startswith(b"POST /arm ")


def test_the_client_gives_up_when_the_second_connection_is_dropped_too():
    remote = ScriptedServer(["answer", "drop", "answer"])
    remote.start()
    with JsonHttpClient(HOST, remote.port, timeout=5.0) as client:
        assert client.get("/status")[0] == 200
        assert remote.handled.acquire(timeout=5.0)
        with pytest.raises(HttpClientError) as failure:
            client.get("/status")
        assert not failure.value.timed_out and "/status" in str(failure.value)
        assert not remote.pending_connection()
        assert len(remote.requests) == 2
        # the client is usable again afterwards
        assert client.get("/status") == (200, {"n": 3})
    remote.join(5.0)


def test_a_request_on_a_new_connection_is_never_sent_twice():
    remote = ScriptedServer(["drop", "answer"])
    remote.start()
    with JsonHttpClient(HOST, remote.port, timeout=5.0) as client:
        with pytest.raises(HttpClientError):
            client.post("/go", b"{}")
        assert not remote.pending_connection()
        assert len(remote.requests) == 1
        assert client.get("/status") == (200, {"n": 2})
    remote.join(5.0)


def test_a_request_that_times_out_is_reported_and_never_repeated(server):
    release = threading.Event()
    calls = []

    def slow(request):
        calls.append(1)
        release.wait(5.0)
        return 200, {}, None

    server.route("POST", "/go", slow)
    server.route("GET", "/status", echo)
    server.start()
    with JsonHttpClient(HOST, server.port, timeout=5.0) as client:
        assert client.get("/status")[0] == 200
        start = time.monotonic()
        with pytest.raises(HttpClientError) as failure:
            client.post("/go", b"{}", timeout=0.2)
        assert failure.value.timed_out
        assert 0.15 < time.monotonic() - start < 2.0
        release.set()
        # the late answer of the abandoned connection must not be taken for the next one
        status, reply = client.get("/status")
        assert status == 200 and reply["path"] == "/status"
    assert calls == [1]


class ScriptedAnswers(threading.Thread):
    """A device that takes connections and, for each request it reads, writes what the script says: a list of
    ``(bytes, pause before them)`` per request, on whichever connection the request came. It stops writing as
    soon as its peer is gone, and after ``patience`` [s] it closes everything."""

    def __init__(self, script: list[list[tuple[bytes, float]]], patience: float = 8.0):
        super().__init__(daemon=True)
        self.script = list(script)
        self.patience = patience
        self.listener = socket.create_server((HOST, 0))
        self.listener.settimeout(0.05)
        self.port = self.listener.getsockname()[1]
        self.requests: list[bytes] = []
        self.connections = 0
        self.closed = threading.Event()

    def run(self):
        deadline = time.monotonic() + self.patience
        open_connections: list[socket.socket] = []
        try:
            while not self.closed.is_set() and time.monotonic() < deadline:
                try:
                    connection, _ = self.listener.accept()
                except TimeoutError:
                    connection = None
                if connection is not None:
                    self.connections += 1
                    connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    open_connections.append(connection)
                for connection in list(open_connections):
                    if not select.select([connection], [], [], 0.0)[0]:
                        continue
                    try:
                        request = connection.recv(65536)
                    except OSError:
                        request = b""
                    if not request:
                        connection.close()
                        open_connections.remove(connection)
                        continue
                    self.requests.append(request)
                    pieces = self.script.pop(0) if self.script else []
                    for data, pause in pieces:
                        if self.closed.wait(pause) or time.monotonic() > deadline:
                            break
                        try:
                            connection.sendall(data)
                        except OSError:
                            break
        finally:
            for connection in open_connections:
                connection.close()
            self.listener.close()

    def close(self) -> None:
        self.closed.set()
        self.join(5.0)


def bytewise(data: bytes, pause: float) -> list[tuple[bytes, float]]:
    """``data`` one byte at a time, each after ``pause`` [s]."""
    return [(data[index : index + 1], pause) for index in range(len(data))]


STATUS_LINE = b"HTTP/1.1 200 OK\r\n"
HEADERS = b"Content-Type: application/json\r\nContent-Length: 40\r\n\r\n"
BODY = b'{"text":"0123456789012345678901234567"}\n'
assert len(BODY) == 40


@pytest.mark.parametrize(
    "answer",
    [
        pytest.param(bytewise(STATUS_LINE + HEADERS + BODY, 0.4), id="status line"),
        pytest.param([(STATUS_LINE, 0.0), *bytewise(HEADERS + BODY, 0.4)], id="header"),
        pytest.param([(STATUS_LINE + HEADERS, 0.0), *bytewise(BODY, 0.4)], id="body"),
    ],
)
@pytest.mark.parametrize("once", [False, True])
def test_an_answer_that_trickles_in_ends_at_the_time_limit_of_the_request(answer, once):
    """A time limit for each read alone is no limit: a device that answers one byte every 0.4 s kept a request
    with a limit of 1 s open for as long as it had bytes, in the status line, in a header and in the body."""
    device = ScriptedAnswers([answer])
    device.start()
    try:
        start = time.monotonic()
        with pytest.raises(HttpClientError) as failure:
            if once:
                request_once(HOST, device.port, "POST", "/go", b"{}", timeout=1.0)
            else:
                with JsonHttpClient(HOST, device.port, timeout=5.0) as client:
                    client.post("/go", b"{}", timeout=1.0)
        lasted = time.monotonic() - start
        assert failure.value.timed_out and failure.value.sent
        # at the limit: not at the first slow byte, and not when the device is through (16 s and more)
        assert 0.95 < lasted < 2.0, lasted
        assert len(device.requests) == 1
    finally:
        device.close()


def test_a_piece_of_an_answer_does_not_begin_the_time_limit_again():
    """The other half of one limit for the whole answer: a few bytes shortly before the limit, and nothing after
    them. The request ends at its limit and not one limit after those bytes."""
    device = ScriptedAnswers([[(STATUS_LINE[:9], 0.8)]])
    device.start()
    try:
        with JsonHttpClient(HOST, device.port, timeout=5.0) as client:
            start = time.monotonic()
            with pytest.raises(HttpClientError) as failure:
                client.post("/go", b"{}", timeout=1.0)
            lasted = time.monotonic() - start
        assert failure.value.timed_out and 0.95 < lasted < 1.6, lasted
    finally:
        device.close()


def test_a_slow_answer_that_is_complete_within_the_time_limit_is_read():
    """The limit is for the whole answer and not a pace: pieces that are 0.4 s apart are an answer when the last
    one is there in time."""
    pieces = [(STATUS_LINE[:9], 0.0), (STATUS_LINE[9:] + HEADERS[:20], 0.4), (HEADERS[20:] + BODY[:5], 0.4)]
    device = ScriptedAnswers([[*pieces, (BODY[5:], 0.4)], [(STATUS_LINE + HEADERS + BODY, 0.0)]])
    device.start()
    try:
        with JsonHttpClient(HOST, device.port, timeout=5.0) as client:
            start = time.monotonic()
            assert client.post("/go", b"{}", timeout=3.0) == (200, {"text": "0123456789012345678901234567"})
            assert 1.1 < time.monotonic() - start < 3.0
            # and the connection is as good as before
            assert client.get("/status", timeout=3.0)[0] == 200
        assert device.connections == 1 and len(device.requests) == 2
    finally:
        device.close()


@pytest.mark.parametrize("once", [False, True])
def test_a_connect_that_hangs_ends_at_the_time_limit_of_the_request(monkeypatch, once):
    """A host that is switched off answers no connect, and the system goes on asking it for minutes. The connect
    waits for what is left of the request's limit, like every other wait of the exchange. The host is played by
    a socket whose connect behaves as the system's does towards such a host: it fails when the socket's own
    time limit has passed, and without one it does not come back."""
    reserved = socket.create_server((HOST, 0))  # keeps the port; nothing is ever sent to it
    target = reserved.getsockname()
    limits, test_over = [], threading.Event()

    class NoAnswerToConnect(socket.socket):
        def connect(self, address):
            if tuple(address) != target:
                return super().connect(address)
            limits.append(self.gettimeout())
            if test_over.wait(limits[-1]):
                raise ConnectionAbortedError("the test is over")
            raise TimeoutError("timed out")

    monkeypatch.setattr(socket, "socket", NoAnswerToConnect)
    failures = []

    def ask():
        start = time.monotonic()
        try:
            if once:
                request_once(HOST, target[1], "POST", "/stop", b"{}", timeout=0.5)
            else:
                with JsonHttpClient(HOST, target[1], timeout=30.0) as client:
                    client.get("/status", timeout=0.5)
        except HttpClientError as error:
            failures.append((error, time.monotonic() - start))

    asking = threading.Thread(target=ask, daemon=True)
    asking.start()
    try:
        asking.join(5.0)
        assert not asking.is_alive(), "the connect waits without a time limit"
    finally:
        test_over.set()
        asking.join(5.0)
        reserved.close()
    ((error, lasted),) = failures
    assert error.timed_out and 0.45 < lasted < 2.0, lasted
    # the limit of the request and not the client's own: what was left of the 0.5 s when the connect began
    assert len(limits) == 1 and 0.0 < limits[0] <= 0.5


def test_a_send_to_a_peer_that_does_not_read_ends_at_the_time_limit_of_the_request():
    """A request is small and its send returns at once, until the peer stops reading: then the send waits for
    room, and it must not wait longer than the request may take. The peer answers one request and reads nothing
    after it, and the next request has a body no socket buffer holds. That request is the second on its
    connection because the socket still has the time limit of the last wait before it, here the 30 s of the
    first request: a send that sets none of its own would wait that long."""
    body = bytes(16 * 1024 * 1024)
    listener = socket.create_server((HOST, 0))
    port = listener.getsockname()[1]
    client_through, arrived = threading.Event(), []

    def peer():
        with contextlib.suppress(OSError), listener.accept()[0] as connection:
            connection.settimeout(10.0)
            request = b""
            while b"\r\n\r\n" not in request:
                chunk = connection.recv(4096)
                if not chunk:
                    return
                request += chunk
            connection.sendall(STATUS_LINE + HEADERS + BODY)
            client_through.wait(60.0)
            # what the client got rid of before it gave up: the rest of its body never left it
            count = 0
            arrived.append(count)
            while chunk := connection.recv(1 << 20):
                count += len(chunk)
                arrived[0] = count

    serving = threading.Thread(target=peer, daemon=True)
    serving.start()
    failures = []

    def ask(client):
        start = time.monotonic()
        try:
            client.post("/go", body, timeout=0.5)
        except HttpClientError as error:
            failures.append((error, time.monotonic() - start))

    client = JsonHttpClient(HOST, port, timeout=30.0)
    asking = threading.Thread(target=ask, args=(client,), daemon=True)
    try:
        assert client.get("/status") == (200, {"text": "0123456789012345678901234567"})
        asking.start()
        asking.join(6.0)
        assert not asking.is_alive(), "the send waits without the time limit of its request"
    finally:
        client_through.set()
        asking.join(20.0)
        client.close()
        serving.join(20.0)
        listener.close()
    ((error, lasted),) = failures
    assert error.timed_out and error.sent and 0.45 < lasted < 2.0, lasted
    # the send was what waited: had the buffers of this machine held the body, the wait had been for the answer
    assert arrived and arrived[0] < len(body), "the socket buffers took the whole body; the send never waited"


def test_a_request_whose_time_limit_has_passed_is_not_begun(server):
    server.route("GET", "/status", echo)
    server.start()
    with JsonHttpClient(HOST, server.port, timeout=5.0) as client:
        with pytest.raises(HttpClientError) as failure:
            client.get("/status", timeout=0.0)
        assert failure.value.timed_out and server.connection_count() == 0
        assert client.get("/status")[0] == 200


def test_the_time_limit_of_a_request_includes_its_wait_for_another_request_of_the_client(server):
    """Requests of one client go out one after the other. One that waits behind a request that hangs fails at
    its own limit, without having been sent: no caller waits longer than the limit it gave."""
    release = threading.Event()
    arrived = []

    def slow(request):
        arrived.append(request.path)
        release.wait(5.0)
        return 200, {}, None

    server.route("POST", "/go", slow)
    server.route("GET", "/status", lambda request: (arrived.append(request.path), (200, {}, None))[1])
    server.start()
    with JsonHttpClient(HOST, server.port, timeout=5.0) as client:
        hanging = threading.Thread(target=lambda: client.post("/go", b"{}"))
        hanging.start()
        assert wait_until(lambda: arrived == ["/go"])
        start = time.monotonic()
        with pytest.raises(HttpClientError) as failure:
            client.get("/status", timeout=0.3)
        lasted = time.monotonic() - start
        assert failure.value.timed_out and not failure.value.sent and "not sent" in str(failure.value)
        assert 0.25 < lasted < 1.5 and arrived == ["/go"]
        release.set()
        hanging.join(5.0)
        # what is left of the limit after the wait is the limit of the exchange
        assert client.get("/status", timeout=1.0)[0] == 200


def test_the_wait_for_another_request_is_taken_off_the_time_limit_of_the_exchange(server):
    """A request that got its turn after a wait has what is left of its limit for the exchange, not the whole
    limit once more."""
    arrived = []

    def slow(seconds):
        def handler(request):
            arrived.append(request.path)
            time.sleep(seconds)
            return 200, {}, None

        return handler

    server.route("POST", "/go", slow(0.8))
    server.route("GET", "/status", slow(3.0))
    server.start()
    with JsonHttpClient(HOST, server.port, timeout=5.0) as client:
        first = threading.Thread(target=lambda: client.post("/go", b"{}"))
        first.start()
        assert wait_until(lambda: arrived == ["/go"])
        start = time.monotonic()
        with pytest.raises(HttpClientError) as failure:
            client.get("/status", timeout=1.2)
        lasted = time.monotonic() - start
        first.join(5.0)
    # it was sent, when the first request was through, and given up 1.2 s after the call
    assert failure.value.timed_out and failure.value.sent and arrived == ["/go", "/status"]
    assert 1.15 < lasted < 1.7, lasted


def test_closing_a_client_never_waits_for_a_request_that_is_under_way(server):
    """A console that ends must not wait for an agent that does not answer. The request under way fails at
    once, is not sent a second time, and the client is as good as new afterwards."""
    release = threading.Event()
    arrived, failures = [], []

    def slow(request):
        arrived.append(request.path)
        release.wait(8.0)
        return 200, {}, None

    def ask(client):
        try:
            client.post("/go", b"{}")
        except HttpClientError as error:
            failures.append((error, time.monotonic()))

    server.route("POST", "/go", slow)
    server.route("GET", "/status", echo)
    server.start()
    client = JsonHttpClient(HOST, server.port, timeout=8.0)
    try:
        # on a kept connection: one that was closed under a request must not be taken for one the server dropped
        assert client.get("/status")[0] == 200
        hanging = threading.Thread(target=ask, args=(client,))
        hanging.start()
        assert wait_until(lambda: arrived == ["/go"])
        start = time.monotonic()
        client.close()
        assert time.monotonic() - start < 0.5
        hanging.join(3.0)
        assert not hanging.is_alive() and len(failures) == 1
        error, failed_at = failures[0]
        assert failed_at - start < 1.0 and not error.timed_out
        time.sleep(0.2)
        assert arrived == ["/go"]
        assert client.get("/status")[0] == 200
    finally:
        release.set()
        client.close()


def test_an_exchange_also_returns_the_headers_of_the_answer(server):
    server.answer_headers = lambda request, status, body: {"X-Show-Protocol": "1"}
    server.route("GET", "/status", echo)
    server.start()
    with JsonHttpClient(HOST, server.port, timeout=5.0) as client:
        status, reply, headers = client.exchange("GET", "/status")
        assert status == 200 and reply["path"] == "/status"
        assert headers["x-show-protocol"] == "1" and headers.get("X-Show-Answer-Mac") is None
        assert client.request("GET", "/status") == (200, client.exchange("GET", "/status")[1])


def numbered(number: int) -> bytes:
    body = b'{"n":%d}' % number
    return b"HTTP/1.1 200 OK\r\nContent-Length: %d\r\n\r\n%s" % (len(body), body)


def test_a_stray_answer_in_the_stream_costs_one_request_and_not_the_connection_for_ever():
    """A device puts one extra answer into the connection, a moment after a genuine one. From then on each
    request reads the answer to the request before it, and each of those is refused by the check; nothing
    brought the stream back in step. The client drops the connection with the first answer it refuses."""
    device = ScriptedAnswers(
        [[(numbered(1), 0.0), (numbered(99), 0.1)], [(numbered(2), 0.0)], [(numbered(3), 0.0)], [(numbered(4), 0.0)]]
    )
    device.start()

    def check(method, path, headers, status, answer_headers, answer) -> bool:
        return json.loads(answer)["n"] == int(path.rsplit("/", 1)[1])

    try:
        with JsonHttpClient(HOST, device.port, timeout=3.0, answer_check=check) as client:
            assert client.get("/request/1") == (200, {"n": 1})
            time.sleep(0.4)
            with pytest.raises(UnverifiedAnswerError):
                client.get("/request/2")
            # the device answered request 2 with number 2, behind the stray answer: on a new connection the
            # numbers are those of the requests again
            assert client.get("/request/3") == (200, {"n": 3})
            assert client.get("/request/4") == (200, {"n": 4})
        assert device.connections == 2
    finally:
        device.close()


def test_no_listener_is_a_client_error():
    with socket.create_server((HOST, 0)) as listener:
        port = listener.getsockname()[1]
    with pytest.raises(HttpClientError) as failure:
        request_once(HOST, port, "GET", "/status", timeout=1.0)
    assert f"{HOST}:{port}" in str(failure.value) and not failure.value.timed_out


def test_an_answer_that_is_no_json_object_is_a_client_error(server):
    server.route("GET", "/text", lambda request: (200, "hello", None))
    server.route("GET", "/list", lambda request: (200, [1, 2], None))
    server.route("GET", "/empty", lambda request: (204, b"", None))
    server.route("GET", "/big", lambda request: (200, {"x": "y" * 4096}, None))
    server.start()
    with JsonHttpClient(HOST, server.port, timeout=5.0, max_response=1024) as client:
        for path in ("/text", "/list", "/big"):
            with pytest.raises(HttpClientError):
                client.get(path)
        assert client.get("/empty") == (204, {})
    remote = ScriptedServer(["text"])
    remote.start()
    with pytest.raises(HttpClientError):
        request_once(HOST, remote.port, "GET", "/status", timeout=5.0)
    remote.join(5.0)


def test_threads_share_a_client_one_request_at_a_time(server, client):
    active, overlaps = [], []

    def slow(request):
        active.append(1)
        overlaps.append(len(active))
        time.sleep(0.01)
        active.pop()
        return 200, {}, None

    server.route("GET", "/status", slow)
    server.start()
    threads = [threading.Thread(target=lambda: [client.get("/status") for _ in range(5)]) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(overlaps) == 20 and max(overlaps) == 1


def signed_agent(server, key: bytes) -> None:
    """Routes that answer as an agent does, as far as the signature goes."""
    verifier = show_protocol.RequestVerifier(key, agent=AGENT)

    def handle(request: Request):
        try:
            if request.path == show_protocol.PATH_SESSION:
                who = verifier.open_session(
                    request.method, request.target, request.headers, request.body, agent_idle=True
                )
            elif request.path == show_protocol.PATH_STOP:
                who = verifier.verify_stop(request.method, request.target, request.headers, request.body)
            else:
                who = verifier.verify(request.method, request.target, request.headers, request.body)
        except show_protocol.ProtocolError as error:
            return error.status, error.reply(), None
        answer = {"session": who.session, "controller": who.controller, "counter": who.counter}
        return 200, {**answer, "challenge": verifier.challenge()}, None

    for method, path in (("POST", "/session"), ("POST", "/arm"), ("GET", "/status"), ("POST", "/stop")):
        server.route(method, path, handle)
    server.start()


def test_a_signed_request_survives_the_way_through_client_and_server(server, client):
    """The path and the body bytes the verifier gets are the ones the signer signed."""
    signed_agent(server, KEY)
    signer = show_protocol.RequestSigner(KEY, agent=AGENT)
    challenges = show_protocol.ChallengeCache()
    # the first session request has no challenge to carry: its refusal brings one
    headers, body = signer.session_request(challenges.challenge)
    status, reply = client.post("/session", body, headers)
    assert status == 409 and reply["error"] == show_protocol.ERROR_STALE and challenges.remember(reply)
    headers, body = signer.session_request(challenges.challenge)
    status, reply = client.post("/session", body, headers)
    assert status == 200 and reply["controller"] and challenges.remember(reply)
    signer.adopt(reply)
    body = show_protocol.encode_body(challenges.attach({"show_id": "s1"}))
    headers = signer.headers("POST", "/arm", body)
    status, reply = client.post("/arm", body, headers)
    assert status == 200 and (reply["session"], reply["controller"], reply["counter"]) == (signer.session, True, 1)
    status, reply = client.post("/arm", body, headers)
    assert status == 409 and reply["error"] == show_protocol.ERROR_REPLAY
    assert client.get("/status", signer.headers("GET", "/status"))[1]["counter"] == 2
    assert client.post("/arm", body + b" ", signer.headers("POST", "/arm", body))[0] == 401
    assert client.get("/status")[0] == 401
    status, reply = client.post("/arm", b"{}", signer.headers("POST", "/arm", b"{}"))
    assert status == 409 and reply["error"] == show_protocol.ERROR_STALE and len(reply["challenge"]) == 32
    # the console of another robot's row reaches this agent: neither its commands nor its stop are followed
    stranger = show_protocol.RequestSigner(KEY, agent="right")
    stranger.adopt({"session": signer.session})
    assert client.post("/arm", body, stranger.headers("POST", "/arm", body))[0] == 401
    headers, body = stranger.stop_request()
    assert request_once(HOST, server.port, "POST", "/stop", body, headers)[0] == 401
    headers, body = signer.stop_request()
    status, reply = request_once(HOST, server.port, "POST", "/stop", body, headers)
    assert status == 200 and (reply["session"], reply["controller"], reply["counter"]) == (None, False, 0)
    assert request_once(HOST, server.port, "POST", "/stop", body, headers)[0] == 409


# --- signed answers: the server's hook and the client's check -------------------------------------------------------


def broken(request: Request):
    raise RuntimeError("bug")


def refusing(request: Request):
    raise HttpError(422, "no")


def test_the_server_asks_for_the_headers_of_every_answer_to_a_request_it_could_read(server):
    """One place signs: what a handler returned, what it refused, what it broke, and what the server itself
    answers for a path or a method it does not have. The hook sees the status and the bytes that leave."""
    asked: list[tuple[str, str, int, bytes]] = []

    def sign(request: Request, status: int, body: bytes) -> dict[str, str]:
        asked.append((request.method, request.target, status, body))
        return {"X-Test-Answer": f"{status}-{len(body)}", "X-Test-Second": "b"}

    server.answer_headers = sign
    server.route("POST", "/arm", echo)
    server.route("POST", "/broken", broken)
    server.route("POST", "/refusing", refusing)
    server.start()

    def post(target: str) -> tuple[int, dict[str, str], bytes]:
        request = f"POST {target} HTTP/1.1\r\nHost: {HOST}\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{{}}"
        return raw_answer(server.port, request.encode())

    for target, expected in (("/arm?x=1", 200), ("/broken", 500), ("/refusing", 422), ("/nowhere", 404)):
        status, headers, body = post(target)
        assert status == expected and asked[-1] == ("POST", target, expected, body)
        assert (headers["x-test-answer"], headers["x-test-second"]) == (f"{expected}-{len(body)}", "b")
    status, headers, body = raw_answer(server.port, f"GET /arm HTTP/1.1\r\nHost: {HOST}\r\n\r\n".encode())
    assert status == 405 and asked[-1] == ("GET", "/arm", 405, body) and "x-test-answer" in headers
    assert len(asked) == 5


def test_the_server_signs_nothing_for_a_request_it_could_not_read(server):
    """There is no request to sign an answer for; these answers stay as they were."""
    asked = []
    server.answer_headers = lambda request, status, body: asked.append(status) or {"X-Test-Answer": "a"}
    server.route("POST", "/arm", echo)
    server.start()
    head = f"POST /arm HTTP/1.1\r\nHost: {HOST}\r\n"
    for request, expected in (
        (head + "\r\n", 411),
        (head + "Content-Length: x\r\n\r\n", 400),
        (head + "Content-Length: 99999999\r\n\r\n", 413),
        (head + "".join(f"X-{index}: 1\r\n" for index in range(200)) + "\r\n", 431),
    ):
        status, headers, _ = raw_answer(server.port, request.encode())
        assert status == expected and "x-test-answer" not in headers, request[:60]
    assert asked == []


@pytest.mark.parametrize(
    "hook",
    [
        lambda request, status, body: 1 / 0,
        lambda request, status, body: {"X-Test-Answer": "a\r\nSet-Cookie: x=1"},
        lambda request, status, body: {"X-Test Answer": "a"},
        lambda request, status, body: {"X-Test-Answer:": "a"},
        lambda request, status, body: {"X-Test-Answer": 5},
        lambda request, status, body: {"X-Test-Answer": "a", "X-Other": "b\n"},
        lambda request, status, body: "X-Test-Answer: a",
    ],
)
def test_a_signing_function_that_fails_leaves_the_answer_unsigned_and_the_server_running(server, client, hook):
    """An unsigned answer is one its reader does not take, which is the safe side of a bug here; and nothing
    the function returns can add a line to the answer that is not a header of its own."""
    server.answer_headers = hook
    server.route("GET", "/status", echo)
    server.start()
    for _ in range(2):
        status, headers, body = raw_answer(server.port, f"GET /status HTTP/1.1\r\nHost: {HOST}\r\n\r\n".encode())
        assert status == 200 and json.loads(body)["path"] == "/status"
        assert not any(name.startswith(("x-test", "x-other", "set-cookie")) for name in headers)
    assert client.get("/status")[0] == 200
    assert any("answer headers" in line for line in server.lines)


def test_a_server_without_a_signing_function_answers_as_before(server, client):
    server.route("GET", "/status", echo)
    server.start()
    assert server.answer_headers is None and client.get("/status")[0] == 200
    with JsonHttpServer(HOST, 0, answer_headers=lambda request, status, body: None) as other:
        other.route("GET", "/status", echo)
        other.start()
        assert request_once(HOST, other.port, "GET", "/status")[0] == 200


def test_the_client_shows_its_check_the_request_and_the_answer_as_they_were(server):
    server.answer_headers = lambda request, status, body: {"X-Test-Answer": "signed"}
    server.route("POST", "/arm", echo)
    server.start()
    shown = []

    def check(method, path, headers, status, answer_headers, answer) -> bool:
        shown.append((method, path, dict(headers), status, answer_headers.get("x-test-answer"), answer))
        return True

    with JsonHttpClient(HOST, server.port, timeout=5.0, answer_check=check) as checking:
        status, reply = checking.post("/arm?x=1", b'{"a":1}', {"X-Show-Mac": "m"})
    method, path, headers, seen_status, signature, answer = shown[0]
    assert (method, path, seen_status, signature) == ("POST", "/arm?x=1", 200, "signed") and len(shown) == 1
    assert headers["X-Show-Mac"] == "m" and json.loads(answer) == reply and reply["body"] == '{"a":1}'


@pytest.mark.parametrize("path", ["/arm", "/refusing", "/broken", "/nowhere"])
@pytest.mark.parametrize("check", [lambda *answer: False, lambda *answer: None, lambda *answer: 1 / 0])
def test_an_answer_the_check_does_not_take_never_reaches_the_caller_as_an_answer(server, path, check):
    """Whatever the status: the caller gets an error of the client, as for no answer, with the status and the
    body in it for a message. No caller can read such an answer by forgetting to look."""
    server.route("POST", "/arm", echo)
    server.route("POST", "/refusing", refusing)
    server.route("POST", "/broken", broken)
    server.start()
    expected = {"/arm": 200, "/refusing": 422, "/broken": 500, "/nowhere": 404}[path]
    with JsonHttpClient(HOST, server.port, timeout=5.0, answer_check=check) as checking:
        for _ in range(2):  # and the connection is in order for the next request
            with pytest.raises(UnverifiedAnswerError) as refusal:
                checking.post(path, {"a": 1})
            assert isinstance(refusal.value, HttpClientError) and not refusal.value.timed_out
            assert refusal.value.status == expected and isinstance(refusal.value.reply, dict)
            assert f"HTTP status {expected}" in str(refusal.value) and "not signed" in str(refusal.value)
    with pytest.raises(UnverifiedAnswerError):
        request_once(HOST, server.port, "POST", path, {"a": 1}, answer_check=check)
    assert request_once(HOST, server.port, "POST", path, {"a": 1})[0] == expected


def test_an_unverified_answer_is_not_asked_for_again(server):
    """It is an answer, so the request arrived: sending it again would be sending it twice."""
    arrived = []
    server.route("POST", "/arm", lambda request: (arrived.append(1), (200, {}, None))[1])
    server.start()
    checking = JsonHttpClient(HOST, server.port, timeout=5.0, answer_check=lambda *answer: False)
    with checking, pytest.raises(UnverifiedAnswerError):
        checking.post("/arm", {})
    assert arrived == [1]


def test_an_unverified_answer_that_is_no_json_keeps_its_status(server):
    server.route("GET", "/text", lambda request: (200, "plain", None))
    server.start()
    checking = JsonHttpClient(HOST, server.port, timeout=5.0, answer_check=lambda *answer: False)
    with checking, pytest.raises(UnverifiedAnswerError) as refusal:
        checking.get("/text")
    assert (refusal.value.status, refusal.value.reply) == (200, {})


def test_signer_and_verifier_sign_and_check_the_answers_through_client_and_server(server):
    """The two halves together: the agent's verifier signs at the server, the console's signer checks at the
    client, and the bytes each computes over are the bytes that travelled."""
    verifier = show_protocol.RequestVerifier(KEY, agent=AGENT)
    server.answer_headers = lambda request, status, body: verifier.answer_headers(
        request.method, request.target, request.headers, request.body, status, body
    )
    server.route("GET", "/status", echo)
    server.route("POST", "/stop", echo)
    server.route("POST", "/refusing", refusing)
    server.start()
    signer = show_protocol.RequestSigner(KEY, agent=AGENT)
    with JsonHttpClient(HOST, server.port, timeout=5.0, answer_check=signer.check_answer) as checking:
        headers, body = signer.stop_request()
        assert checking.post("/stop", body, headers)[0] == 200
        signer.adopt({"session": "5" * 32})
        assert checking.post("/refusing", b"{}", signer.headers("POST", "/refusing", b"{}"))[0] == 422
        # a status question is a signed request like the others, and its answer is taken by the same MAC
        status, _, answer_headers = checking.exchange("GET", "/status", None, signer.headers("GET", "/status"))
        assert status == 200 and show_protocol.protocol_version(answer_headers) == 1
        assert set(name.lower() for name in answer_headers if name.lower().startswith("x-show-")) == {
            "x-show-protocol",
            "x-show-answer-mac",
        }
        # a request this agent cannot check gets an answer the console does not take, whatever the handler said
        stranger = show_protocol.RequestSigner(KEY, agent="right")
        headers, body = stranger.stop_request()
        with pytest.raises(UnverifiedAnswerError) as refusal:
            checking.post("/stop", body, headers)
        assert refusal.value.status == 200
    other_key = show_protocol.RequestSigner(bytes(range(1, 33)), agent=AGENT)
    headers, body = signer.stop_request()
    with pytest.raises(UnverifiedAnswerError):
        request_once(HOST, server.port, "POST", "/stop", body, headers, answer_check=other_key.check_answer)
    assert request_once(HOST, server.port, "POST", "/stop", body, headers, answer_check=signer.check_answer)[0] == 200


def test_headers_made_at_the_moment_of_sending_keep_the_counters_of_threads_in_order(server, client):
    """Signed first and sent later, the requests of two threads can reach the agent in the other order."""
    signed_agent(server, KEY)
    signer = show_protocol.RequestSigner(KEY, agent=AGENT)
    headers, body = signer.session_request()
    headers, body = signer.session_request(client.post("/session", body, headers)[1]["challenge"])
    signer.adopt(client.post("/session", body, headers)[1])
    statuses: list[int] = []

    def work():
        for _ in range(25):
            statuses.append(client.get("/status", lambda: signer.headers("GET", "/status"))[0])

    threads = [threading.Thread(target=work) for _ in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert statuses == [200] * 150


def test_headers_of_a_repeated_request_are_made_once():
    """The request that is sent again after a dropped connection is the same request, counter included."""
    remote = ScriptedServer(["answer", "answer"])
    remote.start()
    made = []

    def headers():
        made.append(1)
        return {"X-Show-Counter": str(len(made))}

    with JsonHttpClient(HOST, remote.port, timeout=5.0) as client:
        assert client.get("/status", headers)[0] == 200
        assert remote.handled.acquire(timeout=5.0)
        assert client.get("/status", headers)[0] == 200
    remote.join(5.0)
    assert made == [1, 1]
    assert b"X-Show-Counter: 2" in remote.requests[1]


# --- checks of the page listener ------------------------------------------------------------------------------------


def test_host_must_name_the_loopback_listener_with_its_port():
    for host in ("127.0.0.1:8760", "localhost:8760", "LOCALHOST:8760", " 127.0.0.1:8760 "):
        assert host_allowed(host, 8760)
    for host in (
        None,
        "",
        "127.0.0.1",
        "localhost",
        "127.0.0.1:8761",
        "evil.example:8760",
        "127.0.0.1.evil.example:8760",
        "localhost.evil.example:8760",
        "192.168.1.5:8760",
        "[::1]:8760",
        "127.0.0.1:8760, evil.example",
    ):
        assert not host_allowed(host, 8760)


def test_an_origin_must_be_the_page_of_the_listener_when_there_is_one():
    assert origin_allowed(None, 8760)
    assert origin_allowed("http://127.0.0.1:8760", 8760) and origin_allowed("http://localhost:8760", 8760)
    for origin in (
        "null",
        "",
        "http://127.0.0.1:8761",
        "https://127.0.0.1:8760",
        "http://evil.example",
        "http://127.0.0.1:8760.evil.example",
        "http://localhost:8760/",
    ):
        assert not origin_allowed(origin, 8760)


def test_the_token_is_all_or_nothing():
    token = new_token()
    assert len(token) == 32 and new_token() != token
    assert token_matches(token, token)
    for given in (None, "", token[:-1], token + "0", token.upper() + "x", "é" * 32, 5):
        assert not token_matches(token, given)
    assert not token_matches("", "")
    with pytest.raises(ValueError):
        LoopbackGuard(8760, "")


def test_the_guard_keeps_other_pages_out_and_asks_the_api_for_the_token(site):
    token = new_token()
    with JsonHttpServer(HOST, 0, static_dir=site) as server:
        guard = LoopbackGuard(server.port, token)
        server.guard = guard

        def arm(request):
            guard.check_token(request)
            return 200, {"armed": True}, None

        def events(request):
            guard.check_token(request, allow_query=True)
            return 200, {"stream": True}, None

        server.route("POST", "/api/arm", arm)
        server.route("GET", "/api/events", events)
        server.start()
        here = f"127.0.0.1:{server.port}"
        with JsonHttpClient(HOST, server.port, timeout=5.0) as client:
            # http.client writes the Host header a browser would write for this address
            assert client.post("/api/arm", {}, {TOKEN_HEADER: token}) == (200, {"armed": True})
            assert client.post("/api/arm", {}, {"x-show-token": token, "Origin": f"http://{here}"})[0] == 200
            assert client.post("/api/arm", {}, {TOKEN_HEADER: token, "Host": f"localhost:{server.port}"})[0] == 200
            # the page itself needs no token, the API does
            assert client.post("/api/arm", {})[0] == 401
            assert client.post("/api/arm", {}, {TOKEN_HEADER: token[:-1] + "x"})[0] == 401
            assert client.post(f"/api/arm?token={token}", {})[0] == 401
            assert client.get(f"/api/events?token={token}") == (200, {"stream": True})
            assert client.get("/api/events?token=wrong")[0] == 401
            assert client.get("/api/events", {TOKEN_HEADER: token})[0] == 200
            # a page of another site: a foreign name that resolves here, or a script with another origin
            for headers in (
                {"Host": f"evil.example:{server.port}"},
                {"Host": "127.0.0.1"},
                {"Origin": "http://evil.example"},
                {"Origin": "null"},
            ):
                status, reply = client.post("/api/arm", {}, {TOKEN_HEADER: token, **headers})
                assert status == 403 and "error" in reply
        assert get(server.port, "/")[0] == 200
        status, _, body = raw_answer(server.port, b"GET / HTTP/1.1\r\nHost: evil.example\r\n\r\n")
        assert status == 403 and b"<html>" not in body
        status, _, _ = raw_answer(server.port, b"GET /show.js HTTP/1.1\r\n\r\n")
        assert status == 403
