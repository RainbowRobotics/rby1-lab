# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The show console (``show_console.py``): the page's listener on 127.0.0.1, the text mode and the command line.

The listener is asked as a browser would ask it, through ``http.client`` with the headers a page sends, against a
conductor that talks to fake agents (``show_fake_agent.py``). The command line is run in a process of its own
where its end by Ctrl-C is the subject.
"""

import _thread
import contextlib
import dataclasses
import http.client
import io
import json
import os
import signal
import socket
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from show_fake_agent import KEY, FakeAgent, FakeStage

import show_console
from rby1_reach_runtime import show_protocol as protocol
from rby1_reach_runtime.show_conductor import ConductorTiming, ShowConductor, connect_agents
from rby1_reach_runtime.show_http import TOKEN_HEADER
from rby1_reach_runtime.show_preset import load_venue, parse_show_preset
from show_console import CLIENT_HEADER, PageRegistry, ShowConsole, run_text_console, status_lines

HOST = "127.0.0.1"
DEPLOY_DIR = Path(__file__).resolve().parents[1]
FIRST, SECOND = "page-one-0001", "page-two-0002"


def paths(agent: FakeAgent) -> list[str]:
    return [request.path for request in agent.requests]


def wait_until(condition, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "the awaited state did not come"
        time.sleep(0.01)


class Site:
    """A console on a port the system picks, over fake agents on a simulated clock, and what a browser sends it."""

    def __init__(self, tmp_path, agents: dict[str, dict], **options):
        self.show = FakeStage(tmp_path, agents, attach=False, **options)
        self.ui = tmp_path / "ui"
        self.ui.mkdir(exist_ok=True)
        (self.ui / "index.html").write_text("<!doctype html><title>show</title>")
        (self.ui / "show.js").write_text("'use strict';")
        (self.ui / "notes.txt").write_text("not for the browser")
        self.log: list[str] = []
        self.console = ShowConsole(
            self.show.conductor, port=0, ui_directory=self.ui, now=self.show.clock.now, log=self.log.append
        )
        self.console.start()
        self.pages: list[Page] = []

    @property
    def conductor(self) -> ShowConductor:
        return self.show.conductor

    def request(self, method: str, path: str, body=None, *, token="right", client=None, headers=None):
        """One request on a connection of its own: ``(status, body, headers)``; a JSON body is parsed."""
        send = {"Host": f"{HOST}:{self.console.port}"}
        if token is not None:
            send[TOKEN_HEADER] = self.console.token if token == "right" else token
        if client is not None:
            send[CLIENT_HEADER] = client
        send.update(headers or {})
        data = None
        if body is not None:
            data = body if isinstance(body, bytes) else json.dumps(body).encode()
        elif method == "POST":
            data = b"{}"
        connection = http.client.HTTPConnection(HOST, self.console.port, timeout=5)
        try:
            connection.putrequest(method, path, skip_host=True)
            for name, value in send.items():
                connection.putheader(name, value)
            if data is not None:
                connection.putheader("Content-Length", str(len(data)))
            connection.endheaders(data)
            response = connection.getresponse()
            raw = response.read()
            answer_headers = {name.lower(): value for name, value in response.getheaders()}
            if answer_headers.get("content-type", "").startswith("application/json"):
                return response.status, json.loads(raw), answer_headers
            return response.status, raw, answer_headers
        finally:
            connection.close()

    def post(self, path: str, body=None, client=FIRST, **options):
        status, answer, _ = self.request("POST", path, body, client=client, **options)
        return status, answer

    def page(self, client: str | None = FIRST, token: str | None = "right", previous: str | None = None) -> "Page":
        page = Page(self, client, self.console.token if token == "right" else token, previous)
        self.pages.append(page)
        return page

    def close(self) -> None:
        for page in self.pages:
            page.close()
        self.console.close()
        self.show.close()


class Page:
    """The event stream of one page."""

    def __init__(self, site: Site, client: str | None, token: str | None, previous: str | None = None):
        """``previous`` is the id of the page load this one says it follows in its tab."""
        parts = (
            f"token={token}" if token else "",
            f"client={client}" if client else "",
            f"previous={previous}" if previous else "",
        )
        query = "&".join(part for part in parts if part)
        self.connection = http.client.HTTPConnection(HOST, site.console.port, timeout=5)
        self.connection.request("GET", f"/api/events?{query}")
        self.response = self.connection.getresponse()
        self.status = self.response.status
        self.headers = {name.lower(): value for name, value in self.response.getheaders()}

    def next_event(self) -> tuple[str, dict]:
        """The next event: its type and its data."""
        event, data = "message", []
        while True:
            line = self.response.fp.readline().decode("utf-8")
            assert line, "the event stream ended"
            line = line.rstrip("\n")
            if line.startswith("event: "):
                event = line[len("event: ") :]
            elif line.startswith("data: "):
                data.append(line[len("data: ") :])
            elif not line and data:
                return event, json.loads("\n".join(data))

    def state(self) -> dict:
        return self.next_event()[1]

    def state_where(self, condition, limit: int = 40) -> dict:
        for _ in range(limit):
            state = self.state()
            if condition(state):
                return state
        raise AssertionError("no state of the stream met the condition")

    def close(self) -> None:
        with contextlib.suppress(OSError):
            # a browser that closes a tab closes the connection; http.client needs the socket shut for that
            if self.connection.sock is not None:
                self.connection.sock.shutdown(socket.SHUT_RDWR)
        self.response.close()
        self.connection.close()


@pytest.fixture()
def site(tmp_path):
    sites = []

    def make(agents: dict[str, dict] | None = None, **options) -> Site:
        sites.append(Site(tmp_path, agents if agents is not None else {"left": {}, "right": {}}, **options))
        return sites[-1]

    yield make
    for made in sites:
        made.close()


# ---------------------------------------------------------------------- who may ask


def test_the_api_needs_the_token_of_the_printed_url(site):
    web = site()
    assert web.console.url == f"http://127.0.0.1:{web.console.port}/?token={web.console.token}"
    assert len(web.console.token) == 32
    for token in (None, "", "0" * 32, web.console.token[:-1]):
        status, answer, _ = web.request("GET", "/api/time", token=token)
        assert status == 401 and "token" in answer["error"]
        status, answer = web.post("/api/stop", token=token)
        assert status == 401
        assert web.page(token=token).status == 401
    for agent in web.show.agents.values():
        assert agent.received(protocol.PATH_STOP) == []
    # the token in the query is for the event stream only
    status, _, _ = web.request("GET", f"/api/time?token={web.console.token}", token=None)
    assert status == 401
    status, answer, _ = web.request("GET", "/api/time")
    assert status == 200 and set(answer) == {"t_receive", "t_send"}


def test_requests_through_another_name_or_from_another_page_are_refused(site):
    web = site()
    port = web.console.port
    for host in ("evil.example", f"evil.example:{port}", f"127.0.0.1:{port + 1}", f"192.168.1.5:{port}"):
        for path in ("/", "/show.js", "/api/time"):
            status, answer, _ = web.request("GET", path, headers={"Host": host})
            assert status == 403 and "Open the page as" in answer["error"]
        status, _ = web.post("/api/stop", headers={"Host": host})
        assert status == 403
    for origin in ("http://evil.example", "null", f"https://127.0.0.1:{port}", f"http://127.0.0.1:{port + 1}"):
        status, answer, _ = web.request("GET", "/api/time", headers={"Origin": origin})
        assert status == 403 and "other pages" in answer["error"]
        status, _ = web.post("/api/stop", headers={"Origin": origin})
        assert status == 403
    for agent in web.show.agents.values():
        assert agent.received(protocol.PATH_STOP) == []
    for host in (f"127.0.0.1:{port}", f"localhost:{port}"):
        status, _, _ = web.request("GET", "/api/time", headers={"Host": host, "Origin": f"http://{host}"})
        assert status == 200


def test_no_answer_carries_a_cors_header(site):
    web = site()
    answers = [
        web.request("GET", "/"),
        web.request("GET", "/api/time"),
        web.request("GET", "/api/time", headers={"Origin": "http://evil.example"}),
        web.request("POST", "/api/stop", client=FIRST),
        web.request("OPTIONS", "/api/stop", headers={"Access-Control-Request-Method": "POST"}),
    ]
    page = web.page()
    for headers in [answer[2] for answer in answers] + [page.headers]:
        assert not [name for name in headers if name.startswith("access-control-")]
    # a preflight gets no permission
    assert answers[-1][0] == 405


# ---------------------------------------------------------------------- files


def test_the_page_files_are_served(site):
    web = site()
    status, body, headers = web.request("GET", f"/?token={web.console.token}", token=None)
    assert status == 200 and body == b"<!doctype html><title>show</title>"
    assert headers["content-type"].startswith("text/html")
    status, body, headers = web.request("GET", "/show.js", token=None)
    assert status == 200 and body == b"'use strict';" and headers["content-type"].startswith("text/javascript")
    assert headers["cache-control"] == "no-store"
    for path in ("/notes.txt", "/missing.js", "/../show_console.py", "/%2e%2e/show_console.py", "/api/unknown"):
        status, _, _ = web.request("GET", path)
        assert status == 404, path


def test_the_page_directory_of_the_repository_has_an_index(site, tmp_path):
    web = site()
    console = ShowConsole(web.conductor, port=0)
    console.start()
    try:
        connection = http.client.HTTPConnection(HOST, console.port, timeout=5)
        connection.request("GET", "/")
        response = connection.getresponse()
        body = response.read()
        connection.close()
        assert response.status == 200 and response.getheader("Content-Type").startswith("text/html")
        assert b"<html" in body.lower()
    finally:
        console.close()


def test_the_music_file_is_served_with_a_size_guard(site, monkeypatch):
    web = site(audio={"file": "song.wav", "song_time": 0.0})
    song = web.show.tmp_path / "song.wav"
    song.write_bytes(b"RIFF" + bytes(range(256)) * 300)
    status, body, headers = web.request("GET", "/api/audio")
    assert status == 200 and body == song.read_bytes() and headers["content-type"] == "audio/wav"
    assert int(headers["content-length"]) == song.stat().st_size
    status, _, _ = web.request("GET", "/api/audio", token=None)
    assert status == 401

    monkeypatch.setattr(show_console, "MAX_AUDIO_BYTES", 1000)
    status, answer, _ = web.request("GET", "/api/audio")
    assert status == 500 and "at most" in answer["error"]
    monkeypatch.undo()
    song.unlink()
    status, answer, _ = web.request("GET", "/api/audio")
    assert status == 500 and "cannot be read" in answer["error"]

    silent = site()
    status, answer, _ = silent.request("GET", "/api/audio")
    assert status == 404 and answer == {"error": "This show has no music."}


# ---------------------------------------------------------------------- the event stream and the pages


def test_the_event_stream_delivers_the_state(site):
    web = site()
    page = web.page()
    assert page.status == 200 and page.headers["content-type"].startswith("text/event-stream")
    event, state = page.next_event()
    assert event == "state"
    assert state["show"]["name"] == "expo" and state["show"]["state"] == protocol.CONDUCTOR_SETUP
    assert [robot["name"] for robot in state["robots"]] == ["left", "right"]
    assert state["page"] == {
        "client": FIRST,
        "controller": True,
        "pages": 1,
        "limit": 3,
        "silenced": False,
        "silence_limit": 3.0,
    }
    assert state["operator"] == {"attached": True}

    # a change arrives at once, not with the next regular state
    started = time.monotonic()
    status, answer = web.post("/api/prepare", {"robot": "left", "confirmed": True})
    assert (status, answer) == (200, {"ok": True})
    state = page.state_where(lambda state: state["robots"][0]["state"] == "READY", limit=3)
    assert state["robots"][0]["ready"] is True

    # without a change the state still comes four times a second
    first = time.monotonic()
    versions = [page.state()["version"] for _ in range(4)]
    assert len(set(versions)) == 1
    assert 0.5 < time.monotonic() - first < 2.0 and time.monotonic() - started < 5.0


def test_the_operator_is_attached_while_the_controlling_page_listens(site):
    web = site({"solo": {}})
    conductor = web.conductor
    assert conductor.operator_attached is False
    status, answer = web.post("/api/arm")
    assert status == 403 and "Another page controls" in answer["error"]

    page = web.page()
    page.state()
    assert conductor.operator_attached is True
    page.close()
    wait_until(lambda: conductor.operator_attached is False)
    assert any("operator detached" in event["text"] for event in conductor.state()["log"])

    # a page that names no id is a new page each time
    anonymous = web.page(client=None)
    state = anonymous.state()
    assert state["page"]["controller"] is True and len(state["page"]["client"]) == 32
    assert web.post("/api/check", {"robot": "solo"}, client=state["page"]["client"])[0] == 200


def test_the_first_page_controls_and_the_others_watch_and_stop(site):
    web = site()
    first, second = web.page(FIRST), web.page(SECOND)
    assert first.state()["page"]["controller"] is True
    state = second.state_where(lambda state: state["page"]["pages"] == 2)
    assert state["page"]["client"] == SECOND and state["page"]["controller"] is False
    assert (state["page"]["pages"], state["page"]["limit"], state["page"]["silenced"]) == (2, 3, False)

    for path, body in (
        ("/api/check", {"robot": "left"}),
        ("/api/prepare", {"robot": "left", "confirmed": True}),
        ("/api/cancel", {"robot": "left"}),
        ("/api/arm", None),
        ("/api/disarm", None),
        ("/api/go", None),
        ("/api/audio_scheduled", {"show_id": "x"}),
        ("/api/audio_log", {"entries": []}),
        ("/api/venue", {"output_trim": 0.1}),
    ):
        for client in (SECOND, None, "somebody"):
            status, answer = web.post(path, body, client=client)
            assert status == 403 and "this one can watch and stop" in answer["error"], path
    for agent in web.show.agents.values():
        commands = set(paths(agent)) - {protocol.PATH_SESSION, protocol.PATH_STATUS, protocol.PATH_HEARTBEAT}
        assert commands == set()

    for name in ("left", "right"):
        assert web.post("/api/prepare", {"robot": name, "confirmed": True})[0] == 200
    status, answer = web.post("/api/stop", {"reason": "from the second page"}, client=SECOND)
    assert status == 200 and answer == {"ok": True, "robots": {"left": "stopped", "right": "stopped"}}
    for agent in web.show.agents.values():
        assert agent.state == "DONE"
    assert web.conductor.state()["show"]["stop"]["text"] == "from the second page"


def test_a_watching_page_takes_over_only_while_no_show_is_armed(site):
    web = site({"solo": {}})
    conductor = web.conductor
    first, second = web.page(FIRST), web.page(SECOND)
    first.state()
    second.state()
    assert web.post("/api/prepare", {"robot": "solo", "confirmed": True})[0] == 200
    assert web.post("/api/arm")[0] == 200

    # the second page came a moment ago, but it does not say that it follows the first one in its tab: it is
    # another tab, not the same page again
    first.close()
    wait_until(lambda: conductor.operator_attached is False)
    # the show is armed: the watching page stays a watcher, and no heartbeat keeps the robot armed
    for _ in range(3):
        state = second.state()
        assert state["page"]["controller"] is False and state["show"]["state"] == protocol.CONDUCTOR_ARMED
    conductor.tick()
    state = second.state_where(lambda state: state["page"]["controller"])
    assert state["show"]["state"] == protocol.CONDUCTOR_READY
    assert conductor.operator_attached is True
    assert web.post("/api/arm", client=SECOND)[0] == 200


def test_a_page_that_reconnects_with_its_id_keeps_the_control(site):
    web = site({"solo": {}})
    first = web.page(FIRST)
    first.state()
    watcher = web.page(SECOND)
    again = web.page(FIRST)
    assert again.state()["page"]["controller"] is True
    first.close()
    state = again.state_where(lambda state: state["page"]["pages"] == 2)
    assert state["page"]["controller"] is True and web.conductor.operator_attached is True
    assert watcher.state()["page"]["controller"] is False


def test_the_page_registry():
    changes = []
    clock = [0.0]
    pages = PageRegistry(changes.append, now=lambda: clock[0])
    assert not pages.is_controller(None) and pages.count == 0
    pages.promote(idle=True)
    assert changes == []
    assert pages.attach("a") and pages.attach("b") and pages.attach("a")
    assert pages.is_controller("a") and not pages.is_controller("b") and pages.count == 2
    clock[0] = 10.0
    pages.detach("a")
    assert pages.is_controller("a") and changes == [True]
    pages.detach("a")
    assert not pages.is_controller("a") and changes == [True, False]
    pages.promote(idle=False)
    assert not pages.is_controller("b")
    pages.promote(idle=True)
    assert pages.is_controller("b") and changes == [True, False, True]
    pages.detach("unknown")
    pages.detach("b")
    assert pages.count == 0 and changes == [True, False, True, False]
    # a new page takes the free place at once, show or not
    pages.attach("c")
    assert pages.is_controller("c") and changes == [True, False, True, False, True]


def test_a_new_page_takes_a_free_place_although_another_page_watches():
    changes = []
    clock = [0.0]
    pages = PageRegistry(changes.append, now=lambda: clock[0])
    pages.attach("controller")
    pages.attach("watcher")
    clock[0] = 60.0
    pages.detach("controller")
    # a show runs: the page that only watched is not made the controller
    pages.promote(idle=False)
    assert not pages.is_controller("watcher") and changes == [True, False]
    # the operator opens the page again
    pages.attach("opened-again")
    assert pages.is_controller("opened-again") and not pages.is_controller("watcher")
    assert changes == [True, False, True]


def registry(start: float = 100.0) -> tuple[PageRegistry, list[bool], list[float]]:
    """A registry on a clock the test moves, with what it told the conductor about the operator."""
    changes: list[bool] = []
    clock = [start]
    return PageRegistry(changes.append, now=lambda: clock[0]), changes, clock


def test_a_reloaded_page_takes_the_place_of_the_page_it_was():
    """A browser opens the stream of the reloaded page before the console notices that the old one is closed:
    the page comes under a new id while the old one still holds the controller's place, and names the old id."""
    pages, changes, clock = registry()
    pages.attach("old-page")
    pages.attach("other-tab")
    clock[0] = 160.0
    pages.attach("reloaded", previous="old-page")
    assert not pages.is_controller("reloaded") and pages.is_controller("old-page") and pages.count == 3
    clock[0] = 160.25
    pages.detach("old-page")
    # the operator never left: no heartbeat is missed
    assert pages.is_controller("reloaded") and changes == [True]

    # the place is handed on with every reload, not once
    clock[0] = 200.0
    pages.attach("reloaded-again", previous="reloaded")
    clock[0] = 200.9
    pages.detach("reloaded")
    assert pages.is_controller("reloaded-again") and changes == [True]


def test_another_tab_does_not_inherit_the_place_of_the_controlling_page():
    """A tab that was opened in the second before the controlling page closed is not that page: it plays no
    music, and a show must not go on with it as if the operator had never left."""
    pages, changes, clock = registry()
    pages.attach("controller-page")
    clock[0] += 60.0
    pages.attach("second-tab-xx")
    clock[0] += 0.8
    pages.detach("controller-page")
    assert not pages.is_controller("second-tab-xx") and changes == [True, False]
    # as after every close: the page that watches gets the place only when no show is armed or running
    pages.promote(idle=False)
    assert not pages.is_controller("second-tab-xx") and changes == [True, False]
    pages.promote(idle=True)
    assert pages.is_controller("second-tab-xx") and changes == [True, False, True]


def test_the_newest_page_does_not_inherit_when_another_one_names_the_controller():
    pages, changes, clock = registry()
    pages.attach("controller")
    clock[0] += 60.0
    pages.attach("reloaded", previous="controller")
    clock[0] += 0.1
    pages.attach("newest-tab")
    clock[0] += 0.1
    pages.detach("controller")
    assert pages.is_controller("reloaded") and not pages.is_controller("newest-tab") and changes == [True]


def test_a_duplicated_tab_is_a_page_of_its_own_and_inherits_nothing_from_a_page_that_lives_on():
    """A browser copies the stored id into a duplicated tab: the copy names the original, which is still there."""
    pages, changes, clock = registry()
    pages.attach("original")
    clock[0] += 60.0
    pages.attach("copy", previous="original")
    assert pages.count == 2 and pages.is_controller("original") and not pages.is_controller("copy")
    assert changes == [True]
    # the original closes when the copy has been there for as long as a reload may take: no reload
    clock[0] += show_console.RELOAD_WINDOW
    pages.detach("original")
    assert not pages.is_controller("copy") and changes == [True, False]

    # opening a further stream does not renew what a page once named, nor can a page that is in name one later
    pages, changes, clock = registry()
    pages.attach("original")
    pages.attach("copy", previous="original")
    clock[0] += 60.0
    pages.attach("copy", previous="original")
    pages.attach("other-tab")
    clock[0] += 0.1
    pages.attach("other-tab", previous="original")
    clock[0] += 0.1
    pages.detach("original")
    assert not pages.is_controller("copy") and not pages.is_controller("other-tab") and changes == [True, False]


def test_a_page_that_is_gone_inherits_nothing():
    # the page that named the controller left before the controller did
    pages, changes, clock = registry()
    pages.attach("controller")
    clock[0] += 60.0
    pages.attach("reloaded", previous="controller")
    clock[0] += 0.1
    pages.detach("reloaded")
    clock[0] += 0.1
    pages.detach("controller")
    assert pages.count == 0 and not pages.is_controller("reloaded") and changes == [True, False]

    # a controller that named itself leaves a free place like any other
    pages, changes, clock = registry()
    pages.attach("self-named", previous="self-named")
    clock[0] += 0.5
    pages.detach("self-named")
    assert pages.count == 0 and not pages.is_controller("self-named") and changes == [True, False]


def test_naming_a_page_that_does_not_control_gives_nothing():
    pages, changes, clock = registry()
    pages.attach("controller")
    pages.attach("watcher")
    clock[0] += 60.0
    pages.attach("reloaded-watcher", previous="watcher")
    clock[0] += 0.2
    pages.detach("watcher")
    assert pages.is_controller("controller") and changes == [True]
    clock[0] += 0.2
    pages.detach("controller")
    assert not pages.is_controller("reloaded-watcher") and changes == [True, False]


def test_a_reload_that_takes_longer_than_the_window_frees_the_place():
    # the new page is there, but the old one is noticed gone only after the time a reload may take
    pages, changes, clock = registry()
    pages.attach("old-page")
    clock[0] += 60.0
    pages.attach("slow-reload", previous="old-page")
    clock[0] += show_console.RELOAD_WINDOW
    pages.detach("old-page")
    assert not pages.is_controller("slow-reload") and changes == [True, False]
    pages.promote(idle=False)
    assert not pages.is_controller("slow-reload")

    # the old page is gone before the new one comes: the place was freed as by any close, and the page that
    # opens its stream then takes it as any page does
    pages, changes, clock = registry()
    pages.attach("old-page")
    clock[0] += 60.0
    pages.detach("old-page")
    assert changes == [True, False]
    clock[0] += 5.0
    pages.attach("late-reload", previous="old-page")
    assert pages.is_controller("late-reload") and changes == [True, False, True]


def test_of_two_pages_that_name_the_controller_the_one_that_came_last_takes_its_place():
    pages, changes, clock = registry()
    pages.attach("controller")
    clock[0] += 60.0
    pages.attach("copy", previous="controller")
    clock[0] += 0.5
    pages.attach("reloaded", previous="controller")
    clock[0] += 0.1
    pages.detach("controller")
    assert pages.is_controller("reloaded") and not pages.is_controller("copy") and changes == [True]


def test_at_most_three_pages_are_let_in():
    pages = PageRegistry(lambda attached: None)
    assert pages.limit == show_console.PAGE_LIMIT == 3
    assert all(pages.attach(page) for page in ("a", "b", "c"))
    assert not pages.has_room("d") and not pages.attach("d") and pages.count == 3
    # nor is there room for a page because it names one that is in: a duplicated tab is a fourth page
    assert not pages.attach("e", previous="a") and pages.count == 3
    # a second stream of a page that is in already is no further page
    assert pages.has_room("a") and pages.attach("a")
    pages.detach("a")
    pages.detach("b")
    assert pages.has_room("d") and pages.attach("d") and pages.count == 3
    # a refused page left nothing behind
    pages.detach("d")
    pages.detach("d")
    assert pages.count == 2 and pages.is_controller("a")


# ---------------------------------------------------------------------- the controlling page's signs of life

LIMIT = show_console.PAGE_SILENCE_LIMIT
PERIOD = show_console.PAGE_CHECK_PERIOD


def looks(pages: PageRegistry, clock: list[float], seconds: float, alive: tuple[str, ...] = ()) -> list[str | None]:
    """Let ``seconds`` pass on the registry's clock as the console's thread does: a look at the silence every
    period, which is also when the pages ``alive`` give their sign. Returns what each look found."""
    found = []
    for _ in range(round(seconds / PERIOD)):
        clock[0] += PERIOD
        for page in alive:
            pages.alive(page)
        found.append(pages.check())
    return found


def test_the_times_of_the_signs_of_life():
    """A page sends a sign every half second: six in a row may be lost before the page counts as closed, and a
    console that looks four times a second finds the silence within a quarter of a second."""
    assert (LIMIT, PERIOD, show_console.PAGE_LONGEST_STEP) == (3.0, 0.25, 0.5)
    assert PageRegistry(lambda attached: None).silence_limit == LIMIT


def test_a_controlling_page_that_gives_no_sign_of_life_counts_as_closed():
    """A browser keeps the stream of a page open whose own thread stands still. The console must not take that
    page for an operator: after the limit without a sign its place is free and the conductor is told, exactly
    as when its stream closes."""
    pages, changes, clock = registry()
    pages.attach("frozen")
    # up to the limit nothing happens: the page that has just come has the whole limit for its first sign
    assert looks(pages, clock, LIMIT) == [None] * 12
    assert pages.is_controller("frozen") and changes == [True]
    assert pages.check() is None
    # one look later the limit is passed
    assert looks(pages, clock, PERIOD) == ["frozen"]
    assert not pages.is_controller("frozen") and changes == [True, False]
    # its stream is still open: it holds its place among the pages, and it is not dropped a second time
    assert pages.count == 1 and pages.is_silenced("frozen")
    assert looks(pages, clock, 2 * LIMIT) == [None] * 24 and changes == [True, False]


def test_a_controlling_page_that_gives_its_signs_keeps_the_place():
    pages, changes, clock = registry()
    pages.attach("living")
    assert looks(pages, clock, 20 * LIMIT, alive=("living",)) == [None] * 240
    assert pages.is_controller("living") and changes == [True] and not pages.is_silenced("living")
    # signs that come as rarely as the limit allows: the limit itself is not a silence
    for _ in range(5):
        assert looks(pages, clock, LIMIT) == [None] * 12
        assert pages.alive("living") is False
    assert pages.is_controller("living")
    # and from the last sign on the whole limit counts again
    assert looks(pages, clock, LIMIT + PERIOD)[-2:] == [None, "living"]


def test_the_silence_is_counted_from_the_sign_and_not_from_the_look_before_it():
    changes: list[bool] = []
    clock = [100.0]
    pages = PageRegistry(changes.append, now=lambda: clock[0], silence_limit=1.1)
    pages.attach("page")
    assert looks(pages, clock, PERIOD) == [None]
    # a sign shortly before the next look: the time before the sign is no silence
    clock[0] += 0.2
    pages.alive("page")
    clock[0] += 0.05
    assert pages.check() is None
    assert looks(pages, clock, 1.0) == [None] * 4 and looks(pages, clock, PERIOD) == ["page"]


def test_a_page_that_watches_gives_no_sign_and_is_never_dropped_for_it():
    pages, changes, clock = registry()
    for page in ("controller", "watcher", "another"):
        pages.attach(page)
    assert looks(pages, clock, 20 * LIMIT, alive=("controller",)) == [None] * 240
    assert pages.count == 3 and pages.is_controller("controller") and changes == [True]
    assert not pages.is_silenced("watcher") and not pages.is_silenced("another")
    # the sign of a page that does not control is no sign of the one that does
    assert looks(pages, clock, LIMIT + PERIOD, alive=("watcher", "another", "nobody"))[-1] == "controller"
    assert changes == [True, False]


def test_a_reloaded_page_is_not_dropped_for_the_silence_of_the_page_it_was():
    """The reload of the controlling page: the old page stops giving signs when the browser unloads it, and the
    new one gives its first when it has heard that it controls. Neither may cost the other the place."""
    pages, changes, clock = registry()
    pages.attach("old-page")
    # the old page was silent for nearly the limit when its stream closed (a slow unload)
    assert looks(pages, clock, LIMIT - PERIOD) == [None] * 11
    pages.attach("reloaded", previous="old-page")
    # the new page's signs are not the old page's: they neither keep it nor cost it anything
    assert pages.alive("reloaded") is False
    clock[0] += PERIOD
    pages.detach("old-page")
    assert pages.is_controller("reloaded") and changes == [True]
    # the new page has the whole limit from the moment it took the place, not what the old one left of it
    assert looks(pages, clock, LIMIT) == [None] * 12
    assert pages.is_controller("reloaded")
    assert looks(pages, clock, LIMIT, alive=("reloaded",)) == [None] * 12
    assert pages.is_controller("reloaded") and changes == [True]


def test_a_silent_controller_hands_its_place_on_as_one_that_closed_does():
    """The same rule as for a closed stream: the page that named the silent one and came within the reload
    window is that page, loaded again; a page that came earlier, or names nothing, inherits nothing."""
    pages, changes, clock = registry()
    pages.attach("old-page")
    pages.attach("other-tab")
    assert looks(pages, clock, LIMIT - 2 * PERIOD) == [None] * 10
    pages.attach("reloaded", previous="old-page")
    # the old page's stream never closes (the browser froze in the middle of the reload)
    assert looks(pages, clock, 3 * PERIOD) == [None, None, "old-page"]
    assert pages.is_controller("reloaded") and changes == [True]

    # the same, with the new page there for longer than the reload window: a copy of the tab, not a reload
    pages, changes, clock = registry()
    pages.attach("old-page")
    assert looks(pages, clock, LIMIT - show_console.RELOAD_WINDOW - PERIOD) == [None] * 7
    pages.attach("copy", previous="old-page")
    assert looks(pages, clock, show_console.RELOAD_WINDOW + 2 * PERIOD)[-1] == "old-page"
    assert not pages.is_controller("copy") and changes == [True, False]


def test_of_three_pages_the_silent_ones_are_passed_over_when_the_place_is_given():
    """The controlling page froze, two others watch. While a show is on the place stays free; without a show
    it goes to the page that watches the longest and is not known to stand still."""
    pages, changes, clock = registry()
    for page in ("first", "second", "third"):
        pages.attach(page)
    assert looks(pages, clock, LIMIT + PERIOD)[-1] == "first"
    pages.promote(idle=False)
    assert not any(pages.is_controller(page) for page in ("first", "second", "third")) and changes == [True, False]
    # not the first page again, although it is the one that has been there the longest
    pages.promote(idle=True)
    assert pages.is_controller("second") and changes == [True, False, True]
    # the second page stands still too (the whole browser froze): it has its limit, then the third is tried
    assert looks(pages, clock, LIMIT + PERIOD)[-1] == "second"
    pages.promote(idle=True)
    assert pages.is_controller("third") and changes == [True, False, True, False, True]
    assert looks(pages, clock, LIMIT + PERIOD)[-1] == "third"
    # all three stand still: nobody is given the place, and no heartbeat is switched on for a moment each time
    for _ in range(3):
        pages.promote(idle=True)
        assert looks(pages, clock, LIMIT + PERIOD) == [None] * 13
    assert changes == [True, False, True, False, True, False] and pages.count == 3
    # the first page lives again and says so
    assert pages.alive("first") is True and pages.alive("first") is False
    pages.promote(idle=True)
    assert pages.is_controller("first")


def test_a_page_that_comes_back_after_its_silence_watches_until_the_place_can_be_given():
    """The frozen page wakes up while the show it controlled is still on: it finds itself a watcher and the
    place free, as a page does after any loss. A sign of life makes it a page like the others again; the place
    comes back to it by itself only when no show is armed or running."""
    pages, changes, clock = registry()
    pages.attach("page")
    assert looks(pages, clock, LIMIT + PERIOD)[-1] == "page"
    # a second stream of the silent page is no sign of life (a browser opens streams without the page's thread)
    assert pages.attach("page") and not pages.is_controller("page")
    pages.detach("page")
    pages.promote(idle=True)
    assert not pages.is_controller("page") and pages.is_silenced("page") and changes == [True, False]

    # its sign: the page is told once that it had been taken for closed
    assert pages.alive("page") is True
    assert not pages.is_silenced("page") and pages.alive("page") is False
    pages.promote(idle=False)
    assert not pages.is_controller("page") and changes == [True, False]
    pages.promote(idle=True)
    assert pages.is_controller("page") and changes == [True, False, True]
    # and it is held to its signs again, with the whole limit
    assert looks(pages, clock, LIMIT) == [None] * 12
    assert looks(pages, clock, LIMIT, alive=("page",)) == [None] * 12 and pages.is_controller("page")


def test_a_silent_page_that_is_loaded_again_takes_the_free_place():
    pages, changes, clock = registry()
    pages.attach("frozen")
    assert looks(pages, clock, LIMIT + PERIOD)[-1] == "frozen"
    # the operator loads the page again during the show: a new page, which takes the free place as always
    clock[0] += 30.0
    pages.attach("loaded-again", previous="frozen")
    assert pages.is_controller("loaded-again") and changes == [True, False, True]
    pages.detach("frozen")
    assert pages.is_controller("loaded-again") and pages.count == 1
    # a page that left takes nothing of its silence along when it comes again under its id
    assert looks(pages, clock, LIMIT + PERIOD)[-1] == "loaded-again"
    pages.detach("loaded-again")
    assert not pages.is_silenced("loaded-again")
    pages.attach("loaded-again")
    assert pages.is_controller("loaded-again")


def test_a_console_that_stood_still_itself_does_not_find_a_living_page_silent():
    """The silence is counted in the time the console was awake. A console that was suspended, or got no CPU,
    could take no sign in that time: when it goes on, the page's next sign is still on its way."""
    pages, changes, clock = registry()
    pages.attach("living")
    assert looks(pages, clock, 2.0, alive=("living",)) == [None] * 8
    for _ in range(20):
        # the console stands still for ten seconds; its first look afterwards comes before the page's sign
        clock[0] += 10.0
        assert pages.check() is None
        assert looks(pages, clock, 1.0, alive=("living",)) == [None] * 4
    assert pages.is_controller("living") and changes == [True]

    # a look counts no more than two periods, however late it comes: a page that really is silent is still
    # found, by the looks the console did take
    silent = []
    for _ in range(7):
        clock[0] += 10.0
        silent.append(pages.check())
    assert silent == [None] * 6 + ["living"] and changes == [True, False]

    # and a clock that jumps back counts as no time at all
    pages, changes, clock = registry()
    pages.attach("living")
    clock[0] -= 50.0
    assert pages.check() is None
    assert looks(pages, clock, LIMIT) == [None] * 12 and looks(pages, clock, PERIOD) == ["living"]


def test_a_fourth_page_gets_an_error_instead_of_a_stream(site):
    """A browser has six connections for the console and every page holds one: with a fourth page, and a fifth
    and a sixth, none would be left for STOP ALL."""
    web = site()
    pages = [web.page(f"page-number-{index}") for index in range(3)]
    for page in pages:
        assert page.status == 200
    state = pages[0].state_where(lambda state: state["page"]["pages"] == 3)
    assert state["page"]["limit"] == 3
    banners = {banner["kind"]: banner for banner in state["show"]["banners"]}
    assert "3 pages of this show are open" in banners["many_pages"]["text"]

    status, answer, headers = web.request("GET", f"/api/events?token={web.console.token}&client=page-number-3")
    assert status == 429 and headers["content-type"].startswith("application/json")
    assert answer["code"] == "too_many_pages" and answer["pages"] == 3 and answer["limit"] == 3
    assert "3 pages of this show are open already" in answer["error"]
    assert web.console.pages.count == 3
    # what the page's EventSource cannot read, it can ask for
    status, answer, _ = web.request("GET", "/api/pages?client=page-number-3")
    assert (status, answer) == (200, {"pages": 3, "limit": 3, "room": False})
    assert web.request("GET", "/api/pages?client=page-number-1")[1]["room"] is True
    assert web.request("GET", "/api/pages", token=None)[0] == 401
    # the refused page can still stop the robots, and the page that is in may open its stream again
    assert web.post("/api/stop", client="page-number-3")[0] == 200
    again = web.page("page-number-1")
    assert again.status == 200 and again.state()["page"]["pages"] == 3

    # a place becomes free: the page that asks again is let in, and the warning goes with the third page
    pages[2].close()
    wait_until(lambda: web.console.pages.count == 2)
    # the stream may still hold a state from before the third page went
    state = pages[0].state_where(lambda state: state["page"]["pages"] == 2)
    assert "many_pages" not in {banner["kind"] for banner in state["show"]["banners"]}
    assert web.request("GET", "/api/pages?client=page-number-3")[1] == {"pages": 2, "limit": 3, "room": True}
    late = web.page("page-number-3")
    assert late.status == 200 and late.state()["page"]["controller"] is False


def test_a_reload_of_the_controlling_page_keeps_an_armed_show(site):
    web = site({"solo": {}})
    conductor, agent = web.conductor, web.show.agents["solo"]
    first = web.page(FIRST)
    first.state()
    assert web.post("/api/prepare", {"robot": "solo", "confirmed": True})[0] == 200
    assert web.post("/api/arm")[0] == 200

    # the reloaded page comes under a new id and names the old one, whose stream closes a moment later
    reloaded = web.page(SECOND, previous=FIRST)
    assert reloaded.state()["page"]["controller"] is False
    first.close()
    state = reloaded.state_where(lambda state: state["page"]["controller"])
    assert state["page"]["pages"] == 1 and state["operator"] == {"attached": True}
    # the operator never counted as gone: the show is still armed, and the heartbeats were never switched off
    conductor.tick()
    assert conductor.show_state() == protocol.CONDUCTOR_ARMED and agent.state == "ARMED"
    assert not any("operator detached" in event["text"] for event in conductor.state()["log"])
    assert web.post("/api/disarm", client=SECOND)[0] == 200


def test_a_page_that_names_no_page_inherits_no_armed_show(site):
    """The second page of a browser, opened right before the controlling one closes: the operator is gone, and
    the armed show ends as it does whenever its page closes."""
    web = site({"solo": {}})
    conductor, agent = web.conductor, web.show.agents["solo"]
    first = web.page(FIRST)
    first.state()
    assert web.post("/api/prepare", {"robot": "solo", "confirmed": True})[0] == 200
    assert web.post("/api/arm")[0] == 200
    # the id of no page, a part of the controller's id, and what is no id at all: none names the controller.
    # The last page names nothing, and comes right before the controlling page closes.
    named = (SECOND, FIRST[:-1], "x" * 65, f"{FIRST}%00", f"{FIRST}%20", None)
    for index, previous in enumerate(named):
        other = web.page(f"other-page-{index:04d}", previous=previous)
        assert other.status == 200 and other.state()["page"]["controller"] is False
        if previous is not None:
            other.close()
            wait_until(lambda: web.console.pages.count == 1)
    first.close()
    wait_until(lambda: conductor.operator_attached is False)
    assert web.console.pages.count == 1 and not web.console.pages.is_controller(f"other-page-{len(named) - 1:04d}")
    conductor.tick()
    assert conductor.show_state() == protocol.CONDUCTOR_READY
    assert any("operator detached" in event["text"] for event in conductor.state()["log"])
    wait_until(lambda: protocol.PATH_DISARM in paths(agent))


def test_a_page_that_loses_the_last_place_after_its_stream_began_is_told_so(site):
    """Two requests for the last place can both be let in before either stream has taken it. The one that comes
    second has its answer begun as a stream by then: it gets the refusal as an event, not a stream that just
    ends, which a browser would open again at its own pace without a word for the operator."""
    web = site()
    pages = [web.page(f"page-number-{index}") for index in range(3)]
    pages[0].state_where(lambda state: state["page"]["pages"] == 3)
    registry = web.console.pages
    registry.has_room = lambda client: True  # the answer the request got while the place was still free
    late = web.page("page-number-3")
    assert late.status == 200 and late.headers["content-type"].startswith("text/event-stream")
    event, answer = late.next_event()
    assert event == "refused" == show_console.EVENT_REFUSED
    assert answer["code"] == "too_many_pages" and answer["pages"] == 3 and answer["limit"] == 3
    # the stream ends with that, and the page holds no place
    assert late.response.fp.read() == b""
    del registry.has_room
    assert registry.count == 3 and not registry.has_room("page-number-3")
    assert pages[0].state()["page"]["controller"] is True


def detached(conductor: ShowConductor) -> list[str]:
    return [event["text"] for event in conductor.state()["log"] if "operator detached" in event["text"]]


def test_a_page_that_stands_still_is_taken_for_closed_although_its_stream_is_open(site):
    """The frozen page as the console sees it: the browser reads the stream, and nothing else comes. After the
    limit the operator is gone for the conductor, the console says why, and the page is told when it is back."""
    web = site({"solo": {}})
    conductor = web.conductor
    began = time.monotonic()
    page = web.page(FIRST)
    assert page.state()["page"]["controller"] is True and conductor.operator_attached is True
    assert web.post("/api/prepare", {"robot": "solo", "confirmed": True})[0] == 200
    assert web.post("/api/arm")[0] == 200

    wait_until(lambda: conductor.operator_attached is False, timeout=LIMIT + 5.0)
    waited = time.monotonic() - began
    # not before the limit; the look that finds it comes within a period, on a PC that is not busy
    assert LIMIT < waited < LIMIT + 3.0, waited
    assert detached(conductor) == ["operator detached: heartbeats off"]
    assert web.log == [
        f"the controlling page ({FIRST}) gave no sign of life for {LIMIT:g} s (a browser that stands still, or one"
        " that slowed the timers of a hidden tab): it counts as closed, and the robots get no heartbeat"
    ]
    # the stream is open as before, and says what the page is now
    state = page.state_where(lambda state: state["page"]["silenced"])
    assert state["page"]["controller"] is False and state["page"]["pages"] == 1
    assert state["operator"] == {"attached": False}
    # as for a closed page: the page's commands are refused, its stop is not
    status, answer = web.post("/api/go")
    assert status == 403 and "Another page controls" in answer["error"]
    # the armed show ends as it does whenever its page is gone, and the place is not given back to a page
    # that stands still
    conductor.tick()
    assert conductor.show_state() == protocol.CONDUCTOR_READY
    for _ in range(4):
        assert page.state()["page"]["controller"] is False
    assert conductor.operator_attached is False

    # the page moves again: its sign is answered with what happened, once, and the place comes back to it
    # because no show is armed or running
    assert web.post("/api/alive") == (200, {"ok": True, "silenced": True})
    assert web.post("/api/alive") == (200, {"ok": True, "silenced": False})
    state = page.state_where(lambda state: state["page"]["controller"])
    assert state["page"]["silenced"] is False and conductor.operator_attached is True
    assert web.post("/api/stop")[0] == 200


def test_signs_of_life_keep_the_controlling_page_and_a_watcher_needs_none(site):
    web = site({"solo": {}})
    conductor = web.conductor
    first, second = web.page(FIRST), web.page(SECOND)
    assert first.state()["page"]["controller"] is True
    second.state_where(lambda state: state["page"]["pages"] == 2)
    # who may give a sign: a page with the token; the sign of a page that does not control changes nothing
    assert web.request("POST", "/api/alive", client=FIRST, token=None)[0] == 401
    assert web.request("POST", "/api/alive", client=FIRST, token="wrong")[0] == 401
    assert web.request("GET", "/api/alive", client=FIRST)[0] == 405
    assert web.post("/api/alive", client=None) == (200, {"ok": True, "silenced": False})
    # whatever the request carries: nothing of its body is read
    assert web.post("/api/alive", b"no json")[0] == 200

    until = time.monotonic() + 1.5 * LIMIT
    while time.monotonic() < until:
        assert web.post("/api/alive") == (200, {"ok": True, "silenced": False})
        # the watcher's signs, and those of a page the console does not know, are not the controller's
        assert web.post("/api/alive", client="page-nobody-0003") == (200, {"ok": True, "silenced": False})
        time.sleep(0.4)
    assert conductor.operator_attached is True and detached(conductor) == [] and web.log == []
    assert web.console.pages.is_controller(FIRST) and web.console.pages.count == 2
    assert second.state_where(lambda state: True)["page"]["silenced"] is False

    # the watcher's signs do not stand for the controller's
    until = time.monotonic() + LIMIT + 5.0
    while web.console.pages.is_controller(FIRST) and time.monotonic() < until:
        web.post("/api/alive", client=SECOND)
        time.sleep(0.2)
    assert not web.console.pages.is_controller(FIRST) and web.console.pages.count == 2
    assert detached(conductor) == ["operator detached: heartbeats off"] and len(web.log) == 1
    # no show is armed: the place goes to the page that is not known to stand still
    state = second.state_where(lambda state: state["page"]["controller"])
    assert state["page"]["silenced"] is False and web.console.pages.is_silenced(FIRST)


def test_the_watch_over_the_pages_is_a_thread_of_the_console_s_start(site):
    """The thread that looks at the silence is made when the console starts and ends with it; nothing is started
    when a page comes, goes or falls silent."""

    def watchers() -> list[threading.Thread]:
        return [thread for thread in threading.enumerate() if thread.name == "show-page-liveness"]

    others = watchers()
    web = site({"solo": {}})
    (watcher,) = [thread for thread in watchers() if thread not in others]
    assert watcher.daemon and watcher.is_alive()
    page = web.page(FIRST)
    page.state()
    wait_until(lambda: web.conductor.operator_attached is False, timeout=LIMIT + 5.0)
    assert [thread for thread in watchers() if thread not in others] == [watcher] and watcher.is_alive()
    web.console.close()
    watcher.join(3.0)
    assert not watcher.is_alive()


def test_a_console_whose_page_cannot_be_served_leaves_no_watch_behind(site, monkeypatch):
    """The watch is started first. When the thread that serves the page cannot be started after it, the start
    fails as a whole: the watch ends although nobody closes the console, and closing it then is no error."""
    web = site({"solo": {}})
    console = ShowConsole(web.conductor, port=0)
    start = threading.Thread.start

    def start_or_fail(thread):
        if thread.name.startswith("show-http-"):
            raise RuntimeError("can't start new thread")
        return start(thread)

    monkeypatch.setattr(threading.Thread, "start", start_or_fail)
    with pytest.raises(RuntimeError, match="can't start new thread"):
        console.start()
    monkeypatch.undo()
    console._watch.join(3.0)
    assert not console._watch.is_alive()
    console.close()
    with socket.socket() as probe:
        probe.bind((HOST, console.port))


def test_stop_all_stops_whatever_the_request_carries(site):
    web = site({"solo": {"prepare_time": 30.0}})
    agent = web.show.agents["solo"]
    # a Prepare needs an operator whose heartbeats keep it going; the stop below needs nobody
    web.show.conductor.set_operator_attached(True)
    for body in (
        b"not json",
        b"[1, 2]",
        b'"stop"',
        b"\xff\xfe",
        b'{"reason": 5}',
        b'{"reason": "' + b"x" * 5000 + b'"}',
    ):
        web.show.conductor.prepare("solo", confirmed=True)
        assert agent.state == "PREPARING"
        status, answer = web.post("/api/stop", body, client=None)
        assert (status, answer) == (200, {"ok": True, "robots": {"solo": "stopped"}}), body
        assert agent.state == "DONE", body
    assert len(web.conductor.state()["show"]["stop"]["text"]) == 200


def test_the_sync_table_shows_when_the_first_command_left(site):
    web = site({"solo": {"dance_time": 1.0}}, audio={"file": "song.wav", "song_time": 0.0})
    page = web.page()
    page.state()
    assert web.post("/api/prepare", {"robot": "solo", "confirmed": True})[0] == 200
    assert web.post("/api/arm")[0] == 200 and web.post("/api/go")[0] == 200
    show_id = web.conductor.state()["show"]["id"]
    scheduled = {"show_id": show_id, "when": 1.0, "carried_s": 0.0, "output_latency": 0.021, "base_latency": 0.005}
    assert web.post("/api/audio_scheduled", scheduled)[0] == 200
    web.show.run(12.0)
    state = page.state_where(lambda state: state["sync"] is not None and state["sync"]["complete"])
    row = state["sync"]["robots"]["solo"]
    assert row["outcome"] == "completed"
    assert (row["step0_delay_s"], row["first_command_delay_s"]) == (0.0002, 0.0011)
    assert row["max_slip_s"] == pytest.approx(0.0004)
    # what the page reported of its own timestamps: carried about nothing while the device delays the sound
    assert state["sync"]["audio"]["carried_s"] == 0.0 and state["sync"]["audio"]["output_latency_s"] == 0.021
    log = json.loads(Path(state["show"]["log"]).read_text())
    assert log["audio"]["scheduled"]["base_latency"] == 0.005


# ---------------------------------------------------------------------- the API of a show


def test_a_show_through_the_api(site, tmp_path):
    web = site(
        {"left": {"dance_time": 2.0, "clock_offset": 50.0}, "right": {"dance_time": 2.0, "model_version": "v1.3"}},
        audio={"file": "song.wav", "song_time": 0.5},
    )
    left, right = web.show.agents["left"], web.show.agents["right"]
    page = web.page()
    page.state()

    status, answer, _ = web.request("GET", "/api/time")
    assert status == 200 and answer == {"t_receive": web.show.clock.now(), "t_send": web.show.clock.now()}

    assert web.post("/api/check", {"robot": "left"}) == (200, {"ok": True})
    assert left.received(protocol.PATH_CHECK) != []
    status, answer = web.post("/api/check", {"robot": "nobody"})
    assert status == 404 and answer == {"error": "The show has no robot 'nobody'."}
    status, answer = web.post("/api/check", {})
    assert status == 400 and "robot" in answer["error"]
    status, answer = web.post("/api/check", b"not json")
    assert status == 400

    status, answer = web.post("/api/prepare", {"robot": "left"})
    assert status == 409 and "needs the operator's confirmation" in answer["error"]
    status, answer = web.post("/api/prepare", {"robot": "left", "confirmed": "yes"})
    assert status == 409 and left.received(protocol.PATH_PREPARE) == []
    status, answer = web.post("/api/arm")
    assert status == 409 and "left is IDLE, not prepared" in answer["error"]
    for name in ("left", "right"):
        assert web.post("/api/prepare", {"robot": name, "confirmed": True}) == (200, {"ok": True})
    assert web.post("/api/cancel", {"robot": "right"}) == (200, {"ok": True})
    assert right.last_result["outcome"] == "declined"
    assert web.post("/api/prepare", {"robot": "right", "confirmed": True})[0] == 200

    status, answer = web.post("/api/venue", {"output_trim": 0.08, "late_bias": 0.01, "calibrated": True})
    assert status == 200 and answer["venue"]["output_trim"] == 0.08 and answer["venue"]["calibrated"]
    assert load_venue(tmp_path / "expo.venue.json").output_trim == 0.08
    status, answer = web.post("/api/venue", {"output_trim": 80})
    assert status == 409 and "output_trim" in answer["error"]

    status, answer = web.post("/api/go")
    assert status == 409 and "GO needs an armed show" in answer["error"]
    assert web.post("/api/arm") == (200, {"ok": True})
    assert web.post("/api/disarm") == (200, {"ok": True})
    assert web.post("/api/arm") == (200, {"ok": True})

    status, answer = web.post("/api/go")
    assert status == 200 and answer["ok"] is True
    t0 = answer["t0"]
    assert t0 == pytest.approx(web.show.clock.now() + 10.0)
    state = page.state_where(lambda state: state["show"]["state"] == protocol.CONDUCTOR_COUNTDOWN)
    assert state["show"]["t0"] == t0 and state["show"]["show_time"] == pytest.approx(-10.0)
    show_id = state["show"]["id"]
    assert state["audio"]["target"] == pytest.approx(t0 + 0.01 - 0.08)
    assert state["audio"]["song_position"] == 0.5 and state["audio"]["scheduled"] is False
    assert left.to_console(left.received(protocol.PATH_GO)[0].body["time"]) == pytest.approx(t0)

    status, answer = web.post("/api/audio_scheduled", {"show_id": "another"})
    assert status == 409
    status, answer = web.post(
        "/api/audio_scheduled", {"show_id": show_id, "when": 3.25, "scheduled_console_time": t0 - 0.07}
    )
    assert (status, answer) == (200, {"ok": True})
    assert page.state_where(lambda state: state["audio"]["scheduled"])["audio"]["stop"] is False
    entry = {"kind": "timestamp", "context_time": 1.0, "performance_time": 1000.0}
    assert web.post("/api/audio_log", {"entries": [entry, entry]}) == (200, {"ok": True, "entries": 2})
    assert web.post("/api/audio_log", {"entries": "many"})[0] == 400
    assert web.post("/api/audio_log", {"entries": [entry] * 501})[0] == 400

    status, answer = web.post("/api/stop")
    assert status == 200 and answer == {"ok": True, "robots": {"left": "stopped", "right": "stopped"}}
    state = page.state_where(lambda state: state["show"]["state"] == protocol.CONDUCTOR_FINISHED)
    assert state["audio"]["stop"] is True and state["show"]["stop"]["cause"] == protocol.STOP_OPERATOR
    assert left.state == "DONE" and right.state == "DONE"
    web.show.run(0.5)
    log = json.loads(Path(web.conductor.state()["show"]["log"]).read_text())
    assert log["audio"]["scheduled"]["when"] == 3.25 and len(log["audio"]["log"]) == 2


# ---------------------------------------------------------------------- text mode


def test_the_typed_commands_of_the_text_mode(tmp_path):
    show = FakeStage(tmp_path, {"left": {}, "right": {"model_version": "v1.3"}}, attach=False)
    left, right = show.agents["left"], show.agents["right"]
    out: list[str] = []
    attached_during = []

    def lines():
        attached_during.append(show.conductor.operator_attached)
        yield from [
            "help",
            "",
            "status",
            "check left",
            "check",
            "check nobody",
            "prepare left",
            "no",
            "prepare left",
            "yes",
            "arm",
            "PREPARE right",
            "  yes  ",
            "arm",
            "disarm",
            "arm",
            "status",
            "go",
            "quit",
            "status",
            "stop",
            "dance",
            "cancel left",
            "quit",
            "never read",
        ]

    try:
        assert run_text_console(show.conductor, lines(), out.append) == 0
        text = "\n".join(out)
        assert attached_during == [True] and show.conductor.operator_attached is False
        assert "commands:" in text and "prepare <robot>" in text
        assert "show expo: SETUP" in text and "show expo: ARMED" in text
        assert any(line.split()[:3] == ["left", left.address, "IDLE"] for line in out)
        assert "refused: Name one robot of ['left', 'right']." in text
        assert "refused: The show has no robot 'nobody'" in text
        assert "left was not prepared" in text
        assert "refused: The show is not ready: right is IDLE, not prepared." in text
        assert "refused: A show is counting down or running: type stop first." in text
        assert "stop left: stopped" in text and "stop right: stopped" in text
        assert "unknown command 'dance'; type help" in text
        assert "refused: left: " in text
        assert "never read" not in text
        # the typed yes is what prepares a robot, and only the line right after the command counts
        assert len(left.received(protocol.PATH_PREPARE)) == 1 and len(right.received(protocol.PATH_PREPARE)) == 1
        assert len(left.received(protocol.PATH_CHECK)) == 1
        assert len(left.received(protocol.PATH_ARM)) == 2 and len(left.received(protocol.PATH_DISARM)) == 1
        # one stop attempt: a request on a new connection and one on the session's
        assert len(left.received(protocol.PATH_GO)) == 1 and 1 <= len(left.received(protocol.PATH_STOP)) <= 2
        countdown = next(line for line in out if line.startswith("show expo: COUNTDOWN"))
        assert "T-10.0 s" in countdown
        assert any("GO: the show starts in 10 s" in line for line in out)
    finally:
        show.close()


def test_the_end_of_the_input_during_a_show_stops_every_robot(tmp_path):
    show = FakeStage(tmp_path, {"solo": {}}, attach=False)
    out: list[str] = []
    try:
        assert run_text_console(show.conductor, ["prepare solo", "yes", "arm", "go"], out.append) == 0
        assert "the input ended during a show: stopping every robot" in out
        stops = show.agents["solo"].received(protocol.PATH_STOP)
        assert stops and {stop.body["reason"] for stop in stops} == {show_console.STOP_CONSOLE_EXIT}
        assert show.agents["solo"].state == "DONE"
    finally:
        show.close()


def test_the_end_of_the_input_takes_an_arm_back_and_leaves_prepared_robots(tmp_path):
    show = FakeStage(tmp_path, {"solo": {}}, attach=False)
    try:
        run_text_console(show.conductor, ["prepare solo", "yes", "arm"], lambda line: None)
        assert show.agents["solo"].state == "READY"
        assert show.agents["solo"].received(protocol.PATH_STOP) == []
    finally:
        show.close()


def test_a_show_in_the_text_mode_in_real_time(tmp_path):
    timing = ConductorTiming(heartbeat_period=0.05, status_period=0.05, tick_period=0.02, results_timeout=2.0)
    agent = FakeAgent(KEY, "solo", clock_offset=77.0, go_window=(0.1, 20.0), dance_time=0.3).start()
    raw = {"schema_version": 1, "name": "typed", "robots": [{"name": "solo", "agent": agent.address}]}
    preset = dataclasses.replace(parse_show_preset(raw, tmp_path / "typed.json"), lead_time=0.5)
    conductor = ShowConductor(preset, connect_agents(preset, KEY, timing), log_root=tmp_path / "log", timing=timing)
    conductor.start()
    out: list[str] = []
    try:
        wait_until(lambda: conductor.state()["robots"][0]["online"])
        lines = ["prepare solo", "yes", "arm", "go", "wait 0.2", "wait", "status", "quit"]
        assert run_text_console(conductor, lines, out.append, live=True) == 0
        text = "\n".join(out)
        assert "the show still runs" in text
        assert "the show is over (completed)" in text
        assert "show typed: FINISHED  last show: completed" in text
        assert agent.last_result["outcome"] == "completed" and agent.received(protocol.PATH_STOP) == []
    finally:
        conductor.close()
        agent.close()


def test_status_lines_show_problems_banners_and_questions(tmp_path):
    show = FakeStage(
        tmp_path,
        {"left": {"enable_motion": False}, "right": {"expect": {"model_version": "v1.3"}}},
        audio={"file": "song.wav", "song_time": 0.0},
    )
    try:
        show.conductor.prepare("left", confirmed=True)
        show.agents["right"].close()
        show.run(3.0)
        text = "\n".join(status_lines(show.state()))
        assert "left " in text and "READY" in text and "v1.2 dry-run x1.0" in text
        assert "? Start the dance?" in text
        assert "right " in text and "no answer" in text and "! no answer from its agent" in text
        assert "* Dry-run agents (the robot will not move): left." in text
        assert "* The sound delay of this venue is not calibrated." in text
    finally:
        show.close()


def test_status_lines_show_why_a_check_failed():
    """A check that fails before it has a run leaves a message and no outcome."""
    robot = {
        "name": "solo",
        "agent": "127.0.0.1:1",
        "state": "IDLE",
        "online": True,
        "clock": None,
        "problems": [],
        "status": {"config": {}},
        "result": {"kind": "check", "message": "error: Could not connect to the robot at 192.168.30.1:50051."},
    }
    show = {"name": "odd", "state": "SETUP", "show_time": None, "outcome": None, "problems": [], "banners": []}

    def last(result) -> str:
        lines = status_lines({"show": {**show, "log": None}, "robots": [{**robot, "result": result}]})
        return lines[1].partition("last: ")[2]

    assert last(robot["result"]) == "failed (error: Could not connect to the robot at 192.168.30.1:50051.)"
    assert last({"outcome": "stopped", "reason": "[tracking] left its reference", "message": "x"}) == (
        "stopped ([tracking] left its reference)"
    )
    assert last({"outcome": "interrupted", "reason": "", "message": "killed after 12 s"}) == (
        "interrupted (killed after 12 s)"
    )
    assert last({"outcome": "completed", "reason": ""}) == "completed"
    assert last({}) == "failed"


def test_the_lines_of_the_text_mode_do_not_run_into_each_other(tmp_path):
    """The log thread and the command thread both print; a line and its end are two writes."""
    show = FakeStage(tmp_path, {"left": {}, "right": {}}, attach=False)
    conductor = show.conductor
    inside: list[str] = []
    mixed: list[tuple[str, str]] = []
    out: list[str] = []

    def write(text: str) -> None:
        # as print does it: the text, then the line end
        inside.append(text)
        if len(inside) > 1:
            mixed.append(tuple(inside[:2]))
        time.sleep(0.001)
        out.append(text)
        inside.remove(text)

    typing = threading.Event()

    def note() -> None:
        typing.wait(5.0)
        for number in range(150):
            with conductor._lock:
                conductor._note(f"log line {number}")
            time.sleep(0.002)

    def lines():
        typing.set()
        for _ in range(40):
            yield "status"
        yield "quit"

    noter = threading.Thread(target=note)
    noter.start()
    try:
        assert run_text_console(conductor, lines(), write, live=True) == 0
        noter.join(10.0)
        assert mixed == []
        assert sum(1 for line in out if line.startswith("show expo:")) == 40
        assert any(line.startswith("  log line") for line in out)
    finally:
        noter.join(10.0)
        show.close()


def test_status_lines_of_an_odd_status():
    robot = {
        "name": "solo",
        "agent": "127.0.0.1:1",
        "state": "READY",
        "online": True,
        "clock": None,
        "problems": [],
        "status": {"config": "none", "question": "what"},
        "result": "fine",
    }
    show = {"name": "odd", "state": "SETUP", "show_time": None, "outcome": None, "problems": [], "banners": []}
    lines = status_lines({"show": {**show, "log": None}, "robots": [robot]})
    assert lines[0] == "show odd: SETUP" and lines[1].split()[:3] == ["solo", "127.0.0.1:1", "READY"]


# ---------------------------------------------------------------------- command line


def test_new_key_writes_a_key_file_once(tmp_path, capsys):
    path = tmp_path / "show.key"
    assert show_console.main(["--new-key", str(path)]) == 0
    assert len(protocol.load_key(path)) == protocol.KEY_BYTES
    if os.name == "posix":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert "copy it to every robot's user PC" in capsys.readouterr().out
    key = path.read_text()
    assert show_console.main(["--new-key", str(path)]) == 1
    assert path.read_text() == key and "exists already" in capsys.readouterr().out


def write_show(tmp_path, agent: FakeAgent, **preset) -> tuple[Path, Path]:
    key = tmp_path / "show.key"
    key.write_text(KEY.hex() + "\n")
    raw = {"schema_version": 1, "name": "cli", "robots": [{"name": "solo", "agent": agent.address}], **preset}
    path = tmp_path / "cli.json"
    path.write_text(json.dumps(raw))
    return path, key


def test_the_command_line_refuses_what_cannot_work(tmp_path, capsys, monkeypatch):
    def not_reached(*arguments, **options):
        raise AssertionError("the console must end before it talks to a robot or serves the page")

    monkeypatch.setattr(show_console, "ShowConductor", not_reached)
    with FakeAgent(KEY, "solo") as agent:
        preset, key = write_show(tmp_path, agent)
        for arguments in ([], ["--preset", str(preset)], ["--key", str(key)]):
            with pytest.raises(SystemExit) as usage:
                show_console.main(arguments)
            assert usage.value.code == 2
        capsys.readouterr()

        for listen in ("0.0.0.0:8760", "192.168.1.5:8760", "127.0.0.1", "127.0.0.1:99999"):
            assert show_console.main(["--preset", str(preset), "--key", str(key), "--listen", listen]) == 2
            assert "error: --listen" in capsys.readouterr().out

        assert show_console.main(["--preset", str(preset), "--key", str(tmp_path / "missing.key")]) == 1
        assert "cannot be read" in capsys.readouterr().out
        (tmp_path / "short.key").write_text("abcd\n")
        assert show_console.main(["--preset", str(preset), "--key", str(tmp_path / "short.key")]) == 1
        assert show_console.main(["--preset", str(tmp_path / "missing.json"), "--key", str(key)]) == 1
        assert "error: The show preset" in capsys.readouterr().out

        with_music, _ = write_show(tmp_path, agent, audio={"file": "missing.wav"})
        assert show_console.main(["--preset", str(with_music), "--key", str(key)]) == 1
        assert "missing.wav, which is not a file" in capsys.readouterr().out

        # a song the page could not hold in memory is refused before the show, not when the page asks for it
        assert show_console.MAX_AUDIO_BYTES == 256 * 1024 * 1024
        monkeypatch.setattr(show_console, "MAX_AUDIO_BYTES", 1000)
        (tmp_path / "long.wav").write_bytes(bytes(1001))
        too_long, _ = write_show(tmp_path, agent, audio={"file": "long.wav"})
        assert show_console.main(["--preset", str(too_long), "--key", str(key)]) == 1
        assert "long.wav has 0 MB; the console hands the page at most" in capsys.readouterr().out
        assert agent.requests == []


def test_the_text_mode_from_the_command_line(tmp_path, capsys, monkeypatch):
    with FakeAgent(KEY, "solo") as agent:
        # a preset with music whose file is missing: the text mode plays none and does not need it
        preset, key = write_show(tmp_path, agent, audio={"file": "missing.wav"})
        handlers = {number: signal.getsignal(number) for number in (signal.SIGTERM, signal.SIGINT)}

        class Typed(io.StringIO):
            """Standard input whose lines arrive when the robot's first status is in."""

            def __iter__(self):
                wait_until(lambda: agent.received(protocol.PATH_HEARTBEAT) != [])
                time.sleep(0.3)
                return super().__iter__()

        monkeypatch.setattr(sys, "stdin", Typed("status\ncheck solo\nprepare solo\nyes\narm\nstatus\nquit\n"))
        arguments = ["--preset", str(preset), "--key", str(key), "--console", "--log-dir", str(tmp_path / "log")]
        assert show_console.main(arguments) == 0
        out = capsys.readouterr().out
        assert "type help for the commands" in out
        assert "show cli: SETUP" in out and "show cli: ARMED" in out
        assert len(agent.received(protocol.PATH_CHECK)) == 1 and len(agent.received(protocol.PATH_ARM)) == 1
        # quitting takes the arm back and stops nothing
        assert len(agent.received(protocol.PATH_DISARM)) == 1 and agent.received(protocol.PATH_STOP) == []
        assert {number: signal.getsignal(number) for number in handlers} == handlers


MAIN_LIMIT = 20.0
"""Longest time a console that must not come up is given to say so [s]; it needs about a second."""


def main_within(arguments: list[str], limit: float = MAIN_LIMIT) -> int:
    """``show_console.main(arguments)`` on this thread, as the command line runs it, with a watchdog: a console
    that came up serves its page until Ctrl-C, which is for ever in a test. After ``limit`` seconds the watchdog
    is that Ctrl-C, and the console's exit code (130) tells the test what happened. The Ctrl-C is raised between
    two Python instructions of this thread: it does not end a main that sits in one blocking call."""
    guard = threading.Lock()
    returned = False

    def interrupt() -> None:
        with guard:
            if not returned:
                _thread.interrupt_main()

    watchdog = threading.Timer(limit, interrupt)
    watchdog.daemon = True
    # A test run that was started in the background ignores SIGINT, and an ignored Ctrl-C ends nothing: the
    # watchdog would leave a console that came up running for ever.
    handler = signal.signal(signal.SIGINT, signal.default_int_handler)
    watchdog.start()
    try:
        return show_console.main(arguments)
    except KeyboardInterrupt:
        # outside the part of main that turns a Ctrl-C into its exit code: one failed test, not the end of the run
        pytest.fail("the watchdog fired before the console could turn a Ctrl-C into its exit code")
    finally:
        with guard:
            returned = True
        watchdog.cancel()
        if handler is not None:
            signal.signal(signal.SIGINT, handler)


def test_the_watchdog_of_the_start_tests_ends_a_console_also_when_sigint_is_ignored(tmp_path):
    """A test run that was started in the background ignores SIGINT, and the watchdog must be a Ctrl-C all the
    same. A watchdog that is none leaves the console running: SIGTERM ends it here some seconds later, so that
    this test fails instead of running for ever."""
    rescued = []

    def rescue() -> None:
        rescued.append(True)
        os.kill(os.getpid(), signal.SIGTERM)

    with FakeAgent(KEY, "solo") as agent:
        preset, key = write_show(tmp_path, agent)
        arguments = ["--preset", str(preset), "--key", str(key), "--log-dir", str(tmp_path / "log")]
        arguments += ["--listen", f"{HOST}:{free_port()}", "--no-open-browser"]
        ignored = signal.signal(signal.SIGINT, signal.SIG_IGN)
        # what a rescue meets that comes when the console has just ended: nothing
        terminate = signal.signal(signal.SIGTERM, lambda *_: None)
        last_resort = threading.Timer(1.0 + show_console.EXIT_WAIT + 10.0, rescue)
        last_resort.daemon = True
        last_resort.start()
        try:
            assert main_within(arguments, limit=1.0) == 130
            # and the run's own setting is back afterwards
            assert signal.getsignal(signal.SIGINT) is signal.SIG_IGN
        finally:
            last_resort.cancel()
            # a rescue that has begun sends its signal while this test still takes it
            last_resort.join()
            signal.signal(signal.SIGTERM, terminate)
            signal.signal(signal.SIGINT, ignored)
        assert rescued == []


def test_the_watchdog_of_the_start_tests_ends_a_console_that_came_up(tmp_path, capsys):
    """What the tests below rely on: a console that does come up is ended within the limit and reports 130."""
    with FakeAgent(KEY, "solo") as agent:
        preset, key = write_show(tmp_path, agent)
        arguments = ["--preset", str(preset), "--key", str(key), "--log-dir", str(tmp_path / "log")]
        arguments += ["--listen", f"{HOST}:{free_port()}", "--no-open-browser"]
        began = time.monotonic()
        assert main_within(arguments, limit=1.0) == 130
        assert 1.0 <= time.monotonic() - began < 1.0 + show_console.EXIT_WAIT + 5.0
        out = capsys.readouterr().out
        assert "open this page on this PC" in out and "stopping every robot" in out


@pytest.mark.parametrize("mode", ["text", "page"])
def test_a_console_that_cannot_start_the_threads_of_its_stops_does_not_come_up(tmp_path, capsys, monkeypatch, mode):
    """Every thread a stop will need is started with the console. On a PC that cannot start one of them the
    operator is told so at the start, and neither a prompt nor a page is offered to command a robot with."""
    start = threading.Thread.start

    def start_or_fail(thread):
        if thread.name == "show-stop-solo-3":
            raise RuntimeError("can't start new thread")
        return start(thread)

    with FakeAgent(KEY, "solo") as agent:
        preset, key = write_show(tmp_path, agent)
        handlers = {number: signal.getsignal(number) for number in (signal.SIGTERM, signal.SIGINT)}
        port = free_port()
        arguments = ["--preset", str(preset), "--key", str(key), "--log-dir", str(tmp_path / "log")]
        arguments += ["--console"] if mode == "text" else ["--listen", f"{HOST}:{port}", "--no-open-browser"]
        monkeypatch.setattr(sys, "stdin", io.StringIO("prepare solo\nyes\n"))
        monkeypatch.setattr(threading.Thread, "start", start_or_fail)
        assert main_within(arguments) == 1
        monkeypatch.undo()
        out = capsys.readouterr().out
        assert out.startswith(
            "error: The console cannot start: its thread 'show-stop-solo-3' could not be started (RuntimeError: can't"
            " start new thread). Without every one of its threads it could not be relied on to stop a robot."
        )
        assert "type help" not in out and "open this page" not in out
        assert agent.requests == []
        assert {number: signal.getsignal(number) for number in handlers} == handlers
        wait_until(lambda: not [thread for thread in threading.enumerate() if thread.name.startswith("show-stop-")])
        # the address of the page is free again
        with socket.socket() as probe:
            probe.bind((HOST, port))


@pytest.mark.parametrize("refused", ["show-page-liveness", "show-http-"])
def test_a_console_that_cannot_start_a_thread_of_its_page_does_not_come_up(tmp_path, capsys, monkeypatch, refused):
    """Without the thread that looks at the controlling page's signs of life, a page that stands still would
    keep its show going: such a console offers no page, and says so in a line, not in a traceback. Nor does a
    console whose page cannot be served leave the watch behind."""
    start = threading.Thread.start
    started: list[str] = []

    def start_or_fail(thread):
        if thread.name.startswith(refused):
            raise RuntimeError("can't start new thread")
        started.append(thread.name)
        return start(thread)

    with FakeAgent(KEY, "solo") as agent:
        preset, key = write_show(tmp_path, agent)
        port = free_port()
        arguments = ["--preset", str(preset), "--key", str(key), "--log-dir", str(tmp_path / "log")]
        arguments += ["--listen", f"{HOST}:{port}", "--no-open-browser"]
        monkeypatch.setattr(threading.Thread, "start", start_or_fail)
        assert main_within(arguments) == 1
        monkeypatch.undo()
        out = capsys.readouterr().out
        assert out.startswith(
            "error: The console cannot start: a thread of its page could not be started (RuntimeError: can't start"
            " new thread). One of them serves the page and one watches over it, and without the watch a page that"
            " stands still would keep its show going."
        )
        assert "open this page" not in out and "Traceback" not in out
        # the watch comes first: the page is not served for a moment without it
        assert "show-stop-solo" in started and f"show-http-{port}" not in started
        assert ("show-page-liveness" in started) == (refused == "show-http-")
        commands = set(paths(agent)) - {protocol.PATH_SESSION, protocol.PATH_STATUS, protocol.PATH_HEARTBEAT}
        assert commands == set()
        ours = ("show-stop-", "show-page-liveness")
        wait_until(lambda: not [thread for thread in threading.enumerate() if thread.name.startswith(ours)])
        with socket.socket() as probe:
            probe.bind((HOST, port))


def test_the_text_mode_has_no_page_and_knows_no_silence_of_one(tmp_path):
    """The rule of the signs of life is the page's. An operator at the prompt who types nothing for longer than
    the limit stays attached: the heartbeats go on and the robot dances."""
    conductor, agent = live_show(tmp_path)
    out: list[str] = []
    began = agent.now()

    def lines():
        yield "status"
        time.sleep(LIMIT + 1.0)
        yield "status"
        attached.append(conductor.operator_attached)
        yield "stop"
        yield "quit"

    attached: list[bool] = []
    try:
        assert run_text_console(conductor, lines(), out.append, live=True) == 0
        beats = [request.received for request in agent.received(protocol.PATH_HEARTBEAT) if request.received > began]
        stopped = agent.received(protocol.PATH_STOP)[0].received
        beats = [began, *(beat for beat in beats if beat < stopped), stopped]
        assert stopped - began > LIMIT
        assert max(later - earlier for earlier, later in zip(beats, beats[1:], strict=False)) < 1.0
        assert attached == [True] and agent.stop_cause == protocol.STOP_OPERATOR
        assert not any("operator detached" in line for line in out[: out.index("  stop solo: stopped")])
        assert not [thread for thread in threading.enumerate() if thread.name == "show-page-liveness"]
    finally:
        conductor.close()
        agent.close()


def live_show(tmp_path, **agent_options):
    """A started conductor on the real clock over one fake agent that dances for a minute."""
    timing = ConductorTiming(
        heartbeat_period=0.05, status_period=0.05, tick_period=0.02, stop_timeout=0.3, stop_wait=0.4, stop_period=0.05
    )
    agent = FakeAgent(KEY, "solo", go_window=(0.1, 20.0), dance_time=60.0, **agent_options).start()
    raw = {"schema_version": 1, "name": "ending", "robots": [{"name": "solo", "agent": agent.address}]}
    preset = dataclasses.replace(parse_show_preset(raw, tmp_path / "ending.json"), lead_time=0.4)
    conductor = ShowConductor(preset, connect_agents(preset, KEY, timing), log_root=tmp_path / "log", timing=timing)
    conductor.start()
    wait_until(lambda: conductor.state()["robots"][0]["online"])
    conductor.set_operator_attached(True)
    conductor.prepare("solo", confirmed=True)
    wait_until(lambda: conductor.show_state() == protocol.CONDUCTOR_READY)
    conductor.arm()
    conductor.go()
    wait_until(lambda: agent.state == "DANCING")
    return conductor, agent


def test_an_interrupted_console_waits_for_the_results_before_it_ends(tmp_path, capsys):
    """Ctrl-C during the show: the log it leaves holds the stop and what the robot reported after it."""
    conductor, agent = live_show(tmp_path)
    try:
        path = Path(conductor.state()["show"]["log"])
        show_console._stop_and_report(conductor)
        conductor.close()
        out = capsys.readouterr().out
        assert "stop solo: stopped" in out and "NO ANSWER TO THE STOP" not in out
        log = json.loads(path.read_text())
        assert log["complete"] is True and log["stops"][0]["cause"] == show_console.STOP_CONSOLE_EXIT
        assert log["robots"]["solo"]["result"]["outcome"] == "interrupted"
        assert log["robots"]["solo"]["clock"]["after"] is not None
    finally:
        conductor.close()
        agent.close()


def test_an_interrupted_console_keeps_sending_a_stop_that_is_not_confirmed(tmp_path, capsys):
    conductor, agent = live_show(tmp_path, link_loss_timeout=30.0)
    try:
        # the stop does not get through at first
        agent.hold[protocol.PATH_STOP] = 0.35
        release = threading.Timer(1.0, agent.hold.clear)
        release.start()
        started = time.monotonic()
        show_console._stop_and_report(conductor)
        waited = time.monotonic() - started
        release.join()
        out = capsys.readouterr().out
        assert "a stop is not confirmed yet: it is sent again" in out and "NO ANSWER TO THE STOP" not in out
        assert 1.0 <= waited < show_console.EXIT_WAIT + 1.0
        assert agent.state == "DONE" and agent.stop_cause == protocol.STOP_OPERATOR

        # and one that never gets through, to an agent that answers nothing, is named when the console gives up
        agent.hang_time = 0.4
        agent.go_silent()
        show_console._stop_and_report(conductor, wait=0.6)
        # said as what is known: an agent that cannot answer may still have carried the stop out
        assert (
            "NO ANSWER TO THE STOP FROM solo, and the console sends none after it ended. Use the robot's emergency"
            " stop if it still moves.\n"
        ) in capsys.readouterr().out
    finally:
        conductor.close()
        agent.close()


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind((HOST, 0))
        return probe.getsockname()[1]


@pytest.mark.parametrize("signal_number", [signal.SIGINT, signal.SIGTERM])
def test_ctrl_c_stops_every_robot_and_ends_the_console(tmp_path, signal_number):
    with FakeAgent(KEY, "solo", prepare_time=60.0) as agent:
        preset, key = write_show(tmp_path, agent)
        port = free_port()
        process = subprocess.Popen(
            [
                sys.executable,
                "-u",
                str(DEPLOY_DIR / "show_console.py"),
                *("--preset", str(preset), "--key", str(key), "--listen", f"{HOST}:{port}"),
                *("--no-open-browser", "--log-dir", str(tmp_path / "log")),
            ],
            cwd=tmp_path,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            # A test run that was started in the background ignores SIGINT, and its children inherit that: the
            # console is started as from a terminal, where Ctrl-C is not ignored.
            preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL),
        )
        lines: list[str] = []
        reader = threading.Thread(target=lambda: lines.extend(process.stdout), daemon=True)
        reader.start()
        try:
            wait_until(lambda: any("Ctrl-C stops every robot" in line for line in lines), timeout=20.0)
            url = next(line.split()[-1] for line in lines if "open this page" in line)
            assert url.startswith(f"http://127.0.0.1:{port}/?token=")
            token = url.partition("token=")[2]

            connection = http.client.HTTPConnection(HOST, port, timeout=5)
            connection.request("GET", f"/api/events?token={token}&client={FIRST}")
            stream = connection.getresponse()
            assert stream.status == 200
            wait_until(lambda: agent.received(protocol.PATH_HEARTBEAT) != [])
            command = http.client.HTTPConnection(HOST, port, timeout=5)
            command.request(
                "POST",
                "/api/prepare",
                body=json.dumps({"robot": "solo", "confirmed": True}),
                headers={TOKEN_HEADER: token, CLIENT_HEADER: FIRST},
            )
            assert command.getresponse().status == 200
            command.close()
            assert agent.state == "PREPARING"

            process.send_signal(signal_number)
            assert process.wait(timeout=20.0) == 130
            connection.close()
            reader.join(5.0)
            text = "".join(lines)
            assert "stopping every robot" in text and "stop solo: stopped" in text
            stops = agent.received(protocol.PATH_STOP)
            assert stops and {stop.body["reason"] for stop in stops} == {show_console.STOP_CONSOLE_EXIT}
            assert agent.state == "DONE"
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
            reader.join(5.0)
            process.stdout.close()
