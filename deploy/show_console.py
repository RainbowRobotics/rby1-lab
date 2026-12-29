#!/usr/bin/env python3
# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Console of a dance show, on the operator PC: one or several RB-Y1 start a dance together, with music.

The console talks to the show agent on each robot's user PC (``show_agent.py``) and serves a web page on this PC
only (127.0.0.1). The page shows the robots, plays the music through this PC's sound output and has the buttons of
the show; the console keeps the common clock, tells every robot when to start and stops them all on STOP. It needs
Python and nothing else (standard library only), on Linux, macOS or Windows.

.. code-block:: bash

    # once: make the key file and copy it to every robot's user PC
    python3 show_console.py --new-key show.key
    # a show: prints the address of the page (with a token) and opens it in the browser
    python3 show_console.py --preset shows/example_show.json --key show.key
    # without a browser and without music: typed commands
    python3 show_console.py --preset shows/example_show.json --key show.key --console

Ctrl-C stops every robot and ends the console. A stop from here is not an emergency stop: it needs this PC, the
network and the robot's user PC to work. Keep the robot's emergency stop at hand.
"""

from __future__ import annotations

import argparse
import contextlib
import os
import signal
import sys
import threading
import time
import webbrowser
from collections.abc import Callable, Iterable
from pathlib import Path

from rby1_reach_runtime import show_protocol as protocol
from rby1_reach_runtime.show_clock import local_clock
from rby1_reach_runtime.show_conductor import (
    SHOW_LOG_ROOT,
    STOP_CONSOLE_EXIT,
    STOP_RESULT_STOPPED,
    ConductorError,
    ShowConductor,
    connect_agents,
)
from rby1_reach_runtime.show_http import EventStream, HttpError, JsonHttpServer, LoopbackGuard, Request, new_token
from rby1_reach_runtime.show_preset import ShowPresetError, load_show_preset

LOOPBACK_HOSTS = ("127.0.0.1", "localhost")
"""Hosts ``--listen`` accepts: the page and its API are for the browser on this PC only."""
UI_DIRECTORY = Path(__file__).resolve().parent / "show_ui"
"""The page's files."""
CLIENT_HEADER = "X-Show-Client"
"""Header in which a page sends its page id (the ``page.client`` of the state it was sent) with a command."""
CLIENT_QUERY = "client"
"""Query key with which a page names its page id when it opens the event stream; a page that reconnects with
the same id is the same page. A page makes its id anew with every load, so no two living pages share one."""
PREVIOUS_QUERY = "previous"
"""Query key with which a page names the id of the page load it follows in its browser tab, when it opens its first
event stream. A browser keeps that id for the tab over a reload (``sessionStorage``); it also copies it into a
duplicated tab, which therefore names a page that lives on."""
EVENT_NAME = "state"
"""Event type of the event stream: the page listens with ``addEventListener("state", ...)``."""
EVENT_REFUSED = "refused"
"""Event type of the only event of a stream that lost its place to another page after its answer had begun: the
data is the JSON error a refused request gets (``code`` :data:`ERROR_TOO_MANY_PAGES`), and the stream ends."""
STATE_PERIOD = 0.25
"""Longest time between two states on an event stream [s]; a change is sent at once."""
MIN_EVENT_GAP = 0.02
"""Shortest time between two states on an event stream [s]."""
MAX_AUDIO_BYTES = 256 * 1024 * 1024
"""Largest music file the console hands to the page [bytes]; the page decodes it in memory."""
MAX_AUDIO_LOG_BATCH = 500
"""Entries of the page's audio log one request may carry."""
PAGE_LIMIT = 3
"""Pages that may hold an event stream at once. A browser gives one site six connections and every page holds one
for its stream: with three pages, three connections are left for STOP ALL and the commands."""
RELOAD_WINDOW = 1.0
"""A page that names the controlling page as the page load it follows, and that opened its stream less than this
long before the controlling page closed, is that page, reloaded [s]: a browser opens the new page's stream before
the console notices that the old one is gone. A copy of the tab that has been open for longer names the same page
and is not a reload. Shorter than the silence an agent accepts before a start."""
PAGE_SILENCE_LIMIT = 3.0
"""Longest time the page that controls the show may give no sign of life (``POST /api/alive``, sent by the page's
own thread every half second) before it counts as closed [s]. A browser keeps the event stream of a page open
whose own thread stands still: without the signs such a page would hold the operator attached and the heartbeats
going while nobody can press its buttons. Six signs in a row may be lost before the limit is passed."""
PAGE_CHECK_PERIOD = 0.25
"""How often the console looks at the silence of the controlling page [s]."""
PAGE_LONGEST_STEP = 2 * PAGE_CHECK_PERIOD
"""The most that one look adds to the silence of the controlling page [s]. The silence is counted in the time the
console was awake: a console that stood still itself (a suspended PC, a process without CPU time) took no sign in
that time either, and must not find a living page silent when it goes on."""
ERROR_TOO_MANY_PAGES = "too_many_pages"
"""``code`` of the answer to a request for an event stream beyond :data:`PAGE_LIMIT`."""
TOO_MANY_PAGES_STATUS = 429
EXIT_WAIT = 3.0
"""Longest time an interrupted console waits, after its stop, for the robots' results and for stops that are not
confirmed yet [s]."""
MAX_STOP_REASON = 200
"""Characters of the reason a page may give for its stop."""
AUDIO_TYPES = {
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".ogg": "audio/ogg",
    ".oga": "audio/ogg",
    ".opus": "audio/ogg",
    ".flac": "audio/flac",
    ".m4a": "audio/mp4",
    ".aac": "audio/aac",
}
"""Content types of the music file by its extension; anything else is sent as plain bytes."""

_IDLE_STATES = (protocol.CONDUCTOR_SETUP, protocol.CONDUCTOR_READY, protocol.CONDUCTOR_FINISHED)
_PAGE_ID_CHARACTERS = frozenset("0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_-")


def _page_id(text: str | None) -> str | None:
    """``text`` if it can be a page id, else None."""
    if text is not None and 8 <= len(text) <= 64 and _PAGE_ID_CHARACTERS.issuperset(text):
        return text
    return None


class PageRegistry:
    """Which pages have an open event stream, and which one of them controls the show.

    The first page is the controller; the others watch and can stop. The operator counts as attached while the
    controlling page has a stream open (``on_attached`` is told each change): only then does the conductor send
    heartbeats. When the controller leaves, its place goes to the page that named it as the page load it follows
    (``previous`` of :meth:`attach`) and came less than ``reload_window`` ago: the same tab, loaded again, and the
    operator stays attached. No other page inherits, however new it is, and the place is free then. A page that
    opens a stream takes a free place; a page that was only watching takes it only while no show is armed or
    running (:meth:`promote`), so that a show whose page was closed is not silently kept going by another tab
    that plays no music. At most ``limit`` pages are let in.

    An open stream alone does not make an operator: a browser reads the stream of a page whose own thread stands
    still. The controlling page therefore gives signs of life (:meth:`alive`), and :meth:`check`, called every
    :data:`PAGE_CHECK_PERIOD`, takes a controller that gave none for ``silence_limit`` for closed: its place is
    handed on or freed exactly as when its stream closes. Its stream stays open and it keeps its place among the
    pages, as a page that watches; until its next sign of life no free place is given to it. A page that watches
    needs no signs and is never dropped for their lack.
    """

    def __init__(
        self,
        on_attached: Callable[[bool], None],
        *,
        now: Callable[[], float] = time.monotonic,
        limit: int = PAGE_LIMIT,
        reload_window: float = RELOAD_WINDOW,
        silence_limit: float = PAGE_SILENCE_LIMIT,
        longest_step: float = PAGE_LONGEST_STEP,
    ):
        self._on_attached = on_attached
        self._now = now
        self.limit = limit
        self.silence_limit = silence_limit
        self._reload_window = reload_window
        self._longest_step = longest_step
        self._lock = threading.Lock()
        # page id -> open streams; the order of the keys is the order in which the pages came
        self._streams: dict[str, int] = {}
        # page id -> when its first open stream came
        self._since: dict[str, float] = {}
        # page id -> the page load it said it follows, when its first open stream came
        self._previous: dict[str, str] = {}
        self._controller: str | None = None
        # the time, of the time the console was awake, for which the controller has given no sign of life, and
        # the moment up to which that time is counted
        self._silence = 0.0
        self._counted = now()
        # pages that lost the controller's place by their silence and have given no sign of life since
        self._silenced: set[str] = set()

    @property
    def count(self) -> int:
        """Number of pages with an open stream."""
        with self._lock:
            return len(self._streams)

    def has_room(self, client: str) -> bool:
        """Whether a stream of page ``client`` would be let in now: the page has one already, or fewer than the
        limit of pages have."""
        with self._lock:
            return self._has_room(client)

    def attach(self, client: str, previous: str | None = None) -> bool:
        """A stream of page ``client`` opened; False, and nothing changed, when there are ``limit`` other pages
        already. ``previous`` is the id of the page load that ``client`` says it follows in its tab; it counts
        with the page's first stream only, and it makes no room: the page it names may live on."""
        with self._lock:
            if not self._has_room(client):
                return False
            if client not in self._streams:
                self._since[client] = self._now()
                if previous is not None:
                    self._previous[client] = previous
            self._streams[client] = self._streams.get(client, 0) + 1
            # a stream is no sign of life: a page that stood still gets no place for opening another one
            if self._controller is None and client not in self._silenced:
                self._take(client)
            return True

    def detach(self, client: str) -> None:
        """A stream of page ``client`` closed."""
        with self._lock:
            remaining = self._streams.get(client, 0) - 1
            if remaining > 0:
                self._streams[client] = remaining
                return
            self._streams.pop(client, None)
            self._since.pop(client, None)
            self._previous.pop(client, None)
            self._silenced.discard(client)
            if self._controller == client:
                self._controller_left(client)

    def alive(self, client: str | None) -> bool:
        """A sign of life of page ``client``: its own thread runs. Returns whether the page had lost the
        controller's place by its silence and gives its first sign since, so that it can be told once.

        Only the controlling page is held to its signs, and only its own count for it: neither a page that
        watches nor the page that will follow it after a reload can stand in for a controller that stands
        still."""
        with self._lock:
            if client is not None and client == self._controller:
                self._silence, self._counted = 0.0, self._now()
            if client not in self._silenced:
                return False
            self._silenced.discard(client)
            return True

    def check(self) -> str | None:
        """Look at the silence of the controlling page; returns the page that is taken for closed by this look,
        else None.

        The silence grows by the time since the last look, and by no more than ``longest_step`` whatever the
        clock says: time in which the console did not run is time in which it took no sign. A controller whose
        silence passed ``silence_limit`` leaves its place as a page whose stream closed does."""
        with self._lock:
            now = self._now()
            step, self._counted = now - self._counted, now
            if self._controller is None:
                return None
            self._silence += min(max(step, 0.0), self._longest_step)
            if self._silence <= self.silence_limit:
                return None
            silent = self._controller
            self._silenced.add(silent)
            self._controller_left(silent)
            return silent

    def promote(self, idle: bool) -> None:
        """Give a free controller's place to the page that watches the longest and is not known to stand still,
        if no show is armed or running (``idle``)."""
        with self._lock:
            if self._controller is not None or not idle:
                return
            for page in self._streams:
                if page not in self._silenced:
                    self._take(page)
                    return

    def is_controller(self, client: str | None) -> bool:
        with self._lock:
            return client is not None and client == self._controller

    def is_silenced(self, client: str | None) -> bool:
        """Whether page ``client`` lost the controller's place by its silence and has given no sign of life
        since."""
        with self._lock:
            return client in self._silenced

    def _has_room(self, client: str) -> bool:
        return client in self._streams or len(self._streams) < self.limit

    def _heir_of(self, client: str) -> str | None:
        """The page that is ``client`` loaded again, or None: of the pages that named ``client`` and came within
        the reload window, the one that came last."""
        now = self._now()
        # the pages are kept in the order in which they came
        heirs = [
            page
            for page, previous in self._previous.items()
            if previous == client and now - self._since[page] < self._reload_window
        ]
        return heirs[-1] if heirs else None

    def _controller_left(self, client: str) -> None:
        """The controlling page ``client`` is gone, by its closed stream or by its silence: its place goes to
        the page that is ``client`` loaded again, and is free without one."""
        heir = self._heir_of(client)
        if heir is None:
            self._controller = None
            self._on_attached(False)
        else:
            # the reloaded page: the operator never left, so the heartbeats are not interrupted
            self._hold(heir)

    def _take(self, client: str) -> None:
        self._hold(client)
        self._on_attached(True)

    def _hold(self, client: str) -> None:
        """``client`` is the controller from now on, with the whole silence limit for its first sign of life:
        it learns from its next state that it controls."""
        self._controller = client
        self._silence, self._counted = 0.0, self._now()


class ShowConsole:
    """The loopback listener of the console: the page's files, its API and its event stream.

    .. code-block:: python

        console = ShowConsole(conductor, port=8760)
        console.start()
        print(console.url)          # http://127.0.0.1:8760/?token=...
        ...
        console.close()

    Every request must name this listener in its ``Host`` header and, if it has an ``Origin``, come from this
    listener's own page; every ``/api/`` request must carry the token of the printed URL. No CORS header is ever
    sent, so a page of another site cannot read an answer either.
    """

    def __init__(
        self,
        conductor: ShowConductor,
        *,
        host: str = "127.0.0.1",
        port: int = protocol.CONSOLE_PORT,
        token: str | None = None,
        ui_directory: str | Path = UI_DIRECTORY,
        now: Callable[[], float] = local_clock,
        log: Callable[[str], None] | None = None,
    ):
        self.conductor = conductor
        self._now = now
        self._log = log
        self._server = JsonHttpServer(host, port, static_dir=ui_directory, log=log)
        self._guard = LoopbackGuard(self._server.port, token or new_token())
        self._server.guard = self._guard
        self.pages = PageRegistry(conductor.set_operator_attached)
        self._closed = threading.Event()
        self._watch = threading.Thread(target=self._watch_pages, name="show-page-liveness", daemon=True)
        route = self._server.route
        route("GET", "/api/events", self._events)
        route("GET", "/api/pages", self._pages)
        route("GET", "/api/time", self._time)
        route("GET", "/api/audio", self._audio)
        route("POST", "/api/check", self._command(self._check))
        route("POST", "/api/prepare", self._command(self._prepare))
        route("POST", "/api/cancel", self._command(self._cancel))
        route("POST", "/api/arm", self._command(lambda message: conductor.arm()))
        route("POST", "/api/disarm", self._command(lambda message: conductor.disarm()))
        route("POST", "/api/go", self._command(lambda message: {"t0": conductor.go()}))
        route("POST", "/api/stop", self._stop)
        route("POST", "/api/alive", self._alive)
        route("POST", "/api/audio_scheduled", self._command(self._audio_scheduled))
        route("POST", "/api/audio_log", self._command(self._audio_log))
        route("POST", "/api/venue", self._command(self._venue))

    @property
    def port(self) -> int:
        return self._server.port

    @property
    def token(self) -> str:
        return self._guard.token

    @property
    def url(self) -> str:
        """Address of the page, with the token the page needs for the API."""
        return f"http://127.0.0.1:{self.port}/?token={self.token}"

    def start(self) -> None:
        """Serve on a background thread until :meth:`close`. The thread that looks at the controlling page's
        signs of life is started here too, before the first page can come, and no thread is made for it later;
        ``RuntimeError`` when a thread cannot be started."""
        self._watch.start()
        try:
            self._server.start()
        except RuntimeError:
            # a console that does not come up leaves no thread behind
            self._closed.set()
            raise

    def close(self) -> None:
        """Stop serving; open event streams end."""
        self._closed.set()
        # a server whose thread could not be started closes its sockets and then fails on the thread that never ran
        with contextlib.suppress(RuntimeError):
            self._server.shutdown()
        if self._watch.is_alive():
            self._watch.join(2.0)

    def _watch_pages(self) -> None:
        """Take a controlling page without signs of life for closed (:meth:`PageRegistry.check`), on a thread of
        its own: an event stream's thread may wait on its page, or on the conductor."""
        while not self._closed.wait(PAGE_CHECK_PERIOD):
            try:
                silent = self.pages.check()
                if silent is not None:
                    self._note(
                        f"the controlling page ({silent}) gave no sign of life for {self.pages.silence_limit:g} s"
                        " (a browser that stands still, or one that slowed the timers of a hidden tab): it counts"
                        " as closed, and the robots get no heartbeat"
                    )
            except Exception as error:  # noqa: BLE001 - one look that fails must not end the watch
                self._note(f"the watch over the controlling page: {type(error).__name__}: {error}")

    def _note(self, line: str) -> None:
        if self._log is not None:
            # a log sink that fails (a closed terminal) must not end the watch
            with contextlib.suppress(Exception):
                self._log(line)

    # ------------------------------------------------------------------ GET

    def _events(self, request: Request):
        """The event stream: the full state at once, on every change and at least four times a second.

        A page beyond :data:`PAGE_LIMIT` gets no stream but a JSON error (HTTP 429, ``code``
        :data:`ERROR_TOO_MANY_PAGES`) before one starts, so that it holds no connection; it may ask again. Of two
        pages that ask for the last place at the same instant, the second one's stream may have started: it then
        carries that error as its only event (:data:`EVENT_REFUSED`) and ends.
        """
        self._guard.check_token(request, allow_query=True)
        # a page that names no id is a page of its own with every stream
        client = _page_id(request.query.get(CLIENT_QUERY)) or new_token()
        previous = _page_id(request.query.get(PREVIOUS_QUERY))
        if not self.pages.has_room(client):
            return TOO_MANY_PAGES_STATUS, self._too_many_pages(), None

        def serve(writer) -> None:
            if not self.pages.attach(client, previous):
                # another page took the last place since the request was let in, and this answer has begun as a
                # stream: a stream that only ended would be opened again by the browser at the browser's own
                # pace, with no word for the operator until then
                writer.send(self._too_many_pages(), event=EVENT_REFUSED)
                return
            try:
                while True:
                    state = self.conductor.state()
                    self.pages.promote(idle=state["show"]["state"] in _IDLE_STATES)
                    pages = self.pages.count
                    state["page"] = {
                        "client": client,
                        "controller": self.pages.is_controller(client),
                        "pages": pages,
                        "limit": self.pages.limit,
                        "silenced": self.pages.is_silenced(client),
                        "silence_limit": self.pages.silence_limit,
                    }
                    if pages >= self.pages.limit:
                        state["show"]["banners"].append(
                            {
                                "kind": "many_pages",
                                "text": f"{pages} pages of this show are open, and one more is refused: a browser"
                                " gives all of them six connections together, and each page holds one. Close the"
                                " pages you do not need, so that STOP ALL always finds a free connection.",
                                "robots": [],
                            }
                        )
                    state["sync"] = self._sync()
                    if not writer.send(state, event=EVENT_NAME):
                        return
                    self.conductor.wait_change(state["version"], STATE_PERIOD)
                    if not writer.wait(MIN_EVENT_GAP):
                        return
            finally:
                self.pages.detach(client)

        return EventStream(serve)

    def _sync(self) -> dict | None:
        """How well the last show kept its times, for the page's table: the ``sync`` block of the show log with
        each robot's outcome and end pose beside it. None before the first GO and while a new show is armed."""
        log = self.conductor.show_log()
        if log is None:
            return None
        robots = {}
        for name, row in log["sync"]["robots"].items():
            entry = log["robots"][name]
            result = entry["result"] if isinstance(entry["result"], dict) else {}
            robots[name] = {
                **row,
                "outcome": entry["outcome"],
                "reason": entry["reason"],
                "lost": entry["lost"],
                "last_odometry": result.get("last_odometry"),
            }
        return {
            "show_id": log["show_id"],
            "outcome": log["outcome"],
            "complete": log["complete"],
            "robots": robots,
            "audio": log["sync"]["audio"],
        }

    def _too_many_pages(self) -> dict:
        return {
            "error": f"{self.pages.limit} pages of this show are open already, and a browser has no connection"
            " left for STOP ALL with more: close one of them. This page asks again by itself.",
            "code": ERROR_TOO_MANY_PAGES,
            "pages": self.pages.count,
            "limit": self.pages.limit,
        }

    def _pages(self, request: Request):
        """How many pages hold an event stream, and whether the asking one (``?client=<page id>``) would get
        one: what a page whose stream was refused cannot read from its ``EventSource``."""
        self._guard.check_token(request)
        room = self.pages.has_room(request.query.get(CLIENT_QUERY, ""))
        return 200, {"pages": self.pages.count, "limit": self.pages.limit, "room": room}, None

    def _time(self, request: Request):
        """The console's clock, for the page's clock exchange: the same answer an agent gives to ``GET /time``."""
        t_receive = self._now()
        self._guard.check_token(request)
        return 200, protocol.time_reply(t_receive, self._now()), None

    def _audio(self, request: Request):
        """The music file of the preset."""
        self._guard.check_token(request)
        audio = self.conductor.preset.audio
        if audio is None:
            raise HttpError(404, "This show has no music.")
        try:
            size = audio.file.stat().st_size
            if size > MAX_AUDIO_BYTES:
                raise HttpError(500, music_too_large(audio.file, size))
            data = audio.file.read_bytes()
        except OSError as error:
            raise HttpError(500, f"The music file {audio.file} cannot be read: {error}") from error
        return 200, data, AUDIO_TYPES.get(audio.file.suffix.lower(), "application/octet-stream")

    # ------------------------------------------------------------------ POST

    def _command(self, action: Callable[[dict], dict | None], *, controller_only: bool = True):
        """A handler for one command of the page: the token, the controlling page, then ``action``."""

        def handler(request: Request):
            self._guard.check_token(request)
            if controller_only and not self.pages.is_controller(request.header(CLIENT_HEADER)):
                raise HttpError(403, "Another page controls the show; this one can watch and stop.")
            try:
                result = action(request.json())
            except ConductorError as error:
                raise HttpError(409, str(error)) from error
            return 200, {"ok": True, **(result or {})}, None

        return handler

    def _robot(self, message: dict) -> str:
        name = message.get("robot")
        if not isinstance(name, str):
            raise HttpError(400, 'The request needs {"robot": <name>}.')
        if name not in self.conductor.robot_names:
            raise HttpError(404, f"The show has no robot {name!r}.")
        return name

    def _check(self, message: dict) -> None:
        self.conductor.check(self._robot(message))

    def _prepare(self, message: dict) -> None:
        self.conductor.prepare(self._robot(message), confirmed=message.get("confirmed") is True)

    def _cancel(self, message: dict) -> None:
        self.conductor.cancel(self._robot(message))

    def _stop(self, request: Request):
        """STOP ALL, from any page that has the token. Nothing in the request's body can keep the stop from
        going out: a body that is no JSON object stops the robots like an empty one."""
        self._guard.check_token(request)
        try:
            reason = request.json().get("reason")
        except (HttpError, AttributeError):
            reason = None
        text = reason[:MAX_STOP_REASON] if isinstance(reason, str) else ""
        return 200, {"ok": True, "robots": self.conductor.stop_all(protocol.STOP_OPERATOR, text)}, None

    def _alive(self, request: Request):
        """A page's sign of life, from any page that has the token; only the controlling page's counts. Nothing
        of the body is read. ``silenced`` tells a page that this is its first sign after the console took it
        for closed."""
        self._guard.check_token(request)
        return 200, {"ok": True, "silenced": self.pages.alive(request.header(CLIENT_HEADER))}, None

    def _audio_scheduled(self, message: dict) -> None:
        self.conductor.audio_scheduled(str(message.get("show_id")), message)

    def _audio_log(self, message: dict) -> dict:
        entries = message.get("entries")
        if not isinstance(entries, list) or len(entries) > MAX_AUDIO_LOG_BATCH:
            raise HttpError(400, f'The request needs {{"entries": [...]}} with at most {MAX_AUDIO_LOG_BATCH} entries.')
        self.conductor.audio_log(entries)
        return {"entries": len(entries)}

    def _venue(self, message: dict) -> dict:
        return {"venue": self.conductor.set_venue(message).to_json()}


def music_too_large(file: Path, size: int) -> str:
    return (
        f"The music file {file} has {size / 1e6:.0f} MB; the console hands the page at most"
        f" {MAX_AUDIO_BYTES / 1e6:.0f} MB. Use a shorter or a compressed file."
    )


# ---------------------------------------------------------------------- text mode

TEXT_HELP = """commands:
  status            the show and every robot
  check <robot>     dry run on the robot's user PC; the robot gets no command
  prepare <robot>   start the dance process and move the robot to its start posture (asks for a typed yes)
  cancel <robot>    call a prepared robot's start off
  arm               measure the clocks and arm every robot (expires after a minute)
  disarm            take the arm back
  go                start the countdown
  wait [seconds]    wait until the show is over
  stop              stop every robot now
  quit              end the console (refused during a show: type stop first)"""


def status_lines(state: dict) -> list[str]:
    """A conductor state as lines for a terminal."""
    show = state["show"]
    head = f"show {show['name']}: {show['state']}"
    if show["show_time"] is not None:
        head += f"  T{show['show_time']:+.1f} s"
    if show["outcome"]:
        head += f"  last show: {show['outcome']}"
    lines = [head]
    lines.extend(f"  ! {problem}" for problem in show["problems"])
    for robot in state["robots"]:
        # an agent's answers are not signed: nothing in them may be taken for granted
        status = robot["status"] or {}
        config = status.get("config") if isinstance(status.get("config"), dict) else {}
        parts = [f"  {robot['name']:<10} {robot['agent']:<22} {robot['state'] or 'no answer':<10}"]
        if robot["online"]:
            parts.append(f"{config.get('model_version')} {config.get('mode')} x{config.get('speed_scale')}")
        if robot["clock"] is not None:
            parts.append(f"clock +-{1000.0 * robot['clock']['uncertainty']:.1f} ms")
        result = robot["result"]
        if isinstance(result, dict):
            # a process that failed before it had a run (a check that could not connect) has a message only
            reason = result.get("reason") or result.get("message")
            parts.append(f"last: {result.get('outcome') or 'failed'}{f' ({reason})' if reason else ''}")
        lines.append("  ".join(parts))
        lines.extend(f"      ! {problem}" for problem in robot["problems"])
        question = status.get("question") if robot["online"] else None
        if isinstance(question, dict):
            lines.append(f"      ? {question.get('text')}")
    lines.extend(f"  * {banner['text']}" for banner in show["banners"])
    if show["log"]:
        lines.append(f"  log: {show['log']}")
    return lines


def run_text_console(
    conductor: ShowConductor,
    lines: Iterable[str],
    write: Callable[[str], None] = print,
    *,
    live: bool = False,
) -> int:
    """The text mode: carry out the typed commands of ``lines`` until ``quit`` or the end of the input.

    The operator counts as attached from the first to the last line. ``live`` prints the conductor's log lines as
    they come, from a thread; without it they are printed after each command. A ``KeyboardInterrupt`` passes
    through: the caller stops the robots. Returns the exit code.
    """
    seen = 0
    # one lock for every line: the log thread and the command thread print at the same time, and a line and its
    # end are two writes
    printing = threading.RLock()
    ended = threading.Event()
    unlocked_write = write

    def write(text: str) -> None:
        with printing:
            unlocked_write(text)

    def flush() -> None:
        nonlocal seen
        with printing:
            seen, new = conductor.events_since(seen)
            for line in new:
                write(f"  {line}")

    def follow() -> None:
        version = -1
        while not ended.is_set():
            conductor.wait_change(version, 0.5)
            version = conductor.state()["version"]
            flush()

    def robot_of(arguments: list[str]) -> str:
        if len(arguments) != 1:
            raise ConductorError(f"Name one robot of {list(conductor.robot_names)}.")
        return arguments[0]

    def wait_for_show(limit: float | None) -> None:
        waited = 0.0
        while conductor.show_state() in (protocol.CONDUCTOR_COUNTDOWN, protocol.CONDUCTOR_RUNNING):
            if limit is not None and waited >= limit:
                write("the show still runs")
                return
            conductor.wait_change(conductor.state()["version"], 0.2)
            waited += 0.2
            flush()

    conductor.set_operator_attached(True)
    if live:
        threading.Thread(target=follow, name="show-text-log", daemon=True).start()
    write("type help for the commands; Ctrl-C stops every robot")
    source = iter(lines)
    try:
        for line in source:
            words = line.split()
            if not words:
                continue
            command, arguments = words[0].lower(), words[1:]
            try:
                if command in ("quit", "exit"):
                    if conductor.show_state() in (protocol.CONDUCTOR_COUNTDOWN, protocol.CONDUCTOR_RUNNING):
                        raise ConductorError("A show is counting down or running: type stop first.")
                    break
                if command == "help":
                    write(TEXT_HELP)
                elif command == "status":
                    for text in status_lines(conductor.state()):
                        write(text)
                elif command == "check":
                    conductor.check(robot_of(arguments))
                elif command == "prepare":
                    name = robot_of(arguments)
                    write(
                        f"{name} will move to its start posture. Is the robot in view, its area clear, and does it"
                        " stand on its floor mark? Type yes to prepare it:"
                    )
                    if next(source, "").strip() == "yes":
                        conductor.prepare(name, confirmed=True)
                    else:
                        write(f"{name} was not prepared")
                elif command == "cancel":
                    conductor.cancel(robot_of(arguments))
                elif command == "arm":
                    conductor.arm()
                elif command == "disarm":
                    conductor.disarm()
                elif command == "go":
                    conductor.go()
                elif command == "wait":
                    wait_for_show(float(arguments[0]) if arguments else None)
                elif command == "stop":
                    for name, result in conductor.stop_all(protocol.STOP_OPERATOR, "typed").items():
                        write(f"  stop {name}: {result}")
                else:
                    write(f"unknown command {command!r}; type help")
            except ConductorError as error:
                write(f"refused: {error}")
            except ValueError as error:
                write(f"refused: {error}")
            flush()
        else:
            # the input ended without a quit (a closed terminal): nobody is left who could type stop
            if conductor.show_state() in (protocol.CONDUCTOR_COUNTDOWN, protocol.CONDUCTOR_RUNNING):
                write("the input ended during a show: stopping every robot")
                conductor.stop_all(STOP_CONSOLE_EXIT, "the input of the text mode ended")
        if conductor.show_state() == protocol.CONDUCTOR_ARMED:
            with contextlib.suppress(ConductorError):
                conductor.disarm()
        flush()
    finally:
        ended.set()
        conductor.set_operator_attached(False)
    return 0


# ---------------------------------------------------------------------- command line


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Console of a dance show on the operator PC: robot table, music, Arm, GO and STOP ALL.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--preset", default=None, help="Show preset (JSON): the robots, the music, the lead time.")
    parser.add_argument(
        "--key", default=None, help="Key file shared with every robot's show agent (make one with --new-key)."
    )
    parser.add_argument(
        "--listen",
        default=f"127.0.0.1:{protocol.CONSOLE_PORT}",
        metavar="HOST:PORT",
        help="Where the page is served; the host must be 127.0.0.1 or localhost.",
    )
    parser.add_argument(
        "--console", action="store_true", help="Text mode: typed commands, no browser and no music (type help)."
    )
    parser.add_argument("--no-open-browser", action="store_true", help="Only print the page's address.")
    parser.add_argument("--log-dir", default=SHOW_LOG_ROOT, help="Directory of the show logs.")
    parser.add_argument(
        "--new-key", default=None, metavar="FILE", help="Write a new random key file and exit; nothing else is done."
    )
    return parser


def open_browser(url: str) -> bool:
    """Open the page in the default browser, without waiting for it; returns whether it was tried.

    Not tried on a Linux PC without a graphical session: the browser found there would be a text browser that
    takes the terminal the console prints to.
    """
    if sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        return False

    def run() -> None:
        with contextlib.suppress(Exception):
            webbrowser.open(url)

    threading.Thread(target=run, name="show-open-browser", daemon=True).start()
    return True


def _interrupt(signum, frame):
    """Handle a termination signal as Ctrl-C: the robots are stopped before the console ends."""
    raise KeyboardInterrupt


def _unconfirmed_stops(conductor: ShowConductor) -> list[str]:
    """Robots whose last stop no agent answered yet."""
    stop = conductor.state()["show"]["stop"] or {}
    return [name for name, entry in stop.get("robots", {}).items() if entry["result"] != STOP_RESULT_STOPPED]


def _stop_and_report(conductor: ShowConductor, wait: float = EXIT_WAIT) -> None:
    """Stop every robot, then give the conductor up to ``wait`` seconds: its threads still run, so a stop that
    was not answered is sent again and the robots' results reach the show log. A second Ctrl-C ends the wait."""
    print("\nstopping every robot ...", flush=True)
    try:
        results = conductor.stop_all(STOP_CONSOLE_EXIT, "the console was interrupted")
        for name, result in results.items():
            print(f"  stop {name}: {result}", flush=True)
        if _unconfirmed_stops(conductor):
            print("a stop is not confirmed yet: it is sent again ...", flush=True)
        deadline = time.monotonic() + wait
        while time.monotonic() < deadline:
            log = conductor.show_log()
            if not _unconfirmed_stops(conductor) and (log is None or log["complete"]):
                break
            time.sleep(0.1)
        unanswered = _unconfirmed_stops(conductor)
    except KeyboardInterrupt:
        # the stops are on their way on threads of their own
        return
    if unanswered:
        # not "did not reach": an agent that could not answer may have carried the stop out
        print(
            f"NO ANSWER TO THE STOP FROM {', '.join(unanswered)}, and the console sends none after it ended. Use"
            " the robot's emergency stop if it still moves.",
            flush=True,
        )


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.new_key is not None:
        try:
            path = protocol.write_key_file(args.new_key)
        except protocol.KeyFileError as error:
            print(f"error: {error}")
            return 1
        print(f"wrote {path}: copy it to every robot's user PC, and keep it out of repositories and chats")
        return 0
    if args.preset is None or args.key is None:
        parser.error("--preset and --key are required (or --new-key FILE)")
    try:
        host, port = protocol.parse_host_port(args.listen)
        if host not in LOOPBACK_HOSTS:
            raise ValueError(f"the page is served on this PC only: the host must be one of {list(LOOPBACK_HOSTS)}")
    except ValueError as error:
        print(f"error: --listen {error}")
        return 2
    try:
        key = protocol.load_key(args.key)
        preset = load_show_preset(args.preset, check_audio_file=not args.console)
        if preset.audio is not None and not args.console and preset.audio.file.stat().st_size > MAX_AUDIO_BYTES:
            raise ShowPresetError(music_too_large(preset.audio.file, preset.audio.file.stat().st_size))
    except (protocol.KeyFileError, ShowPresetError, OSError) as error:
        print(f"error: {error}")
        return 1

    conductor = ShowConductor(preset, connect_agents(preset, key), with_audio=not args.console, log_root=args.log_dir)
    console = None
    handled = [signal.SIGTERM, *([signal.SIGHUP] if hasattr(signal, "SIGHUP") else [])]
    previous = {number: signal.signal(number, _interrupt) for number in handled}
    try:
        if not args.console:
            try:
                console = ShowConsole(conductor, host=host, port=port, log=lambda line: print(f"page: {line}"))
            except OSError as error:
                print(f"error: cannot serve the page on {args.listen}: {error}")
                return 1
        try:
            # every thread a stop will need is started here; a console without them does not come up
            conductor.start()
        except ConductorError as error:
            print(f"error: {error}")
            return 1
        if console is None:
            return run_text_console(conductor, sys.stdin, print, live=True)
        try:
            console.start()
        except RuntimeError as error:
            print(
                f"error: The console cannot start: a thread of its page could not be started"
                f" ({type(error).__name__}: {error}). One of them serves the page and one watches over it, and"
                " without the watch a page that stands still would keep its show going. Free memory or threads on"
                " this PC (close other programs) and start the console again."
            )
            return 1
        print(f"show {preset.name!r} with {', '.join(preset.robot_names)}")
        print(f"open this page on this PC:  {console.url}", flush=True)
        if not args.no_open_browser:
            open_browser(console.url)
        print("Ctrl-C stops every robot and ends the console", flush=True)
        while True:
            # a sleep, not a wait on a lock: Ctrl-C must get through on every system
            time.sleep(0.5)
    except KeyboardInterrupt:
        _stop_and_report(conductor)
        return 130
    finally:
        with contextlib.suppress(KeyboardInterrupt):
            if console is not None:
                console.close()
            conductor.close()
        for number, handler in previous.items():
            signal.signal(number, handler)


if __name__ == "__main__":
    sys.exit(main())
