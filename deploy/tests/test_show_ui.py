# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The show page (``show_ui/``): its files, and the page itself in a real browser.

The first tests read the page's files. The others drive headless Firefox through ``webdriver_client.py`` against
the real console (``show_console.ShowConsole`` with a ``ShowConductor``) in this process, whose robots are the fake
agents of ``show_fake_agent.py`` on real time, and a short song written for the test. One operator's session is
played once (:func:`journey`): open the page, switch the language, enable the audio, store the venue's sound delay,
run the calibration click, tick and hold Prepare for each robot, hold Arm, hold GO, and stop everything with the
keyboard while the robots dance. Each test then looks at one part of what was seen on the way.

The tests after those each set up a stage of their own for one thing that goes wrong: a console that falls silent,
too many pages, a stop that is not confirmed, a robot whose agent has another name, a command without an answer,
a page that is loaded again during the show, another tab that is open when the controlling page closes, a browser
that hides its clock, a browser that stores nothing for its tabs.

The browser tests skip without geckodriver or Firefox, and those whose page plays music skip where that Firefox
plays no sound (seen on a CI runner: :func:`need_sound`). Set
``RBY1_SHOW_UI_SCREENSHOTS`` to a directory to get a picture of the page in each main state.
"""

import contextlib
import http.client
import json
import math
import os
import re
import socket
import threading
import time
import wave
from pathlib import Path

import pytest
from show_fake_agent import KEY, FakeAgent
from webdriver_client import (
    KEY_ENTER,
    KEY_ESCAPE,
    KEY_SPACE,
    Browser,
    BrowserHung,
    BrowserUnavailable,
    WebDriverError,
    unavailable_reason,
)

from rby1_reach_runtime import show_protocol as protocol
from rby1_reach_runtime.show_clock import local_clock
from rby1_reach_runtime.show_conductor import (
    NOT_THIS_CONSOLES_ROBOT,
    STOP_NOT_CONFIRMED,
    STOP_OPEN_AGAIN,
    ConductorTiming,
    ShowConductor,
    connect_agents,
    unsigned_refusal_text,
)
from rby1_reach_runtime.show_http import TOKEN_HEADER
from rby1_reach_runtime.show_preset import load_show_preset, load_venue
from show_console import CLIENT_HEADER, PAGE_LIMIT, PAGE_SILENCE_LIMIT, RELOAD_WINDOW, PageRegistry, ShowConsole

DEPLOY_DIR = Path(__file__).resolve().parents[1]
UI_DIR = DEPLOY_DIR / "show_ui"
PAGE_FILES = ("index.html", "show.js", "show.css")
SCREENSHOT_VARIABLE = "RBY1_SHOW_UI_SCREENSHOTS"

HOLD = 1.35
"""How long the test holds a press-and-hold button [s]; the page asks for 1 s."""
OUTPUT_TRIM = 0.080
LATE_BIAS = 0.010
"""The venue's sound delay the test stores through the page [s]."""
OTHER_TRIM = 0.030
"""A second output trim the calibration click is tried with [s]."""
SONG_TIME = 0.25
START_OFFSETS = {"left": 0.0, "right": 0.05}
"""Start offset of each robot in the preset [s]."""
WAIT = 20.0
"""Longest wait for a state of the page or of the console [s]; the machine that runs the tests may be busy."""


def read(name: str) -> str:
    return (UI_DIR / name).read_text(encoding="utf-8")


# ---------------------------------------------------------------------- the page's files


def test_the_page_is_three_files_without_a_build_step():
    assert sorted(path.name for path in UI_DIR.iterdir() if path.is_file()) == sorted(PAGE_FILES)
    index = read("index.html")
    assert re.findall(r"<script[^>]*>", index) == ['<script src="show.js">']
    assert re.findall(r"<link[^>]*>", index) == ['<link rel="stylesheet" href="show.css">']
    assert "<style" not in index and " style=" not in index


@pytest.mark.parametrize("name", PAGE_FILES)
def test_the_page_names_no_address_outside_this_pc(name):
    """The venue may have no internet: nothing may be fetched from anywhere but the console."""
    text = read(name)
    # an address with a scheme, or one that inherits the page's scheme; the page's own address appears in a hint
    addresses = re.findall(r"[a-zA-Z][a-zA-Z0-9+.-]*://[^\s\"'`)]*", text)
    assert [address for address in addresses if not address.startswith("http://127.0.0.1:...")] == []
    assert re.findall(r"""["'(=]\s*//[a-zA-Z0-9]""", text) == []
    assert "@import" not in text and "url(" not in text
    if name == "show.js":
        requested = set(re.findall(r"""(?:fetch|post|EventSource)\(\s*[`"']([^`"'?$]*)""", text))
        assert requested == {
            "/api/time",
            "/api/pages",
            "/api/audio",
            "/api/events",
            "/api/stop",
            "/api/venue",
            "/api/audio_log",
            "/api/audio_scheduled",
            "/api/alive",
        }
        # the commands of the buttons go through one function
        assert set(re.findall(r"""command\([^,]+,\s*"(/api/[a-z_]+)\"""", text)) == {
            "/api/check",
            "/api/prepare",
            "/api/cancel",
            "/api/arm",
            "/api/disarm",
            "/api/go",
        }


def test_the_page_never_writes_markup_from_data():
    """What an agent reports is not signed: it is shown as text, never parsed as HTML or run."""
    script = read("show.js")
    for risky in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval(", "new Function"):
        assert risky not in script, risky


def test_stop_all_is_a_real_button_that_nothing_disables():
    index = read("index.html")
    (button,) = re.findall(r'<button id="stop-all"[^>]*>', index)
    assert "disabled" not in button and 'type="button"' in button
    script = read("show.js")
    # the page's own switch for buttons is never pointed at the stop
    assert not re.search(r"""setDisabled\(\s*\$\("stop-all"\)""", script)
    assert not re.search(r"""\$\("stop-all"\)\.disabled""", script)
    # a hold or a question before the stop would cost time
    assert 'holdButton($("stop-all")' not in script and "confirm(" not in script


def test_the_page_gives_its_signs_of_life_from_its_own_thread_and_never_two_at_once():
    """The sign of life says that the page's own thread runs, the one its buttons and its STOP ALL need. A sign
    sent from a worker would go on while the page stands still, and one sent by anything but the timer could
    come from the browser's network code alone."""
    script = read("show.js")
    assert "const ALIVE_PERIOD_MS = 500;" in script and "const ALIVE_TIMEOUT_MS = 2000;" in script
    assert script.count("sendAlive") == 2 and script.count("setInterval(sendAlive, ALIVE_PERIOD_MS);") == 1
    assert script.count("/api/alive") == 1
    sending = script[script.index("  function sendAlive() {") : script.index("  function noteSilence() {")]
    assert 'fetch("/api/alive", {' in sending and "keepalive" not in sending
    # no queue: while one sign is under way the next is left out, before anything is sent
    assert sending.index("if (alive.underWay ") < sending.index("fetch(")
    assert sending.index("alive.underWay = true;") < sending.index("fetch(")
    # nothing of the page runs beside its own thread, and nothing is handed to the browser to send later
    for other in ("Worker(", "serviceWorker", "sendBeacon", "importScripts"):
        assert other not in script, other
    # the times agree with the console's: six periods of the page are the console's limit
    assert PAGE_SILENCE_LIMIT == 6 * 0.5


def test_the_page_asks_the_audio_output_in_one_place_that_a_firefox_never_reaches():
    """``AudioContext.outputLatency`` and ``getOutputTimestamp()`` can stop a Firefox page for good (see
    ``asksOutput`` in show.js): a second place that asks, in a render or in the diagnostics, brings that back."""
    script = read("show.js")
    asking = script[script.index("  function readOutput(") : script.index("  function takeOutputRead(")]
    for question in (r"\.outputLatency\b", r"\.getOutputTimestamp\("):
        assert len(re.findall(question, asking)) == 1, question
        # elsewhere the words stand in comments only
        code = [line for line in script.replace(asking, "").splitlines() if re.search(question, line)]
        assert [line for line in code if not re.match(r"\s*(/?\*|//)", line)] == [], question
    assert "const ASKS_OUTPUT = asksOutput(navigator.userAgent);" in script
    assert "readOutput(context, ASKS_OUTPUT)" in script


def language_tables() -> dict[str, dict[str, str]]:
    """The page's strings per language, read from show.js."""
    script = read("show.js")
    block = script[script.index("const STRINGS = {") : script.index("let language")]
    tables: dict[str, dict[str, str]] = {}
    current, key = None, None
    for line in block.splitlines():
        opened = re.fullmatch(r"    (\w+): \{", line)
        entry = re.match(r'      "([^"]+)": (.*)$', line)
        more = re.match(r"        \+ (.*)$", line)
        if opened:
            current = tables.setdefault(opened.group(1), {})
        elif entry and current is not None:
            key = entry.group(1)
            current[key] = entry.group(2)
        elif more and current is not None and key is not None:
            # a text that goes on in the next line
            current[key] += more.group(1)
    return tables


def language_strings(language: str) -> dict[str, str]:
    """The page's strings of one language as the page shows them (the literals of show.js put together)."""
    return {key: "".join(re.findall(r'"((?:[^"\\]|\\.)*)"', text)) for key, text in language_tables()[language].items()}


def test_both_languages_have_every_string():
    tables = language_tables()
    assert set(tables) == {"en", "ko"}
    assert set(tables["en"]) == set(tables["ko"]) and len(tables["en"]) > 100
    for key, text in tables["en"].items():
        # the same values are filled into both
        placeholders = set(re.findall(r"\{(\w+)\}", text))
        assert placeholders == set(re.findall(r"\{(\w+)\}", tables["ko"][key])), key
    # a Korean table that is a copy of the English one would pass the checks above
    assert re.search(r"[가-힣]", tables["ko"]["stop.button"])
    used = set(re.findall(r'data-i18n="([^"]+)"', read("index.html")))
    used |= set(re.findall(r'\bt\("([a-z_.A-Z0-9]+)"', read("show.js")))
    assert used <= set(tables["en"]), sorted(used - set(tables["en"]))


def test_the_web_stop_is_called_no_emergency_stop_in_both_languages():
    tables = language_tables()
    assert "not an emergency stop" in tables["en"]["stop.note"]
    assert "비상 정지가 아닙니다" in tables["ko"]["stop.note"]
    assert 'id="stop-note"' in read("index.html")


def test_the_korean_hint_says_that_go_is_held_like_arm():
    tables = language_tables()
    assert "Hold ARM, then GO" in tables["en"]["show.hint.READY"]
    assert "GO를 길게 누르십시오" in tables["ko"]["show.hint.READY"]


def test_every_banner_of_the_console_has_a_text_in_both_languages():
    """A banner kind the page does not know is shown in the console's English: none may be left out."""
    conductor = (DEPLOY_DIR / "rby1_reach_runtime" / "show_conductor.py").read_text(encoding="utf-8")
    console = (DEPLOY_DIR / "show_console.py").read_text(encoding="utf-8")
    kinds = set(re.findall(r'\badd\(\s*"([a-z_]+)"', conductor)) | set(re.findall(r'"kind": "([a-z_]+)"', console))
    assert {"stop_unconfirmed", "many_pages", "venue_error", "durations_differ", "dry_run"} <= kinds
    tables = language_tables()
    for kind in kinds:
        assert f"banner.{kind}" in tables["en"] and f"banner.{kind}" in tables["ko"], kind


def test_the_console_still_words_what_the_page_knows_by_its_wording():
    """The page puts its own sentence, in its language and as a problem that is not read over, in the place of
    a few sentences of the console, which it knows by their words. A console that words one of them otherwise
    is shown in English and quietly: this test says so first. (What the page makes of each is seen in a
    browser, in ``test_the_newer_wordings_of_the_console_are_the_page_s_own_in_both_languages``.)"""
    script = read("show.js")
    known = script[script.index("  const CONSOLE_TEXTS = [") : script.index("  function consoleText(")]
    # the words up to the colon are the page's key to a stop that was opened again; the rest may change
    assert STOP_OPEN_AGAIN.startswith("its stop is open again: ") and ". The " not in STOP_OPEN_AGAIN
    assert "pattern: /its stop is open again(?::.*?(?=\\. The |$))?/," in known
    assert STOP_NOT_CONFIRMED.startswith("its stop is not confirmed: the stop is sent again until ")
    assert re.fullmatch(r"HTTP status 503, not signed by the agent \([^()]*\)", unsigned_refusal_text(503))
    assert "pattern: /HTTP status (?<status>\\d+), not signed by the agent(?: \\([^)]*\\))?/," in known
    assert protocol.version_mismatch_text(2, 1) == "agent speaks protocol 2, this console 1: update both"
    assert "pattern: /agent speaks protocol (?<agent>\\d+), this console (?<console>\\d+): update both/," in known
    # each of the three is loud, and has its sentence in both languages
    tables = language_tables()
    for key in ("console.stop_open_again", "console.unsigned_refusal", "console.protocol_mismatch"):
        entry = known[known.index(f"key: {key_name(script, key)},") :]
        assert entry.index("loud: true,") < entry.index("}"), key
        assert re.search(r"[가-힣]", tables["ko"][key]) and not re.search(r"[가-힣]", tables["en"][key]), key
    # a stop that was opened again is not said to wait for an answer: an answer is what it had
    for language, words in (("en", "answered but still dancing"), ("ko", "응답했으나 계속 춤추는 중")):
        for key in ("banner.stop_reopened", "console.stop_open_again", "console.stop_open_again.short"):
            assert words in language_strings(language)[key], (language, key)
    assert "until the agent answers" in language_strings("en")["banner.stop_unconfirmed"]
    assert "until the agent answers" not in language_strings("en")["banner.stop_reopened"]
    # nor to end by itself: what would end it (the agent's stop of a silent console) is what did not end it
    assert "stops by itself" in language_strings("en")["banner.stop_unconfirmed"]
    assert "stops by itself" not in language_strings("en")["banner.stop_reopened"]
    assert "Do not wait for the robot to stop by itself" in language_strings("en")["banner.stop_reopened"]
    assert "스스로 정지합니다" in language_strings("ko")["banner.stop_unconfirmed"]
    for promise in ("스스로 정지합니다", "스스로 멈춥니다"):
        assert promise not in language_strings("ko")["banner.stop_reopened"]
    assert "로봇이 스스로 멈추기를 기다리지 마십시오" in language_strings("ko")["banner.stop_reopened"]
    assert "until its agent answers" not in language_strings("en")["robot.stop.reopened"]


def key_name(script: str, key: str) -> str:
    """How show.js writes the key of a known wording in its table: the text itself, or the constant that holds
    it."""
    constant = re.search(rf'const (\w+) = "{re.escape(key)}";', script)
    return constant.group(1) if constant else f'"{key}"'


def test_a_page_without_the_console_has_a_look_of_its_own():
    """show.js marks the body; the style sheet must do something with the mark."""
    style = read("show.css")
    assert 'body[data-connected="false"] .robot' in style and 'body[data-connected="false"] #show-step' in style
    assert "document.body.dataset.connected = String(live);" in read("show.js")
    # the stop is in the bar above them and is not among what turns grey
    assert not re.search(r'data-connected="false"\][^{]*(\.stop\b|\.top\b|#stop-all)', style)


def test_the_page_says_what_the_calibration_click_and_the_result_line_are():
    tables = language_tables()
    for language, words in (("en", "applies to the show only"), ("ko", "쇼에만 적용")):
        assert words in tables[language]["calibration.help"] and words in tables[language]["venue.help"], language
    assert "applies to the show only" in read("index.html")
    assert (
        "self-check" in tables["en"]["result.audio"]
        and "only shows a song that joined late" in (tables["en"]["result.audio"])
    )
    assert "자체 점검" in tables["ko"]["result.audio"] and "늦게" in tables["ko"]["result.audio"]


# ---------------------------------------------------------------------- the page in a browser


def write_song(path: Path, seconds: float, rate: int = 8000) -> None:
    """A quiet tone as a WAV file: the page needs a song it can decode, nobody listens to it."""
    samples = bytearray()
    for index in range(int(seconds * rate)):
        value = int(2000 * math.sin(2 * math.pi * 440 * index / rate))
        samples += value.to_bytes(2, "little", signed=True)
    with wave.open(str(path), "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(rate)
        file.writeframes(bytes(samples))


AGENT_CLOCKS = {"left": 5000.0, "right": -70.0}
"""Each fake agent's clock minus the console's [s]."""
MODEL_VERSIONS = {"left": "v1.2", "right": "v1.3"}


class SilentStreams:
    """The conductor as the console's event streams ask it, with a switch: while :attr:`flowing` is cleared no
    stream gets a state, and every stream stays open. That is a console that hangs, as a page sees it; its
    commands, the stop among them, go on to the real conductor."""

    def __init__(self, conductor: ShowConductor):
        self._conductor = conductor
        self.flowing = threading.Event()
        self.flowing.set()
        self._lock = threading.Lock()
        self._asking = 0

    def __getattr__(self, name: str):
        return getattr(self._conductor, name)

    def state(self) -> dict:
        with self._lock:
            self._asking += 1
        try:
            self.flowing.wait(timeout=60.0)
        finally:
            with self._lock:
                self._asking -= 1
        return self._conductor.state()

    def hold(self, streams: int = 1) -> None:
        """Stop the states and wait until each of the ``streams`` open streams waits for its next one. A stream
        that waits there does not look at its connection: from here on the console notices no page that leaves,
        however long the browser takes over what follows."""
        self.flowing.clear()
        wait_until(lambda: self._asking == streams, f"{streams} silent stream(s)")


class Stage:
    """Fake agents on real time, each with a clock of its own, and the real console over them.

    ``agent_names`` gives an agent another ``--name`` than its robot has in the preset, ``agent_options`` are
    further options of every :class:`FakeAgent`, ``timing`` replaces the conductor's own times, and other
    keywords are keys of the preset.
    """

    def __init__(
        self,
        directory: Path,
        robots: tuple[str, ...] = ("left", "right"),
        music: bool = True,
        *,
        song_seconds: float = 8.0,
        agent_names: dict[str, str] | None = None,
        agent_options: dict | None = None,
        timing: ConductorTiming | None = None,
        **preset,
    ):
        self.directory = directory
        if music:
            write_song(directory / "song.wav", song_seconds)
        self.agents = {
            name: FakeAgent(
                KEY,
                (agent_names or {}).get(name, name),
                **{
                    "now": local_clock,
                    "clock_offset": AGENT_CLOCKS[name],
                    "dance_time": 60.0,
                    "model_version": MODEL_VERSIONS[name],
                    **(agent_options or {}),
                },
            ).start()
            for name in robots
        }
        raw = {
            "schema_version": 1,
            "name": "ui-test",
            "audio": {"file": "song.wav", "song_time": SONG_TIME} if music else None,
            "lead_time": 5.0,
            "robots": [
                {"name": name, "agent": agent.address, "start_offset": START_OFFSETS[name]}
                for name, agent in self.agents.items()
            ],
            **preset,
        }
        self.preset_path = directory / "ui-test.json"
        self.preset_path.write_text(json.dumps(raw))
        self.preset = load_show_preset(self.preset_path)
        self.conductor = ShowConductor(
            self.preset, connect_agents(self.preset, KEY, timing), log_root=directory / "shows_log", timing=timing
        )
        self.page_log: list[str] = []
        """What the console itself says of its pages (the lines a terminal shows after ``page:``)."""
        self.console = ShowConsole(self.conductor, port=0, log=self.page_log.append)
        self.streams = SilentStreams(self.conductor)
        self.console.conductor = self.streams
        self.conductor.start()
        self.console.start()

    def show_state(self) -> str:
        return self.conductor.show_state()

    def close(self) -> None:
        self.streams.flowing.set()
        self.console.close()
        self.conductor.close()
        for agent in self.agents.values():
            agent.close()


class OtherPage:
    """The event stream of a page that is not the browser's, held open by the test. Like a page in a browser it
    gives the console a sign of life twice a second for as long as it is open, unless it ``lives`` not: that is
    a page whose own thread stands still while its browser keeps the stream."""

    def __init__(self, console: ShowConsole, client: str = "another-page-0001", lives: bool = True):
        self.console = console
        self.client = client
        self.connection = http.client.HTTPConnection("127.0.0.1", console.port, timeout=10)
        self.connection.request("GET", f"/api/events?token={console.token}&client={client}")
        self.response = self.connection.getresponse()
        assert self.response.status == 200, self.response.read()
        self._closed = threading.Event()
        if lives:
            threading.Thread(target=self._live, name="other-page-alive", daemon=True).start()

    def _live(self) -> None:
        while not self._closed.wait(0.5):
            with contextlib.suppress(OSError, ValueError):
                self.post("/api/alive")

    def state_where(self, condition, limit: int = 200) -> dict:
        """The first state of the stream that meets the condition."""
        data: list[str] = []
        for _ in range(limit * 8):
            line = self.response.fp.readline().decode("utf-8").rstrip("\n")
            if line.startswith("data: "):
                data.append(line[len("data: ") :])
            elif not line and data:
                state, data = json.loads("\n".join(data)), []
                if condition(state):
                    return state
        raise AssertionError("no state of the stream met the condition")

    def post(self, path: str, body: dict | None = None) -> tuple[int, dict]:
        """One command of this page: the status and the JSON answer."""
        connection = http.client.HTTPConnection("127.0.0.1", self.console.port, timeout=10)
        try:
            headers = {TOKEN_HEADER: self.console.token, CLIENT_HEADER: self.client, "Content-Type": "application/json"}
            connection.request("POST", path, json.dumps(body or {}).encode(), headers)
            response = connection.getresponse()
            return response.status, json.loads(response.read())
        finally:
            connection.close()

    def close(self) -> None:
        self._closed.set()
        with contextlib.suppress(OSError):
            # a stream that the server ends by closing has handed its socket to the response already
            if self.connection.sock is not None:
                self.connection.sock.shutdown(socket.SHUT_RDWR)
        self.response.close()
        self.connection.close()


def wait_until(condition, what: str, timeout: float = WAIT):
    deadline = time.monotonic() + timeout
    while True:
        value = condition()
        if value:
            return value
        assert time.monotonic() < deadline, f"not reached: {what}"
        time.sleep(0.02)


def test_the_event_stream_carries_the_table_of_the_last_show(tmp_path):
    """The page draws its table after a show from the ``sync`` block of the state alone; no browser is needed to
    see that the console sends it."""
    stage = Stage(tmp_path, robots=("left",), music=False)
    page = OtherPage(stage.console)
    try:
        idle = page.state_where(lambda state: state["robots"][0]["state"] == protocol.AGENT_IDLE)
        assert idle["sync"] is None
        assert page.post("/api/prepare", {"robot": "left", "confirmed": True}) == (200, {"ok": True})
        wait_until(lambda: stage.agents["left"].state == protocol.AGENT_READY, "left READY")
        assert page.post("/api/arm") == (200, {"ok": True})
        assert page.post("/api/go")[0] == 200
        armed = page.state_where(lambda state: state["sync"] is not None)
        assert armed["sync"]["complete"] is False and armed["sync"]["show_id"] == armed["show"]["id"]
        assert page.post("/api/stop")[0] == 200
        sync = page.state_where(lambda state: (state["sync"] or {}).get("complete"))["sync"]
        assert sync["audio"] is None and set(sync["robots"]) == {"left"}
        row = sync["robots"]["left"]
        assert {"outcome", "reason", "lost", "last_odometry"} <= set(row)
        assert {"step0_delay_s", "max_slip_s", "clock_drift_s", "clock_uncertainty_s"} <= set(row)
        assert row["outcome"] is not None and row["lost"] is False
    finally:
        page.close()
        stage.close()


def page_clock(browser: Browser) -> tuple[float, float]:
    """The console clock minus the page's ``performance.now()`` [s], measured from outside the page, and half the
    round trip of the measurement [s]."""
    best = None
    for _ in range(9):
        before = local_clock()
        page = browser.execute("return performance.now();")
        after = local_clock()
        if best is None or after - before < best[0]:
            best = (after - before, (before + after) / 2.0 - page / 1000.0)
    return best[1], best[0] / 2.0


DIAGNOSTICS = "return window.RBY1Show.diagnostics();"
WATCH_AUDIO_CALLS = """
// what the page really asks of the audio output, whatever it reports
window.audioCalls = {start: [], stop: 0};
const start = AudioBufferSourceNode.prototype.start;
const stop = AudioBufferSourceNode.prototype.stop;
AudioBufferSourceNode.prototype.start = function (...args) {
  // the page time at which the page's own mapping says this sample leaves the audio device
  const mapping = window.RBY1Show.diagnostics().audio.mapping;
  const device = mapping ? mapping.performance_time + 1000 * (args[0] - mapping.context_time) : null;
  window.audioCalls.start.push({args, duration: this.buffer.duration, current: this.context.currentTime, device});
  return start.apply(this, args);
};
AudioBufferSourceNode.prototype.stop = function (...args) {
  window.audioCalls.stop += 1;
  return stop.apply(this, args);
};
"""
MAPPING_CASES = """
// five reads 100 ms apart; the audio time of read i lags the audio clock by late[i] seconds
const late = [0.004, 0.0, 0.021, 0.010, 0.016];
const reads = late.map((lag, i) => ({
  context: 10 + 0.1 * i - lag, performance: 5000 + 100 * i, current: 10.03 + 0.1 * i - lag, now: 5030 + 100 * i,
}));
const silent = reads.map((read) => ({...read, context: 0, performance: 0}));
const show = window.RBY1Show;
const pairs = show.mappingFromReads(reads, 0.05);
// a browser whose pairs are right: the pair's sample is the one that leaves the device at the pair's page time,
// which is 40 ms after it was the audio clock's; the reads above only shift both values (they carry nothing)
const delayed = reads.map((read) => ({...read, context: read.context - 0.04}));
const carrying = show.mappingFromReads(delayed, 0.05);
// a clock that moves in steps of 16.7 ms, one that moves all the time, and one that stands
const stepped = () => Math.floor(performance.now() / (100 / 6)) * (100 / 6);
let count = 0;
return {
  pairs,
  when: show.audioTimeAt(7000, pairs),
  fallback: show.mappingFromReads(silent, 0.05),
  few: show.mappingFromReads(reads.slice(0, 2), 0.05),
  none: show.mappingFromReads([], 0.05),
  carrying,
  note: {
    shifted: show.timestampsWithoutLatency(pairs, 0.04),
    carrying: show.timestampsWithoutLatency(carrying, 0.04),
    small: show.timestampsWithoutLatency(pairs, 0.002),
    unknown: show.timestampsWithoutLatency(pairs, null),
    fallback: show.timestampsWithoutLatency(show.mappingFromReads(silent, 0.05), 0.04),
  },
  steps: {
    coarse: show.measureTimerStep(stepped),
    fine: show.measureTimerStep(() => (count += 0.25)),
    standing: show.measureTimerStep(() => 5, 80),
  },
};
"""
WATCH_OUTPUT_QUESTIONS = """
// every question the page puts to the audio output from here on. The answers are made up here, without the
// browser's own: the count is what matters, and the browser's own answer is the one that can make it wait
window.outputAsked = {latency: 0, timestamp: 0};
Object.defineProperty(AudioContext.prototype, "outputLatency", {
  configurable: true,
  get() {
    window.outputAsked.latency += 1;
    return 0.02;
  },
});
AudioContext.prototype.getOutputTimestamp = function () {
  window.outputAsked.timestamp += 1;
  return {contextTime: this.currentTime, performanceTime: performance.now()};
};
"""
OUTPUT_CASES = """
const show = window.RBY1Show;
const agents = {
  firefox: "Mozilla/5.0 (X11; Linux x86_64; rv:162.0) Gecko/20100101 Firefox/162.0",
  firefox_windows: "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:140.0) Gecko/20100101 Firefox/140.0",
  chrome: "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/140.0.0.0 Safari/537.36",
  edge: "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/140.0.0.0"
    + " Safari/537.36 Edg/140.0.0.0",
  safari: "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0"
    + " Safari/605.1.15",
  here: navigator.userAgent,
};
// a context that answers, one that must not be asked, and one of a browser that knows neither question
const answering = {
  currentTime: 12.5,
  outputLatency: 0.021,
  getOutputTimestamp: () => ({contextTime: 12.46, performanceTime: 5000}),
};
const untouchable = {
  currentTime: 12.5,
  get outputLatency() {
    throw new Error("asked");
  },
  getOutputTimestamp() {
    throw new Error("asked");
  },
};
const before = performance.now();
const quiet = show.readOutput(untouchable, false);
const after = performance.now();
// five reads of the two clocks 100 ms apart, the audio clock lagging as it does within an audio block
const late = [0.004, 0.0, 0.021, 0.010, 0.016];
const clocks = late.map((lag, i) => {
  const read = {current: 10.03 + 0.1 * i - lag, now: 5030 + 100 * i, latency: null, clocks: true};
  return {...read, context: read.current, performance: read.now};
});
const asked = clocks.map((read) => ({...read, clocks: false}));
const clockMapping = show.mappingFromReads(clocks, 0);
const askedMapping = show.mappingFromReads(asked, 0);
return {
  asks: Object.fromEntries(Object.entries(agents).map(([name, agent]) => [name, show.asksOutput(agent)])),
  answered: show.readOutput(answering, true),
  unknown: show.readOutput({currentTime: 3}, true),
  quiet,
  quiet_within: quiet.now >= before && quiet.now <= after,
  clock_mapping: clockMapping,
  asked_mapping: askedMapping,
  when: [show.audioTimeAt(7000, clockMapping), show.audioTimeAt(7000, askedMapping)],
  note: {
    clocks: show.latencyNote(clockMapping, null),
    shifted: show.latencyNote(askedMapping, 0.04),
    small: show.latencyNote(askedMapping, 0.002),
    none: show.latencyNote(null, null),
  },
};
"""
STORAGE_CASES = """
// a storage that works, and the ways in which a browser's can fail to take a value
const working = () => {
  const kept = new Map();
  return {
    setItem: (key, value) => void kept.set(key, String(value)),
    getItem: (key) => (kept.has(key) ? kept.get(key) : null),
    removeItem: (key) => void kept.delete(key),
    kept,
  };
};
const refusing = (name) => () => {
  throw new DOMException("refused", name);
};
const used = working();
const keeps = window.RBY1Show.storageKeeps;
return {
  real: keeps(() => sessionStorage),
  // the question leaves nothing behind
  real_keys: Object.keys(sessionStorage),
  working: keeps(() => used),
  working_keys: Array.from(used.kept.keys()),
  none: keeps(() => null),
  hidden: keeps(refusing("SecurityError")),
  full: keeps(() => ({...working(), setItem: refusing("QuotaExceededError")})),
  forgetful: keeps(() => ({...working(), setItem() {}})),
  unreadable: keeps(() => ({...working(), getItem: refusing("SecurityError")})),
};
"""
SNAPSHOT = """
const text = (selector) => {
  const element = document.querySelector(selector);
  return element ? element.textContent.trim().replace(/\\s+/g, " ") : null;
};
const off = (selector) => document.querySelector(selector).disabled;
return {
  language: document.documentElement.lang,
  show_state: document.body.dataset.showState,
  stop: text("#stop-all .stop-label"),
  stop_note: text("#stop-note"),
  stop_disabled: off("#stop-all"),
  connection: text("#connection"),
  connected: document.body.dataset.connected,
  stream_lost: document.querySelector("#stream-lost").hidden ? null : text("#stream-lost"),
  page_role: document.querySelector("#page-role").hidden ? null : text("#page-role"),
  page_clock: text("#console-clock"),
  fatal: document.querySelector("#fatal").hidden ? null : text("#fatal"),
  banners: Array.from(document.querySelectorAll(".banner"), (item) => item.textContent),
  alarms: Array.from(document.querySelectorAll(".banner-alarm"), (item) => item.textContent),
  audio_hidden: document.querySelector("#audio-step").hidden,
  audio: document.querySelector("#audio-step").dataset.audio,
  music: document.querySelector("#audio-step").dataset.music,
  audio_status: text("#audio-status"),
  audio_numbers: text("#audio-numbers"),
  audio_note: document.querySelector("#audio-note").hidden ? null : text("#audio-note"),
  audio_warning: document.querySelector("#audio-warning").hidden ? null : text("#audio-warning"),
  audio_button: text("#audio-enable"),
  arm_disabled: off("#arm"),
  go_disabled: off("#go"),
  disarm_disabled: off("#disarm"),
  show_hint: text("#show-hint"),
  show_message: document.querySelector("#show-message").hidden ? null : text("#show-message"),
  problems: Array.from(document.querySelectorAll("#show-problems li"), (item) => item.textContent),
  loud_problems: Array.from(document.querySelectorAll("#show-problems li.loud"), (item) => item.textContent),
  clock: text("#clock"),
  clock_stale: document.querySelector("#clock").dataset.stale,
  clock_note: text("#clock-note"),
  show_panel_opacity: getComputedStyle(document.querySelector("#show-step .show-row")).opacity,
  stop_result: document.querySelector("#stop-result").hidden ? null : text("#stop-result"),
  last_stop: document.querySelector("#last-stop").hidden ? null : text("#last-stop"),
  robots: Object.fromEntries(Array.from(document.querySelectorAll(".robot"), (card) => [card.dataset.robot, {
    state: card.dataset.state,
    ready: card.dataset.ready,
    stop: card.dataset.stop,
    stop_text: card.querySelector(".robot-stop").hidden ? null : card.querySelector(".robot-stop").textContent,
    problems: Array.from(card.querySelectorAll(".problems li"), (item) => item.textContent),
    loud_problems: Array.from(card.querySelectorAll(".problems li.loud"), (item) => item.textContent),
    message: card.querySelector(".message").hidden ? null : card.querySelector(".message").textContent,
    link: card.querySelector(".f-link").textContent,
    result: card.querySelector(".f-result").textContent,
    opacity: getComputedStyle(card).opacity,
    chip: card.querySelector(".robot-state").textContent,
    hint: card.querySelector(".robot-hint").textContent,
    question: card.querySelector(".question").hidden ? null : card.querySelector(".question").textContent,
    hardware: card.querySelector(".f-hardware").textContent,
    prepare_disabled: card.querySelector(".robot-prepare").disabled,
    check_disabled: card.querySelector(".robot-check").disabled,
    ticks: Array.from(card.querySelectorAll(".tick input"), (box) => box.checked),
  }])),
  result_hidden: document.querySelector("#result-step").hidden,
  sync_head: Array.from(document.querySelectorAll("#sync-table thead th"), (cell) => cell.textContent),
  sync: Object.fromEntries(Array.from(document.querySelectorAll("#sync-rows tr"),
    (row) => [row.dataset.robot, Array.from(row.cells, (cell) => cell.textContent)])),
  result_audio: text("#result-audio"),
};
"""


def look(browser: Browser) -> dict:
    return browser.execute(SNAPSHOT)


def shoot(browser: Browser, name: str, selector: str | None = None) -> None:
    """A picture of the page for a person, if pictures are asked for; ``selector`` is brought into view first."""
    shots = os.environ.get(SCREENSHOT_VARIABLE)
    if not shots:
        return
    if selector:
        browser.execute("document.querySelector(arguments[0]).scrollIntoView({block: 'center'});", selector)
    else:
        browser.execute("window.scrollTo(0, 0);")
    browser.screenshot(Path(shots) / f"{name}.png")


def page_state(browser: Browser, wanted: str) -> None:
    browser.wait_for("return document.body.dataset.showState === arguments[0];", wanted, timeout=WAIT, what=wanted)


def open_page(browser: Browser, stage: Stage, online: int | None = None) -> None:
    """Load the page of a stage and wait for its robots (``online`` of them answer and are idle)."""
    browser.get(stage.console.url)
    count = len(stage.agents) if online is None else online
    browser.wait_for(
        "return document.querySelectorAll('.robot').length === arguments[0]"
        " && document.querySelectorAll('.robot[data-state=IDLE]').length === arguments[1];",
        len(stage.agents),
        count,
        timeout=WAIT,
        what="the robots",
    )


def enable_audio(browser: Browser) -> None:
    browser.wait_for("return document.querySelector('#audio-step').dataset.audio === 'decoded';", timeout=WAIT)
    browser.click("#audio-enable")
    browser.wait_for("return document.querySelector('#audio-step').dataset.audio === 'enabled';", timeout=WAIT)
    browser.wait_for("return window.RBY1Show.diagnostics().audio.mapping !== null;", timeout=WAIT, what="a mapping")


def prepare_all(browser: Browser, stage: Stage, armable: bool = True) -> None:
    """Tick and hold Prepare for every robot, as the operator does, and wait for the show to be READY; with
    ``armable`` also for the Arm button."""
    for name, agent in stage.agents.items():
        card = f'.robot[data-robot="{name}"]'
        browser.wait_for("return !document.querySelector(arguments[0]).disabled;", f"{card} .tick input", timeout=WAIT)
        for box in browser.find_all(f"{card} .tick input"):
            browser.click(box)
        browser.hold(f"{card} .robot-prepare", HOLD)
        wait_until(lambda agent=agent: agent.state == protocol.AGENT_READY, f"{name} READY")
    page_state(browser, "READY")
    if armable:
        browser.wait_for("return !document.querySelector('#arm').disabled;", timeout=WAIT, what="Arm enabled")


def arm_and_go(browser: Browser, stage: Stage) -> None:
    """Hold Arm, hold GO and wait until every robot dances."""
    browser.hold("#arm", HOLD)
    page_state(browser, "ARMED")
    browser.wait_for("return !document.querySelector('#go').disabled;", timeout=WAIT, what="GO enabled")
    browser.hold("#go", HOLD)
    page_state(browser, "RUNNING")
    wait_until(lambda: all(agent.state == protocol.AGENT_DANCING for agent in stage.agents.values()), "the dance")


def leave(browser: Browser) -> None:
    """Take the browser off the stage's page, so that it does not hold the next test's console attached."""
    browser.get("about:blank")


def reload(browser: Browser) -> None:
    """Load the page again as the browser's reload button does."""
    browser._command("POST", "/refresh", {})


def this_tab(browser: Browser) -> str:
    return browser._command("GET", "/window")


def open_tab(browser: Browser) -> str:
    """Open a new, empty tab and make it the one the browser's commands go to; returns its handle."""
    handle = browser._command("POST", "/window/new", {"type": "tab"})["handle"]
    switch_tab(browser, handle)
    return handle


def switch_tab(browser: Browser, handle: str) -> None:
    browser._command("POST", "/window", {"handle": handle})


def close_tab(browser: Browser, handle: str, then: str) -> None:
    """Close the tab ``handle`` as a person does, and go on in the tab ``then``."""
    switch_tab(browser, handle)
    browser._command("DELETE", "/window")
    switch_tab(browser, then)


def one_tab(browser: Browser) -> None:
    """Leave the browser with one tab for the next test, whatever state a test left it in."""
    try:
        handles = browser._command("GET", "/window/handles")
        for handle in handles[1:]:
            switch_tab(browser, handle)
            browser._command("DELETE", "/window")
        switch_tab(browser, handles[0])
        leave(browser)
    except WebDriverError:
        # a browser that cannot be tidied is not handed to the next test
        browser.close()
        browser.start()


def heartbeat_gap(agent: FakeAgent, since: float) -> float:
    """The longest time the agent heard no heartbeat, from its clock time ``since`` until now [s]."""
    times = [request.received for request in agent.received(protocol.PATH_HEARTBEAT) if request.status == 200]
    times = [since, *(time for time in times if time > since), agent.now()]
    return max(later - earlier for earlier, later in zip(times, times[1:], strict=False))


@pytest.fixture(scope="module")
def stage(tmp_path_factory):
    made = Stage(tmp_path_factory.mktemp("show_ui"))
    yield made
    made.close()


@pytest.fixture(scope="module")
def browser():
    reason = unavailable_reason()
    if reason:
        pytest.skip(f"the page's browser tests need geckodriver and Firefox: {reason}")
    made = Browser()
    try:
        made.start()
    except BrowserUnavailable as error:
        pytest.skip(str(error))
    # asked here, in the empty document of the start: no page of a test gets the probe's audio context
    made.sound_problem()
    yield made
    made.close()


def need_sound(browser: Browser) -> None:
    """Skip a test whose page plays music where this browser plays no sound: the page cannot enable its audio
    there, and no step after that one can be seen."""
    problem = browser.sound_problem()
    if problem:
        pytest.skip(f"the page's tests with music need a Firefox that plays sound: {problem}")


def test_a_test_with_music_is_skipped_where_the_browser_plays_no_sound():
    class Mute:
        def sound_problem(self):
            return "after 5 s its AudioContext is suspended at 0 s and the promise of resume() is not settled"

    class Playing:
        def sound_problem(self):
            return None

    with pytest.raises(pytest.skip.Exception, match="need a Firefox that plays sound: after 5 s its AudioContext"):
        need_sound(Mute())
    need_sound(Playing())


def test_a_browser_that_may_not_play_is_told_from_one_that_does():
    """A Firefox that is not allowed to start audio leaves the context suspended and the promise of ``resume()``
    open: the probe says so. The question is put once per browser."""
    reason = unavailable_reason()
    if reason:
        pytest.skip(f"the page's browser tests need geckodriver and Firefox: {reason}")
    try:
        with Browser(prefs={"media.autoplay.default": 5}) as mute:
            problem = mute.sound_problem(wait=1.0)
            assert (
                problem == "after 1 s its AudioContext is suspended at 0 s and the promise of resume() is not settled"
            )
            mute.execute_async = None
            assert mute.sound_problem() == problem
    except BrowserUnavailable as error:
        pytest.skip(str(error))


@pytest.fixture(autouse=True)
def a_browser_that_answers(request):
    """A browser whose page stands still answers nothing that follows either (one way into that state is told at
    ``asksOutput`` in show.js): the test that met it fails, and the next one gets a new browser."""
    if "browser" in request.fixturenames:
        shared = request.getfixturevalue("browser")
        if shared.hung:
            shared.close()
            shared.start()


def test_a_browser_that_gives_no_answer_is_given_up_at_once():
    """A command without an answer costs its time once, and names what happened; nothing waits behind it."""
    with socket.socket() as silent:
        silent.bind(("127.0.0.1", 0))
        silent.listen(4)
        browser = Browser()
        browser._base, browser._session = f"http://127.0.0.1:{silent.getsockname()[1]}", "session"
        browser._answer_timeout = 0.3
        with pytest.raises(BrowserHung, match="no answer to GET /title in 0.3 s"):
            browser._command("GET", "/title")
        began = time.monotonic()
        with pytest.raises(BrowserHung, match="an earlier command"):
            browser._command("GET", "/title")
        assert browser.hung and time.monotonic() - began < 0.1
        browser._session = None


@pytest.fixture(scope="module")
def journey(stage, browser):
    """One operator's session with the page, played once; what was seen at each step, by the step's name."""
    need_sound(browser)
    seen: dict = {}
    console, conductor, agents = stage.console, stage.conductor, stage.agents

    # -- an address without the token, and one with a wrong token
    browser.get(f"http://127.0.0.1:{console.port}/")
    seen["no_token"] = browser.wait_for("return !document.querySelector('#fatal').hidden;", what="no token") and look(
        browser
    )
    browser.get(f"http://127.0.0.1:{console.port}/?token={'0' * 32}")
    browser.wait_for("return !document.querySelector('#fatal').hidden;", timeout=WAIT, what="refused token")
    seen["wrong_token"] = look(browser)
    seen["pages_without_token"] = console.pages.count

    # -- another page controls the show: this one watches, and takes over when the other one is gone
    other = OtherPage(console)
    try:
        wait_until(lambda: console.pages.count == 1, "the other page")
        browser.get(console.url)
        browser.wait_for("return document.querySelectorAll('.robot[data-state=IDLE]').length === 2;", timeout=WAIT)
        seen["watching"] = look(browser)
    finally:
        other.close()
    browser.wait_for("return document.querySelectorAll('.banner').length === 1;", timeout=WAIT, what="the control")

    # -- the page
    browser.wait_for("return document.querySelectorAll('.robot[data-state=IDLE]').length === 2;", timeout=WAIT)
    browser.wait_for("return document.querySelector('#audio-step').dataset.audio === 'decoded';", timeout=WAIT)
    seen["setup"] = look(browser)
    seen["mapping_cases"] = browser.execute(MAPPING_CASES)
    seen["storage_cases"] = browser.execute(STORAGE_CASES)
    seen["output_cases"] = browser.execute(OUTPUT_CASES)
    browser.execute(WATCH_OUTPUT_QUESTIONS)
    seen["tab_storage"] = browser.execute(DIAGNOSTICS)["tab_storage"]
    browser.execute(WATCH_AUDIO_CALLS)
    shoot(browser, "01_setup")

    # -- the language
    browser.click('.language[data-language="ko"]')
    seen["korean"] = look(browser)
    shoot(browser, "02_setup_korean")
    browser.click('.language[data-language="en"]')
    seen["english"] = look(browser)

    # -- the music
    browser.click("#audio-enable")
    browser.wait_for("return document.querySelector('#audio-step').dataset.audio === 'enabled';", timeout=WAIT)
    seen["audio_enabled"] = look(browser)
    seen["audio_enabled_diagnostics"] = browser.execute(DIAGNOSTICS)

    # -- the venue's sound delay and the calibration click, with two output trims and a late bias in its field
    browser.type("#venue-bias", str(round(1000 * LATE_BIAS)))
    browser.execute(
        """
        window.flashTimes = [];
        const flash = document.querySelector("#flash");
        new MutationObserver(() => {
          if (flash.classList.contains("flash-on")) window.flashTimes.push(performance.now());
        }).observe(flash, {attributes: true, attributeFilter: ["class"]});
        """
    )
    seen["clicks"] = {}
    for trim in (OTHER_TRIM, OUTPUT_TRIM):
        # the field is typed while no click is planned: a field that is empty for a moment counts as no trim
        browser.type("#venue-trim", str(round(1000 * trim)))
        browser.execute("window.audioCalls.start = []; window.flashTimes = [];")
        browser.click("#calibration-toggle")
        browser.wait_for(
            "return window.audioCalls.start.length >= 2 && window.flashTimes.length >= 1;",
            timeout=WAIT,
            what="calibration clicks and a flash",
        )
        seen["calibration"] = browser.execute(DIAGNOSTICS)["calibration"]
        seen["clicks"][trim] = browser.execute("return window.audioCalls.start;")
        seen["flash_times"] = browser.execute("return window.flashTimes;")
        seen["calibration_status"] = browser.text("#calibration-status")
        shoot(browser, "03_calibration", "#calibration")
        browser.click("#calibration-toggle")
    seen["venue_typed"] = look(browser)
    seen["calibration_after"] = browser.execute(DIAGNOSTICS)["calibration"]
    browser.execute("window.audioCalls.start = [];")
    browser.click("#venue-save-calibrated")
    wait_until(lambda: load_venue(stage.preset.venue_path).is_calibrated, "the stored venue")
    seen["venue_file"] = load_venue(stage.preset.venue_path)
    browser.wait_for("return document.querySelectorAll('.banner').length === 0;", timeout=WAIT, what="no banner")
    seen["venue_saved"] = look(browser)

    # -- Prepare: two ticks and a hold, per robot
    seen["before_ticks"] = look(browser)
    for name in agents:
        card = f'.robot[data-robot="{name}"]'
        for box in browser.find_all(f"{card} .tick input"):
            browser.click(box)
        if name == "left":
            seen["after_ticks"] = look(browser)
            # a press that is let go too early does nothing
            browser.hold(f"{card} .robot-prepare", 0.3)
            time.sleep(0.3)
            seen["after_short_press"] = (look(browser), len(agents["left"].received(protocol.PATH_PREPARE)))
        browser.hold(f"{card} .robot-prepare", HOLD)
        wait_until(lambda agent=agents[name]: agent.state == protocol.AGENT_READY, f"{name} READY")
    page_state(browser, "READY")
    browser.wait_for("return !document.querySelector('#arm').disabled;", timeout=WAIT, what="Arm enabled")
    seen["ready"] = look(browser)
    seen["prepares"] = {name: len(agent.received(protocol.PATH_PREPARE)) for name, agent in agents.items()}
    shoot(browser, "04_ready")

    # -- the sound devices of the PC change: the show is not armed before the audio was enabled again
    browser.execute("navigator.mediaDevices.dispatchEvent(new Event('devicechange'));")
    browser.wait_for("return document.querySelector('#audio-step').dataset.audio === 're_enable';", timeout=WAIT)
    seen["device_changed"] = look(browser)
    browser.click("#audio-enable")
    browser.wait_for("return document.querySelector('#audio-step').dataset.audio === 'enabled';", timeout=WAIT)
    browser.wait_for("return window.RBY1Show.diagnostics().audio.mapping !== null;", timeout=WAIT, what="a mapping")
    browser.wait_for("return !document.querySelector('#arm').disabled;", timeout=WAIT, what="Arm enabled again")
    seen["audio_enabled_again"] = look(browser)

    # -- a key that is held down repeats: the repeats of Enter begin no hold
    arms = {name: len(agent.received(protocol.PATH_ARM)) for name, agent in agents.items()}
    browser.execute(
        "const arm = document.querySelector('#arm'); arm.focus();"
        "arm.dispatchEvent(new KeyboardEvent('keydown', {key: 'Enter', repeat: true, bubbles: true}));"
    )
    time.sleep(HOLD)
    seen["after_repeated_enter"] = (
        look(browser),
        {name: len(agent.received(protocol.PATH_ARM)) - arms[name] for name, agent in agents.items()},
        browser.execute("return document.querySelector('#arm').classList.contains('holding');"),
    )
    browser.execute("document.querySelector('#arm').dispatchEvent(new KeyboardEvent('keyup', {key: 'Enter'}));")

    # -- Arm and GO
    browser.hold("#arm", HOLD)
    page_state(browser, "ARMED")
    seen["armed"] = look(browser)
    seen["armed_agents"] = {name: agent.state for name, agent in agents.items()}
    shoot(browser, "05_armed", "#show-step")
    browser.wait_for("return !document.querySelector('#go').disabled;", timeout=WAIT, what="GO enabled")
    browser.hold("#go", HOLD)
    page_state(browser, "COUNTDOWN")
    wait_until(lambda: (conductor.show_log() or {}).get("audio", {}).get("scheduled"), "the page's confirmation")
    seen["countdown"] = look(browser)
    seen["countdown_state"] = conductor.state()
    seen["countdown_log"] = conductor.show_log()
    seen["countdown_diagnostics"] = browser.execute(DIAGNOSTICS)
    seen["page_clock"] = page_clock(browser)
    seen["countdown_calls"] = browser.execute("return window.audioCalls;")
    seen["go"] = {name: agent.received(protocol.PATH_GO) for name, agent in agents.items()}
    shoot(browser, "06_countdown", "#show-step")

    # -- the show runs: the robots dance and the song plays. The show runs from the first robot's start; the
    # other one starts a little later
    page_state(browser, "RUNNING")
    browser.wait_for("return document.querySelector('#audio-step').dataset.music === 'playing';", timeout=WAIT)
    wait_until(lambda: all(agent.state == protocol.AGENT_DANCING for agent in agents.values()), "both robots dance")
    seen["running"] = look(browser)
    seen["running_diagnostics"] = browser.execute(DIAGNOSTICS)
    seen["running_agents"] = {name: agent.state for name, agent in agents.items()}
    shoot(browser, "07_running", "#show-step")

    # -- STOP ALL with the space bar; the focus is still on the GO button
    seen["stops_before"] = {name: len(agent.received(protocol.PATH_STOP)) for name, agent in agents.items()}
    browser.press(KEY_SPACE)
    wait_until(lambda: stage.show_state() == protocol.CONDUCTOR_FINISHED, "the stopped show")
    wait_until(lambda: all(agent.received(protocol.PATH_STOP) for agent in agents.values()), "the agents' stops")
    page_state(browser, "FINISHED")
    browser.wait_for("return !document.querySelector('#stop-result').hidden;", timeout=WAIT, what="the stop's answer")
    seen["stopped"] = look(browser)
    seen["stopped_diagnostics"] = browser.execute(DIAGNOSTICS)
    seen["stopped_calls"] = browser.execute("return window.audioCalls;")
    seen["stopped_agents"] = {name: (agent.state, agent.stop_cause) for name, agent in agents.items()}
    seen["go_after_stop"] = {name: len(agent.received(protocol.PATH_GO)) for name, agent in agents.items()}
    shoot(browser, "08_stopped")

    # -- the table of the show
    browser.wait_for(
        "return !document.querySelector('#result-step').hidden"
        " && document.querySelectorAll('#sync-rows tr').length === 2"
        " && !document.querySelector('#result-outcome').textContent.includes('arriving');",
        timeout=WAIT,
        what="the table of the show",
    )
    seen["result"] = look(browser)

    def music_stops() -> list[dict]:
        return [entry for entry in conductor.show_log()["audio"]["log"] if entry.get("kind") == "stopped"]

    seen["music_stops"] = wait_until(music_stops, "the page's log of the stopped music")
    seen["final_log"] = conductor.show_log()
    seen["output_asked"] = browser.execute("return window.outputAsked;")
    shoot(browser, "09_result", "#result-step")

    # -- Esc is the other stop key, in every state
    stops = {name: len(agent.received(protocol.PATH_STOP)) for name, agent in agents.items()}
    browser.click("#stop-result button")
    seen["stop_answer_dismissed"] = look(browser)
    browser.press(KEY_ESCAPE)
    wait_until(
        lambda: all(len(agent.received(protocol.PATH_STOP)) > stops[name] for name, agent in agents.items()),
        "the stops of the Esc key",
    )
    browser.wait_for(
        "return document.querySelector('#stop-result').textContent.includes('delivered');",
        timeout=WAIT,
        what="the answer to the second stop",
    )
    seen["after_escape"] = look(browser)
    return seen


def test_the_page_needs_the_token_of_the_printed_address(journey):
    assert "no token" in journey["no_token"]["fatal"]
    assert journey["no_token"]["robots"] == {}
    assert "refuses this page's token" in journey["wrong_token"]["fatal"]
    assert journey["wrong_token"]["robots"] == {} and journey["wrong_token"]["show_state"] == ""
    # neither page became a page of the show
    assert journey["pages_without_token"] == 0
    # the stop button is there even then
    assert journey["no_token"]["stop"] == "STOP ALL" and journey["no_token"]["stop_disabled"] is False


def test_a_page_that_does_not_control_the_show_can_only_watch_and_stop(journey):
    watching = journey["watching"]
    assert watching["page_role"] == "another page controls the show: this one can watch and stop"
    assert any("Another page controls the show" in banner for banner in watching["banners"])
    for robot in watching["robots"].values():
        assert robot["check_disabled"] and robot["prepare_disabled"]
    assert watching["arm_disabled"] and watching["go_disabled"] and watching["stop_disabled"] is False
    # the other page left: this one controls
    assert journey["setup"]["page_role"] == "this page controls the show"
    assert not any("Another page" in banner for banner in journey["setup"]["banners"])
    assert all(robot["check_disabled"] is False for robot in journey["setup"]["robots"].values())


def test_the_page_shows_the_robots_as_the_console_reports_them(journey):
    setup = journey["setup"]
    assert setup["show_state"] == "SETUP" and setup["connection"] == "connected to the console"
    assert set(setup["robots"]) == {"left", "right"}
    assert setup["robots"]["left"]["state"] == "IDLE" and setup["robots"]["left"]["ready"] == "false"
    assert setup["robots"]["left"]["hardware"].startswith("v1.2")
    assert setup["robots"]["right"]["hardware"].startswith("v1.3")
    assert any("left: not prepared" in problem for problem in setup["problems"])
    assert any("not calibrated" in banner for banner in setup["banners"])
    assert setup["clock"] == "T−--.-"
    # a prepared robot waits with the question of its dance process, shown word for word
    assert journey["ready"]["robots"]["left"]["question"] == "The dance process asks: “Start the dance?”"
    assert journey["ready"]["robots"]["left"]["ready"] == "true"
    assert journey["ready"]["robots"]["left"]["hint"].startswith("✓ ready for the show")


def test_the_language_switch_changes_every_text(journey):
    assert journey["setup"]["language"] == "en" and journey["setup"]["stop"] == "STOP ALL"
    korean = journey["korean"]
    assert korean["language"] == "ko" and korean["stop"] == "전체 정지"
    assert "비상 정지가 아닙니다" in korean["stop_note"]
    assert korean["connection"] == "콘솔에 연결됨"
    assert any("준비되지 않음" in problem for problem in korean["problems"])
    assert korean["robots"]["left"]["hint"] == "준비되지 않음"
    assert korean["robots"]["left"]["hardware"] == "v1.2 (기대값: 제한 없음)"
    assert korean["robots"]["left"]["state"] == "IDLE"
    english = journey["english"]
    assert english["language"] == "en" and english["stop"] == "STOP ALL"
    assert english["problems"] == journey["setup"]["problems"]


def test_arm_waits_for_the_audio_and_the_stop_never_does(journey):
    setup = journey["setup"]
    assert setup["audio_hidden"] is False and setup["audio"] == "decoded"
    assert "Song decoded (0:08, " in setup["audio_status"] and "Press Enable audio" in setup["audio_status"]
    assert any("Music: press Enable audio" in problem for problem in setup["problems"])
    enabled = journey["audio_enabled"]
    assert enabled["audio"] == "enabled" and not any("Music:" in problem for problem in enabled["problems"])
    diagnostics = journey["audio_enabled_diagnostics"]["audio"]
    assert diagnostics["ready"] is True and diagnostics["context_state"] == "running"
    assert f"audio clock {diagnostics['sample_rate']} Hz" in enabled["audio_numbers"]
    assert "(shown, not used)" in enabled["audio_numbers"]
    for step in ("no_token", "setup", "audio_enabled", "ready", "armed", "countdown", "running", "stopped", "result"):
        assert journey[step]["stop_disabled"] is False, step


def test_a_changed_sound_device_asks_for_the_audio_to_be_enabled_again(journey):
    changed = journey["device_changed"]
    assert journey["ready"]["arm_disabled"] is False
    assert changed["show_state"] == "READY" and changed["arm_disabled"] is True
    assert changed["audio"] == "re_enable" and changed["audio_button"] == "Enable audio again"
    assert "sound devices of this PC changed" in changed["audio_warning"]
    assert changed["problems"] == ["✗ Music: press Enable audio"]
    again = journey["audio_enabled_again"]
    assert again["audio"] == "enabled" and again["audio_warning"] is None
    assert again["problems"] == [] and again["arm_disabled"] is False


def test_the_output_mapping_takes_the_middle_pair_and_falls_back_without_pairs(journey):
    cases = journey["mapping_cases"]
    # the pair in the middle of the five is the one that lags by 10 ms
    pairs = cases["pairs"]
    assert pairs["method"] == "output_timestamp" and pairs["reads"] == 5
    assert pairs["context_time"] == pytest.approx(10.29) and pairs["performance_time"] == 5300
    assert pairs["spread_ms"] == pytest.approx(21.0)
    assert "latency_subtracted" not in pairs
    # when = context_time + (target - performance_time) / 1000
    assert cases["when"] == pytest.approx(10.29 + (7000 - 5300) / 1000.0)
    # no pairs: the freshest currentTime, and the sample that leaves the device then is one latency older
    fallback = cases["fallback"]
    assert fallback["method"] == "fallback" and fallback["latency_subtracted"] == 0.05
    assert fallback["context_time"] == pytest.approx(10.13 - 0.05) and fallback["performance_time"] == 5130
    assert cases["few"]["method"] == "fallback" and cases["none"] is None


def test_the_page_measures_the_delay_its_output_timestamps_carry(journey):
    """Firefox only shifts both values of a pair, so its pairs carry no device delay; a browser whose pairs are
    right carries it. The page measures which it is, logs it, and says so when the delay is left out."""
    cases = journey["mapping_cases"]
    assert cases["pairs"]["carried_s"] == pytest.approx(0.0, abs=1e-9)
    assert cases["carrying"]["carried_s"] == pytest.approx(0.040, abs=1e-9)
    assert cases["fallback"]["carried_s"] is None
    # the mapping itself is not changed by what was measured
    assert cases["carrying"]["context_time"] == pytest.approx(cases["pairs"]["context_time"] - 0.04)
    assert cases["note"] == {"shifted": True, "carrying": False, "small": False, "unknown": False, "fallback": False}

    # this browser is a Firefox, which the page does not ask: its pairs are the two clocks, they carry nothing by
    # their making, no output latency is known, and the page says what that means for the venue
    audio = journey["countdown_diagnostics"]["audio"]
    assert audio["mapping"]["method"] == "clocks" and audio["mapping"]["carried_s"] == 0.0
    assert audio["output_latency"] is None
    assert journey["armed"]["audio_note"] == language_strings("en")["audio.latency_note.clocks"]
    assert "calibrated with this browser and this sound device" in journey["armed"]["audio_note"]
    # what the page reported with its schedule, and what the console's table made of it
    scheduled = journey["countdown_log"]["audio"]["scheduled"]
    assert scheduled["carried_s"] == scheduled["mapping"]["carried_s"] == 0.0 and scheduled["output_latency"] is None
    sync = journey["final_log"]["sync"]["audio"]
    assert sync["carried_s"] == 0.0 and sync["output_latency_s"] is None
    assert journey["result"]["result_audio"].endswith(language_strings("en")["result.audio.unknown"])


def test_a_firefox_is_never_asked_for_its_output_latency_or_its_output_timestamps(journey):
    """In Firefox both questions can stop the page for good, STOP ALL with it (the reason is told at ``asksOutput``
    in show.js). The page tells a Firefox by its name and reads the two clocks itself there, which is all a
    Firefox pair holds; every other browser is asked as before."""
    cases = journey["output_cases"]
    assert cases["asks"] == {
        "firefox": False,
        "firefox_windows": False,
        "chrome": True,
        "edge": True,
        "safari": True,
        "here": False,
    }
    # a browser that is asked: its pair, its two clocks and its output latency
    answered = cases["answered"]
    assert (answered["context"], answered["performance"], answered["current"]) == (12.46, 5000, 12.5)
    assert answered["latency"] == 0.021 and answered["clocks"] is False
    # one that knows neither question leaves the pair empty, and the mapping falls back
    unknown = cases["unknown"]
    assert (unknown["context"], unknown["performance"], unknown["latency"]) == (None, None, None)
    # one that is not asked: the two clocks as they were read, and not a word to the context
    quiet = cases["quiet"]
    assert quiet["clocks"] is True and quiet["latency"] is None and cases["quiet_within"] is True
    assert (quiet["context"], quiet["performance"]) == (quiet["current"], quiet["now"]) == (12.5, quiet["now"])

    # pairs of the two clocks give the mapping the pairs of a Firefox gave: the same middle pair, the same line
    clocks, asked = cases["clock_mapping"], cases["asked_mapping"]
    assert clocks["method"] == "clocks" and asked["method"] == "output_timestamp"
    assert {key: value for key, value in clocks.items() if key != "method"} == {
        key: value for key, value in asked.items() if key != "method"
    }
    assert clocks["carried_s"] == 0.0 and clocks["reads"] == 5 and clocks["spread_ms"] == pytest.approx(21.0)
    assert cases["when"][0] == cases["when"][1] == pytest.approx(10.32 + (7000 - 5330) / 1000.0)
    assert cases["note"] == {
        "clocks": "audio.latency_note.clocks",
        "shifted": "audio.latency_note",
        "small": None,
        "none": None,
    }

    # the whole session with a show and its music, from before Enable audio on: not one question
    assert journey["output_asked"] == {"latency": 0, "timestamp": 0}
    numbers = journey["armed"]["audio_numbers"]
    assert "output latency – (shown, not used)" in numbers and "mapping: audio clock against page clock" in numbers
    assert journey["audio_enabled_diagnostics"]["audio"]["output_timestamp"] is not None


def test_the_page_knows_the_step_of_its_own_clock(journey):
    """A round trip shorter than a step of ``performance.now()`` measures as zero: the page's knowledge of the
    console's clock is never better than half a step."""
    steps = journey["mapping_cases"]["steps"]
    assert steps["coarse"] == pytest.approx(100.0 / 6.0, abs=0.01)
    assert steps["fine"] == pytest.approx(0.25) and steps["standing"] == 80
    clock = journey["audio_enabled_diagnostics"]["console_clock"]
    assert 0.0 < clock["step_ms"] <= 5.0
    assert clock["uncertainty_s"] == pytest.approx(max(clock["rtt_s"] / 2.0, clock["step_ms"] / 2000.0))
    shown = re.fullmatch(r"page clock ±(\d+\.\d) ms", journey["audio_enabled"]["page_clock"])
    assert shown and float(shown.group(1)) >= round(clock["step_ms"] / 2.0, 1)
    # well within the gate of this show: nothing about the clock keeps it from being armed
    assert not any("clock" in problem for problem in journey["ready"]["problems"])


def test_the_venue_values_are_stored_through_the_page(journey):
    assert any("not saved" in banner for banner in journey["venue_typed"]["banners"])
    venue = journey["venue_file"]
    assert venue.output_trim == pytest.approx(OUTPUT_TRIM) and venue.late_bias == pytest.approx(LATE_BIAS)
    assert venue.is_calibrated
    assert journey["venue_saved"]["banners"] == []


def test_the_calibration_clicks_and_flashes_on_the_beat(journey):
    assert journey["calibration"]["running"] is True and journey["calibration"]["clicks"] >= 2
    assert journey["calibration_after"]["running"] is False
    clicks = journey["clicks"][OUTPUT_TRIM]
    assert len(clicks) == journey["calibration"]["clicks"]
    for click in clicks:
        # a short sound, sent to the audio output ahead of its time
        (when,) = click["args"]
        assert click["duration"] == pytest.approx(0.03, abs=0.001) and 0.05 < when - click["current"] < 1.0
    # the flash is drawn at the beat, which is a whole second of the page clock; the frame after it may be late
    for flash in journey["flash_times"]:
        assert flash % 1000.0 < 400.0, journey["flash_times"]


def test_the_calibration_click_is_sent_earlier_by_the_output_trim_alone(journey):
    """The operator moves the trim until click and flash meet. A click that also carried the late bias would make
    the trim take the bias up, and the show would then play without it."""
    assert journey["venue_typed"]["audio"] == "enabled" and LATE_BIAS != 0.0
    for trim, clicks in journey["clicks"].items():
        assert len(clicks) >= 2
        for click in clicks:
            # by the page's own mapping the click leaves the audio device `trim` before the beat, which is a
            # whole second of the page clock: a positive trim sends the sound earlier
            from_beat = (click["device"] + 500.0) % 1000.0 - 500.0
            assert from_beat == pytest.approx(-1000.0 * trim, abs=2.0), (trim, clicks)
    assert "sent 80 ms before the beat" in journey["calibration_status"]
    assert "late bias is not in the click" in journey["calibration_status"]


def test_prepare_needs_both_ticks_and_a_full_hold(journey):
    before = journey["before_ticks"]["robots"]
    assert all(robot["prepare_disabled"] and robot["ticks"] == [False, False] for robot in before.values())
    assert all(robot["check_disabled"] is False for robot in before.values())
    ticked = journey["after_ticks"]["robots"]
    assert ticked["left"]["prepare_disabled"] is False and ticked["left"]["ticks"] == [True, True]
    assert ticked["right"]["prepare_disabled"] is True
    short, prepares = journey["after_short_press"]
    assert prepares == 0 and short["robots"]["left"]["state"] == "IDLE"
    assert short["robots"]["left"]["ticks"] == [True, True]
    ready = journey["ready"]
    assert ready["show_state"] == "READY" and ready["arm_disabled"] is False and ready["go_disabled"] is True
    for robot in ready["robots"].values():
        # the ticks were the statement for that one Prepare
        assert robot["state"] == "READY" and robot["ticks"] == [False, False] and robot["prepare_disabled"]
    assert journey["prepares"] == {"left": 1, "right": 1}


def test_arm_and_go_follow_their_holds(journey):
    # the repeats of a key that stays down begin no hold
    after, arms, holding = journey["after_repeated_enter"]
    assert arms == {"left": 0, "right": 0} and after["show_state"] == "READY" and holding is False
    armed = journey["armed"]
    assert armed["show_state"] == "ARMED" and armed["arm_disabled"] is True
    assert journey["armed_agents"] == {"left": "ARMED", "right": "ARMED"}
    countdown = journey["countdown"]
    assert countdown["show_state"] == "COUNTDOWN" and countdown["go_disabled"] is True
    assert re.fullmatch(r"T−0\d\.\d", countdown["clock"]), countdown["clock"]
    running = journey["running"]
    assert running["show_state"] == "RUNNING" and re.fullmatch(r"T\+0\d\.\d", running["clock"])
    assert journey["running_agents"] == {"left": "DANCING", "right": "DANCING"}


def test_every_robot_is_given_t0_plus_its_start_offset(journey):
    state = journey["countdown_state"]
    t0 = state["show"]["t0"]
    for name, offset in START_OFFSETS.items():
        (go,) = journey["go"][name]
        agent_start = go.body["time"]
        uncertainty = go.body["info"]["clock_uncertainty_s"]
        # the fake agent knows its clock exactly; the console knew it to within the uncertainty it measured
        start_console = agent_start - AGENT_CLOCKS[name]
        assert start_console == pytest.approx(t0 + offset, abs=uncertainty + 1e-6), name
        assert uncertainty <= 0.010


def test_the_song_is_scheduled_for_t0_plus_late_bias_minus_output_trim(journey):
    state, log = journey["countdown_state"], journey["countdown_log"]
    t0 = state["show"]["t0"]
    target = t0 + LATE_BIAS - OUTPUT_TRIM
    assert state["audio"]["target"] == pytest.approx(target, abs=1e-9)
    scheduled = log["audio"]["scheduled"]
    assert scheduled["show_id"] == state["show"]["id"] and scheduled["joined"] is False
    assert scheduled["song_position"] == pytest.approx(SONG_TIME)

    # the song was started once, with the time and the song position the page reported
    (start,) = [call for call in journey["countdown_calls"]["start"] if call["duration"] > 1.0]
    assert start["args"] == [scheduled["when"], scheduled["song_position"]]
    assert journey["countdown_calls"]["stop"] == 0

    # the page's own mapping: the sample with audio time `when` leaves the device at this console time
    mapping = scheduled["mapping"]
    page_time = mapping["performance_time"] + 1000.0 * (scheduled["when"] - mapping["context_time"])
    by_mapping = page_time / 1000.0 + scheduled["clock"]["offset_s"]
    assert by_mapping == pytest.approx(target, abs=0.005)
    assert scheduled["scheduled_console_time"] == pytest.approx(target, abs=0.005)
    assert log["sync"]["audio"]["scheduled_minus_target_s"] == pytest.approx(0.0, abs=0.005)
    # it was scheduled well ahead, and the confirmation came before the console's deadline
    assert scheduled["lead_s"] > 2.0 and scheduled["before_t0_s"] > 2.0

    # the reported latencies are in the log and not in the start time
    assert mapping["method"] == "clocks" and "latency_subtracted" not in mapping
    assert "output_latency" in scheduled and scheduled["base_latency"] is not None
    assert scheduled["sample_rate"] > 0

    # the page's console clock against one measured from outside the page
    outside, half_round_trip = journey["page_clock"]
    assert scheduled["clock"]["offset_s"] == pytest.approx(outside, abs=half_round_trip + 0.005)

    # the mapping the page worked out later, during the countdown, puts the same sample at the same instant
    later = journey["countdown_diagnostics"]["audio"]
    assert later["song"]["when"] == scheduled["when"] and later["song"]["show_id"] == state["show"]["id"]
    again = later["mapping"]
    page_time = again["performance_time"] + 1000.0 * (scheduled["when"] - again["context_time"])
    assert page_time / 1000.0 + outside == pytest.approx(target, abs=half_round_trip + 0.050)


def test_the_song_plays_from_its_position_when_the_show_runs(journey):
    running = journey["running"]
    assert running["music"] == "playing" and "Music playing" in running["audio_status"]
    audio = journey["running_diagnostics"]["audio"]
    assert audio["song"]["state"] == "playing" and audio["current_time"] >= audio["song"]["when"]
    assert audio["context_state"] == "running"


def test_the_space_bar_stops_the_robots_and_the_music(journey):
    assert journey["stops_before"] == {"left": 0, "right": 0}
    assert journey["stopped_agents"] == {
        "left": ("DONE", protocol.STOP_OPERATOR),
        "right": ("DONE", protocol.STOP_OPERATOR),
    }
    stopped = journey["stopped"]
    assert stopped["show_state"] == "FINISHED" and stopped["music"] == "stopped"
    assert journey["stopped_diagnostics"]["audio"]["song"] is None
    assert journey["stopped_calls"]["stop"] == 1
    assert len([call for call in journey["stopped_calls"]["start"] if call["duration"] > 1.0]) == 1
    assert "left: stop delivered" in stopped["stop_result"] and "right: stop delivered" in stopped["stop_result"]
    assert "operator_stop" in stopped["last_stop"]
    # the key did not press the GO button that had the focus
    assert journey["go_after_stop"] == {"left": 1, "right": 1}
    # the music was stopped by the key itself, before the console's answer came
    assert [entry["reason"] for entry in journey["music_stops"]] == ["stop_all"]
    assert journey["final_log"]["stops"][0]["cause"] == protocol.STOP_OPERATOR
    assert "page: key" in journey["final_log"]["stops"][0]["text"]


def test_escape_stops_too_in_every_state(journey):
    assert journey["stop_answer_dismissed"]["stop_result"] is None
    assert journey["after_escape"]["show_state"] == "FINISHED"
    assert "stop delivered" in journey["after_escape"]["stop_result"]


def test_the_table_of_the_show_is_shown_after_it(journey):
    assert journey["running"]["result_hidden"] is True
    result = journey["result"]
    assert result["result_hidden"] is False and set(result["sync"]) == {"left", "right"}
    assert result["sync_head"][2:4] == ["Start delay (step 0)", "First command sent (after the start time)"]
    for name, cells in result["sync"].items():
        robot, outcome, step0, first_command, slip, drift, displacement = cells
        assert robot == name and outcome.startswith("stopped")
        # when step 0 began, and when its command had left: both after the start time
        assert step0 == "0.20 ms" and first_command == "1.10 ms" and slip == "0.4 ms"
        assert re.fullmatch(r"[+−]\d+\.\d ms \(±\d+\.\d\d ms\)", drift), drift
        assert displacement == "0.022 m, 0.0°"
        assert (
            "start delay 0.20 ms, first command sent 1.10 ms after the start time" in result["robots"][name]["result"]
        )
    # the figure is called what it is: it cannot show a browser's or a sound device's delay
    assert result["result_audio"].startswith("Music: self-check of the schedule ")
    assert "only shows a song that joined late, not the delay of the browser" in result["result_audio"]
    assert "The output latency of the browser is not known to the page" in result["result_audio"]
    sync = journey["final_log"]["sync"]
    assert sync["audio"]["timestamp_pairs"] >= 1


def test_a_show_without_music_hides_the_music_and_arms_without_it(browser, tmp_path):
    stage = Stage(tmp_path, robots=("left",), music=False)
    try:
        browser.get(stage.console.url)
        browser.wait_for("return document.querySelectorAll('.robot[data-state=IDLE]').length === 1;", timeout=WAIT)
        before = browser.execute(SNAPSHOT)
        assert before["audio_hidden"] is True and before["audio"] == "none"
        assert not any("Music" in problem for problem in before["problems"]) and before["banners"] == []
        for box in browser.find_all(".tick input"):
            browser.click(box)
        browser.hold(".robot-prepare", HOLD)
        browser.wait_for("return !document.querySelector('#arm').disabled;", timeout=WAIT, what="Arm enabled")
        ready = browser.execute(SNAPSHOT)
        assert ready["show_state"] == "READY" and ready["audio_hidden"] is True and ready["problems"] == []
        # this page must not hold the next test's console attached
        browser.get("about:blank")
    finally:
        stage.close()


# ---------------------------------------------------------------------- what goes wrong, one stage each

CONNECTED = "return document.body.dataset.connected === arguments[0];"
MUSIC_PLAYS = "return document.querySelector('#audio-step').dataset.music === 'playing';"
STOP_ANSWERED = "return document.querySelector('#stop-result').textContent.includes(arguments[0]);"


def enabled(selector: str) -> str:
    return f"return !document.querySelector({json.dumps(selector)}).disabled;"


def test_a_console_that_falls_silent_is_shown_as_old_and_the_stop_still_goes_out(browser, tmp_path):
    """Without states from the console the page knows nothing of the robots: it says so across its width, greys
    what it shows, stops its clock and takes its buttons away. The stop and the music are left alone."""
    need_sound(browser)
    stage = Stage(tmp_path, robots=("left",), song_seconds=40.0)
    agent, streams = stage.agents["left"], stage.streams
    card = '.robot[data-robot="left"]'

    def silence() -> dict:
        streams.flowing.clear()
        browser.wait_for(CONNECTED, "false", timeout=WAIT, what="the page notices the silence")
        return look(browser)

    def back(selector: str) -> dict:
        streams.flowing.set()
        browser.wait_for(CONNECTED, "true", timeout=WAIT, what="the page hears the console again")
        browser.wait_for(enabled(selector), timeout=WAIT, what=f"{selector} enabled again")
        return look(browser)

    try:
        open_page(browser, stage)
        browser.execute(WATCH_AUDIO_CALLS)
        enable_audio(browser)
        for box in browser.find_all(f"{card} .tick input"):
            browser.click(box)
        idle = look(browser)
        # an agent may be armed although the console is not: Disarm is there before any arm, too
        browser.click("#disarm")
        wait_until(lambda: agent.received(protocol.PATH_DISARM), "the disarm at the agent")
        disarmed = look(browser)
        idle_silent = silence()
        idle_back = back(f"{card} .robot-prepare")
        browser.hold(f"{card} .robot-prepare", HOLD)
        wait_until(lambda: agent.state == protocol.AGENT_READY, "left READY")
        browser.wait_for(enabled("#arm"), timeout=WAIT, what="Arm enabled")
        ready_silent = silence()
        back("#arm")
        browser.hold("#arm", HOLD)
        page_state(browser, "ARMED")
        browser.wait_for(enabled("#go"), timeout=WAIT, what="GO enabled")
        armed_silent = silence()
        back("#go")
        browser.hold("#go", HOLD)
        page_state(browser, "RUNNING")
        wait_until(lambda: agent.state == protocol.AGENT_DANCING, "the dance")
        browser.wait_for(MUSIC_PLAYS, timeout=WAIT, what="the music")
        # the card follows the agent one poll after the show's state
        browser.wait_for(f"return document.querySelector('{card}').dataset.state === 'DANCING';", timeout=WAIT)
        running = look(browser)

        running_silent = silence()
        time.sleep(0.7)
        later = look(browser)
        shoot(browser, "10_stream_lost")
        shoot(browser, "10_stream_lost_robots", "#robots-step")
        calls = browser.execute("return window.audioCalls;")
        dancing = agent.state
        browser.press(KEY_SPACE)
        wait_until(lambda: agent.received(protocol.PATH_STOP), "the stop at the agent")
        browser.wait_for(STOP_ANSWERED, "delivered", timeout=WAIT, what="the stop's answer")
        stopped = look(browser)
        streams.flowing.set()
        page_state(browser, "FINISHED")
        browser.wait_for(CONNECTED, "true", timeout=WAIT, what="the page hears the console again")
        finished = look(browser)
        leave(browser)
    finally:
        stage.close()

    # what the page looks like while it hears the console
    assert (
        idle["connected"] == "true" and idle["stream_lost"] is None and idle["connection"] == "connected to the console"
    )
    assert idle["robots"]["left"]["check_disabled"] is False and idle["robots"]["left"]["prepare_disabled"] is False
    assert idle["robots"]["left"]["opacity"] == "1" and idle["show_panel_opacity"] == "1"
    assert idle["robots"]["left"]["hint"] == "not prepared" and "answered" in idle["robots"]["left"]["link"]
    assert idle["show_state"] == "SETUP" and idle["disarm_disabled"] is False
    assert disarmed["show_state"] == "SETUP" and disarmed["show_message"] is None

    # the silence: one alert across the bar of the stop, old cards, no command
    for silent in (idle_silent, ready_silent, armed_silent, running_silent):
        assert silent["connected"] == "false" and silent["connection"] == "NO CONNECTION TO THE CONSOLE"
        assert re.match(r"NO DATA FROM THE CONSOLE since \S+", silent["stream_lost"]), silent["stream_lost"]
        assert "the last state that arrived, not the present one" in silent["stream_lost"]
        assert "emergency stop" in silent["stream_lost"] and silent["page_role"] is None
        assert silent["arm_disabled"] and silent["go_disabled"] and silent["disarm_disabled"]
        assert silent["stop_disabled"] is False
        robot = silent["robots"]["left"]
        assert robot["check_disabled"] and robot["prepare_disabled"]
        assert robot["hint"].startswith("last known: ") and robot["link"] == "no data from the console"
        assert float(robot["opacity"]) < 0.7 and float(silent["show_panel_opacity"]) < 0.7
        assert silent["show_hint"].startswith("last known: ")
    assert idle_silent["robots"]["left"]["hint"] == "last known: not prepared"
    # the buttons the silence took away, each in the state in which it could be pressed
    assert idle_back["robots"]["left"]["prepare_disabled"] is False and idle_back["stream_lost"] is None
    assert ready_silent["show_state"] == "READY" and armed_silent["show_state"] == "ARMED"

    # during the show: the clock stands and says so, and the music goes on
    assert running["clock_stale"] == "false" and running["clock_note"] == "since the start"
    assert re.fullmatch(r"T\+\d\d\.\d", running_silent["clock"]), running_silent["clock"]
    assert running_silent["clock"] == later["clock"]
    assert running_silent["clock_stale"] == "true" and running_silent["clock_note"].startswith("STALE: ")
    assert float(later["clock"][2:]) <= float(running["clock"][2:]) + 2.5
    assert running_silent["show_state"] == "RUNNING" and running_silent["robots"]["left"]["state"] == "DANCING"
    assert running_silent["music"] == "playing" and later["music"] == "playing" and calls["stop"] == 0
    assert dancing == protocol.AGENT_DANCING

    # the stop does not wait for the stream: it reached the console and the robot, and it stopped the music
    assert "left: stop delivered" in stopped["stop_result"] and stopped["connected"] == "false"
    assert stopped["music"] == "stopped" and agent.stop_cause == protocol.STOP_OPERATOR
    assert finished["show_state"] == "FINISHED" and finished["stream_lost"] is None
    assert finished["clock_stale"] == "false"


ASK_TIMES = """
const asks = performance.getEntriesByType("resource")
  .filter((entry) => new URL(entry.name).pathname === "/api/pages").map((entry) => entry.startTime);
"""
# when the page asked the console whether there is room for it [ms on the page's clock]


def test_a_page_too_many_is_told_so_and_gets_in_when_another_one_closes(browser, tmp_path):
    """Every page holds one of the browser's six connections for its event stream. The console lets three pages
    in; a further one says so, holds no connection, can stop, and asks again by itself."""
    stage = Stage(tmp_path, robots=("left",), music=False)
    agent = stage.agents["left"]
    others = [OtherPage(stage.console, f"another-page-{index:04d}") for index in range(PAGE_LIMIT)]
    try:
        wait_until(lambda: stage.console.pages.count == PAGE_LIMIT, "the other pages")
        browser.get(stage.console.url)
        browser.wait_for("return !document.querySelector('#fatal').hidden;", timeout=WAIT, what="the refusal")
        refused = look(browser)
        shoot(browser, "11_too_many_pages")
        browser.click('.language[data-language="ko"]')
        korean = look(browser)
        browser.click('.language[data-language="en"]')
        pages_while_refused = stage.console.pages.count
        browser.wait_for(f"{ASK_TIMES} return asks.length && performance.now() > asks[0] + 5200;", timeout=WAIT)
        asks = browser.execute(f"{ASK_TIMES} return asks.map((ask) => ask - asks[0]);")
        browser.press(KEY_SPACE)
        wait_until(lambda: agent.received(protocol.PATH_STOP), "the stop at the agent")
        browser.wait_for(STOP_ANSWERED, "delivered", timeout=WAIT, what="the stop's answer")
        stopped = look(browser)

        others.pop().close()
        asked = time.monotonic()
        browser.wait_for(CONNECTED, "true", timeout=WAIT, what="the page gets its stream")
        waited = time.monotonic() - asked
        browser.wait_for("return document.querySelectorAll('.banner').length === 2;", timeout=WAIT, what="banners")
        inside = look(browser)
        others.pop().close()
        browser.wait_for("return document.querySelectorAll('.banner').length === 1;", timeout=WAIT, what="one banner")
        fewer = look(browser)
        leave(browser)
    finally:
        for other in others:
            other.close()
        stage.close()

    assert f"Too many pages of this show are open: the console lets in {PAGE_LIMIT}" in refused["fatal"]
    assert "asks again by itself" in refused["fatal"] and "STOP ALL works from here" in refused["fatal"]
    assert refused["connection"] == "too many pages open" and refused["connected"] == "false"
    assert refused["robots"] == {} and refused["stop_disabled"] is False
    assert f"{PAGE_LIMIT}개까지만" in korean["fatal"] and korean["connection"] == "열린 페이지가 너무 많음"
    # the page that was refused holds no stream, and its stop arrived
    assert pages_while_refused == PAGE_LIMIT
    # it asks quickly at first, for a page that was loaded again finds its own old place taken for a moment and
    # has to be back before the robots miss its heartbeat; then once a second
    assert len([ask for ask in asks if ask < 1300.0]) >= 3, asks
    assert 2 <= len([ask for ask in asks if 2000.0 <= ask < 5000.0]) <= 4, asks
    assert "left: stop delivered" in stopped["stop_result"]
    # a place became free: the page took it by itself, within its second
    assert waited < 3.0, waited
    assert inside["fatal"] is None and inside["connection"] == "connected to the console"
    assert set(inside["robots"]) == {"left"}
    # from three pages on every page is told to close what is not needed
    assert any(
        banner.startswith(f"{PAGE_LIMIT} pages of this show are open and the console lets in no more than {PAGE_LIMIT}")
        for banner in inside["banners"]
    )
    assert not any("pages of this show are open" in banner for banner in fewer["banners"])


UNKNOWN_STOP_ANSWER = """
const real = window.fetch;
const word = arguments[0];
window.fetch = async (input, options) => {
  const response = await real(input, options);
  if (!String(input).endsWith("/api/stop")) return response;
  const answer = await response.json();
  for (const robot of Object.keys(answer.robots)) answer.robots[robot] = word;
  return new Response(JSON.stringify(answer), { status: 200, headers: { "Content-Type": "application/json" } });
};
"""
# the console's answer to a stop, with every robot's result replaced by ``arguments[0]``


def test_a_stop_that_is_not_confirmed_is_shown_on_the_robot_until_it_is(browser, tmp_path):
    """The console sends a stop again until the agent answers it. Until then the robot may still move: its card,
    a banner and the stop's answer say so in the colours of an alarm, and the show cannot be armed."""
    stage = Stage(tmp_path, robots=("left",), music=False)
    agent = stage.agents["left"]
    stop_block = "return document.querySelector('.robot').dataset.stop === arguments[0];"
    try:
        open_page(browser, stage)
        prepare_all(browser, stage)
        ready = look(browser)
        # the agent's host answers, but takes no stop: the robot stays where it is
        agent.refuse[protocol.PATH_STOP] = (503, "the stop is not taken")
        browser.press(KEY_SPACE)
        browser.wait_for(stop_block, "unconfirmed", timeout=WAIT, what="the unconfirmed stop on the card")
        browser.wait_for("return document.querySelectorAll('.banner-alarm').length === 1;", timeout=WAIT)
        browser.wait_for(STOP_ANSWERED, "left", timeout=WAIT, what="the stop's answer")
        unconfirmed = look(browser)
        shoot(browser, "12_stop_unconfirmed")
        shoot(browser, "12_stop_unconfirmed_robot", "#robots-step")
        browser.click('.language[data-language="ko"]')
        korean = look(browser)
        browser.click('.language[data-language="en"]')
        state_while = agent.state
        known = browser.execute("return window.RBY1Show.consoleText(arguments[0]);", STOP_NOT_CONFIRMED)

        del agent.refuse[protocol.PATH_STOP]
        browser.wait_for(stop_block, "none", timeout=WAIT, what="the confirmed stop")
        browser.wait_for("return document.querySelectorAll('.banner-alarm').length === 0;", timeout=WAIT)
        confirmed = look(browser)

        # a console of another version may answer in a word this page does not know
        browser.execute(UNKNOWN_STOP_ANSWER, "halted")
        browser.press(KEY_SPACE)
        browser.wait_for(STOP_ANSWERED, "left", timeout=WAIT, what="the stop's answer")
        unknown = look(browser)
        unknown_is_bad = browser.execute("return document.querySelector('#stop-result').className;")
        leave(browser)
    finally:
        stage.close()

    assert ready["robots"]["left"]["stop"] == "none" and ready["robots"]["left"]["stop_text"] is None
    assert ready["alarms"] == [] and ready["arm_disabled"] is False

    robot = unconfirmed["robots"]["left"]
    assert state_while == protocol.AGENT_READY and robot["state"] == "READY"
    assert re.match(r"THE STOP OF THIS ROBOT IS NOT CONFIRMED \(\d+ sent in \d+ s\): ", robot["stop_text"])
    assert "Use the emergency stop if the robot still moves" in robot["stop_text"]
    assert "sends this robot no heartbeat" in robot["stop_text"]
    # the card says it once: the block above stands for the console's problem line
    assert not any("stop is not confirmed" in problem for problem in robot["problems"])
    (alarm,) = unconfirmed["alarms"]
    assert alarm.startswith("THE STOP IS NOT CONFIRMED for left.") and "emergency stop" in alarm
    assert "left: THE STOP IS NOT CONFIRMED" in unconfirmed["stop_result"]
    assert "stop delivered" not in unconfirmed["stop_result"] and "emergency stop" in unconfirmed["stop_result"]
    assert re.search(r"left NOT CONFIRMED \(\d+ sent: ", unconfirmed["last_stop"]), unconfirmed["last_stop"]
    # the show cannot be armed, and its list says why, as a problem that is not read over
    assert unconfirmed["show_state"] == "SETUP" and unconfirmed["arm_disabled"] is True
    (problem,) = unconfirmed["loud_problems"]
    assert problem == "✗ left: its stop is not confirmed (see the robot's card)"
    assert unconfirmed["stop_disabled"] is False

    assert korean["robots"]["left"]["stop_text"].startswith("이 로봇의 정지가 확인되지 않았습니다(")
    assert "비상 정지 스위치를 누르십시오" in korean["robots"]["left"]["stop_text"]
    assert korean["alarms"][0].startswith("다음 로봇의 정지가 확인되지 않았습니다: left.")
    assert korean["loud_problems"][0].startswith("✗ left: 정지가 확인되지 않음")
    # the page knows the console's sentence as a whole: nothing of the English is left behind it
    assert known["keys"] == ["console.stop_not_confirmed"]
    assert known["text"] == language_strings("en")["console.stop_not_confirmed"]

    assert confirmed["robots"]["left"]["stop"] == "none" and confirmed["robots"]["left"]["stop_text"] is None
    assert confirmed["alarms"] == [] and "left stopped" in confirmed["last_stop"]
    assert agent.state == protocol.AGENT_DONE and agent.stop_cause == protocol.STOP_OPERATOR
    # an answer the page does not know is no confirmed stop
    assert "left: THE STOP IS NOT CONFIRMED" in unknown["stop_result"] and "stop-result-bad" in unknown_is_bad
    assert "stop delivered" not in unknown["stop_result"]


def test_a_robot_this_console_cannot_stop_is_named_so_in_both_languages(browser, tmp_path):
    """Every request is signed for the robot's name in the preset. An agent that was started under another name
    refuses them all, the stop included: the page must say that, not 'no answer'."""
    stage = Stage(tmp_path, music=False, agent_names={"right": "stage-right"})
    right_loud = "return document.querySelectorAll('.robot[data-robot=right] .problems li.loud').length === 1;"
    try:
        open_page(browser, stage, online=1)
        browser.wait_for(right_loud, timeout=WAIT, what="the refusal on the card")
        english = look(browser)
        shoot(browser, "13_name_mismatch")
        shoot(browser, "13_name_mismatch_robots", "#robots-step")
        browser.click('.language[data-language="ko"]')
        korean = look(browser)
        known = browser.execute("return window.RBY1Show.consoleText(arguments[0]);", NOT_THIS_CONSOLES_ROBOT)
        browser.click('.language[data-language="en"]')

        # the stop cannot reach that robot either, and the answer says so
        browser.press(KEY_SPACE)
        browser.wait_for(STOP_ANSWERED, "right", timeout=WAIT, what="the stop's answer")
        browser.wait_for("return document.querySelector('.robot[data-robot=right]').dataset.stop === 'unconfirmed';")
        stopped = look(browser)
        stops = {request.status for request in stage.agents["right"].received(protocol.PATH_STOP)}

        # an agent that answers this console under another name (its status is not signed)
        stage.agents["left"].reported_name = "someone-else"
        browser.wait_for("return document.querySelectorAll('.robot[data-robot=left] .problems li').length === 1;")
        renamed = look(browser)
        browser.click('.language[data-language="ko"]')
        renamed_korean = look(browser)
        leave(browser)
    finally:
        stage.close()

    words = "this console cannot command or stop this robot: name mismatch or another key file"
    right = english["robots"]["right"]
    assert right["state"] == "OFFLINE" and right["check_disabled"] and right["prepare_disabled"]
    # the agent is there and refuses: "no answer" would send the operator to the network
    assert right["chip"] == "refuses this console" and right["hint"] == "refuses this console"
    assert right["link"].startswith("refuses this console (HTTP status 401, not signed by the agent")
    assert english["robots"]["left"]["chip"] == "IDLE"
    (short,) = english["loud_problems"]
    assert short == f"✗ right: {words} (see the robot's card)"
    (problem,) = right["problems"]
    assert problem.startswith(f"✗ {words} (the robot's name in the preset must be the --name of its agent")
    assert "only the emergency stop stops this robot" in problem
    assert right["loud_problems"] == right["problems"]
    assert any(line.startswith(f"✗ right: {words}") for line in english["loud_problems"])
    assert english["robots"]["left"]["problems"] == [] and english["arm_disabled"] is True

    assert korean["robots"]["right"]["problems"][0].startswith(
        "✗ 이 콘솔은 이 로봇에 명령하거나 이 로봇을 정지시킬 수 없습니다: 이름 불일치 또는 다른 키 파일"
    )
    assert "비상 정지 스위치로만" in korean["robots"]["right"]["problems"][0]
    # the reason beside the link is the console's sentence too, and is said in the page's language
    assert "(HTTP 상태 401, 에이전트의 서명이 없는 응답(" in korean["robots"]["right"]["link"]
    assert known["keys"] == ["console.not_this_robot"]
    assert known["text"] == language_strings("ko")["console.not_this_robot"]

    assert stops == {401}
    assert "left: stop delivered" in stopped["stop_result"]
    assert "right: THE STOP IS NOT CONFIRMED" in stopped["stop_result"]
    assert words in stopped["robots"]["right"]["stop_text"]
    assert stopped["alarms"] and stopped["alarms"][0].startswith("THE STOP IS NOT CONFIRMED for right.")

    (problem,) = renamed["robots"]["left"]["problems"]
    address = stage.agents["left"].address
    assert problem == f"✗ the agent at {address} calls itself 'someone-else', not 'left'"
    assert renamed_korean["robots"]["left"]["problems"] == [
        f"✗ {address}의 에이전트 이름이 'left'이(가) 아니라 'someone-else'임"
    ]


def test_a_command_without_an_answer_is_said_to_be_possibly_carried_out(browser, tmp_path):
    """A start command that left with a fresh challenge may still be carried out for as long as the agent takes
    the challenge. 'No answer' alone would let the operator think nothing will happen."""
    stage = Stage(tmp_path, robots=("left",), music=False)
    agent = stage.agents["left"]
    message = "return !document.querySelector('.robot .message').hidden;"
    try:
        open_page(browser, stage)
        agent.lost_answers[protocol.PATH_CHECK] = 4.0
        browser.click(".robot-check")
        browser.wait_for(message, timeout=WAIT, what="the refusal")
        english = look(browser)
        browser.click('.language[data-language="ko"]')
        browser.wait_for(enabled(".robot-check"), timeout=WAIT, what="Check enabled again")
        browser.click(".robot-check")
        browser.wait_for("return /[가-힣]/.test(document.querySelector('.robot .message').textContent);", timeout=WAIT)
        korean = look(browser)
        leave(browser)
    finally:
        stage.close()

    seconds = f"{protocol.CHALLENGE_LIFETIME:g}"
    text = english["robots"]["left"]["message"]
    assert text.startswith(f"left: no answer; the command may still be carried out within {seconds} s: watch the robot")
    assert korean["robots"]["left"]["message"].startswith(
        f"left: 응답 없음. 명령이 {seconds} s 안에 실행될 수 있으니 로봇을 지켜보십시오"
    )
    # the agent did carry the checks out
    assert [request.status for request in agent.received(protocol.PATH_CHECK)] == [200, 200]


def test_a_hold_ends_when_the_finger_slides_off_the_button(browser, tmp_path):
    """Arm, GO and Prepare act after a press of one second on the button. A finger that is dragged away, a short
    press and a tapped key do nothing; a finger and the Enter key that stay for the second do."""
    stage = Stage(tmp_path, robots=("left",), music=False)
    agent = stage.agents["left"]
    seen: dict[str, tuple[int, str]] = {}

    def attempt(name: str, act) -> None:
        wait_until(lambda: stage.show_state() == protocol.CONDUCTOR_READY, "the show READY")
        browser.wait_for(enabled("#arm"), timeout=WAIT, what="Arm enabled")
        before = len(agent.received(protocol.PATH_ARM))
        act()
        time.sleep(0.4)
        seen[name] = (len(agent.received(protocol.PATH_ARM)) - before, stage.show_state())
        if stage.show_state() == protocol.CONDUCTOR_ARMED:
            browser.wait_for(enabled("#disarm"), timeout=WAIT, what="Disarm enabled")
            browser.click("#disarm")

    def key(seconds: float) -> None:
        browser.execute("document.querySelector('#arm').focus();")
        browser.hold_key(KEY_ENTER, seconds)

    try:
        open_page(browser, stage)
        prepare_all(browser, stage)
        attempt("mouse slid off", lambda: browser.hold("#arm", HOLD, slide=(0, -250)))
        attempt("finger slid off", lambda: browser.hold("#arm", HOLD, pointer="touch", slide=(0, -250)))
        attempt("finger lifted early", lambda: browser.hold("#arm", 0.3, pointer="touch"))
        attempt("finger held", lambda: browser.hold("#arm", HOLD, pointer="touch"))
        attempt("Enter tapped", lambda: key(0.2))
        attempt("Enter held", lambda: key(HOLD))
        wait_until(lambda: stage.show_state() == protocol.CONDUCTOR_READY, "the show READY after the last disarm")
        leave(browser)
    finally:
        stage.close()

    assert seen == {
        "mouse slid off": (0, "READY"),
        "finger slid off": (0, "READY"),
        "finger lifted early": (0, "READY"),
        "finger held": (1, "ARMED"),
        "Enter tapped": (0, "READY"),
        "Enter held": (1, "ARMED"),
    }
    # each arm was taken back with the page's Disarm
    assert len(agent.received(protocol.PATH_DISARM)) >= 2


def test_a_page_loaded_again_during_the_show_keeps_control_and_joins_the_song(browser, tmp_path):
    """A reload of the controlling page opens the new page's stream before the console notices that the old one
    is gone. The new page takes the old one's place, the heartbeats never pause, and when the operator enables the
    audio the song is joined where it is by now."""
    need_sound(browser)
    stage = Stage(tmp_path, robots=("left",), song_seconds=60.0)
    agent = stage.agents["left"]
    try:
        open_page(browser, stage)
        enable_audio(browser)
        prepare_all(browser, stage)
        arm_and_go(browser, stage)
        browser.wait_for(MUSIC_PLAYS, timeout=WAIT, what="the music")
        # far enough into the song for a join at its beginning to be told from one at its present position
        time.sleep(1.0)
        since = agent.now()
        first_page = browser.execute(DIAGNOSTICS)["page"]

        browser.get(stage.console.url)
        loaded_again = time.monotonic()
        browser.wait_for(CONNECTED, "true", timeout=WAIT, what="the new page's stream")
        browser.wait_for("return !document.querySelector('#audio-warning').hidden;", timeout=WAIT, what="the hint")
        reloaded = look(browser)
        second = browser.execute(DIAGNOSTICS)
        second_page = second["page"]
        browser.wait_for("return document.querySelector('#audio-step').dataset.audio === 'decoded';", timeout=WAIT)
        browser.click("#audio-enable")
        browser.wait_for(MUSIC_PLAYS, timeout=WAIT, what="the joined song")
        # the new page holds the place for longer than the console waits for a sign of life of its controller:
        # the old page's silence is not counted against it, and its own signs count
        time.sleep(max(0.0, loaded_again + PAGE_SILENCE_LIMIT + 1.0 - time.monotonic()))
        joined = browser.execute(DIAGNOSTICS)
        outside, half_round_trip = page_clock(browser)
        state = stage.conductor.state()
        gap = heartbeat_gap(agent, since)
        dancing = agent.state
        controller = stage.console.pages.is_controller(second_page)
        joined_look = look(browser)
        browser.press(KEY_SPACE)
        wait_until(lambda: agent.received(protocol.PATH_STOP), "the stop at the agent")
        leave(browser)
    finally:
        stage.close()

    # a new page load is a new page to the console; it named the page it was, and it has that page's place
    assert first_page != second_page and second["followed_page"] == first_page
    assert reloaded["page_role"] == "this page controls the show" and reloaded["show_state"] == "RUNNING"
    assert not any("controls the show" in banner for banner in reloaded["banners"])
    assert "press Enable audio to join the song" in reloaded["audio_warning"]
    # the robot never missed its console: the longest pause is far from the silence that stops a start
    assert dancing == protocol.AGENT_DANCING and state["show"]["state"] == protocol.CONDUCTOR_RUNNING
    assert state["operator"]["attached"] is True and gap < protocol.PRE_START_SILENCE_LIMIT, gap
    assert controller is True and stage.page_log == [] and joined["silenced_at"] is None

    # the song was joined: what leaves the audio device now is the song position the show is at now
    song, mapping = joined["audio"]["song"], joined["audio"]["mapping"]
    assert song["joined"] is True and song["show_id"] == state["show"]["id"]
    page_now = joined["perf_now"]
    audio_now = mapping["context_time"] + (page_now - mapping["performance_time"]) / 1000.0
    playing = song["position"] + (audio_now - song["when"])
    expected = state["audio"]["song_position"] + (page_now / 1000.0 + outside - state["audio"]["target"])
    assert expected > SONG_TIME + 1.0
    assert playing == pytest.approx(expected, abs=0.050 + half_round_trip)
    assert joined_look["music"] == "playing" and joined_look["audio_warning"] is None


def test_a_page_loaded_again_among_as_many_pages_as_are_let_in_takes_control_in_time(browser, tmp_path):
    """With three pages open, the reloaded page is refused until the console has noticed that its old stream is
    gone. It asks again fast enough for the robots not to miss their console."""
    stage = Stage(tmp_path, robots=("left",), music=False)
    agent = stage.agents["left"]
    others: list[OtherPage] = []
    try:
        open_page(browser, stage)
        others = [OtherPage(stage.console, f"another-page-{index:04d}") for index in range(PAGE_LIMIT - 1)]
        wait_until(lambda: stage.console.pages.count == PAGE_LIMIT, "three pages")
        prepare_all(browser, stage)
        arm_and_go(browser, stage)
        since = agent.now()
        browser.get(stage.console.url)
        browser.wait_for(CONNECTED, "true", timeout=WAIT, what="the new page's stream")
        browser.wait_for("return !document.querySelector('#page-role').hidden;", timeout=WAIT, what="the role")
        reloaded = look(browser)
        # longer than a dancing robot waits for its console
        time.sleep(protocol.LINK_LOSS_TIMEOUT_DEFAULT + 0.5)
        gap = heartbeat_gap(agent, since)
        dancing = agent.state
        attached = stage.conductor.state()["operator"]["attached"]
        browser.press(KEY_SPACE)
        wait_until(lambda: agent.received(protocol.PATH_STOP), "the stop at the agent")
        leave(browser)
    finally:
        for other in others:
            other.close()
        stage.close()

    assert reloaded["page_role"] == "this page controls the show" and reloaded["fatal"] is None
    assert any("pages of this show are open" in banner for banner in reloaded["banners"])
    assert dancing == protocol.AGENT_DANCING and attached is True
    # the pause is shorter than the silence after which a robot gives up its start
    assert gap < protocol.PRE_START_SILENCE_LIMIT, gap


def test_a_page_says_when_no_page_controls_the_show(browser, tmp_path):
    """The controlling page is gone during a show whose robots dance on without their console. A page that
    watches must not say that another page controls: none does, and loading this page again takes the place."""
    stage = Stage(
        tmp_path, robots=("left",), music=False, agent_options={"on_link_loss": protocol.ON_LINK_LOSS_CONTINUE}
    )
    agent = stage.agents["left"]
    role = "return document.querySelector('#page-role').textContent === arguments[0];"
    other = OtherPage(stage.console)
    try:
        wait_until(lambda: stage.console.pages.count == 1, "the other page")
        open_page(browser, stage)
        assert other.post("/api/prepare", {"robot": "left", "confirmed": True}) == (200, {"ok": True})
        wait_until(lambda: agent.state == protocol.AGENT_READY, "left READY")
        assert other.post("/api/arm") == (200, {"ok": True})
        assert other.post("/api/go")[0] == 200
        wait_until(lambda: agent.state == protocol.AGENT_DANCING, "the dance")
        page_state(browser, "RUNNING")
        watching = look(browser)
        other.close()
        browser.wait_for(role, "no page controls the show", timeout=WAIT, what="the free place")
        alone = look(browser)
        browser.click('.language[data-language="ko"]')
        korean = look(browser)
        browser.click('.language[data-language="en"]')
        attached_alone = stage.conductor.state()["operator"]["attached"]

        browser.get(stage.console.url)
        browser.wait_for(role, "this page controls the show", timeout=WAIT, what="the control")
        taken = look(browser)
        attached_taken = stage.conductor.state()["operator"]["attached"]
        dancing = agent.state
        browser.press(KEY_SPACE)
        wait_until(lambda: agent.received(protocol.PATH_STOP), "the stop at the agent")
        leave(browser)
    finally:
        other.close()
        stage.close()

    assert watching["page_role"] == "another page controls the show: this one can watch and stop"
    assert any(banner.startswith("Another page controls the show.") for banner in watching["banners"])
    assert alone["show_state"] == "RUNNING" and attached_alone is False
    assert not any("Another page" in banner for banner in alone["banners"])
    assert any(
        banner.startswith("No page controls the show: the console sends the robots no heartbeat.")
        and banner.endswith("Reload this page to take control.")
        for banner in alone["banners"]
    )
    assert alone["arm_disabled"] and alone["stop_disabled"] is False
    assert korean["page_role"] == "쇼를 제어하는 페이지 없음"
    assert any("제어하려면 이 페이지를 새로 고치십시오." in banner for banner in korean["banners"])
    assert taken["show_state"] == "RUNNING" and attached_taken is True and dancing == protocol.AGENT_DANCING
    assert not any("controls the show" in banner for banner in taken["banners"])


PAGE_ROLE = "return document.querySelector('#page-role').textContent === arguments[0];"
STORED_PAGE = "return sessionStorage.getItem('rby1-show-page');"


def test_the_controlling_page_loaded_again_never_counts_as_gone(browser, tmp_path):
    """The reload button, while a show is armed. The console notices that the old page is gone only after the
    new page's stream has come (made certain here: no state flows meanwhile). The new page names the page it
    was and gets its place without the operator ever counting as gone: the show stays armed, the heartbeats go
    on, and the new page's commands are taken."""
    stage = Stage(tmp_path, robots=("left",), music=False)
    agent = stage.agents["left"]
    try:
        open_page(browser, stage)
        prepare_all(browser, stage)
        browser.hold("#arm", HOLD)
        page_state(browser, "ARMED")
        first = browser.execute(DIAGNOSTICS)
        stored_first = browser.execute(STORED_PAGE)
        since = agent.now()

        stage.streams.hold()
        reload(browser)
        wait_until(lambda: stage.console.pages.count == 2, "the new page's stream beside the old one")
        stage.streams.flowing.set()
        browser.wait_for(PAGE_ROLE, "this page controls the show", timeout=WAIT, what="the control")
        page_state(browser, "ARMED")
        second = browser.execute(DIAGNOSTICS)
        stored_second = browser.execute(STORED_PAGE)
        wait_until(lambda: stage.console.pages.count == 1, "the old page's stream gone")
        # longer than an armed robot waits for its console, and than the console waits for a sign of life of
        # the page that controls: the new page has the place, and it is the new page's signs that keep it
        time.sleep(PAGE_SILENCE_LIMIT + 1.0)
        gap = heartbeat_gap(agent, since)
        armed = (stage.show_state(), agent.state)
        log = [event["text"] for event in stage.conductor.state()["log"]]
        controller = (
            stage.console.pages.is_controller(first["page"]),
            stage.console.pages.is_controller(second["page"]),
        )
        silenced = browser.execute(DIAGNOSTICS)["silenced_at"]

        browser.wait_for("return !document.querySelector('#disarm').disabled;", timeout=WAIT, what="Disarm enabled")
        browser.click("#disarm")
        page_state(browser, "READY")
        leave(browser)
    finally:
        stage.close()

    assert stage.page_log == [] and silenced is None
    assert stored_first == first["page"] and first["followed_page"] is None
    # a page of its own to the console, which named the page it was; once it is in it names it no more
    assert second["page"] != first["page"] and second["followed_page"] == first["page"]
    assert stored_second == second["page"] and second["names_followed_page"] is False
    assert controller == (False, True)
    assert armed == (protocol.CONDUCTOR_ARMED, protocol.AGENT_ARMED)
    assert not any("operator detached" in text for text in log), log
    assert gap < protocol.PRE_START_SILENCE_LIMIT, gap
    # the Disarm was the new page's
    assert agent.received(protocol.PATH_DISARM)


def test_a_load_that_got_no_state_leaves_the_tab_the_page_the_console_knew(browser, tmp_path):
    """The tab remembers the page that was last let in, not the one that was last loaded. Here the controlling
    page of an armed show is loaded again twice, and the load in between gets no state (the console refuses it;
    a reload pressed twice in a row leaves such a load too). The last load must name the page the console knew:
    it gets that page's place, and the show stays armed. A load that named the one in between would name a page
    the console never saw, and the operator would count as gone."""
    stage = Stage(tmp_path, robots=("left",), music=False)
    # whatever comes during this test comes within the time a reload may take, however busy this PC is
    stage.console.pages = PageRegistry(stage.conductor.set_operator_attached, reload_window=600.0)
    agent = stage.agents["left"]
    try:
        open_page(browser, stage)
        prepare_all(browser, stage)
        browser.hold("#arm", HOLD)
        page_state(browser, "ARMED")
        first = browser.execute(DIAGNOSTICS)

        # the console notices no page that leaves from here on, as within the moment a reload takes
        stage.streams.hold()
        browser.get(f"http://127.0.0.1:{stage.console.port}/?token={'0' * 32}")
        browser.wait_for("return !document.querySelector('#fatal').hidden;", timeout=WAIT, what="the refusal")
        between = browser.execute(DIAGNOSTICS)
        stored_between = browser.execute(STORED_PAGE)

        browser.get(stage.console.url)
        wait_until(lambda: stage.console.pages.count == 2, "the last load's stream beside the first page's")
        waiting = browser.execute(DIAGNOSTICS)
        stored_waiting = browser.execute(STORED_PAGE)
        stage.streams.flowing.set()
        browser.wait_for(PAGE_ROLE, "this page controls the show", timeout=WAIT, what="the control")
        last = browser.execute(DIAGNOSTICS)
        stored_last = browser.execute(STORED_PAGE)
        wait_until(lambda: stage.console.pages.count == 1, "the first page's stream gone")
        armed = (stage.show_state(), agent.state)
        log = [event["text"] for event in stage.conductor.state()["log"]]
        controller = (stage.console.pages.is_controller(first["page"]), stage.console.pages.is_controller(last["page"]))

        browser.wait_for("return !document.querySelector('#disarm').disabled;", timeout=WAIT, what="Disarm enabled")
        browser.click("#disarm")
        page_state(browser, "READY")
        leave(browser)
    finally:
        stage.close()

    assert len({first["page"], between["page"], last["page"]}) == 3
    # the load that got no state followed the first page and left the tab's note as it was
    assert between["followed_page"] == first["page"] and between["connected"] is False
    assert stored_between == first["page"]
    # so the next load names the first page too, and writes its own id only when it is in
    assert waiting["page"] == last["page"] and waiting["followed_page"] == first["page"]
    assert waiting["names_followed_page"] is True and stored_waiting == first["page"]
    assert stored_last == last["page"] and last["names_followed_page"] is False
    assert controller == (False, True)
    assert armed == (protocol.CONDUCTOR_ARMED, protocol.AGENT_ARMED)
    assert not any("operator detached" in text for text in log), log


FREEZE = """
// the page's own thread is busy for a while, as in a browser that stands still: no timer runs, no event is
// handled and nothing is drawn, while the browser goes on reading the page's event stream
const seconds = arguments[0];
setTimeout(() => {
  const until = performance.now() + 1000 * seconds;
  while (performance.now() < until) {}
}, 0);
"""
SILENCED = "return window.RBY1Show.diagnostics().silenced_at !== null;"


def watch_signs(stage: Stage) -> list[tuple[float, str | None]]:
    """Note every sign of life that reaches the console of ``stage`` from now on: when it came [s, the clock of
    ``time.monotonic``] and from which page."""
    signs: list[tuple[float, str | None]] = []
    registry = stage.console.pages
    alive = registry.alive

    def noting(client):
        signs.append((time.monotonic(), client))
        return alive(client)

    registry.alive = noting
    return signs


def test_a_page_that_stands_still_during_the_show_does_not_keep_the_show_going(browser, tmp_path):
    """The controlling page freezes while the robots dance. Its stream stays open; its signs of life end. The
    console takes it for closed after its limit, the heartbeats end, and each robot stops by its own link-loss
    rule. The page says what happened when it moves again, and has the control back once the show is over."""
    need_sound(browser)
    link_loss = 4.0
    stage = Stage(tmp_path, song_seconds=40.0, agent_options={"link_loss_timeout": link_loss})
    agents, conductor = stage.agents, stage.conductor
    signs = watch_signs(stage)
    try:
        open_page(browser, stage)
        enable_audio(browser)
        prepare_all(browser, stage)
        arm_and_go(browser, stage)
        browser.wait_for(MUSIC_PLAYS, timeout=WAIT, what="the music")
        page = browser.execute(DIAGNOSTICS)["page"]
        wait_until(lambda: len(signs) >= 2, "the page's signs of life")
        before = look(browser)

        browser.execute(FREEZE, 4.0)
        frozen = time.monotonic()
        wait_until(lambda: not conductor.operator_attached, "the operator gone", timeout=PAGE_SILENCE_LIMIT + WAIT)
        gone = time.monotonic()
        last_sign = signs[-1][0]
        gone_at = {name: agent.now() for name, agent in agents.items()}
        still_open = stage.console.pages.count
        dancing_then = {name: agent.state for name, agent in agents.items()}

        # the page moves again while the show is still on: it watches, and the place is free
        browser.wait_for(SILENCED, timeout=WAIT, what="the page learns that it was taken for closed")
        browser.wait_for(PAGE_ROLE, "no page controls the show", timeout=WAIT, what="the free place")
        back = look(browser)
        running = stage.show_state()
        wait_until(lambda: all(agent.state == protocol.AGENT_DONE for agent in agents.values()), "the robots stop")
        stopped_at = {name: agent.now() for name, agent in agents.items()}
        causes = {name: agent.stop_cause for name, agent in agents.items()}
        log = [event["text"] for event in conductor.state()["log"]]

        # the show is over: the place comes back to the page by itself, and what happened stays on it
        page_state(browser, "FINISHED")
        browser.wait_for(PAGE_ROLE, "this page controls the show", timeout=WAIT, what="the control again")
        after = look(browser)
        browser.click('.language[data-language="ko"]')
        korean = look(browser)
        browser.click('.language[data-language="en"]')
        # until the operator arms the next show from it
        prepare_all(browser, stage)
        browser.hold("#arm", HOLD)
        page_state(browser, "ARMED")
        armed = look(browser)
        browser.click("#disarm")
        page_state(browser, "READY")
        leave(browser)
    finally:
        stage.close()

    note = "This page stood still for more than 3 s (noticed at "
    assert before["page_role"] == "this page controls the show" and before["music"] == "playing"
    assert not any(banner.startswith(note) for banner in before["banners"])
    # the console waited for its limit from the page's last sign, and not much longer
    assert last_sign < frozen + 0.3, (last_sign, frozen)
    assert PAGE_SILENCE_LIMIT < gone - last_sign < PAGE_SILENCE_LIMIT + 1.5, gone - last_sign
    assert dancing_then == {"left": protocol.AGENT_DANCING, "right": protocol.AGENT_DANCING}
    # the frozen page's stream was open all the time: nothing but the missing signs told the console
    assert still_open == 1
    assert stage.page_log == [
        f"the controlling page ({page}) gave no sign of life for 3 s (a browser that stands still, or one that"
        " slowed the timers of a hidden tab): it counts as closed, and the robots get no heartbeat"
    ]
    assert [text for text in log if "operator" in text][-1] == "operator detached: heartbeats off"
    for name, agent in agents.items():
        # no heartbeat from the moment the operator was gone until the robot gave up waiting for one
        beats = [request.received for request in agent.received(protocol.PATH_HEARTBEAT) if request.status == 200]
        assert not [beat for beat in beats if gone_at[name] + 0.5 < beat < stopped_at[name]], name
        assert causes[name] == protocol.STOP_LINK_LOSS, name
        waited = stopped_at[name] - max(beat for beat in beats if beat <= gone_at[name] + 0.5)
        assert link_loss <= waited < link_loss + 2.0, (name, waited)

    # what the page says when it is back
    assert running == protocol.CONDUCTOR_RUNNING and back["show_state"] == "RUNNING"
    assert any(banner.startswith(note) and "sent the robots no heartbeat" in banner for banner in back["banners"])
    assert any(banner.startswith("No page controls the show:") for banner in back["banners"])
    assert back["arm_disabled"] and back["go_disabled"] and back["stop_disabled"] is False
    assert after["page_role"] == "this page controls the show" and after["show_state"] == "FINISHED"
    assert any(banner.startswith(note) for banner in after["banners"])
    assert not any("controls the show" in banner for banner in after["banners"]), after["banners"]
    assert any(banner.startswith("이 페이지가 3 s 넘게 멈춰 있었습니다(") for banner in korean["banners"])
    assert armed["show_state"] == "ARMED" and not any(banner.startswith(note) for banner in armed["banners"])


def test_a_living_page_keeps_control_of_a_show_for_half_a_minute(browser, tmp_path):
    """The other side of the rule: a page that runs gives its sign twice a second, with music playing and a
    state drawn four times a second, and never comes near the limit."""
    need_sound(browser)
    show_time = 30.0
    stage = Stage(tmp_path, robots=("left",), song_seconds=show_time + 15.0)
    agent, conductor = stage.agents["left"], stage.conductor
    signs = watch_signs(stage)
    try:
        open_page(browser, stage)
        enable_audio(browser)
        prepare_all(browser, stage)
        arm_and_go(browser, stage)
        browser.wait_for(MUSIC_PLAYS, timeout=WAIT, what="the music")
        page = browser.execute(DIAGNOSTICS)["page"]
        wait_until(lambda: len(signs) >= 2, "the page's signs of life")
        began, since = time.monotonic(), agent.now()
        attached = []
        while time.monotonic() < began + show_time:
            attached.append(conductor.operator_attached and stage.console.pages.is_controller(page))
            time.sleep(0.25)
        ended = time.monotonic()
        gap = heartbeat_gap(agent, since)
        dancing = (stage.show_state(), agent.state)
        counts = browser.execute(DIAGNOSTICS)["alive"]
        seen = look(browser)
        log = [event["text"] for event in conductor.state()["log"]]
        browser.press(KEY_SPACE)
        wait_until(lambda: agent.received(protocol.PATH_STOP), "the stop at the agent")
        leave(browser)
    finally:
        stage.close()

    assert all(attached) and len(attached) > 100
    assert dancing == (protocol.CONDUCTOR_RUNNING, protocol.AGENT_DANCING) and seen["music"] == "playing"
    assert seen["page_role"] == "this page controls the show" and stage.page_log == []
    assert not any("operator detached" in text for text in log), log
    assert gap < protocol.PRE_START_SILENCE_LIMIT, gap
    # every sign was the controlling page's, and they came at the page's pace
    times = [when for when, client in signs if began <= when <= ended]
    assert {client for when, client in signs if began <= when <= ended} == {page}
    assert 0.8 * show_time / 0.5 <= len(times) <= show_time / 0.5 + 2, len(times)
    longest = max(later - earlier for earlier, later in zip([began, *times], [*times, ended], strict=True))
    # the largest pause is far from the limit
    assert longest < PAGE_SILENCE_LIMIT / 2, longest
    # no sign queued up behind another
    assert counts["sent"] - counts["answered"] <= 1 and counts["sent"] >= len(times)


def test_the_newer_wordings_of_the_console_are_the_page_s_own_in_both_languages(browser, tmp_path):
    """Three sentences of the console that tell the operator whether a robot can be commanded or stopped: a stop
    that was opened again, an answer the agent did not sign, an agent of another protocol version. The page
    says each in its language and as a problem that is not read over, and its banner tells a stop that was
    answered while the robot dances on from a stop nobody answered."""
    timing = ConductorTiming(stop_contradiction=1.0)
    stage = Stage(tmp_path, music=False, timing=timing)
    left, right = stage.agents["left"], stage.agents["right"]
    stop_block = "return document.querySelector('.robot[data-robot=left]').dataset.stop === arguments[0];"
    alarms = "return document.querySelectorAll('.banner-alarm').length === arguments[0];"
    loud = "return document.querySelectorAll('.robot[data-robot=right] .problems li.loud').length === 1;"
    try:
        open_page(browser, stage)
        strings = {language: language_strings(language) for language in ("en", "ko")}
        # the console's sentences as they are now, through the page: each is known as a whole
        again = browser.execute("return window.RBY1Show.consoleText(arguments[0]);", STOP_OPEN_AGAIN)
        refused = f"left: {STOP_OPEN_AGAIN}. The Check was not sent."
        again_refused = browser.execute("return window.RBY1Show.consoleText(arguments[0]);", refused)
        again_short = browser.execute(
            "return window.RBY1Show.consoleText(arguments[0], {short: true});", STOP_OPEN_AGAIN
        )
        unsigned = browser.execute("return window.RBY1Show.consoleText(arguments[0]);", unsigned_refusal_text(503))
        version = browser.execute(
            "return window.RBY1Show.consoleText(arguments[0]);", f"left: {protocol.version_mismatch_text(7)}"
        )

        # an agent of another protocol version
        right.protocol_version = protocol.PROTOCOL_VERSION + 1
        browser.wait_for(loud, timeout=WAIT, what="the other version on the card")
        other_version = look(browser)
        browser.click('.language[data-language="ko"]')
        other_version_korean = look(browser)
        browser.click('.language[data-language="en"]')
        right.protocol_version = None
        browser.wait_for("return document.querySelectorAll('.robot[data-state=IDLE]').length === 2;", timeout=WAIT)

        # an answer that something in front of the agent gave in its place
        right.refuse[protocol.PATH_STATUS] = (503, "try again later")
        right.refuse[protocol.PATH_HEARTBEAT] = (503, "try again later")
        browser.wait_for(loud, timeout=WAIT, what="the unsigned refusal on the card")
        unsigned_look = look(browser)
        browser.click('.language[data-language="ko"]')
        unsigned_korean = look(browser)
        browser.click('.language[data-language="en"]')
        right.refuse.clear()
        browser.wait_for("return document.querySelectorAll('.robot[data-state=IDLE]').length === 2;", timeout=WAIT)

        # left answers its stop and dances on; right's stop is answered by nobody
        prepare_all(browser, stage)
        left.ignore_stop = True
        right.refuse[protocol.PATH_STOP] = (503, "the stop is not taken")
        browser.press(KEY_SPACE)
        browser.wait_for(stop_block, "unconfirmed", timeout=WAIT, what="left's stop open again")
        browser.wait_for(alarms, 2, timeout=WAIT, what="a banner for each kind of open stop")
        both = look(browser)
        shoot(browser, "15_stop_open_again")
        shoot(browser, "15_stop_open_again_robots", "#robots-step")
        browser.click('.language[data-language="ko"]')
        both_korean = look(browser)
        browser.click('.language[data-language="en"]')
        problems = {robot["name"]: robot["problems"] for robot in stage.conductor.state()["robots"]}
        # right's stop gets through: the banner that is left is the one of the stop that was opened again
        del right.refuse[protocol.PATH_STOP]
        browser.wait_for(alarms, 1, timeout=WAIT, what="one open stop left")
        one = look(browser)
        left.ignore_stop = False
        browser.wait_for(alarms, 0, timeout=WAIT, what="no open stop")
        none = look(browser)
        leave(browser)
    finally:
        stage.close()

    # the console's sentences, whole: nothing of the English is left behind the page's own
    assert again == {"text": strings["en"]["console.stop_open_again"], "keys": ["console.stop_open_again"]}
    assert again_refused["text"] == f"left: {strings['en']['console.stop_open_again']}. The Check was not sent."
    assert again_short["text"] == strings["en"]["console.stop_open_again.short"]
    assert unsigned["keys"] == ["console.unsigned_refusal"]
    assert unsigned["text"] == strings["en"]["console.unsigned_refusal"].replace("{status}", "503")
    assert version["keys"] == ["console.protocol_mismatch"]
    assert version["text"] == "left: " + strings["en"]["console.protocol_mismatch"].replace("{agent}", "7").replace(
        "{console}", str(protocol.PROTOCOL_VERSION)
    )

    ours = str(protocol.PROTOCOL_VERSION)
    (problem,) = other_version["robots"]["right"]["loud_problems"]
    assert problem == (
        f"✗ the agent speaks protocol {int(ours) + 1} and this console protocol {ours}: update both to the same"
        " version of the show software; until then this console does not arm this robot"
    )
    assert other_version["arm_disabled"]
    assert any("right: the agent speaks" in line for line in other_version["loud_problems"])
    (problem,) = other_version_korean["robots"]["right"]["loud_problems"]
    assert problem.startswith(f"✗ 에이전트는 프로토콜 {int(ours) + 1}, 이 콘솔은 프로토콜 {ours}을(를) 사용합니다")
    assert not re.search(r"agent speaks|update both", problem)

    (problem,) = unsigned_look["robots"]["right"]["loud_problems"]
    assert "(HTTP status 503, not signed by the agent (the answer came from a device on the network" in problem
    assert "try again later" not in json.dumps(unsigned_look)
    (problem,) = unsigned_korean["robots"]["right"]["loud_problems"]
    assert "HTTP 상태 503, 에이전트의 서명이 없는 응답(" in problem and "not signed" not in problem

    # the two open stops, each said as what it is
    assert problems["left"][0] == STOP_OPEN_AGAIN and problems["right"] == [STOP_NOT_CONFIRMED]
    opened, unanswered = both["robots"]["left"], both["robots"]["right"]
    words = r"THE STOP OF THIS ROBOT IS OPEN AGAIN \(\d+ sent in \d+ s\): its agent answered the stop "
    assert re.match(words, opened["stop_text"]), opened["stop_text"]
    assert "until its agent reports that dance process gone" in opened["stop_text"]
    assert "until its agent answers" not in opened["stop_text"] and opened["stop"] == "unconfirmed"
    assert re.match(r"THE STOP OF THIS ROBOT IS NOT CONFIRMED \(\d+ sent in \d+ s\): ", unanswered["stop_text"])
    assert "until its agent answers" in unanswered["stop_text"]
    # the card says each once: the stop's block stands for the console's problem line
    assert opened["problems"] == ["✗ its dance process did not end after a stop"] and unanswered["problems"] == []
    assert sorted(both["alarms"]) == sorted(alarm for alarm in both["alarms"] if "left" in alarm or "right" in alarm)
    (not_confirmed,) = [alarm for alarm in both["alarms"] if alarm.startswith("THE STOP IS NOT CONFIRMED for right.")]
    (open_again,) = [alarm for alarm in both["alarms"] if alarm.startswith("THE STOP IS OPEN AGAIN for left: ")]
    assert "left" not in not_confirmed and "until the agent answers" in not_confirmed
    assert "answered but still dancing" in open_again and "right" not in open_again
    assert "a further answer to the stop does not close it" in open_again and "emergency stop" in open_again
    words = "✗ left: its stop is open again: answered but still dancing (see the robot's card)"
    assert any(line.startswith(words) for line in both["loud_problems"]), both["loud_problems"]
    assert "✗ right: its stop is not confirmed (see the robot's card)" in both["loud_problems"]
    assert both["arm_disabled"] is True

    assert both_korean["robots"]["left"]["stop_text"].startswith("이 로봇의 정지가 다시 열렸습니다(")
    assert any(alarm.startswith("다음 로봇의 정지가 다시 열렸습니다: left.") for alarm in both_korean["alarms"])
    assert any(alarm.startswith("다음 로봇의 정지가 확인되지 않았습니다: right.") for alarm in both_korean["alarms"])
    words = "✗ left: 정지가 다시 열림: 응답했으나 계속 춤추는 중(로봇 카드 참조)"
    assert any(line.startswith(words) for line in both_korean["loud_problems"]), both_korean["loud_problems"]

    (alarm,) = one["alarms"]
    assert alarm.startswith("THE STOP IS OPEN AGAIN for left: ") and one["robots"]["right"]["stop"] == "none"
    assert none["alarms"] == [] and none["robots"]["left"]["stop"] == "none"


def test_a_browser_that_keeps_the_tab_s_note_says_nothing_about_it(journey):
    """The page asks at load whether the tab's storage takes a value: every way in which it does not is a no,
    and the question leaves nothing in the storage."""
    cases = journey["storage_cases"]
    assert cases["real"] is True and cases["working"] is True
    assert cases["real_keys"] == ["rby1-show-page"] and cases["working_keys"] == []
    refusals = {name: cases[name] for name in ("none", "hidden", "full", "forgetful", "unreadable")}
    assert refusals == dict.fromkeys(refusals, False)
    assert journey["tab_storage"] is True
    for step in ("watching", "setup", "armed", "running"):
        assert not any("stores nothing for this tab" in banner for banner in journey[step]["banners"]), step


NO_TAB_STORAGE = "This browser stores nothing for this tab"


def test_a_browser_that_stores_nothing_for_the_tab_warns_the_controlling_page_of_a_reload(tmp_path):
    """Firefox with ``dom.storage.enabled=false`` has no ``sessionStorage``: the page cannot leave its id for the
    load that follows it, and a reload during a show is a new page that inherits nothing. The page that controls
    the show says so in both languages, before a show; a page that only watches has nothing to lose by a reload
    and says nothing. The reload is then pressed while a show is armed, to see that the warning is true."""
    reason = unavailable_reason()
    if reason:
        pytest.skip(f"the page's browser tests need geckodriver and Firefox: {reason}")
    stage = Stage(tmp_path, robots=("left",), music=False)
    agent = stage.agents["left"]
    other = OtherPage(stage.console)
    try:
        with Browser(prefs={"dom.storage.enabled": False}) as browser:
            wait_until(lambda: stage.console.pages.count == 1, "the other page")
            open_page(browser, stage)
            if browser.execute("try { return Boolean(sessionStorage); } catch (error) { return false; }"):
                pytest.skip("this Firefox keeps its session storage with dom.storage.enabled=false")
            browser.wait_for(PAGE_ROLE, "another page controls the show: this one can watch and stop", timeout=WAIT)
            watching = look(browser)
            other.close()
            browser.wait_for(PAGE_ROLE, "this page controls the show", timeout=WAIT, what="the free place taken")
            controlling = look(browser)
            first = browser.execute(DIAGNOSTICS)
            browser.click('.language[data-language="ko"]')
            korean = look(browser)
            browser.click('.language[data-language="en"]')

            prepare_all(browser, stage)
            browser.hold("#arm", HOLD)
            page_state(browser, "ARMED")
            wait_until(lambda: agent.state == protocol.AGENT_ARMED, "the robot armed")
            reload(browser)
            wait_until(lambda: stage.show_state() == protocol.CONDUCTOR_READY, "the Arm taken back")
            browser.wait_for(CONNECTED, "true", timeout=WAIT, what="the new page's stream")
            second = browser.execute(DIAGNOSTICS)
            log = [event["text"] for event in stage.conductor.state()["log"]]
            leave(browser)
    except BrowserUnavailable as error:
        pytest.skip(str(error))
    finally:
        other.close()
        stage.close()

    assert first["tab_storage"] is False and first["followed_page"] is None
    assert not any(NO_TAB_STORAGE in banner for banner in watching["banners"])
    assert any(banner.startswith("Another page controls the show.") for banner in watching["banners"])
    (warning,) = [banner for banner in controlling["banners"] if NO_TAB_STORAGE in banner]
    assert warning == language_strings("en")["banner.no_tab_storage"]
    assert "Do not reload this page during a show" in warning and "its robots stop" in warning
    assert warning not in controlling["alarms"]
    assert language_strings("ko")["banner.no_tab_storage"] in korean["banners"]
    assert "쇼 중에는 이 페이지를 새로 고치지 마십시오" in language_strings("ko")["banner.no_tab_storage"]
    # the warning is true: the page that was loaded again is a page nobody knows, and the Arm is gone
    assert second["page"] != first["page"] and second["followed_page"] is None
    assert any("no longer armed: the operator is gone" in text for text in log), log


def test_a_tab_whose_storage_fails_when_the_page_is_let_in_gets_the_warning_then(browser, tmp_path):
    """The storage took a value when the page asked at load, and refuses the page's id when the first state
    is in (full by then). The state is drawn all the same, and the controlling page warns of a reload."""
    stage = Stage(tmp_path, robots=("left",), music=False)
    try:
        stage.streams.flowing.clear()
        browser.get(stage.console.url)
        wait_until(lambda: stage.console.pages.count == 1, "the page's stream")
        before = browser.execute(DIAGNOSTICS)
        browser.execute(
            "Storage.prototype.setItem = function () { throw new DOMException('full', 'QuotaExceededError'); };"
        )
        stage.streams.flowing.set()
        browser.wait_for(PAGE_ROLE, "this page controls the show", timeout=WAIT, what="the control")
        seen = look(browser)
        after = browser.execute(DIAGNOSTICS)
        stored = browser.execute(STORED_PAGE)
        leave(browser)
    finally:
        stage.close()

    assert before["tab_storage"] is True and before["connected"] is False
    assert after["tab_storage"] is False and stored != after["page"]
    assert set(seen["robots"]) == {"left"} and seen["connected"] == "true"
    assert [banner for banner in seen["banners"] if NO_TAB_STORAGE in banner] == [
        language_strings("en")["banner.no_tab_storage"]
    ]


def test_a_tab_opened_right_before_the_controlling_page_closes_does_not_take_control(browser, tmp_path):
    """A second tab is opened, and the tab that controls a running show is closed in the next moment. The second
    tab is no reload of the first: nobody controls the show then, the robots get no heartbeat, and the second
    tab says so and can stop."""
    stage = Stage(
        tmp_path, robots=("left",), music=False, agent_options={"on_link_loss": protocol.ON_LINK_LOSS_CONTINUE}
    )
    # "right before" must not depend on how fast this PC and its browser are: whatever comes during this test
    # comes within the time a reload may take
    stage.console.pages = PageRegistry(stage.conductor.set_operator_attached, reload_window=600.0)
    agent = stage.agents["left"]
    try:
        open_page(browser, stage)
        prepare_all(browser, stage)
        arm_and_go(browser, stage)
        first_tab = this_tab(browser)
        first = browser.execute(DIAGNOSTICS)

        second_tab = open_tab(browser)
        open_page(browser, stage, online=0)
        browser.wait_for(PAGE_ROLE, "another page controls the show: this one can watch and stop", timeout=WAIT)
        second = browser.execute(DIAGNOSTICS)
        close_tab(browser, first_tab, then=second_tab)
        wait_until(lambda: stage.console.pages.count == 1, "the first tab's stream gone")
        since = agent.now()
        browser.wait_for(PAGE_ROLE, "no page controls the show", timeout=WAIT, what="the free place")
        # longer than a dancing robot waits for its console
        time.sleep(protocol.LINK_LOSS_TIMEOUT_DEFAULT + 0.5)
        alone = look(browser)
        attached = stage.conductor.state()["operator"]["attached"]
        heartbeats = [request for request in agent.received(protocol.PATH_HEARTBEAT) if request.received > since + 0.5]
        controller = (
            stage.console.pages.is_controller(first["page"]),
            stage.console.pages.is_controller(second["page"]),
        )
        log = [event["text"] for event in stage.conductor.state()["log"]]
        browser.press(KEY_SPACE)
        wait_until(lambda: agent.received(protocol.PATH_STOP), "the stop at the agent")
    finally:
        one_tab(browser)
        stage.close()

    # a tab that was opened, not loaded again: it names no page
    assert second["followed_page"] is None and second["page"] != first["page"]
    assert controller == (False, False) and attached is False
    assert any("operator detached" in text for text in log), log
    assert alone["show_state"] == "RUNNING" and alone["page_role"] == "no page controls the show"
    assert any(banner.startswith("No page controls the show") for banner in alone["banners"])
    assert alone["arm_disabled"] and alone["stop_disabled"] is False
    # the rule of a lost operator: no heartbeat keeps the robots going
    assert heartbeats == []


def test_a_duplicated_tab_is_a_page_of_its_own_and_the_original_keeps_control(browser, tmp_path):
    """A browser that duplicates a tab copies what the tab stored, the page's id among it. The copy must not be
    the same page to the console: it gets an id of its own and watches, and the original goes on controlling.
    When the original closes later, the copy is not its reload. (The copy is made here as a browser makes it:
    a new tab whose storage holds what the first tab's holds.)"""
    stage = Stage(tmp_path, robots=("left",), music=False)
    try:
        open_page(browser, stage)
        first_tab = this_tab(browser)
        first = browser.execute(DIAGNOSTICS)
        stored = browser.execute(STORED_PAGE)

        copy_tab = open_tab(browser)
        browser.get(f"http://127.0.0.1:{stage.console.port}/show.css")
        browser.execute("sessionStorage.setItem('rby1-show-page', arguments[0]);", stored)
        open_page(browser, stage)
        browser.wait_for(PAGE_ROLE, "another page controls the show: this one can watch and stop", timeout=WAIT)
        copy = browser.execute(DIAGNOSTICS)
        stored_copy = browser.execute(STORED_PAGE)
        pages = stage.console.pages.count
        controller = (stage.console.pages.is_controller(first["page"]), stage.console.pages.is_controller(copy["page"]))
        switch_tab(browser, first_tab)
        browser.wait_for(PAGE_ROLE, "this page controls the show", timeout=WAIT, what="the original's role")
        original = look(browser)

        # the copy has been open for longer than a reload takes when the original closes
        time.sleep(RELOAD_WINDOW + 0.2)
        close_tab(browser, first_tab, then=copy_tab)
        wait_until(lambda: stage.console.pages.count == 1, "the original's stream gone")
        # no show is armed: the page that watches gets the free place, as after every close
        browser.wait_for(PAGE_ROLE, "this page controls the show", timeout=WAIT, what="the free place taken")
        log = [event["text"] for event in stage.conductor.state()["log"]]
    finally:
        one_tab(browser)
        stage.close()

    assert stored == first["page"]
    assert copy["page"] != first["page"] and copy["followed_page"] == first["page"] and stored_copy == copy["page"]
    assert pages == 2 and controller == (True, False)
    assert original["page_role"] == "this page controls the show"
    # the place was not handed on: it was free, and the operator counted as gone, before the copy got it
    assert [text for text in log if "operator" in text] == [
        "operator attached: heartbeats on",
        "operator detached: heartbeats off",
        "operator attached: heartbeats on",
    ]


def test_a_page_that_loses_the_last_place_while_its_stream_begins_says_so_at_once(browser, tmp_path):
    """Two pages ask for the last place at the same instant, and the console lets both requests in before the
    first stream has taken the place. The second page's stream has begun by then and ends with a refusal. The
    page must not leave that to the browser, which opens an ended stream again after seconds of its own: it
    asks the console at once and says that too many pages are open."""
    stage = Stage(tmp_path, robots=("left",), music=False)
    registry = stage.console.pages
    others = [OtherPage(stage.console, f"another-page-{index:04d}") for index in range(PAGE_LIMIT)]
    has_room, attach = registry.has_room, registry.attach
    answers = [True]  # the answer the request got while the place was still free
    refused = []

    def attach_and_note(client, previous=None):
        taken = attach(client, previous)
        if not taken:
            refused.append(client)
        return taken

    registry.has_room = lambda client: answers.pop() if answers else has_room(client)
    registry.attach = attach_and_note
    try:
        wait_until(lambda: registry.count == PAGE_LIMIT, "the other pages")
        browser.get(stage.console.url)
        browser.wait_for("return !document.querySelector('#fatal').hidden;", timeout=WAIT, what="the refusal")
        told = look(browser)
        seen = browser.execute(DIAGNOSTICS)
        browser.wait_for(f"{ASK_TIMES} return asks.length > 0;", timeout=WAIT, what="the page's question")
        asked = browser.execute(
            f"{ASK_TIMES} return asks[0] - performance.getEntriesByType('navigation')[0].domContentLoadedEventEnd;"
        )
        pages = registry.count
        leave(browser)
    finally:
        for other in others:
            other.close()
        stage.close()

    # the page's stream was let in and then found no place
    assert refused == [seen["page"]] and pages == PAGE_LIMIT
    # the page gave the stream up (EventSource.CLOSED): the browser does not ask behind the page's back as well
    assert seen["stream_state"] == 2 and seen["no_room"] == {"pages": PAGE_LIMIT, "limit": PAGE_LIMIT}
    assert f"Too many pages of this show are open: the console lets in {PAGE_LIMIT}" in told["fatal"]
    assert told["connection"] == "too many pages open" and told["stop_disabled"] is False
    # at once: far sooner than a browser opens a stream again that ended without a word [ms]
    assert asked < 3000.0, asked


def test_the_banners_of_the_console_and_a_long_list_of_problems_in_korean(browser, tmp_path):
    """Two banners used to stay English, and the last line of the show's problems was cut in a small window."""
    (tmp_path / "ui-test.venue.json").write_text("{ this is no venue file")
    stage = Stage(tmp_path)
    stage.agents["right"].motion_duration = 21.5
    problems = """
    const list = document.querySelector("#show-problems");
    const last = list.lastElementChild.getBoundingClientRect();
    const box = list.getBoundingClientRect();
    return {lines: list.children.length, content: list.scrollHeight, room: list.clientHeight,
            last_inside: last.bottom <= box.bottom + 1, window: [innerWidth, innerHeight]};
    """
    try:
        open_page(browser, stage)
        browser.wait_for("return document.querySelectorAll('.banner').length === 2;", timeout=WAIT, what="banners")
        # the line of the music among the show's problems names the next step once the song is decoded
        browser.wait_for("return document.querySelector('#audio-step').dataset.audio === 'decoded';", timeout=WAIT)
        english = look(browser)
        browser.click('.language[data-language="ko"]')
        korean = look(browser)
        browser.resize(1024, 600)
        browser.wait_for("return innerWidth <= 1024;", timeout=WAIT, what="the small window")
        small = browser.execute(problems)
        small_look = look(browser)
        shoot(browser, "14_korean_small_window", "#show-step")
        # a list that does not fit: lines below its edge are announced until they are scrolled to
        more = "return document.querySelector('#show-problems-more').hidden === arguments[0];"
        fits = browser.execute(more, True)
        browser.execute("document.querySelector('#show-problems').style.maxHeight = '2rem';")
        browser.wait_for(more, False, timeout=WAIT, what="the line that says more is below")
        more_text = browser.execute("return document.querySelector('#show-problems-more').textContent;")
        browser.execute("const list = document.querySelector('#show-problems'); list.scrollTop = list.scrollHeight;")
        browser.wait_for(more, True, timeout=WAIT, what="the end of the list")
        leave(browser)
    finally:
        browser.resize(1280, 800)
        stage.close()

    assert any(
        banner.startswith("The stored sound delay of this venue cannot be used: ") for banner in english["banners"]
    )
    assert "The motions of the robots are not equally long: left: 20.0 s, right: 21.5 s." in english["banners"]
    assert any(
        banner.startswith("이 공연장의 저장된 음향 지연 값을 사용할 수 없습니다: ") for banner in korean["banners"]
    )
    assert "로봇들의 모션 길이가 서로 다릅니다: left: 20.0 s, right: 21.5 s." in korean["banners"]
    # two robots that are not prepared and the music that is not enabled: every line can be read to its end
    assert small["lines"] == 3 and len(small_look["problems"]) == 3
    # (a browser rounds the two heights apart from each other)
    assert small["content"] <= small["room"] + 1 and small["last_inside"], small
    assert small_look["problems"][-1].endswith("오디오 켜기를 누르십시오")
    assert fits is True and more_text == language_strings("ko")["show.problems.more"]


def armed_or_not(browser: Browser, directory: Path, gate: float) -> tuple[dict, dict]:
    """What the page shows, and what it knows of the console's clock, when a show with music whose clock gate is
    ``gate`` [s] has its robot prepared."""
    directory.mkdir()
    stage = Stage(directory, robots=("left",), max_clock_uncertainty=gate)
    try:
        open_page(browser, stage)
        enable_audio(browser)
        prepare_all(browser, stage, armable=False)
        browser.wait_for("return window.RBY1Show.diagnostics().console_clock.rtt_s !== null;", timeout=WAIT)
        # the page draws what it measured with its next state
        time.sleep(0.5)
        seen = look(browser), browser.execute(DIAGNOSTICS)["console_clock"]
        leave(browser)
        return seen
    finally:
        stage.close()


TIMER_STEP = """
const seen = new Set();
const end = Date.now() + 300;
while (Date.now() < end) seen.add(performance.now());
const values = Array.from(seen).sort((a, b) => a - b);
let step = Infinity;
for (let i = 1; i < values.length; i += 1) step = Math.min(step, values[i] - values[i - 1]);
return step;
"""


def test_a_browser_that_hides_its_clock_cannot_arm_a_show_with_music(tmp_path):
    """A profile that protects against fingerprinting rounds ``performance.now()`` to 16.7 ms and more. The round
    trip to the console then measures as zero; the page must not call that a clock known to half a millisecond,
    and must not arm a show whose music it would time with it. It says so before the show, never after GO."""
    reason = unavailable_reason()
    if reason:
        pytest.skip(f"the page's browser tests need geckodriver and Firefox: {reason}")
    try:
        with Browser(prefs={"privacy.resistFingerprinting": True}) as browser:
            need_sound(browser)
            step = browser.execute(TIMER_STEP)
            if step < 5.0:
                pytest.skip(f"this Firefox does not round its clock under resistFingerprinting (step {step} ms)")
            # a gate the rounded clock passes, then one it does not
            wide, wide_clock = armed_or_not(browser, tmp_path / "wide", 0.050 + step / 1000.0)
            narrow, narrow_clock = armed_or_not(browser, tmp_path / "narrow", step / 4000.0)
    except BrowserUnavailable as error:
        pytest.skip(str(error))

    assert wide_clock["step_ms"] == pytest.approx(step, rel=0.05)
    assert wide_clock["uncertainty_s"] >= step / 2000.0 - 1e-9
    assert wide["page_clock"] == f"page clock ±{1000.0 * wide_clock['uncertainty_s']:.1f} ms"
    assert wide["problems"] == [] and wide["arm_disabled"] is False
    assert narrow["show_state"] == "READY" and narrow["arm_disabled"] is True
    (problem,) = narrow["problems"]
    assert problem.startswith("✗ Music: this page knows the console's clock only to ±")
    assert "which is above the gate of" in problem and "use a normal browser profile" in problem
    assert f"steps of {narrow_clock['step_ms']:.2f} ms" in problem
