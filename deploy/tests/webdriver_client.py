# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""A small W3C WebDriver client on the standard library, for the tests of the show page (``show_ui/``).

The page's audio timing and its press-and-hold buttons only exist in a browser, so their tests drive a real one:
headless Firefox through ``geckodriver``. This module starts geckodriver on a port the system picks, opens one
session and wraps the few WebDriver commands the tests need. It talks to 127.0.0.1 only.

.. code-block:: python

    reason = unavailable_reason()
    if reason:
        pytest.skip(reason)
    with Browser() as browser:
        browser.get(url)
        browser.hold(browser.find("#arm"), 1.3)
        assert browser.execute("return document.body.dataset.showState") == "ARMED"

Nothing is installed by it: without geckodriver or Firefox :func:`unavailable_reason` says so and the tests skip.
:meth:`Browser.close` ends the session, geckodriver and every process they started, also after a failure.

Set ``RBY1_WEBDRIVER_LOG`` to a directory to get what geckodriver and the browser's remote protocol say, one file
per browser start, every command and answer in it: the place to look when a browser stops answering
(:class:`BrowserHung`).
"""

from __future__ import annotations

import base64
import contextlib
import itertools
import json
import os
import shutil
import signal
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

HOST = "127.0.0.1"
ELEMENT_KEY = "element-6066-11e4-a52e-4f735466cecf"
"""The key under which WebDriver hands out an element reference."""
SNAP_BIN = Path("/snap/bin")
"""Where Ubuntu's Firefox snap puts ``geckodriver`` and ``firefox``; often not on the PATH of a test run."""
TEMP_ROOT_VARIABLE = "RBY1_WEBDRIVER_TMPDIR"
"""Environment variable: directory in which the browser profile of a test run is made (and removed again)."""
LOG_VARIABLE = "RBY1_WEBDRIVER_LOG"
"""Environment variable: directory that gets geckodriver's log of every browser start, at its finest level."""
_LOG_NUMBERS = itertools.count(1)

KEY_ESCAPE = ""
KEY_ENTER = ""
KEY_SPACE = " "

AUDIO_PREFS = {
    # a page may start its audio without the click a person would give it
    "media.autoplay.default": 0,
    "media.autoplay.blocking_policy": 0,
    # the page chooses its language by the browser's
    "intl.accept_languages": "en-US, en",
}
"""Firefox preferences of a test session."""

SOUND_WAIT = 5.0
"""How long a browser is given to start its sound output [s]; one that plays takes a fraction of it."""
_SOUND_PROBE = """
const seconds = arguments[0];
const done = arguments[arguments.length - 1];
let context;
try {
  context = new AudioContext();
} catch (error) {
  done("it has no AudioContext (" + error + ")");
  return;
}
let promise = "is not settled";
context.resume().then(
  () => { promise = "is kept"; },
  (error) => { promise = "is refused (" + error + ")"; },
);
const started = performance.now();
const look = () => {
  const plays = context.state === "running" && context.currentTime > 0;
  if (!plays && performance.now() - started < seconds * 1000) {
    setTimeout(look, 50);
    return;
  }
  const found = plays
    ? null
    : "after " + seconds + " s its AudioContext is " + context.state + " at " + context.currentTime +
      " s and the promise of resume() " + promise;
  context.close().catch(() => {});
  done(found);
};
look();
"""
_NOT_ASKED = object()


class WebDriverError(RuntimeError):
    """A WebDriver command failed; the text is the driver's error and message."""


class BrowserHung(WebDriverError):
    """The browser gave no answer to a command in time. Whatever is sent to that session afterwards waits behind
    the command that hangs, so the session is of no use any more: :meth:`Browser.close` and a new start help.

    The driver's own limit for a script (60 s here) was seen not to end such a command: the page's process stood
    still in a deadlock inside the browser, and the driver gave no answer of any kind. Only the time limit of
    this client ends the wait."""


class BrowserUnavailable(RuntimeError):
    """No browser session could be started on this machine; a test skips on it."""


def find_geckodriver() -> str | None:
    """Path of ``geckodriver``, or None."""
    return _find("geckodriver")


def find_firefox() -> str | None:
    """Path of ``firefox``, or None."""
    return _find("firefox")


def _find(program: str) -> str | None:
    found = shutil.which(program)
    if found:
        return found
    candidate = SNAP_BIN / program
    return str(candidate) if candidate.exists() else None


def unavailable_reason() -> str | None:
    """Why no browser test can run here, or None when geckodriver and Firefox are both present."""
    if find_geckodriver() is None:
        return "geckodriver is not installed"
    if find_firefox() is None:
        return "Firefox is not installed"
    return None


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind((HOST, 0))
        return probe.getsockname()[1]


def _is_snap(program: str) -> bool:
    resolved = os.path.realpath(program)
    return program.startswith(str(SNAP_BIN)) or resolved.startswith("/snap/") or resolved.endswith("/snap")


class Browser:
    """One headless Firefox session.

    ``window`` is the size of the browser window [px]. ``prefs`` are added to :data:`AUDIO_PREFS`. A context
    manager: leaving it closes the session and ends geckodriver and Firefox.
    """

    def __init__(
        self,
        *,
        window: tuple[int, int] = (1280, 800),
        prefs: dict[str, Any] | None = None,
        start_timeout: float = 90.0,
        command_timeout: float = 60.0,
    ):
        self._window = window
        self._prefs = {**AUDIO_PREFS, **(prefs or {})}
        self._start_timeout = start_timeout
        self._command_timeout = command_timeout
        # the driver answers a script that runs too long by itself; this is for a driver that does not answer
        self._answer_timeout = command_timeout + 30.0
        self.hung = False
        # the driver is on this PC: a proxy from the environment must not get the requests
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self._driver: subprocess.Popen | None = None
        self._base = ""
        self._session: str | None = None
        self._browser_pid: int | None = None
        self._temp_root: str | None = None
        self._log = None
        self.log_path: Path | None = None
        """geckodriver's log of this browser start, when :data:`LOG_VARIABLE` asks for one."""
        self.capabilities: dict = {}
        self._sound_problem: Any = _NOT_ASKED

    def __enter__(self) -> Browser:
        self.start()
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    # ------------------------------------------------------------------ start and end

    def start(self) -> None:
        """Start geckodriver and open the session; :class:`BrowserUnavailable` when that does not work here."""
        program = find_geckodriver()
        if program is None or find_firefox() is None:
            raise BrowserUnavailable(unavailable_reason() or "no browser")
        self.hung = False
        environment = dict(os.environ)
        arguments = [program, "--host", HOST, "--port", str(_free_port())]
        root = os.environ.get(TEMP_ROOT_VARIABLE)
        if root or _is_snap(program):
            # the Firefox snap cannot read the system's temporary directory, nor a hidden directory of the home
            # directory: its profile must be made in a place it sees
            base = Path(root) if root else Path.home()
            base.mkdir(parents=True, exist_ok=True)
            self._temp_root = tempfile.mkdtemp(prefix="rby1-show-ui-test-", dir=base)
            environment["TMPDIR"] = self._temp_root
            arguments += ["--profile-root", self._temp_root]
        port = int(arguments[4])
        self._base = f"http://{HOST}:{port}"
        try:
            output = self._open_log()
            if output is not None:
                arguments += ["--log", "trace"]
            self._driver = subprocess.Popen(
                arguments,
                env=environment,
                stdout=subprocess.DEVNULL if output is None else output,
                stderr=subprocess.DEVNULL if output is None else subprocess.STDOUT,
                # a group of its own: the end can then reach every process the driver started
                start_new_session=True,
            )
            self._wait_for_driver()
            width, height = self._window
            options = {"args": ["-headless", f"--width={width}", f"--height={height}"], "prefs": self._prefs}
            made = self._call(
                "POST",
                "/session",
                {"capabilities": {"alwaysMatch": {"browserName": "firefox", "moz:firefoxOptions": options}}},
                timeout=self._start_timeout,
            )
            self._session = made["sessionId"]
            self.capabilities = made.get("capabilities", {})
            pid = self.capabilities.get("moz:processID")
            self._browser_pid = pid if isinstance(pid, int) else None
            self._command("POST", "/timeouts", {"script": int(1000 * self._command_timeout), "pageLoad": 60000})
        except (OSError, WebDriverError) as error:
            self.close()
            raise BrowserUnavailable(f"no Firefox session could be started: {error}") from error

    def _open_log(self):
        """The file geckodriver writes to when a log is asked for, else None."""
        directory = os.environ.get(LOG_VARIABLE)
        if not directory:
            return None
        Path(directory).mkdir(parents=True, exist_ok=True)
        self.log_path = Path(directory) / f"geckodriver-{os.getpid()}-{next(_LOG_NUMBERS):03d}.log"
        self._log = open(self.log_path, "wb")  # noqa: SIM115 (held for as long as the driver runs)
        return self._log

    def _wait_for_driver(self) -> None:
        deadline = time.monotonic() + self._start_timeout
        while True:
            if self._driver.poll() is not None:
                raise WebDriverError(f"geckodriver ended with code {self._driver.returncode}")
            try:
                if self._call("GET", "/status", timeout=2.0).get("ready"):
                    return
            except (OSError, WebDriverError):
                pass
            if time.monotonic() > deadline:
                raise WebDriverError("geckodriver did not become ready")
            time.sleep(0.05)

    def close(self) -> None:
        """End the session, geckodriver and what they started; safe to call twice and after a failed start."""
        if self._session is not None:
            with contextlib.suppress(OSError, WebDriverError):
                self._call("DELETE", f"/session/{self._session}", timeout=15.0)
            self._session = None
        driver, self._driver = self._driver, None
        if driver is not None:
            with contextlib.suppress(OSError):
                driver.terminate()
            try:
                driver.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                driver.kill()
                driver.wait(timeout=10.0)
            # whatever the driver left behind is in its process group
            with contextlib.suppress(OSError):
                os.killpg(driver.pid, signal.SIGKILL)
        if self._browser_pid is not None:
            with contextlib.suppress(OSError):
                os.kill(self._browser_pid, signal.SIGKILL)
            self._browser_pid = None
        if self._temp_root is not None:
            shutil.rmtree(self._temp_root, ignore_errors=True)
            self._temp_root = None
        if self._log is not None:
            self._log.close()
            self._log = None

    # ------------------------------------------------------------------ commands

    def _call(self, method: str, path: str, body: Any = None, *, timeout: float | None = None) -> Any:
        data = None if body is None else json.dumps(body).encode("utf-8")
        request = urllib.request.Request(
            self._base + path, data=data, method=method, headers={"Content-Type": "application/json; charset=utf-8"}
        )
        try:
            with self._opener.open(request, timeout=timeout or self._answer_timeout) as response:
                return json.loads(response.read())["value"]
        except urllib.error.HTTPError as error:
            try:
                value = json.loads(error.read())["value"]
                text = f"{value.get('error')}: {value.get('message')}"
            except (ValueError, KeyError, AttributeError, TypeError):
                text = f"HTTP status {error.code}"
            raise WebDriverError(text) from error

    def _command(self, method: str, path: str, body: Any = None) -> Any:
        if self._session is None:
            raise WebDriverError("the browser session is not open")
        if self.hung:
            raise BrowserHung("the browser gave no answer to an earlier command")
        try:
            return self._call(method, f"/session/{self._session}{path}", body)
        except TimeoutError as error:
            # every further command would wait as long behind this one: they fail at once from now on
            self.hung = True
            log = f" (the driver's log: {self.log_path})" if self.log_path else ""
            raise BrowserHung(
                f"the browser gave no answer to {method} {path} in {self._answer_timeout:g} s{log}"
            ) from error

    def get(self, url: str) -> None:
        """Load ``url``; returns when the page's load event fired."""
        self._command("POST", "/url", {"url": url})

    def execute(self, script: str, *arguments: Any) -> Any:
        """Run ``script`` as a function body in the page and return what it returns; an element reference of
        :meth:`find` may be an argument."""
        return self._command("POST", "/execute/sync", {"script": script, "args": list(arguments)})

    def execute_async(self, script: str, *arguments: Any) -> Any:
        """Run ``script``; its last argument is the function it calls with the result."""
        return self._command("POST", "/execute/async", {"script": script, "args": list(arguments)})

    def sound_problem(self, wait: float = SOUND_WAIT) -> str | None:
        """Why this browser plays no sound on this machine, or None when it does.

        Where Firefox cannot start its sound output (seen on a CI runner) an ``AudioContext`` does not get to run,
        and a page cannot enable its audio. Asked once per browser, in the document that is loaded at that time,
        with a context of its own that is closed again; the answer is kept.
        """
        if self._sound_problem is _NOT_ASKED:
            self._sound_problem = self.execute_async(_SOUND_PROBE, wait)
        return self._sound_problem

    def find(self, selector: str) -> dict:
        """The first element that matches the CSS ``selector``, as a reference for the other commands."""
        return self._command("POST", "/element", {"using": "css selector", "value": selector})

    def find_all(self, selector: str) -> list[dict]:
        return self._command("POST", "/elements", {"using": "css selector", "value": selector})

    def click(self, element: dict | str) -> None:
        """Click an element as a person would: scrolled into view, with real pointer events."""
        reference = self._reference(element)
        # the middle of the window: a bar that sticks to an edge of the page must not lie over the element
        self.execute("arguments[0].scrollIntoView({block: 'center'});", reference)
        self._command("POST", f"/element/{self._id(reference)}/click", {})

    def text(self, element: dict | str) -> str:
        """The element's text as it is rendered."""
        return self._command("GET", f"/element/{self._id(element)}/text")

    def type(self, element: dict | str, text: str) -> None:
        """Replace the content of an input by ``text``, typed key by key."""
        identifier = self._id(element)
        self._command("POST", f"/element/{identifier}/clear", {})
        self._command("POST", f"/element/{identifier}/value", {"text": text})

    def hold(
        self,
        element: dict | str,
        seconds: float,
        *,
        pointer: str = "mouse",
        slide: tuple[int, int] | None = None,
    ) -> None:
        """Press on the middle of an element, keep the press for ``seconds`` and release it.

        ``pointer`` is the kind of pointer: ``"mouse"`` (its primary button), ``"touch"`` (a finger) or ``"pen"``.
        With ``slide`` the pointer moves by that many pixels (x, y) right after it went down, without being lifted,
        and stays there: a finger that slides off the element.
        """
        reference = self._reference(element)
        self.execute("arguments[0].scrollIntoView({block: 'center'});", reference)
        actions: list[dict] = [
            {"type": "pointerMove", "duration": 0, "origin": reference, "x": 0, "y": 0},
            {"type": "pointerDown", "button": 0},
        ]
        if slide is not None:
            actions.append({"type": "pointerMove", "duration": 150, "origin": reference, "x": slide[0], "y": slide[1]})
        actions += [{"type": "pause", "duration": int(round(1000 * seconds))}, {"type": "pointerUp", "button": 0}]
        self._actions([{"type": "pointer", "id": pointer, "parameters": {"pointerType": pointer}, "actions": actions}])

    def press(self, key: str) -> None:
        """Press and release one key, sent to whatever has the focus."""
        self.hold_key(key, 0.0)

    def hold_key(self, key: str, seconds: float) -> None:
        """Press one key, keep it down for ``seconds`` and release it; it goes to whatever has the focus."""
        keys: list[dict] = [{"type": "keyDown", "value": key}]
        if seconds > 0.0:
            keys.append({"type": "pause", "duration": int(round(1000 * seconds))})
        keys.append({"type": "keyUp", "value": key})
        self._actions([{"type": "key", "id": "keyboard", "actions": keys}])

    def resize(self, width: int, height: int) -> None:
        """Set the size of the browser window [px]."""
        self._command("POST", "/window/rect", {"width": width, "height": height})

    def _actions(self, actions: list[dict]) -> None:
        self._command("POST", "/actions", {"actions": actions})
        self._command("DELETE", "/actions")

    def screenshot(self, path: str | Path) -> Path:
        """Write a PNG of the window's visible part to ``path``."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(base64.b64decode(self._command("GET", "/screenshot")))
        return path

    def wait_for(self, script: str, *arguments: Any, timeout: float = 10.0, what: str = "") -> Any:
        """Run ``script`` in the page again and again until it returns something true, and return that; an
        ``AssertionError`` names ``what`` was waited for when ``timeout`` [s] passes first."""
        deadline = time.monotonic() + timeout
        while True:
            value = self.execute(script, *arguments)
            if value:
                return value
            if time.monotonic() > deadline:
                raise AssertionError(f"the page did not reach: {what or script}")
            time.sleep(0.05)

    def _reference(self, element: dict | str) -> dict:
        return self.find(element) if isinstance(element, str) else element

    def _id(self, element: dict | str) -> str:
        return self._reference(element)[ELEMENT_KEY]
