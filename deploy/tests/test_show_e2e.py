# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""A whole dance show without a robot and without a browser: real show agents, their dance processes, the real
conductor.

Every scenario starts real agent processes (``tests/show_fake_child.py agent``, i.e. ``show_agent.main``) on
127.0.0.1 with ports the system picks. Their dance processes run the real ``run_dance.main`` with the real
operator on the agent's pipes; only the robot is fake (``fake_sdk.FakeRobot`` on the real clock). The scenario
drives them with the real :class:`~rby1_reach_runtime.show_conductor.ShowConductor` in this process: a preset file,
a key file written as ``show_console.py --new-key`` writes it, signed HTTP, the conductor's own threads. The tests
then read what the dance processes wrote (``run.json``, ``steps.csv``), what the fake robot was sent and the show
log.

Clocks. An agent on a robot's user PC has a clock of its own. Here every process shares the machine's, so each
agent is given a shift of its ``time.monotonic`` (``SHOW_FAKE_CLOCK_OFFSET``): the conductor must measure it and
convert every start time with it, and the tests take the shift out again to compare instants on the machine's
clock. That comparison needs the console's clock (``time.perf_counter``) and ``time.monotonic`` to be one clock,
as on Linux.

Tolerances, and why they hold on a shared machine:

* Start time an agent is given against the console's ``T0 + start_offset``: the clock uncertainty the conductor
  measured (half the round trip of its best exchange). Both clocks being the machine's, this bound is exact.
* Begin of control step 0 after its start time: :data:`START_TOLERANCE`, the runtime's own default
  ``--max-start-delay`` (10 ms), which those dances run with. What is left to chance is one wake-up of a sleeping
  process; see :data:`START_TOLERANCE`.
* The load test holds a dance whose agent is flooded with requests to the runtime's default limits (step lateness
  50 ms, schedule slip 100 ms, state age 100 ms).

Those two depend on how the machine schedules the dance process, and the machine is shared. A scenario that finds
the machine too busy for them (:class:`MachineBusy`) is run again, :data:`ATTEMPTS` times at most: an error of the
code is there every time, a busy moment is not. The load test has a measure of the machine of its own, the dance
that is left alone: where that one is late in every attempt the machine is too small for the comparison, and the
test of the timing is skipped (:class:`ControlBusy`). What does not depend on the scheduler (the start time an agent is
given, no step before its place on the clock, the order of the robot's commands) is asserted without tolerance for
the machine.

Somebody on the network. Eight scenarios put a device between the console and an agent (:class:`OnPath`): it does
not hold the key, sees every request and answer as it is on the wire, and holds requests back, drops them, sends
them to another robot, changes answers or answers in the agent's place. What the protocol promises against such
a device is asserted on the real console and the real agents: a start command that is let go too late is refused,
a request signed for one robot is refused by another, a clock answer that was changed is dropped, a stop that
cannot arrive, or that the device answers itself, ends the heartbeats, so that the robot stops by its own rule,
and heartbeats the device kept back do not stand in for a console that fell silent. One of the eight is a link
that is only bad (heartbeats late and lost): a dance must get through it.

The scenarios run side by side, each on its own agents, in waves: the two that measure the start, the load test
alone, then the rest (fewer at a time on a machine with few processors). ``SHOW_E2E_MEASUREMENTS=<file>`` appends
what a run measured (start delays, stop latencies, the load test's figures, attempts) to that file as one JSON
line.
"""

import collections
import concurrent.futures
import contextlib
import itertools
import json
import os
import random
import re
import secrets
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import show_fake_child

import run_dance
from rby1_reach_runtime import show_protocol as protocol
from rby1_reach_runtime.dance_session import MIN_START_LEAD, STREAM_OPEN_LEAD, DanceSafetyConfig
from rby1_reach_runtime.show_conductor import (
    NOT_THE_AGENTS_ANSWER,
    NOT_THIS_CONSOLES_ROBOT,
    STOP_AUDIO_NOT_SCHEDULED,
    STOP_NOT_CONFIRMED,
    STOP_ROBOT_LOST,
    STOP_ROBOT_STOPPED,
    ConductorError,
    ConductorTiming,
    ShowConductor,
    connect_agents,
)
from rby1_reach_runtime.show_http import HttpClientError, JsonHttpClient, request_once
from rby1_reach_runtime.show_preset import load_show_preset
from rby1_reach_runtime.show_protocol import RequestSigner, load_key, write_key_file

DEPLOY_DIR = Path(__file__).resolve().parents[1]
FAKE_AGENT = DEPLOY_DIR / "tests/show_fake_child.py"
MOTIONS = DEPLOY_DIR.parent / "src/rby1_lab/assets/data/motions"
ROBOT_VERSIONS = {"v1.2": MOTIONS / "test_groove_stance.npz", "v1.3": MOTIONS / "test_groove_stance_m_v1.3.npz"}
"""The tracked test motion of each hardware version, of which the playback bundles of these tests are made."""

if str(DEPLOY_DIR / "tools") not in sys.path:
    sys.path.insert(0, str(DEPLOY_DIR / "tools"))

DEFAULTS = DanceSafetyConfig()
"""The runtime's default thresholds: what a dance on a robot is held to."""
DANCE_OPTIONS = (
    *("--address", "fake:50051", "--mode", "playback", "--posture-duration", "1"),
    # The machine is shared: a dance that is not about timing must not be stopped by a busy moment. The scenarios
    # that are about timing put the default back for what they assert.
    *("--max-loop-delay", "1", "--max-schedule-slip", "2", "--max-start-delay", "0.5", "--max-state-age", "1"),
)
DEFAULT_START_LIMIT = ("--max-start-delay", repr(DEFAULTS.max_start_delay))
"""Dance options that put the runtime's default start limit back: a step 0 later than it stops the run."""
START_TOLERANCE = DEFAULTS.max_start_delay
"""Latest begin of control step 0 after its start time that the timing tests accept [s]: the runtime's default
limit, 10 ms, which the dance processes of those tests run with. The dance process sleeps until the start time, so
the delay is one wake-up of a sleeping process and, in this rig, the fake robot's simulation of the time slept,
which the real-clock fake does after the sleep. On the busy 64-processor machine these tests were written on that
was below 1 ms as a rule and a few milliseconds at worst in several hundred starts. A later wake-up makes the
runtime refuse the start, as on a robot; the scenario then counts the machine as busy (:class:`MachineBusy`)."""
ATTEMPTS = 3
"""How often a scenario that found the machine too busy for its timing is run at most."""
LEAD_TIME = protocol.LEAD_TIME_MIN
"""Lead time of the shows [s]: the shortest a preset may have."""
PATIENCE = 40.0
"""Longest wait for anything [s]; a healthy run takes a fraction of it."""
STEP_PERIOD = 0.01
"""Control period of the dance [s]."""
SAME_CLOCK = abs(time.perf_counter() - time.monotonic()) < 1.0e-3
"""Whether the console's clock and ``time.monotonic`` are one clock, so instants of both can be compared."""


class MachineBusy(Exception):
    """A scenario could not judge its timing: the machine held a dance process up for longer than a limit of the
    runtime allows. Says nothing about the code unless it happens in every attempt."""


class ControlBusy(MachineBusy):
    """The dance a scenario leaves alone, as the measure of the machine, was held up too. ``seen`` is what the
    scenario saw besides its timing."""

    def __init__(self, text: str, seen: dict):
        super().__init__(text)
        self.seen = seen


def after_the_attempts(name: str, busy: list[MachineBusy]) -> dict:
    """What a scenario saw that found the machine too busy in every attempt: an error, unless each time the
    scenario's own measure of the machine was late too; then what the last attempt saw, with the findings under
    ``too_busy``, for the tests that do not look at the timing."""
    found = [str(error) for error in busy]
    if not all(isinstance(error, ControlBusy) for error in busy):
        raise AssertionError(f"scenario {name}: the machine was too busy in each of {len(busy)} attempts: {found}")
    return {**busy[-1].seen, "too_busy": found}


# -- waiting, processes, records


def wait_until(condition, what: str, timeout: float = PATIENCE, context=lambda: ""):
    """Poll ``condition`` until it returns something true and return that; ``AssertionError`` after ``timeout``."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = condition()
        if value:
            return value
        time.sleep(0.02)
    raise AssertionError(f"not within {timeout:g} s: {what}{context()}")


def process_gone(pid: int) -> bool:
    """Whether the process ended (a process that ended and waits to be collected counts as ended)."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] == "Z"
    except OSError:
        return True


def processes_of(root: Path) -> list[str]:
    """Command lines of the running processes that name ``root``: the agents and dance processes of these tests."""
    found = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit() or int(entry.name) == os.getpid():
            continue
        try:
            command = (entry / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
        except OSError:
            continue
        if str(root) in command and not process_gone(int(entry.name)):
            found.append(f"{entry.name}: {command[:200]}")
    return found


def read_steps(path: Path) -> dict[str, np.ndarray]:
    """The columns of a ``steps.csv`` by name; each empty for a run without a control step."""
    lines = path.read_text().splitlines()
    columns = lines[0].split(",")
    rows = np.array([[float(value) for value in line.split(",")] for line in lines[1:]], dtype=float)
    rows = rows.reshape(-1, len(columns))
    return {name: rows[:, index] for index, name in enumerate(columns)}


def run_records(runs: Path) -> list[dict]:
    """The records of an agent's dance processes, oldest first: each ``run.json`` with its control steps under
    ``steps``."""
    records = []
    for path in sorted(runs.glob("*/run.json"), key=lambda path: path.stat().st_mtime_ns):
        record = json.loads(path.read_text())
        record["steps"] = read_steps(path.parent / "steps.csv")
        records.append(record)
    return records


def show_record(records: list[dict]) -> dict:
    """The one record with a scheduled start among ``records``."""
    [record] = [record for record in records if record["schedule"] is not None]
    return record


def timing_of(record: dict, clock_offset: float) -> dict:
    """What a scheduled run's record says about its timing [s]; instants on the machine's clock, i.e. with the
    agent's clock shift taken out."""
    steps, schedule = record["steps"], record["schedule"]
    start = schedule["start_time_s"] - clock_offset
    count = len(steps["wall_time"])
    return {
        "steps": count,
        "start": start,
        "step0": start + float(steps["wall_time"][0]),
        "step0_delay": float(steps["wall_time"][0]),
        "lateness_max": float(np.nanmax(steps["step_lateness"])),
        "slip_max": float(np.nanmax(steps["schedule_slip"])),
        "state_age_max": float(np.nanmax(steps["state_age"])),
        # how far each step began behind its place on the clock that starts at the start time
        "behind_min": float(np.min(steps["wall_time"] - STEP_PERIOD * np.arange(count))),
    }


class AgentProcess:
    """A show agent as a process of its own, with dance processes on the fake robot.

    ``clock_offset`` [s] shifts the agent's and its dance processes' ``time.monotonic``, as if the agent ran on
    another PC. ``robot_version`` is the hardware version the fake robot reports.
    """

    def __init__(
        self,
        directory: Path,
        name: str,
        bundle: Path,
        key_file: Path,
        *,
        robot_version: str,
        enable_motion: bool = True,
        clock_offset: float = 0.0,
        port: int = 0,
        agent: tuple[str, ...] = (),
        dance: tuple[str, ...] = (),
    ):
        directory.mkdir(parents=True, exist_ok=True)
        self.directory, self.name, self.clock_offset = directory, name, clock_offset
        self.runs = directory / "runs"
        fake = ["--robot-version", robot_version, "--commands-file", "commands.jsonl"]
        own = ["--name", name, "--key", str(key_file), "--listen", f"127.0.0.1:{port}", "--log-dir", "agent_logs"]
        own += [*(["--enable-motion"] if enable_motion else []), *agent]
        options = ["--bundle", str(bundle), "--log-dir", "runs", *DANCE_OPTIONS, *dance]
        self.process = subprocess.Popen(
            [sys.executable, "-u", str(FAKE_AGENT), "agent", *fake, "--", *own, "--", *options],
            cwd=directory,
            env={**os.environ, show_fake_child.CLOCK_OFFSET_VARIABLE: repr(float(clock_offset))},
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        if enable_motion:
            # the typed yes of the person at the robot
            self.process.stdin.write("yes\n")
            self.process.stdin.flush()
        self.lines: list[str] = []
        self.port: int | None = None
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()

    def _read(self) -> None:
        for line in self.process.stdout:
            self.lines.append(line.rstrip("\n"))
            found = re.search(r"listening on 127\.0\.0\.1:(\d+)", line)
            if found:
                self.port = int(found.group(1))

    def wait_listening(self) -> int:
        try:
            wait_until(lambda: self.port or self.process.poll() is not None, f"the agent {self.name} listens")
            assert self.port, f"the agent {self.name} ended before it listened"
        except AssertionError as error:
            raise AssertionError(f"{error}\n{self.output()}") from None
        return self.port

    def output(self) -> str:
        return "\n".join(f"  {self.name}| {line}" for line in self.lines)

    def log_text(self) -> str:
        return "\n".join(path.read_text() for path in sorted((self.directory / "agent_logs").glob("*.log")))

    def records(self) -> list[dict]:
        return run_records(self.runs)

    def commands(self) -> list[dict]:
        """What the fake robot was sent, one entry per dance process that ended by itself, oldest first."""
        path = self.directory / "commands.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()] if path.is_file() else []

    def kill(self) -> None:
        """End the agent as a crash or ``kill -9`` does: nothing of it runs any more, its dance process is left."""
        self.process.kill()
        self.process.wait(PATIENCE)

    def close(self) -> int | None:
        """End the agent as ``kill`` does and return its exit code; killed if it does not leave."""
        if self.process.poll() is None:
            self.process.terminate()
        try:
            return self.process.wait(PATIENCE)
        except subprocess.TimeoutExpired:
            self.process.kill()
            return self.process.wait()
        finally:
            self._reader.join(5.0)
            for stream in (self.process.stdin, self.process.stdout):
                with contextlib.suppress(OSError):
                    stream.close()


FORWARD = "forward"
"""What :class:`OnPath` does with a request by default: deliver it to the agent and return the agent's answer."""
DROP = "drop"
"""The request is neither delivered nor answered: for its sender it is lost on the way."""


def read_http_message(connection: socket.socket, buffer: bytearray) -> bytes | None:
    """One HTTP message (its head and a body of ``Content-Length`` bytes) from ``connection``, as it is on the
    wire; None when the other side closed. ``buffer`` keeps what was read beyond the message."""
    while b"\r\n\r\n" not in buffer:
        chunk = connection.recv(65536)
        if not chunk:
            return None
        buffer += chunk
    head_end = buffer.index(b"\r\n\r\n") + 4
    length = 0
    for line in bytes(buffer[:head_end]).split(b"\r\n")[1:]:
        name, _, value = line.partition(b":")
        if name.strip().lower() == b"content-length":
            length = int(value.strip())
    while len(buffer) < head_end + length:
        chunk = connection.recv(65536)
        if not chunk:
            return None
        buffer += chunk
    message = bytes(buffer[: head_end + length])
    del buffer[: head_end + length]
    return message


def answer_of(raw: bytes) -> tuple[int, dict]:
    """Status and JSON body of an HTTP answer on the wire."""
    head, _, body = raw.partition(b"\r\n\r\n")
    return int(head.split(b" ")[1]), (json.loads(body) if body.strip() else {})


def with_json_body(raw: bytes, change) -> bytes:
    """The HTTP answer ``raw`` with the JSON body ``change(body)`` and the length that goes with it."""
    head, _, body = raw.partition(b"\r\n\r\n")
    new_body = json.dumps(change(json.loads(body)), separators=(",", ":")).encode()
    lines = [
        b"Content-Length: %d" % len(new_body) if line.lower().startswith(b"content-length:") else line
        for line in head.split(b"\r\n")
    ]
    return b"\r\n".join(lines) + b"\r\n\r\n" + new_body


def http_answer(status: int, body: dict) -> bytes:
    """An HTTP answer on the wire as somebody without the key can write it: a status, a JSON body, no MAC."""
    data = json.dumps(body, separators=(",", ":")).encode()
    head = f"HTTP/1.1 {status} OK\r\nContent-Type: application/json\r\nContent-Length: {len(data)}\r\n\r\n"
    return head.encode() + data


def send_recorded(port: int, raw: bytes) -> tuple[int, dict]:
    """Send the bytes of a recorded request as they are, on a new connection, as somebody without the key can."""
    with socket.create_connection(("127.0.0.1", port), timeout=PATIENCE) as connection:
        connection.sendall(raw)
        answer = read_http_message(connection, bytearray())
    assert answer is not None, "the agent closed the connection without an answer"
    return answer_of(answer)


class OnPath:
    """A device on the network path between a console and the agent at ``agent_port``. It does not hold the key.

    The console's preset names the device's port as the agent's address (``Show(..., via=...)``). For every
    request ``rule(method, path, raw)`` says what becomes of it: :data:`FORWARD`, :data:`DROP`, a
    ``threading.Event`` until which it is held back and then delivered, a number of seconds for which it is held
    back, or the bytes of an answer the device gives in the agent's place (the request then does not reach the
    agent). ``change(method, path, raw)`` returns the bytes the console gets for an agent's answer ``raw``; it
    may take its time. Both may be set at any time. ``path`` is without its query, ``raw`` the message as it is
    on the wire.

    What went by is kept with the console's clock: :attr:`seen` holds ``(time, method, path, raw)`` of every
    request when it arrived at the device, :attr:`delivered` ``(time, method, path, status)`` of every request
    the agent answered, with the time it was handed to the agent.
    """

    def __init__(self, agent_port: int, rule=None, change=None):
        self.agent_port = agent_port
        self.rule = rule or (lambda method, path, raw: FORWARD)
        self.change = change or (lambda method, path, raw: raw)
        self.seen: list[tuple[float, str, str, bytes]] = []
        self.delivered: list[tuple[float, str, str, int]] = []
        self._closed = threading.Event()
        self._sockets: list[socket.socket] = []
        self._listener = socket.socket()
        self._listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._listener.bind(("127.0.0.1", 0))
        self._listener.listen(64)
        self.port = self._listener.getsockname()[1]
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self) -> None:
        while not self._closed.is_set():
            try:
                console, _ = self._listener.accept()
            except OSError:
                return
            self._sockets.append(console)
            threading.Thread(target=self._serve, args=(console,), daemon=True).start()

    def _serve(self, console: socket.socket) -> None:
        agent = None
        from_console, from_agent = bytearray(), bytearray()
        try:
            console.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            while not self._closed.is_set():
                raw = read_http_message(console, from_console)
                if raw is None:
                    return
                method, target = raw.split(b"\r\n", 1)[0].decode().split(" ")[:2]
                path = target.partition("?")[0]
                self.seen.append((time.perf_counter(), method, path, raw))
                action = self.rule(method, path, raw)
                if action == DROP:
                    continue
                if isinstance(action, bytes):
                    console.sendall(action)
                    continue
                if isinstance(action, float) and self._closed.wait(action):
                    return
                if isinstance(action, threading.Event) and not action.wait(PATIENCE):
                    return
                if agent is None:
                    agent = socket.create_connection(("127.0.0.1", self.agent_port), timeout=PATIENCE)
                    agent.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    self._sockets.append(agent)
                handed_over = time.perf_counter()
                agent.sendall(raw)
                answer = read_http_message(agent, from_agent)
                if answer is None:
                    return
                self.delivered.append((handed_over, method, path, answer_of(answer)[0]))
                console.sendall(self.change(method, path, answer))
        except OSError:
            return
        finally:
            for connection in (console, agent):
                if connection is not None:
                    with contextlib.suppress(OSError):
                        connection.close()

    def close(self) -> None:
        self._closed.set()
        for connection in [self._listener, *self._sockets]:
            with contextlib.suppress(OSError):
                connection.close()


def clock_request() -> str:
    """Path and query of a clock exchange, with a random number of its own as every exchange has."""
    return protocol.time_request_path(secrets.token_hex(16))


def challenge_of(key: bytes, agent: str, post) -> str:
    """The newest challenge of the agent ``agent``, the way a console that holds none gets its first: from the
    refusal of a session request without one. ``post(path, body, headers)`` sends a request to the agent."""
    headers, body = RequestSigner(key, agent=agent).session_request()
    status, reply = post(protocol.PATH_SESSION, body, headers)
    assert (status, reply.get(protocol.FIELD_ERROR)) == (409, protocol.ERROR_STALE), reply
    return reply[protocol.FIELD_CHALLENGE]


def second_console(key: bytes, agent: str, post) -> tuple[RequestSigner, dict]:
    """A session of another console with the agent ``agent``: its signer and the agent's answer."""
    signer = RequestSigner(key, agent=agent)
    headers, body = signer.session_request(challenge_of(key, agent, post))
    status, reply = post(protocol.PATH_SESSION, body, headers)
    assert status == 200, reply
    signer.adopt(reply)
    return signer, reply


class RecordingSigner(RequestSigner):
    """A console's signer that keeps every request it signed, as somebody who listens on the network would."""

    def __init__(self, key: bytes, agent: str):
        super().__init__(key, agent=agent)
        self.sent: list[tuple[str, str, dict, bytes]] = []

    def headers(self, method: str, path: str, body: bytes = b"") -> dict:
        headers = super().headers(method, path, body)
        self.sent.append((method, path, dict(headers), bytes(body)))
        return headers


class Show:
    """A preset file for some agents and the conductor that runs it, with the conductor's own threads and an
    attached operator.

    ``start_offset``, ``position`` and ``expect`` map robot names to the values of their preset entries;
    ``expect`` is a dict of ``model_version`` and ``contract_sha256`` and defaults to the hardware version of the
    agent's bundle. ``audio`` gives the preset a music file, ``record_requests`` keeps every signed request under
    :attr:`signers`, ``timing`` replaces the conductor's times. ``via`` maps robot names to the device on the
    path (:class:`OnPath`) whose port the preset names instead of the agent's. ``online=False`` does not wait for
    the agents' first answers. Further keywords are keys of the preset.
    """

    def __init__(
        self,
        directory: Path,
        key_file: Path,
        agents: dict[str, AgentProcess],
        *,
        name: str = "expo",
        start_offset: dict[str, float] | None = None,
        position: dict[str, list[float]] | None = None,
        expect: dict[str, dict] | None = None,
        audio: bool = False,
        record_requests: bool = False,
        timing: ConductorTiming | None = None,
        via: dict[str, OnPath] | None = None,
        online: bool = True,
        **preset,
    ):
        self.agents = agents
        robots = []
        for robot, agent in agents.items():
            port = agent.wait_listening()
            entry = {"name": robot, "agent": f"127.0.0.1:{via[robot].port if via and robot in via else port}"}
            entry.update((expect or {}).get(robot, {"model_version": agent.bundle_version}))
            if start_offset and robot in start_offset:
                entry["start_offset"] = start_offset[robot]
            if position and robot in position:
                entry["position"] = position[robot]
            robots.append(entry)
        raw = {"schema_version": 1, "name": name, "audio": None, "lead_time": LEAD_TIME, "robots": robots, **preset}
        if audio:
            (directory / "song.wav").write_bytes(b"RIFF no sound: no page plays it in these tests")
            raw["audio"] = {"file": "song.wav", "song_time": 0.0}
        self.preset_file = directory / f"{name}.json"
        self.preset_file.write_text(json.dumps(raw, indent=2) + "\n")
        self.preset = load_show_preset(self.preset_file)
        key = load_key(key_file)
        links = connect_agents(self.preset, key, timing)
        self.signers: dict[str, RecordingSigner] = {}
        if record_requests:
            for robot, link in links.items():
                # before the first request: the session is opened and counted by this signer
                self.signers[robot] = link._signer = RecordingSigner(key, robot)
        self.conductor = ShowConductor(self.preset, links, log_root=directory / f"shows_log_{name}", timing=timing)
        self.conductor.start()
        self.conductor.set_operator_attached(True)
        for robot in agents if online else ():
            self.wait_row(robot, lambda row: row["online"], "its agent answers")

    # -- what the page would show

    def state(self) -> dict:
        return self.conductor.state()

    def row(self, name: str) -> dict:
        return next(robot for robot in self.state()["robots"] if robot["name"] == name)

    def context(self) -> str:
        lines = [f"  conductor| {event['text']}" for event in self.state()["log"]]
        return "\n" + "\n".join([*lines, *(agent.output() for agent in self.agents.values())])

    def wait(self, condition, what: str, timeout: float = PATIENCE):
        return wait_until(condition, what, timeout, self.context)

    def wait_row(self, name: str, condition, what: str, timeout: float = PATIENCE) -> dict:
        return self.wait(lambda: condition(row := self.row(name)) and row, f"{name}: {what}", timeout)

    def wait_robots(self, *states: str, names=None, timeout: float = PATIENCE) -> dict[str, dict]:
        """Wait until every robot (or those of ``names``) is in one of ``states``; returns their rows."""
        names = list(names or self.agents)
        return {
            name: self.wait_row(name, lambda row: row["state"] in states, f"state {states}", timeout) for name in names
        }

    def wait_show(self, *states: str, timeout: float = PATIENCE) -> dict:
        return self.wait(
            lambda: (state := self.state())["show"]["state"] in states and state, f"the show is {states}", timeout
        )

    def child_pids(self) -> dict[str, int]:
        """The dance process of every robot that has one."""
        pids = {}
        for name in self.agents:
            child = (self.row(name)["status"] or {}).get("child") or {}
            if child.get("alive"):
                pids[name] = child["pid"]
        return pids

    # -- what the operator would do

    def to_ready(self) -> dict[str, dict]:
        """Prepare every robot and wait until the show can be armed; returns the robots' rows."""
        for name in self.agents:
            self.conductor.prepare(name, confirmed=True)
        self.wait_show(protocol.CONDUCTOR_READY)
        return {name: self.row(name) for name in self.agents}

    def go(self) -> float:
        """Arm and start the countdown; returns ``T0`` on the console's clock."""
        self.conductor.arm()
        return self.conductor.go()

    def finish(self) -> dict:
        """Wait for the end of the show and for its complete log, and return the log as written."""
        self.wait_show(protocol.CONDUCTOR_FINISHED)

        def complete_log():
            path = self.state()["show"]["log"]
            log = json.loads(Path(path).read_text()) if path else None
            return log if log and log["complete"] else None

        return self.wait(complete_log, "the complete show log")

    def close(self) -> None:
        self.conductor.close()


class Stage:
    """What a scenario gets: a directory of its own, the bundles and the key file, and what it starts is ended."""

    def __init__(self, directory: Path, bundles: dict[str, Path], key_file: Path):
        directory.mkdir(parents=True)
        self.directory, self.bundles, self.key_file = directory, bundles, key_file
        self.agents: list[AgentProcess] = []
        self.shows: list[Show] = []
        self.devices: list[OnPath] = []

    def on_path(self, agent: AgentProcess, rule=None, change=None) -> OnPath:
        """A device on the path to ``agent``; a show reaches the agent through it with ``via``."""
        device = OnPath(agent.wait_listening(), rule, change)
        self.devices.append(device)
        return device

    def agent(self, name: str = "left", bundle: str = "v1.2", **options) -> AgentProcess:
        """Start an agent that runs the bundle of hardware version ``bundle`` on a robot of that version, or of
        ``robot_version``. Returns at once; :class:`Show` waits for its port."""
        options.setdefault("robot_version", bundle)
        directory = options.pop("directory", self.directory / name)
        agent = AgentProcess(directory, name, self.bundles[bundle], self.key_file, **options)
        agent.bundle_version = bundle
        self.agents.append(agent)
        return agent

    def show(self, agents: dict[str, AgentProcess], **options) -> Show:
        show = Show(self.directory, self.key_file, agents, **options)
        self.shows.append(show)
        return show

    def close(self) -> None:
        for show in self.shows:
            with contextlib.suppress(Exception):
                show.close()
        for device in self.devices:
            device.close()
        for agent in self.agents:
            agent.close()

    def output(self) -> str:
        lines = []
        for show in self.shows:
            with contextlib.suppress(Exception):
                lines += [f"  conductor| {event['text']}" for event in show.state()["log"]]
        return "\n".join([*lines, *(agent.output() for agent in self.agents)])


def results_of(show: Show) -> dict[str, dict]:
    """Every robot's last result as its agent reports it once the dance process is gone."""
    rows = show.wait_robots(protocol.AGENT_DONE, protocol.AGENT_IDLE)
    return {name: row["result"] for name, row in rows.items()}


def started_on_time(log: dict) -> dict:
    """The show log ``log`` as it is, unless a dance process refused its start because the machine woke it later
    than the runtime's limit: :class:`MachineBusy`."""
    for name, robot in log["robots"].items():
        if "after its start time" in (robot["reason"] or ""):
            raise MachineBusy(f"{name}: {robot['reason']}")
    return log


# -- scenarios: each returns what it saw, for the tests


def scenario_one_robot(stage: Stage) -> dict:
    """Check, prepare, arm, GO and the whole dance of one v1.2 robot whose agent's clock is 1234.5 s ahead."""
    bundle = stage.bundles["v1.2"]
    sha256 = run_dance.load_dance_contract(bundle).sha256
    left = stage.agent("left", "v1.2", clock_offset=1234.5, dance=("--duration", "1", *DEFAULT_START_LIMIT))
    show = stage.show({"left": left}, expect={"left": {"model_version": "v1.2", "contract_sha256": sha256}})
    seen: dict = {"clock_offset": left.clock_offset, "sha256": sha256, "idle": show.row("left")}
    seen["idle_state"] = show.state()["show"]["state"]
    show.conductor.check("left")
    seen["check"] = show.wait_row(
        "left", lambda row: row["state"] == "IDLE" and row["result"] is not None, "the check's result"
    )["result"]
    seen["ready"] = show.to_ready()["left"]
    pid = show.child_pids()["left"]
    show.conductor.arm()
    seen["armed"] = show.state()
    seen["t0"] = show.conductor.go()
    seen["countdown"] = show.state()
    seen["log"] = started_on_time(show.finish())
    seen["final"] = show.state()
    seen["gone"] = wait_until(lambda: process_gone(pid), "the dance process is gone")
    seen["records"], seen["commands"] = left.records(), left.commands()
    seen["log_path"] = Path(seen["final"]["show"]["log"])
    seen["log_root"] = stage.directory / "shows_log_expo"
    timing = timing_of(show_record(seen["records"]), left.clock_offset)
    seen["measured"] = {
        "step0_delay_ms": 1000.0 * timing["step0_delay"],
        "step0_after_console_start_ms": 1000.0 * (timing["step0"] - seen["t0"]),
        "start_time_error_ms": 1000.0 * (timing["start"] - seen["t0"]),
        "clock_uncertainty_ms": 1000.0 * seen["log"]["robots"]["left"]["clock"]["go"]["uncertainty"],
    }
    return seen


def scenario_two_robots(stage: Stage) -> dict:
    """A v1.2 and a v1.3 robot with different start offsets and clocks 1555.5 s apart, and music whose page
    confirms it."""
    offsets = {"left": 0.0, "right": 0.35}
    dance = ("--duration", "1", *DEFAULT_START_LIMIT)
    agents = {
        "left": stage.agent("left", "v1.2", clock_offset=1234.5, dance=dance),
        "right": stage.agent("right", "v1.3", clock_offset=-321.0, dance=dance),
    }
    show = stage.show(agents, start_offset=offsets, audio=True)
    seen: dict = {"offsets": offsets, "clock_offsets": {name: agent.clock_offset for name, agent in agents.items()}}
    seen["ready"] = show.to_ready()
    seen["ready_state"] = show.state()
    seen["t0"] = t0 = show.go()
    countdown = show.state()
    seen["countdown"] = countdown
    # what the page does: schedule the song for the target instant and tell the console so
    audio = countdown["audio"]
    show.conductor.audio_scheduled(
        countdown["show"]["id"],
        {"scheduled_console_time": audio["target"] + 0.002, "when": 12.5, "sample_rate": 48000, "mapping": "test"},
    )
    # a show whose robots are already through is past RUNNING
    show.wait_show(protocol.CONDUCTOR_RUNNING, protocol.CONDUCTOR_FINISHED)
    # the page names the show with every entry: the table counts the pairs of the show's own song only
    show_id = countdown["show"]["id"]
    show.conductor.audio_log(
        [
            {"kind": "timestamp", "show_id": show_id, "context_time": 12.5, "performance_time": 1000.0 * t0},
            {
                "kind": "timestamp",
                "show_id": show_id,
                "context_time": 13.0,
                "performance_time": 1000.0 * (t0 + 0.5001),
            },
            # the last pair of the show before, which a page may still hold when the next one begins
            {"kind": "timestamp", "show_id": "an-earlier-show", "context_time": 99.0, "performance_time": 5.0},
        ]
    )
    seen["log"] = started_on_time(show.finish())
    seen["final"] = show.state()
    seen["records"] = {name: agent.records() for name, agent in agents.items()}
    seen["commands"] = {name: agent.commands() for name, agent in agents.items()}
    timings = {name: timing_of(show_record(seen["records"][name]), agents[name].clock_offset) for name in agents}
    seen["measured"] = {
        "step0_delay_ms": {name: 1000.0 * timing["step0_delay"] for name, timing in timings.items()},
        "step0_difference_ms": 1000.0 * (timings["right"]["step0"] - timings["left"]["step0"]),
        "start_offset_difference_ms": 1000.0 * (offsets["right"] - offsets["left"]),
        "clock_uncertainty_ms": {
            name: 1000.0 * seen["log"]["robots"][name]["clock"]["go"]["uncertainty"] for name in agents
        },
    }
    return seen


def scenario_wrong_version(stage: Stage) -> dict:
    """The agent of a v1.3 robot runs the v1.2 bundle: it never gets ready, the show of both is not armed, and the
    other robot dances alone once the preset leaves the wrong one out."""
    left = stage.agent("left", "v1.2", dance=("--duration", "0.6"))
    right = stage.agent("right", "v1.2", robot_version="v1.3", dance=("--duration", "0.6"))
    seen: dict = {}
    # the operator took the bundle's version for the robot's: only the robot itself tells
    both = stage.show({"left": left, "right": right}, name="both")
    both.conductor.check("right")
    seen["check"] = both.wait_row(
        "right", lambda row: row["state"] == "IDLE" and row["result"] is not None, "the check's result"
    )["result"]
    for name in ("left", "right"):
        both.conductor.prepare(name, confirmed=True)
    both.wait_robots("READY", names=["left"])
    seen["right"] = both.wait_row("right", lambda row: row["state"] == "DONE", "the dance process gave up")
    seen["both_state"] = both.state()
    with pytest.raises(ConductorError) as refused:
        both.conductor.arm()
    seen["arm_refused"] = str(refused.value)
    seen["left_after_refusal"] = both.row("left")["state"]
    both.conductor.cancel("left")
    both.wait_robots("DONE", names=["left"])
    both.close()
    # the preset that names the robot's real version: the agent's bundle does not fit it
    named = stage.show({"left": left, "right": right}, name="named", expect={"right": {"model_version": "v1.3"}})
    seen["named_row"] = named.wait_row("right", lambda row: row["problems"], "the problem is shown")
    with pytest.raises(ConductorError) as refused:
        named.conductor.prepare("right", confirmed=True)
    seen["prepare_refused"] = str(refused.value)
    with pytest.raises(ConductorError) as refused:
        named.conductor.arm()
    seen["named_arm_refused"] = str(refused.value)
    seen["right_runs"] = len(right.records())
    named.close()
    # without the wrong robot
    solo = stage.show({"left": left}, name="solo")
    solo.to_ready()
    seen["t0"] = solo.go()
    seen["log"] = solo.finish()
    seen["records"] = left.records()
    seen["right_runs_after"] = len(right.records())
    return seen


def scenario_rehearsal(stage: Stage) -> dict:
    """An agent without --enable-motion: the whole show as a dry run, and once more right after."""
    agent = stage.agent("left", "v1.3", enable_motion=False, dance=("--duration", "1"))
    show = stage.show({"left": agent})
    seen: dict = {"idle": show.row("left"), "banners": show.state()["show"]["banners"]}
    show.conductor.check("left")
    show.wait_row("left", lambda row: row["state"] == "IDLE" and row["result"] is not None, "the check's result")
    seen["ready"] = show.to_ready()["left"]
    seen["t0"] = show.go()
    seen["log"] = show.finish()
    seen["finished"] = show.state()
    # the next rehearsal: the same console, the same agent
    show.to_ready()
    seen["second_t0"] = show.go()
    seen["second_log"] = show.finish()
    seen["records"], seen["commands"] = agent.records(), agent.commands()
    return seen


def stop_show(show: Show, seen: dict) -> dict:
    """Press STOP ALL and note how long each part of the stop took [s]: the agents' answers, the end of the dance
    processes, and the agents reporting the result."""
    pids = show.child_pids()
    seen["before"] = {name: show.row(name) for name in show.agents}
    seen["pids"] = pids
    pressed = time.perf_counter()
    seen["answers"] = show.conductor.stop_all()
    answered = time.perf_counter()
    wait_until(lambda: all(process_gone(pid) for pid in pids.values()), "the dance processes are gone", PATIENCE)
    gone = time.perf_counter()
    seen["results"] = results_of(show)
    reported = time.perf_counter()
    seen["stop_event"] = show.state()["show"]["stop"]
    seen["after"] = show.state()
    seen["records"] = {name: agent.records() for name, agent in show.agents.items()}
    seen["commands"] = {name: agent.commands() for name, agent in show.agents.items()}
    seen["logs"] = {name: agent.log_text() for name, agent in show.agents.items()}
    seen["pressed"] = pressed
    seen["measured"] = {
        "stop_answered_s": answered - pressed,
        "agent_answer_s": {name: entry["latency_s"] for name, entry in seen["stop_event"]["robots"].items()},
        "dance_processes_gone_s": gone - pressed,
        "results_reported_s": reported - pressed,
    }
    return seen


def scenario_stop_posture(stage: Stage) -> dict:
    agent = stage.agent("left", "v1.3", dance=("--duration", "1", "--posture-duration", "4"))
    show = stage.show({"left": agent})
    show.conductor.prepare("left", confirmed=True)
    show.wait_row("left", lambda row: (row["status"] or {}).get("phase") == "posture", "the posture move")
    time.sleep(0.3)
    return stop_show(show, {})


def scenario_stop_ready(stage: Stage) -> dict:
    agents = {"left": stage.agent("left", "v1.2"), "right": stage.agent("right", "v1.3")}
    show = stage.show(agents)
    show.to_ready()
    # the dance processes wait in their reads meanwhile
    time.sleep(0.3)
    return stop_show(show, {})


def scenario_stop_countdown(stage: Stage) -> dict:
    agents = {"left": stage.agent("left", "v1.2"), "right": stage.agent("right", "v1.3")}
    show = stage.show(agents)
    show.to_ready()
    seen: dict = {"t0": show.go()}
    show.wait_robots("COUNTDOWN")
    time.sleep(1.0)
    seen = stop_show(show, seen)
    seen["log"] = show.finish()
    return seen


def scenario_stop_dance(stage: Stage) -> dict:
    dance = ("--duration", "10")
    agents = {"left": stage.agent("left", "v1.2", dance=dance), "right": stage.agent("right", "v1.3", dance=dance)}
    show = stage.show(agents)
    show.to_ready()
    seen: dict = {"t0": show.go()}
    show.wait_robots("DANCING")
    time.sleep(0.5)
    seen = stop_show(show, seen)
    seen["log"] = show.finish()
    # the last command on a stream is the runtime's stop: zero base velocity, the joints held
    seen["measured"]["robot_stop_command_s"] = {
        name: commands[-1]["last_streamed_time"] - agents[name].clock_offset - seen["pressed"]
        for name, commands in seen["commands"].items()
    }
    return seen


def lost_link(stage: Stage, state: str, wait: float, dance: tuple[str, ...], agent: tuple[str, ...] = ()) -> dict:
    """Two robots; once both are in ``state`` (and ``wait`` seconds later) the operator is gone, so the console's
    heartbeats stop."""
    agents = {
        "left": stage.agent("left", "v1.2", dance=dance, agent=agent),
        "right": stage.agent("right", "v1.3", dance=dance, agent=agent),
    }
    show = stage.show(agents)
    show.to_ready()
    seen: dict = {"banners": show.state()["show"]["banners"], "t0": show.go()}
    show.wait_robots(state)
    time.sleep(wait)
    pids = show.child_pids()
    seen["before"] = {name: show.row(name) for name in agents}
    show.conductor.set_operator_attached(False)
    detached = time.perf_counter()
    wait_until(lambda: all(process_gone(pid) for pid in pids.values()), "the dance processes are gone")
    seen["gone_after"] = time.perf_counter() - detached
    seen["detached_at"] = detached
    seen["results"] = results_of(show)
    seen["log"] = show.finish()
    seen["final"] = show.state()
    seen["records"] = {name: agent.records() for name, agent in agents.items()}
    seen["commands"] = {name: agent.commands() for name, agent in agents.items()}
    seen["logs"] = {name: agent.log_text() for name, agent in agents.items()}
    seen["measured"] = {"dance_processes_gone_s": seen["gone_after"]}
    return seen


def scenario_link_loss_countdown(stage: Stage) -> dict:
    return lost_link(stage, "COUNTDOWN", 0.2, ("--duration", "1"))


def scenario_link_loss_dance(stage: Stage) -> dict:
    return lost_link(stage, "DANCING", 0.3, ("--duration", "10"))


def scenario_link_loss_continue(stage: Stage) -> dict:
    return lost_link(
        stage, "DANCING", 0.2, ("--duration", "3"), agent=("--on-link-loss", "continue", "--link-loss-timeout", "0.5")
    )


def robot_drops_out(stage: Stage, **preset) -> dict:
    """Two robots dance; the dance process of the left one is killed, as a crash would end it."""
    dance = ("--duration", "4")
    agents = {"left": stage.agent("left", "v1.2", dance=dance), "right": stage.agent("right", "v1.3", dance=dance)}
    show = stage.show(agents, **preset)
    show.to_ready()
    seen: dict = {"problems": show.state()["show"]["problems"], "t0": show.go()}
    show.wait_robots("DANCING")
    time.sleep(0.5)
    pids = show.child_pids()
    os.kill(pids["left"], signal.SIGKILL)
    killed = time.perf_counter()
    wait_until(lambda: process_gone(pids["right"]), "the other dance process is gone")
    seen["right_gone_after"] = time.perf_counter() - killed
    seen["log"] = show.finish()
    seen["final"] = show.state()
    seen["results"] = results_of(show)
    seen["records"] = {name: agent.records() for name, agent in agents.items()}
    seen["measured"] = {"other_robot_gone_s": seen["right_gone_after"]}
    return seen


def scenario_robot_stop_all(stage: Stage) -> dict:
    return robot_drops_out(stage)


def scenario_robot_stop_continue(stage: Stage) -> dict:
    # floor marks 10 m apart: the stages of 2 m x 2 m around them do not meet
    return robot_drops_out(
        stage, on_robot_stop="continue", position={"left": [0.0, 5.0, 0.0], "right": [0.0, -5.0, 0.0]}
    )


def scenario_audio_not_confirmed(stage: Stage) -> dict:
    """A show with music whose page never confirms that the song is scheduled."""
    agents = {"left": stage.agent("left", "v1.2"), "right": stage.agent("right", "v1.3")}
    show = stage.show(agents, audio=True)
    show.to_ready()
    seen: dict = {"t0": show.go(), "countdown": show.state()}
    pids = show.child_pids()
    seen["log"] = show.finish()
    seen["finished_at"] = time.perf_counter()
    wait_until(lambda: all(process_gone(pid) for pid in pids.values()), "the dance processes are gone")
    seen["final"] = show.state()
    seen["results"] = results_of(show)
    seen["records"] = {name: agent.records() for name, agent in agents.items()}
    seen["commands"] = {name: agent.commands() for name, agent in agents.items()}
    return seen


def scenario_agent_killed(stage: Stage) -> dict:
    """The agent is killed in the middle of the dance: nothing is left that could stop the dance process."""
    agent = stage.agent("left", "v1.2", dance=("--duration", "10"))
    # the result of a robot whose agent is gone never comes: the show log is not kept waiting for it for long
    show = stage.show({"left": agent}, timing=ConductorTiming(results_timeout=2.0))
    show.to_ready()
    seen: dict = {"t0": show.go()}
    show.wait_robots("DANCING")
    time.sleep(0.5)
    pid = show.child_pids()["left"]
    seen["alive_before"] = not process_gone(pid)
    agent.kill()
    killed = time.perf_counter()
    wait_until(lambda: process_gone(pid), "the dance process ends with its agent")
    seen["gone_after"] = time.perf_counter() - killed
    seen["records"], seen["commands"] = agent.records(), agent.commands()
    seen["log"] = show.finish()
    seen["final"] = show.state()
    seen["measured"] = {"dance_process_gone_s": seen["gone_after"]}
    return seen


class Flood:
    """Requests to one agent's API from several threads, each as fast as it is answered, until :meth:`stop`.

    What a noisy or hostile network may send: clock exchanges on one connection and on a new connection each
    and without the random number an agent signs its answer for, a second console that asks for the status and
    tries every command, sessions and stops signed with another key and with the right key for a robot of another
    name, requests without a signature, and bodies beyond the size limit. None of it may do anything to the
    robot, and :attr:`counts` tells how each kind was answered.

    All of it comes from one address, as everything does on 127.0.0.1, the console's own requests included: an
    agent serves one address on 16 connections at a time and closes one more at once. The seven kinds that keep
    one connection each stay below that, and a request on a connection of its own that meets the limit counts as
    ``error``.
    """

    def __init__(self, port: int, key: bytes, agent: str):
        self.port, self.key, self.agent = port, key, agent
        self.counts: collections.Counter = collections.Counter()
        self.viewer_was_controller: bool | None = None
        self._stopping = threading.Event()
        kinds = (self._clock, self._clock_new_connection, self._clock_without_number, self._viewer_status)
        kinds += (self._viewer_commands, self._other_key, self._other_name, self._unsigned, self._oversized)
        self._threads = [threading.Thread(target=self._run, args=(kind,), daemon=True) for kind in kinds]
        self.seconds = 0.0

    def start(self) -> None:
        self._started = time.perf_counter()
        for thread in self._threads:
            thread.start()

    def stop(self) -> None:
        self._stopping.set()
        for thread in self._threads:
            thread.join(PATIENCE)
        self.seconds = time.perf_counter() - self._started

    def _run(self, kind) -> None:
        name = kind.__name__.lstrip("_")
        client = JsonHttpClient("127.0.0.1", self.port, timeout=2.0)
        try:
            for status in kind(client):
                self.counts[f"{name} {status}"] += 1
                if self._stopping.is_set():
                    break
        finally:
            client.close()

    def _answers(self, send):
        """The status of each answer to ``send()``, again and again; ``error`` for a request that got none."""
        while True:
            try:
                yield send()[0]
            except HttpClientError:
                yield "error"

    def _clock(self, client):
        return self._answers(lambda: client.get(clock_request()))

    def _clock_new_connection(self, client):
        return self._answers(lambda: request_once("127.0.0.1", self.port, "GET", clock_request()))

    def _clock_without_number(self, client):
        return self._answers(lambda: client.get(protocol.PATH_TIME))

    def _viewer(self, client) -> RequestSigner:
        signer, reply = second_console(self.key, self.agent, client.post)
        self.viewer_was_controller = bool(self.viewer_was_controller or reply[protocol.FIELD_CONTROLLER])
        return signer

    def _viewer_status(self, client):
        signer, path = self._viewer(client), protocol.PATH_STATUS
        return self._answers(lambda: client.get(path, lambda: signer.headers("GET", path)))

    def _viewer_commands(self, client):
        signer = self._viewer(client)
        if self.viewer_was_controller:
            # a console that the agent obeys must not send these
            return iter(())
        commands = [
            (protocol.PATH_GO, {"show_id": "x", "time": 0.0}),
            (protocol.PATH_CANCEL, {}),
            (protocol.PATH_DISARM, {}),
            (protocol.PATH_PREPARE, {"confirmed": True}),
        ]
        turn = iter(range(10**9))

        def send():
            path, message = commands[next(turn) % len(commands)]
            body = protocol.encode_body(message)
            return client.post(path, body, lambda: signer.headers("POST", path, body))

        return self._answers(send)

    def _other_key(self, client):
        return self._sessions_and_stops(client, RequestSigner(bytes(range(100, 132)), agent=self.agent))

    def _other_name(self, client):
        # the right key, as the console of the robot next to this one holds it
        return self._sessions_and_stops(client, RequestSigner(self.key, agent=f"not-{self.agent}"))

    def _sessions_and_stops(self, client, signer: RequestSigner):
        turn = iter(range(10**9))

        def send():
            if next(turn) % 2:
                headers, body = signer.session_request()
                return client.post(protocol.PATH_SESSION, body, headers)
            headers, body = signer.stop_request({"reason": "not the console"})
            return client.post(protocol.PATH_STOP, body, headers)

        return self._answers(send)

    def _unsigned(self, client):
        return self._answers(lambda: client.post(protocol.PATH_STOP, b"{}"))

    def _oversized(self, client):
        body = b"x" * (protocol.MAX_REQUEST_BYTES + 1)
        return self._answers(lambda: request_once("127.0.0.1", self.port, "POST", protocol.PATH_HEARTBEAT, body))


LOAD_LIMITS = {
    "lateness_max": DEFAULTS.max_loop_delay,
    "slip_max": DEFAULTS.schedule_slip_limit(),
    "state_age_max": DEFAULTS.max_state_age,
}
"""What the load test holds a dance to [s], by the key of :func:`timing_of`: the runtime's default limits."""


def scenario_load(stage: Stage) -> dict:
    """Two shows of one robot each, side by side: the agent of one is flooded with requests from the GO to the
    end of its dance, the other is left alone."""
    dance = ("--duration", "4")
    agents = {name: stage.agent(name, "v1.2", dance=dance) for name in ("quiet", "flooded")}
    shows = {name: stage.show({name: agent}, name=name) for name, agent in agents.items()}
    for show in shows.values():
        show.to_ready()
    seen: dict = {"t0": {name: show.go() for name, show in shows.items()}}
    flood = Flood(agents["flooded"].port, load_key(stage.key_file), "flooded")
    flood.start()
    try:
        seen["logs"] = {name: show.finish() for name, show in shows.items()}
    finally:
        flood.stop()
    seen["flood"] = dict(flood.counts)
    seen["flood_seconds"] = flood.seconds
    seen["viewer_was_controller"] = flood.viewer_was_controller
    seen["records"] = {name: agent.records() for name, agent in agents.items()}
    seen["agent_logs"] = {name: agent.log_text() for name, agent in agents.items()}
    seen["timing"] = {name: timing_of(show_record(seen["records"][name]), 0.0) for name in agents}
    seen["measured"] = {
        name: {
            "step0_delay_ms": 1000.0 * timing["step0_delay"],
            "step_lateness_max_ms": 1000.0 * timing["lateness_max"],
            "schedule_slip_max_ms": 1000.0 * timing["slip_max"],
            "state_age_max_ms": 1000.0 * timing["state_age_max"],
            "compute_time_ms": seen["records"][name][-1]["summary"]["compute_time_ms"],
            "send_time_ms": seen["records"][name][-1]["summary"]["send_time_ms"],
        }
        for name, timing in seen["timing"].items()
    }
    seen["measured"]["flood_requests"] = sum(flood.counts.values())
    seen["measured"]["flood_requests_per_s"] = sum(flood.counts.values()) / flood.seconds
    # the dances run without these limits so that a busy machine shows as figures, not as a stopped dance
    late = {
        name: {key: round(1000.0 * timing[key], 1) for key, limit in LOAD_LIMITS.items() if timing[key] >= limit}
        for name, timing in seen["timing"].items()
    }
    late = {name: found for name, found in late.items() if found}
    if late:
        text = f"beyond the runtime's default limits [ms]: {late}"
        # a quiet dance that is late too says that the machine is busy, and nothing of the flood
        raise ControlBusy(text, seen) if "quiet" in late else MachineBusy(text)
    return seen


REPLAYED = (protocol.PATH_PREPARE, protocol.PATH_ARM, protocol.PATH_GO)
"""Paths of the recorded requests that the replay scenario sends again."""


def resend(port: int, request: tuple[str, str, dict, bytes]) -> tuple[int, dict]:
    """Send a recorded request once more, byte for byte, on a connection of its own."""
    method, path, headers, body = request
    return request_once("127.0.0.1", port, method, path, body if method == "POST" else None, headers)


def scenario_replay(stage: Stage) -> dict:
    """Somebody recorded the console's signed requests of a show and sends them again: to the same agent, and to
    the agent after it was started again."""
    dance = ("--duration", "0.6")
    agent = stage.agent("left", "v1.2", dance=dance)
    show = stage.show({"left": agent}, record_requests=True)
    show.to_ready()
    show.go()
    show.finish()
    port = agent.port
    signer = show.signers["left"]
    recorded = {path: next(request for request in signer.sent if request[1] == path) for path in REPLAYED}
    seen: dict = {"recorded": sorted(recorded), "runs_before": len(agent.records())}
    seen["heartbeats"] = [json.loads(body) for _, path, _, body in signer.sent if path == protocol.PATH_HEARTBEAT]
    seen["bodies"] = {path: json.loads(request[3]) for path, request in recorded.items()}
    seen["go"] = {key: value for key, value in seen["bodies"][protocol.PATH_GO].items() if key != "challenge"}
    seen["same_agent"] = {path: resend(port, request) for path, request in recorded.items()}
    time.sleep(0.5)
    seen["row_after_replay"] = show.row("left")
    seen["runs_after_replay"] = len(agent.records())
    # a second console that has a session of its own with the first agent
    key = load_key(stage.key_file)

    def post(path: str, body: bytes, headers: dict) -> tuple[int, dict]:
        return request_once("127.0.0.1", port, "POST", path, body, headers)

    other, _ = second_console(key, "left", post)
    seen["exit_code"] = agent.close()
    again = stage.agent("left", "v1.2", dance=dance, port=port)
    again.wait_listening()
    seen["restarted"] = {path: resend(port, request) for path, request in recorded.items()}
    old_session = {}
    for method, path, message in (
        ("GET", protocol.PATH_STATUS, None),
        ("POST", protocol.PATH_HEARTBEAT, {}),
        ("POST", protocol.PATH_PREPARE, {"confirmed": True}),
        ("POST", protocol.PATH_ARM, {"show_id": "x"}),
    ):
        if path in protocol.CHALLENGE_PATHS:
            # with the newest challenge of the agent that runs now: all that is old about them is the session
            message = {**message, protocol.FIELD_CHALLENGE: challenge_of(key, "left", post)}
        body = protocol.encode_body(message) if message is not None else None
        headers = other.headers(method, path, body or b"")
        old_session[path] = request_once("127.0.0.1", port, method, path, body, headers)
    seen["old_session"] = old_session
    # the console itself finds its session gone, opens a new one and is the controller of the idle agent again
    seen["row_after_restart"] = show.wait_row(
        "left", lambda row: row["online"] and row["state"] == "IDLE" and row["controller"], "the new session"
    )
    time.sleep(0.5)
    seen["runs_after_restart"] = len(again.records())
    seen["child_after_restart"] = show.row("left")["status"]["child"]
    return seen


# -- scenarios with somebody on the network path


def scenario_held_prepare(stage: Stage) -> dict:
    """Somebody on the path holds the console's Prepare back, with everything after it, and lets it go when the
    challenge it carries is older than an agent accepts."""
    agent = stage.agent("left", "v1.2", dance=("--duration", "1"))
    held: list[tuple[float, bytes]] = []
    blocked = threading.Event()

    def rule(method: str, path: str, raw: bytes):
        if path == protocol.PATH_PREPARE and not held:
            held.append((time.perf_counter(), raw))
            blocked.set()
        return DROP if blocked.is_set() else FORWARD

    device = stage.on_path(agent, rule)
    show = stage.show({"left": agent}, via={"left": device})
    seen: dict = {"before": show.row("left")}
    with pytest.raises(ConductorError) as refused:
        show.conductor.prepare("left", confirmed=True)
    seen["console_said"] = str(refused.value)
    [(taken, raw)] = held
    time.sleep(max(0.0, taken + protocol.CHALLENGE_LIFETIME + 0.25 - time.perf_counter()))
    seen["row_while_held"] = show.row("left")
    seen["held_for"] = time.perf_counter() - taken
    seen["held_body"] = json.loads(raw.partition(b"\r\n\r\n")[2])
    # the bytes as the console signed them, from somebody without the key, and once more
    seen["let_go"] = send_recorded(agent.port, raw)
    seen["let_go_again"] = send_recorded(agent.port, raw)
    time.sleep(0.5)
    seen["log_after"] = agent.log_text()
    seen["runs_after"] = len(agent.records())
    # the path is free again: the console finds its robot as it left it, and a Prepare signed now is followed
    blocked.clear()
    seen["row_back"] = show.wait_row("left", lambda row: row["online"], "the agent answers again")
    show.conductor.prepare("left", confirmed=True)
    seen["ready"] = show.wait_robots("READY")["left"]
    show.conductor.stop_all()
    results_of(show)
    seen["commands"] = agent.commands()
    seen["measured"] = {"held_for_s": seen["held_for"]}
    return seen


def scenario_cross_wired(stage: Stage) -> dict:
    """Somebody on the path delivers what the console sends to the robot ``left`` to the agent of ``right`` and
    the reverse, and puts the expected name into the answers. Both agents hold the show's one key."""
    dance = ("--duration", "1")
    agents = {"left": stage.agent("left", "v1.2", dance=dance), "right": stage.agent("right", "v1.2", dance=dance)}

    def renamed(old: str, new: str):
        def change(method: str, path: str, raw: bytes) -> bytes:
            return with_json_body(raw, lambda body: {**body, "name": new} if body.get("name") == old else body)

        return change

    at_left = stage.on_path(agents["right"], change=renamed("right", "left"))
    at_right = stage.on_path(agents["left"], change=renamed("left", "right"))
    wired = stage.show(agents, name="wired", via={"left": at_left, "right": at_right}, online=False)
    seen: dict = {
        "rows": {
            name: wired.wait_row(name, lambda row: NOT_THIS_CONSOLES_ROBOT in row["problems"], "the refusal is shown")
            for name in agents
        }
    }
    seen["show_state"] = wired.state()["show"]["state"]
    for what, command in (("prepare", lambda: wired.conductor.prepare("left", confirmed=True)), ("check", None)):
        with pytest.raises(ConductorError) as refused:
            (command or (lambda: wired.conductor.check("left")))()
        seen[f"{what}_refused"] = str(refused.value)
    seen["stop_answers"] = wired.conductor.stop_all()
    seen["stop_event"] = wired.state()["show"]["stop"]
    seen["rows_after_stop"] = {name: wired.row(name) for name in agents}
    time.sleep(0.5)
    # what each agent was handed, and how it answered: the requests for the other robot
    seen["delivered"] = {
        "left": sorted({(method, path, status) for _, method, path, status in at_right.delivered}),
        "right": sorted({(method, path, status) for _, method, path, status in at_left.delivered}),
    }
    seen["logs"] = {name: agent.log_text() for name, agent in agents.items()}
    seen["runs"] = {name: len(agent.records()) for name, agent in agents.items()}
    seen["commands"] = {name: agent.commands() for name, agent in agents.items()}
    wired.close()
    # the same console, agents and key without the device: nothing else was wrong
    direct = stage.show(agents, name="direct")
    seen["direct_rows"] = {name: direct.row(name) for name in agents}
    return seen


CLOCK_SHIFT = 5.0
"""What the device of :func:`scenario_forged_clock` adds to the clock readings of an agent's answer [s]."""


def scenario_forged_clock(stage: Stage) -> dict:
    """Somebody on the path adds five seconds to both clock readings in the answers of one robot's agent: first to
    every answer, then to every third."""
    dance = ("--duration", "0.6")
    agents = {
        "left": stage.agent("left", "v1.2", clock_offset=1234.5, dance=dance),
        "right": stage.agent("right", "v1.3", clock_offset=-77.25, dance=dance),
    }
    forging = {"every": 1, "answers": 0, "forged": 0}

    def change(method: str, path: str, raw: bytes) -> bytes:
        if path != protocol.PATH_TIME:
            return raw
        forging["answers"] += 1
        if forging["answers"] % forging["every"]:
            return raw
        forging["forged"] += 1
        readings = (protocol.FIELD_T_RECEIVE, protocol.FIELD_T_SEND)
        return with_json_body(raw, lambda body: {**body, **{name: body[name] + CLOCK_SHIFT for name in readings}})

    device = stage.on_path(agents["left"], change=change)
    show = stage.show(agents, via={"left": device})
    show.to_ready()
    seen: dict = {"clock_offsets": {name: agent.clock_offset for name, agent in agents.items()}}
    with pytest.raises(ConductorError) as refused:
        show.conductor.arm()
    seen["arm_refused"] = str(refused.value)
    seen["all_forged"] = dict(forging)
    seen["after_refusal"] = show.state()
    forging.update(every=3, answers=0, forged=0)
    seen["t0"] = show.go()
    seen["log"] = show.finish()
    seen["some_forged"] = dict(forging)
    seen["records"] = {name: agent.records() for name, agent in agents.items()}
    go = seen["log"]["robots"]["left"]["clock"]["go"]
    seen["measured"] = {
        "left_offset_error_ms": 1000.0 * (go["offset"] - agents["left"].clock_offset),
        "left_valid_exchanges": go["samples"],
    }
    return seen


def scenario_stop_overtakes_prepare(stage: Stage) -> dict:
    """The operator presses STOP ALL while a Prepare is on its way to the agent: the stop, on a connection of its
    own, arrives first and finds nothing to stop, and the Prepare arrives after it. Then the operator prepares
    again."""
    agent = stage.agent("left", "v1.3", dance=("--duration", "1", "--posture-duration", "4"))
    let_go = threading.Event()
    device = stage.on_path(agent, lambda method, path, raw: let_go if path == protocol.PATH_PREPARE else FORWARD)
    show = stage.show({"left": agent}, via={"left": device})
    said: list[str] = []

    def prepare() -> None:
        try:
            show.conductor.prepare("left", confirmed=True)
        except ConductorError as error:
            said.append(str(error))
        else:
            said.append("the Prepare was answered, and the console said nothing")

    operator = threading.Thread(target=prepare, daemon=True)
    operator.start()
    wait_until(lambda: any(path == protocol.PATH_PREPARE for _, _, path, _ in device.seen), "the Prepare is sent")
    seen: dict = {"first_stop": show.conductor.stop_all()}
    seen["delivered_before"] = [path for _, _, path, _ in device.delivered]
    let_go.set()
    operator.join(PATIENCE)
    seen["console_said"] = said
    # the stop the console sent again when the Prepare was back is answered too
    seen["row"] = show.wait_row("left", lambda row: row["stop"] is None, "the second stop is confirmed")
    seen["show_state"] = show.state()["show"]["state"]
    watched = (protocol.PATH_STOP, protocol.PATH_PREPARE)
    seen["order"] = [(path, status) for _, _, path, status in sorted(device.delivered) if path in watched]
    seen["log"] = agent.log_text()
    seen["commands"] = agent.commands()
    # the operator's next word, made after the stop
    show.conductor.prepare("left", confirmed=True)
    seen["next"] = show.wait_row("left", lambda row: row["state"] != "IDLE", "the next Prepare is taken")["state"]
    show.conductor.stop_all()
    show.wait_row("left", lambda row: row["state"] in protocol.AGENT_FREE_STATES and row["result"], "it is stopped")
    return seen


def scenario_stop_cannot_arrive(stage: Stage) -> dict:
    """Two robots dance, and no stop gets through to one of them: the device on its path drops every stop request
    and lets everything else pass. The operator presses STOP ALL."""
    return stop_meets_a_device(stage, DROP)


def scenario_forged_stop_answer(stage: Stage) -> dict:
    """The same, with a device that answers every stop request itself: 200 and a body that says all is well, at
    once. The agent never sees a stop."""
    made_up = {"ok": True, "state": "DONE", "child": {"alive": False, "stop_cause": "operator_stop"}}
    return stop_meets_a_device(stage, http_answer(200, made_up))


def stop_meets_a_device(stage: Stage, action) -> dict:
    """Two robots dance; the device on the path to the left one does ``action`` with every stop request (see
    :class:`OnPath`) and lets everything else pass. The operator presses STOP ALL."""
    dance = ("--duration", "10")
    agents = {"left": stage.agent("left", "v1.2", dance=dance), "right": stage.agent("right", "v1.3", dance=dance)}
    device = stage.on_path(agents["left"], lambda method, path, raw: action if path == protocol.PATH_STOP else FORWARD)
    show = stage.show(agents, via={"left": device})
    show.to_ready()
    seen: dict = {"t0": show.go()}
    show.wait_robots("DANCING")
    time.sleep(0.5)
    pids = show.child_pids()
    seen["before"] = {name: show.row(name) for name in agents}
    pressed = time.perf_counter()
    seen["answers"] = show.conductor.stop_all()
    seen["answered_after"] = time.perf_counter() - pressed
    gone: dict[str, float] = {}
    shown: dict = {"results": [], "problems": [], "banners": [], "arm": []}

    def all_gone() -> bool:
        # what the page shows of the robot meanwhile
        state = show.state()
        row = next(robot for robot in state["robots"] if robot["name"] == "left")
        if row["stop"] is not None and row["stop"]["result"] not in shown["results"]:
            shown["results"].append(row["stop"]["result"])
            shown["problems"].append(row["problems"])
            shown["banners"].append([banner["kind"] for banner in state["show"]["banners"]])
        for name, pid in pids.items():
            if name not in gone and process_gone(pid):
                gone[name] = time.perf_counter() - pressed
        return len(gone) == len(pids)

    wait_until(all_gone, "the dance processes are gone")
    seen["gone_after"], seen["shown"] = gone, shown
    seen["results"] = results_of(show)
    # the agent's status then tells the console that no dance process is left: the stop is confirmed by that
    show.wait_row("left", lambda row: row["stop"] is None, "the stop is confirmed")
    confirmed = time.perf_counter() - pressed
    seen["stop_event"] = show.state()["show"]["stop"]
    seen["log"] = show.finish()
    wait_until(
        lambda: any(path == protocol.PATH_HEARTBEAT and at - pressed > confirmed for at, _, path, _ in device.seen),
        "the heartbeats flow again",
    )
    seen["requests"] = [(at - pressed, method, path) for at, method, path, _ in device.seen]
    seen["delivered_stops"] = [status for _, _, path, status in device.delivered if path == protocol.PATH_STOP]
    seen["stop_period"] = show.conductor.timing.stop_period
    seen["logs"] = {name: agent.log_text() for name, agent in agents.items()}
    seen["records"] = {name: agent.records() for name, agent in agents.items()}
    seen["measured"] = {
        "stop_all_returned_s": seen["answered_after"],
        "dance_processes_gone_s": gone,
        "stop_confirmed_s": confirmed,
        "stop_attempts": seen["stop_event"]["robots"]["left"]["attempts"],
    }
    return seen


def scenario_lossy_heartbeats(stage: Stage) -> dict:
    """A link that is bad and nothing else, for the whole dance: every heartbeat and every answer to one is up
    to 300 ms late, each by its own amount, and every fifth heartbeat is lost. Nobody attacks and the console
    is there all the time."""
    agent = stage.agent("left", "v1.2", dance=("--duration", "10"))
    randomly = random.Random(20261229)
    numbers = itertools.count(1)
    lossy = threading.Event()
    lost: list[float] = []

    def rule(method: str, path: str, raw: bytes):
        if not lossy.is_set() or path != protocol.PATH_HEARTBEAT:
            return FORWARD
        if next(numbers) % 5 == 0:
            lost.append(time.perf_counter())
            return DROP
        return randomly.uniform(0.0, 0.3)

    def change(method: str, path: str, raw: bytes) -> bytes:
        if lossy.is_set() and path == protocol.PATH_HEARTBEAT:
            time.sleep(randomly.uniform(0.0, 0.3))
        return raw

    device = stage.on_path(agent, rule, change)
    show = stage.show({"left": agent}, via={"left": device})
    show.to_ready()
    seen: dict = {"t0": show.go()}
    show.wait_robots("DANCING")
    lossy.set()
    began = time.perf_counter()
    seen["log"] = show.finish()
    ended = time.perf_counter()
    lossy.clear()
    seen["results"] = results_of(show)
    during = [entry for entry in device.delivered if entry[2] == protocol.PATH_HEARTBEAT and began <= entry[0] < ended]
    seen["answers"] = [status for _, _, _, status in during]
    seen["longest_gap"] = max((later[0] - earlier[0] for earlier, later in itertools.pairwise(during)), default=None)
    seen["lost"] = len([at for at in lost if at < ended])
    seen["sent"] = len(
        [at for at, _, path, _ in device.seen if path == protocol.PATH_HEARTBEAT and began <= at < ended]
    )
    seen["logs"] = agent.log_text()
    seen["events"] = [event["text"] for event in seen["log"]["events"]]
    seen["measured"] = {
        "heartbeats_sent": seen["sent"],
        "heartbeats_lost": seen["lost"],
        "heartbeats_stale": seen["answers"].count(409),
        "longest_gap_between_delivered_heartbeats_s": seen["longest_gap"],
    }
    return seen


BANK_FEED_PERIOD = 1.5
"""How often the device of :func:`scenario_banked_heartbeats` lets one of the heartbeats it holds go [s]: often
enough for an agent that counts every heartbeat with a right signature and a new counter (link-loss time 2 s)."""


def scenario_banked_heartbeats(stage: Stage) -> dict:
    """Known issue 19. From some moment of the dance on, the device on the path keeps every heartbeat of the
    console and lets them go one by one, in the order they were signed, one every 1.5 s; everything else of the
    console it drops, the stops included. The console hears nothing, calls the robot lost and stops the show,
    which the robot never learns; from then on the console signs no heartbeat. The device goes on feeding the
    agent with the ones it holds."""
    agent = stage.agent("left", "v1.2", dance=("--duration", "30"))
    banking, done = threading.Event(), threading.Event()
    bank: list[threading.Event] = []
    guard = threading.Lock()

    def rule(method: str, path: str, raw: bytes):
        if not banking.is_set():
            return FORWARD
        if path != protocol.PATH_HEARTBEAT:
            return DROP
        with guard:
            bank.append(threading.Event())
            return bank[-1]

    device = stage.on_path(agent, rule)
    show = stage.show({"left": agent}, via={"left": device})
    show.to_ready()
    seen: dict = {"t0": show.go()}
    show.wait_robots("DANCING")
    time.sleep(1.0)
    pid = show.child_pids()["left"]
    seen["before"] = show.row("left")
    # the test's own look at the agent, past the device: a second console, which only watches
    key = load_key(stage.key_file)
    watcher = JsonHttpClient("127.0.0.1", agent.port, timeout=PATIENCE)
    viewer, session = second_console(key, "left", lambda path, body, headers: watcher.post(path, body, headers))
    seen["viewer_controls"] = session[protocol.FIELD_CONTROLLER]

    def feed() -> None:
        for number in itertools.count():
            if done.wait(BANK_FEED_PERIOD):
                return
            with guard:
                if number < len(bank):
                    bank[number].set()

    banking.set()
    began = time.perf_counter()
    threading.Thread(target=feed, daemon=True).start()
    stopped_at = None
    ages = []
    try:
        while stopped_at is None:
            assert time.perf_counter() - began < PATIENCE, "the agent never stopped its dance" + show.context()
            status, reply = watcher.get(protocol.PATH_STATUS, viewer.headers("GET", protocol.PATH_STATUS))
            assert status == 200, reply
            ages.append((time.perf_counter() - began, reply["heartbeat_age"]))
            if reply["child"]["stop_cause"] is not None or reply["state"] != "DANCING":
                stopped_at = time.perf_counter()
                seen["stopped_status"] = reply
            else:
                time.sleep(0.05)
        wait_until(lambda: process_gone(pid), "the dance process is gone")
        seen["gone_after"] = time.perf_counter() - began
        # the device is not out of heartbeats: it goes on for a while, to no effect
        time.sleep(2 * BANK_FEED_PERIOD)
    finally:
        done.set()
        watcher.close()
    signed = [at for at, _, path, _ in device.seen if path == protocol.PATH_HEARTBEAT and at >= began]
    seen["banked"] = len(signed)
    seen["last_signed"] = signed[-1] - began
    seen["stopped_after"] = stopped_at - began
    seen["stopped_after_last_signed"] = stopped_at - signed[-1]
    seen["fed"] = [
        (at - began, status)
        for at, _, path, status in device.delivered
        if path == protocol.PATH_HEARTBEAT and at >= began
    ]
    seen["other_delivered"] = [
        path for at, _, path, _ in device.delivered if path != protocol.PATH_HEARTBEAT and at >= began
    ]
    seen["heartbeat_ages"] = ages
    seen["console_stop"] = show.state()["show"]["stop"]
    seen["row"] = show.row("left")
    seen["logs"] = agent.log_text()
    seen["records"] = agent.records()
    seen["measured"] = {
        "heartbeats_banked": seen["banked"],
        "console_last_signed_s": seen["last_signed"],
        "agent_stopped_s": seen["stopped_after"],
        "agent_stopped_after_last_signed_s": seen["stopped_after_last_signed"],
        "fed": seen["fed"],
    }
    return seen


def scenario_console_lost_during_prepare(stage: Stage) -> dict:
    """The console disappears while the robot moves to its start posture, as when its process is killed or the
    operator PC or the network fails: from one moment on nothing reaches the agent, no stop either. The agent was
    told to let a dance go on without the console."""
    agent = stage.agent(
        "left",
        "v1.3",
        dance=("--duration", "1", "--posture-duration", "8"),
        agent=("--on-link-loss", "continue"),
    )
    show = stage.show({"left": agent})
    show.conductor.prepare("left", confirmed=True)
    show.wait_row("left", lambda row: (row["status"] or {}).get("phase") == "posture", "the posture move")
    # with its console there the move goes on beyond the silence an agent accepts
    time.sleep(protocol.LINK_LOSS_TIMEOUT_DEFAULT + 0.5)
    seen: dict = {"with_console": show.row("left")}
    pid = show.child_pids()["left"]
    seen["pid"] = pid
    show.conductor.close()
    lost = time.perf_counter()
    wait_until(lambda: process_gone(pid), "the dance process is gone")
    seen["gone_after"] = time.perf_counter() - lost
    seen["records"], seen["commands"], seen["log"] = agent.records(), agent.commands(), agent.log_text()
    # the console that comes next finds the robot free and is told what happened
    after = stage.show({"left": agent}, name="after")
    seen["row_after"] = after.wait_row("left", lambda row: row["result"] is not None, "the result")
    seen["measured"] = {"dance_process_gone_s": seen["gone_after"]}
    return seen


START_SCENARIOS = {"one_robot": scenario_one_robot, "two_robots": scenario_two_robots}
"""The scenarios whose tests hold the begin of the dance against a tolerance; nothing else runs beside them."""
LOAD_SCENARIOS = {"load": scenario_load}
"""The load test, which makes work for the machine itself and so runs alone."""
OTHER_SCENARIOS = {
    "wrong_version": scenario_wrong_version,
    "rehearsal": scenario_rehearsal,
    "stop_posture": scenario_stop_posture,
    "stop_ready": scenario_stop_ready,
    "stop_countdown": scenario_stop_countdown,
    "stop_dance": scenario_stop_dance,
    "link_loss_countdown": scenario_link_loss_countdown,
    "link_loss_dance": scenario_link_loss_dance,
    "link_loss_continue": scenario_link_loss_continue,
    "robot_stop_all": scenario_robot_stop_all,
    "robot_stop_continue": scenario_robot_stop_continue,
    "audio_not_confirmed": scenario_audio_not_confirmed,
    "agent_killed": scenario_agent_killed,
    "replay": scenario_replay,
    "held_prepare": scenario_held_prepare,
    "cross_wired": scenario_cross_wired,
    "forged_clock": scenario_forged_clock,
    "stop_overtakes_prepare": scenario_stop_overtakes_prepare,
    "stop_cannot_arrive": scenario_stop_cannot_arrive,
    "forged_stop_answer": scenario_forged_stop_answer,
    "lossy_heartbeats": scenario_lossy_heartbeats,
    "banked_heartbeats": scenario_banked_heartbeats,
    "console_lost_during_prepare": scenario_console_lost_during_prepare,
}


@pytest.fixture(scope="module")
def scenarios(tmp_path_factory):
    """Every scenario, run once; a test gets what its scenario saw with ``scenarios(name)``, and the processes
    left over when all had ended with ``scenarios("left over")``."""
    pytest.importorskip("rby1_sdk")
    if not sys.platform.startswith("linux"):
        pytest.skip("the show agent and its dance processes need Linux")
    for motion in ROBOT_VERSIONS.values():
        if not motion.is_file():
            pytest.skip(f"no test motion: {motion}")
    import make_playback_bundle

    root = tmp_path_factory.mktemp("show_e2e")
    bundles = {
        version: make_playback_bundle.build_bundle(motion, root / "bundles" / f"dance_{version}")
        for version, motion in ROBOT_VERSIONS.items()
    }
    key_file = write_key_file(root / "show.key")

    def run(name: str, scenario):
        busy: list[MachineBusy] = []
        for attempt in range(1, ATTEMPTS + 1):
            stage = Stage(root / (name if attempt == 1 else f"{name}_attempt{attempt}"), bundles, key_file)
            try:
                seen = scenario(stage)
            except MachineBusy as error:
                busy.append(error)
            except Exception as error:
                raise AssertionError(f"scenario {name}: {type(error).__name__}: {error}\n{stage.output()}") from error
            else:
                seen.setdefault("measured", {})["attempts"] = attempt
                return seen
            finally:
                stage.close()
        seen = after_the_attempts(name, busy)
        seen.setdefault("measured", {})["attempts"] = ATTEMPTS
        return seen

    # each scenario is a few processes that mostly wait; a machine with few processors gets fewer at a time
    processors = len(os.sched_getaffinity(0))
    futures = {}
    for wave in (START_SCENARIOS, LOAD_SCENARIOS, OTHER_SCENARIOS):
        with concurrent.futures.ThreadPoolExecutor(min(len(wave), max(2, processors // 3))) as pool:
            futures.update({name: pool.submit(run, name, scenario) for name, scenario in wave.items()})
    left_over = processes_of(root)
    measured = {name: future.result().get("measured") for name, future in futures.items() if not future.exception()}
    (root / "measurements.json").write_text(json.dumps(measured, indent=2) + "\n")
    if os.environ.get("SHOW_E2E_MEASUREMENTS"):
        with open(os.environ["SHOW_E2E_MEASUREMENTS"], "a", encoding="utf-8") as file:
            file.write(json.dumps(measured) + "\n")
    return lambda name: left_over if name == "left over" else futures[name].result()


# -- one robot


def in_order(lines: list[str], *expected: str) -> bool:
    """Whether ``expected`` are among ``lines`` in this order."""
    rest = iter(lines)
    return all(line in rest for line in expected)


def test_one_robot_from_the_check_to_the_end_of_the_dance(scenarios):
    seen = scenarios("one_robot")
    idle = seen["idle"]
    assert (idle["online"], idle["state"], idle["controller"], idle["problems"]) == (True, "IDLE", True, [])
    # the agent reports the bundle the preset pins
    config = idle["status"]["config"]
    assert (config["model_version"], config["contract_sha256"], config["mode"]) == ("v1.2", seen["sha256"], "playback")
    assert seen["idle_state"] == protocol.CONDUCTOR_SETUP
    check = seen["check"]
    assert (check["kind"], check["outcome"], check["exit_code"], check["mode"]) == ("check", "completed", 0, "dry-run")
    assert check["schedule"] is None and check["hottest_joint"] == {"name": "head_1", "temperature": 42.5}
    ready = seen["ready"]
    assert (ready["state"], ready["ready"], ready["status"]["question"]["kind"]) == ("READY", True, "start")
    armed = seen["armed"]["show"]
    assert armed["state"] == protocol.CONDUCTOR_ARMED and armed["id"] and armed["t0"] is None
    countdown = seen["countdown"]["show"]
    assert (countdown["state"], countdown["t0"], countdown["id"]) == (
        protocol.CONDUCTOR_COUNTDOWN,
        seen["t0"],
        armed["id"],
    )
    assert -LEAD_TIME <= countdown["show_time"] < -LEAD_TIME + 1.0
    events = [event["text"] for event in seen["log"]["events"]]
    assert in_order(
        events,
        "left: IDLE",
        "left: CHECKING",
        "left: IDLE",
        "left: PREPARING",
        "left: READY",
        "left: ARMED",
        f"GO: the show starts in {LEAD_TIME:g} s",
        "left: COUNTDOWN",
        "left: DANCING",
        "left: DONE",
        "left: completed",
        "the show is over (completed)",
    ), events
    final = seen["final"]
    assert (final["show"]["state"], final["show"]["outcome"]) == (protocol.CONDUCTOR_FINISHED, "completed")
    [row] = final["robots"]
    assert (row["state"], row["result"]["outcome"], row["result"]["kind"]) == ("DONE", "completed", "show")
    assert row["status"]["child"]["alive"] is False and seen["gone"] is True


def test_dance_starts_at_the_scheduled_instant(scenarios):
    """The chain from the console's T0 to the robot's first command: the start time the agent was given is T0 in
    its own clock, step 0 begins right after it and never before, and so does the first stream command."""
    seen = scenarios("one_robot")
    record = show_record(seen["records"])
    assert record["outcome"] == {"result": "completed", "reason": ""} and record["mode"] == "playback"
    assert record["options"]["safety"]["max_start_delay"] == DEFAULTS.max_start_delay
    schedule, log = record["schedule"], seen["log"]
    clock = log["robots"]["left"]["clock"]["go"]
    # what the console knew at the GO is in the run's record
    assert schedule["console_t0_s"] == seen["t0"] == log["t0_console_s"]
    assert (schedule["show"], schedule["robot"], schedule["agent"]) == ("expo", "left", "left")
    assert schedule["show_id"] == log["show_id"] and schedule["start_offset_s"] == 0.0
    assert (schedule["clock_offset_s"], schedule["clock_uncertainty_s"]) == (clock["offset"], clock["uncertainty"])
    # the agent's clock runs 1234.5 s ahead, was measured as that, and the start time was converted with it
    assert abs(clock["offset"] - seen["clock_offset"]) <= clock["uncertainty"] < 0.010
    assert schedule["start_time_s"] == log["robots"]["left"]["start_time"]["agent_s"]
    assert schedule["start_time_s"] == pytest.approx(seen["t0"] + clock["offset"], abs=1.0e-6)
    timing = timing_of(record, seen["clock_offset"])
    if SAME_CLOCK:
        assert abs(timing["start"] - seen["t0"]) <= clock["uncertainty"] + 1.0e-6
    # step 0 on the machine's clock
    steps = record["steps"]
    assert timing["steps"] == record["summary"]["steps"] == 100
    assert steps["wall_time"][0] == pytest.approx(schedule["step0_delay_s"], abs=2.0e-6)
    assert 0.0 <= schedule["step0_delay_s"] <= START_TOLERANCE, seen["measured"]
    # every step at or after its place on the clock that starts at the start time, which is what the slip column is
    assert timing["behind_min"] >= -5.0e-6
    np.testing.assert_allclose(steps["schedule_slip"], steps["wall_time"] - STEP_PERIOD * np.arange(100), atol=5.0e-6)
    assert 0.0 < schedule["stream_opened_before_s"] <= STREAM_OPEN_LEAD + 2.0e-6 < MIN_START_LEAD
    # the robot's side: nothing of the check, one posture move, then one stream whose first command follows the
    # start time and whose last one is the stop
    check, show = seen["commands"]
    assert (check["commands"], check["streams"]) == (0, 0)
    assert (show["commands"], show["streamed"], show["streams"]) == (102, 101, 1)
    first_command = show["first_streamed_time"] - seen["clock_offset"] - timing["start"]
    assert timing["step0_delay"] - 1.0e-6 <= first_command <= timing["step0_delay"] + DEFAULTS.max_loop_delay


def test_show_log_has_the_sync_table(scenarios):
    seen = scenarios("one_robot")
    log, record = seen["log"], show_record(seen["records"])
    path = seen["log_path"]
    assert path.name == "show.json" and path.parent.parent == seen["log_root"]
    assert re.fullmatch(r"\d{8}_\d{6}_expo", path.parent.name)
    assert (log["schema_version"], log["name"], log["outcome"], log["complete"]) == (1, "expo", "completed", True)
    assert log["t0_console_s"] - log["go_console_s"] == pytest.approx(LEAD_TIME) and log["lead_time_s"] == LEAD_TIME
    assert log["preset"]["robots"][0]["contract_sha256"] == seen["sha256"] and log["stops"] == []
    robot = log["robots"]["left"]
    assert robot["schedule"] == record["schedule"] and robot["outcome"] == "completed"
    assert robot["result"]["summary"] == record["summary"]
    assert robot["status_at_go"]["state"] == "ARMED" and robot["start_time"]["console_s"] == seen["t0"]
    sync = log["sync"]
    assert sync["audio"] is None and list(sync["robots"]) == ["left"]
    row, clock = sync["robots"]["left"], robot["clock"]
    assert row["step0_delay_s"] == record["schedule"]["step0_delay_s"]
    # the first command left after step 0 began (its send is part of that step) and no dance command before the
    # start time
    assert row["first_command_delay_s"] == record["schedule"]["first_command_delay_s"]
    steps = record["steps"]
    step0 = float(steps["wall_time"][0] + steps["compute_time"][0] + steps["send_time"][0])
    assert row["first_command_delay_s"] == pytest.approx(step0, abs=1.0e-6)
    assert row["first_command_delay_s"] > row["step0_delay_s"] >= 0.0
    assert row["max_slip_s"] == pytest.approx(record["summary"]["schedule_slip_ms_max"] / 1000.0)
    assert row["clock_uncertainty_s"] == clock["go"]["uncertainty"]
    # the clocks were measured at the arm, at the GO and after the show; the agent's shift did not change
    assert row["clock_drift_s"] == pytest.approx(clock["after"]["offset"] - clock["go"]["offset"], abs=1.0e-9)
    assert abs(row["clock_drift_s"]) <= clock["go"]["uncertainty"] + clock["after"]["uncertainty"]
    assert clock["arm"]["samples"] == clock["go"]["samples"] == protocol.CLOCK_EXCHANGES


# -- two robots


def test_two_robots_start_their_start_offsets_apart(scenarios):
    """A v1.2 and a v1.3 robot whose agents' clocks differ by 1555.5 s: each starts at T0 plus its own offset, so
    their first steps are as far apart as their offsets."""
    seen = scenarios("two_robots")
    log, offsets = seen["log"], seen["offsets"]
    assert log["outcome"] == "completed" and list(log["robots"]) == ["left", "right"]
    timings, uncertainty = {}, {}
    for name, version in (("left", "v1.2"), ("right", "v1.3")):
        record = show_record(seen["records"][name])
        assert record["outcome"] == {"result": "completed", "reason": ""}
        assert record["robot_model_version"]["bundle"] == record["robot_model_version"]["robot"] == version
        assert seen["ready"][name]["status"]["config"]["model_version"] == version
        schedule, clock = record["schedule"], log["robots"][name]["clock"]["go"]
        assert (schedule["robot"], schedule["start_offset_s"], schedule["console_t0_s"]) == (
            name,
            offsets[name],
            seen["t0"],
        )
        assert abs(clock["offset"] - seen["clock_offsets"][name]) <= clock["uncertainty"] < 0.010
        timings[name], uncertainty[name] = timing_of(record, seen["clock_offsets"][name]), clock["uncertainty"]
        if SAME_CLOCK:
            assert abs(timings[name]["start"] - (seen["t0"] + offsets[name])) <= clock["uncertainty"] + 1.0e-6
        assert 0.0 <= schedule["step0_delay_s"] <= START_TOLERANCE, seen["measured"]
        assert timings[name]["steps"] == 100
        assert log["sync"]["robots"][name]["step0_delay_s"] == schedule["step0_delay_s"]
    apart = timings["right"]["step0"] - timings["left"]["step0"]
    # each began within the start tolerance after its own start time, which the console knew to its uncertainty
    tolerance = START_TOLERANCE + uncertainty["left"] + uncertainty["right"]
    assert abs(apart - (offsets["right"] - offsets["left"])) <= tolerance, seen["measured"]


def test_show_with_music_waits_for_the_page_and_logs_what_it_scheduled(scenarios):
    seen = scenarios("two_robots")
    banners = [banner["kind"] for banner in seen["ready_state"]["show"]["banners"]]
    assert banners == ["not_calibrated"]
    audio = seen["countdown"]["audio"]
    assert (audio["enabled"], audio["file"], audio["scheduled"], audio["stop"]) == (True, "song.wav", False, False)
    # the song is due at T0 (no venue delay stored), its confirmation 2 s before the first robot starts
    assert audio["target"] == seen["t0"] and audio["deadline"] == seen["t0"] - protocol.AUDIO_SCHEDULED_DEADLINE
    assert audio["song_position"] == 0.0
    log = seen["log"]
    scheduled = log["audio"]["scheduled"]
    assert (scheduled["when"], scheduled["sample_rate"], scheduled["mapping"]) == (12.5, 48000, "test")
    assert 0.0 < scheduled["before_t0_s"] <= LEAD_TIME
    row = log["sync"]["audio"]
    assert row["scheduled_minus_t0_s"] == pytest.approx(0.002, abs=1.0e-6)
    assert row["scheduled_minus_target_s"] == pytest.approx(0.002, abs=1.0e-6)
    assert row["timestamp_pairs"] == 2 and row["clock_drift_s"] == pytest.approx(-0.0001, abs=1.0e-6)
    assert "music scheduled" in " ".join(event["text"] for event in log["events"])


# -- a bundle of the other hardware version, a rehearsal


def test_robot_with_the_bundle_of_the_other_hardware_version_never_gets_ready(scenarios):
    seen = scenarios("wrong_version")
    mismatch = "The bundle is for hardware version v1.2, the robot at fake:50051 is v1.3"
    # the robot itself refuses the bundle, in the check and in the preparation, and the reason reaches the console
    for result, kind in ((seen["check"], "check"), (seen["right"]["result"], "show")):
        assert (result["kind"], result["outcome"], result["exit_code"]) == (kind, None, 1)
        assert mismatch in result["message"]
    assert (seen["right"]["state"], seen["right"]["ready"]) == ("DONE", False)
    assert seen["both_state"]["show"]["state"] == protocol.CONDUCTOR_SETUP
    assert "right is DONE, not prepared (its last dance process failed: error: " + mismatch in seen["arm_refused"]
    # nothing was armed: the robot that is fine still waits
    assert seen["left_after_refusal"] == "READY"
    # a preset that names the robot's version shows the misfit before anything is started
    expected = "the preset expects hardware v1.3 for 'right'; its agent reports v1.2"
    assert seen["named_row"]["problems"] == [expected] and seen["named_row"]["ready"] is False
    assert seen["prepare_refused"] == f"right is not prepared: {expected}."
    assert f"right: {expected}" in seen["named_arm_refused"]
    # the wrong robot never ran anything
    assert seen["right_runs"] == seen["right_runs_after"] == 0


def test_other_robot_dances_alone_without_the_wrong_one(scenarios):
    seen = scenarios("wrong_version")
    log = seen["log"]
    assert (log["name"], log["outcome"], list(log["robots"])) == ("solo", "completed", ["left"])
    cancelled, danced = seen["records"]
    # the first preparation was called off when the show of both could not be armed
    assert cancelled["outcome"]["result"] == "declined" and cancelled["schedule"] is None
    assert danced["outcome"]["result"] == "completed" and danced["schedule"]["show"] == "solo"
    assert danced["schedule"]["console_t0_s"] == seen["t0"] and danced["summary"]["steps"] == 60


def test_agent_without_enable_motion_rehearses_the_show_and_sends_nothing(scenarios):
    seen = scenarios("rehearsal")
    assert seen["banners"] == [
        {"kind": "dry_run", "text": "Dry-run agents (the robot will not move): left.", "robots": ["left"]}
    ]
    status = seen["idle"]["status"]
    assert (status["enable_motion"], status["config"]["mode"], status["config"]["model_version"]) == (
        False,
        "dry-run",
        "v1.3",
    )
    # a dry run asks no start question: the dance process waits in its start gate
    assert seen["ready"]["status"]["question"] == {"kind": "go", "text": "Waiting for the start time."}
    check, first, second = seen["records"]
    assert check["schedule"] is None
    for record, log, t0 in ((first, seen["log"], seen["t0"]), (second, seen["second_log"], seen["second_t0"])):
        assert record["mode"] == "dry-run" and record["outcome"] == {"result": "completed", "reason": ""}
        schedule = record["schedule"]
        assert schedule["console_t0_s"] == t0 and schedule["show_id"] == log["show_id"]
        # the rehearsal kept its start time, opened no stream and sent no step
        assert schedule["step0_delay_s"] is not None and schedule["stream_opened_before_s"] is None
        assert (
            schedule["first_command_delay_s"] is None and log["sync"]["robots"]["left"]["first_command_delay_s"] is None
        )
        assert record["summary"]["steps"] == 100 and np.isnan(record["steps"]["send_time"]).all()
        assert (log["outcome"], log["complete"]) == ("completed", True)
        assert log["sync"]["robots"]["left"]["step0_delay_s"] == schedule["step0_delay_s"]
    # the fake robot was sent nothing at all by the check and by both shows
    assert (
        seen["commands"]
        == [{"commands": 0, "streamed": 0, "streams": 0, "first_streamed_time": None, "last_streamed_time": None}] * 3
    )


def test_next_show_follows_on_the_same_console(scenarios):
    seen = scenarios("rehearsal")
    assert seen["finished"]["show"]["state"] == protocol.CONDUCTOR_FINISHED
    first, second = seen["log"], seen["second_log"]
    assert first["show_id"] != second["show_id"] and seen["second_t0"] > seen["t0"] + LEAD_TIME
    assert second["robots"]["left"]["schedule"]["show_id"] == second["show_id"]


# -- STOP ALL


def assert_interrupted(result: dict, state: str, cause: str) -> None:
    """The dance process was stopped by signal in ``state`` and ended through the runtime's own shutdown."""
    assert (result["outcome"], result["reason"], result["exit_code"]) == ("interrupted", "interrupted", 130), result
    assert (result["stop_cause"], result["state_at_end"], result["killed"]) == (cause, state, False)
    assert result["parameters_not_restored"] == [] and result["cleanup_errors"] == []


def assert_all_stopped(seen: dict, state: str, show_state: str) -> None:
    """STOP ALL reached every agent, every dance process ended as interrupted and is gone, and every agent is
    free again."""
    event = seen["stop_event"]
    assert (event["cause"], event["state"]) == (protocol.STOP_OPERATOR, show_state)
    assert set(seen["answers"]) == set(seen["before"]) == set(seen["pids"])
    for name, before in seen["before"].items():
        assert before["state"] == state and seen["answers"][name] == "stopped"
        assert event["robots"][name]["result"] == "stopped" and 0.0 < event["robots"][name]["latency_s"] < 1.0
        assert_interrupted(seen["results"][name], state, protocol.STOP_OPERATOR)
        [record] = seen["records"][name]
        assert record["outcome"] == {"result": "interrupted", "reason": "interrupted"}
        assert record["parameters_not_restored"] == [] and record["controller_idle_after_cancel"] is True
        assert (
            f"stop (operator_stop): SIGTERM to the dance process {seen['pids'][name]} in state {state}"
            in seen["logs"][name]
        )
        assert process_gone(seen["pids"][name])
    for row in seen["after"]["robots"]:
        assert (row["state"], row["ready"], row["status"]["child"]["alive"]) == ("DONE", False, False)
    measured = seen["measured"]
    # the answers within the conductor's wait for them, the processes long before an agent would call one stuck
    assert measured["stop_answered_s"] < 1.0 and measured["dance_processes_gone_s"] < protocol.STOP_REPORT_AFTER


def test_stop_all_during_the_posture_move(scenarios):
    seen = scenarios("stop_posture")
    assert seen["before"]["left"]["status"]["phase"] == "posture"
    assert_all_stopped(seen, "PREPARING", protocol.CONDUCTOR_SETUP)
    result = seen["results"]["left"]
    assert result["summary"]["steps"] == 0 and result["schedule"] is None
    # the posture move was the only command, and no stream was opened
    [commands] = seen["commands"]["left"]
    assert (commands["commands"], commands["streams"]) == (1, 0)
    assert seen["after"]["show"]["state"] == protocol.CONDUCTOR_SETUP


def test_stop_all_while_the_robots_are_ready(scenarios):
    seen = scenarios("stop_ready")
    assert_all_stopped(seen, "READY", protocol.CONDUCTOR_READY)
    for name in ("left", "right"):
        assert seen["before"][name]["status"]["question"]["kind"] == "start"
        assert seen["results"][name]["summary"]["steps"] == 0 and seen["results"][name]["schedule"] is None
        [commands] = seen["commands"][name]
        assert (commands["commands"], commands["streams"]) == (1, 0)
    assert seen["after"]["show"]["state"] == protocol.CONDUCTOR_SETUP


def test_stop_all_during_the_countdown(scenarios):
    seen = scenarios("stop_countdown")
    assert_all_stopped(seen, "COUNTDOWN", protocol.CONDUCTOR_COUNTDOWN)
    log = seen["log"]
    [stop] = log["stops"]
    assert (log["outcome"], log["complete"], stop["cause"]) == ("stopped", True, protocol.STOP_OPERATOR)
    assert -LEAD_TIME < stop["show_time"] < -MIN_START_LEAD
    for name in ("left", "right"):
        # the start time was taken and never reached: no stream, no step
        schedule = seen["results"][name]["schedule"]
        assert schedule["console_t0_s"] == seen["t0"]
        assert schedule["step0_delay_s"] is None and schedule["stream_opened_before_s"] is None
        assert seen["results"][name]["summary"]["steps"] == 0
        [commands] = seen["commands"][name]
        assert (commands["commands"], commands["streamed"], commands["streams"]) == (1, 0, 0)
        assert log["robots"][name]["outcome"] == "stopped" and log["sync"]["robots"][name]["step0_delay_s"] is None
    assert seen["after"]["show"]["state"] == protocol.CONDUCTOR_FINISHED


def test_stop_all_in_the_middle_of_the_dance(scenarios):
    seen = scenarios("stop_dance")
    assert_all_stopped(seen, "DANCING", protocol.CONDUCTOR_RUNNING)
    log = seen["log"]
    [stop] = log["stops"]
    assert (log["outcome"], stop["cause"]) == ("stopped", protocol.STOP_OPERATOR) and stop["show_time"] > 0.0
    for name in ("left", "right"):
        result = seen["results"][name]
        steps = result["summary"]["steps"]
        assert 0 < steps < 1000 and result["schedule"]["step0_delay_s"] is not None
        # one command per step, of which the one the signal met may have been sent and not logged any more, and
        # the stop command as the last one
        [commands] = seen["commands"][name]
        assert commands["streams"] == 1 and commands["streamed"] - steps in (1, 2)
        # from the operator's STOP ALL to the stop command at the robot: HTTP, the agent's loop, the signal and what
        # was left of one control step
        if SAME_CLOCK:
            assert 0.0 < seen["measured"]["robot_stop_command_s"][name] < 0.5, seen["measured"]


# -- the console falls silent


def test_robots_do_not_start_when_the_console_falls_silent_during_the_countdown(scenarios):
    seen = scenarios("link_loss_countdown")
    for name in ("left", "right"):
        assert seen["before"][name]["state"] == "COUNTDOWN"
        assert_interrupted(seen["results"][name], "COUNTDOWN", protocol.STOP_LINK_LOSS)
        schedule = seen["results"][name]["schedule"]
        assert schedule["step0_delay_s"] is None and schedule["stream_opened_before_s"] is None
        [commands] = seen["commands"][name]
        assert (commands["streamed"], commands["streams"]) == (0, 0)
        assert "before the start" in seen["logs"][name] and "stop (link_loss): SIGTERM" in seen["logs"][name]
    # after the agents' limit for a silent console, and before the start time
    silence = protocol.PRE_START_SILENCE_LIMIT
    assert silence - 0.5 < seen["gone_after"] < silence + protocol.STOP_REPORT_AFTER
    assert seen["detached_at"] + seen["gone_after"] < seen["t0"]
    # the console, which still asks for the status, sees the robots stopped and ends the show
    [stop] = seen["log"]["stops"]
    assert (seen["log"]["outcome"], stop["cause"]) == ("stopped", STOP_ROBOT_STOPPED)
    assert in_order(
        [event["text"] for event in seen["log"]["events"]], "operator detached: heartbeats off", "left: DONE"
    )


def test_robots_stop_when_the_console_falls_silent_during_the_dance(scenarios):
    seen = scenarios("link_loss_dance")
    for name in ("left", "right"):
        assert seen["before"][name]["state"] == "DANCING"
        assert seen["before"][name]["status"]["link_loss_timeout"] == protocol.LINK_LOSS_TIMEOUT_DEFAULT
        assert_interrupted(seen["results"][name], "DANCING", protocol.STOP_LINK_LOSS)
        assert 0 < seen["results"][name]["summary"]["steps"] < 1000
        [record] = seen["records"][name]
        assert record["controller_idle_after_cancel"] is True and record["parameters_not_restored"] == []
        assert "the controller is silent for 2." in seen["logs"][name]
    # they danced on for the link-loss timeout and stopped then
    timeout = protocol.LINK_LOSS_TIMEOUT_DEFAULT
    assert timeout - 0.5 < seen["gone_after"] < timeout + protocol.STOP_REPORT_AFTER
    assert seen["log"]["outcome"] == "stopped"


def test_dance_goes_on_without_the_console_when_the_agent_was_told_to_continue(scenarios):
    seen = scenarios("link_loss_continue")
    [banner] = [banner for banner in seen["banners"] if banner["kind"] == "link_loss_continue"]
    assert banner["robots"] == ["left", "right"]
    for name in ("left", "right"):
        result = seen["results"][name]
        assert (result["outcome"], result["exit_code"], result["stop_cause"]) == ("completed", 0, None)
        assert result["summary"]["steps"] == 300
        assert "warning: the controller is silent for 0." in seen["logs"][name]
        assert "the dance continues" in seen["logs"][name] and "stop (" not in seen["logs"][name]
    assert seen["log"]["outcome"] == "completed" and seen["log"]["stops"] == []


# -- one robot drops out


def test_robot_that_drops_out_stops_the_other(scenarios):
    seen = scenarios("robot_stop_all")
    left, right = seen["results"]["left"], seen["results"]["right"]
    assert (left["outcome"], left["exit_code"]) == (None, -signal.SIGKILL)
    assert left["message"] == "The dance process ended without a result (signal 9)."
    assert_interrupted(right, "DANCING", protocol.STOP_OPERATOR)
    log = seen["log"]
    [stop] = log["stops"]
    assert (log["outcome"], stop["cause"], stop["state"]) == ("stopped", STOP_ROBOT_STOPPED, protocol.CONDUCTOR_RUNNING)
    # the operator is told which robot stopped and what its agent says about it
    assert stop["text"] == "left (The dance process ended without a result (signal 9).) stopped"
    assert stop["robots"]["right"]["result"] == "stopped"
    assert (log["robots"]["left"]["outcome"], log["robots"]["right"]["outcome"]) == ("stopped", "stopped")
    [record] = seen["records"]["right"]
    assert record["outcome"]["result"] == "interrupted" and seen["records"]["left"] == []
    assert seen["right_gone_after"] < protocol.STOP_REPORT_AFTER


def test_other_robot_completes_when_the_preset_says_continue(scenarios):
    seen = scenarios("robot_stop_continue")
    # stages of 2 m x 2 m around floor marks 10 m apart: nothing speaks against going on
    assert seen["problems"] == []
    assert seen["results"]["left"]["outcome"] is None
    right = seen["results"]["right"]
    assert (right["outcome"], right["stop_cause"], right["summary"]["steps"]) == ("completed", None, 400)
    log = seen["log"]
    assert (log["outcome"], log["stops"], log["preset"]["on_robot_stop"]) == ("incomplete", [], "continue")
    assert (log["robots"]["left"]["outcome"], log["robots"]["right"]["outcome"]) == ("stopped", "completed")
    assert log["robots"]["left"]["reason"] == "The dance process ended without a result (signal 9)."
    [record] = seen["records"]["right"]
    assert record["outcome"] == {"result": "completed", "reason": ""}


# -- music that the page does not confirm


def test_robots_are_stopped_before_they_start_when_the_music_is_not_confirmed(scenarios):
    seen = scenarios("audio_not_confirmed")
    assert seen["countdown"]["audio"]["scheduled"] is False
    log = seen["log"]
    [stop] = log["stops"]
    assert (log["outcome"], stop["cause"], stop["state"]) == ("stopped", STOP_AUDIO_NOT_SCHEDULED, "COUNTDOWN")
    # at the deadline, 2 s before the start, not later
    assert -protocol.AUDIO_SCHEDULED_DEADLINE <= stop["show_time"] < -protocol.AUDIO_SCHEDULED_DEADLINE + 1.0
    assert log["audio"]["scheduled"] is None and seen["final"]["audio"]["stop"] is True
    for name in ("left", "right"):
        assert stop["robots"][name]["result"] == "stopped"
        assert_interrupted(seen["results"][name], "COUNTDOWN", protocol.STOP_OPERATOR)
        schedule = seen["results"][name]["schedule"]
        assert schedule["console_t0_s"] == seen["t0"] and schedule["stream_opened_before_s"] is None
        # no stream was opened and nothing was sent on one
        [commands] = seen["commands"][name]
        assert (commands["commands"], commands["streamed"], commands["streams"]) == (1, 0, 0)
        [record] = seen["records"][name]
        assert record["summary"]["steps"] == 0


# -- the agent dies


def test_dance_process_ends_by_itself_when_its_agent_is_killed(scenarios):
    seen = scenarios("agent_killed")
    assert seen["alive_before"] is True
    # ended by the kernel's signal the runtime's way: stopped, parameters restored, record written
    assert seen["gone_after"] < protocol.STOP_REPORT_AFTER
    [record] = seen["records"]
    assert record["outcome"] == {"result": "interrupted", "reason": "interrupted"}
    assert record["parameters_not_restored"] == [] and record["controller_idle_after_cancel"] is True
    [commands] = seen["commands"]
    # the stream's last command is the stop; the step the signal met may have been sent and not logged any more
    assert 0 < record["summary"]["steps"] < 1000 and commands["streamed"] - record["summary"]["steps"] in (1, 2)
    # the console cannot reach the robot any more and says so
    log = seen["log"]
    [stop] = log["stops"]
    assert (log["outcome"], stop["cause"], stop["text"]) == ("stopped", STOP_ROBOT_LOST, "left does not answer")
    assert stop["robots"]["left"]["result"] == "unconfirmed" and log["robots"]["left"]["lost"] is True
    assert any("left: NO ANSWER TO THE STOP YET" in event["text"] for event in log["events"])
    assert seen["final"]["robots"][0]["online"] is False


# -- load on the agent's API


FLOOD_ANSWERS = {
    "clock": 200,
    "clock_new_connection": 200,
    "clock_without_number": 400,
    "viewer_status": 200,
    "viewer_commands": 403,
    "other_key": 401,
    "other_name": 401,
    "unsigned": 401,
    "oversized": 413,
}
"""How an agent answers each kind of request of :class:`Flood`."""


def test_flood_of_requests_is_answered_and_changes_nothing(scenarios):
    seen = scenarios("load")
    assert seen["viewer_was_controller"] is False
    answered = {kind: status for kind, status in (key.rsplit(" ", 1) for key in seen["flood"]) if status != "error"}
    assert answered == {kind: str(status) for kind, status in FLOOD_ANSWERS.items()}, seen["flood"]
    assert seen["measured"]["flood_requests"] > 500, seen["flood"]
    # neither the stops signed with another key nor a viewer's commands reached the dance
    for name in ("quiet", "flooded"):
        assert seen["logs"][name]["outcome"] == "completed"
        [record] = seen["records"][name]
        assert record["outcome"] == {"result": "completed", "reason": ""} and record["summary"]["steps"] == 400
    assert "stop (" not in seen["agent_logs"]["flooded"] and "refused" not in seen["agent_logs"]["flooded"]


def test_dance_keeps_its_time_while_its_agent_is_flooded(scenarios):
    """The control loop runs in a process of its own without any network: a busy agent does not make it late.
    Held against the runtime's default limits, which a dance on a robot runs with (:data:`LOAD_LIMITS`)."""
    seen = scenarios("load")
    if seen.get("too_busy"):
        pytest.skip(f"this machine kept no dance in time, flooded or not, in {ATTEMPTS} attempts: {seen['too_busy']}")
    for name in ("quiet", "flooded"):
        timing = seen["timing"][name]
        assert timing["steps"] == 400
        for key, limit in LOAD_LIMITS.items():
            assert timing[key] < limit, (name, key, seen["measured"])


def test_a_load_test_whose_quiet_dance_was_late_every_time_gives_no_verdict_on_the_timing():
    """The dance that is left alone is the measure of the machine. Late in every attempt, it leaves the rest of
    what the scenario saw to the tests that do not look at the timing; one attempt in which only the flooded dance
    was late is a failure, as before."""
    quiet = [ControlBusy(f"late {attempt}", {"flood": {}, "attempt": attempt}) for attempt in (1, 2, 3)]
    assert after_the_attempts("load", quiet) == {"flood": {}, "attempt": 3, "too_busy": ["late 1", "late 2", "late 3"]}
    with pytest.raises(AssertionError, match=r"scenario load: the machine was too busy in each of 3 attempts"):
        after_the_attempts("load", [quiet[0], MachineBusy("the flooded dance alone"), quiet[2]])
    with pytest.raises(AssertionError, match=r"too busy in each of 3 attempts: \['a', 'b', 'c'\]"):
        after_the_attempts("one_robot", [MachineBusy(text) for text in "abc"])


# -- recorded requests


def test_recorded_request_sent_again_is_refused(scenarios):
    seen = scenarios("replay")
    assert seen["recorded"] == sorted(REPLAYED)
    for path in REPLAYED:
        status, reply = seen["same_agent"][path]
        assert (status, reply["error"]) == (409, protocol.ERROR_REPLAY), (path, reply)
    # nothing was started by them
    assert seen["runs_after_replay"] == seen["runs_before"] == 1
    assert seen["row_after_replay"]["state"] == "DONE" and seen["row_after_replay"]["status"]["child"]["alive"] is False


def test_agent_that_was_started_again_refuses_every_earlier_session(scenarios):
    seen = scenarios("replay")
    assert seen["exit_code"] == 130
    for path in REPLAYED:
        status, reply = seen["restarted"][path]
        assert (status, reply["error"]) == (409, protocol.ERROR_UNKNOWN_SESSION), (path, reply)
    # new requests of a session the first agent knew, correctly signed and counted
    assert {reply[0] for reply in seen["old_session"].values()} == {409}
    assert {reply[1]["error"] for reply in seen["old_session"].values()} == {protocol.ERROR_UNKNOWN_SESSION}
    assert seen["runs_after_restart"] == seen["runs_before"] and seen["child_after_restart"]["alive"] is False
    # the console opened a new session by itself
    row = seen["row_after_restart"]
    assert (row["state"], row["controller"], row["status"]["last_result"]) == ("IDLE", True, None)


def test_heartbeats_repeat_the_go_until_the_start(scenarios):
    seen = scenarios("replay")
    go = seen["go"]
    heartbeats = [
        {key: value for key, value in message.items() if key != "challenge"} for message in seen["heartbeats"]
    ]
    repeated = [message for message in heartbeats if "go" in message]
    assert repeated and all(message == {"show_id": go["show_id"], "go": go} for message in repeated)
    # before the arm a heartbeat carries its challenge only, and during the dance it names the show
    assert heartbeats[0] == {} and {"show_id": go["show_id"]} in heartbeats


def test_start_commands_and_heartbeats_carry_the_agents_challenge(scenarios):
    seen = scenarios("replay")
    challenges = [seen["bodies"][path]["challenge"] for path in REPLAYED]
    assert all(re.fullmatch(r"[0-9a-f]{32}", challenge) for challenge in challenges), challenges
    # an agent issues a new one every quarter of a second: the Prepare and the GO, seconds apart, carry two
    assert seen["bodies"][protocol.PATH_PREPARE]["challenge"] != seen["bodies"][protocol.PATH_GO]["challenge"]
    # every heartbeat carries the newest one the console held, and the challenges follow the agent's as it issues them
    carried = [message.get("challenge") for message in seen["heartbeats"]]
    assert all(isinstance(challenge, str) and re.fullmatch(r"[0-9a-f]{32}", challenge) for challenge in carried)
    assert len(set(carried)) > len(carried) // 4
    # the GO a heartbeat repeats is the GO without the challenge it was sent with: the heartbeat has its own
    assert not any("challenge" in message.get("go", {}) for message in seen["heartbeats"])


# -- somebody on the network path


def test_prepare_that_was_held_back_on_the_way_is_refused_when_it_is_let_go(scenarios):
    """A Prepare moves the robot. One that is let go when its challenge is too old must not, and neither may a
    second copy of it."""
    seen = scenarios("held_prepare")
    before = seen["before"]
    assert (before["online"], before["state"], before["controller"]) == (True, "IDLE", True)
    # the operator is told that the command may still be carried out, and for how long
    lifetime = protocol.CHALLENGE_LIFETIME
    assert seen["console_said"].startswith(f"left: no answer; it may still be carried out within {lifetime:g} s (")
    assert seen["row_while_held"]["online"] is False
    assert re.fullmatch(r"[0-9a-f]{32}", seen["held_body"]["challenge"]) and seen["held_body"]["confirmed"] is True
    assert seen["held_for"] > lifetime
    status, reply = seen["let_go"]
    assert (status, reply["error"]) == (409, protocol.ERROR_STALE), reply
    status, reply = seen["let_go_again"]
    assert (status, reply["error"]) == (409, protocol.ERROR_REPLAY), reply
    # nothing was started and the robot was sent nothing
    assert "dance process" not in seen["log_after"] and seen["runs_after"] == 0
    back = seen["row_back"]
    assert (back["state"], back["result"], back["status"]["child"]["alive"]) == ("IDLE", None, False)
    # a Prepare the operator gives now is followed: the one posture move of the scenario is this one's
    assert seen["ready"]["state"] == "READY"
    [commands] = seen["commands"]
    assert (commands["commands"], commands["streams"]) == (1, 0)


def test_request_signed_for_one_robot_is_refused_by_another(scenarios):
    """All robots hold one key. What ties a request to a robot is the robot's name in what is signed: an agent
    that is handed the requests for another robot follows none of them, a stop included, and the console says
    that it cannot command or stop the robot."""
    seen = scenarios("cross_wired")
    assert seen["show_state"] == protocol.CONDUCTOR_SETUP
    for name in ("left", "right"):
        row = seen["rows"][name]
        assert (row["online"], row["ready"], row["status"]) == (False, False, None)
        assert row["problems"] == [NOT_THIS_CONSOLES_ROBOT]
        # every request the agent was handed was one for the other robot, and it refused them all
        assert {status for _, _, status in seen["delivered"][name]} == {401}, seen["delivered"]
        assert ("POST", protocol.PATH_SESSION, 401) in seen["delivered"][name]
        assert ("POST", protocol.PATH_STOP, 401) in seen["delivered"][name]
        assert "dance process" not in seen["logs"][name] and "stop (" not in seen["logs"][name]
        assert seen["runs"][name] == 0 and seen["commands"][name] == []
        stop = seen["stop_event"]["robots"][name]
        assert (seen["stop_answers"][name], stop["result"], stop["detail"]) == (
            "unconfirmed",
            "unconfirmed",
            NOT_THIS_CONSOLES_ROBOT,
        )
        assert STOP_NOT_CONFIRMED in seen["rows_after_stop"][name]["problems"]
    assert seen["prepare_refused"] == seen["check_refused"] == f"left: {NOT_THIS_CONSOLES_ROBOT}."
    assert "this console cannot command or stop this robot: name mismatch" in NOT_THIS_CONSOLES_ROBOT
    # without the device the same console reaches both
    for name in ("left", "right"):
        row = seen["direct_rows"][name]
        assert (row["online"], row["state"], row["problems"], row["status"]["name"]) == (True, "IDLE", [], name)


def test_forged_clock_answers_are_dropped(scenarios):
    """The clock readings of an agent decide when its robot starts. Answers that were changed on the way fail
    the check of their signature: with all of them changed there is no measurement and no arm, and with a third
    of them changed the robot starts by the others, at the console's start time."""
    seen = scenarios("forged_clock")
    assert seen["all_forged"]["forged"] == seen["all_forged"]["answers"] > protocol.CLOCK_EXCHANGES
    refused = seen["arm_refused"]
    assert refused.startswith("left: its agent's clock could not be measured (only 0 of the 16 clock"), refused
    after = seen["after_refusal"]
    assert after["show"]["state"] == protocol.CONDUCTOR_READY
    assert [row["state"] for row in after["robots"]] == ["READY", "READY"]
    # every third answer changed: three measurements (arm, GO, after the show), each with enough of the agent's own
    some, log = seen["some_forged"], seen["log"]
    assert some["forged"] >= 3 * (protocol.CLOCK_EXCHANGES // 3)
    assert log["outcome"] == "completed"
    clocks = log["robots"]["left"]["clock"]
    for measurement in ("arm", "go", "after"):
        clock = clocks[measurement]
        assert protocol.CLOCK_MIN_VALID <= clock["samples"] <= protocol.CLOCK_EXCHANGES - 5, clocks
        # the true shift of the agent's clock, not the one five seconds off
        assert abs(clock["offset"] - seen["clock_offsets"]["left"]) <= clock["uncertainty"] < 0.010, clocks
    assert log["robots"]["right"]["clock"]["go"]["samples"] == protocol.CLOCK_EXCHANGES
    record = show_record(seen["records"]["left"])
    assert record["outcome"] == {"result": "completed", "reason": ""}
    timing = timing_of(record, seen["clock_offsets"]["left"])
    if SAME_CLOCK:
        assert abs(timing["start"] - seen["t0"]) <= clocks["go"]["uncertainty"] + 1.0e-6


def test_stop_all_while_a_prepare_is_on_its_way_is_sent_again_after_it(scenarios):
    seen = scenarios("stop_overtakes_prepare")
    # the stop arrived first: the agent, with nothing to stop, answered it, and nothing else had reached it
    assert seen["first_stop"] == {"left": "stopped"}
    assert protocol.PATH_PREPARE not in seen["delivered_before"] and protocol.PATH_STOP in seen["delivered_before"]
    order = seen["order"]
    # the agent does not carry out the Prepare its console made before that stop
    assert order[0] == (protocol.PATH_STOP, 200) and (protocol.PATH_PREPARE, 409) in order
    assert (protocol.PATH_PREPARE, 200) not in order, order
    # the operator is told, and the stop is sent once more all the same
    assert (protocol.PATH_STOP, 200) in order[order.index((protocol.PATH_PREPARE, 409)) + 1 :], order
    assert seen["console_said"] == [
        "left: a stop arrived while the Prepare of left was sent. Every robot was sent the stop again."
    ]
    row = seen["row"]
    assert (row["state"], row["ready"], row["result"]) == ("IDLE", False, None)
    assert row["status"]["child"]["alive"] is False
    assert seen["show_state"] == protocol.CONDUCTOR_SETUP
    # no dance process was started and the robot was sent nothing
    assert "dance process" not in seen["log"] and seen["commands"] == []
    # a Prepare the operator presses after the stop is carried out
    assert seen["next"] in ("PREPARING", "READY")


def test_robot_whose_stop_cannot_arrive_stops_by_its_own_rule_because_the_heartbeats_end(scenarios):
    """STOP ALL with one robot that no stop request reaches. The console must not go on telling that robot's agent
    that all is well: from the stop on it asks for the status instead of sending heartbeats, and the agent's own
    rule for a silent console stops the dance. The stop is sent again all the while."""
    seen = scenarios("stop_cannot_arrive")
    for name in ("left", "right"):
        assert seen["before"][name]["state"] == "DANCING"
    # the other robot is not kept waiting
    assert seen["answers"]["right"] == "stopped" and seen["answers"]["left"] in ("pending", "unconfirmed")
    assert seen["answered_after"] < 2.0 and seen["gone_after"]["right"] < 2.0, seen["measured"]
    assert_interrupted(seen["results"]["right"], "DANCING", protocol.STOP_OPERATOR)
    # no stop reached the left agent, and none of the requests that did was a heartbeat
    assert seen["delivered_stops"] == []
    left_gone = seen["gone_after"]["left"]
    meanwhile = [path for after, _, path in seen["requests"] if 0.1 < after < left_gone]
    assert protocol.PATH_HEARTBEAT not in meanwhile and protocol.PATH_STATUS in meanwhile, meanwhile
    assert meanwhile.count(protocol.PATH_STOP) >= 2
    # so the agent heard silence and stopped the dance after its link-loss time, counted from the last heartbeat
    timeout = protocol.LINK_LOSS_TIMEOUT_DEFAULT
    assert timeout - 0.75 < left_gone < timeout + protocol.STOP_REPORT_AFTER, seen["measured"]
    assert_interrupted(seen["results"]["left"], "DANCING", protocol.STOP_LINK_LOSS)
    assert "the controller is silent for 2." in seen["logs"]["left"]
    assert "stop (link_loss): SIGTERM" in seen["logs"]["left"] and "operator_stop" not in seen["logs"]["left"]
    [record] = seen["records"]["left"]
    assert record["outcome"] == {"result": "interrupted", "reason": "interrupted"}
    assert record["parameters_not_restored"] == [] and 0 < record["summary"]["steps"] < 1000
    # the page shows the unconfirmed stop on the robot and in a banner, and the show cannot be armed meanwhile
    shown = seen["shown"]
    assert "unconfirmed" in shown["results"], shown
    at = shown["results"].index("unconfirmed")
    assert shown["problems"][at][0] == STOP_NOT_CONFIRMED and "stop_unconfirmed" in shown["banners"][at]
    # the agent's status confirmed the stop in the end, in the same entry of the show log
    log = seen["log"]
    [stop] = log["stops"]
    entry = stop["robots"]["left"]
    assert (stop["cause"], entry["result"]) == (protocol.STOP_OPERATOR, "stopped")
    assert entry["detail"] == "its agent reports no dance process (DONE)" and entry["attempts"] >= 2
    events = [event["text"] for event in log["events"]]
    assert any("left: NO ANSWER TO THE STOP YET" in text for text in events)
    assert any("left: the stop is confirmed after" in text for text in events)
    assert (log["outcome"], log["robots"]["left"]["outcome"]) == ("stopped", "stopped")


def test_stop_that_a_device_answers_in_the_agents_place_is_not_confirmed_and_the_heartbeats_end(scenarios):
    """G1. STOP ALL with one robot whose stop requests a device on the path answers itself, with 200, within a
    millisecond. The console takes only what the agent signed for the request: that robot's stop is shown as not
    confirmed, on the row and in the banner, the robot gets no heartbeat, and its own rule for a silent console
    stops the dance. Its agent's signed status confirms the stop afterwards."""
    seen = scenarios("forged_stop_answer")
    for name in ("left", "right"):
        assert seen["before"][name]["state"] == "DANCING"
    assert seen["answers"]["right"] == "stopped" and seen["answers"]["left"] in ("pending", "unconfirmed")
    assert seen["answered_after"] < 2.0 and seen["gone_after"]["right"] < 2.0, seen["measured"]
    assert_interrupted(seen["results"]["right"], "DANCING", protocol.STOP_OPERATOR)
    # no stop reached the left agent, and none of the requests that did was a heartbeat
    assert seen["delivered_stops"] == []
    left_gone = seen["gone_after"]["left"]
    meanwhile = [path for after, _, path in seen["requests"] if 0.1 < after < left_gone]
    assert protocol.PATH_HEARTBEAT not in meanwhile and protocol.PATH_STATUS in meanwhile, meanwhile
    # the device's answers came at once; the stop was still sent at the loop's pace, two requests an attempt
    stops = [after for after, _, path in seen["requests"] if path == protocol.PATH_STOP and 0.0 <= after < left_gone]
    assert 4 <= len(stops) <= 2 * (left_gone / seen["stop_period"] + 2), (len(stops), left_gone)
    timeout = protocol.LINK_LOSS_TIMEOUT_DEFAULT
    assert timeout - 0.75 < left_gone < timeout + protocol.STOP_REPORT_AFTER, seen["measured"]
    assert_interrupted(seen["results"]["left"], "DANCING", protocol.STOP_LINK_LOSS)
    assert "the controller is silent for 2." in seen["logs"]["left"]
    assert "stop (link_loss): SIGTERM" in seen["logs"]["left"] and "operator_stop" not in seen["logs"]["left"]
    shown = seen["shown"]
    assert "unconfirmed" in shown["results"] and "stopped" not in shown["results"][:1], shown
    at = shown["results"].index("unconfirmed")
    assert shown["problems"][at][0] == STOP_NOT_CONFIRMED and "stop_unconfirmed" in shown["banners"][at]
    log = seen["log"]
    [stop] = log["stops"]
    entry = stop["robots"]["left"]
    assert (stop["cause"], entry["result"]) == (protocol.STOP_OPERATOR, "stopped")
    assert entry["detail"] == "its agent reports no dance process (DONE)" and entry["attempts"] >= 2
    events = [event["text"] for event in log["events"]]
    assert any(f"left: NO ANSWER TO THE STOP YET ({NOT_THE_AGENTS_ANSWER}" in text for text in events)
    assert any("left: the stop is confirmed after" in text for text in events)
    assert (log["outcome"], log["robots"]["left"]["outcome"]) == ("stopped", "stopped")


def test_dance_gets_through_a_link_with_late_and_lost_heartbeats(scenarios):
    """G1b (a) on real processes: 300 ms of jitter each way and every fifth heartbeat lost, for a whole dance.
    The robot dances to the end; neither the plain link-loss rule nor the challenge chain stops it."""
    seen = scenarios("lossy_heartbeats")
    result = seen["results"]["left"]
    assert (result["outcome"], result["exit_code"], result["stop_cause"]) == ("completed", 0, None), seen["measured"]
    assert result["summary"]["steps"] == 1000
    assert seen["log"]["outcome"] == "completed" and seen["log"]["stops"] == []
    assert "stop (" not in seen["logs"]
    # the link was as bad as said, and the agent took what arrived: a stale one now and then costs nothing
    assert seen["lost"] >= 3 and seen["lost"] * 4 <= seen["sent"] <= seen["lost"] * 6 + 5, seen["measured"]
    assert seen["answers"].count(200) >= 10 and set(seen["answers"]) <= {200, 409}, seen["measured"]
    assert not any("THE STOP" in text or "lost" in text for text in seen["events"]), seen["events"]


def test_heartbeats_a_device_kept_back_do_not_keep_the_robot_dancing_after_its_console_fell_silent(scenarios):
    """G1b (b) on real processes. The device feeds the agent the console's own heartbeats, each with a right
    signature and a new counter, one every 1.5 s, after the console signed its last one. A heartbeat vouches for
    its console for ``CHALLENGE_LIFETIME`` after the challenge it carries was issued, which was before the
    console signed it; so the agent's link-loss rule stops the dance at most ``CHALLENGE_LIFETIME +
    link_loss_timeout`` after the console's last heartbeat, whatever is fed to it afterwards."""
    seen = scenarios("banked_heartbeats")
    assert seen["before"]["state"] == "DANCING" and seen["viewer_controls"] is False
    assert seen["before"]["status"]["link_loss_timeout"] == protocol.LINK_LOSS_TIMEOUT_DEFAULT
    # the console heard nothing, called the robot lost and tried to stop it; it signed no heartbeat after that
    assert seen["console_stop"]["cause"] == STOP_ROBOT_LOST and seen["other_delivered"] == []
    assert seen["banked"] >= 4, seen["measured"]
    # the device had heartbeats left when the agent stopped, and went on feeding them
    fed = seen["fed"]
    assert len(fed) >= 3 and len(fed) < seen["banked"], seen["measured"]
    assert [after for after, _ in fed] == sorted(after for after, _ in fed)
    late = [status for after, status in fed if after > seen["last_signed"] + protocol.CHALLENGE_LIFETIME]
    assert late and set(late) == {409}, seen["measured"]
    # the bound, with half a second for the agent's tick, the status round of this test and a busy machine
    limit = protocol.CHALLENGE_LIFETIME + protocol.LINK_LOSS_TIMEOUT_DEFAULT
    assert seen["stopped_after_last_signed"] <= limit + 0.5, seen["measured"]
    # and not before the plain rule would have: the heartbeats that arrived in time did count
    assert seen["stopped_after"] >= protocol.LINK_LOSS_TIMEOUT_DEFAULT - 0.25, seen["measured"]
    assert seen["stopped_status"]["child"]["stop_cause"] == protocol.STOP_LINK_LOSS
    assert "stop (link_loss): SIGTERM" in seen["logs"] and "operator_stop" not in seen["logs"]
    [record] = seen["records"]
    assert record["outcome"] == {"result": "interrupted", "reason": "interrupted"}


def test_console_that_disappears_during_the_prepare_stops_the_posture_move(scenarios):
    """A Prepare moves the robot on the console's word, so it needs the console to be there: when the heartbeats
    end the agent stops the move, also an agent that lets a dance go on without the console."""
    seen = scenarios("console_lost_during_prepare")
    there = seen["with_console"]
    assert (there["state"], there["status"]["phase"], there["status"]["on_link_loss"]) == (
        "PREPARING",
        "posture",
        protocol.ON_LINK_LOSS_CONTINUE,
    )
    timeout = protocol.LINK_LOSS_TIMEOUT_DEFAULT
    assert timeout - 0.75 < seen["gone_after"] < timeout + protocol.STOP_REPORT_AFTER, seen["measured"]
    assert "the controller is silent for 2." in seen["log"] and "s during the Prepare" in seen["log"]
    assert f"stop (link_loss): SIGTERM to the dance process {seen['pid']} in state PREPARING" in seen["log"]
    # ended the runtime's way: the posture move called off, no stream, the record written
    [record] = seen["records"]
    assert record["outcome"] == {"result": "interrupted", "reason": "interrupted"}
    assert record["parameters_not_restored"] == [] and record["schedule"] is None
    [commands] = seen["commands"]
    assert (commands["commands"], commands["streams"]) == (1, 0)
    row = seen["row_after"]
    assert (row["state"], row["status"]["child"]["alive"]) == ("DONE", False)
    assert_interrupted(row["result"], "PREPARING", protocol.STOP_LINK_LOSS)


# -- afterwards


def test_no_process_is_left_behind(scenarios):
    assert scenarios("left over") == []
