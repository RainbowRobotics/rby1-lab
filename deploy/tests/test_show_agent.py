# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The show agent: its command line, its HTTP API and, as real processes, an agent with its dance processes.

Three parts:

* the command line: what follows ``--`` goes through ``run_dance.py``'s parser, which options an agent refuses, what
  it prints and that nothing serves without the typed yes;
* the API on a dance process played by the test and a clock of the test's own: signatures (for this agent's name),
  the challenge that keeps a held-back request from being followed, the signed clock exchange, the controller and
  its viewers, the status, the refusals;
* real processes on the loopback interface: the agent (``tests/show_fake_child.py agent``) and its dance processes,
  which run the real ``run_dance.main`` against the fake robot in real time. The scenarios (a check, a show of two
  robots, a stop in each state, a console lost during the Prepare and during the countdown, an agent that is
  ended or killed) run side by side, each on its own agent, and the tests look at what each observed.
"""

import concurrent.futures
import contextlib
import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.parse
from pathlib import Path
from types import SimpleNamespace

import pytest
from show_fake_agent import FakeAgent
from test_show_supervisor import POSTURE_QUESTION, START_QUESTION, Clock, ScriptedChild, Served

import run_dance
import show_agent
from rby1_reach_runtime import show_http, show_operator
from rby1_reach_runtime import show_protocol as protocol
from rby1_reach_runtime.show_conductor import (
    AgentClient,
    AgentError,
    ConductorError,
    ConductorTiming,
    ShowConductor,
    connect_agents,
    unsigned_refusal_text,
)
from rby1_reach_runtime.show_http import HttpError, JsonHttpClient, Request, request_once
from rby1_reach_runtime.show_preset import parse_show_preset
from rby1_reach_runtime.show_protocol import RequestSigner, RequestVerifier
from rby1_reach_runtime.show_supervisor import STOP_COMMAND_TIMEOUT, AgentSettings, PipeChild, Supervisor

DEPLOY_DIR = Path(__file__).resolve().parents[1]
FAKE_AGENT = DEPLOY_DIR / "tests/show_fake_child.py"
MOTIONS = DEPLOY_DIR.parent / "src/rby1_lab/assets/data/motions"
ROBOT_VERSIONS = {"v1.2": MOTIONS / "test_groove_stance.npz", "v1.3": MOTIONS / "test_groove_stance_m_v1.3.npz"}
"""The tracked test motion of each hardware version, of which the playback bundles of these tests are made."""
KEY = bytes(range(1, 33))
FRESH_PATHS = ("/session", "/check", "/prepare", "/arm", "/go")
"""The requests an agent follows only with a challenge of its last 2 s. Spelled out here: the tests must not follow
the protocol's own list when that loses an entry."""

if str(DEPLOY_DIR / "tools") not in sys.path:
    sys.path.insert(0, str(DEPLOY_DIR / "tools"))


# -- the command line


@pytest.fixture()
def key_file(tmp_path) -> Path:
    path = tmp_path / "show.key"
    path.write_text(KEY.hex() + "\n")
    return path


def agent_arguments(key_file: Path, bundle: Path, *dance: str, agent: tuple[str, ...] = ()) -> list[str]:
    own = ["--name", "left", "--key", str(key_file), "--listen", "127.0.0.1:0", *agent]
    return [*own, "--", "--bundle", str(bundle), "--address", "192.0.2.1:50051", *dance]


def test_help_works_without_the_sdk():
    code = (
        "import runpy, sys\n"
        "sys.modules['rby1_sdk'] = None\n"
        "sys.argv = ['show_agent.py', '--help']\n"
        "runpy.run_path(sys.argv[0], run_name='__main__')"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=DEPLOY_DIR)
    assert done.returncode == 0, done.stderr
    assert "usage: show_agent.py --name NAME --key FILE [options] -- <run_dance.py options>" in done.stdout
    for option in ("--enable-motion", "--allow-bring-up", "--on-link-loss", "--link-loss-timeout", "--ready-timeout"):
        assert option in done.stdout
    assert "--listen HOST:PORT" in done.stdout and "0.0.0.0:8770" in done.stdout and "--log-dir" in done.stdout


def test_importing_the_agent_loads_neither_the_sdk_nor_the_http_helpers():
    code = (
        "import sys\n"
        "import show_agent\n"
        "print([name for name in ('rby1_sdk', 'http.server', 'rby1_reach_runtime.show_http') if name in sys.modules])"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=DEPLOY_DIR, check=True)
    assert done.stdout.strip() == "[]"


def test_dance_options_follow_a_double_dash(key_file, dance_bundle, capsys):
    with pytest.raises(SystemExit) as stopped:
        show_agent.main(["--name", "left", "--key", str(key_file)])
    assert stopped.value.code == 2
    assert "the options of run_dance.py follow a '--'" in capsys.readouterr().err
    # what run_dance.py's parser refuses ends the agent the same way
    with pytest.raises(SystemExit) as stopped:
        show_agent.main(agent_arguments(key_file, dance_bundle, "--mode", "waltz"))
    assert stopped.value.code == 2
    assert "invalid choice: 'waltz'" in capsys.readouterr().err
    with pytest.raises(SystemExit) as stopped:
        show_agent.main(["--name", "left", "--key", str(key_file), "--", "--bundle", str(dance_bundle)])
    assert stopped.value.code == 2 and "--address" in capsys.readouterr().err


@pytest.mark.parametrize(
    "dance, message",
    [
        (("--yes",), "--yes skips every confirmation"),
        (("--audio", "song.mp3"), "the music of a show is played by the console"),
        (("--audio=song.mp3",), "the music of a show is played by the console"),
        (("--audio-latency", "0"), "the music of a show is played by the console"),
        (("--audio-song-time=0",), "the music of a show is played by the console"),
        (("--audio-s", "0"), "the music of a show is played by the console"),
        (("--mode", "playback", "--enable-motion"), "--enable-motion is an option of the agent"),
    ],
)
def test_options_an_agent_does_not_take_are_refused(key_file, dance_bundle, capsys, dance, message):
    assert show_agent.main(agent_arguments(key_file, dance_bundle, *dance)) == 2
    output = capsys.readouterr().out
    assert output.startswith("error: ") and message in output and "listening" not in output


@pytest.mark.parametrize(
    "agent, message",
    [
        (("--name", "left robot"), "--name must be"),
        # the name is part of every signed text: what the protocol cannot sign is refused here, not at the first request
        (("--name=-left",), "--name must be"),
        (("--name", ".left"), "--name must be"),
        (("--name", "x" * 65), "--name must be"),
        (("--listen", "8770"), "--listen must be HOST:PORT"),
        (("--listen", "0.0.0.0:99999"), "--listen must be HOST:PORT"),
        (("--link-loss-timeout", "0"), "--link-loss-timeout must be more than 0 and finite"),
        (("--link-loss-timeout", "inf"), "--link-loss-timeout must be more than 0 and finite"),
        (("--ready-timeout", "nan"), "--ready-timeout must be more than 0 and finite"),
    ],
)
def test_agent_options_that_make_no_sense_are_refused(key_file, dance_bundle, capsys, agent, message):
    assert show_agent.main(agent_arguments(key_file, dance_bundle, agent=agent)) == 2
    assert message in capsys.readouterr().out


def test_bundle_and_key_that_cannot_be_read_end_the_agent(key_file, dance_bundle, tmp_path, capsys):
    assert show_agent.main(agent_arguments(key_file, tmp_path / "no_bundle")) == 1
    assert capsys.readouterr().out.startswith("error: ")
    short = tmp_path / "short.key"
    short.write_text("abc123\n")
    assert show_agent.main(agent_arguments(short, dance_bundle)) == 1
    assert "must hold 64 hexadecimal digits" in capsys.readouterr().out
    assert show_agent.main(agent_arguments(tmp_path / "no.key", dance_bundle)) == 1
    assert "cannot be read" in capsys.readouterr().out
    # a mode the bundle cannot run is found before anybody is asked anything
    arguments = agent_arguments(key_file, dance_bundle, "--mode", "control", agent=("--enable-motion",))
    assert show_agent.main(arguments) == 1
    assert "Mode 'control' needs a bundle with a policy." in capsys.readouterr().out


SPEED = "--speed-scale must be between 0.05 and 1."
START_TIME = "--start-time must be at least 0 and less than the motion's"
DURATION = "--duration must be more than 0."
NOT_A_NUMBER = " is not a number."
POSITIVE = " must be more than 0 and finite."
STAGE = "--stage-half-size must be more than 0 in x and y."
REFUSED_BY_THE_RUNTIME = [
    (("--speed-scale", "0"), SPEED),
    (("--speed-scale", "-1"), SPEED),
    (("--speed-scale", "nan"), SPEED),
    (("--speed-scale", "inf"), SPEED),
    (("--speed-scale", "0.01"), SPEED),
    (("--speed-scale", "2"), SPEED),
    (("--start-time", "999"), START_TIME),
    (("--start-time", "-1"), START_TIME),
    (("--start-time", "nan"), START_TIME),
    (("--duration", "-1"), DURATION),
    (("--duration", "0"), DURATION),
    (("--duration", "nan"), DURATION),
    (("--duration", "0.001"), "--duration leaves less than one control step"),
    (("--mode", "hold", "--duration", "-1"), "--duration must not be negative in hold"),
    (("--mode", "hold", "--duration", "inf"), "--duration must be finite in hold."),
    (("--robot-model", "a"), "run it with --no-base."),
    (("--max-start-delay", "nan"), "--max-start-delay" + NOT_A_NUMBER),
    (("--max-start-delay", "0"), "--max-start-delay" + POSITIVE),
    (("--max-start-delay", "inf"), "--max-start-delay" + POSITIVE),
    (("--max-schedule-slip", "-1"), "--max-schedule-slip" + POSITIVE),
    (("--max-start-posture-error", "0"), "--max-start-posture-error" + POSITIVE),
    (("--max-base-yaw-error", "inf"), "--max-base-yaw-error" + POSITIVE),
    (("--max-tracking-error", "nan"), "--max-tracking-error" + NOT_A_NUMBER),
    (("--max-loop-delay", "nan"), "--max-loop-delay" + NOT_A_NUMBER),
    (("--stage-half-size", "nan", "2"), "--stage-half-size" + NOT_A_NUMBER),
    (("--posture-duration", "0"), "--posture-duration" + POSITIVE),
    (("--posture-duration", "-2"), "--posture-duration" + POSITIVE),
    (("--posture-duration", "nan"), "--posture-duration" + POSITIVE),
    (("--posture-duration", "inf"), "--posture-duration" + POSITIVE),
    (("--no-move-to-start", "--posture-duration", "nan"), "--posture-duration must be at least 0 and finite."),
    (("--stage-half-size", "-1", "-1"), STAGE),
    (("--stage-half-size", "2", "0"), STAGE),
    (("--stage-half-size", "-0.5", "2"), STAGE),
    (("--lead-time", "nan"), "--lead-time must be at least 0 and finite."),
    (("--lead-time", "-1"), "--lead-time must be at least 0 and finite."),
    (("--state-rate", "0"), "--state-rate" + POSITIVE),
    (("--state-rate", "nan"), "--state-rate" + POSITIVE),
    (("--state-rate", "-5"), "--state-rate" + POSITIVE),
    (("--max-loop-delay", "0"), "--max-loop-delay must be more than 0."),
    (("--max-loop-delay", "-1"), "--max-loop-delay must be more than 0."),
    (("--max-state-age", "0"), "--max-state-age must be more than 0."),
    (("--max-state-age", "-1"), "--max-state-age must be more than 0."),
]
"""Options ``run_dance.py`` refuses before it connects (``DanceSession.check_options``), with its words. The agent
has no rule of its own for the options of a dance."""
MOTION_ONLY = ("hold", "--robot-model")
"""Marks of the cases above that a rehearsal agent does not meet: its run is a dry run whatever mode was typed."""


@pytest.mark.parametrize("dance, message", REFUSED_BY_THE_RUNTIME)
def test_dance_options_no_dance_process_would_take_end_the_agent_before_anybody_is_asked(
    key_file, dance_bundle, tmp_path, capsys, monkeypatch, dance, message
):
    """agent/SUP-3: such a line used to be printed as accepted ("this run: -975.0 s"), the person at the robot was
    asked for the yes and the agent served; every Check and every Prepare then failed in the dance process."""
    monkeypatch.setattr("builtins.input", lambda prompt: pytest.fail("asked for a yes to a run that cannot exist"))
    monkeypatch.setattr(show_agent, "_serve", lambda *arguments: pytest.fail("the agent served"))
    agent = ("--enable-motion", "--log-dir", str(tmp_path / "logs"))
    arguments = agent_arguments(key_file, dance_bundle, "--mode", "playback", *dance, agent=agent)
    assert show_agent.main(arguments) == 2
    output = capsys.readouterr().out
    # one line, and nothing of what an agent that starts prints
    assert output.startswith("error: ") and message in output and output.count("\n") == 1, output
    assert not (tmp_path / "logs").exists()
    # the words are those of run_dance.py for the same line, which does not connect for it either
    sdk = SimpleNamespace(create_robot=lambda *arguments: pytest.fail("run_dance.py connected"))
    line = ["--bundle", str(dance_bundle), "--address", "a", "--log-dir", str(tmp_path / "runs")]
    assert run_dance.main([*line, "--mode", "playback", "--enable-motion", *dance], sdk=sdk) == 2
    assert f"error: {output.removeprefix('error: ').strip()}" in capsys.readouterr().out
    if not any(mark in dance for mark in MOTION_ONLY):
        # the rehearsal agent (no --enable-motion, every mode a dry run) is held to the same
        assert show_agent.main(agent_arguments(key_file, dance_bundle, "--mode", "playback", *dance)) == 2
        assert message in capsys.readouterr().out


@pytest.mark.parametrize(
    "dance",
    [
        (),
        ("--speed-scale", "0.05"),
        ("--speed-scale", "1"),
        ("--start-time", "1.5", "--duration", "0.5"),
        ("--duration", "inf"),
        ("--mode", "hold"),
        ("--mode", "hold", "--duration", "0"),
        ("--robot-model", "a", "--no-base"),
        ("--posture-duration", "0.5"),
        ("--stage-half-size", "0.25", "40"),
        ("--stage-half-size", "inf", "inf"),
        ("--max-start-delay", "0.001"),
        ("--max-loop-delay", "inf"),
        ("--max-state-age", "inf"),
        ("--no-move-to-start",),
        ("--no-move-to-start", "--posture-duration", "0"),
        ("--lead-time", "0"),
        ("--state-rate", "500"),
        # just above half a control step: one step for the runtime, and for the Check the agent makes of it
        ("--duration", "0.0050000001"),
        ("--duration", "0.123456789012"),
    ],
)
def test_dance_options_a_dance_process_takes_are_taken_by_the_agent(
    key_file, dance_bundle, tmp_path, monkeypatch, capsys, dance
):
    """The other side of the check at the start: no line ``run_dance.py`` runs is refused, and the Check the agent
    makes of it (a short dry run of the same options) is one ``run_dance.py`` runs too."""
    served = []

    def serve(args, config, key, address, show_argv, check_argv, child_command, log) -> int:
        served.append(check_argv)
        return 130

    monkeypatch.setattr("builtins.input", lambda prompt: "yes")
    monkeypatch.setattr(show_agent, "_serve", serve)
    agent = ("--enable-motion", "--log-dir", str(tmp_path / "logs"))
    arguments = agent_arguments(key_file, dance_bundle, "--mode", "playback", *dance, agent=agent)
    assert show_agent.main(arguments) == 130, capsys.readouterr().out
    [check_argv] = served
    contract = run_dance.load_dance_contract(dance_bundle)
    session = run_dance.DanceSession(run_dance.DanceRobotIO(None, "a", contract), contract, start_gate=lambda: None)
    check = run_dance.build_parser().parse_args(check_argv)
    session.check_options(run_dance.dance_options(check), state_rate=check.state_rate)
    # the Check runs as long as the line says, to the last digit, up to the length of a Check
    typed = run_dance.build_parser().parse_args(["--bundle", "b", "--address", "a", *dance]).duration
    assert check.duration == min(typed or show_agent.CHECK_DURATION, show_agent.CHECK_DURATION)


def test_agent_holds_its_dance_options_to_the_check_of_the_dance_process(
    key_file, dance_bundle, tmp_path, monkeypatch, capsys
):
    """One rule in one place: what the agent asks at its start is ``DanceSession.check_options``, the check
    ``run_dance.py`` runs in the dance process, with the options ``run_dance.py`` makes of the same line. A rule
    added there is the agent's rule at once."""
    checked, rates = [], []

    def check_options(session, options, state_rate=None):
        checked.append((session, options))
        rates.append(state_rate)
        if len(checked) == rule_breaks_at:
            raise ValueError("--some-option does not fit the bundle.")

    monkeypatch.setattr(run_dance.DanceSession, "check_options", check_options)
    monkeypatch.setattr(show_agent, "_serve", lambda *arguments: 130)
    dance = ("--mode", "playback", "--speed-scale", "0.5", "--stage-half-size", "1", "3", "--max-tracking-error", "0.2")
    dance += ("--state-rate", "500", "--posture-duration", "0", "--no-move-to-start")
    arguments = agent_arguments(key_file, dance_bundle, *dance, agent=("--log-dir", str(tmp_path / "logs")))
    rule_breaks_at = 0
    # with the check silenced the agent has nothing to say against any dance option: it holds no rule of its own
    assert show_agent.main(arguments) == 130 and rates == [500.0, 500.0]
    capsys.readouterr()
    # the show's options and the Check's, each as run_dance.py reads the line the dance process will get
    show_argv, check_argv, _ = show_agent.resolve_dance_arguments(arguments[arguments.index("--") + 1 :], False)
    expected = [run_dance.dance_options(run_dance.build_parser().parse_args(argv)) for argv in (show_argv, check_argv)]
    assert [options for _, options in checked] == expected
    for session, _ in checked:
        # a session that is connected to nothing and waits for a start time, like every dance process of an agent
        assert session.io._sdk is None and session.io._robot is None and session._start_gate is not None
    for rule_breaks_at, where in ((1, "error: --some-option"), (2, "error: the Check of these options")):
        checked.clear()
        assert show_agent.main(arguments) == 2 and len(checked) == rule_breaks_at
        output = capsys.readouterr().out
        assert output.startswith(where) and "--some-option does not fit the bundle." in output
        assert output.count("\n") == 1


def test_options_no_dance_process_would_take_are_a_kind_of_value_error(dance_bundle, tmp_path):
    base = ["--bundle", str(dance_bundle), "--address", "a"]
    with pytest.raises(show_agent.DanceOptionError, match="--speed-scale must be between 0.05 and 1."):
        show_agent.describe_dance([*base, "--speed-scale", "0"])
    assert issubclass(show_agent.DanceOptionError, ValueError)
    # a bundle that cannot be read is no usage error, whatever the options are
    with pytest.raises((run_dance.ContractError, OSError)) as failed:
        show_agent.describe_dance(["--bundle", str(tmp_path / "no_bundle"), "--address", "a", "--speed-scale", "0"])
    assert not isinstance(failed.value, show_agent.DanceOptionError)


@pytest.mark.parametrize(
    "error", [EOFError(), RuntimeError("input(): lost sys.stdin"), OSError(5, "Input/output error")], ids=type
)
def test_question_nobody_can_answer_is_a_no(monkeypatch, error):
    def nobody(prompt):
        raise error

    monkeypatch.setattr("builtins.input", nobody)
    assert show_agent.confirm("Move?") is False


def test_question_on_a_stdin_that_was_closed_before_the_start_is_a_no(monkeypatch, capsys):
    """agent/SUP-4: ``show_agent.py ... <&-`` ended in "RuntimeError: input(): lost sys.stdin"."""
    monkeypatch.setattr(sys, "stdin", None)
    assert show_agent.confirm("Move?") is False


@pytest.mark.parametrize("typed, agreed", [("yes", True), (" yes ", True), ("y", False), ("YES", False), ("", False)])
def test_only_a_yes_is_a_yes(monkeypatch, typed, agreed):
    monkeypatch.setattr("builtins.input", lambda prompt: typed)
    assert show_agent.confirm("Move?") is agreed


def test_agent_whose_stdin_is_closed_does_not_start_and_says_so(key_file, dance_bundle, tmp_path):
    """The whole program, started as ``show_agent.py ... --enable-motion <&-``."""
    agent = ("--enable-motion", "--log-dir", str(tmp_path / "logs"))
    arguments = agent_arguments(key_file, dance_bundle, "--mode", "playback", agent=agent)
    done = subprocess.run(
        ["sh", "-c", 'exec "$@" <&-', "sh", sys.executable, "show_agent.py", *arguments],
        capture_output=True,
        text=True,
        cwd=DEPLOY_DIR,
        timeout=120,
    )
    assert done.returncode == 1, done.stderr
    assert done.stdout.rstrip().endswith("no 'yes': the agent does not start")
    assert "Traceback" not in done.stderr and not (tmp_path / "logs").exists()


def test_agent_raises_its_limit_of_open_files_before_it_listens(key_file, dance_bundle, tmp_path, capsys, monkeypatch):
    order = []

    class TakenPort:
        def __init__(self, host, port, **options):
            order.append("server")
            raise OSError("the address is in use")

    monkeypatch.setattr(show_http, "raise_open_file_limit", lambda: order.append("limit") or 4096)
    monkeypatch.setattr(show_http, "JsonHttpServer", TakenPort)
    arguments = agent_arguments(key_file, dance_bundle, agent=("--log-dir", str(tmp_path / "logs")))
    assert show_agent.main(arguments) == 1
    assert order == ["limit", "server"]
    assert "error: cannot listen on 127.0.0.1:0: the address is in use" in capsys.readouterr().out


@pytest.mark.parametrize("typed", [None, "", "y\n", "no\n", "YES\n"])
def test_motion_needs_the_typed_yes(key_file, dance_bundle, tmp_path, capsys, monkeypatch, typed):
    """Without the yes (also when nobody can answer) the agent ends before it listens or writes anything."""

    def answer(prompt):
        print(prompt, end="")
        if typed is None:
            raise EOFError
        return typed.rstrip("\n")

    monkeypatch.setattr("builtins.input", answer)
    monkeypatch.setattr(show_agent, "_serve", lambda *arguments: pytest.fail("the agent served without a yes"))
    arguments = agent_arguments(
        key_file,
        dance_bundle,
        "--mode",
        "playback",
        "--stage-half-size",
        "2",
        "3",
        agent=("--enable-motion", "--log-dir", str(tmp_path / "logs")),
    )
    assert show_agent.main(arguments) == 1
    output = capsys.readouterr().out
    # what the yes would have covered is on the screen before the question
    contract = json.loads((dance_bundle / "contract.json").read_text())
    assert f"bundle: {dance_bundle.name} ({contract['task']}, hardware v1.2, contract sha256 " in output
    assert re.search(r"contract sha256 [0-9a-f]{64}\)", output) and re.search(r"motion: \d+\.\d s; this run", output)
    assert "mode='playback'" in output and "stage_half_size=[2.0, 3.0]" in output and "enable_motion=True" in output
    assert "can now move the robot at 192.0.2.1:50051: playback of the bundle above" in output
    assert "Type 'yes' to continue: " in output and output.rstrip().endswith("no 'yes': the agent does not start")
    assert not (tmp_path / "logs").exists()


def test_without_enable_motion_the_agent_asks_nothing_and_runs_dry(
    key_file, dance_bundle, tmp_path, capsys, monkeypatch
):
    served = []
    monkeypatch.setattr("builtins.input", lambda prompt: pytest.fail("a rehearsal asks nothing"))
    monkeypatch.setattr(show_agent, "_serve", lambda *arguments: served.append(arguments) or 130)
    arguments = agent_arguments(
        key_file, dance_bundle, "--mode", "playback", "--duration", "5", agent=("--log-dir", str(tmp_path / "logs"))
    )
    assert show_agent.main(arguments) == 130
    output = capsys.readouterr().out
    assert "no --enable-motion: mode 'playback' runs as a dry run; nothing is sent to the robot" in output
    assert "mode='dry-run'" in output and "enable_motion=False" in output
    [(args, config, key, address, show_argv, check_argv, child_command, log)] = served
    assert config["mode"] == "dry-run" and key == KEY and address == ("127.0.0.1", 0) and child_command is None
    assert show_argv[-2:] == ["--mode", "dry-run"] and "--enable-motion" not in show_argv
    assert check_argv[-4:] == ["--mode", "dry-run", "--duration", "2.0"]
    assert list((tmp_path / "logs").glob("*_left.log")) == [log.path]


def test_dance_arguments_of_a_show_and_of_a_check():
    given = ["--bundle", "b", "--address", "a", "--mode", "control", "--speed-scale", "0.5"]
    show, check, note = show_agent.resolve_dance_arguments(given, enable_motion=True)
    assert show == [*given, "--enable-motion"] and note == ""
    # a check is a short dry run, whatever the show is
    assert check == [*given, "--mode", "dry-run", "--duration", "2.0"]
    show, check, note = show_agent.resolve_dance_arguments([*given, "--duration", "0.5"], enable_motion=False)
    assert show == [*given, "--duration", "0.5", "--mode", "dry-run"] and "mode 'control' runs as a dry run" in note
    assert check[-4:] == ["--mode", "dry-run", "--duration", "0.5"]
    # the option given on both sides of the "--" is not doubled
    both = [*given, "--enable-motion"]
    assert show_agent.resolve_dance_arguments(both, enable_motion=True)[0] == both
    assert show_agent.resolve_dance_arguments(["--bundle", "b", "--address", "a"], enable_motion=False)[2] == ""
    # hold's "--duration 0" is its word for the default length, not a length a dry run could have
    hold = ["--bundle", "b", "--address", "a", "--mode", "hold", "--duration", "0"]
    assert show_agent.resolve_dance_arguments(hold, enable_motion=True)[1][-4:] == [
        *("--mode", "dry-run"),
        *("--duration", "2.0"),
    ]
    # a length is written so that it reads back as the same number, not rounded to six digits
    exact = [*given, "--duration", "0.0050000001"]
    assert show_agent.resolve_dance_arguments(exact, enable_motion=True)[1][-1] == "0.0050000001"
    assert float(show_agent.resolve_dance_arguments([*given, "--duration", "1.23456789"], True)[1][-1]) == 1.23456789


def test_config_block_describes_the_bundle_and_the_run(dance_bundle):
    base = ["--bundle", str(dance_bundle), "--address", "a"]
    contract = json.loads((dance_bundle / "contract.json").read_text())
    config = show_agent.describe_dance([*base, "--mode", "playback", "--stage-half-size", "2", "3", "--no-base"])
    assert set(config) >= {
        "bundle",
        "contract_sha256",
        "task",
        "model_version",
        "mode",
        "speed_scale",
        "start_time",
        "use_base",
        "stage_half_size",
        "motion_duration_s",
        "robot_model_version_stated",
    }
    assert (config["bundle"], config["task"], config["model_version"]) == (dance_bundle.name, contract["task"], "v1.2")
    assert len(config["contract_sha256"]) == 64 and config["robot_model"] == "M"
    assert (config["mode"], config["speed_scale"], config["start_time"], config["use_base"]) == (
        "playback",
        1.0,
        0.0,
        False,
    )
    assert config["stage_half_size"] == [2.0, 3.0] and config["robot_model_version_stated"] is None
    motion = config["motion_duration_s"]
    assert config["run_duration_s"] == pytest.approx(motion)
    half = show_agent.describe_dance(
        [*base, "--speed-scale", "0.5", "--start-time", "1", "--robot-model-version", "v1.2"]
    )
    assert (
        half["run_duration_s"] == pytest.approx((motion - 1.0) / 0.5) and half["robot_model_version_stated"] == "v1.2"
    )
    assert show_agent.describe_dance([*base, "--duration", "3"])["run_duration_s"] == 3.0
    assert show_agent.describe_dance([*base, "--mode", "hold"])["run_duration_s"] == 3.0
    # runs the runtime takes: a duration beyond the motion is the rest of the motion, and hold for 0 s holds for 3 s
    assert show_agent.describe_dance([*base, "--duration", "inf"])["run_duration_s"] == pytest.approx(motion)
    assert show_agent.describe_dance([*base, "--mode", "hold", "--duration", "0"])["run_duration_s"] == 3.0
    assert show_agent.describe_dance([*base, "--speed-scale", "0.05"])["run_duration_s"] == pytest.approx(motion / 0.05)
    json.dumps(config)


def test_listen_address():
    assert show_agent.parse_listen("0.0.0.0:8770") == ("0.0.0.0", 8770)
    assert show_agent.parse_listen(" 127.0.0.1:0 ") == ("127.0.0.1", 0)
    for text in ("8770", ":8770", "host:", "host:port", "host:-1", "host:65536"):
        with pytest.raises(ValueError):
            show_agent.parse_listen(text)


def test_dance_process_whose_agent_is_gone_does_not_start():
    command = [sys.executable, "show_agent.py", show_agent.CHILD_FLAG, "0", "1", "--parent-pid", "1"]
    done = subprocess.run(
        [*command, "--", "--bundle", "none", "--address", "none"], capture_output=True, text=True, cwd=DEPLOY_DIR
    )
    assert done.returncode == 1 and "the agent that started this dance process is gone" in done.stderr


def test_check_process_refuses_a_run_that_would_send(dance_bundle):
    dance = ["--bundle", str(dance_bundle), "--address", "192.0.2.1:50051", "--mode", "hold", "--enable-motion"]

    def command(read_fd: int, write_fd: int) -> list[str]:
        own = [show_agent.CHILD_FLAG, str(read_fd), str(write_fd), "--parent-pid", str(os.getpid()), "--check"]
        return [sys.executable, str(DEPLOY_DIR / "show_agent.py"), *own, "--", *dance]

    child = PipeChild.spawn(command)
    try:
        events = []
        deadline = time.monotonic() + 30.0
        while child.poll() is None and time.monotonic() < deadline:
            events += child.read_events()
            time.sleep(0.02)
        events += child.read_events()
        assert child.poll() == 2
        assert events == [
            {"report": "error: a check runs --mode dry-run only."},
            {"result": {"exit_code": 2, "outcome": None, "reason": "a check runs --mode dry-run only."}},
        ]
    finally:
        child.kill()
        child.close()


@pytest.fixture()
def child_in_process(monkeypatch):
    """``dance_child_main`` in this process, around a ``run_dance.main`` of the test's own.

    Yields ``run(main) -> exit code`` and the list of signals that reached the handler of the test instead of the
    child's. The signal handlers of the test process are put back afterwards, and the parent-death signal is not set:
    it would stay on the test process.
    """
    monkeypatch.setattr(show_operator, "die_with_parent", lambda parent_pid: True)
    numbers = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
    before = {number: signal.getsignal(number) for number in numbers}
    missed: list[int] = []
    # in place of the default action, which would end the test run, should the child take no handler of its own
    signal.signal(signal.SIGTERM, lambda signum, frame: missed.append(signum))
    child_reads, agent_writes = os.pipe()
    agent_reads, child_writes = os.pipe()

    def run(main) -> int:
        monkeypatch.setattr(run_dance, "main", main)
        own = [str(child_reads), str(child_writes), "--parent-pid", str(os.getppid())]
        return show_agent.dance_child_main([*own, "--", "--bundle", "none", "--address", "none"])

    try:
        yield run, missed
    finally:
        for number, handler in before.items():
            signal.signal(number, handler)
        for fd in (child_reads, agent_writes, agent_reads, child_writes):
            with contextlib.suppress(OSError):
                os.close(fd)


def signal_self(number: int) -> None:
    """Send this process a signal and return once its Python handler has run."""
    os.kill(os.getpid(), number)
    # a handler runs between two bytecodes, not inside the call above
    for _ in range(100):
        pass


def test_stop_before_the_run_handles_signals_ends_the_dance_process(child_in_process):
    """Loading and connecting come before the run's own signal handling: a stop there ends the process through
    its clean-up, and a second one does not cut that short."""
    run, missed = child_in_process
    reached = []

    def main(argv, sdk=None, operator=None):
        try:
            signal_self(signal.SIGTERM)
            reached.append("not stopped")
        finally:
            signal_self(signal.SIGTERM)
            reached.append("clean-up finished")
        return 0

    assert run(main) == 130
    assert reached == ["clean-up finished"] and missed == []


def test_stop_after_the_run_announced_its_shutdown_does_not_cut_the_result_short(child_in_process):
    run, missed = child_in_process
    reached = []

    def main(argv, sdk=None, operator=None):
        operator.on_phase("stop")
        for number in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            signal_self(number)
        reached.append("record and result")
        return 3

    assert run(main) == 3
    assert reached == ["record and result"] and missed == []


# -- the API, on a dance process played by the test


CONSOLE_ID = "0123456789abcdef0123456789abcdef"
"""The id a console of these tests marks its commands and stops with (``protocol.StopMark``)."""


class DirectSupervisor(Supervisor):
    """A supervisor whose commands run on the calling thread, so the test's clock decides everything."""

    def submit(self, name, *, timeout=None, mark=None, **arguments):
        self._remember_stop(name, mark)
        reply = self._carry_out(name, arguments, mark)
        self.step()
        return reply


class ApiConsole:
    """One console of the API tests: a session and requests signed for it, handed straight to the handlers.

    It keeps the agent's challenge as a console does (the protocol's ``ChallengeCache`` on the rig's clock): every
    answer is looked at for one, and a session request, a Check, a Prepare, an Arm and a GO carry the one it holds,
    after asking for the status when that one is older than a second. A heartbeat carries the one it holds as it
    is, without asking.
    """

    def __init__(self, rig: "ApiRig", open_session: bool = True, key: bytes = KEY, agent: str = "left"):
        self.rig, self.signer = rig, RequestSigner(key, agent=agent)
        self.challenges = protocol.ChallengeCache(now=rig.clock.now)
        self.controller = None
        if open_session:
            status, reply = self.open_session()
            assert status == 200, reply

    def open_session(self):
        """Ask for a session as a console does: the first request of a console that holds no current challenge is
        refused as stale and brings one, with which it asks once more."""
        status, reply = self.session_request()
        if (status, reply.get("error")) == (409, "stale"):
            status, reply = self.session_request()
        if status == 200:
            self.signer.adopt(reply)
            self.controller = reply["controller"]
        return status, reply

    def session_request(self):
        headers, body = self.signer.session_request(self.challenges.challenge)
        return self.call("POST", protocol.PATH_SESSION, headers, body)

    def call(self, method: str, path: str, headers: dict | None = None, body: bytes = b""):
        status, reply, _ = self.rig.call(method, path, headers, body)
        self.challenges.remember(reply)
        return status, reply

    def signed(self, path: str, message: dict | None = None, *, fresh: bool = True) -> tuple[dict, bytes]:
        """Headers and body of a POST as this console signs it now. A request that must carry a challenge gets the
        one the console holds; ``fresh=False`` signs the message as it is."""
        if fresh and path in FRESH_PATHS:
            if not self.challenges.is_fresh() and self.signer.session is not None:
                self.status()
            message = self.challenges.attach(message)
        elif fresh and path == protocol.PATH_HEARTBEAT:
            message = self.challenges.attach(message)
        body = protocol.encode_body(message) if message is not None else b""
        return self.signer.headers("POST", path, body), body

    def post(self, path: str, message: dict | None = None, *, fresh: bool = True):
        headers, body = self.signed(path, message, fresh=fresh)
        return self.call("POST", path, headers, body)

    def status(self):
        return self.call("GET", protocol.PATH_STATUS, self.signer.headers("GET", protocol.PATH_STATUS))

    def stop_without_session(self):
        headers, body = self.signer.stop_request()
        return self.call("POST", protocol.PATH_STOP, headers, body)


class ApiRig:
    """The agent's API with its verifier and supervisor on one clock, without a server and without threads."""

    def __init__(self, **settings):
        self.clock = Clock()
        self.children: list[ScriptedChild] = []
        self.lines: list[str] = []
        self.verifier = RequestVerifier(KEY, now=self.clock.now, agent="left")
        self.supervisor = DirectSupervisor(
            AgentSettings(name="left", config={"mode": "playback"}, **settings),
            self.spawn,
            now=self.clock.now,
            heartbeat_age=self.verifier.heartbeat_age,
            log=self.lines.append,
        )
        self.api = show_agent.AgentApi(self.supervisor, self.verifier, self.lines.append, now=self.clock.now)
        self.routes: dict[tuple[str, str], object] = {}
        self.api.install(self)

    def route(self, method: str, path: str, handler) -> None:
        self.routes[(method, path)] = handler

    def spawn(self, kind: str) -> ScriptedChild:
        self.children.append(ScriptedChild(6000 + len(self.children), obeys_sigterm=False))
        return self.children[-1]

    @property
    def child(self) -> ScriptedChild:
        return self.children[-1]

    def call(self, method: str, target: str, headers: dict | None = None, body: bytes = b""):
        """Hand a request to its handler as the server does: ``target`` is the path with its query."""
        path, _, query = target.partition("?")
        parameters = dict(urllib.parse.parse_qsl(query, keep_blank_values=True))
        request = Request(method, target, path, parameters, headers or {}, body, ("192.0.2.7", 40000))
        return self.routes[(method, path)](request)

    def wait(self, seconds: float, heartbeat: ApiConsole | None = None) -> str:
        for _ in range(round(seconds / 0.125)):
            self.clock.time += 0.125
            if heartbeat is not None:
                assert heartbeat.post(protocol.PATH_HEARTBEAT)[0] == 200
            self.supervisor.step()
        return self.supervisor.status()["state"]

    def to_ready(self, console: ApiConsole) -> None:
        assert console.post(protocol.PATH_PREPARE, {"confirmed": True})[0] == 200
        self.child.ask("posture", POSTURE_QUESTION)
        self.child.ask("start", START_QUESTION)
        self.supervisor.step()
        assert self.supervisor.status()["state"] == "READY"


def test_api_has_every_path_of_the_protocol():
    rig = ApiRig()
    assert sorted(rig.routes) == sorted(
        [
            ("GET", "/time"),
            ("POST", "/session"),
            ("POST", "/heartbeat"),
            ("GET", "/status"),
            ("POST", "/check"),
            ("POST", "/prepare"),
            ("POST", "/arm"),
            ("POST", "/go"),
            ("POST", "/disarm"),
            ("POST", "/cancel"),
            ("POST", "/stop"),
        ]
    )


def test_clock_exchange_needs_no_signature_and_its_answer_is_signed_for_this_agent_and_this_request():
    rig = ApiRig()
    readings = iter([2000.25, 2000.5])
    rig.api._now = lambda: next(readings)
    signer = RequestSigner(KEY, agent="left")
    nonce, target = signer.time_request()
    status, reply, _ = rig.call("GET", target)
    # the reading at the request's arrival and the one right before the answer, and nothing else
    assert status == 200 and reply == protocol.signed_time_reply(KEY, "left", nonce, 2000.25, 2000.5)
    assert sorted(reply) == ["mac", "t_receive", "t_send"]
    assert signer.check_time_reply(nonce, reply, VERSION_ONLY) == (2000.25, 2000.5)
    # the answer is no measurement of another robot, of another exchange or under another key
    with pytest.raises(protocol.TimeMacError):
        RequestSigner(KEY, agent="right").check_time_reply(nonce, reply, VERSION_ONLY)
    with pytest.raises(protocol.TimeMacError):
        signer.check_time_reply(signer.time_request()[0], reply, VERSION_ONLY)
    with pytest.raises(protocol.TimeMacError):
        RequestSigner(bytes(range(2, 34)), agent="left").check_time_reply(nonce, reply, VERSION_ONLY)
    with pytest.raises(protocol.TimeMacError):
        signer.check_time_reply(nonce, {**reply, "t_send": reply["t_send"] + 5.0}, VERSION_ONLY)
    # nor with another version header than the one the agent signed its answer with
    for changed in ({}, {"X-Show-Protocol": "0"}, {"X-Show-Protocol": "2"}):
        with pytest.raises(protocol.TimeMacError):
            signer.check_time_reply(nonce, reply, changed)


@pytest.mark.parametrize(
    "target", ["/time", "/time?n=", "/time?n=abc", "/time?n=" + "A" * 32, "/time?n=" + "0" * 33, "/time?m=" + "0" * 32]
)
def test_clock_exchange_without_its_random_number_is_refused(target):
    """The agent signs the number for whoever asks, so it signs nothing but a random number of the right shape."""
    rig = ApiRig()
    status, reply, _ = rig.call("GET", target)
    assert (status, reply["error"]) == (400, "malformed") and "mac" not in reply and "t_send" not in reply


def test_session_answer_is_the_status_with_the_session_id():
    rig = ApiRig(enable_motion=True)
    console = ApiConsole(rig, open_session=False)
    # a console that never heard of this agent holds no challenge: the refusal brings the first one
    status, reply = console.session_request()
    assert (status, reply["error"]) == (409, "stale") and "session" not in reply
    assert re.fullmatch(r"[0-9a-f]{32}", reply["challenge"]) and rig.verifier.session_count() == 0
    headers, body = console.signer.session_request(reply["challenge"])
    status, reply, _ = rig.call("POST", protocol.PATH_SESSION, headers, body)
    assert status == 200 and re.fullmatch(r"[0-9a-f]{32}", reply["session"])
    assert (reply["controller"], reply["name"], reply["state"]) == (True, "left", "IDLE")
    assert reply["enable_motion"] is True and reply["config"] == {"mode": "playback"}
    assert reply["heartbeat_age"] == 0.0 and reply["child"]["alive"] is False
    assert any(line == "session from 192.0.2.7: controller" for line in rig.lines)
    # the same request again is a recorded one
    status, reply, _ = rig.call("POST", protocol.PATH_SESSION, headers, body)
    assert (status, reply["error"]) == (409, "replay")


def test_request_without_the_key_is_refused_and_does_nothing():
    rig = ApiRig()
    console = ApiConsole(rig)
    stranger = ApiConsole(rig, open_session=False, key=bytes(range(2, 34)))
    stranger.signer.adopt({"session": console.signer.session})
    for path, message in (
        (protocol.PATH_CHECK, None),
        (protocol.PATH_PREPARE, {"confirmed": True}),
        (protocol.PATH_HEARTBEAT, None),
        (protocol.PATH_STOP, None),
    ):
        status, reply = stranger.post(path, message)
        assert (status, reply["error"]) == (401, "bad_mac") and "status" not in reply
        status, reply, _ = rig.call("POST", path, {}, b"")
        assert (status, reply["error"]) == (401, "bad_mac")
    assert stranger.status()[0] == 401 and stranger.stop_without_session()[0] == 401
    headers, body = stranger.signer.session_request()
    assert rig.call("POST", protocol.PATH_SESSION, headers, body)[0] == 401
    assert rig.children == [] and rig.supervisor.status()["state"] == "IDLE"


def test_request_of_an_unknown_session_and_a_repeated_request_are_refused():
    rig = ApiRig()
    console = ApiConsole(rig)
    restarted = ApiConsole(rig, open_session=False)
    restarted.signer.adopt({"session": "0123456789abcdef0123456789abcdef"})
    status, reply = restarted.post(protocol.PATH_PREPARE, {"confirmed": True})
    assert (status, reply["error"]) == (409, "unknown_session")
    headers, body = console.signed(protocol.PATH_PREPARE, {"confirmed": True})
    assert rig.call("POST", protocol.PATH_PREPARE, headers, body)[0] == 200
    status, reply, _ = rig.call("POST", protocol.PATH_PREPARE, headers, body)
    assert (status, reply["error"]) == (409, "replay") and len(rig.children) == 1


def test_command_answers_with_the_status_and_a_refusal_with_its_reason():
    rig = ApiRig()
    console = ApiConsole(rig)
    status, reply = console.post(protocol.PATH_PREPARE, {"confirmed": True})
    assert status == 200 and (reply["state"], reply["controller"], reply["child"]["pid"]) == ("PREPARING", True, 6000)
    status, reply = console.post(protocol.PATH_ARM, {"show_id": "show-1"})
    assert status == 409 and reply["error"] == "wrong_state" and "PREPARING" in reply["message"]
    assert reply["status"]["state"] == "PREPARING" and reply["status"]["controller"] is True
    status, reply = console.post(protocol.PATH_CHECK)
    assert (status, reply["error"]) == (409, "wrong_state")
    status, reply = console.post(protocol.PATH_GO, {"show_id": "show-1", "time": rig.clock.time + 10.0})
    assert (status, reply["error"]) == (409, "wrong_state")
    assert console.post(protocol.PATH_DISARM)[0] == 200
    assert console.post(protocol.PATH_CANCEL)[0] == 409


@pytest.mark.parametrize("message", [None, {}, {"confirmed": False}, {"confirmed": "true"}, {"confirmed": 1}])
def test_prepare_without_the_confirmation_is_refused(message):
    rig = ApiRig()
    status, reply = ApiConsole(rig).post(protocol.PATH_PREPARE, message)
    assert (status, reply["error"]) == (400, "not_confirmed") and rig.children == []


def test_malformed_commands_are_refused():
    rig = ApiRig()
    console = ApiConsole(rig)
    rig.to_ready(console)
    for message in (None, {}, {"show_id": ""}, {"show_id": 7}):
        status, reply = console.post(protocol.PATH_ARM, message)
        assert (status, reply["error"]) == (400, "malformed")
    assert console.post(protocol.PATH_ARM, {"show_id": "show-1"})[0] == 200
    status, reply = console.post(protocol.PATH_GO, {"show_id": "show-1", "time": "soon"})
    assert (status, reply["error"]) == (400, "malformed") and reply["status"]["state"] == "READY"
    # a body that is no JSON object is the server's to refuse (400) before any command runs
    body = b"[1, 2]"
    with pytest.raises(HttpError) as refused:
        rig.call("POST", protocol.PATH_DISARM, console.signer.headers("POST", protocol.PATH_DISARM, body), body)
    assert refused.value.status == 400 and rig.supervisor.status()["state"] == "READY"
    # where a challenge belongs, such a body carries none
    status, reply, _ = rig.call(
        "POST", protocol.PATH_ARM, console.signer.headers("POST", protocol.PATH_ARM, body), body
    )
    assert (status, reply["error"]) == (409, "stale") and rig.supervisor.status()["state"] == "READY"


def test_show_through_the_api():
    rig = ApiRig()
    console = ApiConsole(rig)
    rig.to_ready(console)
    status, reply = console.status()
    assert reply["question"] == {"kind": "start", "text": START_QUESTION}
    assert rig.child.sent == [{"answer": True, "id": 1}]
    assert console.post(protocol.PATH_ARM, {"show_id": "show-1"})[1]["state"] == "ARMED"
    start_time = rig.clock.time + 10.0
    status, reply = console.post(protocol.PATH_GO, {"show_id": "show-1", "time": start_time, "info": {"offset": 0.5}})
    assert status == 200 and (reply["state"], reply["start_time"]) == ("COUNTDOWN", start_time)
    assert rig.child.sent[-1]["go"] == {
        "time": start_time,
        "info": {"offset": 0.5, "show_id": "show-1", "agent": "left"},
    }
    # the second GO of the same arm
    status, reply = console.post(protocol.PATH_GO, {"show_id": "show-1", "time": start_time})
    assert (status, reply["error"]) == (409, "wrong_state")
    assert rig.wait(10.0, heartbeat=console) == "DANCING"
    rig.child.end(0, outcome="completed", reason="")
    assert rig.wait(0.125, heartbeat=console) == "DONE"
    assert console.status()[1]["last_result"]["outcome"] == "completed"


@pytest.mark.parametrize("lead, status_code", [(2.0, 409), (25.0, 409), (5.0, 200)])
def test_go_outside_the_window_is_refused_with_409(lead, status_code):
    rig = ApiRig()
    console = ApiConsole(rig)
    rig.to_ready(console)
    console.post(protocol.PATH_ARM, {"show_id": "show-1"})
    status, reply = console.post(protocol.PATH_GO, {"show_id": "show-1", "time": rig.clock.time + lead})
    assert status == status_code
    if status_code == 409:
        assert reply["error"] == "go_window" and reply["status"]["state"] == "READY"


def test_second_console_is_a_viewer_that_can_watch_and_stop_only():
    rig = ApiRig()
    controller = ApiConsole(rig)
    rig.to_ready(controller)
    viewer = ApiConsole(rig)
    assert (controller.controller, viewer.controller) == (True, False)
    status, reply = viewer.status()
    assert status == 200 and (reply["state"], reply["controller"]) == ("READY", False)
    assert viewer.post(protocol.PATH_HEARTBEAT)[1]["controller"] is False
    for path, message in (
        (protocol.PATH_ARM, {"show_id": "show-1"}),
        (protocol.PATH_GO, {"show_id": "show-1", "time": rig.clock.time + 10.0}),
        (protocol.PATH_CANCEL, None),
        (protocol.PATH_DISARM, None),
        (protocol.PATH_CHECK, None),
        (protocol.PATH_PREPARE, {"confirmed": True}),
    ):
        status, reply = viewer.post(path, message)
        assert (status, reply["error"]) == (403, "not_controller"), path
    assert rig.supervisor.status()["state"] == "READY" and len(rig.child.sent) == 1 and rig.child.signals == []
    # the controller still controls
    assert controller.post(protocol.PATH_ARM, {"show_id": "show-1"})[0] == 200
    # and the viewer can stop the robot
    status, reply = viewer.post(protocol.PATH_STOP)
    assert status == 200 and reply["child"]["stop_cause"] == "operator_stop" and reply["controller"] is False
    assert rig.child.signals == ["SIGTERM"]
    assert any(line == "stop from a viewer at 192.0.2.7" for line in rig.lines)


def test_stop_needs_no_session_and_is_taken_in_every_state():
    rig = ApiRig()
    # no dance process: nothing to stop, and that is no error
    status, reply = ApiConsole(rig, open_session=False).stop_without_session()
    assert status == 200 and reply["state"] == "IDLE" and reply["controller"] is False
    controller = ApiConsole(rig)
    rig.to_ready(controller)
    console = ApiConsole(rig, open_session=False)
    headers, body = console.signer.stop_request()
    status, reply, _ = rig.call("POST", protocol.PATH_STOP, headers, body)
    assert status == 200 and rig.child.signals == ["SIGTERM"]
    assert any(line == "stop from a console without a session at 192.0.2.7" for line in rig.lines)
    # the recorded stop, sent again
    status, reply, _ = rig.call("POST", protocol.PATH_STOP, headers, body)
    assert (status, reply["error"]) == (409, "replay")


def test_new_console_takes_control_of_a_free_agent_and_of_one_whose_controller_is_silent():
    rig = ApiRig(link_loss_timeout=60.0)
    first = ApiConsole(rig)
    second = ApiConsole(rig)
    # nothing runs: the newest console controls, the first one watches
    assert second.controller is True and first.status()[1]["controller"] is False
    assert first.post(protocol.PATH_CHECK)[0] == 403
    rig.to_ready(second)
    rig.wait(protocol.CONTROLLER_TIMEOUT - 1.0, heartbeat=second)
    assert ApiConsole(rig).controller is False
    # the controller falls silent for longer than the timeout
    rig.wait(protocol.CONTROLLER_TIMEOUT + 0.125)
    third = ApiConsole(rig)
    assert third.controller is True and second.status()[1]["controller"] is False
    assert third.post(protocol.PATH_ARM, {"show_id": "show-2"})[0] == 200
    assert second.post(protocol.PATH_DISARM)[0] == 403


def test_heartbeats_are_the_link_and_only_the_controllers_count():
    rig = ApiRig()
    controller = ApiConsole(rig)
    rig.to_ready(controller)
    viewer = ApiConsole(rig)
    controller.post(protocol.PATH_HEARTBEAT)
    assert controller.post(protocol.PATH_ARM, {"show_id": "show-1"})[0] == 200
    assert rig.wait(5.0, heartbeat=controller) == "ARMED"
    assert controller.status()[1]["heartbeat_age"] == 0.0
    # the viewer's heartbeats and the controller's other requests do not keep the arm
    assert viewer.post(protocol.PATH_HEARTBEAT)[1]["error"] == "stale"  # it heard nothing for 5 s: a new challenge
    for _ in range(8):
        rig.clock.time += 0.125
        assert viewer.post(protocol.PATH_HEARTBEAT)[0] == 200
        assert controller.status()[0] == 200
        rig.supervisor.step()
    assert rig.supervisor.status()["state"] == "ARMED"
    rig.clock.time += 0.125
    status, reply = controller.status()
    assert reply["heartbeat_age"] == pytest.approx(1.125)
    rig.supervisor.step()
    assert rig.supervisor.status()["state"] == "READY"


@pytest.mark.parametrize("nested", [True, False])
def test_heartbeat_repeats_the_go_for_a_robot_that_missed_it(nested):
    rig = ApiRig()
    console = ApiConsole(rig)
    rig.to_ready(console)
    start_time = rig.clock.time + 8.0
    go = {"show_id": "show-1", "time": start_time, "info": {"offset": 0.25}}
    message = {"go": go} if nested else go
    # not armed: a repeated GO starts nothing
    assert console.post(protocol.PATH_HEARTBEAT, message)[1]["state"] == "READY"
    assert console.post(protocol.PATH_ARM, {"show_id": "show-1"})[0] == 200
    other = {"go": {**go, "show_id": "show-9"}}
    assert console.post(protocol.PATH_HEARTBEAT, other)[1]["state"] == "ARMED"
    status, reply = console.post(protocol.PATH_HEARTBEAT, message)
    assert status == 200 and (reply["state"], reply["start_time"]) == ("COUNTDOWN", start_time)
    assert rig.child.sent[-1]["go"]["info"] == {"offset": 0.25, "show_id": "show-1", "agent": "left"}
    for _ in range(3):
        assert console.post(protocol.PATH_HEARTBEAT, message)[1]["state"] == "COUNTDOWN"
    assert sum("go" in sent for sent in rig.child.sent) == 1


def stop_with_mark(console: "ApiConsole", mark: protocol.StopMark, *, in_session: bool):
    """A stop as a console sends it, on a new connection or in its session, with its stop count."""
    if in_session:
        return console.post(protocol.PATH_STOP, {**mark.fields(), protocol.FIELD_NONCE: protocol.new_nonce()})
    headers, body = console.signer.stop_request(mark.fields())
    return console.call("POST", protocol.PATH_STOP, headers, body)


@pytest.mark.parametrize("in_session", [False, True])
@pytest.mark.parametrize("path", [protocol.PATH_CHECK, protocol.PATH_PREPARE])
def test_command_that_its_console_made_before_a_stop_is_not_carried_out_after_it(path, in_session):
    """The console pressed Prepare, then STOP ALL; the link delivered the stop first. The agent answered the stop
    (nothing ran), and the Prepare that arrives after it, with a challenge that is still good, starts nothing."""
    rig = ApiRig()
    console = ApiConsole(rig)
    made_before = protocol.StopMark(CONSOLE_ID, 0)
    message = {"confirmed": True, **made_before.fields()}
    headers, body = console.signed(path, message)
    # the stop overtakes it
    status, reply = stop_with_mark(console, protocol.StopMark(CONSOLE_ID, 1), in_session=in_session)
    assert status == 200 and reply["state"] == "IDLE"
    status, reply = console.call("POST", path, headers, body)
    # a stop in the session has raised the session's counter past the command's, which is refused for that
    # already; a stop on a new connection has no counter, and the stop mark is what tells
    assert (status, reply["error"]) == (409, "replay" if in_session else "stopped")
    assert rig.children == []
    # and it is not carried out when it is sent again as it was made
    status, reply = console.post(path, message)
    assert (status, reply["error"]) == (409, "stopped") and rig.children == []
    assert "asked for a stop after" in reply["message"] and reply["status"]["state"] == "IDLE"
    # a command made after the stop is the operator's new word
    status, reply = console.post(path, {"confirmed": True, **protocol.StopMark(CONSOLE_ID, 1).fields()})
    assert status == 200 and len(rig.children) == 1


def test_stop_of_one_console_holds_back_no_command_of_another():
    rig = ApiRig()
    viewer, controller = ApiConsole(rig), ApiConsole(rig)
    assert stop_with_mark(viewer, protocol.StopMark("f" * 32, 9), in_session=True)[0] == 200
    status, _ = controller.post(protocol.PATH_CHECK, protocol.StopMark(CONSOLE_ID, 0).fields())
    assert status == 200 and len(rig.children) == 1


def test_repeated_go_is_as_old_as_the_go_it_repeats():
    """A heartbeat repeats the GO as it was made. One made before a stop is not taken from a heartbeat either."""
    rig = ApiRig()
    console = ApiConsole(rig)
    assert stop_with_mark(console, protocol.StopMark(CONSOLE_ID, 1), in_session=False)[0] == 200
    now = protocol.StopMark(CONSOLE_ID, 1).fields()
    rig.to_ready(console)
    assert console.post(protocol.PATH_ARM, {"show_id": "show-1", **now})[0] == 200
    go = {"show_id": "show-1", "time": rig.clock.time + 8.0}
    old = {"go": {**go, **protocol.StopMark(CONSOLE_ID, 0).fields()}}
    assert console.post(protocol.PATH_HEARTBEAT, old)[1]["state"] == "ARMED"
    assert all("go" not in sent for sent in rig.child.sent)
    assert console.post(protocol.PATH_HEARTBEAT, {"go": {**go, **now}})[1]["state"] == "COUNTDOWN"


def test_viewer_cannot_start_a_robot_through_its_heartbeat():
    rig = ApiRig()
    controller = ApiConsole(rig)
    rig.to_ready(controller)
    viewer = ApiConsole(rig)
    controller.post(protocol.PATH_ARM, {"show_id": "show-1"})
    go = {"go": {"show_id": "show-1", "time": rig.clock.time + 8.0}}
    assert viewer.post(protocol.PATH_HEARTBEAT, go)[1]["state"] == "ARMED"
    assert all("go" not in sent for sent in rig.child.sent)


# -- the API: the agent signs what it answers


VERSION_ONLY = {"X-Show-Protocol": "1"}
"""The protocol headers of an answer the agent does not sign."""


class ServedApi:
    """The API of an :class:`ApiRig` behind a real server on the loopback, and a client that records, for every
    answer, what the console's check was shown and what it said."""

    def __init__(self):
        self.rig = ApiRig()
        self.server = show_http.JsonHttpServer("127.0.0.1", 0)
        self.rig.api.install(self.server)
        self.server.start()
        self.signer = RequestSigner(KEY, agent="left")
        self.seen: list[tuple[str, int, dict, bool]] = []
        self.client = JsonHttpClient("127.0.0.1", self.server.port, timeout=10.0, answer_check=self._check)

    def _check(self, method, path, headers, status, answer_headers, answer) -> bool:
        signature = {name: value for name, value in answer_headers.items() if name.startswith("X-Show-")}
        accepted = self.signer.check_answer(method, path, headers, status, answer_headers, answer)
        self.seen.append((path, status, signature, accepted))
        return accepted

    def ask(self, method: str, path: str, message: dict | None = None, headers: dict | None = None):
        """One request, signed for the session unless ``headers`` are given; returns the last record."""
        body = protocol.encode_body(message) if message is not None else b""
        headers = self.signer.headers(method, path, body) if headers is None else headers
        try:
            self.client.request(method, path, body if method == "POST" else None, headers)
        except show_http.UnverifiedAnswerError as error:
            assert not self.seen[-1][3] and error.status == self.seen[-1][1]
        return self.seen[-1]

    def open_session(self) -> str:
        """The session of a console as it gets it: a refusal that brings the challenge, then the session."""
        challenge = None
        for _ in range(2):
            headers, body = self.signer.session_request(challenge)
            status, reply = self.client.post(protocol.PATH_SESSION, body, headers)
            challenge = reply.get("challenge")
        assert status == 200, reply
        self.signer.adopt(reply)
        return challenge

    def close(self) -> None:
        self.client.close()
        self.server.shutdown()


@pytest.fixture()
def served_api():
    served = ServedApi()
    yield served
    served.close()


def test_agent_signs_every_answer_to_a_request_whose_mac_was_right(served_api):
    """What the handler made of the request does not matter: carried out, refused as stale, as a replay, as
    malformed, unknown to the server. The console can tell each from an answer somebody made up."""
    challenge = served_api.open_session()
    one = {"X-Show-Answer-Mac", "X-Show-Protocol"}
    assert [(status, set(signature), accepted) for _, status, signature, accepted in served_api.seen] == [
        (409, one, True),  # the refusal that brought the first challenge
        (200, one, True),
    ]
    _, status, signature, accepted = served_api.ask("GET", "/status")
    assert (status, set(signature), accepted) == (200, one, True)
    heartbeat = served_api.signer.headers("POST", "/heartbeat", protocol.encode_body({"challenge": challenge}))
    for method, path, message, headers, expected, signed in (
        ("POST", "/heartbeat", {"challenge": challenge}, heartbeat, 200, one),
        ("POST", "/heartbeat", {"challenge": challenge}, heartbeat, 409, one),  # a replay
        ("POST", "/heartbeat", {}, None, 409, one),  # stale
        ("POST", "/arm", {"show_id": 5, "challenge": challenge}, None, 400, one),
        ("POST", "/arm", {"show_id": "s", "challenge": challenge}, None, 409, one),  # not ready
        ("POST", "/stop", None, None, 200, one),
        ("POST", "/disarm", None, None, 200, one),
        ("GET", "/events", None, None, 404, one),
        ("GET", "/heartbeat", None, None, 405, one),
    ):
        path_, status, signature, accepted = served_api.ask(method, path, message, headers)
        assert (status, set(signature), accepted) == (expected, signed, True), (method, path, served_api.seen[-1])
    assert len({signature["X-Show-Answer-Mac"] for _, _, signature, _ in served_api.seen}) == 12


def test_agent_signs_nothing_for_a_request_it_could_not_check(served_api):
    """401 says "I do not know who asks": signed, it would be an answer anybody can order. The console takes it
    as a failure and nothing else from it."""
    challenge = served_api.open_session()
    body = protocol.encode_body({"challenge": challenge})
    good = served_api.signer.headers("POST", "/heartbeat", body)
    other_robot = RequestSigner(KEY, agent="right")
    other_robot.adopt({"session": served_api.signer.session})
    for headers in (
        {},
        {**good, "X-Show-Mac": "0" * 64},
        {**good, "X-Show-Counter": "999"},
        other_robot.headers("POST", "/heartbeat", body),
    ):
        _, status, signature, accepted = served_api.ask("POST", "/heartbeat", {"challenge": challenge}, headers)
        if "X-Show-Mac" in headers:
            assert (status, signature, accepted) == (401, VERSION_ONLY, False)
        else:
            # nothing to tie an answer to; never sent so
            assert (status, signature, accepted) == (401, VERSION_ONLY, True)
    stop_headers, stop_body = other_robot.stop_request()
    assert served_api.ask("POST", "/stop", json.loads(stop_body), stop_headers)[1:] == (401, VERSION_ONLY, False)


def test_agent_signs_its_status_for_the_question_and_a_console_takes_no_other(served_api):
    """A status question is a request of the session: one MAC ties the status to it, and neither a nonce in the
    question nor a second MAC in the answer is part of the protocol. A status that was recorded, or made up, is
    no answer to the question a console asks now."""
    served_api.open_session()
    _, status, signature, accepted = served_api.ask("GET", "/status")
    assert status == 200 and accepted and set(signature) == {"X-Show-Answer-Mac", "X-Show-Protocol"}
    recorded = dict(signature)
    record = served_api.rig.call
    headers = served_api.signer.headers("GET", "/status")
    status, reply, _ = record("GET", "/status", headers)
    answer = show_http.encode_json(reply)
    signed = served_api.rig.api.answer_headers(
        show_http.Request(method="GET", target="/status", path="/status", headers=headers), status, answer
    )
    check = served_api.signer.check_answer
    assert check("GET", "/status", headers, 200, signed, answer)
    assert not check("GET", "/status", headers, 200, recorded, answer)
    assert not check("GET", "/status", headers, 200, VERSION_ONLY, answer)
    assert not check("GET", "/status", headers, 200, signed, answer.replace(b'"IDLE"', b'"DONE"'))


def test_clock_exchange_keeps_its_own_signature_and_gets_no_answer_mac(served_api):
    nonce, target = served_api.signer.time_request()
    status, reply, answer_headers = served_api.client.exchange("GET", target, None, protocol.unsigned_headers())
    assert status == 200 and served_api.seen[-1] == (target, 200, VERSION_ONLY, True)
    # the version the answer states in its header is the one its readings are signed with
    assert served_api.signer.check_time_reply(nonce, reply, answer_headers)
    assert reply["mac"] == protocol.time_mac(KEY, "left", nonce, reply["t_receive"], reply["t_send"], version=1)


# -- the API: the robot's name in the signature, and the challenge that makes a request a recent one


def recorded_console(rig: ApiRig, console: ApiConsole, agent: str) -> ApiConsole:
    """A console that signs for the robot ``agent`` in the session of ``console``, with counters above that
    session's and the challenge it holds: whatever this one is refused, it is refused for the name alone."""
    other = ApiConsole(rig, open_session=False, agent=agent)
    other.signer.adopt({"session": console.signer.session})
    for _ in range(100):
        other.signer.headers("GET", protocol.PATH_STATUS)
    other.challenges.remember({"challenge": console.challenges.challenge})
    return other


def test_request_signed_for_another_robot_is_refused_and_does_nothing():
    """protocol/RT-2, RT-4: every robot of a show holds the same key, so a request for the robot "right" (sent to the
    wrong address, or recorded on its way and sent here) was a valid request at "left": a session, a Prepare, a
    stop. The name in the signed text makes it a wrong MAC."""
    rig = ApiRig()
    console = ApiConsole(rig)
    rig.to_ready(console)
    sent = list(rig.child.sent)
    other = recorded_console(rig, console, "right")
    go = {"show_id": "show-1", "time": rig.clock.time + 10.0}
    for path, message in (
        (protocol.PATH_CHECK, None),
        (protocol.PATH_PREPARE, {"confirmed": True}),
        (protocol.PATH_ARM, {"show_id": "show-1"}),
        (protocol.PATH_GO, go),
        (protocol.PATH_HEARTBEAT, {"go": go}),
        (protocol.PATH_DISARM, None),
        (protocol.PATH_CANCEL, None),
        (protocol.PATH_STOP, None),
    ):
        status, reply = other.post(path, message)
        assert (status, reply["error"]) == (401, "bad_mac") and "status" not in reply, path
    assert other.status()[0] == 401 and other.stop_without_session()[0] == 401
    headers, body = other.signer.session_request(console.challenges.challenge)
    status, reply, _ = rig.call("POST", protocol.PATH_SESSION, headers, body)
    assert (status, reply["error"]) == (401, "bad_mac") and "this agent's name" in reply["message"]
    assert rig.supervisor.status()["state"] == "READY" and rig.child.signals == [] and rig.child.sent == sent
    assert rig.verifier.session_count() == 1 and len(rig.children) == 1
    # the same requests signed for this robot's name are followed: the name is all that was wrong
    twin = recorded_console(rig, console, "left")
    assert twin.post(protocol.PATH_ARM, {"show_id": "show-1"})[0] == 200
    assert twin.stop_without_session()[0] == 200 and rig.child.signals == ["SIGTERM"]


def test_requests_that_start_something_are_those_that_must_be_fresh():
    assert protocol.CHALLENGE_PATHS == FRESH_PATHS
    stops = (protocol.PATH_STOP, protocol.PATH_DISARM, protocol.PATH_CANCEL, protocol.PATH_HEARTBEAT)
    assert not set(stops) & set(protocol.CHALLENGE_PATHS)


def test_every_answer_carries_the_newest_challenge_at_its_top_level():
    rig = ApiRig()
    console = ApiConsole(rig, open_session=False)

    def challenge_of(answer) -> str:
        status, reply = answer
        assert re.fullmatch(r"[0-9a-f]{32}", reply["challenge"]), reply
        # once, where a console looks for it: not also inside the status of a refusal
        assert "challenge" not in reply.get("status", {})
        return reply["challenge"]

    first = challenge_of(console.session_request())
    status, reply = console.open_session()
    assert status == 200 and challenge_of((status, reply)) == first
    go = {"show_id": "show-1", "time": rig.clock.time + 10.0}
    answers = {
        "status": console.status(),
        "heartbeat": console.post(protocol.PATH_HEARTBEAT),
        "check": console.post(protocol.PATH_CHECK),
        "prepare": console.post(protocol.PATH_PREPARE, {"confirmed": True}),
        "prepare without the confirmation": console.post(protocol.PATH_PREPARE, {}),
        "arm": console.post(protocol.PATH_ARM, {"show_id": "show-1"}),
        "go": console.post(protocol.PATH_GO, go),
        "disarm": console.post(protocol.PATH_DISARM),
        "cancel": console.post(protocol.PATH_CANCEL),
        "stop": console.post(protocol.PATH_STOP),
        "stop without a session": console.stop_without_session(),
    }
    assert {name: answer[0] for name, answer in answers.items()} == {
        "status": 200,
        "heartbeat": 200,
        "check": 200,
        "prepare": 409,
        "prepare without the confirmation": 400,
        "arm": 409,
        "go": 409,
        "disarm": 200,
        "cancel": 409,
        "stop": 200,
        "stop without a session": 200,
    }
    assert {challenge_of(answer) for answer in answers.values()} == {first}
    # a new one when an answer is built and the newest is older than the period
    rig.clock.time += protocol.CHALLENGE_PERIOD
    assert challenge_of(console.status()) == first
    rig.clock.time += 0.125
    second = challenge_of(console.post(protocol.PATH_HEARTBEAT))
    assert second != first and challenge_of(console.status()) == second
    # what a refusal of the signature says is no answer of this kind: somebody without the key is told nothing
    status, reply, _ = rig.call("POST", protocol.PATH_HEARTBEAT, {}, b"")
    assert status == 401 and "challenge" not in reply


def held_back_request(path: str) -> tuple[ApiRig, tuple[dict, bytes]]:
    """A rig in the state in which ``path`` would be followed, and that request, signed now with the challenge of
    the agent's last answer."""
    rig = ApiRig()
    if path == protocol.PATH_SESSION:
        console = ApiConsole(rig, open_session=False)
        console.session_request()
        return rig, console.signer.session_request(console.challenges.challenge)
    console = ApiConsole(rig)
    if path in (protocol.PATH_ARM, protocol.PATH_GO):
        rig.to_ready(console)
    if path == protocol.PATH_GO:
        assert console.post(protocol.PATH_ARM, {"show_id": "show-1"})[0] == 200
    message = {
        protocol.PATH_CHECK: None,
        protocol.PATH_PREPARE: {"confirmed": True},
        protocol.PATH_ARM: {"show_id": "show-1"},
        protocol.PATH_GO: {"show_id": "show-1", "time": rig.clock.time + 10.0},
    }[path]
    return rig, console.signed(path, message)


def what_a_request_can_change(rig: ApiRig) -> tuple:
    """The agent's state and everything a followed request leaves behind, the lines of the log included (an arm
    that is taken back at once for the silence of the time the request was held still wrote its lines)."""
    status = rig.supervisor.status()
    sent = [list(child.sent) for child in rig.children]
    sessions = rig.verifier.session_count()
    return status["state"], status["show_id"], status["start_time"], len(rig.children), sent, sessions, len(rig.lines)


@pytest.mark.parametrize("path", FRESH_PATHS)
@pytest.mark.parametrize("held, followed", [(0.0, True), (2.0, True), (2.125, False), (20.0, False), (92.0, False)])
def test_start_command_that_was_held_back_on_the_way_is_refused_when_it_is_let_go(path, held, followed):
    """protocol/RT-1: a device on the way that held a signed Prepare back (with everything the console sent after
    it) could let it go whenever it liked, e.g. 92 s later, after the operator had walked up to the robot, and the
    agent followed it. A request now proves that it was signed after a challenge the agent issued at most 2 s
    ago."""
    rig, (headers, body) = held_back_request(path)
    before = what_a_request_can_change(rig)
    old_challenge = json.loads(body)["challenge"]
    rig.clock.time += held
    status, reply, _ = rig.call("POST", path, headers, body)
    if followed:
        assert status == 200, reply
        assert what_a_request_can_change(rig) != before
    else:
        assert (status, reply["error"]) == (409, "stale"), reply
        assert what_a_request_can_change(rig) == before
        # the refusal brings the challenge to sign the next request with
        assert re.fullmatch(r"[0-9a-f]{32}", reply["challenge"]) and reply["challenge"] != old_challenge
        assert "status" not in reply


@pytest.mark.parametrize("path", FRESH_PATHS)
@pytest.mark.parametrize("challenge", [None, "0123456789abcdef0123456789abcdef", "", 7, ["x"]])
def test_start_command_without_a_challenge_of_this_agent_is_refused(path, challenge):
    rig, (headers, body) = held_back_request(path)
    before = what_a_request_can_change(rig)
    message = json.loads(body)
    del message["challenge"]
    if challenge is not None:
        message["challenge"] = challenge
    body = protocol.encode_body(message)
    if path == protocol.PATH_SESSION:
        headers = {**headers, protocol.HEADER_MAC: protocol.sign(KEY, "POST", path, "left", "-", 0, body)}
    else:
        counter = int(headers[protocol.HEADER_COUNTER]) + 1
        session = headers[protocol.HEADER_SESSION]
        mac = protocol.sign(KEY, "POST", path, "left", session, counter, body)
        headers = {**headers, protocol.HEADER_COUNTER: str(counter), protocol.HEADER_MAC: mac}
    status, reply, _ = rig.call("POST", path, headers, body)
    assert (status, reply["error"]) == (409, "stale") and re.fullmatch(r"[0-9a-f]{32}", reply["challenge"])
    assert what_a_request_can_change(rig) == before


def test_console_signs_a_refused_command_again_with_the_challenge_of_the_refusal():
    rig = ApiRig()
    console = ApiConsole(rig)
    headers, body = console.signed(protocol.PATH_PREPARE, {"confirmed": True})
    rig.clock.time += 5.0
    status, reply = console.call("POST", protocol.PATH_PREPARE, headers, body)
    assert (status, reply["error"]) == (409, "stale") and rig.children == []
    # the stale request used its counter up: the same bytes are a recorded request now, not a second chance
    status, again, _ = rig.call("POST", protocol.PATH_PREPARE, headers, body)
    assert (status, again["error"]) == (409, "replay") and rig.children == []
    assert console.challenges.challenge == reply["challenge"] and console.challenges.is_fresh()
    status, reply = console.post(protocol.PATH_PREPARE, {"confirmed": True})
    assert status == 200 and reply["state"] == "PREPARING" and len(rig.children) == 1


def test_what_stops_or_calls_off_needs_no_challenge_however_late_it_arrives():
    """Nothing new stands in the way of a stop: a stop, a disarm and a cancel are followed without a challenge
    and whenever they arrive."""
    rig = ApiRig()
    console = ApiConsole(rig)
    rig.to_ready(console)
    assert console.post(protocol.PATH_ARM, {"show_id": "show-1"})[0] == 200
    paths = (protocol.PATH_DISARM, protocol.PATH_CANCEL, protocol.PATH_STOP)
    signed = [(path, console.signed(path, None, fresh=False)) for path in paths]
    without_session = console.signer.stop_request()
    assert all(b"challenge" not in body for _, (_, body) in signed) and b"challenge" not in without_session[1]
    rig.clock.time += 92.0
    states = []
    for path, (headers, body) in signed:
        status, reply, _ = rig.call("POST", path, headers, body)
        assert status == 200, (path, reply)
        states.append((reply["state"], reply["child"]["cancelling"], reply["child"]["stop_cause"]))
    assert states == [
        ("READY", False, None),
        ("READY", True, None),
        ("READY", True, "operator_stop"),
    ]
    assert rig.child.signals == ["SIGTERM"]
    status, reply, _ = rig.call("POST", protocol.PATH_STOP, *without_session)
    assert status == 200 and reply["child"]["stop_cause"] == "operator_stop"
    # a challenge somebody put into such a body is not looked at
    old = {"challenge": "0123456789abcdef0123456789abcdef"}
    for path in paths:
        assert console.post(path, old)[0] in (200, 409) and console.post(path, old)[1].get("error") != "stale"


def test_go_that_a_heartbeat_repeats_is_taken_only_from_a_heartbeat_with_a_current_challenge():
    """A heartbeat the agent answers as stale delivers nothing, its GO included: the start of a dance needs a
    console that signed within the last 2 s, by whichever request the GO arrives."""
    rig = ApiRig()
    console = ApiConsole(rig)
    rig.to_ready(console)
    assert console.post(protocol.PATH_ARM, {"show_id": "show-1"})[0] == 200
    assert rig.wait(5.0, heartbeat=console) == "ARMED"
    go = {"go": {"show_id": "show-1", "time": rig.clock.time + 8.0}}
    for message in (go, {**go, "challenge": "0123456789abcdef0123456789abcdef"}):
        headers, body = console.signed(protocol.PATH_HEARTBEAT, message, fresh=False)
        status, reply, _ = rig.call("POST", protocol.PATH_HEARTBEAT, headers, body)
        assert (status, reply["error"]) == (409, "stale") and len(reply["challenge"]) == 32
    assert rig.supervisor.status()["state"] == "ARMED" and all("go" not in sent for sent in rig.child.sent)
    status, reply = console.post(protocol.PATH_HEARTBEAT, go)
    assert status == 200 and reply["state"] == "COUNTDOWN"


def test_refusal_of_a_stale_heartbeat_carries_the_status_and_the_next_challenge():
    """The refusal is the agent's answer to a console whose heartbeats arrive: it says what the answer to a
    heartbeat says, to the controller and to a viewer alike. The heartbeat itself still did not count."""
    rig = ApiRig()
    console = ApiConsole(rig)
    rig.to_ready(console)
    assert console.post(protocol.PATH_ARM, {"show_id": "show-1"})[0] == 200
    viewer = ApiConsole(rig)
    assert rig.wait(2.5, heartbeat=console) == "ARMED"
    rig.clock.time += 0.5
    for sender, controller in ((console, True), (viewer, False)):
        # signed with nothing, or with a challenge that ran out: the refusal is the same
        headers, body = sender.signed(protocol.PATH_HEARTBEAT, {"show_id": "show-1"}, fresh=False)
        status, reply, _ = rig.call("POST", protocol.PATH_HEARTBEAT, headers, body)
        assert status == 409 and set(reply) == {"error", "message", "challenge", "status"}
        assert reply["error"] == "stale" and reply["challenge"] == rig.verifier.challenge()
        assert protocol.stale_heartbeat_status(reply) == reply["status"]
        assert reply["status"]["state"] == "ARMED" and reply["status"]["controller"] is controller
        assert reply["status"]["show_id"] == "show-1" and reply["status"]["name"] == "left"
        # it was no sign of life: the age is that of the last heartbeat that counted
        assert reply["status"]["heartbeat_age"] == 0.5
        assert "challenge" not in reply["status"]
    # a status and a command that are refused as stale stay what they were: only a heartbeat stands for a status
    headers, body = console.signed(protocol.PATH_DISARM, None)
    assert rig.call("POST", protocol.PATH_DISARM, headers, body)[0] == 200
    headers, body = console.signed(protocol.PATH_ARM, {"show_id": "show-2"}, fresh=False)
    status, reply, _ = rig.call("POST", protocol.PATH_ARM, headers, body)
    assert status == 409 and set(reply) == {"error", "message", "challenge"}


def test_heartbeat_nobody_can_be_named_for_is_refused_without_a_status():
    """What a sender learns from a refusal depends on who it is: without the key, or without a session, there is
    nobody the agent could tell its state."""
    rig = ApiRig()
    console = ApiConsole(rig)
    headers, body = console.signed(protocol.PATH_HEARTBEAT, {}, fresh=False)
    stranger = RequestSigner(bytes(32), agent="left")
    stranger.adopt({"session": console.signer.session})
    for wrong in (stranger.headers("POST", protocol.PATH_HEARTBEAT, body), {**headers, "X-Show-Session": "ab" * 16}):
        status, reply, _ = rig.call("POST", protocol.PATH_HEARTBEAT, wrong, body)
        assert status in (401, 409) and set(reply) == {"error", "message"}


def test_agent_refuses_a_console_of_another_protocol_version_and_follows_its_stop():
    """A console that speaks another version reads the agent's answers by other rules than they were written
    by. The agent carries out nothing for it, tells it both versions in a signed refusal, and follows its stop:
    a stop means the same in every version. Such a console signs with the version it states."""
    rig = ApiRig()
    console = ApiConsole(rig)
    rig.to_ready(console)

    def of_version(version, path, message=None):
        headers, body = console.signed(path, message)
        session, counter = headers["X-Show-Session"], int(headers["X-Show-Counter"])
        headers["X-Show-Mac"] = protocol.sign(KEY, "POST", path, "left", session, counter, body, version=version or 0)
        if version is None:
            del headers["X-Show-Protocol"]
        else:
            headers["X-Show-Protocol"] = str(version)
        return headers, body

    for version in (None, 0, 2):
        for path, message in (
            (protocol.PATH_ARM, {"show_id": "show-1"}),
            (protocol.PATH_HEARTBEAT, {}),
            (protocol.PATH_CANCEL, None),
        ):
            headers, body = of_version(version, path, message)
            status, reply, _ = rig.call("POST", path, headers, body)
            assert status == 426 and set(reply) == {"error", "message", "protocol"}
            assert (reply["error"], reply["protocol"]) == ("protocol", 1)
            assert "speaks protocol 1" in reply["message"] and f"request protocol {version or 0}" in reply["message"]
            # the refusal is signed for the request, so the console knows whose word it is
            request = Request("POST", path, path, {}, headers, body, ("192.0.2.7", 40000))
            signed = rig.api.answer_headers(request, 426, show_http.encode_json(reply))
            assert set(signed) == {"X-Show-Answer-Mac", "X-Show-Protocol"} and signed["X-Show-Protocol"] == "1"
    assert rig.supervisor.status()["state"] == "READY" and rig.child.signals == []
    assert console.post(protocol.PATH_ARM, {"show_id": "show-1"})[0] == 200

    headers, body = of_version(2, protocol.PATH_STOP, {"reason": "test"})
    status, reply, _ = rig.call("POST", protocol.PATH_STOP, headers, body)
    assert status == 200 and reply["child"]["stop_cause"] == "operator_stop" and rig.child.signals == ["SIGTERM"]
    headers, body = console.signer.stop_request()
    headers["X-Show-Mac"] = protocol.sign(KEY, "POST", protocol.PATH_STOP, "left", "-", 0, body, version=0)
    del headers["X-Show-Protocol"]
    assert rig.call("POST", protocol.PATH_STOP, headers, body)[0] == 200


@pytest.mark.parametrize("stated", [None, "0", "2", "one", "01"])
def test_agent_answers_a_request_whose_version_header_was_changed_as_one_nobody_signed(stated):
    """The version a request states is signed with it. A copy of the console's request without the header, or
    with another one, is not the console's request: 401 without a signature, for a command, a heartbeat and a
    stop alike, and nothing of it is followed or used up."""
    rig = ApiRig()
    console = ApiConsole(rig)
    rig.to_ready(console)

    def changed(headers):
        headers = {name: value for name, value in headers.items() if name != "X-Show-Protocol"}
        return headers if stated is None else {**headers, "X-Show-Protocol": stated}

    requests = [
        (path, *console.signed(path, message))
        for path, message in (
            (protocol.PATH_ARM, {"show_id": "show-1"}),
            (protocol.PATH_HEARTBEAT, {}),
            (protocol.PATH_CANCEL, None),
            (protocol.PATH_STOP, {"reason": "test", "nonce": protocol.new_nonce()}),
        )
    ]
    requests.append((protocol.PATH_STOP, *console.signer.stop_request()))
    for path, headers, body in requests:
        status, reply, _ = rig.call("POST", path, changed(headers), body)
        assert status == 401 and reply["error"] == "bad_mac" and set(reply) == {"error", "message"}
        request = Request("POST", path, path, {}, changed(headers), body, ("192.0.2.7", 40000))
        assert rig.api.answer_headers(request, 401, show_http.encode_json(reply)) == VERSION_ONLY
    assert rig.supervisor.status()["state"] == "READY" and rig.child.signals == []
    # the requests as the console signed them are still new: the arm is taken, and so is each stop
    path, headers, body = requests[0]
    assert rig.call("POST", path, headers, body)[0] == 200 and rig.supervisor.status()["state"] == "ARMED"
    for path, headers, body in requests[3:]:
        assert rig.call("POST", path, headers, body)[0] == 200
    assert rig.child.signals[0] == "SIGTERM"


# -- the API behind a server, a device on the way that holds no key, and the console's own client and conductor


class LiveAgent:
    """An agent without a robot: its API, verifier and supervisor behind a real server on the loopback, a thread
    that does what the agent's main thread does, and dance processes played by the test (``obeys_sigterm``:
    whether they end when they are stopped)."""

    def __init__(self, name: str = "left", obeys_sigterm: bool = True):
        self.obeys_sigterm = obeys_sigterm
        self.children: list[ScriptedChild] = []
        self.verifier = RequestVerifier(KEY, agent=name)
        self.supervisor = Supervisor(
            AgentSettings(name=name, enable_motion=True, config={"start_time": 0.0}),
            self._spawn,
            heartbeat_age=self.verifier.heartbeat_age,
            log=lambda line: None,
        )
        self.server = show_http.JsonHttpServer("127.0.0.1", 0, max_body=protocol.MAX_REQUEST_BYTES)
        show_agent.AgentApi(self.supervisor, self.verifier, lambda line: None).install(self.server)
        self.server.start()
        self.port = self.server.port
        self._ending = threading.Event()
        self._thread = threading.Thread(target=self._main, daemon=True)
        self._thread.start()

    def _spawn(self, kind: str) -> ScriptedChild:
        self.children.append(ScriptedChild(7100 + len(self.children), obeys_sigterm=self.obeys_sigterm))
        return self.children[-1]

    def _main(self) -> None:
        while not self._ending.is_set():
            self.supervisor._take_commands(0.01)
            self.supervisor.step()

    @property
    def state(self) -> str:
        return self.supervisor.status()["state"]

    def close(self) -> None:
        self._ending.set()
        self._thread.join(5.0)
        self.server.shutdown()


def http_message(connection: socket.socket, buffer: bytearray) -> bytes | None:
    """The next HTTP message of a connection, head and body as they came; None when the peer closed first."""

    def fill(length: int | None) -> bool:
        while (b"\r\n\r\n" not in buffer) if length is None else (len(buffer) < length):
            chunk = connection.recv(65536)
            if not chunk:
                return False
            buffer.extend(chunk)
        return True

    if not fill(None):
        return None
    end = buffer.index(b"\r\n\r\n") + 4
    for line in bytes(buffer[:end]).split(b"\r\n")[1:]:
        name, _, value = line.partition(b":")
        if name.strip().lower() == b"content-length":
            end += int(value.strip())
    if not fill(end):
        return None
    message = bytes(buffer[:end])
    del buffer[:end]
    return message


def with_version_header(raw: bytes, *values: str) -> bytes:
    """An HTTP message whose ``X-Show-Protocol`` header is replaced by one line per value (none: taken out)."""
    head, _, body = raw.partition(b"\r\n\r\n")
    lines = [line for line in head.split(b"\r\n") if not line.lower().startswith(b"x-show-protocol:")]
    lines += [f"X-Show-Protocol: {value}".encode() for value in values]
    return b"\r\n".join(lines) + b"\r\n\r\n" + body


def status_of(raw_answer: bytes) -> int:
    return int(raw_answer.split(b" ", 2)[1])


def is_signed(raw_answer: bytes) -> bool:
    return b"\r\nx-show-answer-mac:" in raw_answer.partition(b"\r\n\r\n")[0].lower()


class KeylessDevice:
    """A device on the path between a console and an agent. It holds no key; it reads every request of the
    console and decides what the agent gets of it and what the console gets back.

    ``on_request(raw, path) -> bytes | None`` is asked for each request: what it returns goes to the console as
    the answer (None: the connection is closed without one). :meth:`ask` hands a raw request to the agent on a
    connection of its own and returns the agent's raw answer; without ``on_request`` every request is passed on
    that way. ``asked`` keeps each request the agent got with its answer.
    """

    def __init__(self, agent_port: int):
        self.agent_port = agent_port
        self.on_request = None
        self.asked: list[tuple[bytes, bytes]] = []
        self._closed = threading.Event()
        self._listener = socket.create_server(("127.0.0.1", 0))
        self.port = self._listener.getsockname()[1]
        self._connections: list[socket.socket] = []
        self._threads = [threading.Thread(target=self._accept, daemon=True)]
        self._threads[0].start()

    def ask(self, raw: bytes) -> bytes | None:
        with socket.create_connection(("127.0.0.1", self.agent_port), timeout=10.0) as agent:
            agent.sendall(raw)
            answer = http_message(agent, bytearray())
        if answer is not None:
            self.asked.append((raw, answer))
        return answer

    def answers_to(self, path: str) -> list[bytes]:
        """The agent's answers to the requests for ``path`` that reached it, in their order."""
        return [answer for raw, answer in self.asked if raw.split(b" ", 2)[1].partition(b"?")[0] == path.encode()]

    def close(self) -> None:
        self._closed.set()
        for connection in [self._listener, *self._connections]:
            with contextlib.suppress(OSError):
                connection.shutdown(socket.SHUT_RDWR)
            with contextlib.suppress(OSError):
                connection.close()
        for thread in self._threads:
            thread.join(5.0)

    def _accept(self) -> None:
        while not self._closed.is_set():
            try:
                console, _ = self._listener.accept()
            except OSError:
                return
            self._connections.append(console)
            self._threads.append(threading.Thread(target=self._serve, args=(console,), daemon=True))
            self._threads[-1].start()

    def _serve(self, console: socket.socket) -> None:
        buffer = bytearray()
        try:
            console.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            while not self._closed.is_set():
                raw = http_message(console, buffer)
                if raw is None:
                    return
                path = raw.split(b" ", 2)[1].partition(b"?")[0].decode()
                hook = self.on_request
                answer = self.ask(raw) if hook is None else hook(raw, path)
                if answer is None:
                    return
                console.sendall(answer)
        except OSError:
            return
        finally:
            with contextlib.suppress(OSError):
                console.close()


@pytest.fixture()
def behind_a_device():
    """A live agent named "left" and a keyless device in front of it; a console connects to the device."""
    agent = LiveAgent()
    device = KeylessDevice(agent.port)
    yield agent, device
    device.close()
    agent.close()


def client_through(device: KeylessDevice) -> AgentClient:
    return AgentClient("127.0.0.1", device.port, KEY, agent="left", timeout=5.0, poll_timeout=5.0, stop_timeout=5.0)


def conductor_through(device: KeylessDevice, directory: Path) -> ShowConductor:
    raw = {
        "schema_version": 1,
        "name": "one_robot",
        "audio": None,
        "lead_time": 5.0,
        "robots": [{"name": "left", "agent": f"127.0.0.1:{device.port}"}],
    }
    preset = parse_show_preset(raw, directory / "show.json")
    timing = ConductorTiming()
    links = connect_agents(preset, KEY, timing)
    return ShowConductor(preset, links, with_audio=False, log_root=directory / "log", timing=timing)


VERSION_WORDS = ("speaks protocol", "update both")
"""What the agent's refusal of another version and the console's words for one have in common."""


@pytest.mark.parametrize("stated", [(), ("0",), ("2",), ("01",), ("2", "1")])
def test_console_reads_no_version_out_of_the_answer_to_a_request_a_device_changed(behind_a_device, stated):
    """The device takes the version header out of the console's requests or writes another one. The agent's
    answer is the 401 of a request nobody signed, the console's words are its own for an unsigned refusal, and
    nothing was followed: not a command, and not a stop either, which the console goes on sending."""
    agent, device = behind_a_device
    client = client_through(device)
    try:
        client.open_session()
        device.on_request = lambda raw, path: device.ask(with_version_header(raw, *stated))
        sends = (
            client.status,
            lambda: client.heartbeat({}),
            lambda: client.command(protocol.PATH_CHECK, {}),
            lambda: client.command(protocol.PATH_CANCEL, {}),
            lambda: client.stop("test"),
            lambda: client.stop_in_session("test"),
        )
        for send in sends:
            with pytest.raises(AgentError) as nobody:
                send()
            error = nobody.value
            assert (error.status, error.code, error.verified, error.reply) == (401, None, False, None)
            assert str(error) == unsigned_refusal_text(401) and not any(word in str(error) for word in VERSION_WORDS)
        changed = device.asked[-len(sends) :]
        assert [(status_of(answer), is_signed(answer)) for _, answer in changed] == [(401, False)] * len(sends)
        assert agent.state == "IDLE" and agent.children == []
        # the console lost nothing by it: the next requests, which the device lets be, are followed
        device.on_request = None
        assert client.status()["state"] == "IDLE"
        assert client.stop("test")["state"] == "IDLE" and client.stop_in_session("test")["state"] == "IDLE"
    finally:
        client.close()


@pytest.mark.parametrize("command", ["check", "prepare"])
@pytest.mark.parametrize("copy_first", [True, False], ids=["copy first", "original first"])
def test_device_gets_no_signed_refusal_for_a_command_the_agent_carries_out(
    tmp_path, behind_a_device, command, copy_first
):
    """The device hands the agent the console's command as it was signed, which the agent carries out, and a
    copy without the version header, in either order, and gives the console the answer to the copy. Were the
    version outside the signature, that answer would be the agent's signed refusal ("the console speaks protocol
    0"), and the operator would be told in the agent's name that nothing was done while the robot goes to its
    start posture. The copy is a request nobody signed, so the console holds an answer nobody signed: no word of
    the agent and no version in it, the conductor's own text for a 401, and the robot's state at the next status."""
    agent, device = behind_a_device
    path = f"/{command}"
    tricked = []

    def on_request(raw: bytes, asked: str) -> bytes | None:
        if asked != path or tricked:
            return device.ask(raw)
        copy = with_version_header(raw)
        answers = [device.ask(copy), device.ask(raw)] if copy_first else [device.ask(raw), device.ask(copy)][::-1]
        tricked.append(answers)
        return answers[0]

    device.on_request = on_request
    conductor = conductor_through(device, tmp_path)
    try:
        conductor.start()
        conductor.set_operator_attached(True)
        wait_until(lambda: conductor.state()["robots"][0]["online"], "the agent is online")
        with pytest.raises(ConductorError) as told:
            conductor.check("left") if command == "check" else conductor.prepare("left", confirmed=True)
        (of_copy, of_original), state = tricked[0], "CHECKING" if command == "check" else "PREPARING"
        # the agent carried the command out, once, and signed nothing for the copy
        assert (status_of(of_original), is_signed(of_original)) == (200, True)
        assert (status_of(of_copy), is_signed(of_copy)) == (401, False)
        assert not any(status_of(answer) == 426 for _, answer in device.asked)
        assert len(agent.children) == 1 and agent.state == state
        # what the console holds is its own text for an answer nobody signed, and it names no version
        lost = told.value.__cause__
        assert isinstance(lost, AgentError) and (lost.status, lost.code, lost.verified, lost.sent) == (
            401,
            None,
            False,
            True,
        )
        assert str(lost) == unsigned_refusal_text(401)
        assert not any(word in str(told.value) for word in VERSION_WORDS)
        # and the card shows what the robot does, without a word about versions
        wait_until(lambda: conductor.state()["robots"][0]["state"] == state, "the console sees the dance process")
        assert not any(word in json.dumps(conductor.state()) for word in VERSION_WORDS)
        conductor.stop_all()
        wait_until(lambda: conductor.state()["show"]["stop"]["robots"]["left"]["result"] == "stopped", "the stop")
        assert set(agent.children[0].signals) == {"SIGTERM"}
    finally:
        conductor.close()


@pytest.mark.parametrize("stated", [(), ("0",), ("2",), ("7", "1")])
def test_device_that_rewrites_the_version_header_of_answers_puts_no_version_on_the_card(
    tmp_path, behind_a_device, stated
):
    """The version an answer states is signed with it, so the answer of an agent of this version with another
    version written into its header is nobody's answer: the robot shows as not answering, not as a robot of
    another version, and nothing is latched: the first answer the device lets be is taken."""
    agent, device = behind_a_device
    rewriting = threading.Event()

    def on_request(raw: bytes, path: str) -> bytes | None:
        answer = device.ask(raw)
        return with_version_header(answer, *stated) if answer is not None and rewriting.is_set() else answer

    device.on_request = on_request
    client = client_through(device)
    conductor = conductor_through(device, tmp_path)
    try:
        client.open_session()
        rewriting.set()
        # an answer with the status 200 is no answer, a refusal is one nobody signed; neither names a version
        for send in (client.status, lambda: client.heartbeat({}), lambda: client.stop("test")):
            with pytest.raises(AgentError) as nobody:
                send()
            error = nobody.value
            assert (error.status, error.code, error.verified) == (None, None, False)
            assert not any(word in str(error) for word in VERSION_WORDS)
        with pytest.raises(AgentError) as nobody:
            client.command(protocol.PATH_ARM, {"show_id": "x"})
        assert (nobody.value.status, nobody.value.code, nobody.value.verified) == (409, None, False)
        assert str(nobody.value) == unsigned_refusal_text(409)
        # the clock answer carries its MAC in the body: with the header rewritten it is no reading
        with pytest.raises(ValueError):
            client.check_time(client.exchange_time())

        conductor.start()
        conductor.set_operator_attached(True)
        wait_until(lambda: conductor.state()["robots"][0]["error"], "the console asked and took no answer")
        time.sleep(0.6)
        assert not conductor.state()["robots"][0]["online"]
        assert not any(word in json.dumps(conductor.state()) for word in VERSION_WORDS)
        rewriting.clear()
        wait_until(lambda: conductor.state()["robots"][0]["online"], "the first answer that was let be is taken")
        assert conductor.state()["robots"][0]["error"] is None
        assert client.status()["state"] == "IDLE" and client.check_time(client.exchange_time())
        assert not any(word in json.dumps(conductor.state()) for word in VERSION_WORDS)
    finally:
        client.close()
        conductor.close()


def test_stop_whose_version_header_a_device_takes_out_is_sent_until_one_arrives_as_it_was_signed(tmp_path):
    """The version is signed in a stop too, so a device can make a stop fail by taking the header out, as it
    can by changing any other byte of it or by dropping it. The stop is then no stop for the agent (401, as for
    a forged one), the console shows it as not confirmed and sends the next ones, and the first that arrives as
    it was signed is followed and confirmed. The dance process of this agent ignores its stop signal, so that
    only the agent's answer to a stop can confirm one; meanwhile the robot gets no heartbeat, and the agent's
    own rule for a silent console may send that signal before a stop gets through."""
    agent = LiveAgent(obeys_sigterm=False)
    device = KeylessDevice(agent.port)
    stripping = threading.Event()

    def on_request(raw: bytes, path: str) -> bytes | None:
        return device.ask(with_version_header(raw) if path == "/stop" and stripping.is_set() else raw)

    device.on_request = on_request
    conductor = conductor_through(device, tmp_path)

    def result() -> str:
        return conductor.state()["show"]["stop"]["robots"]["left"]["result"]

    try:
        conductor.start()
        conductor.set_operator_attached(True)
        wait_until(lambda: conductor.state()["robots"][0]["online"], "the agent is online")
        conductor.prepare("left", confirmed=True)
        wait_until(lambda: agent.state == "PREPARING", "the Prepare")
        stripping.set()
        assert conductor.stop_all() != {"left": "stopped"}
        wait_until(lambda: len(device.answers_to("/stop")) >= 6, "further stop attempts")
        assert {(status_of(answer), is_signed(answer)) for answer in device.answers_to("/stop")} == {(401, False)}
        assert result() != "stopped" and agent.supervisor.status()["child"]["stop_cause"] != "operator_stop"
        stripping.clear()
        wait_until(lambda: result() == "stopped", "the stop is confirmed")
        assert (200, True) in {(status_of(answer), is_signed(answer)) for answer in device.answers_to("/stop")}
        assert agent.children[0].signals and set(agent.children[0].signals) == {"SIGTERM"}
    finally:
        conductor.close()
        device.close()
        agent.close()


@pytest.mark.parametrize("version", [0, 2])
def test_console_measures_no_clock_with_an_agent_of_another_version(version):
    """An agent that speaks another version signs its clock answers with that version. They are its own, and
    the console still measures nothing with them: the readings were written by other rules."""
    with FakeAgent(KEY, "left", now=lambda: 3000.5) as agent:
        client = AgentClient("127.0.0.1", agent.port, KEY, agent="left", timeout=5.0, poll_timeout=5.0)
        try:
            assert client.check_time(client.exchange_time()) == (3000.5, 3000.5)
            agent.protocol_version = version
            with pytest.raises(ValueError, match=f"agent speaks protocol {version}, this console 1") as unused:
                client.check_time(client.exchange_time())
            assert not isinstance(unused.value, protocol.TimeMacError)
            agent.protocol_version = None
            assert client.check_time(client.exchange_time()) == (3000.5, 3000.5)
        finally:
            client.close()


def test_heartbeats_a_device_held_back_keep_an_arm_no_longer_than_their_challenge_lasts():
    """Known issue 19 at the agent: twelve heartbeats of the controller, all signed at one moment and delivered
    one every half second by a device that keeps the console's other requests away. Each has a right signature
    and a new counter. They are signs of life for the 2 s their challenge lasts; the arm is taken back 1 s later."""
    rig = ApiRig()
    console = ApiConsole(rig)
    rig.to_ready(console)
    assert console.post(protocol.PATH_ARM, {"show_id": "show-1"})[0] == 200
    assert rig.wait(1.0, heartbeat=console) == "ARMED"
    fell_silent = rig.clock.time
    held = [console.signed(protocol.PATH_HEARTBEAT) for _ in range(12)]
    answers, armed_until = [], None
    for step in range(48):
        rig.clock.time += 0.125
        if step % 4 == 3:
            answers.append(rig.call("POST", protocol.PATH_HEARTBEAT, *held.pop(0))[0])
        rig.supervisor.step()
        if armed_until is None and rig.supervisor.status()["state"] != "ARMED":
            armed_until = rig.clock.time
    # the challenge they carry was up to a quarter of a second old when they were signed
    assert answers[:3] == [200] * 3 and answers[4:] == [409] * 8
    assert rig.supervisor.status()["state"] == "READY"
    limit = protocol.CHALLENGE_LIFETIME + protocol.PRE_START_SILENCE_LIMIT
    assert limit - protocol.CHALLENGE_PERIOD - 0.125 <= armed_until - fell_silent <= limit + 0.125


def test_dance_process_of_a_request_is_started_by_the_thread_that_outlives_it():
    """agent/SUP-1: a Check and a Prepare arrive on the server's request threads, which end with their
    connections, and the kernel ends a dance process together with the thread that started it. The API therefore
    hands both to the supervisor's serving thread (the agent's main thread)."""
    with Served() as served:
        verifier = RequestVerifier(KEY, agent="left")
        routes = {}
        api = show_agent.AgentApi(served.supervisor, verifier, lambda line: None)
        api.install(SimpleNamespace(route=lambda method, path, handler: routes.__setitem__((method, path), handler)))
        signer = RequestSigner(KEY, agent="left")

        def on_a_request_thread(path: str, headers: dict, body: bytes) -> tuple[int, int, dict]:
            answers = []

            def handle() -> None:
                request = Request("POST", path, path, {}, headers, body, ("192.0.2.7", 40000))
                answers.append((threading.get_ident(), *routes[("POST", path)](request)))

            thread = threading.Thread(target=handle)
            thread.start()
            thread.join(10.0)
            [(ident, status, reply, _)] = answers
            return ident, status, reply

        _, status, reply = on_a_request_thread(protocol.PATH_SESSION, *signer.session_request())
        assert status == 409
        _, status, reply = on_a_request_thread(protocol.PATH_SESSION, *signer.session_request(reply["challenge"]))
        assert status == 200
        signer.adopt(reply)
        for path, message, state, free in (
            (protocol.PATH_CHECK, {}, "CHECKING", "IDLE"),
            (protocol.PATH_PREPARE, {"confirmed": True}, "PREPARING", "DONE"),
        ):
            body = protocol.encode_body({**message, "challenge": reply["challenge"]})
            caller, status, reply = on_a_request_thread(path, signer.headers("POST", path, body), body)
            assert status == 200 and reply["state"] == state, reply
            assert served.spawned_on[-1] == served.thread.ident != caller
            served.children[-1].end(0, outcome="completed", reason="")
            served.wait_for(free)
        assert len(served.spawned_on) == 2


def test_stop_of_an_agent_whose_main_thread_is_held_up_is_confirmed_at_the_console(tmp_path):
    """The agent's API and supervisor behind a real server, and a real console with its own time limits. While
    the agent's main thread takes no command, a stop is carried out by the request thread; its answer must reach
    the console inside the time the console waits for it, so that STOP ALL shows the stop as what it is."""
    child = ScriptedChild(7000, obeys_sigterm=False)
    verifier = RequestVerifier(KEY, agent="solo")
    supervisor = Supervisor(
        AgentSettings(name="solo", enable_motion=True, config={"start_time": 0.0}),
        lambda kind: child,
        heartbeat_age=verifier.heartbeat_age,
        log=lambda line: None,
    )
    server = show_http.JsonHttpServer("127.0.0.1", 0, max_body=protocol.MAX_REQUEST_BYTES)
    show_agent.AgentApi(supervisor, verifier, lambda line: None).install(server)
    server.start()
    held_up, ending = threading.Event(), threading.Event()

    def main_thread() -> None:
        while not ending.is_set():
            if held_up.is_set():
                time.sleep(0.01)
            else:
                supervisor._take_commands(0.01)
                supervisor.step()

    thread = threading.Thread(target=main_thread, daemon=True)
    thread.start()
    raw = {
        "schema_version": 1,
        "name": "solo_show",
        "audio": None,
        "lead_time": 5.0,
        "robots": [{"name": "solo", "agent": f"127.0.0.1:{server.port}"}],
    }
    preset = parse_show_preset(raw, tmp_path / "solo.json")
    timing = ConductorTiming()
    conductor = ShowConductor(preset, connect_agents(preset, KEY, timing), with_audio=False, log_root=tmp_path / "log")
    try:
        conductor.start()
        conductor.set_operator_attached(True)
        wait_until(lambda: conductor.state()["robots"][0]["online"], "the agent is online")
        conductor.prepare("solo", confirmed=True)
        wait_until(lambda: supervisor.status()["state"] == "PREPARING", "the Prepare")
        held_up.set()
        time.sleep(0.1)

        called = time.monotonic()
        assert conductor.stop_all() == {"solo": "stopped"}
        lasted = time.monotonic() - called
        # not from the main thread, which is held up, and inside the console's wait for the answer
        assert STOP_COMMAND_TIMEOUT <= lasted < timing.stop_timeout, lasted
        assert child.signals and set(child.signals) == {"SIGTERM"}
        state = conductor.state()
        # confirmed: the row shows no open stop, and nothing was noted about the stop but that it was asked for
        assert state["show"]["stop"]["robots"]["solo"]["result"] == "stopped" and state["robots"][0]["stop"] is None
        assert not any("NO ANSWER" in event["text"] or "REFUSED" in event["text"] for event in state["log"])
        assert supervisor.status()["child"]["stop_cause"] is None

        # the main thread comes back and takes the stop over; the process leaves
        held_up.clear()
        wait_until(lambda: supervisor.status()["child"]["stop_cause"] == "operator_stop", "the stop is taken over")
        # its own signal after those of the request threads (one for each request of the console's attempts)
        assert len(child.signals) >= 2 and set(child.signals) == {"SIGTERM"}
        child.end(130, outcome="interrupted", reason="interrupted")
        wait_until(lambda: supervisor.status()["state"] == "DONE", "the end of the dance process")
        wait_until(lambda: conductor.state()["robots"][0]["state"] == "DONE", "the console sees the end")
        assert conductor.state()["show"]["stop"]["robots"]["solo"]["result"] == "stopped"
    finally:
        conductor.close()
        ending.set()
        thread.join(5.0)
        server.shutdown()


# -- real processes: an agent and its dance processes on the fake robot


DANCE_OPTIONS = (
    *("--address", "fake:50051", "--mode", "playback", "--posture-duration", "1"),
    # the tests share the machine with whatever else runs on it: the time limits of a robot would stop these dances
    *("--max-loop-delay", "1", "--max-schedule-slip", "2", "--max-start-delay", "0.5", "--max-state-age", "1"),
)
GO_LEAD = protocol.GO_WINDOW_MIN + 0.4
"""Time from a GO to its start time in these tests [s]: the agent's least, and a little for the request."""
PATIENCE = 30.0
"""Longest wait for a state [s]; a healthy run takes a fraction of it."""
LONG_POSTURE = 20.0
"""Duration of the posture move a lost console is to cut short [s]: far longer than the agent takes to stop it."""
LOW_OPEN_FILES = 256
"""Soft limit of open files one agent is started with: below the 1024 of a login shell, above what a test needs."""
SETTLE = 2.5
"""Time a ready robot is watched after the connection of its Prepare was closed [s]: longer than a dance process
takes to end on the kernel's signal (it was gone within 1.5 s on this machine under load)."""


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


def wait_until(condition, what: str, timeout: float = PATIENCE):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = condition()
        if value:
            return value
        time.sleep(0.02)
    raise AssertionError(f"not within {timeout:g} s: {what}")


def run_records(directory: Path) -> list[dict]:
    return [json.loads(path.read_text()) for path in sorted(directory.glob("*/run.json"))]


class AgentProcess:
    """A show agent as a process of its own, with dance processes on the fake robot."""

    def __init__(self, directory: Path, bundle: Path, name: str, *, robot_version="v1.2", enable_motion=True, **more):
        directory.mkdir(parents=True)
        self.directory, self.name = directory, name
        self.runs = directory / "runs"
        (directory / "show.key").write_text(KEY.hex() + "\n")
        fake = ["--robot-version", robot_version, *more.get("fake", ())]
        own = ["--name", name, "--key", "show.key", "--listen", "127.0.0.1:0", "--log-dir", "agent_logs"]
        own += [*(["--enable-motion"] if enable_motion else []), *more.get("agent", ())]
        dance = ["--bundle", str(bundle), "--log-dir", "runs", *DANCE_OPTIONS, *more.get("dance", ())]
        self.process = subprocess.Popen(
            [sys.executable, "-u", str(FAKE_AGENT), "agent", *fake, "--", *own, "--", *dance],
            cwd=directory,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        if enable_motion:
            self.process.stdin.write("yes\n")
            self.process.stdin.flush()
        self.lines: list[str] = []
        self.port: int | None = None
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()
        try:
            wait_until(lambda: self.port or self.process.poll() is not None, "the agent listens")
            assert self.port, "the agent ended before it listened"
        except AssertionError as error:
            self.close()
            raise AssertionError(f"{error}\n{self.output()}") from None

    def _read(self) -> None:
        for line in self.process.stdout:
            self.lines.append(line.rstrip("\n"))
            found = re.search(r"listening on 127\.0\.0\.1:(\d+)", line)
            if found:
                self.port = int(found.group(1))

    def output(self) -> str:
        return "\n".join(f"  {self.name}| {line}" for line in self.lines)

    def log_text(self) -> str:
        return "\n".join(path.read_text() for path in sorted((self.directory / "agent_logs").glob("*.log")))

    def open_file_limits(self) -> tuple[int, int]:
        """Soft and hard limit of open files of the running agent process."""
        [line] = [
            line for line in Path(f"/proc/{self.process.pid}/limits").read_text().splitlines() if "open files" in line
        ]
        soft, hard = line.split()[3:5]
        return int(soft), int(hard)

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


class Console:
    """The console's side of one agent: a session, signed requests on one connection, and its heartbeat.

    The requests are signed for the agent's name, and those that must be fresh carry the agent's challenge the way
    a console does it: the challenge of the last answer, asked for anew when it is older than a second, and one
    more try with the challenge of the refusal when the agent calls the request stale. A heartbeat carries the
    challenge of the last answer as it is and is sent once. Its connection takes an answer only with the agent's
    MAC for the request (``UnverifiedAnswerError`` otherwise), so every test with this console also tests that
    the agent process signs what it answers.
    """

    def __init__(self, agent: AgentProcess, heartbeat: bool = True):
        self.agent = agent
        self.signer = RequestSigner(KEY, agent=agent.name)
        self.client = JsonHttpClient("127.0.0.1", agent.port, timeout=10.0, answer_check=self.signer.check_answer)
        self.challenges = protocol.ChallengeCache()
        self.sending = threading.Lock()
        """Held from the signing of a request to its answer: an agent takes the requests of a session in the order
        they were signed, also when one of them travels on a connection of its own."""
        for _ in range(2):
            # the first request of a console that holds no challenge is refused as stale and brings one
            headers, body = self.signer.session_request(self.challenges.challenge)
            status, reply = self.client.post(protocol.PATH_SESSION, body, headers)
            self.challenges.remember(reply)
            if (status, reply.get("error")) != (409, "stale"):
                break
        assert status == 200, reply
        self.signer.adopt(reply)
        self.controller = reply["controller"]
        self.states = [reply["state"]]
        self._beating = threading.Event()
        self._thread = threading.Thread(target=self._beat, daemon=True)
        if heartbeat:
            self._beating.set()
            self._thread.start()

    def _beat(self) -> None:
        while self._beating.is_set():
            with contextlib.suppress(Exception):
                self.post(protocol.PATH_HEARTBEAT)
            time.sleep(protocol.HEARTBEAT_PERIOD)

    def fall_silent(self) -> None:
        self._beating.clear()
        if self._thread.is_alive():
            self._thread.join(5.0)

    def request(self, method: str, path: str, message: dict | None = None, client=None) -> tuple[int, dict]:
        """One signed request, on the console's connection or on ``client``."""
        needs_challenge = method == "POST" and path in FRESH_PATHS
        heartbeat = method == "POST" and path == protocol.PATH_HEARTBEAT
        for _ in range(1 if heartbeat else 2):
            if needs_challenge and not self.challenges.is_fresh():
                self.status()
            with self.sending:
                if needs_challenge or heartbeat:
                    body = protocol.encode_body(self.challenges.attach(message))
                else:
                    body = protocol.encode_body(message) if message is not None else b""
                status, reply = (client or self.client).request(
                    method, path, body if method == "POST" else None, self.signer.headers(method, path, body)
                )
            self.challenges.remember(reply)
            if (status, reply.get("error")) != (409, "stale"):
                break
        return status, reply

    def post(self, path: str, message: dict | None = None, client=None) -> tuple[int, dict]:
        return self.request("POST", path, message, client)

    def status(self) -> dict:
        status, reply = self.request("GET", protocol.PATH_STATUS)
        assert status == 200, reply
        if reply["state"] != self.states[-1]:
            self.states.append(reply["state"])
        return reply

    def wait_for(self, *states: str, timeout: float = PATIENCE) -> dict:
        try:
            return wait_until(
                lambda: (status := self.status())["state"] in states and status, f"state {states}", timeout
            )
        except AssertionError as error:
            raise AssertionError(f"{error}; states seen: {self.states}\n{self.agent.output()}") from None

    def agent_time(self) -> float:
        nonce, target = self.signer.time_request()
        status, reply, answer_headers = self.client.exchange("GET", target, None, protocol.unsigned_headers())
        assert status == 200, reply
        return self.signer.check_time_reply(nonce, reply, answer_headers)[1]

    def to_ready(self) -> dict:
        status, reply = self.post(protocol.PATH_PREPARE, {"confirmed": True})
        assert status == 200, reply
        return self.wait_for("READY", "DONE")

    def go(self, show_id: str = "show-1", start_time: float | None = None, info: dict | None = None) -> float:
        status, reply = self.post(protocol.PATH_ARM, {"show_id": show_id})
        assert status == 200, reply
        start_time = self.agent_time() + GO_LEAD if start_time is None else start_time
        status, reply = self.post(protocol.PATH_GO, {"show_id": show_id, "time": start_time, "info": info or {}})
        assert status == 200, reply
        return start_time

    def close(self) -> None:
        self.fall_silent()
        self.client.close()


class Stage:
    """What a scenario gets: a directory of its own and the bundles."""

    def __init__(self, directory: Path, bundles: dict[str, Path]):
        self.directory, self.bundles = directory, bundles
        self._agents: list[AgentProcess] = []
        self._consoles: list[Console] = []

    def agent(self, name: str = "left", bundle: str = "v1.2", **options) -> AgentProcess:
        options.setdefault("robot_version", bundle)
        agent = AgentProcess(self.directory / name, self.bundles[bundle], name, **options)
        self._agents.append(agent)
        return agent

    def console(self, agent: AgentProcess, **options) -> Console:
        console = Console(agent, **options)
        self._consoles.append(console)
        return console

    def close(self) -> None:
        for console in self._consoles:
            with contextlib.suppress(Exception):
                console.close()
        for agent in self._agents:
            agent.close()

    def output(self) -> str:
        return "\n".join(agent.output() for agent in self._agents)


def scenario_check_and_show_of_two_robots(stage: Stage) -> dict:
    """A v1.2 robot that moves and a v1.3 robot that rehearses (no --enable-motion), started at one time."""
    left = stage.agent("left", "v1.2", dance=("--duration", "0.6"))
    right = stage.agent("right", "v1.3", enable_motion=False, dance=("--duration", "0.6"))
    consoles = {"left": stage.console(left), "right": stage.console(right)}
    seen: dict = {"idle": {name: console.status() for name, console in consoles.items()}}
    assert consoles["left"].post(protocol.PATH_CHECK)[0] == 200
    consoles["left"].wait_for("CHECKING", "IDLE")
    seen["check"] = wait_until(lambda: consoles["left"].status()["last_result"], "the check's result")
    seen["after_check"] = consoles["left"].status()
    seen["ready"] = {name: console.to_ready() for name, console in consoles.items()}
    seen["pids"] = {name: status["child"]["pid"] for name, status in seen["ready"].items()}
    start_time = consoles["left"].agent_time() + GO_LEAD
    for name, console in consoles.items():
        console.go("show-7", start_time, {"console": name})
    seen["start_time"] = start_time
    seen["second_go"] = consoles["left"].post(protocol.PATH_GO, {"show_id": "show-7", "time": start_time + 1.0})
    seen["countdown"] = {name: console.status() for name, console in consoles.items()}
    for console in consoles.values():
        console.wait_for("DANCING", "DONE")
    seen["done"] = {name: console.wait_for("DONE") for name, console in consoles.items()}
    seen["states"] = {name: list(console.states) for name, console in consoles.items()}
    seen["gone"] = {name: process_gone(pid) for name, pid in seen["pids"].items()}
    seen["records"] = {"left": run_records(left.runs), "right": run_records(right.runs)}
    seen["agents_alive"] = left.process.poll() is None and right.process.poll() is None
    return seen


def signal_dance_process(agent: AgentProcess, pid: int) -> bool:
    """Send SIGTERM to the dance process ``pid`` of ``agent`` as the agent's supervisor does; False when that
    process is no longer there (ended, or collected and its number free for another process)."""
    try:
        state, parent = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[:2]
    except OSError:
        return False
    if state == "Z" or int(parent) != agent.process.pid:
        return False
    os.kill(pid, signal.SIGTERM)
    return True


def stopped_run(
    stage: Stage,
    arrive,
    dance: tuple[str, ...] = ("--duration", "0.6"),
    settle: float = 0.0,
    signals_after: tuple[float, ...] = (),
    **options,
) -> dict:
    """Prepare a robot, let ``arrive(console)`` bring it where the stop shall find it, stop it and wait for the end.

    ``signals_after``: times after the stop's answer [s] at which the dance process is sent SIGTERM again, as an
    agent does whose request thread sent the signal for a main thread that was slow to take the stop.

    The Prepare travels on a connection of its own, which stays open until the robot has arrived and is closed
    then: the agent's thread for that connection ends at that moment, and a dance process that this thread had
    started would be ended by the kernel with it (the process asks for that signal about a second into its
    start, so a connection closed right after the Prepare's answer would end too early to show it). ``settle``
    [s] is how long the robot is then watched before the stop: it must stay where it arrived.
    """
    agent = stage.agent(dance=dance, **options)
    console = stage.console(agent)
    seen: dict = {}
    with JsonHttpClient("127.0.0.1", agent.port, timeout=10.0) as prepare_connection:
        prepared = console.post(protocol.PATH_PREPARE, {"confirmed": True}, client=prepare_connection)
        assert prepared[0] == 200, prepared
        seen["before"] = arrive(console)
    pid = seen["before"]["child"]["pid"]
    closed = time.monotonic()
    seen["after_close"] = []
    while time.monotonic() - closed < settle:
        status = console.status()
        seen["after_close"].append((status["state"], status["child"]["alive"], not process_gone(pid)))
        time.sleep(0.1)
    seen["settled"] = time.monotonic() - closed
    seen["alive_before"] = not process_gone(pid)
    headers, body = RequestSigner(KEY, agent=agent.name).stop_request()
    seen["stop"] = request_once("127.0.0.1", agent.port, "POST", protocol.PATH_STOP, body, headers)
    stopped = time.monotonic()
    seen["signals_again"] = []
    for after in signals_after:
        time.sleep(max(0.0, stopped + after - time.monotonic()))
        seen["signals_again"].append(signal_dance_process(agent, pid))
    seen["done"] = console.wait_for("DONE")
    seen["seconds"] = time.monotonic() - stopped
    seen["gone"] = wait_until(lambda: process_gone(pid), "the dance process is gone")
    seen["records"] = run_records(agent.runs)
    seen["log"] = agent.log_text()
    seen["directory"] = agent.directory
    return seen


def scenario_stop_during_the_posture_move(stage: Stage) -> dict:
    def arrive(console: Console) -> dict:
        return wait_until(lambda: (status := console.status())["phase"] == "posture" and status, "the posture move")

    return stopped_run(stage, arrive, dance=("--duration", "0.6", "--posture-duration", "4"))


def scenario_stop_while_ready(stage: Stage) -> dict:
    def arrive(console: Console) -> dict:
        status = console.wait_for("READY")
        # a second console: a viewer, which cannot arm
        viewer = stage.console(console.agent, heartbeat=False)
        status["viewer"] = (viewer.controller, viewer.post(protocol.PATH_ARM, {"show_id": "show-1"}))
        # a stop that is signed for another robot (every robot holds the same key) is not this robot's stop
        headers, body = RequestSigner(KEY, agent="right").stop_request()
        status["stop_for_another_robot"] = request_once(
            "127.0.0.1", console.agent.port, "POST", protocol.PATH_STOP, body, headers
        )
        # the dance process waits in its read meanwhile
        time.sleep(0.3)
        return status

    return stopped_run(stage, arrive, settle=SETTLE, fake=("--modules-file", "modules.txt"))


def scenario_stop_during_the_countdown(stage: Stage) -> dict:
    def arrive(console: Console) -> dict:
        console.wait_for("READY")
        start_time = console.go()
        time.sleep(0.6)
        status = console.status()
        status["go_time"] = start_time
        return status

    return stopped_run(stage, arrive)


def scenario_stop_during_the_dance(stage: Stage) -> dict:
    def arrive(console: Console) -> dict:
        console.wait_for("READY")
        console.go()
        console.wait_for("DANCING")
        time.sleep(0.5)
        return console.status()

    return stopped_run(stage, arrive, dance=("--duration", "8"))


SIGNALS_AGAIN = (0.0, 0.02, 0.1, 0.3, 0.6, 1.0)
"""When a stopped dance process gets its signal again [s after the stop's answer]: at once, while its shutdown
stops the robot and writes the record, and while it leaves."""


def scenario_signals_after_the_stop_of_a_posture_move(stage: Stage) -> dict:
    def arrive(console: Console) -> dict:
        return wait_until(lambda: (status := console.status())["phase"] == "posture" and status, "the posture move")

    return stopped_run(
        stage, arrive, dance=("--duration", "0.6", "--posture-duration", "4"), signals_after=SIGNALS_AGAIN
    )


def scenario_signals_after_the_stop_of_a_dance(stage: Stage) -> dict:
    def arrive(console: Console) -> dict:
        console.wait_for("READY")
        console.go()
        console.wait_for("DANCING")
        time.sleep(0.5)
        return console.status()

    return stopped_run(stage, arrive, dance=("--duration", "8"), signals_after=SIGNALS_AGAIN)


def scenario_console_lost_during_the_prepare(stage: Stage) -> dict:
    """agent/SUP-2: the console disappears while the robot moves to its start posture. The agent was started with
    ``--on-link-loss continue``, which is about the dance only."""
    posture = ("--posture-duration", f"{LONG_POSTURE:g}")
    agent = stage.agent(dance=("--duration", "0.6", *posture), agent=("--on-link-loss", "continue"))
    console = stage.console(agent)
    assert console.post(protocol.PATH_PREPARE, {"confirmed": True})[0] == 200
    before = wait_until(lambda: (status := console.status())["phase"] == "posture" and status, "the posture move")
    pid = before["child"]["pid"]
    console.fall_silent()
    silent = time.monotonic()
    # asking for the status is no heartbeat
    done = console.wait_for("DONE", "READY")
    return {
        "before": before,
        "done": done,
        "seconds": time.monotonic() - silent,
        "gone": wait_until(lambda: process_gone(pid), "the dance process is gone"),
        "states": list(console.states),
        "records": run_records(agent.runs),
        "log": agent.log_text(),
    }


def scenario_console_lost_during_the_countdown(stage: Stage) -> dict:
    # started as from a login shell, which hands a process a small limit of open files
    agent = stage.agent(dance=("--duration", "0.6"), fake=("--open-files", f"{LOW_OPEN_FILES}"))
    limits = agent.open_file_limits()
    console = stage.console(agent)
    console.to_ready()
    pid = console.status()["child"]["pid"]
    console.go()
    console.fall_silent()
    silent = time.monotonic()
    # asking for the status is no heartbeat
    done = console.wait_for("DONE")
    return {
        "done": done,
        "seconds": time.monotonic() - silent,
        "gone": process_gone(pid),
        "log": agent.log_text(),
        "open_file_limits": limits,
    }


def scenario_agent_is_killed(stage: Stage) -> dict:
    agent = stage.agent(dance=("--duration", "0.6"))
    console = stage.console(agent)
    pid = console.to_ready()["child"]["pid"]
    console.fall_silent()
    agent.process.kill()
    agent.process.wait(PATIENCE)
    killed = time.monotonic()
    gone = wait_until(lambda: process_gone(pid), "the dance process ends with its agent")
    return {"gone": gone, "seconds": time.monotonic() - killed, "records": run_records(agent.runs)}


def scenario_agent_is_ended(stage: Stage) -> dict:
    agent = stage.agent(dance=("--duration", "8"))
    console = stage.console(agent)
    console.to_ready()
    console.go()
    pid = console.wait_for("DANCING")["child"]["pid"]
    # the agent says DANCING by its clock at the start time; the signal is to meet a dance that has taken steps
    time.sleep(0.5)
    console.fall_silent()
    agent.process.send_signal(signal.SIGTERM)
    code = agent.process.wait(PATIENCE)
    return {"exit_code": code, "gone": process_gone(pid), "records": run_records(agent.runs), "log": agent.log_text()}


def scenario_check_that_was_held_back(stage: Stage) -> dict:
    """protocol/RT-1 on the real agent: a signed Check that somebody on the way lets go later than 2 s."""
    agent = stage.agent(dance=("--duration", "0.6"))
    console = stage.console(agent, heartbeat=False)
    console.status()
    path = protocol.PATH_CHECK
    body = protocol.encode_body(console.challenges.attach({}))
    headers = console.signer.headers("POST", path, body)
    time.sleep(protocol.CHALLENGE_LIFETIME + 0.3)
    late = console.client.post(path, body, headers)
    after_late = console.status()
    # the console itself, which asks for a new challenge when the one it holds is old
    prompt = console.post(path)
    console.wait_for("CHECKING", "IDLE")
    check = wait_until(lambda: console.status()["last_result"], "the check's result")
    return {"late": late, "after_late": after_late, "prompt": prompt, "check": check, "log": agent.log_text()}


def scenario_bundle_of_another_hardware_version(stage: Stage) -> dict:
    """A v1.3 robot and a v1.2 bundle: the runtime refuses it when it connects, in the check and in the show."""
    agent = stage.agent(bundle="v1.2", robot_version="v1.3", dance=("--duration", "0.6"))
    console = stage.console(agent)
    assert console.post(protocol.PATH_CHECK)[0] == 200
    console.wait_for("CHECKING", "IDLE")
    check = wait_until(lambda: console.status()["last_result"], "the check's result")
    assert console.post(protocol.PATH_PREPARE, {"confirmed": True})[0] == 200
    done = console.wait_for("DONE")
    return {"check": check, "done": done, "states": list(console.states)}


SCENARIOS = {
    "show": scenario_check_and_show_of_two_robots,
    "stop_posture": scenario_stop_during_the_posture_move,
    "stop_ready": scenario_stop_while_ready,
    "stop_countdown": scenario_stop_during_the_countdown,
    "stop_dance": scenario_stop_during_the_dance,
    "signals_posture": scenario_signals_after_the_stop_of_a_posture_move,
    "signals_dance": scenario_signals_after_the_stop_of_a_dance,
    "prepare_lost": scenario_console_lost_during_the_prepare,
    "console_lost": scenario_console_lost_during_the_countdown,
    "agent_killed": scenario_agent_is_killed,
    "agent_ended": scenario_agent_is_ended,
    "held_back": scenario_check_that_was_held_back,
    "wrong_version": scenario_bundle_of_another_hardware_version,
}


@pytest.fixture(scope="module")
def scenarios(tmp_path_factory):
    """Every scenario, run side by side; a test gets what its scenario saw with ``scenarios(name)``."""
    pytest.importorskip("rby1_sdk")
    for motion in ROBOT_VERSIONS.values():
        if not motion.is_file():
            pytest.skip(f"no test motion: {motion}")
    import make_playback_bundle

    root = tmp_path_factory.mktemp("show_agent")
    bundles = {
        version: make_playback_bundle.build_bundle(motion, root / "bundles" / f"dance_{version}")
        for version, motion in ROBOT_VERSIONS.items()
    }

    def run(name: str):
        stage = Stage(root / name, bundles)
        try:
            return SCENARIOS[name](stage)
        except Exception as error:
            raise AssertionError(f"scenario {name}: {type(error).__name__}: {error}\n{stage.output()}") from error
        finally:
            stage.close()

    with concurrent.futures.ThreadPoolExecutor(len(SCENARIOS)) as pool:
        futures = {name: pool.submit(run, name) for name in SCENARIOS}
    return lambda name: futures[name].result()


def test_check_is_a_dry_run_on_the_robot(scenarios):
    seen = scenarios("show")
    idle = seen["idle"]["left"]
    assert (idle["state"], idle["controller"], idle["enable_motion"], idle["last_result"]) == ("IDLE", True, True, None)
    assert (idle["config"]["mode"], idle["config"]["model_version"]) == ("playback", "v1.2")
    check = seen["check"]
    assert (check["kind"], check["outcome"], check["exit_code"], check["mode"]) == ("check", "completed", 0, "dry-run")
    # a check starts at once, runs its 0.6 s and sends nothing
    assert check["schedule"] is None and check["summary"]["steps"] == 60 and check["summary"]["send_time_ms"] is None
    # what the console shows of the robot before a show
    assert check["hottest_joint"] == {"name": "head_1", "temperature": 42.5}
    assert check["battery_voltage"] == {"min": 52.0, "max": 52.0} and check["last_odometry"] == [0.0, 0.0, 0.0]
    assert seen["after_check"]["state"] == "IDLE" and seen["after_check"]["child"]["alive"] is False


def test_two_robots_dance_at_the_scheduled_time(scenarios):
    seen = scenarios("show")
    ready = seen["ready"]
    assert ready["left"]["state"] == ready["right"]["state"] == "READY"
    # the robot that moves was asked its start question; the rehearsing one waits in its gate
    assert ready["left"]["question"]["kind"] == "start"
    assert ready["left"]["question"]["text"].startswith("Start the playback of 0.6 s at speed 1?")
    assert ready["right"]["question"] == {"kind": "go", "text": "Waiting for the start time."}
    assert (ready["right"]["config"]["mode"], ready["right"]["config"]["model_version"]) == ("dry-run", "v1.3")
    assert ready["right"]["enable_motion"] is False
    for name in ("left", "right"):
        assert seen["countdown"][name]["start_time"] == seen["start_time"]
        assert seen["states"][name][-3:] == ["COUNTDOWN", "DANCING", "DONE"]
        result = seen["done"][name]["last_result"]
        assert (result["kind"], result["outcome"], result["exit_code"]) == ("show", "completed", 0), result
        assert result["summary"]["steps"] == 60 and result["stop_cause"] is None and result["killed"] is False
        schedule = result["schedule"]
        # both took the one start time, and each began its first step right after it
        assert schedule["start_time_s"] == seen["start_time"]
        assert (schedule["show_id"], schedule["agent"], schedule["console"]) == ("show-7", name, name)
        assert 0.0 <= schedule["step0_delay_s"] <= 0.5
        assert seen["gone"][name] is True
        [record] = [run for run in seen["records"][name] if run["schedule"] is not None]
        assert record["schedule"] == schedule and record["outcome"]["result"] == "completed"
    left, right = (seen["done"][name]["last_result"] for name in ("left", "right"))
    assert 0.0 < left["schedule"]["stream_opened_before_s"] < 0.1 and left["mode"] == "playback"
    assert left["summary"]["send_time_ms"] is not None and left["parameters_not_restored"] == []
    assert left["last_odometry"] != [0.0, 0.0, 0.0]
    # the rehearsal opened no stream and sent nothing
    assert right["schedule"]["stream_opened_before_s"] is None and right["mode"] == "dry-run"
    assert right["summary"]["send_time_ms"] is None
    assert seen["agents_alive"] is True


def test_go_is_taken_once(scenarios):
    status, reply = scenarios("show")["second_go"]
    assert (status, reply["error"]) == (409, "wrong_state") and reply["status"]["state"] == "COUNTDOWN"


def assert_stopped(seen: dict, state: str) -> dict:
    """The run ended as interrupted, through its normal shutdown, and its process is gone."""
    assert seen["alive_before"] is True and seen["before"]["state"] == state
    status, reply = seen["stop"]
    assert status == 200 and reply["child"]["stop_cause"] == "operator_stop"
    result = seen["done"]["last_result"]
    assert (result["outcome"], result["reason"], result["exit_code"]) == ("interrupted", "interrupted", 130), result
    assert (result["stop_cause"], result["state_at_end"], result["killed"]) == ("operator_stop", state, False)
    assert result["parameters_not_restored"] == [] and result["cleanup_errors"] == []
    assert seen["gone"] is True and seen["seconds"] < protocol.STOP_REPORT_AFTER
    [record] = seen["records"]
    assert record["outcome"] == {"result": "interrupted", "reason": "interrupted"}
    assert (
        f"stop (operator_stop): SIGTERM to the dance process {seen['before']['child']['pid']} in state {state}"
        in seen["log"]
    )
    assert "stop from a console without a session at 127.0.0.1" in seen["log"]
    return result


def test_stop_during_the_posture_move(scenarios):
    seen = scenarios("stop_posture")
    result = assert_stopped(seen, "PREPARING")
    assert result["summary"]["steps"] == 0 and result["schedule"] is None
    # the posture move was cancelled, not left to run out
    assert seen["records"][0]["controller_idle_after_cancel"] is True


def test_stop_while_the_dance_process_waits_for_its_start_time(scenarios):
    """SIGTERM reaches a process that is blocked in its read: the run ends as interrupted, not hung."""
    seen = scenarios("stop_ready")
    result = assert_stopped(seen, "READY")
    assert result["summary"]["steps"] == 0 and result["schedule"] is None
    assert seen["before"]["question"]["kind"] == "start"


def test_dance_process_started_by_a_request_outlives_that_request(scenarios):
    """The Prepare came on a connection of its own, which was closed once the robot was ready: the thread that
    served it ended then, and the process lives on, because the agent's main thread started it. (Started by the
    request's thread, it is ended by the kernel at that moment: interrupted, with no stop cause.)"""
    seen = scenarios("stop_ready")
    assert seen["before"]["state"] == "READY" and seen["before"]["child"]["alive"] is True
    # watched for the time a process takes to end on the kernel's signal, and longer
    assert seen["settled"] >= SETTLE and len(seen["after_close"]) >= 5
    assert set(seen["after_close"]) == {("READY", True, True)}
    assert seen["alive_before"] is True
    # what ended it afterwards was the operator's stop, in READY
    result = seen["done"]["last_result"]
    assert (result["stop_cause"], result["state_at_end"]) == ("operator_stop", "READY")


def test_stop_signed_for_another_robot_does_not_stop_this_one(scenarios):
    """Every robot holds the same key; a console whose preset names this robot differently cannot stop it."""
    seen = scenarios("stop_ready")
    status, reply = seen["before"]["stop_for_another_robot"]
    assert (status, reply["error"]) == (401, "bad_mac")
    # it was sent before the robot was watched for 2.5 s: the robot stayed ready, its process alive
    assert set(seen["after_close"]) == {("READY", True, True)}
    assert seen["log"].count("stop from a console without a session") == 1


def test_second_console_of_a_busy_agent_is_a_viewer(scenarios):
    controller, (status, reply) = scenarios("stop_ready")["before"]["viewer"]
    assert controller is False and (status, reply["error"]) == (403, "not_controller")


def test_dance_process_loads_no_http_module(scenarios):
    modules = (scenarios("stop_ready")["directory"] / "modules.txt").read_text().split()
    assert "run_dance" in modules and "rby1_reach_runtime.show_operator" in modules and "show_agent" in modules
    assert [name for name in modules if name in ("rby1_reach_runtime.show_http", "http.server", "socketserver")] == []


def test_stop_during_the_countdown(scenarios):
    seen = scenarios("stop_countdown")
    result = assert_stopped(seen, "COUNTDOWN")
    # the start time was taken and never reached: no stream, no step
    assert result["schedule"]["start_time_s"] == seen["before"]["go_time"]
    assert result["schedule"]["step0_delay_s"] is None and result["schedule"]["stream_opened_before_s"] is None
    assert result["summary"]["steps"] == 0


def test_stop_during_the_dance(scenarios):
    seen = scenarios("stop_dance")
    result = assert_stopped(seen, "DANCING")
    assert 0 < result["summary"]["steps"] < 800
    assert result["schedule"]["step0_delay_s"] is not None
    assert seen["records"][0]["controller_idle_after_cancel"] is True


@pytest.mark.parametrize("scenario, state", [("signals_posture", "PREPARING"), ("signals_dance", "DANCING")])
def test_dance_process_that_gets_its_stop_signal_again_shuts_down_as_after_one(scenarios, scenario, state):
    """An agent's stop can reach the dance process more than once: from the request thread, when the main thread
    did not take the stop within STOP_COMMAND_TIMEOUT, and from the main thread once that is back. Every signal
    after the first must change nothing: the robot is stopped, its parameters are restored, the record is
    written and the result arrives."""
    seen = scenarios(scenario)
    # the process was there for the first of the further signals at least
    assert seen["signals_again"][0] is True and sum(seen["signals_again"]) >= 2, seen["signals_again"]
    result = assert_stopped(seen, state)
    [record] = seen["records"]
    assert record["controller_idle_after_cancel"] is True and record["parameters_not_restored"] == []
    assert result["errors"] == [] and "Traceback" not in seen["log"]


def test_console_that_falls_silent_during_the_prepare_stops_the_posture_move(scenarios):
    """agent/SUP-2: the posture move used to run to its end (here 20 s) with nobody at the page able to stop it."""
    seen = scenarios("prepare_lost")
    assert (seen["before"]["state"], seen["before"]["on_link_loss"]) == ("PREPARING", "continue")
    result = seen["done"]["last_result"]
    assert (result["outcome"], result["stop_cause"], result["state_at_end"]) == (
        "interrupted",
        "link_loss",
        "PREPARING",
    ), result
    assert result["summary"]["steps"] == 0 and seen["gone"] is True and "READY" not in seen["states"]
    # after the link-loss timeout, and long before the move would have ended by itself
    timeout = protocol.LINK_LOSS_TIMEOUT_DEFAULT
    assert timeout - 1.0 < seen["seconds"] < timeout + protocol.STOP_REPORT_AFTER < LONG_POSTURE
    [record] = seen["records"]
    assert record["outcome"] == {"result": "interrupted", "reason": "interrupted"}
    # the move was cancelled and the parameters were put back, as after an operator's stop
    assert record["controller_idle_after_cancel"] is True and record["parameters_not_restored"] == []
    assert "during the Prepare" in seen["log"] and "stop (link_loss)" in seen["log"]


def test_agent_raises_its_soft_limit_of_open_files(scenarios):
    seen = scenarios("console_lost")
    soft, hard = seen["open_file_limits"]
    assert soft == min(hard, show_http.OPEN_FILE_LIMIT) and soft > LOW_OPEN_FILES
    assert f"open files: at most {soft}" in seen["log"]


def test_console_that_falls_silent_during_the_countdown_stops_the_start(scenarios):
    seen = scenarios("console_lost")
    result = seen["done"]["last_result"]
    assert (result["outcome"], result["stop_cause"], result["state_at_end"]) == (
        "interrupted",
        "link_loss",
        "COUNTDOWN",
    )
    assert result["summary"]["steps"] == 0 and seen["gone"] is True
    # within the silence limit, the stop and the shutdown; long before the start time would have passed unnoticed
    assert seen["seconds"] < protocol.PRE_START_SILENCE_LIMIT + protocol.STOP_REPORT_AFTER
    assert "before the start" in seen["log"] and "stop (link_loss)" in seen["log"]


def test_killing_the_agent_ends_its_dance_process(scenarios):
    seen = scenarios("agent_killed")
    assert seen["gone"] is True and seen["seconds"] < protocol.STOP_KILL_AFTER
    # not just ended: stopped the runtime's way, with its record
    [record] = seen["records"]
    # the dance process waits for its start time; the agent's end reaches it as the kernel's signal or as the
    # closed pipe (the start question answered with no), whichever it meets first
    assert record["outcome"] in (
        {"result": "interrupted", "reason": "interrupted"},
        {"result": "declined", "reason": "playback declined"},
    )
    assert record["parameters_not_restored"] == []


def test_ending_the_agent_stops_the_dance_and_waits_for_it(scenarios):
    seen = scenarios("agent_ended")
    assert seen["exit_code"] == 130 and seen["gone"] is True
    [record] = seen["records"]
    assert record["outcome"] == {"result": "interrupted", "reason": "interrupted"}
    assert 0 < record["summary"]["steps"] < 800 and record["controller_idle_after_cancel"] is True
    log = seen["log"]
    assert "signal SIGTERM: stopping" in log and "stop (agent_exit): SIGTERM to the dance process" in log
    assert log.index("stopped by agent_exit): interrupted") > log.index("signal SIGTERM: stopping")


def test_check_that_was_held_back_on_the_way_is_refused_by_the_agent(scenarios):
    seen = scenarios("held_back")
    status, reply = seen["late"]
    assert (status, reply["error"]) == (409, "stale") and re.fullmatch(r"[0-9a-f]{32}", reply["challenge"])
    after = seen["after_late"]
    assert (after["state"], after["child"]["alive"], after["last_result"]) == ("IDLE", False, None)
    # the same Check, signed with a challenge of the last 2 s, is carried out
    assert seen["prompt"][0] == 200 and seen["log"].count("check: dance process") == 1
    assert (seen["check"]["kind"], seen["check"]["outcome"]) == ("check", "completed")


def test_robot_of_another_hardware_version_never_gets_ready(scenarios):
    seen = scenarios("wrong_version")
    for result, kind in ((seen["check"], "check"), (seen["done"]["last_result"], "show")):
        assert (result["kind"], result["outcome"], result["exit_code"]) == (kind, None, 1)
        [error] = result["errors"]
        assert "The bundle is for hardware version v1.2, the robot at fake:50051 is v1.3" in error
        assert result["message"] == error
        # a run that left no record says why: the runtime's error line, without its first word
        assert error == f"error: {result['reason']}" and result["reason"].startswith("The bundle is for")
    assert "READY" not in seen["states"] and seen["states"][-2:] == ["PREPARING", "DONE"]
