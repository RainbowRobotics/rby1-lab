#!/usr/bin/env python3
# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Show agent: runs on a robot's user PC and lets the show console start that robot's dance at a set time.

One agent per robot. The dance itself is fixed here, at the robot: everything after ``--`` is the options of
``run_dance.py`` (bundle, address, mode, speed, stage, thresholds), and a typed ``yes`` covers them. The console on
the operator PC (``show_console.py``) can only check, prepare, arm, start and stop that dance; no option, bundle or
address is taken from the network, and every request must be signed with the shared key file for this agent's
``--name``: a console whose preset names the robot differently can neither command nor stop it. See RUNBOOK.md,
section "Dance".

.. code-block:: bash

    # a rehearsal: connects and computes every command, sends nothing (no --enable-motion: every run is a dry run)
    python3 show_agent.py --name left --key show.key -- \\
        --bundle bundles/<name> --address 192.168.30.1:50051 --mode control --stage-half-size 2 3
    # the show: the same line with --enable-motion; asks for a typed yes
    python3 show_agent.py --name left --key show.key --enable-motion -- \\
        --bundle bundles/<name> --address 192.168.30.1:50051 --mode control --stage-half-size 2 3

Each Check and each Prepare of the console starts one dance process (this program with ``--dance-child``, which
calls ``run_dance.main`` with an operator that talks to the agent over two pipes). The agent answers the process's
questions (the posture move by the console's Prepare, the bring-up only with ``--allow-bring-up``), hands it the
start time of the console's GO and stops it with SIGTERM, the signal ``run_dance.py`` ends a run with. The agent
enforces the rules of a show itself (:mod:`rby1_reach_runtime.show_supervisor`): an arm expires, takes one GO, and
a controller that falls silent disarms the robot, stops a Prepare (its posture move) and a countdown and, unless
``--on-link-loss continue``, stops the dance. A Prepare, a Check, an arm and a GO are followed only when they carry
a challenge this agent issued in the last 2 s (it is in every answer), so one that was held back on the way is
refused; a heartbeat without such a challenge is refused too and shows the console alive no later than the
moment its challenge ran out. Every answer to a request that was signed for this agent is signed in turn, so
nobody on the way can answer in the agent's place. A console that speaks another version of the protocol is
refused in everything but its stop; the version is part of what a request and an answer sign, so a request whose
version header was changed on the way is one nobody signed (401). Ctrl-C, ``kill`` and a closed terminal stop the
dance process, wait for its end and then end the agent, also under ``nohup`` (keep an agent in ``tmux`` or
``screen``); a dance process whose agent is gone is ended by the kernel.

The web STOP is not an emergency stop: a person stands at the emergency stop of every robot.

Exit codes: 0 never (the agent runs until it is told to end), 130 ended by a signal, 2 a usage error (also dance
options the dance process would refuse, such as ``--speed-scale 0`` or ``--max-start-delay nan``), 1 anything else
(no typed yes, a bundle or key file that cannot be read, a port that is taken).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import queue
import signal
import sys
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import run_dance
from rby1_reach_runtime.show_protocol import (
    AGENT_ARMED,
    AGENT_FREE_STATES,
    AGENT_PORT,
    ERROR_MALFORMED,
    FIELD_CHALLENGE,
    FIELD_CONTROLLER,
    FIELD_ERROR,
    FIELD_MESSAGE,
    FIELD_SESSION,
    FIELD_STATUS,
    LINK_LOSS_TIMEOUT_DEFAULT,
    MAX_REQUEST_BYTES,
    ON_LINK_LOSS_CHOICES,
    ON_LINK_LOSS_CONTINUE,
    ON_LINK_LOSS_STOP,
    PATH_ARM,
    PATH_CANCEL,
    PATH_CHECK,
    PATH_DISARM,
    PATH_GO,
    PATH_HEARTBEAT,
    PATH_PREPARE,
    PATH_SESSION,
    PATH_STATUS,
    PATH_STOP,
    PATH_TIME,
    QUERY_TIME_NONCE,
    READY_TIMEOUT_DEFAULT,
    STOP_AGENT_EXIT,
    STOP_OPERATOR,
    KeyFileError,
    ProtocolError,
    RequestVerifier,
    StaleChallengeError,
    check_agent_name,
    load_key,
    stop_mark,
)
from rby1_reach_runtime.show_supervisor import (
    FIELD_CONFIRMED,
    FIELD_GO,
    FIELD_INFO,
    FIELD_SHOW_ID,
    FIELD_TIME,
    KIND_CHECK,
    REFUSED_BUSY,
    REFUSED_EXIT,
    REFUSED_INTERNAL,
    REFUSED_NOT_CONFIRMED,
    REFUSED_PROCESS,
    AgentSettings,
    PipeChild,
    Supervisor,
)

# Nothing imported here loads NumPy before run_dance does: run_dance limits the BLAS threads first, and the dance
# process is this program too. The HTTP helpers are imported where the agent itself needs them (_serve): the
# dance process never loads them, and a test holds it to that.

CHILD_FLAG = "--dance-child"
"""First argument of a dance process: ``--dance-child <fd-in> <fd-out> [...] -- <run_dance.py options>``."""
CHECK_DURATION = 2.0
"""Length of the dry run of a Check [s]: long enough to connect, compare the hardware version, read states and
time the control steps."""


class DanceOptionError(ValueError):
    """Dance options no dance process would take: a usage error of the agent's command line (exit code 2)."""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Show agent on a robot's user PC: lets the show console check, prepare, start and stop the"
        " dance that is fixed on this command line.",
        usage="show_agent.py --name NAME --key FILE [options] -- <run_dance.py options>",
        epilog="Everything after '--' is the options of run_dance.py (see run_dance.py --help), without --yes and"
        " --audio: the questions are answered through the console, and the console plays the music.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--name", required=True, help="Name of this robot in the show, as the show preset has it.")
    parser.add_argument(
        "--key",
        required=True,
        metavar="FILE",
        help="Key file shared with the console (show_console.py --new-key FILE).",
    )
    parser.add_argument(
        "--listen",
        default=f"0.0.0.0:{AGENT_PORT}",
        metavar="HOST:PORT",
        help="Address and port the console reaches this agent at; port 0 takes a free one.",
    )
    parser.add_argument(
        "--enable-motion",
        action="store_true",
        help="Allow the dance to move the robot (asks for a typed yes). Without it every run is a dry run: a full"
        " rehearsal that sends nothing.",
    )
    parser.add_argument(
        "--allow-bring-up",
        action="store_true",
        help="Answer the bring-up question (power, servo, control manager) with yes; the dance options need"
        " --bring-up for it to be asked. Without this option it is answered with no.",
    )
    parser.add_argument(
        "--on-link-loss",
        choices=ON_LINK_LOSS_CHOICES,
        default=ON_LINK_LOSS_STOP,
        help="What a dancing robot does when the console falls silent. The option is about the dance only: a"
        " silent console always stops a Prepare (the posture move) and a countdown and takes an arm back.",
    )
    parser.add_argument(
        "--link-loss-timeout",
        type=float,
        default=LINK_LOSS_TIMEOUT_DEFAULT,
        help="[s] Silence of the console after which a dancing robot, and one that is being prepared, is stopped.",
    )
    parser.add_argument(
        "--ready-timeout",
        type=float,
        default=READY_TIMEOUT_DEFAULT,
        help="[s] Longest wait of a prepared robot for its GO; the start is called off then.",
    )
    parser.add_argument("--log-dir", default="runs/show_agent", help="Directory of the agent's own log.")
    return parser


def split_arguments(argv: Sequence[str]) -> tuple[list[str], list[str] | None]:
    """The agent's own arguments and those after the first ``--`` (None without one)."""
    argv = list(argv)
    if "--" not in argv:
        return argv, None
    index = argv.index("--")
    return argv[:index], argv[index + 1 :]


def resolve_dance_arguments(dance_argv: Sequence[str], enable_motion: bool) -> tuple[list[str], list[str], str]:
    """The ``run_dance.py`` arguments of a show's dance process, those of a check, and a note on what was changed
    (empty when nothing was), from what follows ``--``.

    Raises ``ValueError`` for options an agent does not take: ``--yes`` (the questions are answered through the
    console), the music options (the console plays the music) and ``--enable-motion`` (it is the agent's option,
    before the ``--``). A command line ``run_dance.py`` itself refuses ends the program as it does there. Without
    ``enable_motion`` the show's process runs ``--mode dry-run`` whatever mode was given.
    """
    dance_argv = list(dance_argv)
    parsed = run_dance.build_parser().parse_args(dance_argv)
    if parsed.yes:
        raise ValueError("--yes skips every confirmation; an agent's questions are answered through the console.")
    # by what was typed as well as by what it parsed to: a music option at its default value is still one
    if parsed.audio is not None or any(token.split("=")[0].startswith("--audio") for token in dance_argv):
        raise ValueError("the music of a show is played by the console: leave out --audio and its options.")
    if parsed.enable_motion and not enable_motion:
        raise ValueError("--enable-motion is an option of the agent: put it before the '--' (it asks for a typed yes).")
    show_argv, note = list(dance_argv), ""
    if not enable_motion:
        # the later option wins
        show_argv += ["--mode", "dry-run"]
        if parsed.mode != "dry-run":
            note = f"no --enable-motion: mode '{parsed.mode}' runs as a dry run; nothing is sent to the robot"
    elif not parsed.enable_motion:
        show_argv += ["--enable-motion"]
    # not given, or hold's 0 (its word for the default length): a dry run has no such word
    duration = min(parsed.duration or CHECK_DURATION, CHECK_DURATION)
    # written so that it reads back as the same number: a rounded one may be another count of control steps
    check_argv = [*dance_argv, "--mode", "dry-run", "--duration", repr(float(duration))]
    return show_argv, check_argv, note


def check_dance_options(args: argparse.Namespace, contract) -> None:
    """Raise :class:`DanceOptionError` for options the dance process of ``args`` would refuse. ``contract`` is
    the bundle of ``args``.

    It is the runtime's own check, ``DanceSession.check_options``, the one ``run_dance.py`` runs before it
    connects, asked of a session that is connected to nothing: a rule of the runtime is the agent's rule without
    being written twice, and the agent has none besides. What loading the motion raises is passed on as it is.
    """
    io = run_dance.DanceRobotIO(
        None, args.address, contract, robot_model=args.robot_model, robot_model_version=args.robot_model_version
    )
    # The bundle's policy entry stands in for the loaded policy: the check asks only whether there is one, and
    # loading it needs its backend, which is the dance process's to find. The start gate is there because every
    # dance process of an agent has one.
    has_policy = contract.policy is not None and bool(contract.policy.files)
    session = run_dance.DanceSession(
        io, contract, contract.policy if has_policy else None, args.log_dir, start_gate=lambda: None
    )
    try:
        session.check_options(run_dance.dance_options(args), state_rate=args.state_rate)
    except ValueError as error:
        raise DanceOptionError(str(error)) from None


def describe_dance(show_argv: Sequence[str], check_argv: Sequence[str] | None = None) -> dict:
    """The ``config`` block of the agent's status: what this agent runs, from the bundle (read without the SDK)
    and the resolved options. Raises what loading the bundle raises (``ContractError``, ``OSError``,
    ``ValueError``) and :class:`DanceOptionError` for options the dance process would refuse
    (:func:`check_dance_options`), those of a Check (``check_argv``) included.

    So the person at the robot is not asked a yes for a run that cannot exist, and no agent serves whose every
    Check and Prepare would end in the dance process's usage error.
    """
    parser = run_dance.build_parser()
    args = parser.parse_args(list(show_argv))
    contract = run_dance.load_dance_contract(args.bundle)
    motion = contract.load_motion()
    if args.mode == "control" and (contract.policy is None or not contract.policy.files):
        raise ValueError("Mode 'control' needs a bundle with a policy.")
    check_dance_options(args, contract)
    if check_argv is not None:
        try:
            check_dance_options(parser.parse_args(list(check_argv)), contract)
        except DanceOptionError as error:
            raise DanceOptionError(f"the Check of these options ({' '.join(check_argv)}) cannot run: {error}") from None
    # as the runtime counts it; the check above left only a length that is more than 0 and ends
    if args.mode == "hold":
        run_duration = args.duration or 3.0
    else:
        rest = (motion.duration - args.start_time) / args.speed_scale
        run_duration = rest if args.duration is None else min(args.duration, rest)
    return {
        "bundle": contract.directory.name,
        "bundle_directory": str(contract.directory),
        "contract_sha256": contract.sha256,
        "task": contract.task,
        "robot_model": (args.robot_model or contract.robot_model).upper(),
        "model_version": contract.robot_model_version,
        "robot_model_version_stated": args.robot_model_version,
        "mode": args.mode,
        "speed_scale": args.speed_scale,
        "start_time": args.start_time,
        "use_base": not args.no_base,
        "stage_half_size": [float(value) for value in args.stage_half_size],
        "motion_duration_s": float(motion.duration),
        "run_duration_s": float(run_duration),
    }


def confirm(question: str) -> bool:
    try:
        return input(f"{question} Type 'yes' to continue: ").strip() == "yes"
    except (EOFError, RuntimeError, OSError):
        # no one can answer (input from /dev/null, a closed terminal; a stdin that was closed before the start
        # raises RuntimeError, one that fails to read OSError): nothing moves without a yes
        return False


class AgentLog:
    """The agent's log: every line on the terminal and in a file of its own, from any thread.

    A line is only queued; a thread of its own writes it. The agent's main thread, which watches the dance process
    and its deadlines, must never wait for a terminal that someone paused or a disk that is slow. Lines beyond a
    full queue are dropped and counted.
    """

    def __init__(self, directory: Path, name: str):
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / f"{time.strftime('%Y%m%d_%H%M%S')}_{name}.log"
        self._file = open(self.path, "a", encoding="utf-8")  # noqa: SIM115 - open as long as the agent runs
        self._lines: queue.Queue[tuple[str, str] | None] = queue.Queue(maxsize=2000)
        self.dropped = 0
        self._thread = threading.Thread(target=self._write, name="show-agent-log", daemon=True)
        self._thread.start()

    def __call__(self, line: str) -> None:
        try:
            self._lines.put_nowait((time.strftime("%Y-%m-%dT%H:%M:%S"), line))
        except queue.Full:
            self.dropped += 1

    def close(self, timeout: float = 2.0) -> None:
        """Write what is queued, waiting up to ``timeout`` [s], and close the file."""
        with contextlib.suppress(queue.Full):
            self._lines.put_nowait(None)
        self._thread.join(timeout)
        if not self._thread.is_alive():
            with contextlib.suppress(OSError, ValueError):
                self._file.close()

    def _write(self) -> None:
        while (entry := self._lines.get()) is not None:
            stamp, line = entry
            # a terminal that closed must not keep the line out of the file, nor the other way round
            with contextlib.suppress(OSError, ValueError):
                print(f"{stamp[11:]} {line}", flush=True)
            with contextlib.suppress(OSError, ValueError):
                self._file.write(f"{stamp} {line}\n")
                self._file.flush()


class AgentApi:
    """The agent's HTTP API: checks every request's signature and passes commands to the supervisor.

    Handlers run on the server's request threads. They never touch the dance process: a command is queued for the
    agent's main thread (``Supervisor.submit``) and the status is the supervisor's published snapshot.

    No handler signs its answer: :meth:`install` gives the server one function that writes the agent's protocol
    version into every answer and signs every answer to a request whose signature was right
    (:meth:`answer_headers`), the refusals and the errors included.
    """

    def __init__(self, supervisor, verifier: RequestVerifier, log: Callable[[str], None], now=time.monotonic):
        self._supervisor = supervisor
        self._verifier = verifier
        self._log = log
        self._now = now

    def install(self, server) -> None:
        """Add the API's routes to a ``show_http.JsonHttpServer`` and have it sign the answers."""
        server.answer_headers = self.answer_headers
        for method, path, handler in (
            ("GET", PATH_TIME, self.time),
            ("POST", PATH_SESSION, self.session),
            ("POST", PATH_HEARTBEAT, self.heartbeat),
            ("GET", PATH_STATUS, self.status),
            ("POST", PATH_CHECK, self._command("check", lambda message: {})),
            ("POST", PATH_PREPARE, self._command("prepare", _prepare_arguments)),
            ("POST", PATH_ARM, self._command("arm", lambda message: {"show_id": message.get(FIELD_SHOW_ID)})),
            ("POST", PATH_GO, self._command("go", _go_arguments)),
            ("POST", PATH_DISARM, self._command("disarm", lambda message: {})),
            ("POST", PATH_CANCEL, self._command("cancel", lambda message: {})),
            ("POST", PATH_STOP, self.stop),
        ):
            server.route(method, path, self._refusing(handler))

    def answer_headers(self, request, status: int, body: bytes) -> dict:
        """The protocol headers of the answer (``status``, ``body`` as sent) to ``request``: this agent's
        protocol version, and for a request that was signed for this agent the MAC that signs the answer, that
        version included. A console takes an answer without that MAC for no answer."""
        return self._verifier.answer_headers(
            request.method, request.target, request.headers, request.body, status, body
        )

    def time(self, request):
        """The clock exchange ``GET /time?n=<nonce>``: two readings of ``time.monotonic``, signed for this agent's
        name, the request's nonce and the protocol version the answer states. The request needs no signature; the
        console drops an answer whose MAC is missing or wrong, so nobody on the way can shift the readings. The MAC
        is computed after the second reading: the time it takes counts as travel time of the answer."""
        received = self._now()
        return 200, self._verifier.signed_time_reply(request.query.get(QUERY_TIME_NONCE), received, self._now()), None

    def session(self, request):
        idle = self._supervisor.status()["state"] in AGENT_FREE_STATES
        who = self._verifier.open_session(
            request.method, request.target, request.headers, request.body, agent_idle=idle
        )
        self._log(f"session from {request.client[0]}: {'controller' if who.controller else 'viewer'}")
        return 200, self._fresh({**self._status(who.controller), FIELD_SESSION: who.session}), None

    def heartbeat(self, request):
        try:
            who = self._verify(request)
        except StaleChallengeError as error:
            # A heartbeat without a challenge of the last 2 s: it showed the console alive up to the end of its
            # challenge at most, and the GO it may repeat is not taken from it. The refusal brings the challenge
            # for the next heartbeat, and the status with it: on a link that loses answers this one may be the
            # first the console gets in seconds, and it must not take its agent for gone.
            if error.sender is None:
                raise
            return error.status, {**error.reply(), FIELD_STATUS: self._status(error.sender.controller)}, None
        if who.controller:
            repeated = _rebroadcast_message(request.body)
            status = self._supervisor.status()
            # only a robot that is armed for that show and has no start time yet has anything to take from it
            if repeated is not None and status["state"] == AGENT_ARMED and status["show_id"] == repeated[FIELD_SHOW_ID]:
                # the mark is that of the GO it repeats: a GO made before a stop stays one made before it
                self._supervisor.submit("rebroadcast", mark=stop_mark(repeated), **_go_arguments(repeated))
        return 200, self._fresh(self._status(who.controller)), None

    def status(self, request):
        """``GET /status`` of a session: a signed request like any other, so its answer is signed for it."""
        return 200, self._fresh(self._status(self._verify(request).controller)), None

    def stop(self, request):
        who = self._verifier.verify_stop(request.method, request.target, request.headers, request.body)
        sender = "the controller" if who.controller else "a viewer" if who.session else "a console without a session"
        self._log(f"stop from {sender} at {request.client[0]}")
        reply = self._supervisor.submit("stop", cause=STOP_OPERATOR, mark=stop_mark(request.body))
        return self._answer(reply, who.controller)

    def _command(self, name: str, arguments: Callable[[dict], dict]):
        def handler(request):
            self._verify(request, controller_only=True)
            message = request.json()
            return self._answer(self._supervisor.submit(name, mark=stop_mark(message), **arguments(message)), True)

        return handler

    def _verify(self, request, controller_only: bool = False):
        # the verifier also refuses a Check, Prepare, Arm, GO or heartbeat whose body carries no challenge of the
        # last 2 s
        return self._verifier.verify(
            request.method, request.target, request.headers, request.body, controller_only=controller_only
        )

    @staticmethod
    def _refusing(handler):
        def guarded(request):
            try:
                return handler(request)
            except ProtocolError as error:
                return error.status, error.reply(), None

        return guarded

    def _status(self, controller: bool) -> dict:
        status = dict(self._supervisor.status())
        status[FIELD_CONTROLLER] = controller
        # the newest value: the snapshot's is as old as the main thread's last look
        status["heartbeat_age"] = self._verifier.heartbeat_age()
        return status

    def _fresh(self, answer: dict) -> dict:
        """``answer`` with the agent's newest challenge at its top level, where a console looks for it: the next
        Check, Prepare, Arm, GO or session request must carry one that is at most 2 s old."""
        answer[FIELD_CHALLENGE] = self._verifier.challenge()
        return answer

    def _answer(self, reply, controller: bool):
        status = self._status(controller)
        if reply.ok:
            return 200, self._fresh(status), None
        return (
            _REFUSAL_STATUS.get(reply.code, 409),
            self._fresh({FIELD_ERROR: reply.code, FIELD_MESSAGE: reply.message, FIELD_STATUS: status}),
            None,
        )


_REFUSAL_STATUS = {
    ERROR_MALFORMED: 400,
    REFUSED_NOT_CONFIRMED: 400,
    REFUSED_PROCESS: 500,
    REFUSED_INTERNAL: 500,
    REFUSED_BUSY: 503,
    REFUSED_EXIT: 503,
}
# HTTP status of a refused command by its code; every other refusal is 409: the command does not fit the agent's
# state


def _prepare_arguments(message: dict) -> dict:
    return {"confirmed": message.get(FIELD_CONFIRMED) is True}


def _go_arguments(message: dict) -> dict:
    return {
        "show_id": message.get(FIELD_SHOW_ID),
        "start_time": message.get(FIELD_TIME),
        "info": message.get(FIELD_INFO),
    }


def _rebroadcast_message(body: bytes) -> dict | None:
    """The GO a heartbeat repeats, or None for a heartbeat without one. It is the body of ``POST /go``, under the
    key ``go`` or at the top level."""
    try:
        message = json.loads(body) if body else None
    except ValueError:
        return None
    if isinstance(message, dict) and isinstance(message.get(FIELD_GO), dict):
        message = message[FIELD_GO]
    if not isinstance(message, dict) or FIELD_SHOW_ID not in message or FIELD_TIME not in message:
        return None
    return message


def parse_listen(text: str) -> tuple[str, int]:
    """``(host, port)`` of ``--listen``; ``ValueError`` otherwise. Port 0 lets the system pick a free port."""
    host, separator, port = text.strip().rpartition(":")
    if not separator or not host or not port.isascii() or not port.isdigit() or int(port) > 65535:
        raise ValueError(f"--listen must be HOST:PORT, not {text!r}.")
    return host, int(port)


def main(argv: Sequence[str] | None = None, child_command: Sequence[str] | None = None) -> int:
    """Run the agent until a signal ends it; returns the exit code.

    Args:
        argv: The command line without the program name; ``sys.argv`` by default.
        child_command: The program that is run as the dance process, in place of this file with this Python: the
            tests give one that connects to a fake robot. It gets the arguments from ``--dance-child`` on.
    """
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == CHILD_FLAG:
        return dance_child_main(argv[1:])
    own_argv, dance_argv = split_arguments(argv)
    parser = build_parser()
    args = parser.parse_args(own_argv)
    if dance_argv is None:
        parser.error("the options of run_dance.py follow a '--' (see the examples at the top of this file)")
    try:
        try:
            # the name is part of what every request is signed for: the protocol's rule is the rule
            check_agent_name(args.name)
        except ValueError:
            raise ValueError(
                "--name must be 1 to 64 letters, digits, '_', '-' or '.', the first of them not '-' or '.'."
            ) from None
        host, port = parse_listen(args.listen)
        for name in ("link_loss_timeout", "ready_timeout"):
            if not 0.0 < getattr(args, name) < math.inf:
                raise ValueError(f"--{name.replace('_', '-')} must be more than 0 and finite.")
        show_argv, check_argv, note = resolve_dance_arguments(dance_argv, args.enable_motion)
    except ValueError as error:
        print(f"error: {error}")
        return 2
    try:
        config = describe_dance(show_argv, check_argv)
        key = load_key(args.key)
    except DanceOptionError as error:
        print(f"error: {error}")
        return 2
    except (run_dance.ContractError, KeyFileError, OSError, ValueError) as error:
        print(f"error: {error}")
        return 1
    print(
        f"bundle: {config['bundle']} ({config['task']}, hardware {config['model_version']},"
        f" contract sha256 {config['contract_sha256']})"
    )
    print(f"motion: {config['motion_duration_s']:.1f} s; this run: {config['run_duration_s']:.1f} s")
    if note:
        print(note)
    print(f"dance options: {' '.join(show_argv)}")
    resolved = vars(run_dance.build_parser().parse_args(show_argv))
    print("resolved: " + ", ".join(f"{name}={value!r}" for name, value in sorted(resolved.items())))
    silent_console = (
        f"a silent console stops the dance after {args.link_loss_timeout:g} s"
        if args.on_link_loss == ON_LINK_LOSS_STOP
        else "--on-link-loss continue: THE DANCE GOES ON WHEN THE CONSOLE IS SILENT"
    )
    print(
        f"agent '{args.name}': bring-up {'allowed' if args.allow_bring_up else 'not allowed'}; no GO within"
        f" {args.ready_timeout:g} s calls a start off; a silent console stops a Prepare after"
        f" {args.link_loss_timeout:g} s; {silent_console}"
    )
    if args.enable_motion:
        try:
            agreed = confirm(
                f"A console that holds the key {args.key} can now move the robot at {resolved['address']}:"
                f" {config['mode']} of the bundle above. The web STOP is not an emergency stop."
            )
        except KeyboardInterrupt:
            print()
            return 130
        if not agreed:
            print("no 'yes': the agent does not start")
            return 1
    try:
        log = AgentLog(Path(args.log_dir), args.name)
    except OSError as error:
        print(f"error: cannot write the agent's log: {error}")
        return 1
    try:
        return _serve(args, config, key, (host, port), show_argv, check_argv, child_command, log)
    finally:
        log.close()


def _serve(args, config, key, address, show_argv, check_argv, child_command, log) -> int:
    """Listen, and run the supervisor on this (the main) thread until a signal ends the agent."""
    from rby1_reach_runtime.show_http import JsonHttpServer, raise_open_file_limit

    # before the server is made: its connections, the dance process's pipes and the log share the limit
    open_files = raise_open_file_limit()
    command = list(child_command) if child_command is not None else [sys.executable, str(Path(__file__).resolve())]
    parent = os.getpid()

    def spawn(kind: str):
        check = kind == KIND_CHECK

        def line(read_fd: int, write_fd: int) -> list[str]:
            own = [CHILD_FLAG, str(read_fd), str(write_fd), "--parent-pid", str(parent)]
            own += ["--ready-timeout", repr(float(args.ready_timeout))]
            return [*command, *own, *(["--check"] if check else []), "--", *(check_argv if check else show_argv)]

        return PipeChild.spawn(line)

    settings = AgentSettings(
        name=args.name,
        enable_motion=args.enable_motion,
        allow_bring_up=args.allow_bring_up,
        on_link_loss=args.on_link_loss,
        link_loss_timeout=args.link_loss_timeout,
        ready_timeout=args.ready_timeout,
        config=config,
    )
    verifier = RequestVerifier(key, agent=args.name)
    supervisor = Supervisor(settings, spawn, heartbeat_age=verifier.heartbeat_age, log=log)
    try:
        server = JsonHttpServer(address[0], address[1], log=log, max_body=MAX_REQUEST_BYTES)
    except OSError as error:
        print(f"error: cannot listen on {address[0]}:{address[1]}: {error}")
        return 1
    AgentApi(supervisor, verifier, log).install(server)
    received: list[int] = []
    previous = {}
    for name in ("SIGINT", "SIGTERM", "SIGHUP"):
        number = getattr(signal, name, None)
        if number is not None:
            # only noted: the loop below ends, and the dance process is stopped and waited for
            previous[number] = signal.signal(number, lambda signum, frame: received.append(signum))
    try:
        server.start()
        log(f"listening on {server.host}:{server.port} (log: {log.path})")
        if open_files is not None:
            log(f"open files: at most {open_files}")
        if args.on_link_loss == ON_LINK_LOSS_CONTINUE:
            log("warning: --on-link-loss continue: the dance goes on when the console is silent")
        supervisor.serve(lambda: bool(received))
        log(f"signal {signal.Signals(received[0]).name}: stopping")
        return 130
    finally:
        try:
            supervisor.shutdown(STOP_AGENT_EXIT)
        except BaseException:
            # the dance process must not be left behind, whatever went wrong here
            supervisor.abandon()
            raise
        finally:
            server.shutdown()
            for number, handler in previous.items():
                signal.signal(number, handler)


def build_child_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=f"show_agent.py {CHILD_FLAG}", add_help=False)
    parser.add_argument("read_fd", type=int)
    parser.add_argument("write_fd", type=int)
    parser.add_argument("--parent-pid", type=int, required=True)
    parser.add_argument("--ready-timeout", type=float, default=READY_TIMEOUT_DEFAULT)
    parser.add_argument("--check", action="store_true")
    return parser


def dance_child_main(argv: Sequence[str], sdk=None) -> int:
    """The dance process of an agent: ``run_dance.main`` with an operator on the agent's pipes.

    ``argv`` is what follows ``--dance-child``: the two file descriptors, ``--parent-pid``, ``--ready-timeout``,
    ``--check`` for a check, then ``--`` and the options of ``run_dance.py``. ``sdk`` stands in for ``rby1_sdk``.
    """
    from rby1_reach_runtime.show_operator import READY_TIMEOUT_MARGIN, PipeOperator, die_with_parent

    own_argv, dance_argv = split_arguments(argv)
    args = build_child_parser().parse_args(own_argv)
    # before anything else: a dance must not outlive the agent that can stop it
    if not die_with_parent(args.parent_pid):
        print("error: the agent that started this dance process is gone.", file=sys.stderr)
        return 1
    operator = PipeOperator(
        args.read_fd,
        args.write_fd,
        scheduled=not args.check,
        ready_timeout=args.ready_timeout + READY_TIMEOUT_MARGIN,
    )
    stopped: list[int] = []

    def stop(signum, frame) -> None:
        # While the run streams, its own handler is in place (stop_signals). This one covers the time before
        # (loading, connecting), where a stop ends the process through its clean-up, and the time after the run
        # announced its shutdown, where nothing may cut the record or the result short.
        if operator.stopping or stopped:
            return
        stopped.append(signum)
        raise KeyboardInterrupt

    for name in ("SIGINT", "SIGTERM", "SIGHUP"):
        number = getattr(signal, name, None)
        if number is not None and signal.getsignal(number) is not signal.SIG_IGN:
            signal.signal(number, stop)
    try:
        if args.check and run_dance.build_parser().parse_args(list(dance_argv or [])).mode != "dry-run":
            # a check starts at once, so it must be a run that sends nothing
            operator.report("error: a check runs --mode dry-run only.")
            operator.on_result(None, 2)
            return 2
        return run_dance.main(list(dance_argv or []), sdk=sdk, operator=operator)
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
