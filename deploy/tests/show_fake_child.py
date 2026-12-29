# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""A show agent whose dance processes run the real runtime against the fake robot, in real time, for the tests.

The agent's tests start real processes: the agent (``show_agent.main``) and, for every Check and Prepare, a dance
process that runs the real ``run_dance.main`` with the real operator on the agent's pipes. Only the robot is fake
(``fake_sdk.FakeRobot``). This file is both programs:

.. code-block:: bash

    # the agent; what follows the first "--" is the command line of show_agent.py
    python tests/show_fake_child.py agent --robot-version v1.3 -- --name left --key show.key -- --bundle ...
    # its dance process, started by that agent with the same options (never by hand)
    python tests/show_fake_child.py child --robot-version v1.3 --dance-child <fd-in> <fd-out> ...

``--robot-version`` is the hardware version the fake robot reports (v1.2 or v1.3; its model is that version's
robot description), so a bundle of the other version is refused as on a robot. ``--modules-file`` makes the dance
process write the names of the modules it loaded, for the test that keeps the HTTP helpers out of it.
``--commands-file`` makes it write what the fake robot was sent (:func:`robot_commands`), for the tests that count
the commands of a run and time the first one. ``--open-files`` lowers the agent's soft limit of open files before
the agent starts, as a login shell hands it over, for the test that the agent raises it.

The environment variable ``SHOW_FAKE_CLOCK_OFFSET`` [s] shifts ``time.monotonic`` in the agent and its dance
processes, which makes this agent a robot whose user PC has a clock of its own: a console on the same machine must
then convert its start time with the offset it measured, as it must for a real robot.

The fake robot's simulated time advances only in the clock's ``sleep``; here that clock is the real one
(:class:`RealTimeClock`), because the agent, the pipes and the start time are real.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

TESTS_DIR = Path(__file__).resolve().parent
DEPLOY_DIR = TESTS_DIR.parent
for _directory in (DEPLOY_DIR, TESTS_DIR):
    if str(_directory) not in sys.path:
        sys.path.insert(0, str(_directory))

CLOCK_OFFSET_VARIABLE = "SHOW_FAKE_CLOCK_OFFSET"
"""Environment variable: seconds added to ``time.monotonic`` in this process and, as they inherit it, in its dance
processes."""
CLOCK_OFFSET = float(os.environ.get(CLOCK_OFFSET_VARIABLE) or 0.0)
if CLOCK_OFFSET:
    _machine_monotonic = time.monotonic

    def _shifted_monotonic() -> float:
        return _machine_monotonic() + CLOCK_OFFSET

    # before the agent's modules are imported: they take time.monotonic as the default clock of their classes
    time.monotonic = _shifted_monotonic

import show_agent  # noqa: E402

URDF_DIR = DEPLOY_DIR.parent / "src/rby1_lab/assets/data/robots/rby1/urdf"
ROBOT_VERSIONS = ("v1.2", "v1.3")
"""Hardware versions the fake robot can be; each has its robot description ``rby1_m_<version>.urdf``."""
MAX_CATCH_UP = 0.1
"""Most simulated time the fake robot makes up for after a wait [s]. While the dance process waits for an answer it
does not sleep on the clock, and the robot, standing still, need not be simulated through that wait."""
HOTTEST_TEMPERATURE = 42.5
"""Temperature of the last joint in the fake robot's states [deg C]; every other joint is cooler."""
BATTERY_VOLTAGE = 52.0
"""Battery voltage in the fake robot's states [V]."""


class RealTimeClock:
    """``time.monotonic`` as the fake robot's clock: a sleep is a real sleep, after which the robots catch up."""

    def __init__(self):
        self.robots = []
        self._simulated = time.monotonic()

    @property
    def time(self) -> float:
        return time.monotonic()

    def now(self) -> float:
        return time.monotonic()

    def sleep(self, duration: float) -> None:
        from fake_sdk import CONTROL_PERIOD

        time.sleep(max(duration, 0.0))
        now = time.monotonic()
        self._simulated = max(self._simulated, now - MAX_CATCH_UP)
        while now - self._simulated >= CONTROL_PERIOD:
            self._simulated += CONTROL_PERIOD
            for robot in self.robots:
                robot.step()


def build_parser(prog: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=prog, description="Options of the fake robot.")
    parser.add_argument("--robot-version", choices=ROBOT_VERSIONS, default="v1.2")
    parser.add_argument("--modules-file", default=None)
    parser.add_argument("--commands-file", default=None)
    parser.add_argument("--open-files", type=int, default=None)
    return parser


def lower_open_file_limit(soft: int) -> None:
    """Set this process's soft limit of open files to ``soft``, keeping the hard limit."""
    import resource

    _, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))


def robot_commands(robot) -> dict:
    """What the fake robot was sent in one dance process: the number of commands, how many of them on a stream, the
    streams opened, and the time of the first and the last stream command [s, this process's ``time.monotonic``]."""
    streamed = [command["time"] for command in robot.commands if command["streamed"]]
    return {
        "commands": len(robot.commands),
        "streamed": len(streamed),
        "streams": len(robot.streams),
        "first_streamed_time": streamed[0] if streamed else None,
        "last_streamed_time": streamed[-1] if streamed else None,
    }


def fake_sdk_for(bundle: str, robot_version: str, clock: RealTimeClock):
    """A stand-in for ``rby1_sdk`` with one fake Model M robot of ``robot_version`` at the bundle's default posture,
    whose states also carry joint temperatures and the battery."""
    import numpy as np
    import rby1_sdk
    from fake_sdk import FakeRobot, FakeSdk

    from rby1_reach_runtime.dance_contract import load_dance_contract

    contract = load_dance_contract(bundle)
    urdf = URDF_DIR / f"rby1_m_{robot_version}.urdf"
    dynamics = rby1_sdk.dynamics.Robot_26(rby1_sdk.dynamics.load_robot_from_urdf(str(urdf), "base"))
    joint_names = [
        *("wheel_fr", "wheel_fl", "wheel_rr", "wheel_rl"),
        *(f"torso_{i}" for i in range(6)),
        *(f"right_arm_{i}" for i in range(7)),
        *(f"left_arm_{i}" for i in range(7)),
        "head_0",
        "head_1",
    ]
    start = np.zeros(len(joint_names))
    for name, value in zip(contract.joint_names, contract.default_joint_position, strict=False):
        start[joint_names.index(name)] = value
    robot = FakeRobot(clock, dynamics, start, model_version=robot_version)
    temperature = np.linspace(30.0, HOTTEST_TEMPERATURE, len(joint_names))
    start_state_update = robot.start_state_update

    def start_with_temperatures(callback, rate):
        def with_temperatures(state, manager_state):
            state.temperature = temperature
            state.battery_state = SimpleNamespace(voltage=BATTERY_VOLTAGE, current=3.0)
            callback(state, manager_state)

        start_state_update(with_temperatures, rate)

    robot.start_state_update = start_with_temperatures
    return FakeSdk(robot)


def child_main(fake_argv: list[str], child_argv: list[str]) -> int:
    """The dance process: ``show_agent.dance_child_main`` on the fake robot and the real clock."""
    import run_dance
    from rby1_reach_runtime.dance_io import DanceRobotIO
    from rby1_reach_runtime.dance_session import DanceSession

    options = build_parser("show_fake_child.py child").parse_args(fake_argv)
    dance_argv = show_agent.split_arguments(child_argv)[1] or []
    clock = RealTimeClock()
    sdk = None
    try:
        sdk = fake_sdk_for(run_dance.build_parser().parse_args(dance_argv).bundle, options.robot_version, clock)
    except Exception as error:  # noqa: BLE001 - e.g. no such bundle: the runtime reports that itself, as on a robot
        print(f"show_fake_child: no fake robot ({type(error).__name__}: {error})", file=sys.stderr)

    def io_on_the_clock(*arguments, **keywords):
        return DanceRobotIO(*arguments, now=clock.now, sleep=clock.sleep, **keywords)

    def session_on_the_clock(*arguments, **keywords):
        return DanceSession(*arguments, now=clock.now, sleep=clock.sleep, **keywords)

    # the runtime makes both itself, on time.monotonic and time.sleep; the fake robot moves only in its clock's sleep
    run_dance.DanceRobotIO = io_on_the_clock
    run_dance.DanceSession = session_on_the_clock
    try:
        return show_agent.dance_child_main(child_argv, sdk=sdk if sdk is not None else SimpleNamespace())
    finally:
        if options.modules_file:
            Path(options.modules_file).write_text("\n".join(sorted(sys.modules)) + "\n")
        if options.commands_file and sdk is not None:
            # one line per dance process of the agent, in the order they ended
            with open(options.commands_file, "a", encoding="utf-8") as file:
                file.write(json.dumps(robot_commands(sdk.robot)) + "\n")


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["agent"] and "--" in argv:
        split = argv.index("--")
        fake_argv = argv[1:split]
        options = build_parser("show_fake_child.py agent").parse_args(fake_argv)
        if options.open_files is not None:
            lower_open_file_limit(options.open_files)
        child = [sys.executable, str(Path(__file__).resolve()), "child", *fake_argv]
        return show_agent.main(argv[split + 1 :], child_command=child)
    if argv[:1] == ["child"] and show_agent.CHILD_FLAG in argv:
        split = argv.index(show_agent.CHILD_FLAG)
        return child_main(argv[1:split], argv[split + 1 :])
    print("usage: show_fake_child.py agent [--robot-version V] -- <show_agent.py arguments>", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
