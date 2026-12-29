# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Show preset: which robots dance together, to which music and how a show is started, and the venue file.

A preset is one JSON file on the operator PC; the robots hold nothing of it. It names the music, the lead time
between the GO and the start, and per robot the address of its show agent, what the console expects that agent to
report (hardware version, bundle checksum), a start offset and the robot's floor mark:

.. code-block:: json

    {"schema_version": 1, "name": "expo",
     "audio": {"file": "music/song.wav", "song_time": 0.0},
     "lead_time": 10.0, "max_clock_uncertainty": 0.010, "on_robot_stop": "stop_all",
     "robots": [
       {"name": "left", "agent": "192.168.1.30:8770", "model_version": "v1.2",
        "contract_sha256": null, "start_offset": 0.0, "position": [0.0, 1.5, 0.0]}]}

The loader refuses what would only fail during a show: an unknown key (a mistyped ``start_offset`` would
otherwise silently run with 0), a lead time outside the allowed range, two robots with one name or one agent, a
music file that is not there. Each refusal is a :class:`ShowPresetError` that names the file and the key. A key
named ``comment`` is ignored at every level, for notes.

The venue file ``<preset stem>.venue.json`` lies next to the preset and is written by the console: the measured
delay of the sound system at this venue. Without it the delay is taken as 0 and the venue counts as not
calibrated.

Standard library only: this module runs on the operator PC.
"""

from __future__ import annotations

import contextlib
import datetime
import json
import math
import os
import re
import tempfile
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .show_protocol import (
    AGENT_PORT,
    GO_WINDOW_MAX,
    GO_WINDOW_MIN,
    LEAD_TIME_DEFAULT,
    LEAD_TIME_MAX,
    LEAD_TIME_MIN,
    MAX_CLOCK_UNCERTAINTY_DEFAULT,
    parse_host_port,
)

SHOW_SCHEMA_VERSION = 1
ON_ROBOT_STOP_ALL = "stop_all"
ON_ROBOT_STOP_CONTINUE = "continue"
ON_ROBOT_STOP_CHOICES = (ON_ROBOT_STOP_ALL, ON_ROBOT_STOP_CONTINUE)
"""What the other robots and the music do when one robot stops during the show (``on_robot_stop``)."""
VENUE_SUFFIX = ".venue.json"
"""The venue file of ``expo.json`` is ``expo.venue.json`` in the same directory."""
MAX_VENUE_SHIFT = 1.0
"""Largest output trim and late bias a venue file may hold [s]; a larger value is a typing mistake, such as
milliseconds for seconds."""
GO_SEND_ALLOWANCE = 1.0
"""Time kept free for a GO to reach an agent [s]: a robot's start must lie at least this much inside the window
in which an agent accepts it (:data:`~.show_protocol.GO_WINDOW_MIN`)."""

_REQUIRED: Any = object()
_NAME = re.compile(r"\w[\w.-]{0,63}")
_SHA256 = re.compile(r"[0-9a-fA-F]{64}")
_HARDWARE_VERSION = re.compile(r"[vV]?(\d+)\.(\d+)(?:\.\d+)?")
_COMMENT_KEY = "comment"


class ShowPresetError(RuntimeError):
    """Raised when a show preset or a venue file cannot be read or holds something a show cannot run with."""


def hardware_version(text: str) -> tuple[int, int] | None:
    """``(major, minor)`` of a hardware version such as ``v1.3``, or None for text that is none.

    The same rule as ``dance_contract.hardware_version``, which reads a bundle's version on the robot; that
    module needs NumPy and so cannot be imported on the operator PC.
    """
    match = _HARDWARE_VERSION.fullmatch(text.strip()) if isinstance(text, str) else None
    return (int(match.group(1)), int(match.group(2))) if match else None


@dataclass(frozen=True)
class AudioSpec:
    """The music of a show."""

    file: Path
    """The sound file; a relative path of the preset is resolved against the preset's directory."""
    song_time: float
    """Position in the song that is heard at motion time 0 [s]."""


@dataclass(frozen=True)
class RobotSpec:
    """One robot of a show."""

    name: str
    agent: str
    """Address of the robot's show agent as the preset writes it."""
    host: str
    port: int
    model_version: str | None = None
    """Hardware version the agent must report (e.g. ``v1.3``), or None to accept any."""
    contract_sha256: str | None = None
    """SHA-256 of the bundle's ``contract.json`` the agent must report (lower case), or None to accept any."""
    start_offset: float = 0.0
    """Time added to this robot's start [s]; positive starts it later."""
    position: tuple[float, float, float] | None = None
    """The robot's floor mark in a floor frame all robots of the show share: x [m], y [m], yaw [rad]; None when
    the preset gives none."""


@dataclass(frozen=True)
class ShowPreset:
    """A checked show preset."""

    path: Path
    """The preset file."""
    name: str
    audio: AudioSpec | None
    """The music, or None for a show without."""
    lead_time: float
    """Time between the GO and the start of the show [s]."""
    max_clock_uncertainty: float
    """Largest uncertainty of a robot's clock offset with which the console sends the GO [s]."""
    on_robot_stop: str
    """One of :data:`ON_ROBOT_STOP_CHOICES`. ``continue`` also needs :func:`check_on_robot_stop` once the
    agents have reported their stage sizes."""
    robots: tuple[RobotSpec, ...]
    raw: dict = field(default_factory=dict, compare=False, repr=False)
    """The JSON object as it was read, for the show log."""

    @property
    def robot_names(self) -> tuple[str, ...]:
        """Names of the robots, in the order of the preset."""
        return tuple(robot.name for robot in self.robots)

    @property
    def venue_path(self) -> Path:
        """Where this preset's venue file lies."""
        return venue_path(self.path)

    def robot(self, name: str) -> RobotSpec:
        """The robot called ``name``; ``KeyError`` when the preset has none."""
        for robot in self.robots:
            if robot.name == name:
                return robot
        raise KeyError(name)


def _finite_number(value: Any) -> float | None:
    """``value`` as a float when it is a finite JSON number, else None."""
    # JSON true and false would pass as 1 and 0
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except OverflowError:  # a JSON integer beyond the float range
        return None
    return number if math.isfinite(number) else None


@dataclass(frozen=True)
class _Section:
    """One JSON object of a preset with its dotted path, so that every refusal names the file and the key."""

    file: Path
    data: dict
    prefix: str = ""

    def key(self, name: str) -> str:
        return f"{self.prefix}{name}"

    def error(self, name: str, problem: str) -> ShowPresetError:
        return ShowPresetError(f"{self.file}: {self.key(name)} {problem}.")

    def check_keys(self, known: tuple[str, ...]) -> None:
        for name in self.data:
            if name not in known and name != _COMMENT_KEY:
                raise self.error(name, f"is not a key of a show preset; here it knows {list(known)}")

    def get(self, name: str, default: Any = _REQUIRED) -> Any:
        if name in self.data:
            return self.data[name]
        if default is _REQUIRED:
            raise self.error(name, "is missing")
        return default

    def text(self, name: str, default: Any = _REQUIRED) -> str:
        value = self.get(name, default)
        if not isinstance(value, str) or not value.strip():
            raise self.error(name, f"must be a text, not {value!r}")
        return value

    def number(self, name: str, default: Any = _REQUIRED) -> float:
        value = self.get(name, default)
        number = _finite_number(value)
        if number is None:
            raise self.error(name, f"must be a finite number, not {value!r}")
        return number


def _audio(root: _Section, check_file: bool) -> AudioSpec | None:
    raw = root.get("audio", None)
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise root.error("audio", f"must be an object or null, not {raw!r}")
    section = _Section(root.file, raw, "audio.")
    section.check_keys(("file", "song_time"))
    file = Path(section.text("file")).expanduser()
    if not file.is_absolute():
        file = root.file.parent / file
    if check_file and not file.is_file():
        raise section.error("file", f"names {file}, which is not a file")
    song_time = section.number("song_time", 0.0)
    if song_time < 0.0:
        # a song that begins after the motion would need silence before it; cut the file instead
        raise section.error(
            "song_time", f"must be >= 0 s (the position in the song at motion time 0), not {song_time:g}"
        )
    return AudioSpec(file=file, song_time=song_time)


def _position(section: _Section) -> tuple[float, float, float] | None:
    raw = section.get("position", None)
    if raw is None:
        return None
    numbers = [_finite_number(value) for value in raw] if isinstance(raw, list) else []
    if len(numbers) != 3 or None in numbers:
        raise section.error("position", f"must be [x, y, yaw] in m, m and rad, or null, not {raw!r}")
    return (numbers[0], numbers[1], numbers[2])


def _robot(section: _Section, lead_time: float) -> RobotSpec:
    section.check_keys(("name", "agent", "model_version", "contract_sha256", "start_offset", "position"))
    name = section.text("name")
    if not _NAME.fullmatch(name):
        raise section.error("name", f"must be 1 to 64 letters, digits, '_', '-' or '.', not {name!r}")
    agent = section.text("agent")
    try:
        host, port = parse_host_port(agent, AGENT_PORT)
    except ValueError as error:
        raise section.error("agent", str(error)) from error
    model_version = section.get("model_version", None)
    if model_version is not None and hardware_version(model_version) is None:
        raise section.error(
            "model_version", f"must be a hardware version such as 'v1.2' or null, not {model_version!r}"
        )
    contract_sha256 = section.get("contract_sha256", None)
    if contract_sha256 is not None and not (isinstance(contract_sha256, str) and _SHA256.fullmatch(contract_sha256)):
        raise section.error("contract_sha256", f"must be 64 hexadecimal digits or null, not {contract_sha256!r}")
    start_offset = section.number("start_offset", 0.0)
    earliest, latest = GO_WINDOW_MIN + GO_SEND_ALLOWANCE, GO_WINDOW_MAX
    if not earliest <= lead_time + start_offset <= latest:
        raise section.error(
            "start_offset",
            f"is {start_offset:g} s with a lead time of {lead_time:g} s: the robot would start"
            f" {lead_time + start_offset:g} s after the GO, and an agent can be given a start {earliest:g} to"
            f" {latest:g} s ahead",
        )
    return RobotSpec(
        name=name,
        agent=agent,
        host=host,
        port=port,
        model_version=model_version,
        contract_sha256=contract_sha256.lower() if contract_sha256 is not None else None,
        start_offset=start_offset,
        position=_position(section),
    )


def parse_show_preset(raw: Any, path: str | Path, *, check_audio_file: bool = True) -> ShowPreset:
    """Check the JSON object of a preset that was read from ``path`` (which the refusals name and against which
    the music file is resolved); raise :class:`ShowPresetError` on anything wrong."""
    path = Path(path)
    if not isinstance(raw, dict) or raw.get("schema_version") != SHOW_SCHEMA_VERSION:
        schema = raw.get("schema_version") if isinstance(raw, dict) else None
        raise ShowPresetError(
            f"{path} is not a show preset of schema {SHOW_SCHEMA_VERSION} (schema_version is {schema!r})."
        )
    root = _Section(path, raw)
    root.check_keys(
        ("schema_version", "name", "audio", "lead_time", "max_clock_uncertainty", "on_robot_stop", "robots")
    )
    name = root.text("name")
    if not _NAME.fullmatch(name):
        # the name becomes part of the show log's directory name
        raise root.error("name", f"must be 1 to 64 letters, digits, '_', '-' or '.', not {name!r}")
    lead_time = root.number("lead_time", LEAD_TIME_DEFAULT)
    if not LEAD_TIME_MIN <= lead_time <= LEAD_TIME_MAX:
        raise root.error("lead_time", f"must be {LEAD_TIME_MIN:g} to {LEAD_TIME_MAX:g} s, not {lead_time:g}")
    max_clock_uncertainty = root.number("max_clock_uncertainty", MAX_CLOCK_UNCERTAINTY_DEFAULT)
    if max_clock_uncertainty <= 0.0:
        raise root.error("max_clock_uncertainty", f"must be > 0 s, not {max_clock_uncertainty:g}")
    on_robot_stop = root.get("on_robot_stop", ON_ROBOT_STOP_ALL)
    if on_robot_stop not in ON_ROBOT_STOP_CHOICES:
        raise root.error("on_robot_stop", f"is {on_robot_stop!r}; the choices are {list(ON_ROBOT_STOP_CHOICES)}")
    entries = root.get("robots")
    if not isinstance(entries, list) or not entries:
        raise root.error("robots", "must be a list of at least one robot")
    robots: list[RobotSpec] = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise root.error(f"robots[{index}]", f"must be an object, not {entry!r}")
        section = _Section(path, entry, f"robots[{index}].")
        robot = _robot(section, lead_time)
        for other in robots:
            if other.name == robot.name:
                raise section.error("name", f"is {robot.name!r}, as the name of another robot of the show")
            if (other.host, other.port) == (robot.host, robot.port):
                raise section.error("agent", f"is {robot.agent!r}, the agent of the robot {other.name!r} too")
        if on_robot_stop == ON_ROBOT_STOP_CONTINUE and robot.position is None:
            raise section.error(
                "position",
                f"is missing, and on_robot_stop {ON_ROBOT_STOP_CONTINUE!r} needs the floor mark of every robot"
                " to tell that their stages do not overlap",
            )
        robots.append(robot)
    return ShowPreset(
        path=path,
        name=name,
        audio=_audio(root, check_audio_file),
        lead_time=lead_time,
        max_clock_uncertainty=max_clock_uncertainty,
        on_robot_stop=on_robot_stop,
        robots=tuple(robots),
        raw=raw,
    )


def load_show_preset(path: str | Path, *, check_audio_file: bool = True) -> ShowPreset:
    """Read and check a show preset; raise :class:`ShowPresetError` naming the file and the key on anything wrong.

    ``check_audio_file=False`` accepts a preset whose music file is not there, e.g. for the text mode of the
    console, which plays no music.
    """
    path = Path(path)
    try:
        # utf-8-sig: an editor on Windows may put a byte order mark in front, which JSON does not allow
        text = path.read_text(encoding="utf-8-sig")
    except (OSError, ValueError) as error:
        raise ShowPresetError(f"The show preset {path} cannot be read: {error}") from error
    try:
        raw = json.loads(text)
    except ValueError as error:
        raise ShowPresetError(f"{path} is not valid JSON: {error}") from error
    return parse_show_preset(raw, path, check_audio_file=check_audio_file)


def expectation_problems(robot: RobotSpec, model_version: str | None, contract_sha256: str | None) -> list[str]:
    """Why an agent's report does not fit what the preset expects of its robot; empty when it fits.

    ``model_version`` and ``contract_sha256`` are what the agent reports. Hardware versions are equal when
    their major and minor numbers are (``v1.2`` and ``1.2.0``). What the preset leaves open (null) fits anything.
    """
    problems = []
    if robot.model_version is not None and (
        model_version is None or hardware_version(model_version) != hardware_version(robot.model_version)
    ):
        problems.append(
            f"the preset expects hardware {robot.model_version} for {robot.name!r}; its agent reports {model_version}"
        )
    if robot.contract_sha256 is not None and (
        not isinstance(contract_sha256, str) or contract_sha256.lower() != robot.contract_sha256
    ):
        problems.append(
            f"the preset expects the bundle contract {robot.contract_sha256[:12]}... for {robot.name!r}; its agent"
            f" reports {contract_sha256[:12] + '...' if isinstance(contract_sha256, str) else None}"
        )
    return problems


@dataclass(frozen=True)
class StageRectangle:
    """The floor rectangle the base of one robot must stay in, in the floor frame of the show [m]."""

    x_min: float
    x_max: float
    y_min: float
    y_max: float


def stage_rectangle(position: Sequence[float], stage_half_size: Sequence[float]) -> StageRectangle:
    """The stage of a robot whose floor mark is ``position`` (x, y, yaw) and whose agent runs with
    ``stage_half_size`` (x, y) [m]: ``position`` ± ``stage_half_size``.

    The yaw of the mark is ignored: the rectangle is laid along the axes of the floor frame, although the robot
    keeps its base inside a rectangle along its own start pose. That is exact for a robot that faces along the
    floor frame's x axis (or against it), and too narrow on one side for any other heading.
    """
    return StageRectangle(
        x_min=position[0] - stage_half_size[0],
        x_max=position[0] + stage_half_size[0],
        y_min=position[1] - stage_half_size[1],
        y_max=position[1] + stage_half_size[1],
    )


def rectangles_overlap(a: StageRectangle, b: StageRectangle, clearance: float = 0.0) -> bool:
    """Whether two stages overlap, or come closer than ``clearance`` [m] along both axes.

    Stages that only touch count as overlapping. A stage bounds the centre of a robot's base, not its body or
    its arms: ``clearance`` is the room to keep between two stages for those.
    """
    apart_x = a.x_min - b.x_max > clearance or b.x_min - a.x_max > clearance
    apart_y = a.y_min - b.y_max > clearance or b.y_min - a.y_max > clearance
    return not (apart_x or apart_y)


def continue_problems(
    preset: ShowPreset,
    stage_half_sizes: Mapping[str, Sequence[float] | None],
    *,
    names: Collection[str] | None = None,
    clearance: float = 0.0,
) -> list[str]:
    """Why the other robots must not go on when one robot of the show stops; empty when they may.

    ``stage_half_sizes`` maps a robot's name to the stage half size its agent reports (x, y) [m]. Checked are
    the robots in ``names`` (default: every robot of the preset): each needs a floor mark in the preset and a
    reported stage size, and no two stages may overlap (:func:`stage_rectangle`, :func:`rectangles_overlap`).
    A stopped robot stays where it stopped, anywhere on its stage; the others go on blind.
    """
    robots = [robot for robot in preset.robots if names is None or robot.name in names]
    problems = []
    rectangles: dict[str, StageRectangle] = {}
    for robot in robots:
        half_size = stage_half_sizes.get(robot.name)
        numbers = [_finite_number(value) for value in half_size] if isinstance(half_size, (list, tuple)) else []
        usable = len(numbers) == 2 and all(number is not None and number > 0.0 for number in numbers)
        if robot.position is None:
            problems.append(f"the preset gives no position for {robot.name!r}")
        elif not usable:
            problems.append(f"the stage half size of {robot.name!r} is not known (its agent reports {half_size})")
        else:
            rectangles[robot.name] = stage_rectangle(robot.position, numbers)
    placed = list(rectangles)
    for index, first in enumerate(placed):
        for second in placed[index + 1 :]:
            if rectangles_overlap(rectangles[first], rectangles[second], clearance):
                problems.append(f"the stages of {first!r} and {second!r} overlap")
    return problems


def check_on_robot_stop(
    preset: ShowPreset,
    stage_half_sizes: Mapping[str, Sequence[float] | None],
    *,
    names: Collection[str] | None = None,
    clearance: float = 0.0,
) -> None:
    """Raise :class:`ShowPresetError` when the preset says ``on_robot_stop: continue`` and
    :func:`continue_problems` finds a reason against it. A preset with ``stop_all`` always passes."""
    if preset.on_robot_stop != ON_ROBOT_STOP_CONTINUE:
        return
    problems = continue_problems(preset, stage_half_sizes, names=names, clearance=clearance)
    if problems:
        raise ShowPresetError(
            f"{preset.path}: on_robot_stop is {ON_ROBOT_STOP_CONTINUE!r}, but {'; '.join(problems)}."
            f" Move the floor marks apart or use {ON_ROBOT_STOP_ALL!r}."
        )


@dataclass(frozen=True)
class Venue:
    """What was measured of the sound system at one venue. The default is "nothing measured"."""

    output_trim: float = 0.0
    """Time between handing a sound to the audio device and hearing it at the stage [s]; the music is started
    this much earlier."""
    late_bias: float = 0.0
    """Time the music is deliberately started later [s]; sound that is a little late is noticed less than sound
    that is early."""
    device: str | None = None
    """Label of the audio output the values were measured with."""
    calibrated: str | None = None
    """When the values were measured (ISO 8601), or None for values nobody measured."""

    @property
    def is_calibrated(self) -> bool:
        """Whether somebody measured the values; the console shows "not calibrated" otherwise."""
        return self.calibrated is not None

    def to_json(self) -> dict:
        """The JSON object of the venue file."""
        return {
            "output_trim": self.output_trim,
            "late_bias": self.late_bias,
            "device": self.device,
            "calibrated": self.calibrated,
        }


def venue_path(preset_path: str | Path) -> Path:
    """The venue file of a preset: ``<preset stem>.venue.json`` in the preset's directory."""
    preset_path = Path(preset_path)
    return preset_path.with_name(preset_path.stem + VENUE_SUFFIX)


def calibration_time(now: datetime.datetime | None = None) -> str:
    """The value of ``calibrated`` for a measurement made now: local time with its UTC offset, to the second."""
    moment = now if now is not None else datetime.datetime.now().astimezone()
    return moment.replace(microsecond=0).isoformat()


def parse_venue(raw: Any, source: str | Path = "the venue") -> Venue:
    """Check the JSON object of a venue file (or of the page's request to store one); ``source`` names it in
    the refusals. Missing keys take the defaults of :class:`Venue`; unknown keys are ignored."""
    if not isinstance(raw, dict):
        raise ShowPresetError(f"{source} must be a JSON object, not {raw!r}.")
    shifts = {}
    for name in ("output_trim", "late_bias"):
        value = raw.get(name, 0.0)
        number = _finite_number(value)
        if number is None or abs(number) > MAX_VENUE_SHIFT:
            raise ShowPresetError(
                f"{source}: {name} must be a number of seconds between -{MAX_VENUE_SHIFT:g} and"
                f" {MAX_VENUE_SHIFT:g}, not {value!r}."
            )
        shifts[name] = number
    device = raw.get("device")
    if device is not None and not isinstance(device, str):
        raise ShowPresetError(f"{source}: device must be a text or null, not {device!r}.")
    calibrated = raw.get("calibrated")
    if calibrated is not None:
        try:
            # Python 3.10 does not read the "Z" other programs write for UTC
            datetime.datetime.fromisoformat(calibrated.replace("Z", "+00:00"))
        except (AttributeError, ValueError) as error:
            raise ShowPresetError(
                f"{source}: calibrated must be an ISO 8601 time or null, not {calibrated!r}."
            ) from error
    return Venue(shifts["output_trim"], shifts["late_bias"], device, calibrated)


def load_venue(path: str | Path) -> Venue:
    """Read a venue file. A file that is not there gives the uncalibrated default; a damaged one is refused."""
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        return Venue()
    except (OSError, ValueError) as error:
        raise ShowPresetError(f"The venue file {path} cannot be read: {error}") from error
    try:
        raw = json.loads(text)
    except ValueError as error:
        raise ShowPresetError(f"{path} is not valid JSON: {error}") from error
    return parse_venue(raw, path)


def save_venue(path: str | Path, venue: Venue) -> None:
    """Write a venue file so that a reader finds the old file or the whole new one, never a part.

    The values are checked as when they are read. The text goes to a temporary file in the same directory,
    which then replaces the venue file in one step.
    """
    path = Path(path)
    parse_venue(venue.to_json(), path)
    text = json.dumps(venue.to_json(), indent=2, ensure_ascii=False) + "\n"
    temporary = None
    try:
        descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
        with os.fdopen(descriptor, "w", encoding="utf-8") as file:
            file.write(text)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
    except OSError as error:
        if temporary is not None:
            with contextlib.suppress(OSError):
                os.unlink(temporary)
        raise ShowPresetError(f"The venue file {path} cannot be written: {error}") from error
