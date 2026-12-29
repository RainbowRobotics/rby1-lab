# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The show preset and the venue file: what is accepted, what each refusal names, when stages overlap.

A preset is written by hand on the operator PC shortly before a show. Whatever is wrong in it must be refused
when the console starts, with the file and the key in the message, and not during the show.
"""

import copy
import datetime
import json
import os
from pathlib import Path

import pytest

from rby1_reach_runtime import show_preset
from rby1_reach_runtime.show_preset import (
    ShowPresetError,
    StageRectangle,
    Venue,
    check_on_robot_stop,
    continue_problems,
    expectation_problems,
    load_show_preset,
    load_venue,
    parse_show_preset,
    parse_venue,
    rectangles_overlap,
    save_venue,
    stage_rectangle,
    venue_path,
)

EXAMPLE = {
    "schema_version": 1,
    "name": "expo",
    "audio": {"file": "music/song.wav", "song_time": 0.0},
    "lead_time": 10.0,
    "max_clock_uncertainty": 0.010,
    "on_robot_stop": "stop_all",
    "robots": [
        {
            "name": "left",
            "agent": "192.168.1.30:8770",
            "model_version": "v1.2",
            "contract_sha256": None,
            "start_offset": 0.0,
            "position": [0.0, 1.5, 0.0],
        },
        {
            "name": "right",
            "agent": "192.168.1.50:8770",
            "model_version": "v1.3",
            "contract_sha256": None,
            "start_offset": 0.0,
            "position": [0.0, -1.5, 0.0],
        },
    ],
}
"""The preset of the design document."""


def write_preset(tmp_path, raw, *, with_song: bool = True):
    """Write a preset (and the song the example names) and return its path."""
    path = tmp_path / "expo.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    if with_song:
        (tmp_path / "music").mkdir(exist_ok=True)
        (tmp_path / "music" / "song.wav").write_bytes(b"RIFF")
    return path


def changed(**changes):
    """The example with top-level keys replaced; a value ``...`` removes the key."""
    raw = copy.deepcopy(EXAMPLE)
    for key, value in changes.items():
        if value is ...:
            raw.pop(key, None)
        else:
            raw[key] = value
    return raw


def with_robot(index: int = 0, **changes):
    """The example with keys of one robot replaced; a value ``...`` removes the key."""
    raw = copy.deepcopy(EXAMPLE)
    for key, value in changes.items():
        if value is ...:
            raw["robots"][index].pop(key, None)
        else:
            raw["robots"][index][key] = value
    return raw


# --- loading --------------------------------------------------------------------------------------------------------


def test_the_example_of_the_design_loads(tmp_path):
    path = write_preset(tmp_path, EXAMPLE)
    preset = load_show_preset(path)
    assert (preset.path, preset.name) == (path, "expo")
    assert preset.audio.file == tmp_path / "music" / "song.wav" and preset.audio.song_time == 0.0
    assert (preset.lead_time, preset.max_clock_uncertainty, preset.on_robot_stop) == (10.0, 0.010, "stop_all")
    assert preset.robot_names == ("left", "right")
    left, right = preset.robots
    assert (left.agent, left.host, left.port) == ("192.168.1.30:8770", "192.168.1.30", 8770)
    assert (left.model_version, left.contract_sha256, left.start_offset) == ("v1.2", None, 0.0)
    assert left.position == (0.0, 1.5, 0.0) and right.position == (0.0, -1.5, 0.0)
    assert preset.robot("right") is right
    with pytest.raises(KeyError):
        preset.robot("middle")
    assert preset.raw == EXAMPLE
    assert preset.venue_path == tmp_path / "expo.venue.json"


def test_the_smallest_preset_takes_the_defaults(tmp_path):
    raw = {"schema_version": 1, "name": "solo", "robots": [{"name": "left", "agent": "192.168.1.30"}]}
    preset = load_show_preset(write_preset(tmp_path, raw, with_song=False))
    assert preset.audio is None
    assert (preset.lead_time, preset.max_clock_uncertainty, preset.on_robot_stop) == (10.0, 0.010, "stop_all")
    (robot,) = preset.robots
    assert (robot.host, robot.port) == ("192.168.1.30", 8770)
    assert (robot.model_version, robot.contract_sha256, robot.start_offset, robot.position) == (None, None, 0.0, None)


def test_audio_may_be_null_and_a_song_path_may_be_absolute(tmp_path):
    assert load_show_preset(write_preset(tmp_path, changed(audio=None))).audio is None
    song = tmp_path / "elsewhere.wav"
    song.write_bytes(b"RIFF")
    preset = load_show_preset(write_preset(tmp_path, changed(audio={"file": str(song), "song_time": 12.5})))
    assert preset.audio.file == song and preset.audio.song_time == 12.5
    assert load_show_preset(write_preset(tmp_path, changed(audio={"file": str(song)}))).audio.song_time == 0.0


def test_a_missing_song_is_refused_unless_the_caller_plays_no_music(tmp_path):
    path = write_preset(tmp_path, EXAMPLE, with_song=False)
    with pytest.raises(ShowPresetError, match=r"expo\.json: audio\.file names .*song\.wav, which is not a file"):
        load_show_preset(path)
    assert load_show_preset(path, check_audio_file=False).audio.file == tmp_path / "music" / "song.wav"


def test_comments_are_ignored_at_every_level(tmp_path):
    raw = changed(comment="hall B, evening show")
    raw["audio"]["comment"] = "cut to the section"
    raw["robots"][0]["comment"] = "the one near the door"
    assert load_show_preset(write_preset(tmp_path, raw)).robot_names == ("left", "right")


def test_a_checksum_is_kept_in_lower_case_and_integers_are_numbers(tmp_path):
    raw = with_robot(0, contract_sha256="AB" * 32, start_offset=1, position=[1, 2, 0])
    raw["lead_time"] = 12
    preset = load_show_preset(write_preset(tmp_path, raw))
    assert preset.robots[0].contract_sha256 == "ab" * 32
    assert preset.robots[0].start_offset == 1.0 and preset.robots[0].position == (1.0, 2.0, 0.0)
    assert preset.lead_time == 12.0


@pytest.mark.parametrize(
    "raw, key, problem",
    [
        (changed(schema_version=2), "schema_version", "not a show preset of schema 1"),
        (changed(schema_version=...), "schema_version", "not a show preset of schema 1"),
        ([EXAMPLE], "schema_version", "not a show preset of schema 1"),
        (changed(on_link_loss="continue"), "on_link_loss", "is not a key of a show preset"),
        (changed(name=...), "name", "is missing"),
        (changed(name=""), "name", "must be a text"),
        (changed(name="expo 2026"), "name", "letters, digits"),
        (changed(name="../expo"), "name", "letters, digits"),
        (changed(name=7), "name", "must be a text"),
        (changed(lead_time=4.9), "lead_time", "must be 5 to 15 s, not 4.9"),
        (changed(lead_time=15.1), "lead_time", "must be 5 to 15 s"),
        (changed(lead_time="10"), "lead_time", "must be a finite number, not '10'"),
        (changed(lead_time=True), "lead_time", "must be a finite number, not True"),
        (changed(lead_time=None), "lead_time", "must be a finite number"),
        (changed(max_clock_uncertainty=0), "max_clock_uncertainty", "must be > 0 s"),
        (changed(max_clock_uncertainty=-0.01), "max_clock_uncertainty", "must be > 0 s"),
        (changed(on_robot_stop="explode"), "on_robot_stop", "the choices are ['stop_all', 'continue']"),
        (changed(on_robot_stop=None), "on_robot_stop", "the choices are"),
        (changed(robots=...), "robots", "is missing"),
        (changed(robots=[]), "robots", "at least one robot"),
        (changed(robots={"left": {}}), "robots", "must be a list"),
        (changed(robots=["left"]), "robots[0]", "must be an object"),
        (changed(audio="song.wav"), "audio", "must be an object or null"),
        (changed(audio={"song_time": 0.0}), "audio.file", "is missing"),
        (changed(audio={"file": "music/song.wav", "song_time": -1.0}), "audio.song_time", "must be >= 0 s"),
        (changed(audio={"file": "music/song.wav", "song_time": "0"}), "audio.song_time", "finite number"),
        (changed(audio={"file": "music/song.wav", "volume": 1.0}), "audio.volume", "is not a key"),
        (changed(audio={"file": 5}), "audio.file", "must be a text"),
        (with_robot(1, start_ofset=0.02), "robots[1].start_ofset", "is not a key of a show preset"),
        (with_robot(0, name=...), "robots[0].name", "is missing"),
        (with_robot(0, name="left arm"), "robots[0].name", "letters, digits"),
        (with_robot(1, name="left"), "robots[1].name", "as the name of another robot"),
        (with_robot(0, agent=...), "robots[0].agent", "is missing"),
        (with_robot(0, agent="http://192.168.1.30:8770"), "robots[0].agent", "HOST:PORT"),
        (with_robot(0, agent="192.168.1.30:0"), "robots[0].agent", "between 1 and 65535"),
        (with_robot(0, agent="192.168.1.30:70000"), "robots[0].agent", "between 1 and 65535"),
        (with_robot(0, agent="192.168.1.30:"), "robots[0].agent", "HOST:PORT"),
        (with_robot(0, agent=8770), "robots[0].agent", "must be a text"),
        (with_robot(1, agent="192.168.1.30"), "robots[1].agent", "the agent of the robot 'left' too"),
        (with_robot(0, model_version="one"), "robots[0].model_version", "hardware version such as 'v1.2'"),
        (with_robot(0, model_version=1.2), "robots[0].model_version", "hardware version"),
        (with_robot(0, contract_sha256="abc"), "robots[0].contract_sha256", "64 hexadecimal digits"),
        (with_robot(0, contract_sha256="zz" * 32), "robots[0].contract_sha256", "64 hexadecimal digits"),
        (with_robot(0, start_offset="0.02"), "robots[0].start_offset", "finite number"),
        (with_robot(0, start_offset=10.5), "robots[0].start_offset", "20.5 s after the GO"),
        (with_robot(0, start_offset=-6.5), "robots[0].start_offset", "3.5 s after the GO"),
        (with_robot(0, position=[0.0, 1.5]), "robots[0].position", "[x, y, yaw]"),
        (with_robot(0, position=[0.0, 1.5, "0"]), "robots[0].position", "[x, y, yaw]"),
        (with_robot(0, position=[0.0, True, 0.0]), "robots[0].position", "[x, y, yaw]"),
        (with_robot(0, position={"x": 0, "y": 1}), "robots[0].position", "[x, y, yaw]"),
        (with_robot(0, position=[0.0, 1e999, 0.0]), "robots[0].position", "[x, y, yaw]"),
    ],
)
def test_each_refusal_names_the_file_and_the_key(tmp_path, raw, key, problem):
    path = write_preset(tmp_path, raw)
    with pytest.raises(ShowPresetError) as refusal:
        load_show_preset(path)
    message = str(refusal.value)
    assert str(path) in message and key in message and problem in message


def test_a_start_offset_must_leave_the_start_inside_the_window_an_agent_accepts(tmp_path):
    """An agent takes a start 3 to 20 s ahead; 1 s of that is kept for the GO to arrive."""
    for lead_time, start_offset in ((10.0, 10.0), (10.0, -6.0), (5.0, -1.0), (15.0, 5.0)):
        raw = with_robot(0, start_offset=start_offset)
        raw["lead_time"] = lead_time
        assert load_show_preset(write_preset(tmp_path, raw)).robots[0].start_offset == start_offset
    for lead_time, start_offset in ((10.0, 10.01), (10.0, -6.01), (5.0, -1.01), (15.0, 5.01)):
        raw = with_robot(0, start_offset=start_offset)
        raw["lead_time"] = lead_time
        with pytest.raises(ShowPresetError, match=r"robots\[0\]\.start_offset"):
            load_show_preset(write_preset(tmp_path, raw))


def test_a_file_that_is_missing_or_not_json_is_refused_by_name(tmp_path):
    with pytest.raises(ShowPresetError, match=r"none\.json cannot be read"):
        load_show_preset(tmp_path / "none.json")
    path = tmp_path / "broken.json"
    path.write_text('{"schema_version": 1,')
    with pytest.raises(ShowPresetError, match=r"broken\.json is not valid JSON"):
        load_show_preset(path)
    path.write_bytes(b"\xff\xfe")
    with pytest.raises(ShowPresetError, match=r"broken\.json cannot be read"):
        load_show_preset(path)


def test_a_preset_and_a_venue_saved_with_a_byte_order_mark_are_read(tmp_path):
    """Notepad and PowerShell on Windows write UTF-8 with a byte order mark."""
    path = write_preset(tmp_path, EXAMPLE)
    plain = load_show_preset(path)
    path.write_text(json.dumps(EXAMPLE), encoding="utf-8-sig")
    assert path.read_bytes().startswith(b"\xef\xbb\xbf")
    marked = load_show_preset(path)
    assert marked.raw == plain.raw and marked.robot_names == plain.robot_names

    venue = Venue(output_trim=0.12, late_bias=0.01, device="hall", calibrated="2026-12-28T10:00:00+09:00")
    save_venue(plain.venue_path, venue)
    plain.venue_path.write_text(plain.venue_path.read_text(encoding="utf-8"), encoding="utf-8-sig")
    assert load_venue(plain.venue_path) == venue


def test_parse_show_preset_checks_an_object_that_is_already_read(tmp_path):
    preset = parse_show_preset(changed(audio=None), tmp_path / "memory.json")
    assert preset.path == tmp_path / "memory.json" and preset.robot_names == ("left", "right")
    with pytest.raises(ShowPresetError, match=r"memory\.json: lead_time"):
        parse_show_preset(changed(audio=None, lead_time=1.0), tmp_path / "memory.json")


# --- what the agents must report ------------------------------------------------------------------------------------


def test_hardware_versions_are_read_as_the_runtime_reads_them():
    pytest.importorskip("numpy")
    from rby1_reach_runtime import dance_contract

    for text in ("v1.2", "V1.3", "1.2", "v1.2.0", " v1.3 ", "v2.10", "v1", "one", "", "v1.2-rc", "1.2.3.4"):
        assert show_preset.hardware_version(text) == dance_contract.hardware_version(text), text
    assert show_preset.hardware_version("v1.3") == (1, 3)
    assert show_preset.hardware_version(None) is None and show_preset.hardware_version(1.2) is None


def test_an_agent_must_report_what_the_preset_expects(tmp_path):
    raw = with_robot(0, contract_sha256="ab" * 32)
    left, right = load_show_preset(write_preset(tmp_path, raw)).robots
    assert expectation_problems(left, "v1.2", "ab" * 32) == []
    assert expectation_problems(left, "1.2.0", "AB" * 32) == []
    (problem,) = expectation_problems(left, "v1.3", "ab" * 32)
    assert "v1.2" in problem and "v1.3" in problem and "'left'" in problem
    (problem,) = expectation_problems(left, "v1.2", "cd" * 32)
    assert "abababababab" in problem and "cdcdcdcdcdcd" in problem
    assert len(expectation_problems(left, None, None)) == 2
    assert len(expectation_problems(left, "unknown", 5)) == 2
    # what the preset leaves open fits anything
    assert expectation_problems(right, "v1.3", "cd" * 32) == []
    assert expectation_problems(right, "v1.3", None) == []
    open_robot = load_show_preset(write_preset(tmp_path, with_robot(0, model_version=None))).robots[0]
    assert expectation_problems(open_robot, None, None) == []


# --- stage overlap and on_robot_stop --------------------------------------------------------------------------------


def test_a_stage_is_the_floor_mark_plus_and_minus_the_half_size_and_ignores_the_yaw():
    assert stage_rectangle((1.0, -2.0, 0.0), (2.0, 3.0)) == StageRectangle(-1.0, 3.0, -5.0, 1.0)
    # the yaw is not used: a robot turned by a quarter gets the same rectangle (a documented simplification)
    assert stage_rectangle((1.0, -2.0, 1.5708), (2.0, 3.0)) == stage_rectangle((1.0, -2.0, 0.0), (2.0, 3.0))


def test_rectangles_overlap_unless_a_gap_separates_them_along_one_axis():
    a = StageRectangle(0.0, 2.0, 0.0, 2.0)
    assert rectangles_overlap(a, StageRectangle(1.0, 3.0, 1.0, 3.0))
    assert rectangles_overlap(a, StageRectangle(0.5, 1.5, 0.5, 1.5))  # one inside the other
    assert rectangles_overlap(a, a)
    assert not rectangles_overlap(a, StageRectangle(2.1, 4.0, 0.0, 2.0))  # apart along x
    assert not rectangles_overlap(a, StageRectangle(0.0, 2.0, -3.0, -0.1))  # apart along y
    assert not rectangles_overlap(a, StageRectangle(2.1, 4.0, 2.1, 4.0))
    # stages that only touch count as overlapping, along an edge and at a corner
    assert rectangles_overlap(a, StageRectangle(2.0, 4.0, 0.0, 2.0))
    assert rectangles_overlap(a, StageRectangle(2.0, 4.0, 2.0, 4.0))
    b = StageRectangle(2.5, 4.0, 0.0, 2.0)
    assert not rectangles_overlap(a, b) and not rectangles_overlap(b, a)
    assert rectangles_overlap(a, b, clearance=0.5) and rectangles_overlap(b, a, clearance=0.5)
    assert not rectangles_overlap(a, b, clearance=0.49)


def test_the_example_stages_overlap_with_wide_stages_and_not_with_narrow_ones(tmp_path):
    preset = load_show_preset(write_preset(tmp_path, EXAMPLE))
    # marks 3 m apart along y: half sizes of 3 m reach across, 1.4 m leave 0.2 m between the stages
    assert continue_problems(preset, {"left": (2.0, 3.0), "right": (2.0, 3.0)}) == [
        "the stages of 'left' and 'right' overlap"
    ]
    assert continue_problems(preset, {"left": [2.0, 1.4], "right": [2.0, 1.4]}) == []
    assert continue_problems(preset, {"left": (2.0, 1.5), "right": (2.0, 1.5)}) != []
    assert continue_problems(preset, {"left": (2.0, 1.4), "right": (2.0, 1.4)}, clearance=0.3) != []
    assert continue_problems(preset, {"left": (2.0, 1.4), "right": (2.0, 1.4)}, clearance=0.1) == []


def test_continue_needs_a_position_and_a_reported_stage_of_every_robot(tmp_path):
    preset = load_show_preset(write_preset(tmp_path, with_robot(1, position=None)))
    problems = continue_problems(preset, {"left": (1.0, 1.0)})
    assert problems == ["the preset gives no position for 'right'"]
    preset = load_show_preset(write_preset(tmp_path, EXAMPLE))
    for unknown in ({}, {"right": None}, {"right": (1.0,)}, {"right": (1.0, 0.0)}, {"right": ("1", "1")}):
        problems = continue_problems(preset, {"left": (1.0, 1.0), **unknown})
        assert len(problems) == 1 and "stage half size of 'right' is not known" in problems[0]
    # only the robots that take part are looked at
    assert continue_problems(preset, {"left": (1.0, 1.0)}, names=["left"]) == []
    assert continue_problems(preset, {}, names=[]) == []


def test_three_robots_report_every_overlapping_pair(tmp_path):
    raw = copy.deepcopy(EXAMPLE)
    raw["robots"].append({"name": "middle", "agent": "192.168.1.40", "position": [0.0, 0.0, 0.0]})
    preset = load_show_preset(write_preset(tmp_path, raw))
    sizes = {"left": (1.0, 1.0), "right": (1.0, 1.0), "middle": (1.0, 1.0)}
    assert continue_problems(preset, sizes) == [
        "the stages of 'left' and 'middle' overlap",
        "the stages of 'right' and 'middle' overlap",
    ]
    assert continue_problems(preset, {**sizes, "middle": (1.0, 0.4)}) == []


def test_continue_is_refused_at_load_time_without_every_position(tmp_path):
    raw = with_robot(1, position=...)
    raw["on_robot_stop"] = "continue"
    path = write_preset(tmp_path, raw)
    with pytest.raises(ShowPresetError) as refusal:
        load_show_preset(path)
    assert str(path) in str(refusal.value) and "robots[1].position is missing" in str(refusal.value)
    assert load_show_preset(write_preset(tmp_path, changed(on_robot_stop="continue"))).on_robot_stop == "continue"


def test_check_on_robot_stop_refuses_continue_with_overlapping_stages_and_passes_stop_all(tmp_path):
    wide = {"left": (2.0, 3.0), "right": (2.0, 3.0)}
    narrow = {"left": (2.0, 1.0), "right": (2.0, 1.0)}
    stop_all = load_show_preset(write_preset(tmp_path, EXAMPLE))
    check_on_robot_stop(stop_all, wide)
    check_on_robot_stop(stop_all, {})
    path = write_preset(tmp_path, changed(on_robot_stop="continue"))
    keep_going = load_show_preset(path)
    check_on_robot_stop(keep_going, narrow)
    with pytest.raises(ShowPresetError) as refusal:
        check_on_robot_stop(keep_going, wide)
    message = str(refusal.value)
    assert str(path) in message and "on_robot_stop" in message and "'left' and 'right' overlap" in message
    with pytest.raises(ShowPresetError, match="stage half size of 'right' is not known"):
        check_on_robot_stop(keep_going, {"left": (2.0, 1.0)})
    check_on_robot_stop(keep_going, {"left": (2.0, 1.0)}, names={"left"})


# --- venue file -----------------------------------------------------------------------------------------------------


def test_the_venue_file_lies_next_to_the_preset():
    assert venue_path("shows/expo.json").as_posix() == "shows/expo.venue.json"
    assert venue_path("expo.show.json").name == "expo.show.venue.json"


def test_without_a_venue_file_nothing_is_calibrated(tmp_path):
    venue = load_venue(tmp_path / "expo.venue.json")
    assert venue == Venue() and not venue.is_calibrated
    assert (venue.output_trim, venue.late_bias, venue.device, venue.calibrated) == (0.0, 0.0, None, None)


def test_a_venue_round_trips_through_its_file(tmp_path):
    path = tmp_path / "expo.venue.json"
    venue = Venue(0.085, 0.015, "스피커 (USB Audio)", show_preset.calibration_time())
    save_venue(path, venue)
    assert load_venue(path) == venue and load_venue(path).is_calibrated
    assert json.loads(path.read_text(encoding="utf-8")) == {
        "output_trim": 0.085,
        "late_bias": 0.015,
        "device": "스피커 (USB Audio)",
        "calibrated": venue.calibrated,
    }
    # a second save replaces the file and leaves nothing else behind
    save_venue(path, Venue(0.1, 0.0, None, None))
    assert load_venue(path) == Venue(0.1) and not load_venue(path).is_calibrated
    assert os.listdir(tmp_path) == ["expo.venue.json"]


def test_a_failed_save_keeps_the_old_venue_file_whole(tmp_path, monkeypatch):
    path = tmp_path / "expo.venue.json"
    save_venue(path, Venue(0.085, 0.015, "USB", "2026-12-28T10:00:00+09:00"))
    before = path.read_bytes()

    def fail(source, target):
        raise OSError("disk full")

    monkeypatch.setattr(show_preset.os, "replace", fail)
    with pytest.raises(ShowPresetError, match=r"expo\.venue\.json cannot be written: disk full"):
        save_venue(path, Venue(0.2))
    assert path.read_bytes() == before
    assert os.listdir(tmp_path) == ["expo.venue.json"]
    monkeypatch.undo()
    with pytest.raises(ShowPresetError, match="cannot be written"):
        save_venue(tmp_path / "no_such_directory" / "expo.venue.json", Venue())


@pytest.mark.parametrize(
    "raw, problem",
    [
        ({"output_trim": 85}, "output_trim must be a number of seconds between -1 and 1, not 85"),
        ({"late_bias": -1.5}, "late_bias must be a number of seconds"),
        ({"output_trim": "0.085"}, "output_trim must be a number"),
        ({"output_trim": None}, "output_trim must be a number"),
        ({"late_bias": True}, "late_bias must be a number"),
        ({"device": 3}, "device must be a text or null"),
        ({"calibrated": "yesterday"}, "calibrated must be an ISO 8601 time"),
        ({"calibrated": 1766900000}, "calibrated must be an ISO 8601 time"),
        ([0.085, 0.015], "must be a JSON object"),
    ],
)
def test_a_venue_with_impossible_values_is_refused(tmp_path, raw, problem):
    path = tmp_path / "expo.venue.json"
    path.write_text(json.dumps(raw))
    with pytest.raises(ShowPresetError) as refusal:
        load_venue(path)
    assert str(path) in str(refusal.value) and problem in str(refusal.value)
    if isinstance(raw, dict):
        with pytest.raises(ShowPresetError):
            save_venue(tmp_path / "other.venue.json", Venue(**{**Venue().to_json(), **raw}))
        assert not (tmp_path / "other.venue.json").exists()


def test_a_damaged_venue_file_is_refused_and_not_taken_for_uncalibrated(tmp_path):
    path = tmp_path / "expo.venue.json"
    path.write_text('{"output_trim": 0.0')
    with pytest.raises(ShowPresetError, match=r"expo\.venue\.json is not valid JSON"):
        load_venue(path)


def test_a_venue_reads_what_the_page_sends_and_what_other_programs_write():
    venue = parse_venue({"output_trim": 0.05, "calibrated": "2026-12-28T01:02:03Z", "extra": 1}, "the request")
    assert venue == Venue(0.05, 0.0, None, "2026-12-28T01:02:03Z") and venue.is_calibrated
    assert parse_venue({}) == Venue()
    assert parse_venue({"output_trim": -1, "late_bias": 1}) == Venue(-1.0, 1.0)
    with pytest.raises(ShowPresetError, match="the request: late_bias"):
        parse_venue({"late_bias": 2}, "the request")


def test_the_calibration_time_is_an_iso_time_with_its_offset():
    text = show_preset.calibration_time()
    moment = datetime.datetime.fromisoformat(text)
    assert moment.tzinfo is not None and moment.microsecond == 0
    fixed = datetime.datetime(2026, 12, 28, 10, 0, 0, 123456, tzinfo=datetime.timezone.utc)
    assert show_preset.calibration_time(fixed) == "2026-12-28T10:00:00+00:00"
    assert parse_venue({"calibrated": text}).calibrated == text


SHOWS_DIRECTORY = Path(__file__).resolve().parents[1] / "shows"
"""The presets that ship with the runtime as examples to copy."""
DEFAULT_STAGE_HALF_SIZE = (2.0, 2.0)
"""Stage half size an agent reports when its dance options give none (``run_dance.py --stage-half-size``) [m]."""


def shipped_presets(shows: Path = SHOWS_DIRECTORY) -> list[Path]:
    """The examples only: a user's own preset and venue files lie in the same directory, and so may their music."""
    return sorted(path for path in shows.glob("example_*.json") if not path.name.endswith(show_preset.VENUE_SUFFIX))


def check_shipped_presets(shows: Path, scratch: Path) -> None:
    paths = shipped_presets(shows)
    assert {"example_show.json", "example_two_robots.json"} == {path.name for path in paths}
    for path in paths:
        # no music ships with the runtime: the file an example names is the user's own
        preset = load_show_preset(path, check_audio_file=False)
        assert preset.name == path.stem, f"{path.name}: a copied example keeps apart from the others by its name"
        assert preset.audio is not None and preset.audio.file == shows / "music" / "song.wav"
        # the defaults the documentation states, written out so that a reader sees every key
        assert (preset.lead_time, preset.max_clock_uncertainty, preset.on_robot_stop) == (10.0, 0.010, "stop_all")
        assert all(robot.start_offset == 0.0 and robot.contract_sha256 is None for robot in preset.robots)
        # where no music lies, as in a new checkout (in this one the user's own song may lie next to the examples):
        # the page's console refuses the example, and the text mode starts with it as it is (the load above)
        copied = scratch / path.name
        copied.write_bytes(path.read_bytes())
        assert not load_show_preset(copied, check_audio_file=False).audio.file.exists()
        with pytest.raises(ShowPresetError, match=r"audio\.file names .*song\.wav, which is not a file"):
            load_show_preset(copied)


def test_every_shipped_show_preset_loads(tmp_path):
    check_shipped_presets(SHOWS_DIRECTORY, tmp_path)


def test_the_shipped_examples_are_checked_apart_from_a_users_own_files(tmp_path):
    """What the RUNBOOK tells a user to do in the checkout (copy an example to a preset of their own, put the
    music where it points) must not turn the check of the examples red."""
    shows, scratch = tmp_path / "shows", tmp_path / "scratch"
    (shows / "music").mkdir(parents=True)
    scratch.mkdir()
    for path in shipped_presets():
        (shows / path.name).write_bytes(path.read_bytes())
    (shows / "music" / "song.wav").write_bytes(b"RIFF")
    (shows / "my_show.json").write_bytes((SHOWS_DIRECTORY / "example_show.json").read_bytes())
    (shows / "example_show.venue.json").write_text("{}")
    check_shipped_presets(shows, scratch)


def test_the_two_robot_example_mixes_hardware_versions_on_stages_that_do_not_overlap():
    preset = load_show_preset(SHOWS_DIRECTORY / "example_two_robots.json", check_audio_file=False)
    assert [robot.model_version for robot in preset.robots] == ["v1.2", "v1.3"]
    assert load_show_preset(SHOWS_DIRECTORY / "example_show.json", check_audio_file=False).robot_names == ("robot1",)
    # the floor marks leave room between two default stages, so the example is a sound starting point for a show
    # whose robots may go on when one of them stops
    sizes = {name: DEFAULT_STAGE_HALF_SIZE for name in preset.robot_names}
    assert continue_problems(preset, sizes, clearance=0.5) == []
    assert continue_problems(preset, sizes, clearance=1.5) != []
