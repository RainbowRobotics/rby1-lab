# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The analysis of recorded dance runs (``tools/analyze_dance_run.py``) on synthetic records with known numbers.

The records are written by the runtime's own writers (:class:`DanceLog`, :class:`StateRecorder`), so their layout is
the one the robot produces. The robot 1.60 records under ``runs/upc_1.60`` (git-ignored) are checked when present.
"""

import functools
import importlib.util
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from rby1_reach_runtime.dance_session import DanceLog, DanceOptions, DanceSafetyConfig
from rby1_reach_runtime.state_recorder import StateRecorder

DEPLOY_DIR = Path(__file__).resolve().parents[1]
UPC_1_60 = DEPLOY_DIR / "runs/upc_1.60"
"""The Model M robot 1.60's records (git-ignored)."""
LEGACY_CORE_DAYS = ("20261123_", "20261124_")
"""The days of its 24 records made by a core before 4cea75c; later records may come from a newer core."""

ROBOT_JOINTS = (
    *("wheel_fr", "wheel_fl", "wheel_rr", "wheel_rl"),
    *(f"torso_{i}" for i in range(6)),
    *(f"right_arm_{i}" for i in range(7)),
    *(f"left_arm_{i}" for i in range(7)),
    "head_0",
    "head_1",
)
DANCE_JOINTS = tuple(reversed(ROBOT_JOINTS[4:]))
"""The bundle's joint order, not the robot's: every figure must go through ``dance_ids``."""
URDF_VELOCITY_LIMIT = {
    name: 3.1416 if "arm_" in name and int(name[-1]) <= 3 else 2.0 if name.startswith("torso") else 6.2832
    for name in DANCE_JOINTS
}
STATE_PERIOD = 0.005
STEP_PERIOD = 0.01


@functools.cache
def tool():
    spec = importlib.util.spec_from_file_location("analyze_dance_run", DEPLOY_DIR / "tools/analyze_dance_run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@dataclass
class State:
    """One robot state; joint values by name, 0 for the joints not named (NaN for current and temperature)."""

    phase: str
    received: float
    robot_time: float | None = None
    position: dict = field(default_factory=dict)
    velocity: dict = field(default_factory=dict)
    torque: dict = field(default_factory=dict)
    current: dict | None = None
    temperature: dict | None = None
    target_position: dict = field(default_factory=dict)
    odometry: tuple = (0.0, 0.0, 0.0)


@dataclass
class Step:
    """One control step (a row of steps.csv); joint values by name, 0 for the joints not named."""

    time: float
    motion_time: float
    link_distance: float = 0.05
    base_error: float = 0.0
    lateness: float = 0.001
    age: float = 0.002
    odometry: tuple = (0.0, 0.0, 0.0)
    reference_base: tuple = (0.0, 0.0, 0.0)
    q: dict = field(default_factory=dict)
    controller: dict = field(default_factory=dict)
    timing: tuple = (math.nan, math.nan, math.nan, math.nan)


def robot_vector(values: dict | None, default: float = 0.0) -> np.ndarray | None:
    if values is None:
        return None
    vector = np.full(len(ROBOT_JOINTS), default)
    for name, value in values.items():
        vector[ROBOT_JOINTS.index(name)] = value
    return vector


def dance_vector(values: dict) -> np.ndarray:
    return np.array([values.get(name, 0.0) for name in DANCE_JOINTS])


def write_record(
    root: Path,
    states: list[State],
    steps: list[Step],
    options: DanceOptions | None = None,
    robot_model: str = "M",
    outcome: str = "completed",
    capacity: int | None = None,
    run_extra: dict | None = None,
) -> Path:
    """A run directory as the runtime writes it: steps.csv and run.json (:class:`DanceLog`), state.npz
    (:class:`StateRecorder`)."""
    options = options or DanceOptions(mode="playback")
    log = DanceLog(root / f"20261201_120000_dance-{options.mode}", len(steps), DANCE_JOINTS, len(DANCE_JOINTS) + 3)
    for step in steps:
        log.add(
            (step.time, step.lateness, step.age, step.motion_time, step.link_distance, step.base_error),
            np.array(step.odometry),
            np.array(step.reference_base),
            np.zeros(3),
            dance_vector(step.q),
            dance_vector(step.controller),
            dance_vector(step.q),
            dance_vector(step.q),
            np.full(len(DANCE_JOINTS) + 3, np.nan),
            np.array(step.timing),
        )
    metadata = {
        "mode": options.mode,
        "options": asdict(options),
        "robot_model": robot_model,
        "outcome": {"result": outcome, "reason": ""},
        **(run_extra or {}),
    }
    directory = log.write(metadata)
    recorder = StateRecorder(ROBOT_JOINTS, capacity or max(len(states), 1))
    recorder.start("idle")
    for state in states:
        recorder.set_phase(state.phase)
        recorder.add(
            SimpleNamespace(
                timestamp=state.robot_time,
                position=robot_vector(state.position),
                velocity=robot_vector(state.velocity),
                torque=robot_vector(state.torque),
                current=robot_vector(state.current),
                temperature=robot_vector(state.temperature, default=25.0),
                target_position=robot_vector(state.target_position or state.position),
            ),
            state.received,
            np.array(state.odometry),
        )
    recorder.write(
        directory / "state.npz",
        {
            "dance_joint_names": np.array(DANCE_JOINTS),
            "dance_ids": np.array([ROBOT_JOINTS.index(name) for name in DANCE_JOINTS]),
            "command_velocity_limit": np.array([URDF_VELOCITY_LIMIT[name] for name in DANCE_JOINTS]),
            "urdf_velocity_limit": np.array([URDF_VELOCITY_LIMIT[name] for name in DANCE_JOINTS]),
            "command_acceleration_limit": np.full(len(DANCE_JOINTS), 80.0),
        },
    )
    return directory


def phased_states(counts: dict[str, int], make=None) -> list[State]:
    """States 5 ms apart in the phases and numbers of ``counts``; ``make(phase, index in phase, state)`` fills one."""
    states = []
    for phase, count in counts.items():
        for k in range(count):
            state = State(phase, STATE_PERIOD * len(states), robot_time=100.0 + STATE_PERIOD * len(states))
            if make is not None:
                make(phase, k, state)
            states.append(state)
    return states


def plain_steps(count: int) -> list[Step]:
    return [Step(STEP_PERIOD * k, STEP_PERIOD * k) for k in range(count)]


def rewrite_run(directory: Path, change) -> None:
    run = json.loads((directory / "run.json").read_text())
    change(run)
    (directory / "run.json").write_text(json.dumps(run))


# -- the dance-phase figures


def test_summary_numbers_of_a_synthetic_run(tmp_path):
    # the dance's own numbers; the posture move before it has larger ones that must not count
    speed = {"posture": [9.0] * 3, "dance": [1.0, 4.0, -2.0, 1.0, 0.5]}
    torque = {"posture": [500.0] * 3, "dance": [100.0, 300.0, -250.0, 40.0, 10.0]}
    current = {"posture": [12.0] * 3, "dance": [1.0, 2.0, -6.5, 3.0, 1.0]}
    reference = {"posture": [0.3] * 3, "dance": [0.0, 0.02, 0.07, -0.03, 0.0]}

    def make(phase, k, state):
        state.velocity = {name: 0.01 * (i + 1) for i, name in enumerate(DANCE_JOINTS)}
        if phase in speed:
            state.velocity["right_arm_3"] = speed[phase][k]
            state.torque = {"torso_1": torque[phase][k], "right_arm_3": 0.1 * torque[phase][k]}
            state.current = {"right_arm_3": current[phase][k]}
            state.position = {"right_arm_3": 0.5}
            state.target_position = {"right_arm_3": 0.5 + reference[phase][k]}

    states = phased_states({"idle": 2, "posture": 3, "dance": 5, "stop": 2}, make)
    steps = [Step(STEP_PERIOD * k, 0.02 * k, link_distance=d) for k, d in enumerate((0.05, 0.029, 0.025, 0.028, 0.05))]
    summary = tool().summarize(write_record(tmp_path, states, steps))

    dance = summary["dance_phase"]
    assert summary["summary_version"] == 2
    assert summary["safety"] == json.loads(json.dumps(asdict(DanceSafetyConfig())))
    assert dance["peak_speed_over_urdf_limit"]["right_arm_3"] == round(4.0 / 3.1416, 3)
    assert next(iter(dance["peak_speed_over_urdf_limit"])) == "right_arm_3"
    joint, error = next(iter(dance["controller_reference_error_rad_max"].items()))
    assert joint == "right_arm_3" and error == pytest.approx(0.07, abs=1e-6)
    assert list(dance["peak_torque_nm"].items())[:2] == [("torso_1", 300.0), ("right_arm_3", 30.0)]
    assert next(iter(dance["peak_current_a"].items())) == ("right_arm_3", 6.5)
    assert summary["link_distance"] == {
        "min_cm": 2.5,
        "at_motion_time_s": 0.04,
        "time_under_3cm_s": 0.03,
        "longest_under_3cm_s": 0.03,
    }
    assert summary["states"]["count"] == 12 and summary["states"]["dropped"] == 0
    assert summary["states"]["dance_recorded_s"] == pytest.approx(5 * STATE_PERIOD, abs=0.006)
    # no arm_6 current, so no ratio to judge the core by: the torques are taken as recorded
    assert summary["arm6_torque_scale"] == {"factor": 1.0, "measured_torque_per_ampere": None, "legacy_core": False}
    assert summary["warnings"] == []


def test_temperature_rise_covers_the_dance_phase_only(tmp_path):
    # (torso_1, torso_2); torso_2 reports later in the dance than torso_1
    temperatures = {
        "idle": [(30.0, 30.0)] * 2,
        "posture": [(28.0, 28.0)] * 3,
        "dance": [(math.nan, math.nan), (29.0, math.nan), (30.0, math.nan), (31.0, 40.0), (32.0, 41.0)],
        "stop": [(45.0, 41.0)],
    }

    def make(phase, k, state):
        state.temperature = dict(zip(("torso_1", "torso_2"), temperatures[phase][k], strict=True))

    summary = tool().summarize(
        write_record(tmp_path, phased_states({p: len(t) for p, t in temperatures.items()}, make), plain_steps(3))
    )
    rise = summary["dance_phase"]["temperature_rise_c"]
    # each joint from its own first reading in the dance: torso_1 from 29, not from the idle state before the posture
    # move (30), nor from the first state where every joint reads (31)
    assert rise["torso_1"] == 3.0 and rise["torso_2"] == 1.0
    assert max(rise.values()) == 3.0
    assert summary["dance_phase"]["temperature_max_c"] == 41.0
    assert summary["states"]["temperature_max_c"] == 45.0


# -- the run's own stop lines


STOP_LINES = DanceSafetyConfig(
    joint_speed_factor=2.0,
    max_tracking_error=0.12,
    min_link_distance=0.022,
    stage_half_size=(1.5, 0.5),
    max_base_position_error=0.4,
    max_state_age=0.08,
    max_loop_delay=0.04,
    max_base_yaw_error=0.7,
    max_start_posture_error=0.04,
)
"""Every stop line off its default: each must come from the run, not from the tool."""
SCHEDULE_SLIP_LIMIT = 0.09


def stop_line_record(tmp_path, mode="playback", use_base=True):
    options = DanceOptions(mode=mode, use_base=use_base, safety=STOP_LINES)

    def make(phase, k, state):
        # the runtime checks the speed in the dance loop only: the faster posture move must not count
        if phase == "posture":
            state.velocity = {"right_arm_3": 9.0}
        if phase == "dance":
            state.velocity = {"right_arm_3": 4.0 if k == 2 else 1.0}

    steps = [
        Step(0.00, 0.00, lateness=0.03, age=0.002, link_distance=0.05, base_error=0.01, odometry=(0.1, 0.0, 0.0)),
        Step(
            0.01,
            0.01,
            lateness=0.001,
            age=0.004,
            link_distance=0.025,
            base_error=0.1,
            odometry=(0.6, -0.3, -0.1),
            reference_base=(0.6, -0.3, 0.1),
            q={"right_arm_3": 0.5},
            controller={"right_arm_3": 0.56},
            timing=(0.01, 0.002, 0.0005, 0.003),
        ),
        Step(
            0.02,
            0.02,
            lateness=0.002,
            age=0.003,
            link_distance=0.03,
            base_error=0.05,
            odometry=(0.2, 0.1, -3.1),
            reference_base=(0.2, 0.1, 3.1),
            # a controller without a reference reads 100 or more: the runtime does not judge that step
            controller={"head_0": 150.0},
            timing=(0.02, 0.002, 0.0005, 0.001),
        ),
    ]
    run_extra = {"schedule_slip_limit_s": SCHEDULE_SLIP_LIMIT, "start_posture_error_rad": 0.01}
    states = phased_states({"idle": 2, "posture": 2, "dance": 5, "stop": 2}, make)
    return write_record(tmp_path / mode, states, steps, options, run_extra=run_extra)


def test_closest_to_stop_uses_the_runs_own_thresholds(tmp_path):
    summary = tool().summarize(stop_line_record(tmp_path))
    stops = summary["closest_to_stop"]
    assert summary["safety"] == json.loads(json.dumps(asdict(STOP_LINES)))
    ratio = 4.0 / 3.1416
    assert {name: (entry["stop_at"], entry["fraction"]) for name, entry in stops.items()} == {
        "joint_speed": (2.0, round(ratio / 2.0, 3)),
        "tracking": (0.12, 0.5),
        # a lower bound: the stop line over the value
        "link_distance": (0.022, 0.88),
        "base_path": (0.4, 0.25),
        "base_yaw": (0.7, round(0.2 / 0.7, 3)),
        # the larger of the two axes
        "stage": ([1.5, 0.5], 0.6),
        "state_age": (0.08, 0.05),
        "loop_delay": (0.04, 0.05),
        "schedule_slip": (SCHEDULE_SLIP_LIMIT, round(0.003 / SCHEDULE_SLIP_LIMIT, 3)),
        "start_posture": (0.04, 0.25),
    }
    assert stops["joint_speed"] == {
        "value": round(ratio, 3),
        "stop_at": 2.0,
        "fraction": round(ratio / 2.0, 3),
        "unit": "x URDF limit",
        "joint": "right_arm_3",
        "stopped_the_run": False,
    }
    assert stops["tracking"]["value"] == pytest.approx(0.06, abs=1e-6) and stops["tracking"]["joint"] == "right_arm_3"
    assert stops["link_distance"]["value"] == 0.025 and stops["link_distance"]["margin_cm"] == 0.3
    assert stops["base_path"]["value"] == 0.1
    # the heading is compared wrapped: 3.1 and -3.1 rad are 0.08 rad apart
    assert stops["base_yaw"]["value"] == pytest.approx(0.2)
    assert stops["stage"]["value"] == [0.6, 0.3]
    assert stops["state_age"]["value"] == 0.004
    # the first step (0.03 s late) is not held against the clock
    assert stops["loop_delay"]["value"] == 0.002
    assert stops["schedule_slip"]["value"] == 0.003
    assert stops["start_posture"]["value"] == 0.01
    assert not any(entry["stopped_the_run"] for entry in stops.values())


STOP_REASONS = {
    "link_distance": "[self_collision] Links 'link_torso_2' and 'link_right_arm_5' are 1.9 cm apart.",
    "tracking": "[tracking] Joint 'head_0' is 0.153 rad from its reference.",
    "base_path": "[base_tracking] The base is 0.45 m from its path.",
    "base_yaw": "[base_tracking] The base heading is 0.75 rad from its path.",
    "loop_delay": "[loop_delay] The control step is 45 ms late.",
    "schedule_slip": "[loop_delay] The dance is 95 ms behind its clock (allowed: 90 ms).",
    "state_age": "[stale_state] The newest robot state is 85 ms old.",
    "stage": "[stage] The base left the stage: odometry (0.10, 0.52) m.",
    "start_posture": "[posture] The posture move ended 0.045 rad from the start posture at 'torso_1'.",
    "joint_speed": "[joint_speed] Joint 'right_arm_3' moves at 6.40 rad/s, 2.04 of its URDF limit (stop at 2.00).",
    None: "[control_manager] The control manager is MajorFault.",
}
"""The reason a run stopped (as the runtime words it) by the ``closest_to_stop`` entry it names."""


@pytest.mark.parametrize("check", list(STOP_REASONS), ids=lambda check: check or "no-entry")
def test_the_check_that_stopped_a_run_is_marked(tmp_path, check):
    directory = stop_line_record(tmp_path)
    rewrite_run(directory, lambda run: run.update(outcome={"result": "stopped", "reason": STOP_REASONS[check]}))
    stops = tool().summarize(directory)["closest_to_stop"]
    # the step that crossed the line is not logged, so the mark and not the fraction says where the run stopped
    assert [name for name, entry in stops.items() if entry["stopped_the_run"]] == ([check] if check else [])


def test_a_dry_run_and_a_record_without_safety_settings(tmp_path):
    dry = tool().summarize(stop_line_record(tmp_path, mode="dry-run"))["closest_to_stop"]
    # a dry run sends nothing and moves nothing: no tracking, base, stage or start posture stop
    assert set(dry) == {"joint_speed", "link_distance", "state_age", "loop_delay", "schedule_slip"}

    directory = stop_line_record(tmp_path)
    rewrite_run(directory, lambda run: run["options"].pop("safety"))
    summary = tool().summarize(directory)
    assert summary["safety"] is None and "closest_to_stop" not in summary


def test_base_error_is_left_out_without_the_base(tmp_path):
    still = tool().summarize(stop_line_record(tmp_path / "still", use_base=False))
    assert "base_path_error_m" not in still
    assert "base_path" not in still["closest_to_stop"] and "base_yaw" not in still["closest_to_stop"]
    # the stage is still checked: the base may drift
    assert "stage" in still["closest_to_stop"]
    driven = tool().summarize(stop_line_record(tmp_path / "driven"))
    assert driven["base_path_error_m"] == {"mean": round((0.01 + 0.1 + 0.05) / 3, 3), "max": 0.1}


# -- records cut short


def test_cut_short_record_is_flagged(tmp_path, capsys):
    # a 2 s dance at 200 states per second with room for 1.5 s of states
    states = phased_states({"idle": 20, "posture": 80, "dance": 400, "stop": 20})
    directory = write_record(tmp_path, states, plain_steps(200), capacity=300)
    summary = tool().summarize(directory)
    assert summary["states"]["dropped"] == 220
    assert summary["states"]["dance_recorded_s"] == pytest.approx(1.0, abs=0.01)
    assert summary["warnings"] == [
        "220 robot states were not kept: the state buffer was full and the record ends early",
        "the record has no stop phase: it ends before the run did",
        "the states cover 1.0 s of the dance, the steps 2.0 s",
    ]
    assert tool().main([str(directory)]) == 0
    printed = capsys.readouterr().err.splitlines()
    assert printed == [f"warning: {directory}: {line}" for line in summary["warnings"]]


def test_a_declined_run_without_a_stop_phase_is_complete(tmp_path):
    # runtimes before 2026-12 wrote a declined run's record before its stop phase
    states = phased_states({"idle": 20, "posture": 20})
    summary = tool().summarize(write_record(tmp_path, states, [], outcome="declined"))
    assert summary["warnings"] == [] and "steps" not in summary and "dance_phase" not in summary


# -- strict JSON


def test_strict_turns_numpy_values_and_non_finite_numbers_into_json():
    value = {"a": np.float32("nan"), "b": np.array([1.0, np.inf]), "c": np.int64(3), "d": (np.bool_(True), -math.inf)}
    assert tool().strict(value) == {"a": None, "b": [1.0, None], "c": 3, "d": [True, None]}


def test_summary_is_strict_json(tmp_path):
    # currents and the battery not reported (NaN), no step lateness, and a speed stop turned off
    options = DanceOptions(mode="playback", safety=DanceSafetyConfig(joint_speed_factor=math.inf))
    steps = [Step(STEP_PERIOD * k, STEP_PERIOD * k, lateness=math.nan) for k in range(3)]
    directory = write_record(tmp_path, phased_states({"idle": 2, "dance": 5, "stop": 2}), steps, options)
    assert "Infinity" in (directory / "run.json").read_text()
    summary = tool().summarize(directory)
    json.dumps(summary, allow_nan=False)
    assert summary["safety"]["joint_speed_factor"] is None and "joint_speed" not in summary["closest_to_stop"]
    assert summary["steps"]["step_lateness_ms_p99"] is None
    assert summary["dance_phase"]["peak_current_a"] == {} and "battery" not in summary

    output = tmp_path / "summary.json"
    assert tool().main([str(directory), "--json", str(output)]) == 0
    text = output.read_text()
    assert "NaN" not in text and "Infinity" not in text
    assert json.loads(text)[0]["summary_version"] == 2


# -- the exported motion


def test_export_motion_returns_the_file_it_wrote(tmp_path):
    def make(phase, k, state):
        state.position = {name: 0.01 * i + 0.1 * k for i, name in enumerate(ROBOT_JOINTS)}
        state.odometry = (0.1 * k, 0.2, 0.3)

    directory = write_record(tmp_path, phased_states({"idle": 2, "posture": 3, "dance": 20, "stop": 2}, make), [])
    written = tool().export_motion(directory, tmp_path / "measured")
    assert written == tmp_path / "measured.npz" and written.is_file()
    with np.load(written) as motion:
        names = [str(n) for n in motion["dof_names"]]
        assert names == ["base_x", "base_y", "base_yaw", *DANCE_JOINTS]
        assert float(motion["fps"]) == 100.0 and motion["dof_positions"].shape[1] == 25
        first = {name: 0.01 * i for i, name in enumerate(ROBOT_JOINTS)}
        expected = [0.0, 0.2, 0.3, *(first[name] for name in DANCE_JOINTS)]
        np.testing.assert_allclose(motion["dof_positions"][0], expected, atol=1e-6)
        metadata = json.loads(str(motion["metadata"]))
    assert metadata["kind"] == "measured" and metadata["time_base"] == "robot_time"
    assert metadata["complete"] is True and metadata["warnings"] == []


def test_export_motion_names_the_hardware_version_of_the_run(tmp_path):
    def exported_record(name: str, robot_model: str = "M", **run_extra) -> dict | None:
        states = phased_states({"idle": 2, "dance": 20, "stop": 2}, lambda phase, k, state: None)
        directory = write_record(tmp_path / name, states, [], robot_model=robot_model, run_extra=run_extra)
        with np.load(tool().export_motion(directory, tmp_path / f"{name}.npz")) as motion:
            return json.loads(str(motion["metadata"])).get("robot_model")

    def versions(robot: object) -> dict:
        return {"robot_model_version": {"bundle": "v1.3", "robot": robot, "reported": "", "stated": robot}}

    # the version the run went ahead on, in the form of the motion format's keys
    assert exported_record("v13", **versions("v1.3")) == {"key": "m_v1.3", "version": "v1.3"}
    assert exported_record("patch", **versions("V1.2.1")) == {"key": "m_v1.2", "version": "v1.2"}
    # a record of before the version check, a version that is none, or a model tools/dance has no description for:
    # no entry, and the motion is read as before
    assert exported_record("before") is None
    assert exported_record("unreadable", **versions("")) is None
    assert exported_record("no_text", **versions(None)) is None
    assert exported_record("model_a", robot_model="A", **versions("v1.2")) is None


def constant_speed_record(tmp_path, robot_time):
    """A dance whose left_arm_1 moves at 0.3 rad/s on the robot's clock, which stamps its states 4 and 6 ms apart;
    they arrive 5 ms apart give or take 1 ms of callback latency."""
    stamps = 100.0 + np.concatenate([[0.0], np.cumsum(np.tile([0.004, 0.006], 40))])

    def make(phase, k, state):
        state.robot_time = robot_time(stamps[k]) if phase == "dance" else math.nan
        if phase == "dance":
            state.received = 0.01 + 0.005 * k + 0.001 * (k % 3 - 1)
            state.position = {"left_arm_1": 0.3 * (stamps[k] - stamps[0])}

    return write_record(tmp_path, phased_states({"idle": 2, "dance": len(stamps), "stop": 2}, make), [])


def test_export_motion_uses_robot_time(tmp_path):
    column = 3 + DANCE_JOINTS.index("left_arm_1")
    written = tool().export_motion(constant_speed_record(tmp_path / "stamped", lambda t: t), tmp_path / "a.npz")
    with np.load(written) as motion:
        np.testing.assert_allclose(motion["dof_velocities"][:, column], 0.3, atol=1e-5)
        assert json.loads(str(motion["metadata"]))["time_base"] == "robot_time"

    # without the robot's clock the receive time is used, and its jitter shows in the velocities
    written = tool().export_motion(constant_speed_record(tmp_path / "unstamped", lambda t: math.nan), tmp_path / "b")
    with np.load(written) as motion:
        assert np.abs(motion["dof_velocities"][:, column] - 0.3).max() > 0.01
        assert json.loads(str(motion["metadata"]))["time_base"] == "received"

    # nor is a clock that steps back once, finite as it is
    stepping_back = constant_speed_record(tmp_path / "stepping", lambda t: t if t < 100.1 else t - 0.01)
    with np.load(tool().export_motion(stepping_back, tmp_path / "c")) as motion:
        assert json.loads(str(motion["metadata"]))["time_base"] == "received"


def test_export_motion_of_a_dance_shorter_than_two_frames(tmp_path):
    # a run stopped at its first step: 2 states 5 ms apart make one 100 Hz frame, and no velocity
    directory = write_record(tmp_path, phased_states({"idle": 2, "dance": 2, "stop": 2}), [])
    with pytest.raises(SystemExit, match="shorter than two motion frames"):
        tool().export_motion(directory, tmp_path / "short")
    assert not (tmp_path / "short.npz").exists()


# -- motor current against the drive's firmware limit


RIGHT_ARM_3_CURRENT = ((100, 130, 9.1), (130, 150, 8.7), (150, 170, 8.5))
"""(first, end, A) dance states of right_arm_3 against its 9 A limit: over it (1.011), within 5 % under it (0.967),
just below that (0.944)."""


def current_record(tmp_path, robot_model, ratio=None, arm6_current=None):
    """A 2 s dance at 200 states per second: right_arm_3 as :data:`RIGHT_ARM_3_CURRENT`, every other joint at 1 A.

    ``ratio`` makes the arm_6 torques ``ratio`` times their ``arm6_current(k)``.
    """

    def make(phase, k, state):
        state.current = {name: 1.0 for name in DANCE_JOINTS}
        state.torque = {name: 1.0 for name in DANCE_JOINTS}
        for first, end, amperes in RIGHT_ARM_3_CURRENT:
            if phase == "dance" and first <= k < end:
                state.current["right_arm_3"] = amperes
        if arm6_current is not None:
            for name in ("right_arm_6", "left_arm_6"):
                current = arm6_current(k)
                state.current[name] = current
                # near zero current the reported torque is mostly rounding
                state.torque[name] = ratio * current if not current < 0.05 else 0.5

    states = phased_states({"idle": 10, "dance": 400, "stop": 10}, make)
    return write_record(tmp_path / robot_model, states, plain_steps(200), robot_model=robot_model)


def test_summary_reports_current_against_the_firmware_limit(tmp_path):
    dance = tool().summarize(current_record(tmp_path, "M"))["dance_phase"]
    assert dance["peak_current_over_firmware_limit"]["right_arm_3"] == pytest.approx(1.011)
    assert next(iter(dance["peak_current_over_firmware_limit"])) == "right_arm_3"
    # from 0.95 of the limit on: the 30 states over it and the 20 within 5 % under it, 5 ms each
    assert dance["time_at_current_limit_s"] == {"right_arm_3": 0.25}
    # the table holds Model M's drives only
    model_a = tool().summarize(current_record(tmp_path, "A"))["dance_phase"]
    assert "peak_current_over_firmware_limit" not in model_a and "time_at_current_limit_s" not in model_a


def test_drive_current_limits_of_the_model_m_joints():
    limit = tool().drive_current_limit
    assert [limit(f"torso_{i}") for i in range(6)] == [46.0] * 3 + [23.0] * 3
    assert [limit(f"left_arm_{i}") for i in range(7)] == [14.0, 14.0, 14.0, 9.0, 7.0, 7.0, 4.0]
    assert limit("right_arm_6") == 4.0 and limit("head_0") == limit("head_1") == 7.0
    assert math.isnan(limit("wheel_fr"))


# -- arm_6 torques of cores before 4cea75c


def arm6_current(k):
    # most samples near zero, where the ratio is noise and would decide the median without the current threshold
    return 0.01 if k % 5 < 3 else 0.2 + 1.3 * (k % 7) / 6


@pytest.mark.parametrize(
    ("ratio", "legacy"),
    [(200 * 0.0837, True), (200 * 0.0414, False)],
    ids=["legacy-core", "4cea75c-core"],
)
def test_arm6_torque_of_a_legacy_core_is_scaled(tmp_path, ratio, legacy):
    summary = tool().summarize(current_record(tmp_path, "M", ratio=ratio, arm6_current=arm6_current))
    factor = 0.0414 / 0.0837 if legacy else 1.0
    assert summary["arm6_torque_scale"] == {
        "factor": round(factor, 4),
        "measured_torque_per_ampere": pytest.approx(ratio, abs=1e-3),
        "legacy_core": legacy,
    }
    peak = summary["dance_phase"]["peak_torque_nm"]
    assert peak["right_arm_6"] == peak["left_arm_6"] == round(ratio * 1.5 * factor, 1)


def test_arm6_without_current_keeps_the_torques(tmp_path):
    # e.g. a simulator: no current, so nothing to judge the core by
    summary = tool().summarize(current_record(tmp_path, "M", ratio=16.74, arm6_current=lambda k: math.nan))
    assert summary["arm6_torque_scale"] == {"factor": 1.0, "measured_torque_per_ampere": None, "legacy_core": False}


# -- torque and current against the limits of a --limits-from file


TEST_LIMITS = {
    "gear_peak_torque": {**dict.fromkeys(DANCE_JOINTS, 100.0), "torso_1": 400.0},
    "gear_repeated_torque": {**dict.fromkeys(DANCE_JOINTS, 50.0), "torso_1": 200.0},
    "drive_peak_torque": dict.fromkeys(DANCE_JOINTS, 150.0),
    "current_limit": {**dict.fromkeys(DANCE_JOINTS, 10.0), "right_arm_3": 5.0},
}
"""Round numbers that are not the robot's: every ratio must come from the file, none from the tool's own tables."""
LIMIT_KEYS = ("peak_torque_over_gear_rating", "time_above_repeated_rating_s", "peak_current_over_limit")


def write_limits(
    path: Path, tables: dict | None = None, without: str | None = None, robot_model: str | None = None
) -> Path:
    """A limits file of ``tables`` (default :data:`TEST_LIMITS`), the joint ``without`` left out of every table;
    ``robot_model`` goes to ``source`` as the writer puts it."""
    tables = {key: {n: v for n, v in table.items() if n != without} for key, table in (tables or TEST_LIMITS).items()}
    source = {"written_by": "a test", **({"robot_model": robot_model} if robot_model else {})}
    path.write_text(json.dumps({**tables, "source": source}))
    return path


def limits_record(tmp_path) -> Path:
    # the posture move's torques and currents are larger than the dance's and must not count
    torque = {"posture": [500.0] * 3, "dance": [100.0, 300.0, -250.0, 200.0, 10.0]}
    current = {"posture": [12.0] * 3, "dance": [1.0, 2.0, -6.5, 3.0, 1.0]}

    def make(phase, k, state):
        if phase in torque:
            # torso_2 would lead every ratio (90 of 100) if the file listed it
            state.torque = {"torso_1": torque[phase][k], "right_arm_3": 0.1 * torque[phase][k], "torso_2": 90.0}
            state.current = {"right_arm_3": current[phase][k]}

    states = phased_states({"idle": 2, "posture": 3, "dance": 5, "stop": 2}, make)
    return write_record(tmp_path, states, plain_steps(5))


def test_summary_reports_torque_against_limits(tmp_path):
    directory = limits_record(tmp_path / "run")
    limits = write_limits(tmp_path / "limits.json", without="torso_2")
    plain, rated = tool().summarize(directory), tool().summarize(directory, limits)
    dance = rated["dance_phase"]
    # torso_1 peaks at 300 of 400 and is above 200 in two dance states, 5 ms each (the state at exactly 200 is not
    # above it, as the lab's torque report counts); right_arm_3 peaks at 30 of 100
    assert list(dance["peak_torque_over_gear_rating"].items())[:2] == [("torso_1", 0.75), ("right_arm_3", 0.3)]
    assert dance["time_above_repeated_rating_s"] == {"torso_1": 0.01}
    assert next(iter(dance["peak_current_over_limit"].items())) == ("right_arm_3", 1.3)
    # a joint the file does not list has no figure, and the reader is told
    assert all("torso_2" not in dance[key] for key in LIMIT_KEYS)
    assert rated["warnings"] == [
        *plain["warnings"],
        "the limits file does not list torso_2: no torque or current ratio",
    ]
    assert rated["limits_from"] == str(limits)
    # without the file nothing changes; with it, the keys and the warning are only added
    assert all(key not in plain["dance_phase"] for key in LIMIT_KEYS) and "limits_from" not in plain
    del rated["limits_from"]
    rated["warnings"] = plain["warnings"]
    for key in LIMIT_KEYS:
        del dance[key]
    assert rated == plain


def test_limit_ratios_take_the_corrected_arm6_torque_and_any_robot_model(tmp_path):
    # arm_6 reaches 25.1 N*m at 1.5 A as recorded, 12.4 corrected: only the uncorrected torque is above 20
    repeated = {**TEST_LIMITS["gear_repeated_torque"], "right_arm_6": 20.0, "left_arm_6": 10.0}
    limits = write_limits(tmp_path / "limits.json", {**TEST_LIMITS, "gear_repeated_torque": repeated})
    ratio, factor = 200 * 0.0837, 0.0414 / 0.0837
    summary = tool().summarize(current_record(tmp_path, "M", ratio=ratio, arm6_current=arm6_current), limits)
    assert summary["arm6_torque_scale"]["legacy_core"] is True
    dance = summary["dance_phase"]
    # arm_6 peaks at 1.5 A: the legacy core's torque times 0.0414 / 0.0837 is what the gear ratings are compared with
    expected = round(ratio * 1.5 * factor / 100.0, 3)
    assert dance["peak_torque_over_gear_rating"]["right_arm_6"] == dance["peak_torque_over_gear_rating"]["left_arm_6"]
    assert dance["peak_torque_over_gear_rating"]["right_arm_6"] == pytest.approx(expected, abs=1e-3)
    above_10 = sum(ratio * factor * arm6_current(k) > 10.0 for k in range(400)) * STATE_PERIOD
    assert above_10 > 0
    assert dance["time_above_repeated_rating_s"] == pytest.approx({"left_arm_6": above_10}, abs=1e-3)
    # the file's current limit (5 A), not the tool's Model M table (9 A)
    assert dance["peak_current_over_limit"]["right_arm_3"] == round(9.1 / 5.0, 3)
    assert dance["peak_current_over_firmware_limit"]["right_arm_3"] == pytest.approx(1.011)
    # the tool's own table is Model M's; the file is applied to any record, quietly when it names no model
    model_a = tool().summarize(current_record(tmp_path, "A"), limits)
    assert "peak_current_over_firmware_limit" not in model_a["dance_phase"]
    assert model_a["dance_phase"]["peak_current_over_limit"]["right_arm_3"] == round(9.1 / 5.0, 3)
    assert model_a["warnings"] == []


def test_a_limits_file_for_another_model_or_other_joints_is_flagged(tmp_path, capsys):
    # the figures stay: the reader decides whether the other model's limits hold for this robot
    model_a = tool().summarize(current_record(tmp_path, "A"), write_limits(tmp_path / "m.json", robot_model="M"))
    assert model_a["warnings"] == [
        "the limits file is for Model M, the record is Model A: its torque and current ratios use Model M's limits"
    ]
    assert model_a["dance_phase"]["peak_current_over_limit"]["right_arm_3"] == round(9.1 / 5.0, 3)
    lower_case = write_limits(tmp_path / "m_lower.json", robot_model="m")
    assert tool().summarize(current_record(tmp_path, "M"), lower_case)["warnings"] == []
    # a hand-written file keyed by actuator group loads, but names no joint of the record
    by_group = {key: {"arm_elbow": 28.0, "torso_lower": 300.0} for key in TEST_LIMITS}
    groups = write_limits(tmp_path / "groups.json", by_group)
    assert tool().main([str(limits_record(tmp_path / "run")), "--limits-from", str(groups)]) == 0
    printed = capsys.readouterr()
    assert all(json.loads(printed.out)["dance_phase"][key] == {} for key in LIMIT_KEYS)
    assert "warning: " in printed.err and "the limits file lists none of the record's dance joints" in printed.err


def _without_table(tables: dict, key: str) -> dict:
    return {k: v for k, v in tables.items() if k != key}


BAD_LIMITS = {
    "not-json": ("{", "is not JSON"),
    "a-list": ("[]", "not a JSON object"),
    "missing-table": (_without_table(TEST_LIMITS, "current_limit"), r"has no table \['current_limit'\]"),
    "empty-table": ({**TEST_LIMITS, "drive_peak_torque": {}}, "not a non-empty object"),
    "nan": ({**TEST_LIMITS, "current_limit": {"torso_1": math.nan}}, "not a finite number above zero"),
    "zero": ({**TEST_LIMITS, "gear_peak_torque": {**TEST_LIMITS["gear_peak_torque"], "head_0": 0}}, "above zero"),
    "bool": ({**TEST_LIMITS, "gear_repeated_torque": {"torso_1": True}}, "above zero"),
    "text": ({**TEST_LIMITS, "gear_peak_torque": {"torso_1": "647"}}, "above zero"),
    # a JSON integer too large for a float
    "huge-integer": ({**TEST_LIMITS, "gear_repeated_torque": {"torso_1": 10**400}}, "above zero"),
    "other-joints": (
        {**TEST_LIMITS, "current_limit": _without_table(TEST_LIMITS["current_limit"], "head_1")},
        r"name different joints: \['head_1'\]",
    ),
}


@pytest.mark.parametrize("case", list(BAD_LIMITS))
def test_bad_limits_files_are_rejected(tmp_path, case):
    content, message = BAD_LIMITS[case]
    path = tmp_path / "limits.json"
    # json.dumps writes NaN as the bare token NaN, as a hand-edited file could
    path.write_text(content if isinstance(content, str) else json.dumps(content))
    with pytest.raises(ValueError, match=message):
        tool().load_limits(path)
    # a usage error (status 2), before any run is read
    with pytest.raises(SystemExit) as stopped:
        tool().main([str(tmp_path / "no-run"), "--limits-from", str(path)])
    assert stopped.value.code == 2


def test_limits_from_on_the_command_line(tmp_path, capsys):
    directory = limits_record(tmp_path / "run")
    limits = write_limits(tmp_path / "limits.json")
    output = tmp_path / "summary.json"
    assert tool().main([str(directory), "--limits-from", str(limits), "--json", str(output)]) == 0
    written = json.loads(output.read_text())[0]
    assert written["limits_from"] == str(limits)
    assert written["dance_phase"]["peak_torque_over_gear_rating"]["torso_2"] == 0.9
    assert json.loads(capsys.readouterr().out) == written
    # a file that is not there is a usage error too
    with pytest.raises(SystemExit) as stopped:
        tool().main([str(directory), "--limits-from", str(tmp_path / "missing.json")])
    assert stopped.value.code == 2


# -- the robot's records


def robot_records() -> list[Path]:
    return sorted(path for path in UPC_1_60.glob("*_dance-*") if (path / "run.json").is_file())


def record_files(directory: Path) -> dict[str, tuple[int, int]]:
    return {str(p.relative_to(directory)): (p.stat().st_size, p.stat().st_mtime_ns) for p in directory.rglob("*")}


def test_robot_1_60_records_are_from_a_legacy_core(tmp_path):
    records = robot_records()
    if not records:
        pytest.skip(f"no robot records: {UPC_1_60}")
    before = record_files(UPC_1_60)
    summaries = {path.name: tool().summarize(path) for path in records}
    with_limits = tool().summarize(UPC_1_60 / "20261124_112103_dance-control", write_limits(tmp_path / "limits.json"))
    # the robot's records are evidence: the analysis only reads them
    assert record_files(UPC_1_60) == before
    # a file of the record's 22 dance joints adds the figures and no warning
    assert all(with_limits["dance_phase"][key] for key in LIMIT_KEYS)
    assert with_limits["warnings"] == summaries["20261124_112103_dance-control"]["warnings"]
    for summary in summaries.values():
        json.dumps(summary, allow_nan=False)
    legacy = {name: summary for name, summary in summaries.items() if name.startswith(LEGACY_CORE_DAYS)}
    assert len(legacy) == 24
    for summary in legacy.values():
        if "states" in summary:
            assert summary["arm6_torque_scale"]["legacy_core"] is True
            assert summary["arm6_torque_scale"]["measured_torque_per_ampere"] == pytest.approx(16.74, abs=0.01)
    complete = summaries["20261124_105304_dance-playback"]
    assert complete["dance_phase"]["temperature_rise_c"]["torso_1"] == 2.0
    assert complete["closest_to_stop"]["joint_speed"]["value"] == 1.14
    assert complete["closest_to_stop"]["joint_speed"]["joint"] == "left_arm_3"
    control = summaries["20261124_110731_dance-control"]
    assert control["closest_to_stop"]["joint_speed"]["stop_at"] == 2.0
    assert control["closest_to_stop"]["link_distance"]["margin_cm"] == 0.04
    cut = summaries["20261123_174401_dance-playback"]
    assert len(cut["warnings"]) == 3 and cut["states"]["dropped"] == 3567
    current = summaries["20261124_112103_dance-control"]["dance_phase"]
    assert current["peak_current_over_firmware_limit"]["left_arm_3"] == 0.999
    assert current["time_at_current_limit_s"]["right_arm_3"] == 0.125
