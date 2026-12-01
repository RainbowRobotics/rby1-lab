# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Dance stages against the fake robot: what is streamed (body, head and base), when a dance stops, the odometry."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fake_sdk import ControlManagerState, FakeClock, FakeRobot, FakeSdk

from rby1_reach_runtime.dance_contract import load_dance_contract
from rby1_reach_runtime.dance_io import DanceRobotIO
from rby1_reach_runtime.dance_session import (
    RUNTIME_BASE_VELOCITY_SOURCE,
    DanceObservationBuilder,
    DanceOptions,
    DanceSafetyConfig,
    DanceSession,
    odometry_velocity_body,
)

DEPLOY_DIR = Path(__file__).resolve().parents[1]
MOTION = DEPLOY_DIR.parent / "src/rby1_lab/assets/data/motions/test_groove.npz"


# the fixtures live in conftest.py, shared with the other dance test modules; these keep this module's names
@pytest.fixture()
def bundle(dance_bundle):
    return dance_bundle


@pytest.fixture()
def dynamics_a(dance_dynamics_a):
    return dance_dynamics_a


@pytest.fixture()
def dynamics(dance_dynamics):
    return dance_dynamics


def make_rig(
    bundle,
    dynamics,
    tmp_path,
    policy=None,
    confirm=True,
    model="M",
    robot_model=None,
    joint_offset=None,
    report=None,
    before_open=None,
):
    """A session on a fake robot of ``model``; ``robot_model`` is what the runtime is told (``--robot-model``).

    ``joint_offset`` ({joint name: rad}) moves the robot away from the bundle's default posture before the run;
    ``confirm`` answers every question (a bool) or is asked them (a callable); ``report`` receives the session's
    lines besides ``rig.lines``; ``before_open(robot, sdk)`` changes the fake robot before the session connects.
    """
    contract = load_dance_contract(bundle)
    clock = FakeClock()
    wheels = ("right_wheel", "left_wheel") if model == "A" else ("wheel_fr", "wheel_fl", "wheel_rr", "wheel_rl")
    joint_names = [
        *wheels,
        *(f"torso_{i}" for i in range(6)),
        *(f"right_arm_{i}" for i in range(7)),
        *(f"left_arm_{i}" for i in range(7)),
        "head_0",
        "head_1",
    ]
    start = np.zeros(len(joint_names))
    for name, value in zip(contract.joint_names, contract.default_joint_position, strict=False):
        start[joint_names.index(name)] = value
    for name, offset in (joint_offset or {}).items():
        start[joint_names.index(name)] += offset
    robot = FakeRobot(clock, dynamics, start, model_name=model)
    sdk = FakeSdk(robot)
    io = DanceRobotIO(sdk, "fake:50051", contract, now=clock.now, sleep=clock.sleep, robot_model=robot_model)
    lines = []

    def report_line(line):
        lines.append(line)
        if report is not None:
            report(line)

    ask = confirm if callable(confirm) else lambda question: confirm
    session = DanceSession(
        io, contract, policy, tmp_path, now=clock.now, sleep=clock.sleep, report=report_line, confirm=ask
    )
    if before_open is not None:
        before_open(robot, sdk)
    session.open(200.0)
    return SimpleNamespace(contract=contract, clock=clock, robot=robot, sdk=sdk, io=io, session=session, lines=lines)


def streamed(rig):
    return [command for command in rig.robot.commands if command["streamed"]]


def test_contract_and_motion(bundle):
    contract = load_dance_contract(bundle)
    motion = contract.load_motion()
    with np.load(MOTION) as data:
        names = [str(n) for n in data["dof_names"]]
        frame = 100
        t = frame / float(data["fps"])
        expected = data["dof_positions"][frame, [names.index(n) for n in contract.joint_names]]
    np.testing.assert_allclose(motion.sample(motion.joint_pos, t), expected, atol=1e-6)
    assert len(contract.joint_names) == 22 and contract.policy is None
    assert motion.duration == pytest.approx(24.0)


def test_dry_run_sends_nothing(bundle, dynamics, tmp_path):
    rig = make_rig(bundle, dynamics, tmp_path)
    result = rig.session.run(DanceOptions(mode="dry-run", duration=2.0))
    assert result.outcome == "completed", result.reason
    assert rig.robot.commands == [] and rig.robot.streams == []
    assert result.summary["steps"] == 200


def test_playback_streams_body_head_and_base_and_follows_the_path(bundle, dynamics, tmp_path):
    rig = make_rig(bundle, dynamics, tmp_path)
    result = rig.session.run(DanceOptions(mode="playback", speed_scale=0.5, duration=8.0, posture_duration=2.0))
    assert result.outcome == "completed", result.reason
    commands = streamed(rig)
    assert len(commands) == 801  # 800 steps and the command that stops the base
    # every streamed command carries all joint groups and the base
    for key in ("torso_command", "right_arm_command", "left_arm_command", "head_command", "mobility_command"):
        assert all(key in command for command in commands), key
    assert max(np.abs(c["mobility_command"]).max() for c in commands) > 0.1
    # the odometry follows the reference path of the motion (4 s of motion at half speed)
    motion = rig.session.motion
    reference = motion.sample(motion.base_pose, 4.0)
    assert np.hypot(*(rig.robot.base_pose[:2] - reference[:2])) < 0.05
    assert result.summary["base_error_m"]["max"] < 0.1
    # after the run the base comes to rest and the stream is closed
    assert np.allclose(commands[-1]["mobility_command"], 0.0)
    rig.clock.sleep(1.0)
    assert np.abs(rig.robot.base_velocity).max() < 1e-6
    assert rig.robot.streams[0].cancelled
    run = json.loads((result.log_directory / "run.json").read_text())
    assert run["outcome"]["result"] == "completed"


def test_base_leaving_the_stage_stops_the_dance(bundle, dynamics, tmp_path):
    rig = make_rig(bundle, dynamics, tmp_path)
    options = DanceOptions(mode="playback", speed_scale=1.0, duration=10.0, posture_duration=2.0)
    options.safety = DanceSafetyConfig(stage_half_size=(0.2, 0.2))
    result = rig.session.run(options)
    assert result.outcome == "stopped" and "[stage]" in result.reason
    rig.clock.sleep(1.0)
    assert np.abs(rig.robot.base_velocity).max() < 1e-6
    assert rig.robot.control_state == ControlManagerState.ControlState.Idle


def test_odometry_feedback_corrects_wheel_slip(bundle, dynamics, tmp_path):
    errors = {}
    for gain in (0.0, 1.5):
        rig = make_rig(bundle, dynamics, tmp_path / str(gain))
        rig.robot.base_slip = 0.8
        options = DanceOptions(
            mode="playback", speed_scale=0.5, duration=10.0, posture_duration=2.0, base_feedback_gain=gain
        )
        options.safety = DanceSafetyConfig(max_base_position_error=2.0)
        result = rig.session.run(options)
        assert result.outcome == "completed", result.reason
        errors[gain] = result.summary["base_error_m"]["max"]
    assert errors[1.5] < 0.5 * errors[0.0]


def test_declined_start_moves_nothing(bundle, dynamics, tmp_path):
    rig = make_rig(bundle, dynamics, tmp_path, confirm=False)
    result = rig.session.run(DanceOptions(mode="playback"))
    assert result.outcome == "declined"
    assert rig.robot.commands == []


def policy_bundle(bundle, tmp_path):
    """The playback bundle with the policy section of a trained bundle (observation layout and action scales)."""
    raw = json.loads((bundle / "contract.json").read_text())
    offsets = [0.0, 0.1, 0.2, 0.5]
    terms = [
        {"name": "phase", "size": 3},
        {"name": "reference_joints", "size": 22 * len(offsets)},
        {"name": "base_pose_error", "size": 4},
        {"name": "base_velocity", "size": 3},
        {"name": "reference_base_velocity", "size": 3 * len(offsets)},
        {"name": "actions", "size": 25},
    ]
    raw["policy"] = {
        "files": {},
        "observation": {"terms": terms, "reference_offsets": offsets},
        "action": {"joint_scale": 0.25, "base_scale": [0.3, 0.3, 0.5]},
    }
    controlled = tmp_path / "bundle"
    controlled.mkdir()
    (controlled / "motion.npz").write_bytes((bundle / "motion.npz").read_bytes())
    (controlled / "contract.json").write_text(json.dumps(raw))
    return controlled, terms


def test_control_mode_runs_a_policy(bundle, dynamics, tmp_path):
    controlled, terms = policy_bundle(bundle, tmp_path)
    calls = []

    def policy(observation):
        calls.append(observation.copy())
        return np.zeros(25)

    rig = make_rig(controlled, dynamics, tmp_path, policy=policy)
    result = rig.session.run(DanceOptions(mode="control", duration=4.0, posture_duration=2.0))
    assert result.outcome == "completed", result.reason
    assert len(calls) == 40  # 10 Hz decisions
    assert calls[0].shape == (sum(t["size"] for t in terms),)
    assert len(streamed(rig)) == 401
    # zero actions replay the reference velocity without odometry correction (that is the policy's job): the base
    # stays near the path, lagging by what the controller's 1.07 m/s^2 ramp loses
    motion = rig.session.motion
    assert np.hypot(*(rig.robot.base_pose[:2] - motion.sample(motion.base_pose, 4.0)[:2])) < 0.25


def test_observation_layout_matches_training(bundle):
    contract = load_dance_contract(bundle)
    contract.policy = SimpleNamespace(
        observation_terms=(
            ("phase", 3),
            ("reference_joints", 88),
            ("base_pose_error", 4),
            ("base_velocity", 3),
            ("reference_base_velocity", 12),
            ("actions", 25),
        ),
        observation_size=135,
        reference_offsets=(0.0, 0.1, 0.2, 0.5),
    )
    builder = DanceObservationBuilder(contract, contract.load_motion())
    obs = builder.build(0.1, np.zeros(3), np.zeros(3), np.zeros(25))
    assert obs.shape == (135,)
    # reference joints are relative to the default pose; the motion starts there
    assert np.abs(obs[3 : 3 + 22]).max() < 0.05
    # at the start the base is on its path: error (0, 0, sin 0, cos 0)
    np.testing.assert_allclose(obs[91:95], [0, 0, 0, 1], atol=1e-3)


def test_wheel_speed_limit_scales_the_whole_command():
    from rby1_reach_runtime.dance_session import limit_wheel_speed

    settings = {"wheel_speed_limit": 18.85, "wheel_radius": 0.076, "mecanum_lever": 0.49}
    command = np.array([1.5, 0.5, 2.0])
    limited = limit_wheel_speed(command, settings)
    rim = abs(limited[0]) + abs(limited[1]) + 0.49 * abs(limited[2])
    assert rim == pytest.approx(18.85 * 0.076)
    # direction and curvature are kept
    np.testing.assert_allclose(limited / np.linalg.norm(limited), command / np.linalg.norm(command))
    slow = np.array([0.2, 0.0, 0.5])
    np.testing.assert_array_equal(limit_wheel_speed(slow, settings), slow)
    assert limit_wheel_speed(command, {}) is command


def test_streamed_base_commands_respect_the_wheel_limit(bundle, dynamics, tmp_path):
    rig = make_rig(bundle, dynamics, tmp_path)
    settings = rig.contract.raw["control"]["se2"]
    result = rig.session.run(DanceOptions(mode="playback", duration=6.0, posture_duration=2.0))
    assert result.outcome == "completed", result.reason
    allowed = settings["wheel_speed_limit"] * settings["wheel_radius"] + 1e-9
    for command in streamed(rig):
        vx, vy, wz = command["mobility_command"]
        assert abs(vx) + abs(vy) + settings["mecanum_lever"] * abs(wz) <= allowed


def test_control_mode_at_half_speed_runs_the_motion_clock_slower(bundle, dynamics, tmp_path):
    controlled, _ = policy_bundle(bundle, tmp_path)
    calls = []
    action = np.full(25, 0.2)

    def policy(observation):
        calls.append(observation.copy())
        return action

    rig = make_rig(controlled, dynamics, tmp_path, policy=policy)
    options = DanceOptions(mode="control", speed_scale=0.5, duration=4.0, posture_duration=2.0, policy_ramp_time=0.0)
    result = rig.session.run(options)
    assert result.outcome == "completed", result.reason
    motion = rig.session.motion
    assert len(calls) == 40  # decisions stay at 10 Hz of wall time
    # the phase advances in motion time: the last decision looks 0.05 s of motion ahead of 1.95 s
    assert calls[-1][0] == pytest.approx(2.0 / motion.duration, abs=1e-4)
    # joint corrections are scaled by the speed: target = reference + 0.5 * 0.25 * 0.2
    run = np.genfromtxt(result.log_directory / "steps.csv", delimiter=",", names=True)
    step = 200  # a decision step (every 10th)
    t_command = run["motion_time"][step] + 0.05
    expected = motion.sample(motion.joint_pos, t_command)[0] + 0.5 * 0.25 * 0.2
    assert run["target_torso_0"][step] == pytest.approx(expected, abs=1e-6)
    # the base drives at half the reference velocity plus half the correction
    reference_velocity = motion.sample(motion.base_vel_b, t_command)
    expected_se2 = 0.5 * (reference_velocity + np.array([0.3, 0.3, 0.5]) * 0.2)
    assert [run["se2_vx"][step], run["se2_vy"][step], run["se2_wz"][step]] == pytest.approx(expected_se2, abs=1e-6)


def test_no_base_dances_in_place(bundle, dynamics, tmp_path):
    controlled, _ = policy_bundle(bundle, tmp_path)
    calls = []

    def policy(observation):
        calls.append(observation.copy())
        return np.full(25, 0.2)

    rig = make_rig(controlled, dynamics, tmp_path, policy=policy)
    options = DanceOptions(mode="control", use_base=False, duration=4.0, posture_duration=2.0)
    result = rig.session.run(options)
    assert result.outcome == "completed", result.reason
    commands = streamed(rig)
    assert all(np.allclose(c["mobility_command"], 0.0) for c in commands)
    assert np.abs(rig.robot.base_pose).max() < 1e-6
    # the policy is told the base is on its path: zero pose error (dx, dy, sin, cos)
    error = slice(3 + 88, 3 + 88 + 4)
    assert all(np.allclose(c[error], [0.0, 0.0, 0.0, 1.0], atol=1e-6) for c in calls)
    # the upper body still dances
    run = np.genfromtxt(result.log_directory / "steps.csv", delimiter=",", names=True)
    assert np.ptp(run["target_right_arm_0"]) > 0.05


def test_playback_without_base_keeps_the_base_still(bundle, dynamics, tmp_path):
    rig = make_rig(bundle, dynamics, tmp_path)
    options = DanceOptions(mode="playback", use_base=False, speed_scale=0.5, duration=4.0, posture_duration=2.0)
    result = rig.session.run(options)
    assert result.outcome == "completed", result.reason
    assert all(np.allclose(c["mobility_command"], 0.0) for c in streamed(rig))
    assert np.abs(rig.robot.base_pose).max() < 1e-6


def test_music_needs_full_speed(bundle, dynamics, tmp_path):
    rig = make_rig(bundle, dynamics, tmp_path)
    with pytest.raises(ValueError, match="speed-scale 1"):
        rig.session.run(DanceOptions(mode="playback", speed_scale=0.5, audio="song.mp3"))


def test_model_a_robot_is_refused_unless_named(bundle, dynamics_a, tmp_path):
    from rby1_reach_runtime.contract import ContractError

    with pytest.raises(ContractError, match="--robot-model"):
        make_rig(bundle, dynamics_a, tmp_path, model="A")


def test_model_a_dances_in_place_with_a_model_m_bundle(bundle, dynamics_a, tmp_path):
    controlled, _ = policy_bundle(bundle, tmp_path)
    rig = make_rig(controlled, dynamics_a, tmp_path, policy=lambda o: np.full(25, 0.2), model="A", robot_model="a")
    # the Model M base path cannot be driven by Model A's base
    with pytest.raises(ValueError, match="--no-base"):
        rig.session.run(DanceOptions(mode="control", duration=1.0, posture_duration=2.0))
    options = DanceOptions(mode="control", use_base=False, speed_scale=0.5, duration=4.0, posture_duration=2.0)
    result = rig.session.run(options)
    assert result.outcome == "completed", result.reason
    commands = streamed(rig)
    assert all(np.allclose(c["mobility_command"], 0.0) for c in commands)
    # joints are mapped by name onto Model A's layout (two wheels first)
    model = rig.robot.model_instance
    assert rig.io.dance_ids[0] == model.torso_idx[0] == 2
    run = np.genfromtxt(result.log_directory / "steps.csv", delimiter=",", names=True)
    assert np.ptp(run["target_left_arm_0"]) > 0.05
    assert np.nanmax(np.abs(run["q_torso_1"] - run["controller_torso_1"])) < 0.15
    assert json.loads((result.log_directory / "run.json").read_text())["robot_model"] == "A"


def test_run_keeps_every_robot_state_and_the_policy_actions(bundle, dynamics, tmp_path):
    sys.path.insert(0, str(DEPLOY_DIR / "tools"))
    from analyze_dance_run import export_motion, summarize

    controlled, _ = policy_bundle(bundle, tmp_path)
    rig = make_rig(controlled, dynamics, tmp_path, policy=lambda o: np.full(25, 0.1))
    result = rig.session.run(DanceOptions(mode="control", speed_scale=0.5, duration=3.0, posture_duration=2.0))
    assert result.outcome == "completed", result.reason
    state = np.load(result.log_directory / "state.npz")
    phases = [str(p) for p in state["phases"]]
    seen = {phases[i] for i in np.unique(state["phase"])}
    assert {"posture", "dance", "stop"} <= seen
    # 200 states per second through the posture move, the dance and the stop
    dance = state["phase"] == phases.index("dance")
    assert abs(dance.sum() - 600) < 10
    assert state["position"].shape[1] == 26 and int(state["dropped"]) == 0
    assert np.isfinite(state["odometry"][dance]).all()
    run = np.genfromtxt(result.log_directory / "steps.csv", delimiter=",", names=True)
    assert run["action_0"][-1] == pytest.approx(0.1, abs=1e-6)
    summary = summarize(result.log_directory)
    # the top joint of the summary is the fastest one in state.npz, mapped through dance_ids
    names = [str(n) for n in state["dance_joint_names"]]
    ratio = np.abs(state["velocity"][dance][:, state["dance_ids"]]).max(axis=0) / state["urdf_velocity_limit"]
    top_joint, top_ratio = next(iter(summary["dance_phase"]["peak_speed_over_urdf_limit"].items()))
    assert top_joint == names[int(ratio.argmax())] and top_ratio == pytest.approx(ratio.max(), abs=5e-4)
    assert summary["closest_to_stop"]["joint_speed"]["value"] == top_ratio
    assert summary["link_distance"]["min_cm"] > 2.0
    # the fake robot reports no motor current: the current figures are empty, not an error
    assert summary["dance_phase"]["peak_current_over_firmware_limit"] == {}
    assert summary["dance_phase"]["time_at_current_limit_s"] == {}
    assert summary["warnings"] == []
    motion = load_motion_file(export_motion(result.log_directory, tmp_path / "measured.npz"))
    assert motion["dof_positions"].shape[1] == 25 and float(motion["fps"]) == 100.0
    first = np.flatnonzero(dance)[0]
    np.testing.assert_allclose(motion["dof_positions"][0, 3:], state["position"][first, state["dance_ids"]], atol=1e-6)


def load_motion_file(path):
    with np.load(path) as data:
        return {key: data[key] for key in data.files}


def test_smooth_targets_stream_the_reference_ahead_with_an_interpolated_correction(bundle, dynamics, tmp_path):
    controlled, _ = policy_bundle(bundle, tmp_path)
    raw = json.loads((controlled / "contract.json").read_text())
    raw["control"]["target_interpolation"] = "smooth"
    (controlled / "contract.json").write_text(json.dumps(raw))
    actions = iter([np.full(25, 0.2), np.full(25, -0.2)] + [np.zeros(25)] * 100)
    rig = make_rig(controlled, dynamics, tmp_path, policy=lambda o: next(actions))
    options = DanceOptions(
        mode="control", duration=0.5, posture_duration=2.0, policy_ramp_time=0.0, record_states=False
    )
    result = rig.session.run(options)
    assert result.outcome == "completed", result.reason
    run = np.genfromtxt(result.log_directory / "steps.csv", delimiter=",", names=True)
    motion = rig.session.motion
    target = run["target_torso_0"]
    # a new target every step, not only every decision
    assert (np.abs(np.diff(target[:20])) > 1e-9).mean() > 0.9
    # step 15: half way from the first decision's correction (0.05) to the second's (-0.05), reference 0.1 s ahead
    t = run["motion_time"][15]
    expected = motion.sample(motion.joint_pos, t + 0.1)[0] + 0.25 * (0.2 + 0.5 * (-0.2 - 0.2))
    assert target[15] == pytest.approx(expected, abs=1e-6)


def test_smooth_base_reference_streams_each_steps_velocity_with_an_interpolated_correction(bundle, dynamics, tmp_path):
    controlled, _ = policy_bundle(bundle, tmp_path)
    raw = json.loads((controlled / "contract.json").read_text())
    raw["control"]["se2"]["reference_interpolation"] = "smooth"
    (controlled / "contract.json").write_text(json.dumps(raw))
    actions = iter([np.full(25, 0.2), np.full(25, -0.2)] + [np.zeros(25)] * 100)
    rig = make_rig(controlled, dynamics, tmp_path, policy=lambda o: next(actions))
    options = DanceOptions(
        mode="control", duration=0.5, posture_duration=2.0, policy_ramp_time=0.0, record_states=False
    )
    result = rig.session.run(options)
    assert result.outcome == "completed", result.reason
    run = np.genfromtxt(result.log_directory / "steps.csv", delimiter=",", names=True)
    motion = rig.session.motion
    # step 15: half way from the first decision's correction to the second's, reference of the step itself
    t = run["motion_time"][15]
    correction = np.array([0.3, 0.3, 0.5]) * (0.2 + 0.5 * (-0.2 - 0.2))
    expected = motion.sample(motion.base_vel_b, t) + correction
    assert [run["se2_vx"][15], run["se2_vy"][15], run["se2_wz"][15]] == pytest.approx(expected, abs=1e-6)
    # the first decision ramps in from no correction: half of it at step 5
    first = motion.sample(motion.base_vel_b, run["motion_time"][5]) + 0.5 * np.array([0.3, 0.3, 0.5]) * 0.2
    assert [run["se2_vx"][5], run["se2_vy"][5], run["se2_wz"][5]] == pytest.approx(first, abs=1e-6)


def test_contract_carries_urdf_and_command_velocity_limits(bundle, tmp_path):
    import shutil

    from rby1_reach_runtime.contract import ContractError

    # the speed check itself runs in test_dance_stops.py::test_joint_speed_stop_uses_the_urdf_limit
    contract = load_dance_contract(bundle)
    # the playback tool writes both; the arms are commanded at their URDF limit, torso and head at 0.9 of it
    arm = list(contract.joint_names).index("right_arm_0")
    torso = list(contract.joint_names).index("torso_0")
    assert contract.velocity_limit[arm] == pytest.approx(contract.urdf_velocity_limit[arm])
    assert contract.velocity_limit[torso] == pytest.approx(0.9 * contract.urdf_velocity_limit[torso], rel=0.01)

    def rewritten(name, change):
        copy = tmp_path / name
        shutil.copytree(bundle, copy)
        raw = json.loads((copy / "contract.json").read_text())
        change(raw["control"])
        (copy / "contract.json").write_text(json.dumps(raw))
        return copy

    # a bundle from before the field: the command limits were 0.9 of the URDF limits
    old = load_dance_contract(rewritten("old", lambda control: control.pop("urdf_velocity_limit")))
    np.testing.assert_allclose(old.urdf_velocity_limit, old.velocity_limit / 0.9)

    def too_fast(control):
        control["velocity_limit"][arm] = 1.2 * control["urdf_velocity_limit"][arm]

    with pytest.raises(ContractError, match="exceeds the URDF velocity limits"):
        load_dance_contract(rewritten("too_fast", too_fast))


# -- the base velocity the policy observes (task-1): the odometry difference over a decision

BASE_VELOCITY = slice(3 + 88 + 4, 3 + 88 + 4 + 3)
"""The ``base_velocity`` term in the observation of :func:`policy_bundle`."""

V15_BUNDLE = DEPLOY_DIR / "bundles/dance_upload_63-77_crisp_v15"


def recording_rig(bundle, dynamics, tmp_path, monkeypatch, **rig_options):
    """A rig whose zero-action policy records, per decision, its observation and the odometry and receive time of the
    snapshot its step read (the loop reads one snapshot per step, right before it decides)."""
    latest, decisions = {}, []

    def policy(observation):
        snapshot = latest["snapshot"]
        decisions.append((observation.copy(), snapshot.odometry.copy(), snapshot.received))
        return np.zeros(25)

    rig = make_rig(bundle, dynamics, tmp_path, policy=policy, **rig_options)
    snapshot = rig.io.snapshot

    def recorded_snapshot():
        latest["snapshot"] = snapshot()
        return latest["snapshot"]

    monkeypatch.setattr(rig.io, "snapshot", recorded_snapshot)
    return rig, decisions


def test_odometry_velocity_is_the_pose_difference_in_the_newer_base_frame():
    out = np.full(3, np.nan)
    # driving straight at 0.4 m/s forward and 0.1 m/s left, heading 0.7 rad
    yaw, body = 0.7, np.array([0.4, 0.1])
    rotation = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    previous = np.array([1.0, -2.0, yaw])
    odometry = previous + np.append(0.1 * rotation @ body, 0.0)
    assert odometry_velocity_body(odometry, previous, 0.1, out) is out
    np.testing.assert_allclose(out, [0.4, 0.1, 0.0], atol=1e-12)
    # turning in place across +-pi: the wrapped yaw change
    odometry_velocity_body(np.array([1.0, -2.0, -3.1]), np.array([1.0, -2.0, 3.1]), 0.1, out)
    np.testing.assert_allclose(out, [0.0, 0.0, (2.0 * np.pi - 6.2) / 0.1], atol=1e-9)


@pytest.mark.parametrize("speed_scale", [1.0, 0.5])
def test_control_observes_the_odometry_difference_over_a_decision(bundle, dynamics, tmp_path, monkeypatch, speed_scale):
    controlled, _ = policy_bundle(bundle, tmp_path)
    rig, decisions = recording_rig(controlled, dynamics, tmp_path, monkeypatch)
    options = DanceOptions(mode="control", speed_scale=speed_scale, duration=2.0, posture_duration=2.0)
    result = rig.session.run(options)
    assert result.outcome == "completed", result.reason
    assert len(decisions) == 20
    # decision 0: the robot starts at rest
    assert np.array_equal(decisions[0][0][BASE_VELOCITY], np.zeros(3))
    observed, expected = [], []
    for (observation, odometry, received), (_, previous, previous_received) in zip(
        decisions[1:], decisions[:-1], strict=True
    ):
        # the snapshots of two decision steps, 10 stream steps apart
        assert received - previous_received == pytest.approx(0.1, abs=0.006)
        expected.append(odometry_velocity_body(odometry, previous, received - previous_received, np.zeros(3)))
        observed.append(observation[BASE_VELOCITY])
    # the velocity in motion time, the clock the policy was trained on
    np.testing.assert_allclose(observed, np.array(expected) / speed_scale, rtol=0.0, atol=1e-6)
    # the base drives along its path: the check compares velocities, not zeros
    assert np.abs(expected).max() > 0.05
    run = json.loads((result.log_directory / "run.json").read_text())
    assert run["bundle"]["base_velocity_source"] == "pose_difference"


def test_stale_first_odometry_does_not_reach_the_policy(bundle, dynamics, tmp_path, monkeypatch):
    controlled, _ = policy_bundle(bundle, tmp_path)
    rig, decisions = recording_rig(controlled, dynamics, tmp_path, monkeypatch)
    open_stream = rig.io.open_stream

    def open_while_the_odometry_jumps():
        # the state the stream opened from holds the old pose, the first step's 0.3 m away a few ms later: a
        # runtime that differences these two states observes 75 m/s at decision 0 in this scenario
        open_stream()
        rig.robot.base_pose[0] += 0.3
        rig.clock.sleep(0.006)

    monkeypatch.setattr(rig.io, "open_stream", open_while_the_odometry_jumps)
    result = rig.session.run(DanceOptions(mode="control", duration=1.0, posture_duration=2.0))
    assert result.outcome == "completed", result.reason
    (first, first_odometry, first_received), (second, second_odometry, second_received) = decisions[:2]
    assert first_odometry[0] > 0.29
    assert np.array_equal(first[BASE_VELOCITY], np.zeros(3))
    # decision 1 differences the snapshots of steps 0 and 10
    expected = odometry_velocity_body(second_odometry, first_odometry, second_received - first_received, np.zeros(3))
    np.testing.assert_allclose(second[BASE_VELOCITY], expected, rtol=0.0, atol=1e-6)
    assert np.abs(second[BASE_VELOCITY]).max() < 1.0


@pytest.mark.parametrize("source", ["instantaneous", "wheel_velocity"])
def test_unknown_base_velocity_source_is_refused_only_in_control(bundle, dynamics, tmp_path, source):
    controlled, _ = policy_bundle(bundle, tmp_path)
    raw = json.loads((controlled / "contract.json").read_text())
    raw["policy"]["observation"]["base_velocity_source"] = source
    (controlled / "contract.json").write_text(json.dumps(raw))
    rig = make_rig(controlled, dynamics, tmp_path, policy=lambda observation: np.zeros(25))
    # the message says what the operator can do instead
    with pytest.raises(ValueError, match=f"{source}.*not supported by this runtime.*playback.*export again"):
        rig.session.run(DanceOptions(mode="control", duration=1.0, posture_duration=2.0))
    # refused before anything was sent or recorded
    assert rig.robot.commands == [] and rig.session.last_result is None
    # a run that does not feed the policy does not need the source
    result = rig.session.run(DanceOptions(mode="dry-run", duration=1.0))
    assert result.outcome == "completed", result.reason
    run = json.loads((result.log_directory / "run.json").read_text())
    assert run["bundle"]["base_velocity_source"] == source


@pytest.mark.skipif(not (V15_BUNDLE / "contract.json").is_file(), reason="the v15 bundle is not in deploy/bundles")
def test_v15_bundle_loads_with_the_pose_difference_source():
    contract = load_dance_contract(V15_BUNDLE)
    # exported before the key: it ran on 2026-11-24 with the odometry difference, which the default keeps
    assert "base_velocity_source" not in contract.raw["policy"]["observation"]
    assert contract.policy.base_velocity_source == RUNTIME_BASE_VELOCITY_SOURCE == "pose_difference"
    assert contract.policy.observation_size == 110
