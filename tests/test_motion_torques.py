# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The gear and drive torque report of simulated, recorded and reference motions (``tools/dance/motion_torques.py``).

It reads the evaluation's trajectories, reference motions, simulated rollouts and robot records exported by
``deploy/tools/analyze_dance_run.py``; the robot record here is written by the runtime's own writers, as the deploy
suite writes its synthetic records.
"""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter1d

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DANCE_DIR = PROJECT_ROOT / "tools" / "dance"
DEPLOY_DIR = PROJECT_ROOT / "deploy"
TOOL = TOOLS_DANCE_DIR / "motion_torques.py"

sys.path.insert(0, str(TOOLS_DANCE_DIR))

import motion_io  # noqa: E402
import motion_torques  # noqa: E402

DOF_NAMES = (*motion_io.BASE_DOF_NAMES, *motion_io.JOINT_NAMES)
FPS = 250.0
ELBOW = motion_io.JOINT_NAMES.index("right_arm_3")
DRIVE_KEYS = ("drive_peak_over_current_limit", "drive_peak_n_m", "time_above_current_limit_s")
JUDGEMENT_KEYS = ("within_ratings", "within_margin", "over_ratings", "over_margin")


def _stance(frames: int) -> np.ndarray:
    """Base at the origin and the dance stance, (frames, 25) in :data:`DOF_NAMES` order."""
    joints = [motion_io.DANCE_STANCE.get(name, 0.0) for name in motion_io.JOINT_NAMES]
    return np.tile([0.0, 0.0, 0.0, *joints], (frames, 1))


def _elbow_swing(frames: int, amplitude: float = 0.09) -> np.ndarray:
    """The dance stance with right_arm_3 swinging about its stance angle at 40 rad/s: 0.09 rad asks about 1.3 of what
    its drive delivers at its current limit after the default smoothing of simulated positions."""
    positions = _stance(frames)
    positions[:, 3 + ELBOW] += amplitude * np.sin(40.0 * np.arange(frames) / FPS)
    return positions


def _write_trajectory(path: Path, positions: np.ndarray, names=DOF_NAMES, **entries) -> Path:
    """A trajectory as ``scripts/evaluate_dance.py`` writes it."""
    np.savez(path, fps=np.float64(FPS), dof_names=np.array(names), positions=positions, **entries)
    return path


def _shuffled(positions: np.ndarray, seed: int = 3) -> tuple[np.ndarray, list[str]]:
    """The positions with their degrees of freedom in another order, and the names in that order."""
    order = np.random.default_rng(seed).permutation(len(DOF_NAMES))
    return positions[..., order], [DOF_NAMES[i] for i in order]


@pytest.mark.unit
def test_torque_report_of_runs_is_the_peak_of_any_run_and_the_mean_time(tmp_path):
    frames = 300
    still, swing = _stance(frames), _elbow_swing(frames)
    positions, names = _shuffled(np.stack([still, swing]))
    both = motion_torques.report(
        _write_trajectory(tmp_path / "both.npz", positions, names, lengths=np.array([300, 200]))
    )
    alone = [
        motion_torques.report(_write_trajectory(tmp_path / "still.npz", positions[0], names)),
        motion_torques.report(_write_trajectory(tmp_path / "swing.npz", positions[1, :200], names)),
    ]

    # the order of the degrees of freedom does not matter
    assert alone[1] == motion_torques.report(_write_trajectory(tmp_path / "ordered.npz", swing[:200]))
    # the keys of the reports before the drive figures come first, in their order; the new ones follow
    assert list(both)[:5] == [*motion_torques.GEAR_KEYS, "runs", "position_smoothing_s"]
    # new entries go to the end: the keys of earlier reports keep their place
    assert list(both)[-3:] == ["skipped_runs", "clipped_runs", "robot_description"]
    assert both["runs"] == 2 and both["skipped_runs"] == [] and both["clipped_runs"] == 0
    assert both["position_smoothing_s"] == motion_torques.SMOOTHING
    # each peak is the larger of the two runs' (a joint in the top list of both is in that of the run it comes from)
    for key in ("peak_over_momentary_rating", "peak_n_m", "drive_peak_over_current_limit", "drive_peak_n_m"):
        for joint, value in both[key].items():
            assert value == max(report[key].get(joint, -np.inf) for report in alone), (key, joint)
    # only the swinging elbow goes above its drive's current limit: its time is the mean of the two runs
    assert not both["within_ratings"] and list(both["over_ratings"]) == ["right_arm_3"]
    assert both["drive_peak_over_current_limit"]["right_arm_3"] > 1.1
    swing_time = alone[1]["time_above_current_limit_s"]["right_arm_3"]
    assert swing_time > 0.1 and alone[0]["time_above_current_limit_s"] == {}
    assert both["time_above_current_limit_s"] == {"right_arm_3": pytest.approx(swing_time / 2.0, abs=1e-3)}
    for joint, seconds in alone[1]["time_above_repeated_rating_s"].items():
        assert both["time_above_repeated_rating_s"][joint] == pytest.approx(seconds / 2.0, abs=1e-3)


@pytest.mark.unit
def test_report_of_a_reference_equals_check_motion(tmp_path):
    path = tmp_path / "elbow.npz"
    swing = _elbow_swing(250, amplitude=0.075)
    motion_io.write_motion(path, FPS, swing[:, 3:], swing[:, :3], {"source": "test"})
    report = motion_torques.report(path)

    # unsmoothed and with the post-check estimate: the figures check_motion stores for the file's positions
    assert report["position_smoothing_s"] == 0.0 and report["runs"] == 1
    fps, joint_pos, base_pose, _ = motion_io.read_motion(path)

    def assert_figures_of_check_motion(result: dict, joint_pos: np.ndarray, base_pose: np.ndarray) -> None:
        torque = motion_io.check_motion(motion_io.load_model(), fps, joint_pos, base_pose)["torque"]
        for key in motion_torques.GEAR_KEYS:
            assert result[key] == torque[key], key
        for key in (*DRIVE_KEYS, *JUDGEMENT_KEYS):
            assert result[key] == torque["post_check"][key], key

    assert_figures_of_check_motion(report, joint_pos, base_pose)
    assert not report["within_ratings"] and "drive" in report["over_ratings"]["right_arm_3"]

    # a robot record and a simulated rollout are measured and simulated positions: smoothed as the trajectories
    with np.load(path) as data:
        entries = {key: data[key] for key in data.files}
    for name, marker in (
        ("measured", {"kind": motion_torques.MEASURED_KIND}),
        ("rollout", {"source": motion_torques.ROLLOUT_SOURCE}),
    ):
        np.savez(tmp_path / f"{name}.npz", **{**entries, "metadata": json.dumps(marker)})
        assert motion_torques.report(tmp_path / f"{name}.npz")["position_smoothing_s"] == 0.012, name
    # --smoothing overrides the default of the file's kind; the link and the drive torques are both those of the
    # smoothed positions, the drives' rotor and friction terms included
    smoothed = motion_torques.report(path, smoothing=0.012)
    assert smoothed["position_smoothing_s"] == 0.012
    assert smoothed["drive_peak_n_m"]["right_arm_3"] < report["drive_peak_n_m"]["right_arm_3"]
    sigma = 0.012 * fps
    assert_figures_of_check_motion(
        smoothed,
        gaussian_filter1d(joint_pos, sigma, axis=0, mode="nearest"),
        gaussian_filter1d(base_pose, sigma, axis=0, mode="nearest"),
    )


@pytest.mark.unit
def test_rollout_marker_is_the_source_the_rollout_script_writes():
    # a rollout whose source the tool does not know would quietly be judged unsmoothed
    script = (PROJECT_ROOT / "scripts" / "record_dance_rollout.py").read_text(encoding="utf-8")
    assert f'"source": "{motion_torques.ROLLOUT_SOURCE}"' in script


@pytest.mark.unit
def test_report_names_what_is_missing_and_skips_short_runs(tmp_path):
    frames = 300
    positions = np.stack([_elbow_swing(frames), _stance(frames)])

    def report_of(lengths=None, data=positions, names=DOF_NAMES):
        entries = {} if lengths is None else {"lengths": np.array(lengths)}
        return motion_torques.report(_write_trajectory(tmp_path / "trajectory.npz", data, names, **entries))

    without_head = [i for i, name in enumerate(DOF_NAMES) if name != "head_1"]
    with pytest.raises(ValueError, match=r"\['head_1'\]"):
        report_of(data=positions[..., without_head], names=[DOF_NAMES[i] for i in without_head])
    with pytest.raises(ValueError, match="shape"):
        report_of(data=positions[..., :-1])
    with pytest.raises(ValueError, match="one length per run"):
        report_of(lengths=[300])
    with pytest.raises(ValueError, match="negative"):
        report_of(lengths=[300, -1])

    # a run that ended before it had MIN_FRAMES frames is left out and named; the other makes the whole report
    both = report_of(lengths=[300, 300])
    assert both["runs"] == 2 and both["skipped_runs"] == []
    first_alone = motion_torques.report(_write_trajectory(tmp_path / "first.npz", positions[0]))
    for lengths in ([300, 0], [300, 3]):
        short = report_of(lengths=lengths)
        assert short["skipped_runs"] == [1] and short["runs"] == 1, lengths
        assert {**short, "skipped_runs": []} == first_alone, lengths
    with pytest.raises(ValueError, match="no run with at least 5 frames"):
        report_of(lengths=[0, 0])

    # one frame more than the file holds: cut to its frames and counted
    over = report_of(lengths=[301, 300])
    assert over["clipped_runs"] == 1
    assert {**over, "clipped_runs": 0} == both

    # a run that went wrong in the simulation is named; positions after the end of its run do not count
    broken = positions.copy()
    broken[1, 250, 3 + ELBOW] = np.nan
    with pytest.raises(ValueError, match=r"not finite in the runs \[1\]"):
        report_of(data=broken)
    assert report_of(lengths=[300, 250], data=broken)["runs"] == 2

    np.savez(tmp_path / "no_fps.npz", dof_names=np.array(DOF_NAMES), positions=positions)
    with pytest.raises(ValueError, match="'fps'"):
        motion_torques.report(tmp_path / "no_fps.npz")
    (tmp_path / "text.npz").write_text("not an archive")
    with pytest.raises(ValueError, match="cannot be read"):
        motion_torques.report(tmp_path / "text.npz")


@pytest.fixture()
def record_writers(monkeypatch):
    """The deploy suite's synthetic records (``deploy/tests/test_analyze_dance_run.py``): written by the runtime's own
    writers, imported from ``deploy/`` as the robot's UPC runs them."""
    monkeypatch.syspath_prepend(str(DEPLOY_DIR))
    path = DEPLOY_DIR / "tests" / "test_analyze_dance_run.py"
    spec = importlib.util.spec_from_file_location("_deploy_analyze_dance_run_tests", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.unit
def test_robot_record_exported_by_the_analysis_is_read_in_its_own_joint_order(tmp_path, record_writers):
    stance = dict(zip(motion_io.JOINT_NAMES, _stance(1)[0, 3:], strict=True))
    dance_states = 401

    def elbow(t: float) -> float:
        return stance["right_arm_3"] + 0.05 * np.sin(20.0 * t)

    def make(phase, k, state):
        t = record_writers.STATE_PERIOD * k
        state.position = {**stance, "right_arm_3": elbow(t)} if phase == "dance" else dict(stance)
        state.odometry = (0.1 * t, -0.05 * t, 0.2 * t) if phase == "dance" else (0.0, 0.0, 0.0)

    states = record_writers.phased_states({"idle": 2, "posture": 2, "dance": dance_states, "stop": 2}, make)
    run = record_writers.write_record(tmp_path, states, record_writers.plain_steps(201))
    exported = record_writers.tool().export_motion(run, tmp_path / "measured.npz")

    runs = motion_torques.load_positions(exported)
    # the bundle's joint order, not the robot's or the tools': only the names place the columns
    assert runs.dof_names[3:] == list(record_writers.DANCE_JOINTS) != list(motion_io.JOINT_NAMES)
    assert runs.smoothing == motion_torques.SMOOTHING and len(runs.positions) == 1
    measured = runs.positions[0][:, [runs.dof_names.index(name) for name in DOF_NAMES]]
    t = np.arange(len(measured)) / runs.fps
    expected = _stance(len(t))
    expected[:, :3] = np.stack([0.1 * t, -0.05 * t, 0.2 * t], axis=1)
    expected[:, 3 + ELBOW] = elbow(t)
    assert runs.fps == 100.0 and len(t) >= 200
    # the state record keeps float32 positions
    np.testing.assert_allclose(measured, expected, rtol=0.0, atol=1e-6)

    # the same positions in the tools' order give the same report
    ordered = tmp_path / "ordered.npz"
    np.savez(
        ordered,
        fps=np.float64(runs.fps),
        dof_names=np.array(DOF_NAMES),
        dof_positions=measured,
        metadata=json.dumps({"kind": "measured"}),
    )
    report = motion_torques.report(exported)
    assert report == motion_torques.report(ordered)
    assert report["position_smoothing_s"] == 0.012 and report["runs"] == 1 and report["skipped_runs"] == []

    # a record of a run that names its hardware version is read with that version's description: the robot-side
    # tool cannot import the registry, so its keys are held to it here
    from rby1_lab.assets import rby1_models

    for model in rby1_models.MODELS.values():
        versions = {"robot_model_version": {"robot": model.version}}
        named = record_writers.write_record(
            tmp_path / model.key, states, record_writers.plain_steps(201), run_extra=versions
        )
        exported = record_writers.tool().export_motion(named, tmp_path / f"{model.key}.npz")
        with np.load(exported) as motion:
            metadata = json.loads(str(motion["metadata"]))
        assert rby1_models.motion_model(metadata) is model
        assert motion_torques.report(exported)["robot_description"] == model.urdf.name


@pytest.mark.unit
def test_file_is_judged_with_the_description_of_the_hardware_version_it_names(tmp_path):
    from rby1_lab.assets import rby1_models

    v13_urdf = rby1_models.M_V13.urdf
    # a wrist swing: the v1.3 right_arm_6 rolls about x against a gear rated 8 N*m, the v1.2 one yaws against 31
    positions = _stance(400)
    positions[:, 3 + motion_io.JOINT_NAMES.index("right_arm_6")] += 0.3 * np.sin(25.0 * np.arange(400) / FPS)

    def trajectory(name: str, **entries) -> Path:
        return _write_trajectory(tmp_path / name, positions, **entries)

    named = trajectory(
        "v13.npz", metadata=json.dumps({rby1_models.MOTION_MODEL_ENTRY: rby1_models.motion_model_record(v13_urdf)})
    )
    unnamed = trajectory("unnamed.npz")
    by_metadata = motion_torques.report(named)
    assert by_metadata["robot_description"] == v13_urdf.name
    assert by_metadata == motion_torques.report(unnamed, urdf=v13_urdf)
    # a file that names no version is Model M v1.2's, as every file written before the versions were told apart
    legacy = motion_torques.report(unnamed)
    assert legacy["robot_description"] == motion_io.DEFAULT_URDF.name
    assert legacy["peak_over_momentary_rating"] != by_metadata["peak_over_momentary_rating"]
    # a description given by hand is taken as given
    assert motion_torques.report(named, urdf=motion_io.DEFAULT_URDF) == legacy
    with pytest.raises(ValueError, match="registered: m_v1.2, m_v1.3"):
        motion_torques.report(trajectory("unknown.npz", metadata=json.dumps({"robot_model": {"key": "m_v9"}})))


@pytest.mark.unit
def test_tool_prints_the_report_or_the_cause_as_its_last_stderr_line(tmp_path, capsys):
    path = _write_trajectory(tmp_path / "trajectory.npz", _stance(20)[None])
    assert motion_torques.main([str(path), "--margin", "0.2"]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed == motion_torques.report(path, margin=0.2) and printed["margin"] == 0.2

    for option in (["--margin", "1.0"], ["--smoothing", "-0.01"]):
        with pytest.raises(SystemExit) as stopped:
            motion_torques.main([str(path), *option])
        assert stopped.value.code == 2, option

    # in its own process, as scripts/evaluate_dance.py runs it
    keep = [i for i, name in enumerate(DOF_NAMES) if name != "head_0"]
    bad = _write_trajectory(tmp_path / "bad.npz", _stance(20)[None][..., keep], [DOF_NAMES[i] for i in keep])
    result = subprocess.run([sys.executable, str(TOOL), str(bad)], capture_output=True, text=True)
    assert result.returncode == 2 and result.stdout == ""
    assert result.stderr.strip().splitlines()[-1].startswith("error: ") and "head_0" in result.stderr
