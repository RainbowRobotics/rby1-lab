# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The dance retargeter end to end: its options, a synthetic dancer, and the regression goldens.

The end-to-end runs take seconds each and are marked ``slow`` (not in the default selection):

.. code-block:: bash

    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider -m slow tests/test_retarget_dance.py
"""

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

TOOLS_DANCE_DIR = Path(__file__).resolve().parents[1] / "tools" / "dance"

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(TOOLS_DANCE_DIR))

import golden_retarget  # noqa: E402
import motion_io  # noqa: E402
import retarget_dance  # noqa: E402
from golden_retarget import GOLDEN_DIR, GOLDENS, dancer_keypoints, differences, run_retarget  # noqa: E402
from motion_io import COM_TARGET_X, DEFAULT_URDF, WHEEL_SPEED_LIMIT  # noqa: E402

SYNTHETIC_RUNS = {
    # name: (dancer_keypoints options, retargeter options besides --keypoints and --output)
    # R0 is the G3 golden's run: its arguments (legacy switches of later packages) are kept in GOLDENS only
    "R0": ({}, list(GOLDENS["G3"][1])),
    "F": ({"turn_deg": 60.0}, ["--base-yaw", "follow"]),
}

PINNED_FRAMES = {
    # dof_positions at frames 0, 125 and the last (base x, y, yaw; torso_0-5; right_arm_0-6; left_arm_0-6; head_0-1)
    # [m, rad], written by the retargeter of the baseline commit a9b48d1 on 2026-12-01. A change that is meant to move
    # them updates them, and says so; atol 1e-4 rad leaves room for other BLAS builds, real changes move 1e-3 or more
    "R0": {
        0: (
            [0.0, 0.0, 0.0],
            [-0.000024, 0.667214, -0.777750, 0.110531, -0.000125, 0.000049],
            [-0.324784, -0.303559, -0.165824, -1.306430, -0.063091, -0.093100, 0.000324],
            [-0.379634, 0.311752, 0.237714, -1.529956, 0.065143, -0.091400, -0.000131],
            [-0.000042, 0.000003],
        ),
        125: (
            [0.0, 0.0, 0.0],
            [-0.000024, 0.667394, -0.773535, 0.106134, -0.000128, 0.000047],
            [-0.559222, -0.336706, -0.289293, -1.473986, -0.063948, -0.091333, -0.000751],
            [-0.151008, 0.290586, 0.113550, -1.357529, 0.064673, -0.093055, 0.000802],
            [-0.000040, 0.000004],
        ),
        -1: (
            [0.0, 0.0, 0.0],
            [-0.000024, 0.667723, -0.775886, 0.108158, -0.000125, 0.000048],
            [-0.252871, -0.298170, -0.128992, -1.271690, -0.063225, -0.093425, -0.000001],
            [-0.454858, 0.317708, 0.275398, -1.560765, 0.065240, -0.091149, 0.000001],
            [-0.000041, 0.000003],
        ),
    },
    "F": {
        0: (
            [0.0, 0.0, 0.001200],
            [-0.000027, 0.667188, -0.777829, 0.110636, -0.000141, -0.017681],
            [-0.323805, -0.305545, -0.171094, -1.305207, -0.062946, -0.093216, 0.000282],
            [-0.382147, 0.310003, 0.232661, -1.528046, 0.065067, -0.091494, -0.000108],
            [-0.000064, 0.000006],
        ),
        125: (
            [0.0, 0.0, 1.023206],
            [-0.000024, 0.667343, -0.773595, 0.106246, -0.000126, 0.000002],
            [-0.560714, -0.335721, -0.287265, -1.472957, -0.063938, -0.091357, -0.000726],
            [-0.151276, 0.290575, 0.116475, -1.355473, 0.064651, -0.093037, 0.000784],
            [-0.000042, 0.000004],
        ),
        -1: (
            [0.0, 0.0, 1.021806],
            [-0.000024, 0.667686, -0.775991, 0.108300, -0.000125, 0.000029],
            [-0.253628, -0.298237, -0.129059, -1.270479, -0.063225, -0.093425, -0.000001],
            [-0.455696, 0.317869, 0.275511, -1.558909, 0.065240, -0.091149, 0.000002],
            [-0.000041, 0.000003],
        ),
    },
}

MOTION_KEYS = {
    # what DanceMotion (src/rby1_lab/tasks/dance/mdp/motion.py) and the runtime read from a motion file
    "fps",
    "dof_names",
    "dof_positions",
    "dof_velocities",
    "body_names",
    "body_positions",
    "metadata",
}


@pytest.fixture(scope="module")
def retarget(tmp_path_factory):
    """Run a synthetic retargeting of :data:`SYNTHETIC_RUNS` once per module and hand out the result."""
    results = {}

    def run(name: str) -> golden_retarget.RetargetRun:
        if name not in results:
            directory = tmp_path_factory.mktemp(name)
            options, argv = SYNTHETIC_RUNS[name]
            keypoints = dancer_keypoints(directory / "keypoints.npz", **options)
            results[name] = run_retarget(["--keypoints", str(keypoints), *argv], directory / "motion.npz")
        return results[name]

    return run


@pytest.mark.unit
def test_parser_defaults_are_unchanged():
    args = retarget_dance.build_parser().parse_args(["--keypoints", "k", "--output", "o"])
    assert vars(args) == {
        "keypoints": Path("k"),
        "output": Path("o"),
        "urdf": DEFAULT_URDF,
        "rate": 100.0,
        "smoothing": 0.08,
        "settle_time": 1.0,
        "path_scale": 1.0,
        "limit_margin": 0.05,
        # the soft limit the task and the runtime clamp to; 0 is --limit-margin alone, as the goldens are made
        "range_margin_fraction": 0.025,
        "velocity_scale": 1.0,
        "height_gain": 0.6,
        "acceleration": (20.0, 80.0, 80.0),
        "torque_limit": True,
        "torque_margin": 0.15,
        "strict": False,
        "barrier_gain": 20.0,
        "wrist_posture_cost": 0.2,
        "hand_cost": 2.0,
        "hand_smoothing": 0.08,
        "hand_frame": "elbow-plane",
        "min_elbow_flexion": 0.35,
        "shoulder_roll_limit": 1.4,
        "com_cost": 10.0,
        "com_target_x": COM_TARGET_X,
        "com_lateral_scale": 0.1,
        "hip_sway_gain": 1.5,
        "hip_sway_cost": 20.0,
        "hip_roll_gain": 1.0,
        "hip_pitch_gain": 1.5,
        "hip_angle_cost": 20.0,
        "hip_roll_cost": 5.0,
        "chest_roll_source": "chest",
        "chest_roll_cost": 3.0,
        "chest_roll_gain": 2.0,
        "task_gain": 0.05,
        "arm_task_gain": 0.1,
        "elbow_cost": 4.0,
        "arm_smoothing": 0.04,
        "arm_joints_only": True,
        "acceleration_cost": 1e-2,
        "braking": (2.0, 6.0, 5.0),
        "torso_velocity_scale": 0.85,
        "head_velocity": 1.0,
        "base_yaw": "fixed",
        "max_twist": None,
        "wheel_speed_limit": WHEEL_SPEED_LIMIT,
        "min_distance": 0.04,
        "base_velocity": (1.5, 1.5, 6.0),
        "base_acceleration": (3.0, 3.0, 12.0),
    }


@pytest.mark.unit
def test_main_parses_its_argv_and_not_the_command_line(capsys):
    # pytest's own command line is in sys.argv: main must not read it when it is given argv
    with pytest.raises(SystemExit) as stop:
        retarget_dance.main(["--help"])
    assert stop.value.code == 0
    assert "--keypoints" in capsys.readouterr().out
    with pytest.raises(SystemExit) as stop:
        retarget_dance.main(["--output", "o"])
    assert stop.value.code == 2
    assert "--keypoints" in capsys.readouterr().err


@pytest.mark.unit
def test_range_margin_fraction_out_of_range_is_a_usage_error(capsys):
    # refused before the keypoints are read: half the range or more leaves no range
    for fraction in ("0.5", "-0.01"):
        with pytest.raises(SystemExit) as stop:
            retarget_dance.main(["--keypoints", "missing.npz", "--output", "o", "--range-margin-fraction", fraction])
        assert stop.value.code == 2
        assert "--range-margin-fraction" in capsys.readouterr().err


@pytest.mark.unit
def test_margins_that_leave_a_joint_no_range_are_a_usage_error(tmp_path, capsys):
    keypoints = dancer_keypoints(tmp_path / "keypoints.npz")
    # right_arm_1 (-3.14 .. 0.02) loses its range below the shoulder roll limit -1.4 from a fraction of 0.449 on
    with pytest.raises(SystemExit) as stop:
        retarget_dance.main(
            ["--keypoints", str(keypoints), "--output", str(tmp_path / "o.npz"), "--range-margin-fraction", "0.46"]
        )
    assert stop.value.code == 2
    assert "right_arm_1 has no range left" in capsys.readouterr().err
    assert not (tmp_path / "o.npz").exists()


@pytest.mark.unit
def test_joint_range_margins_take_the_larger_of_the_two():
    lower, upper = np.array([-0.2618, -3.1416, -2.618]), np.array([0.2618, 0.0175, 0.0175])
    # 0 is the legacy margin, bit for bit: the goldens are compared that way
    legacy = motion_io.joint_range_margins(lower, upper, 0.05, 0.0)
    assert np.array_equal(lower + legacy, lower + 0.05) and np.array_equal(upper - legacy, upper - 0.05)
    margins = motion_io.joint_range_margins(lower, upper, 0.05, motion_io.JOINT_RANGE_MARGIN_FRACTION)
    # torso_0 (range 0.52) keeps the 0.05 rad floor; right_arm_1 and right_arm_3 keep 2.5 % of their range
    np.testing.assert_allclose(margins, [0.05, 0.078978, 0.0658875], atol=1e-6)
    # a negative margin widens the limits as before; an unbounded range keeps the margin instead of NaN limits
    assert np.array_equal(motion_io.joint_range_margins(lower, upper, -0.1, 0.0), [-0.1, -0.1, -0.1])
    unbounded = motion_io.joint_range_margins(np.array([-np.inf, -1.0]), np.array([np.inf, 1.0]), 0.05, 0.025)
    assert np.array_equal(unbounded, [0.05, 0.05])


@pytest.mark.unit
def test_shared_helpers_live_in_motion_io_under_their_old_names_too():
    import make_test_motion

    # the old import paths (tests, logs scripts, docs) keep working and name the one object
    assert retarget_dance.limit_base_path is motion_io.limit_base_path
    assert retarget_dance.DANCE_STANCE is make_test_motion.DANCE_STANCE is motion_io.DANCE_STANCE
    assert make_test_motion.READY is motion_io.READY
    assert retarget_dance.build_parser().get_default("base_velocity") is motion_io.REFERENCE_BASE_VELOCITY
    assert retarget_dance.build_parser().get_default("base_acceleration") is motion_io.REFERENCE_BASE_ACCELERATION
    # tuples: the metadata 'args' text of the defaults stays what the goldens hold
    assert str(motion_io.REFERENCE_BASE_VELOCITY) == "(1.5, 1.5, 6.0)"
    assert str(motion_io.REFERENCE_BASE_ACCELERATION) == "(3.0, 3.0, 12.0)"


@pytest.mark.unit
def test_synthetic_motion_needs_no_ik_stack(tmp_path):
    # a fresh interpreter: this module has already imported the retargeter. main() runs too: an import inside it
    # (where the base path limiter used to come from) does not show at module import
    code = "\n".join(
        (
            "import json, sys",
            f"sys.path.insert(0, {str(TOOLS_DANCE_DIR)!r})",
            "import make_test_motion",
            f"sys.argv = ['make_test_motion.py', '--output', {str(tmp_path / 'motion.npz')!r}]",
            "make_test_motion.main()",
            "ik = {'pink', 'qpsolvers', 'daqp', 'retarget_dance', 'collision_model'}",
            "print(json.dumps(sorted(m for m in sys.modules if m.split('.')[0] in ik)))",
        )
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, timeout=120)
    assert json.loads(result.stdout.splitlines()[-1]) == []


@pytest.mark.unit
def test_synthetic_dancer_faces_its_heading_and_keeps_her_elbows_bent(tmp_path):
    path = dancer_keypoints(tmp_path / "keypoints.npz", heading_deg=30.0, turn_deg=60.0)
    keypoints, names, metadata = retarget_dance.load_keypoints(path, 100.0, 0.0)
    assert metadata["fps"] == 30.0 and len(keypoints) == 151
    joint = {name: keypoints[:, i] for i, name in enumerate(names)}
    # the retargeter's heading: from the right hip to the left one, turned a quarter
    left = joint["LeftLeg"] - joint["RightLeg"]
    heading = np.unwrap(np.arctan2(-left[:, 0], left[:, 1])) - retarget_dance.CAMERA_FACING_YAW
    assert heading[0] == pytest.approx(math.radians(30.0), abs=1e-6)
    # turned by the end of the first second (the resampling spline rings a little after it)
    np.testing.assert_allclose(heading[100:], math.radians(90.0), atol=1e-3)
    np.testing.assert_allclose(joint["Hips"][:, :2], 0.0, atol=1e-9)
    for side in ("Left", "Right"):
        upper = joint[f"{side}ForeArm"] - joint[f"{side}Arm"]
        fore = joint[f"{side}Hand"] - joint[f"{side}ForeArm"]
        cosine = np.sum(upper * fore, axis=1) / np.linalg.norm(upper, axis=1) / np.linalg.norm(fore, axis=1)
        assert np.arccos(cosine).min() > 0.35 + 0.5  # --min-elbow-flexion and room


@pytest.mark.unit
def test_synthetic_dancer_is_the_one_g3_was_made_from():
    # R0 and F regenerate their keypoints while G3 reads the stored ones: a fixture change must show here, not as a
    # retargeter change
    if not (GOLDEN_DIR / golden_retarget.SYNTHETIC_KEYPOINTS).is_file():
        pytest.skip(f"goldens missing (see {GOLDEN_DIR / 'README.txt'})")
    assert golden_retarget.fixture_differences(GOLDEN_DIR) == []


@pytest.mark.slow
def test_retarget_of_a_synthetic_dancer_ends_at_rest_within_limits(retarget):
    run = retarget("R0")
    assert run.exit_code == 0
    assert set(run.arrays) >= MOTION_KEYS
    assert len(run.arrays["dof_positions"]) == 251  # 1.5 s clip and 1 s settle at 100 Hz
    assert np.abs(run.arrays["dof_velocities"][-1]).max() < 0.02
    assert run.metadata["feasibility"]["limit_violations"] == []
    assert run.metadata["infeasible_ik_steps"] == 0
    assert run.metadata["min_link_distance_m"] > 0.039


@pytest.mark.slow
@pytest.mark.parametrize("name", list(PINNED_FRAMES))
def test_pinned_frames_of_the_synthetic_dancer(retarget, name):
    positions = retarget(name).arrays["dof_positions"]
    for frame, groups in PINNED_FRAMES[name].items():
        np.testing.assert_allclose(positions[frame], np.concatenate(groups), atol=1e-4, err_msg=f"{name} frame {frame}")


@pytest.mark.slow
def test_retarget_is_deterministic(retarget, tmp_path):
    # the goldens are compared bit for bit: two runs of the same input must agree that far
    options, argv = SYNTHETIC_RUNS["R0"]
    keypoints = dancer_keypoints(tmp_path / "keypoints.npz", **options)
    again = run_retarget(["--keypoints", str(keypoints), *argv], tmp_path / "motion.npz")
    assert differences(retarget("R0").arrays, again.arrays) == []


@pytest.mark.slow
@pytest.mark.parametrize("name", list(GOLDENS))
def test_retarget_reproduces_its_golden(name, tmp_path):
    missing = golden_retarget.missing_inputs(GOLDEN_DIR, [name])
    if missing:
        pytest.skip(f"golden inputs missing (see {GOLDEN_DIR / 'README.txt'}): {', '.join(missing)}")
    fresh = run_retarget(golden_retarget.golden_arguments(name, GOLDEN_DIR), tmp_path / "motion.npz")
    with np.load(GOLDEN_DIR / f"{name}.npz", allow_pickle=False) as data:
        golden = {key: data[key] for key in data.files}
    assert fresh.exit_code == 0
    assert differences(golden, fresh.arrays) == []


@pytest.mark.slow
def test_default_range_margin_keeps_the_crisp_v6_reference_inside_the_task_range(tmp_path):
    # REVIEW 2026-11-29: with 0.05 rad on every joint, the crisp_v6 arguments leave the 95 % range that the dance task
    # and the runtime clamp the targets to, so training and robot followed another reference than the retargeted one
    missing = golden_retarget.missing_inputs(GOLDEN_DIR, ["G1"])
    if missing:
        pytest.skip(f"golden inputs missing (see {GOLDEN_DIR / 'README.txt'}): {', '.join(missing)}")
    lower, upper, _ = motion_io.joint_limits(motion_io.load_model())
    middle = 0.5 * (lower + upper)
    half = 0.5 * (1.0 - 2.0 * motion_io.JOINT_RANGE_MARGIN_FRACTION) * (upper - lower)

    def outside(joint_pos: np.ndarray) -> dict[str, float]:
        excess = np.maximum(joint_pos - (middle + half), (middle - half) - joint_pos).max(axis=0)
        return {name: round(float(e), 4) for name, e in zip(motion_io.JOINT_NAMES, excess, strict=True) if e > 1e-9}

    # G1 is today's defaults with the legacy margin (golden_retarget.LEGACY_ARGUMENTS)
    with np.load(GOLDEN_DIR / "G1.npz", allow_pickle=False) as data:
        assert outside(data["joint_pos_f64"]) == {"right_arm_1": 0.029, "right_arm_3": 0.0159, "left_arm_1": 0.0194}
    argv = ["--keypoints", str(golden_retarget.golden_keypoints("G1")), *golden_retarget.CRISP_V6_ARGUMENTS]
    run = run_retarget(argv, tmp_path / "motion.npz")
    assert run.exit_code == 0
    assert outside(run.arrays["joint_pos_f64"]) == {}
    assert run.metadata["feasibility"]["limit_violations"] == []
