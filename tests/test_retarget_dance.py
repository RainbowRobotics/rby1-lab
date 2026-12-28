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
from xml.etree import ElementTree

import numpy as np
import pinocchio as pin
import pytest

TOOLS_DANCE_DIR = Path(__file__).resolve().parents[1] / "tools" / "dance"

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(TOOLS_DANCE_DIR))

import golden_retarget  # noqa: E402
import motion_io  # noqa: E402
import pink  # noqa: E402
import retarget_dance  # noqa: E402
import torque_shaping  # noqa: E402
from collision_model import build_collision_model, links_without_capsule  # noqa: E402
from golden_retarget import GOLDEN_DIR, GOLDENS, dancer_keypoints, differences, run_retarget  # noqa: E402
from motion_io import COM_TARGET_X, DEFAULT_URDF, JOINT_NAMES, WHEEL_SPEED_LIMIT  # noqa: E402

SYNTHETIC_RUNS = {
    # name: (dancer_keypoints options, retargeter options besides --keypoints and --output)
    # R0 is the G3 golden's run: its arguments (legacy switches of later packages) are kept in GOLDENS only; --strict
    # only sets the exit status
    "R0": ({}, [*GOLDENS["G3"][1], "--strict"]),
    # R0 holding the whole robot's center of mass, the wheels included
    "C0": ({}, [*GOLDENS["G3"][1], "--com-wheels"]),
    # its pinned frames are a9b48d1's: the arms in the heading frame, the torque limit in the IK, unshaped, and arm_3
    # at the arms' 80 rad/s^2, as then (the base's lag moves them 2e-3 rad)
    "F": (
        {"turn_deg": 60.0},
        [
            "--base-yaw",
            "follow",
            "--strict",
            "--arm-frame",
            "heading",
            "--torque-limit",
            "--no-torque-shaping",
            "--joint-acceleration",
            ".*_arm_3=80",
        ],
    ),
    # R0's dancer turned 30 degrees away from the camera, the base fixed: torso_5 takes up her heading. R30 takes the
    # arms in her heading frame (G3's arguments), A0 and A30 relative to her chest (the later --arm-frame wins)
    "R30": ({"heading_deg": 30.0}, list(GOLDENS["G3"][1])),
    "A0": ({}, [*GOLDENS["G3"][1], "--arm-frame", "chest"]),
    "A30": ({"heading_deg": 30.0}, [*GOLDENS["G3"][1], "--arm-frame", "chest"]),
    # today's defaults, shaped and not: the synthetic dancer is within the torque target, the stage leaves it as it is
    "D": ({}, ["--strict"]),
    "D_unshaped": ({}, ["--no-torque-shaping"]),
}

ARM_JOINTS = [JOINT_NAMES.index(f"{side}_arm_{i}") for side in ("right", "left") for i in range(7)]
"""Columns of right_arm_0-6 and left_arm_0-6 in the retargeter's joint order."""

UNPROTECTED_LINKS = ["link_head_0", "link_head_1", "link_head_2", "link_left_arm_6", "link_right_arm_6"]
"""Moving links of the Model M v1.2 URDF without a capsule: the head, and arm_6 inside the link_*_arm_5 capsule."""

PINNED_FRAMES = {
    # dof_positions at frames 0, 125 and the last (base x, y, yaw; torso_0-5; right_arm_0-6; left_arm_0-6; head_0-1)
    # [m, rad], R0's and F's written by the retargeter of the baseline commit a9b48d1 on 2026-12-01. A change that is
    # meant to move them updates them, and says so; atol 1e-4 rad leaves room for other BLAS builds, real changes move
    # 1e-3 or more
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
    # the default --arm-frame chest, which the goldens (heading) do not run: written on 2026-12-01 by the retargeter
    # of plan step S6 (retarget-2) on top of a9b48d1. torso_5 holds her 30 degrees; the arms at these frames are A0's
    # (= R0's) within 1e-3 rad
    "A30": {
        0: (
            [0.0, 0.0, 0.0],
            [0.000042, 0.672299, -0.760904, 0.088601, 0.000220, 0.523091],
            [-0.324707, -0.303503, -0.166296, -1.306482, -0.063183, -0.093105, 0.000249],
            [-0.379618, 0.311388, 0.237573, -1.530188, 0.065206, -0.091418, 0.000064],
            [0.000500, 0.000129],
        ),
        125: (
            [0.0, 0.0, 0.0],
            [0.000040, 0.672244, -0.757120, 0.084871, 0.000212, 0.523099],
            [-0.559044, -0.336884, -0.290245, -1.473829, -0.064272, -0.091355, -0.001150],
            [-0.150934, 0.290610, 0.113241, -1.357833, 0.064488, -0.093049, 0.000582],
            [0.000492, 0.000123],
        ),
        -1: (
            [0.0, 0.0, 0.0],
            [0.000041, 0.672647, -0.759168, 0.086516, 0.000215, 0.523094],
            [-0.252782, -0.298293, -0.129261, -1.271776, -0.063232, -0.093425, -0.000001],
            [-0.454857, 0.317465, 0.275415, -1.561047, 0.065232, -0.091151, -0.000001],
            [0.000497, 0.000126],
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


@pytest.fixture(scope="module")
def staged(tmp_path_factory):
    """Retarget R0's synthetic dancer through the Python entry (dancer_reference, then solve) once per option list
    and hand out ``(args, reference, joint_pos, base_pose, diagnostics)``."""
    keypoints = dancer_keypoints(tmp_path_factory.mktemp("staged") / "keypoints.npz", **SYNTHETIC_RUNS["R0"][0])
    results = {}

    def run(*options: str) -> tuple:
        if options not in results:
            argv = ["--keypoints", str(keypoints), "--output", "not_written.npz", *options]
            args = retarget_dance.build_parser().parse_args(argv)
            reference = retarget_dance.dancer_reference(args)
            results[options] = (args, reference, *retarget_dance.solve(args, reference))
        return results[options]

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
        # no entry: the group values above, at most the commanded per-joint limits (arm_3 60)
        "joint_acceleration": [],
        # the torque limit inside the IK is opt-in since the shaping stage after it holds the margin (2026-12-01)
        "torque_limit": False,
        "torque_shaping": True,
        # no time budget: the stage ends by its own rules, so the motion does not depend on the machine (2026-12-28)
        "torque_shaping_seconds": None,
        "torque_margin": 0.15,
        # the base path stage is opt-in: the motions up to crisp_v7 and the goldens are written without it
        "support_shaping": False,
        "support_margin": 0.05,
        "support_tau": 0.6,
        "support_jerk_time": 0.03,
        "support_max_shift": 0.5,
        "support_hold": 0.3,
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
        # the base link alone, as the motions made so far, until the owner decides
        "com_wheels": False,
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
        # the arms turn with the chest (owner decision 2026-12-01); 'heading' reproduces the motions up to crisp_v6
        "arm_frame": "chest",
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
def test_torque_margin_the_shaping_stage_cannot_hold_is_a_usage_error(capsys):
    # refused before the keypoints are read, not by the solver after the whole IK: from 0.99 on (the stage's pad) the
    # torque rows' lower ends lie above their upper ends
    for margin in ("0.99", "-0.01"):
        with pytest.raises(SystemExit) as stop:
            retarget_dance.main(["--keypoints", "missing.npz", "--output", "o", "--torque-margin", margin])
        assert stop.value.code == 2
        assert "--torque-margin must be in [0, 0.99) with --torque-shaping" in capsys.readouterr().err
    # without the stage the margin goes to --torque-limit alone, unchecked as before: the keypoints are read next
    with pytest.raises(FileNotFoundError):
        retarget_dance.main(
            ["--keypoints", "missing.npz", "--output", "o", "--torque-margin", "0.99", "--no-torque-shaping"]
        )


@pytest.mark.unit
def test_resolve_options_fills_the_twist_default_and_refuses_what_cannot_run():
    parse = retarget_dance.build_parser().parse_args
    base = ["--keypoints", "k", "--output", "o"]
    # --max-twist defaults by --base-yaw: the whole heading with a fixed base, the base's lag with follow
    args = parse(base)
    assert retarget_dance.resolve_options(args) is args and args.max_twist == 1.57
    assert retarget_dance.resolve_options(parse([*base, "--base-yaw", "follow"])).max_twist == 0.8
    assert retarget_dance.resolve_options(parse([*base, "--max-twist", "0.3"])).max_twist == 0.3
    # main turns an OptionError into a usage error; a Python caller can catch it as a ValueError
    for option, value in (("--range-margin-fraction", "0.5"), ("--torque-margin", "0.99")):
        with pytest.raises(retarget_dance.OptionError, match=f"{option} must be in") as refused:
            retarget_dance.resolve_options(parse([*base, option, value]))
        assert isinstance(refused.value, ValueError)


@pytest.mark.unit
def test_dancer_reference_of_a_turned_dancer(tmp_path):
    keypoints = dancer_keypoints(tmp_path / "keypoints.npz", heading_deg=30.0)
    args = retarget_dance.build_parser().parse_args(["--keypoints", str(keypoints), "--output", "o"])
    # straight from the parser: dancer_reference completes the options itself, as main does
    reference = retarget_dance.dancer_reference(args)
    assert args.max_twist == 1.57
    # 1.5 s of clip and her last pose held for --settle-time 1 s at 100 Hz; her medians are taken over the clip only
    assert reference.num_frames == 251 and reference.clip == slice(0, 151)
    # she stands on the spot facing 30 degrees off the camera: the fixed base stays put, torso_5 takes up her heading
    np.testing.assert_allclose(reference.base_pose, 0.0, atol=1e-12)
    np.testing.assert_allclose(reference.twist, math.radians(30.0), atol=1e-6)
    assert reference.heading[0] - reference.heading_zero == pytest.approx(math.radians(30.0), abs=1e-6)
    # --arm-frame chest: her segments are carried from her chest frame, which the twist does not turn
    turn = retarget_dance.rot_z(reference.twist)
    np.testing.assert_allclose(turn @ reference.arm_frame, reference.chest_rotation, atol=1e-12)
    per_frame = (reference.chest_rotation, reference.head_rotation, reference.hip_sway, reference.arm_directions)
    assert all(len(values) == reference.num_frames for values in per_frame)
    assert all(len(reference.segments[side][i]) == reference.num_frames for side in ("left", "right") for i in (0, 1))


@pytest.mark.unit
def test_shaping_progress_lines():
    settings = retarget_dance.ShapingSettings()
    start = {"iteration": 0, "worst_ratio": {"post_check": 1.2013, "one_step": 1.3789}, "seconds": 0.1}
    # no time budget by default: the stage ends by its own rules, so the line names none
    assert retarget_dance.shaping_progress_line(start, settings) == (
        "torque shaping: post-check 1.201, one-step 1.379 against a target of 0.85; at most 20 program(s)"
    )
    program = {
        "iteration": 2,
        "worst_ratio": {"post_check": 0.84, "one_step": 0.9157},
        "accepted": True,
        "limits_held": True,
        "trust_region": 0.03,
        "qp_status": "solved",
        "seconds": 5.61,
    }
    head = "torque shaping: program 2 (trust region 0.03 rad) at 5.6 s: "
    line = retarget_dance.shaping_progress_line
    assert line(program, settings) == head + "post-check 0.840, one-step 0.916, taken"
    assert line({**program, "accepted": False}, settings).endswith("one-step 0.916, peak not lower")
    assert line({**program, "accepted": False, "limits_held": False}, settings).endswith("limits broken")
    stopped = {**program, "worst_ratio": None, "accepted": False, "limits_held": None}
    stopped["qp_status"] = "maximum iterations reached"
    assert line(stopped, settings) == head + "solver stopped (maximum iterations reached), no motion"
    budgeted = retarget_dance.ShapingSettings(max_seconds=120.0)
    assert line(start, budgeted).endswith("at most 20 program(s) within 120 s")


@pytest.mark.unit
def test_torque_shaping_has_a_time_budget_only_when_one_is_given():
    # a wall-clock budget makes the written motion depend on the machine's load: a loaded PC wrote a 24 s clip above
    # the target with the former default of 120 s (2026-12-27)
    assert retarget_dance.ShapingSettings().max_seconds is None
    parse = retarget_dance.build_parser().parse_args
    arguments = ["--keypoints", "k", "--output", "o"]
    assert retarget_dance.resolve_options(parse(arguments)).torque_shaping_seconds is None
    given = retarget_dance.resolve_options(parse([*arguments, "--torque-shaping-seconds", "120"]))
    assert given.torque_shaping_seconds == 120.0
    for value in ("0", "-1", "nan", "inf"):
        with pytest.raises(retarget_dance.OptionError, match="--torque-shaping-seconds"):
            retarget_dance.resolve_options(parse([*arguments, "--torque-shaping-seconds", value]))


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


class _FakeSolver:
    """Stands in for ``pink.solve_ik``: records the limits and barriers of each call and refuses the calls ``refuse``
    rejects, as the QP does when the constraints cannot all be met."""

    def __init__(self, refuse=lambda limits, barriers: False):
        self.calls: list[tuple[list, object]] = []
        self.refuse = refuse

    def __call__(self, configuration, tasks, dt, solver, limits=None, barriers=None, safety_break=True):
        self.calls.append((list(limits), barriers))
        if self.refuse(limits, barriers):
            raise pink.exceptions.NoSolutionFound(None, None)
        return np.full(3, float(len(self.calls)))


MOTION, TORQUE, BARRIERS = object(), object(), [object()]
"""Stand-ins for the joint motion limit, the torque limit and the barriers of an IK step."""


def _step(solver: _FakeSolver, torque=TORQUE) -> str:
    return retarget_dance.solve_step(None, [], 0.01, MOTION, torque, BARRIERS, solve=solver, where="frame 7")[1]


@pytest.mark.unit
def test_feasible_ik_step_is_solved_once_as_before():
    solver = _FakeSolver()
    velocity, tag = retarget_dance.solve_step(None, [], 0.01, MOTION, TORQUE, BARRIERS, solve=solver)
    # the call the frame loop made before solve_step: every constraint, the barriers as given
    assert solver.calls == [([MOTION, TORQUE], BARRIERS)]
    assert tag == "" and velocity.tolist() == [1.0, 1.0, 1.0]


@pytest.mark.unit
def test_ik_step_gives_up_the_torque_limit_before_the_barrier():
    solver = _FakeSolver(lambda limits, barriers: TORQUE in limits)
    assert _step(solver) == "torque"
    assert solver.calls[1] == ([MOTION], BARRIERS)


@pytest.mark.unit
def test_ik_step_drops_the_barrier_only_after_the_torque_limit():
    solver = _FakeSolver(lambda limits, barriers: barriers is not None)
    assert _step(solver) == "barrier"
    assert solver.calls == [([MOTION, TORQUE], BARRIERS), ([MOTION], BARRIERS), ([MOTION, TORQUE], None)]
    # neither can be kept: both go, the joint motion limits stay
    solver = _FakeSolver(lambda limits, barriers: barriers is not None or TORQUE in limits)
    assert _step(solver) == "barrier+torque"
    assert len(solver.calls) == 4 and solver.calls[3] == ([MOTION], None)


@pytest.mark.unit
def test_ik_step_without_torque_limit_has_two_attempts():
    solver = _FakeSolver(lambda limits, barriers: True)
    with pytest.raises(RuntimeError, match="frame 7") as failure:
        _step(solver, torque=None)
    assert solver.calls == [([MOTION], BARRIERS), ([MOTION], None)]
    assert isinstance(failure.value.__cause__, pink.exceptions.NoSolutionFound)
    assert _step(_FakeSolver(lambda limits, barriers: barriers is not None), torque=None) == "barrier"


def _motion_limit(acceleration: float = 80.0, braking: float = 6.0):
    """The joint motion limit of the 22 joints of the retargeter's model, one acceleration and braking for all."""
    _, model = retarget_dance.reduced_model(DEFAULT_URDF)
    ids = [model.getJointId(name) for name in JOINT_NAMES]
    limit = retarget_dance.JointMotionLimit(model, ids, np.full(model.nv, acceleration), np.full(model.nv, braking))
    return model, limit


def _boxes(limit, q: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """Upper and lower velocity bounds (22,) of a step [rad/s] from the limit's inequalities."""
    G, h = limit.compute_qp_inequalities(q, dt)
    n = len(limit.v_index)
    assert np.array_equal(G[:n], -G[n:])
    return h[:n] / dt, -h[n:] / dt


@pytest.mark.unit
def test_joint_motion_limit_brakes_alike_at_both_limits():
    model, limit = _motion_limit()
    joint = JOINT_NAMES.index("right_arm_3")
    q_index, v_index = limit.q_index[joint], limit.v_index[joint]
    lower, upper, dt = limit.lower[joint], limit.upper[joint], 0.01
    # 10 mrad from a limit at 3 rad/s toward it: braking allows sqrt(2 * 6 * 0.01) rad/s, the acceleration bound
    # 3 - 80 dt. The lower limit must brake like the upper one: the acceleration bound alone (-2.2) would run the joint
    # past it
    stop = math.sqrt(2.0 * 6.0 * 0.01)
    for start, speed, expected in ((upper - 0.01, 3.0, stop), (lower + 0.01, -3.0, -stop)):
        q = pin.neutral(model)
        q[q_index] = start
        limit.v_prev = np.zeros(model.nv)
        limit.v_prev[v_index] = speed
        high, low = _boxes(limit, q, dt)
        assert high[joint] == pytest.approx(expected, abs=1e-9) and low[joint] == pytest.approx(expected, abs=1e-9)
        assert lower <= start + low[joint] * dt and start + high[joint] * dt <= upper


@pytest.mark.unit
def test_joint_motion_limit_is_unchanged_where_the_boxes_meet():
    model, limit = _motion_limit(acceleration=20.0, braking=2.0)
    rng = np.random.default_rng(3)
    dt, n = 0.01, len(limit.v_index)
    a = limit.acceleration
    missed = 0
    for _ in range(200):
        q = pin.neutral(model)
        joints = rng.uniform(limit.lower, limit.upper)
        # half the joints a few centimeters of a radian from a limit, where braking binds
        near = rng.random(n) < 0.5
        joints[near] = np.where(rng.random(near.sum()) < 0.5, limit.lower[near], limit.upper[near])
        joints[near] += np.sign(0.5 * (limit.lower + limit.upper) - joints)[near] * rng.uniform(0.0, 0.05, near.sum())
        q[limit.q_index] = joints
        limit.v_prev = np.zeros(model.nv)
        limit.v_prev[limit.v_index] = rng.uniform(-3.0, 3.0, n)
        v_prev = limit.v_prev[limit.v_index]
        # the bounds where the boxes meet, worked out apart from the class: the rule must not move them
        room_up = np.maximum(limit.upper - joints, 0.0)
        room_down = np.maximum(joints - limit.lower, 0.0)
        high_b = np.minimum(np.minimum(limit.velocity, np.sqrt(2.0 * limit.braking * room_up)), room_up / dt)
        low_b = -np.minimum(np.minimum(limit.velocity, np.sqrt(2.0 * limit.braking * room_down)), room_down / dt)
        old_high = np.minimum(high_b, v_prev + a * dt)
        old_low = np.maximum(low_b, v_prev - a * dt)
        old_low = np.minimum(old_low, old_high)
        _, h = limit.compute_qp_inequalities(q, dt)
        meet = v_prev + a * dt >= low_b
        missed += int((~meet).sum())
        assert np.array_equal(h[:n][meet], (old_high * dt)[meet]) and np.array_equal(h[n:][meet], (-old_low * dt)[meet])
        assert np.all(-h[n:] <= h[:n])
    assert missed > 0, "the sample must reach the case the rule changes"


@pytest.mark.unit
def test_warnings_name_what_failed():
    clean = {
        "min_link_distance_m": 0.0398,
        "min_link_distance_at_s": 2.0,
        "closest_link_pair": "link_torso_5-link_right_arm_5",
        "barrier_dropped_steps": 0,
        "barrier_dropped_at_s": [],
        "torque_limit_relaxed_steps": 0,
        "torque_limit_relaxed_at_s": [],
        "motion_limit_conflict_steps": 0,
        "motion_limit_braking_steps": 0,
        "motion_limit_conflict_peak": {},
        "torque_limit": {"enabled": True, "peak_base_yaw_rate_rad_s": 0.0, "peak_base_yaw_acceleration_rad_s2": 0.0},
    }
    # 0.2 mm under the asked 4 cm is what the soft barrier lets through (crisp_v6); a file of revision 1 has no counters
    assert retarget_dance.retarget_warnings(clean, 0.04) == []
    assert retarget_dance.retarget_warnings({"min_link_distance_m": 0.0398}, 0.04) == []
    cases = {
        "barrier_dropped": {"barrier_dropped_steps": 2, "barrier_dropped_at_s": [1.23, 1.24]},
        "clearance": {"min_link_distance_m": 0.037},
        "torque_relaxed": {"torque_limit_relaxed_steps": 1, "torque_limit_relaxed_at_s": [3.5]},
        "motion_limit_conflict": {
            "motion_limit_conflict_steps": 2,
            "motion_limit_braking_steps": 1,
            "motion_limit_conflict_peak": {"right_arm_3": 3.3},
        },
        "base_rotation": {"torque_limit": {**clean["torque_limit"], "peak_base_yaw_rate_rad_s": 2.735}},
    }
    cases["base_rotation"]["torque_limit"]["peak_base_yaw_acceleration_rad_s2"] = 12.0
    lines = {name: retarget_dance.retarget_warnings({**clean, **change}, 0.04) for name, change in cases.items()}
    for name, found in lines.items():
        assert len(found) == 1 and found[0].startswith(f"warning [{name}]: "), (name, found)
    assert "link_torso_5-link_right_arm_5" in lines["barrier_dropped"][0] and "0.04 m" in lines["barrier_dropped"][0]
    assert "1.23, 1.24 s" in lines["barrier_dropped"][0]
    # the metadata lists the first steps' times only
    many = {"barrier_dropped_steps": 25, "barrier_dropped_at_s": [round(0.01 * k, 2) for k in range(20)]}
    assert "0.18, 0.19, ... s" in retarget_dance.retarget_warnings({**clean, **many}, 0.04)[0]
    assert "0.037 m" in lines["clearance"][0] and str(motion_io.CLEARANCE_TOLERANCE) in lines["clearance"][0]
    assert "in 2 step(s), 1 of them braking" in lines["motion_limit_conflict"][0]
    assert "right_arm_3 3.3" in lines["motion_limit_conflict"][0]
    assert "peak 2.7 rad/s, 12 rad/s^2" in lines["base_rotation"][0]
    # a turning base without the torque limit, or one too slow to matter, is no warning
    off = {"enabled": False, "peak_base_yaw_rate_rad_s": 2.7, "peak_base_yaw_acceleration_rad_s2": 12.0}
    assert retarget_dance.retarget_warnings({**clean, "torque_limit": off}, 0.04) == []
    slow = {"enabled": True, "peak_base_yaw_rate_rad_s": 0.1, "peak_base_yaw_acceleration_rad_s2": 1.0}
    assert retarget_dance.retarget_warnings({**clean, "torque_limit": slow}, 0.04) == []


def _shaping_block(status: str) -> dict:
    """A metadata ``torque_shaping`` block of a run that ends with ``status`` after two programs."""
    return {
        "enabled": True,
        "status": status,
        "stop_reason": "within_target" if status == "held" else "iteration_limit",
        "target_ratio": 0.6,
        "iterations": 2,
        "returned_iteration": 1,
        "worst_ratio": {"post_check": [1.2, 0.81, 0.83], "one_step": [1.38, 0.9, 0.95]},
        "max_change_deg": {"right_arm_3": 0.45, "torso_1": 0.03, "left_arm_0": 0.36},
        "frames_changed": 244,
        "slack_used": 0.21,
        "runtime_s": 5.3,
    }


@pytest.mark.unit
def test_shaping_short_of_its_target_is_a_warning():
    # owner decision 2026-12-01: a warning recorded and printed, exit status 1 with --strict only
    assert retarget_dance.retarget_warnings({"torque_shaping": _shaping_block("held")}, 0.04) == []
    assert retarget_dance.retarget_warnings({"torque_shaping": {"enabled": False}}, 0.04) == []
    lines = retarget_dance.retarget_warnings({"torque_shaping": _shaping_block("not_held")}, 0.04)
    assert len(lines) == 1 and lines[0].startswith("warning [torque_shaping]: ")
    # the ratios of the motion written: the iteration returned, not the last one
    assert "within 0.6 of their ratings (iteration_limit, 2 program(s), slack 0.21)" in lines[0]
    assert "post-check 0.81, one-step 0.9" in lines[0]


@pytest.mark.unit
def test_shaping_summary_prints_before_and_after():
    summary = retarget_dance.shaping_summary(_shaping_block("not_held"), joints=2)
    assert summary == {
        "status": "not_held",
        "iterations": 2,
        "worst_ratio": {"post_check": [1.2, 0.81], "one_step": [1.38, 0.9]},
        "max_change_deg": {"right_arm_3": 0.45, "left_arm_0": 0.36},
        "frames_changed": 244,
        "slack_used": 0.21,
        "runtime_s": 5.3,
    }
    assert retarget_dance.shaping_summary({"enabled": False}) == {"enabled": False}


def _without_capsules(target: Path, prefix: str | tuple[str, ...]) -> Path:
    """A copy of the Model M URDF without the capsules of the links whose names start with ``prefix``."""
    tree = ElementTree.parse(DEFAULT_URDF)
    for link in tree.getroot().findall("link"):
        if link.get("name").startswith(prefix):
            for collision in link.findall("collision"):
                if collision.find("geometry/capsule") is not None:
                    link.remove(collision)
    tree.write(target)
    return target


@pytest.mark.unit
def test_urdf_with_an_arm_without_capsules_is_refused(tmp_path):
    _, model = retarget_dance.reduced_model(DEFAULT_URDF)
    geometry, pairs = build_collision_model(model, DEFAULT_URDF)
    assert (len(geometry.geometryObjects), len(pairs)) == (17, 92)
    assert links_without_capsule(DEFAULT_URDF) == UNPROTECTED_LINKS
    # an arm without shapes would pass through the torso unnoticed
    left_bare = _without_capsules(tmp_path / "left_bare.urdf", "link_left_arm_")
    with pytest.raises(ValueError, match=r"left_bare\.urdf has no <capsule> collision on the link_left_arm_ links"):
        build_collision_model(model, left_bare)
    assert "link_left_arm_0" in links_without_capsule(left_bare)
    bare = _without_capsules(tmp_path / "bare.urdf", "link_")
    with pytest.raises(ValueError, match="on the link_right_arm_ and link_left_arm_ links: .* the arms clear"):
        build_collision_model(model, bare)


@pytest.mark.unit
# a copied URDF has no core ranges of its own in core_joint_limits.json
@pytest.mark.filterwarnings("ignore:no core joint ranges listed:UserWarning")
def test_command_line_refuses_a_urdf_with_an_arm_without_capsules(tmp_path, capsys):
    keypoints = dancer_keypoints(tmp_path / "keypoints.npz")
    left_bare = _without_capsules(tmp_path / "left_bare.urdf", "link_left_arm_")
    output = tmp_path / "motion.npz"
    with pytest.raises(SystemExit) as stop:
        retarget_dance.main(["--keypoints", str(keypoints), "--output", str(output), "--urdf", str(left_bare)])
    # a usage error that names the reason, before any IK step and without a motion file
    assert stop.value.code == 2
    assert "error: " in (err := capsys.readouterr().err) and "no <capsule> collision on the link_left_arm_ links" in err
    assert not output.exists()


@pytest.mark.unit
def test_wrist_capsule_holds_arm_6_and_the_closed_gripper():
    root = ElementTree.parse(DEFAULT_URDF).getroot()
    links = {link.get("name"): link for link in root.findall("link")}
    joints = {joint.get("name"): joint for joint in root.findall("joint")}

    def origin(element) -> tuple[np.ndarray, np.ndarray]:
        found = element.find("origin")
        return tuple(np.array([float(v) for v in found.get(key).split()]) for key in ("xyz", "rpy"))

    for side, letter in (("right", "r"), ("left", "l")):
        collisions = links[f"link_{side}_arm_5"].findall("collision")
        collisions = [c for c in collisions if c.find("geometry/capsule") is not None]
        assert len(collisions) == 1
        xyz, rpy = origin(collisions[0])
        capsule = collisions[0].find("geometry/capsule")
        radius, half = float(capsule.get("radius")), 0.5 * float(capsule.get("length"))
        # the capsule lies on the z axis of link_*_arm_5, which is the axis arm_6 turns about from that link's origin:
        # a point of arm_6 or the gripper keeps its place relative to the capsule at any arm_6 angle
        assert xyz[0] == xyz[1] == 0.0 and not rpy.any()
        wrist = joints[f"{side}_arm_6"]
        assert wrist.find("parent").get("link") == f"link_{side}_arm_5"
        assert not np.concatenate(origin(wrist)).any() and wrist.find("axis").get("xyz").split() == ["0", "0", "1"]
        tool = joints[f"tool_{side}"]
        tool_xyz, tool_rpy = origin(tool)
        assert tool.find("parent").get("link") == f"link_{side}_arm_6" and not tool_rpy.any()

        def inside(point: np.ndarray, center: float = xyz[2], half: float = half, radius: float = radius) -> bool:
            along = max(abs(point[2] - center) - half, 0.0)
            return math.hypot(math.hypot(point[0], point[1]), along) < radius

        assert inside(np.zeros(3)) and inside(tool_xyz)
        # the finger joints at zero, the closed gripper (ee z -0.1261 plus finger z -0.075, x +-0.003)
        for finger in (1, 2):
            joint = joints[f"gripper_finger_{letter}{finger}"]
            assert joint.find("parent").get("link") == f"ee_{side}"
            assert inside(tool_xyz + origin(joint)[0]), f"{side} finger {finger}"


@pytest.mark.unit
def test_torque_limit_reads_gear_ratings_from_the_given_urdf(tmp_path):
    tree = ElementTree.parse(DEFAULT_URDF)
    tree.getroot().find("joint[@name='right_arm_3']/limit").set("effort", "40")
    urdf = tmp_path / "weak_elbow.urdf"
    tree.write(urdf)
    _, model = retarget_dance.reduced_model(DEFAULT_URDF)
    ids = [model.getJointId(name) for name in JOINT_NAMES]
    elbow = JOINT_NAMES.index("right_arm_3")
    weak = retarget_dance.JointTorqueLimit(model, ids, list(JOINT_NAMES), 0.15, urdf=urdf)
    shipped = retarget_dance.JointTorqueLimit(model, ids, list(JOINT_NAMES), 0.15)
    assert weak.gear[elbow] == pytest.approx(40.0 * 0.85) and shipped.gear[elbow] == pytest.approx(54.0 * 0.85)
    others = np.arange(len(JOINT_NAMES)) != elbow
    assert np.array_equal(weak.gear[others], shipped.gear[others])
    # the drive tables are Model M v1.2's for any URDF
    assert np.array_equal(weak.drive, shipped.drive)


@pytest.mark.unit
def test_robot_arm_directions_are_measured_in_the_chest_frame():
    _, model = retarget_dance.reduced_model(DEFAULT_URDF)
    data = model.createData()

    def forward_kinematics(changes: dict[str, float]):
        q = pin.neutral(model)
        for name, value in {**motion_io.DANCE_STANCE, **changes}.items():
            q[model.joints[model.getJointId(name)].idx_q] = value
        pin.framesForwardKinematics(model, data, q)
        return lambda frame: data.oMf[model.getFrameId(frame)]

    transform = forward_kinematics({})
    chest0 = transform("link_torso_5").rotation.copy()
    stance = retarget_dance.robot_arm_directions(transform, chest0)
    # in the stance the chest frame is the base frame (forward, left, up), the axes of the dancer's chest frame
    for j, side in enumerate(retarget_dance.SIDES):
        shoulder, elbow, wrist = (transform(f"link_{side}_arm_{i}").translation for i in (1, 3, 6))
        for i, segment in enumerate((elbow - shoulder, wrist - elbow)):
            np.testing.assert_allclose(stance[j, i], segment / np.linalg.norm(segment), atol=1e-12)
    # the arms hang from the chest: twisting the torso turns them along, the chest frame with them
    twisted = retarget_dance.robot_arm_directions(forward_kinematics({"torso_5": 0.5}), chest0)
    np.testing.assert_allclose(twisted, stance, atol=1e-12)
    # an arm joint moves its own arm only: right_arm_2 turns the bent forearm about (nearly) the upper arm
    bent = retarget_dance.robot_arm_directions(forward_kinematics({"right_arm_2": 0.5}), chest0)
    angles = retarget_dance.angle_between_deg(bent, stance)
    assert angles[0, 1] > 5.0 and np.abs(angles[1]).max() < 1e-9


@pytest.mark.unit
def test_angle_between_is_exact_for_small_angles():
    turn = 1e-7  # rad: arccos of the dot product rounds this to 0
    a, b = np.array([1.0, 0.0, 0.0]), np.array([math.cos(turn), math.sin(turn), 0.0])
    assert retarget_dance.angle_between_deg(a, b) == pytest.approx(math.degrees(turn), rel=1e-9)
    pairs = np.array([[[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]], [[2.0, 0.0, 0.0], [0.0, 3.0, 0.0]]])
    np.testing.assert_allclose(retarget_dance.angle_between_deg(pairs[:, 0], pairs[:, 1]), [180.0, 90.0])


@pytest.mark.unit
def test_arm_direction_error_summary_separates_the_turned_frames():
    # 2 s at 100 Hz: the robot's segments 5 degrees off hers in the first second, 20 in the second, each side and
    # segment offset by its own extra degree so that a mixed-up index shows; the dancer turns 12 degrees (either
    # sign counts) in the second second only, 9.9 in the first
    rate, frames = 100.0, 200
    offset = np.arange(4.0).reshape(2, 2)
    error_deg = np.where(np.arange(frames) < 100, 5.0, 20.0)[:, None, None] + offset
    angle = np.radians(error_deg)
    robot = np.stack([np.cos(angle), np.sin(angle), np.zeros_like(angle)], axis=-1)
    dancer = np.broadcast_to([1.0, 0.0, 0.0], robot.shape)
    twist = np.radians(np.where(np.arange(frames) < 100, 9.9, -12.0))
    summary = retarget_dance.arm_direction_error_summary(robot, dancer, rate, twist)
    assert list(summary) == list(retarget_dance.SIDES)
    for j, side in enumerate(retarget_dance.SIDES):
        assert list(summary[side]) == list(retarget_dance.ARM_SEGMENTS)
        for i, segment in enumerate(retarget_dance.ARM_SEGMENTS):
            extra = offset[j, i]
            assert summary[side][segment] == {
                "mean": pytest.approx(12.5 + extra, abs=0.01),
                "worst_second": pytest.approx(20.0 + extra, abs=0.01),
                "turned": {"mean": pytest.approx(20.0 + extra, abs=0.01), "frames": 100},
            }
    # a dancer who never turns that far has no turned frames to average
    calm = retarget_dance.arm_direction_error_summary(robot, dancer, rate, np.zeros(frames))
    assert calm["left"]["forearm"]["turned"] == {"mean": None, "frames": 0}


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


PER_FRAME_DIAGNOSTICS = (
    "clearance_m",
    "closest_pair",
    "com_x_m",
    "wrist_target_m",
    "elbow_target_m",
    "wrist_error_m",
    "elbow_error_m",
    "arm_directions",
    "step_tag",
    "motion_limit_conflict",
    "motion_limit_braking",
    "motion_limit_excess",
)
"""Diagnostics of ``retarget_dance.solve`` with one row per frame."""


@pytest.mark.slow
def test_solve_returns_per_frame_diagnostics(retarget, staged):
    command_line = retarget("R0")
    args, reference, joint_pos, base_pose, diagnostics = staged(*SYNTHETIC_RUNS["R0"][1])
    # the Python entry gives the command line's motion and metadata, bit for bit (paths aside)
    assert np.array_equal(joint_pos, command_line.arrays["joint_pos_f64"])
    assert np.array_equal(base_pose, command_line.arrays["base_pose_f64"])
    # the reference's base pose, not shared: editing the motion's must not move what the metadata measures against
    assert np.array_equal(base_pose, reference.base_pose) and not np.shares_memory(base_pose, reference.base_pose)
    metadata = retarget_dance.motion_metadata(args, reference, diagnostics)
    assert differences({"metadata": json.dumps(metadata)}, command_line.arrays) == []

    frames = len(joint_pos)
    assert {key: len(diagnostics[key]) for key in PER_FRAME_DIAGNOSTICS} == dict.fromkeys(PER_FRAME_DIAGNOSTICS, frames)
    # the look-ahead: the step of frame k aims the arms at frame k + 9 (--arm-task-gain 0.1), so frames 1 .. 8 never
    # get arm targets of their own; frame 0's are those the IK converged on
    arm_lead = round(1.0 / args.arm_task_gain) - 1
    assert arm_lead == 9
    without_target = np.isnan(diagnostics["wrist_target_m"]).any(axis=(1, 2))
    assert np.flatnonzero(without_target).tolist() == list(range(1, arm_lead))
    assert np.array_equal(np.isnan(diagnostics["elbow_target_m"]).any(axis=(1, 2)), without_target)
    for key in ("wrist_error_m", "elbow_error_m"):
        assert np.array_equal(np.isnan(diagnostics[key]).any(axis=1), without_target), key
    # the errors are those of the motion returned: link_*_arm_6 of the written positions against the frame's target
    _, model = retarget_dance.reduced_model(DEFAULT_URDF)
    data = model.createData()
    q_index = [model.joints[model.getJointId(name)].idx_q for name in JOINT_NAMES]
    for k in (0, arm_lead, frames // 2, frames - 1):
        q = pin.neutral(model)
        q[q_index] = joint_pos[k]
        pin.framesForwardKinematics(model, data, q)
        for j, side in enumerate(retarget_dance.SIDES):
            wrist = data.oMf[model.getFrameId(f"link_{side}_arm_6")].translation
            distance = np.linalg.norm(wrist - diagnostics["wrist_target_m"][k, j])
            assert diagnostics["wrist_error_m"][k, j] == pytest.approx(distance, abs=1e-12), (k, side)
    # nothing given up and no step past --acceleration on the gentle dancer; the barrier kept its distance
    assert set(diagnostics["step_tag"].tolist()) == {""}
    assert not diagnostics["motion_limit_conflict"].any() and not diagnostics["motion_limit_braking"].any()
    assert not diagnostics["motion_limit_excess"].any()
    assert diagnostics["clearance_m"].min() > 0.04 - motion_io.CLEARANCE_TOLERANCE
    closest = diagnostics["closest_pair"][diagnostics["clearance_m"].argmin()]
    assert diagnostics["collision_pairs"][closest] == metadata["closest_link_pair"]


@pytest.mark.slow
def test_motion_ends_at_rest_after_the_settle_time(staged):
    last_speed = {}
    # R0's options hold the default --settle-time 1.0: the same run as test_solve_returns_per_frame_diagnostics
    for settle, options in ((1.0, ()), (0.0, ("--settle-time", "0.0"))):
        args, reference, joint_pos, _, _ = staged(*SYNTHETIC_RUNS["R0"][1], *options)
        assert args.settle_time == settle
        # the held pose is appended after the clip: the clip's frames, which her medians are taken over, stay the same
        assert reference.clip == slice(0, 151) and len(joint_pos) == 151 + round(settle * args.rate)
        last_speed[settle] = np.abs(joint_pos[-1] - joint_pos[-2]).max() * args.rate
    # without the held pose the arms are still swinging at the last frame
    assert last_speed[1.0] < 0.02 < last_speed[0.0]


@pytest.mark.slow
def test_python_entry_shapes_quietly_by_default(retarget, monkeypatch, tmp_path, capsys):
    # D: today's defaults, the torque shaping on; solve's progress is None, as a Python caller leaves it
    passed_progress = []
    shape_torques = retarget_dance.shape_torques

    def recording_stage(*stage_args, progress, **kwargs):
        passed_progress.append(progress)
        return shape_torques(*stage_args, progress=progress, **kwargs)

    monkeypatch.setattr(retarget_dance, "shape_torques", recording_stage)
    options, argv = SYNTHETIC_RUNS["D"]
    keypoints = dancer_keypoints(tmp_path / "keypoints.npz", **options)
    args = retarget_dance.build_parser().parse_args(["--keypoints", str(keypoints), "--output", "o.npz", *argv])
    capsys.readouterr()
    reference = retarget_dance.dancer_reference(args)
    joint_pos, base_pose, diagnostics = retarget_dance.solve(args, reference)
    # the stage ran without a progress printer and nothing reached stdout or stderr
    assert passed_progress == [None]
    assert capsys.readouterr() == ("", "")
    block = diagnostics["torque_shaping"]
    assert block["enabled"] and block["status"] == "held" and block["stop_reason"] == "within_target"
    # the motion is the command line's, whose main hands the stage its stderr printer
    monkeypatch.undo()
    command_line = retarget("D")
    assert np.array_equal(joint_pos, command_line.arrays["joint_pos_f64"])
    assert np.array_equal(base_pose, command_line.arrays["base_pose_f64"])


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

    # G1 runs with the legacy margin (golden_retarget.LEGACY_ARGUMENTS); the run below has today's defaults, shaped
    with np.load(GOLDEN_DIR / "G1.npz", allow_pickle=False) as data:
        assert outside(data["joint_pos_f64"]) == {"right_arm_1": 0.029, "right_arm_3": 0.0159, "left_arm_1": 0.0194}
    argv = ["--keypoints", str(golden_retarget.golden_keypoints("G1")), *golden_retarget.CRISP_V6_ARGUMENTS]
    run = run_retarget(argv, tmp_path / "motion.npz")
    assert run.exit_code == 0
    assert outside(run.arrays["joint_pos_f64"]) == {}
    assert run.metadata["feasibility"]["limit_violations"] == []


@pytest.mark.slow
def test_strict_exit_code(retarget):
    # R0 runs with --strict: a clean motion (verdict passed, nothing given up) exits 0 and warns about nothing; the
    # note on the links without a shape does not count
    run = retarget("R0")
    assert "--strict" in SYNTHETIC_RUNS["R0"][1]
    assert run.exit_code == 0
    assert not [line for line in run.output.splitlines() if line.startswith(("warning", "failed", "not checked"))]
    assert run.metadata["feasibility"]["verdict"]["passed"]
    assert sum(line.startswith("note: the self-collision barrier") for line in run.output.splitlines()) == 1


@pytest.mark.slow
def test_ik_counters_and_revision_are_recorded(retarget):
    metadata = retarget("R0").metadata
    assert metadata["retarget_revision"] == retarget_dance.RETARGET_REVISION == 2
    counters = (
        "infeasible_ik_steps",
        "torque_limit_relaxed_steps",
        "barrier_dropped_steps",
        "motion_limit_conflict_steps",
        "motion_limit_braking_steps",
    )
    assert {key: metadata[key] for key in counters} == dict.fromkeys(counters, 0)
    assert metadata["barrier_dropped_at_s"] == metadata["torque_limit_relaxed_at_s"] == []
    assert metadata["motion_limit_conflict_peak"] == {}
    # the closest pair of the clip and when; its distance is min_link_distance_m
    pairs = build_collision_model(retarget_dance.reduced_model(DEFAULT_URDF)[1], DEFAULT_URDF)[1]
    assert metadata["closest_link_pair"] in pairs
    assert 0.0 <= metadata["min_link_distance_at_s"] <= 2.5


@pytest.mark.slow
def test_tight_acceleration_limits_drop_the_barrier_and_warn(tmp_path):
    # the URDF's 5/10 rad/s^2 on the 63-75 clip: the collision barrier cannot be kept in hundreds of IK steps and
    # braking before the position limits goes past --acceleration. The synthetic dancer is too gentle to reach either
    missing = golden_retarget.missing_inputs(GOLDEN_DIR, ["G1"])
    if missing:
        pytest.skip(f"golden inputs missing (see {GOLDEN_DIR / 'README.txt'}): {', '.join(missing)}")
    # the goldens' arguments set arm_3 exactly (80); the later entry brings it down with the other arm joints
    argv = [
        *golden_retarget.golden_arguments("G1"),
        "--acceleration",
        "5",
        "10",
        "10",
        "--joint-acceleration",
        ".*_arm_3=10",
        "--strict",
    ]
    run = run_retarget(argv, tmp_path / "motion.npz")
    metadata = run.metadata
    # the torque limit holds in all of them: the barrier is given up alone (solve_step tag 'barrier')
    assert metadata["barrier_dropped_steps"] == metadata["infeasible_ik_steps"] > retarget_dance.LISTED_STEP_TIMES
    assert metadata["torque_limit_relaxed_steps"] == 0 and metadata["torque_limit_relaxed_at_s"] == []
    dropped_at = metadata["barrier_dropped_at_s"]
    assert len(dropped_at) == retarget_dance.LISTED_STEP_TIMES and dropped_at == sorted(set(dropped_at))
    assert metadata["motion_limit_conflict_steps"] >= metadata["motion_limit_braking_steps"] > 0
    peak = metadata["motion_limit_conflict_peak"]
    assert peak and set(peak) <= set(JOINT_NAMES) and min(peak.values()) > 1.0
    assert list(peak.values()) == sorted(peak.values(), reverse=True)
    assert metadata["min_link_distance_m"] < 0.04 - motion_io.CLEARANCE_TOLERANCE
    warned = {line.split(":")[0] for line in run.output.splitlines() if line.startswith("warning [")}
    assert {"warning [barrier_dropped]", "warning [clearance]", "warning [motion_limit_conflict]"} <= warned
    assert "warning [torque_relaxed]" not in warned
    assert run.exit_code == 1


@pytest.mark.slow
def test_com_report_agrees_with_the_support_check_with_wheels(retarget):
    wheels, base_only = retarget("C0").metadata, retarget("R0").metadata
    assert wheels["com_includes_wheels"] is True and base_only["com_includes_wheels"] is False
    # with the wheels the retargeter's center of mass is the support check's (free-base model, float32 positions)
    assert abs(wheels["com_x_m"]["mean"] - wheels["feasibility"]["support"]["com_x_m"]["mean"]) < 5e-4
    # without them the whole robot's sits 3.7 mm behind what is held and reported
    gap = base_only["com_x_m"]["mean"] - base_only["feasibility"]["support"]["com_x_m"]["mean"]
    assert 0.003 < gap < 0.0045


@pytest.mark.slow
def test_arm_error_statistics_skip_frames_without_their_own_target(retarget):
    metadata = retarget("R0").metadata
    # frames 1 .. arm_lead - 1 have no arm target of their own (the look-ahead starts at arm_lead = 9 with the default
    # --arm-task-gain 0.1): 251 frames less 8
    arm_lead = round(1.0 / 0.1) - 1
    assert metadata["wrist_target_error_m"]["frames"] == 251 - (arm_lead - 1) == 243


@pytest.mark.slow
def test_unprotected_links_are_recorded(retarget):
    block = retarget("R0").metadata["self_collision"]
    assert block == {"shapes": 17, "pairs": 92, "moving_links_without_shape": UNPROTECTED_LINKS}


@pytest.mark.slow
def test_torque_limit_block_is_recorded(retarget):
    block = retarget("R0").metadata["torque_limit"]
    assert block == {
        "enabled": True,
        "margin": 0.15,
        "target_ratio": 0.85,
        "gear_ratings_urdf": str(DEFAULT_URDF),
        "base_rotation_modelled": False,
        "peak_base_yaw_rate_rad_s": 0.0,
        "peak_base_yaw_acceleration_rad_s2": 0.0,
    }


@pytest.mark.slow
def test_follow_mode_warns_that_base_rotation_is_not_modelled(retarget):
    follow, fixed = retarget("F"), retarget("R0")
    block = follow.metadata["torque_limit"]
    # the dancer turns 60 degrees in a second (smoothstep): the base follows at up to about 1.6 rad/s
    assert block["peak_base_yaw_rate_rad_s"] > 1.0 and block["base_rotation_modelled"] is False
    lines = [line for line in follow.output.splitlines() if line.startswith("warning [base_rotation]")]
    assert len(lines) == 1 and f"peak {block['peak_base_yaw_rate_rad_s']:.1f} rad/s" in lines[0]
    # the motion itself passes clean: the exit status of --strict comes from the retarget warning alone
    passed = {"passed": True, "failed": [], "warnings": [], "not_checked": []}
    assert follow.metadata["feasibility"]["verdict"] == passed
    assert follow.exit_code == 1
    assert fixed.exit_code == 0 and "base_rotation" not in fixed.output


@pytest.mark.slow
def test_chest_mapping_gives_a_turned_dancer_the_same_arm_joints(retarget):
    front, turned = (np.degrees(retarget(name).arrays["joint_pos_f64"]) for name in ("A0", "A30"))
    # torso_5 takes up her 30 degrees and her arms turn with her chest: relative to the robot's chest the arm targets,
    # and so the arm joints, are those of the dancer who faces the camera (0.15 degrees apart, 2026-12-01)
    torso_5 = JOINT_NAMES.index("torso_5")
    np.testing.assert_allclose(turned[:, torso_5] - front[:, torso_5], 30.0, atol=1.0)
    np.testing.assert_allclose(turned[:, ARM_JOINTS], front[:, ARM_JOINTS], atol=1.0)


@pytest.mark.slow
def test_heading_mapping_keeps_the_arms_of_a_front_facing_dancer(retarget):
    front, turned = (np.degrees(retarget(name).arrays["joint_pos_f64"]) for name in ("R0", "R30"))
    torso_5 = JOINT_NAMES.index("torso_5")
    np.testing.assert_allclose(turned[:, torso_5] - front[:, torso_5], 30.0, atol=1.0)
    # the chest turns, the arms keep their directions relative to the base: the arm joints undo the twist (right_arm_2
    # 27.8 degrees, 2026-12-01)
    assert np.abs(turned[:, ARM_JOINTS] - front[:, ARM_JOINTS]).max() > 10.0
    # a dancer who faces the camera has no twist to take up: both mappings are the same, bit for bit
    assert np.array_equal(retarget("A0").arrays["joint_pos_f64"], retarget("R0").arrays["joint_pos_f64"])


@pytest.mark.slow
def test_arm_frame_is_recorded(retarget):
    errors = {}
    for name, arm_frame in (("R0", "heading"), ("R30", "heading"), ("A0", "chest"), ("A30", "chest")):
        metadata = retarget(name).metadata
        assert metadata["arm_frame"] == metadata["args"]["arm_frame"] == arm_frame
        errors[name] = metadata["arm_direction_error_deg"]
        assert list(errors[name]) == ["right", "left"]
        for side in errors[name].values():
            assert list(side) == list(retarget_dance.ARM_SEGMENTS)
            assert all(0.0 <= value["mean"] <= value["worst_second"] for value in side.values())
            # the dancer who faces the camera is never turned, the other on every frame (251, her 30 degrees)
            for value in side.values():
                if name.endswith("30"):
                    assert value["turned"] == {"mean": value["mean"], "frames": 251}
                else:
                    assert value["turned"] == {"mean": None, "frames": 0}
    for side in ("right", "left"):
        # the same definition for both: 'heading' leaves her 30 degree turn out of the forearms (bent forward, about
        # level: 28 degrees); 'chest' measures the turned dancer as the one who faces the camera (1.2 degrees)
        assert errors["A30"][side]["forearm"]["mean"] < errors["R30"][side]["forearm"]["mean"]
        assert errors["R30"][side]["forearm"]["mean"] > 20.0
        for segment in retarget_dance.ARM_SEGMENTS:
            for value in ("mean", "worst_second"):
                turned, front = errors["A30"][side][segment][value], errors["A0"][side][segment][value]
                assert turned == pytest.approx(front, abs=0.1), (side, segment, value)


@pytest.mark.slow
def test_shaping_leaves_a_motion_within_its_target_as_the_ik_wrote_it(retarget):
    shaped, unshaped = retarget("D"), retarget("D_unshaped")
    block = shaped.metadata["torque_shaping"]
    assert block["enabled"] and block["status"] == "held" and block["stop_reason"] == "within_target"
    assert block["iterations"] == 0 and block["frames_changed"] == 0 and block["worst_ratio"]["one_step"][0] <= 0.85
    assert unshaped.metadata["torque_shaping"] == {"enabled": False}
    # bit for bit the IK's motion and its figures: only the switch and its block differ
    switches = {"args.torque_shaping", "args.strict", "torque_shaping"}
    assert differences(unshaped.arrays, shaped.arrays, ignore=golden_retarget.VOLATILE_METADATA | switches) == []
    assert shaped.exit_code == 0 and "warning [torque_shaping]" not in shaped.output


@pytest.mark.slow
def test_figures_after_shaping_are_those_of_the_motion_written(retarget, monkeypatch, tmp_path):
    # a stage that moves the right arm (right_arm_0 forward, right_arm_1 toward the torso) on every frame: the per-frame
    # figures in the metadata must be measured again on what is written, not kept from the IK (D: the same run, its
    # shaping a no-op)
    ik = retarget("D")  # before the stage is replaced
    shape_torques = retarget_dance.shape_torques
    offset = np.zeros(len(JOINT_NAMES))
    offset[JOINT_NAMES.index("right_arm_0")] = -0.3
    offset[JOINT_NAMES.index("right_arm_1")] = 0.05

    def moving_stage(joint_pos, *args, **kwargs):
        shaped, report = shape_torques(joint_pos, *args, **kwargs)
        return shaped + offset, report

    monkeypatch.setattr(retarget_dance, "shape_torques", moving_stage)
    options, argv = SYNTHETIC_RUNS["D"]
    keypoints = dancer_keypoints(tmp_path / "keypoints.npz", **options)
    moved = run_retarget(["--keypoints", str(keypoints), *argv], tmp_path / "motion.npz")
    assert np.array_equal(moved.arrays["joint_pos_f64"], ik.arrays["joint_pos_f64"] + offset)
    metadata, ik_metadata = moved.metadata, ik.metadata
    # the clearance of the written positions, measured here on the retargeter's model and capsules
    model = retarget_dance.reduced_model(DEFAULT_URDF)[1]
    geometry, pairs = build_collision_model(model, DEFAULT_URDF)
    clearance = torque_shaping._Clearance(model, geometry)
    distances = np.array([clearance.distances(frame) for frame in moved.arrays["joint_pos_f64"]])
    frame, pair = np.unravel_index(distances.argmin(), distances.shape)
    assert metadata["min_link_distance_m"] == round(float(distances.min()), 4) != ik_metadata["min_link_distance_m"]
    assert metadata["closest_link_pair"] == pairs[pair]
    assert metadata["min_link_distance_at_s"] == round(frame / 100.0, 2)
    # the center of mass: the retargeter's (base link only) sits a fixed distance behind the support check's (the
    # whole robot, from the written motion), whatever the arms do
    gap = {
        name: run.metadata["com_x_m"]["mean"] - run.metadata["feasibility"]["support"]["com_x_m"]["mean"]
        for name, run in (("moved", moved), ("ik", ik))
    }
    assert abs(metadata["com_x_m"]["mean"] - ik_metadata["com_x_m"]["mean"]) > 0.002
    assert abs(gap["moved"] - gap["ik"]) < 5e-4
    # the right arm's errors against its targets changed, the left arm's did not
    for key in ("arm_target_error_m", "arm_direction_error_deg"):
        assert metadata[key]["right"] != ik_metadata[key]["right"], key
        assert metadata[key]["left"] == ik_metadata[key]["left"], key
    assert metadata["wrist_target_error_m"] != ik_metadata["wrist_target_error_m"]
