# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The torque shaping stage after the retargeter's IK (``tools/dance/torque_shaping.py``).

The unit tests run the stage on short synthetic motions around the dance stance. The end-to-end run on the 63-75 clip
takes about 20 s and is marked ``slow`` (not in the default selection):

.. code-block:: bash

    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider -m slow tests/test_torque_shaping.py
"""

import json
import sys
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "tests"))
sys.path.insert(0, str(PROJECT_ROOT / "tools" / "dance"))

import golden_retarget  # noqa: E402
import motion_io  # noqa: E402
import retarget_dance  # noqa: E402
import torque_shaping  # noqa: E402
from collision_model import build_collision_model  # noqa: E402
from motion_io import DANCE_STANCE, DEFAULT_URDF, JOINT_NAMES, TORQUE_ESTIMATORS  # noqa: E402
from torque_shaping import SHAPED_JOINTS, ShapingSettings, shape_torques  # noqa: E402

FPS = 100.0
ACCELERATION_LIMIT = np.array([20.0 if name.startswith("torso") else 80.0 for name in JOINT_NAMES])
"""The retargeter's default --acceleration per joint [rad/s^2] (torso 20, arms and head 80)."""

SHAPED = [JOINT_NAMES.index(name) for name in SHAPED_JOINTS]
TORSO = [JOINT_NAMES.index(f"torso_{i}") for i in range(6)]
ARMS = [JOINT_NAMES.index(f"{side}_arm_{i}") for side in ("right", "left") for i in range(7)]
HEAD = [JOINT_NAMES.index("head_0"), JOINT_NAMES.index("head_1")]

TORQUE_LIMIT_DIR = PROJECT_ROOT / "logs" / "dance_videos" / "upload_63-77" / "torque_limit"


def _stance(frames: int) -> np.ndarray:
    return np.tile([DANCE_STANCE.get(name, 0.0) for name in JOINT_NAMES], (frames, 1))


def _limits(margin: float = 0.05) -> dict[str, np.ndarray]:
    """The IK's limits with --limit-margin ``margin`` and the URDF speeds (keyword arguments of shape_torques)."""
    lower, upper, velocity = motion_io.joint_limits(motion_io.load_model())
    return {
        "lower": lower + margin,
        "upper": upper - margin,
        "velocity_limit": velocity,
        "acceleration_limit": ACCELERATION_LIMIT,
    }


def _ratios(joint_pos: np.ndarray, base_pose: np.ndarray, urdf: Path = DEFAULT_URDF) -> dict[str, np.ndarray]:
    """The motion check's larger of gear and drive ratio (T, 22) per acceleration estimate."""
    return {
        name: np.maximum(*motion_io.torque_ratios(FPS, joint_pos, base_pose, urdf, name)) for name in TORQUE_ESTIMATORS
    }


def _worst(joint_pos: np.ndarray, base_pose: np.ndarray, urdf: Path = DEFAULT_URDF) -> np.ndarray:
    """Peak ratio (22,) of every joint over both estimates."""
    return np.max([ratio.max(axis=0) for ratio in _ratios(joint_pos, base_pose, urdf).values()], axis=0)


def _right_shoulder_swing(frames: int = 80, roll: float = 0.0) -> np.ndarray:
    """The stance with right_arm_0 swinging 0.1 rad at 25 rad/s (62.5 rad/s^2, 2.5 rad/s: within the IK's limits),
    1.06 of its drive's current-limit torque; ``roll`` turns right_arm_1 toward the torso."""
    t = np.arange(frames) / FPS
    joint_pos = _stance(frames)
    joint_pos[:, JOINT_NAMES.index("right_arm_0")] += 0.1 * np.sin(25.0 * t)
    joint_pos[:, JOINT_NAMES.index("right_arm_1")] += roll
    return joint_pos


def _weakened_urdf(tmp_path: Path, joint: str, effort: float) -> Path:
    """A copy of the Model M URDF whose ``joint`` has the gear rating (effort) ``effort`` [N*m]."""
    tree = ElementTree.parse(DEFAULT_URDF)
    tree.getroot().find(f"joint[@name='{joint}']/limit").set("effort", f"{effort:.6f}")
    path = tmp_path / f"weak_{joint}.urdf"
    tree.write(path)
    return path


@pytest.mark.unit
def test_band_operators_are_motion_ios_stencils():
    rng = np.random.default_rng(0)
    frames = 23
    joint_pos = rng.normal(size=(frames, 3))
    half = torque_shaping.STENCIL_HALF_WIDTH
    for function in (
        lambda q: motion_io.joint_derivatives(q, FPS)[0],
        lambda q: motion_io.joint_derivatives(q, FPS)[1],
        lambda q: motion_io.one_step_accelerations(q, FPS),
    ):
        band = torque_shaping._band(function, frames)
        rebuilt = np.zeros_like(joint_pos)
        for offset in range(-half, half + 1):
            source = np.clip(np.arange(frames) + offset, 0, frames - 1)
            rebuilt += band[offset + half][:, None] * joint_pos[source]
        np.testing.assert_allclose(rebuilt, function(joint_pos), rtol=0.0, atol=1e-9)


@pytest.mark.unit
def test_shaping_torques_are_the_motion_checks():
    joint_pos = _right_shoulder_swing(40)
    t = np.arange(40) / FPS
    base_pose = np.stack([0.2 * t**2, np.zeros_like(t), 0.3 * t], axis=1)
    settings = ShapingSettings()
    shaper = torque_shaping._Shaper(
        joint_pos, base_pose, FPS, **_limits(), clearance=None, min_distance=0.04, settings=settings, urdf=DEFAULT_URDF
    )
    estimates = shaper.evaluate(joint_pos)
    for name, ratio in _ratios(joint_pos, base_pose).items():
        np.testing.assert_allclose(estimates[name].ratio, ratio, rtol=0.0, atol=1e-12, err_msg=name)


@pytest.mark.unit
def test_shaping_rows_match_finite_differences():
    # torso and arms moving at 0.25 rad/s or more (the Coulomb friction's tanh is steep around rest), on a base that
    # accelerates and turns: the rows predict the motion check's torques for a 1e-4 rad change of every shaped joint
    rng = np.random.default_rng(1)
    frames = 40
    t = np.arange(frames) / FPS
    joint_pos = _stance(frames)
    signs = rng.choice([-1.0, 1.0], size=len(SHAPED))
    phases = rng.uniform(0.0, 2.0 * np.pi, size=len(SHAPED))
    joint_pos[:, SHAPED] += signs * (0.5 * t[:, None] + 0.02 * np.sin(4.0 * np.pi * t[:, None] + phases))
    base_pose = np.stack([0.2 * t**2, 0.05 * t, 0.3 * t], axis=1)
    # every (frame, joint) pair gets its rows
    settings = ShapingSettings(activation=10.0)
    shaper = torque_shaping._Shaper(
        joint_pos, base_pose, FPS, **_limits(), clearance=None, min_distance=0.04, settings=settings, urdf=DEFAULT_URDF
    )
    estimates = shaper.evaluate(joint_pos)
    rows, _, _ = shaper.torque_rows(joint_pos, estimates)
    # a different change on every frame: its steps reach the stencils' every weight, the end rules included
    change = np.zeros_like(joint_pos)
    change[:, SHAPED] = rng.normal(scale=1e-4, size=(frames, len(SHAPED)))
    predicted = (rows @ change[:, SHAPED].reshape(-1)).reshape(len(TORQUE_ESTIMATORS), 2, frames, len(JOINT_NAMES))
    forward, backward = shaper.evaluate(joint_pos + change), shaper.evaluate(joint_pos - change)
    ratings = (shaper.gear_rating, shaper.drive_rating)
    for e, name in enumerate(TORQUE_ESTIMATORS):
        for k, kind in enumerate(("link", "drive")):
            # the central difference leaves out the second order, which such rough steps make 2e-3 N*m (1.6e-2 on
            # the torso) and which halves twice with each halving of the change
            actual = 0.5 * (getattr(forward[name], kind) - getattr(backward[name], kind))
            expected = predicted[e, k] * ratings[k]
            assert np.abs(actual).max() > 1.0, (name, kind)  # the change is large enough to test the rows
            excess = np.abs(expected - actual) - (0.02 * np.abs(actual) + 1e-3)
            assert excess.max() <= 0.0, (name, kind, JOINT_NAMES[int(np.argmax(excess.max(axis=0)))])
            # and one-sided, as the stage takes a step: first order
            one_sided = getattr(forward[name], kind) - getattr(estimates[name], kind)
            assert np.abs(expected - one_sided).max() <= 0.02 * np.abs(one_sided).max(), (name, kind)


@pytest.mark.unit
def test_clearance_rows_match_finite_differences():
    model = motion_io.load_model()
    geometry, _ = build_collision_model(model, DEFAULT_URDF)
    clearance = torque_shaping._Clearance(model, geometry)
    frame_pos = _right_shoulder_swing(1, roll=0.11)[0]
    distances, gradients = clearance.rows(frame_pos, 0.05)
    assert len(distances) > 0
    close = np.flatnonzero(clearance.distances(frame_pos) < 0.05)
    change = np.zeros(len(JOINT_NAMES))
    change[SHAPED] = np.random.default_rng(2).normal(scale=1e-5, size=len(SHAPED))
    actual = clearance.distances(frame_pos + change)[close] - distances
    expected = gradients @ change[SHAPED]
    np.testing.assert_allclose(expected, actual, rtol=0.02, atol=1e-9)


@pytest.mark.unit
def test_shaping_enforces_the_bound_and_keeps_the_limits():
    joint_pos, base_pose = _right_shoulder_swing(), np.zeros((80, 3))
    limits = _limits()
    assert _worst(joint_pos, base_pose).max() > 1.0
    shaped, report = shape_torques(joint_pos, base_pose, FPS, **limits)
    assert report["status"] == "held" and report["stop_reason"] == "within_target" and report["iterations"] >= 1
    for name, ratio in _ratios(shaped, base_pose).items():
        assert ratio.max() <= 0.85, name
        assert report["worst_ratio"][name][report["returned_iteration"]] == round(float(ratio.max()), 4)
    # the IK's one-step speeds and accelerations, and its shrunk ranges
    assert (np.abs(np.diff(shaped, axis=0)) * FPS <= limits["velocity_limit"]).all()
    assert (np.abs(np.diff(shaped, 2, axis=0)) * FPS**2 <= limits["acceleration_limit"]).all()
    assert ((shaped >= limits["lower"]) & (shaped <= limits["upper"])).all()
    # the first and the last frame, and the head, are the input's
    assert np.array_equal(shaped[[0, -1]], joint_pos[[0, -1]])
    assert np.array_equal(shaped[:, HEAD], joint_pos[:, HEAD])
    change = np.degrees(np.abs(shaped - joint_pos))
    assert 0.0 < change.max() < 3.0
    assert report["max_change_deg"]["right_arm_0"] == round(float(change[:, JOINT_NAMES.index("right_arm_0")].max()), 3)
    assert report["frames_changed"] == int((np.abs(shaped - joint_pos).max(axis=1) > 1e-6).sum())
    assert report["osqp_version"] and report["settings"]["margin"] == 0.15


@pytest.mark.unit
def test_shaping_bounds_torso_reaction_with_the_arms(tmp_path):
    # both forearms swing about the upper arms together (arm_2), smoothly in and out: torso_5 takes their reaction.
    # Its gear rating set to that peak puts torso_5 at 1.0 while every arm joint stays near 0.6
    frames = 80
    t = np.arange(frames) / FPS
    joint_pos, base_pose = _stance(frames), np.zeros((frames, 3))
    for side in ("right", "left"):
        joint_pos[:, JOINT_NAMES.index(f"{side}_arm_2")] += 0.15 * np.sin(20.0 * t) * np.sin(np.pi * t / t[-1]) ** 2
    torso_5 = JOINT_NAMES.index("torso_5")
    model = motion_io.load_floating_model()
    peak = max(
        np.abs(
            motion_io.link_torques(model, FPS, joint_pos, base_pose, joint_acceleration=acceleration)[:, torso_5]
        ).max()
        for acceleration in (None, motion_io.one_step_accelerations(joint_pos, FPS))
    )
    urdf = _weakened_urdf(tmp_path, "torso_5", peak)
    before = _worst(joint_pos, base_pose, urdf)
    assert before[torso_5] > 0.99 and before[ARMS].max() < 0.85
    shaped, report = shape_torques(joint_pos, base_pose, FPS, **_limits(), urdf=urdf)
    after = _worst(shaped, base_pose, urdf)
    assert report["status"] == "held" and after.max() <= 0.85
    # the rows of torso_5 carry the arms' columns: the arms give way, the torso keeps its motion. Without the arms'
    # columns the torso alone moved 0.025 degrees (review of 2026-12-01); with them 0.0045, the arms 0.021
    torso_change = np.degrees(np.abs(shaped - joint_pos)[:, TORSO]).max()
    arm_change = np.degrees(np.abs(shaped - joint_pos)[:, ARMS]).max()
    assert torso_change < 0.01 and arm_change > 2.0 * torso_change


@pytest.mark.unit
def test_shaping_is_a_no_op_within_limits():
    frames = 60
    t = np.arange(frames) / FPS
    joint_pos, base_pose = _stance(frames), np.zeros((frames, 3))
    joint_pos[:, ARMS] += 0.05 * np.sin(2.0 * np.pi * t)[:, None]
    assert _worst(joint_pos, base_pose).max() < 0.85
    shaped, report = shape_torques(joint_pos, base_pose, FPS, **_limits())
    assert np.array_equal(shaped, joint_pos) and shaped is not joint_pos
    assert report["status"] == "held" and report["iterations"] == 0 and report["frames_changed"] == 0
    assert report["returned_iteration"] == 0 and report["programs"] == []
    assert set(report["max_change_deg"].values()) == {0.0}


def _unreachable_stance(tmp_path: Path, frames: int = 30) -> tuple[np.ndarray, np.ndarray, Path]:
    """The stance, whose gravity alone puts torso_1 at 150 N*m, 0.75 of a gear rating of 200 N*m (URDF copy): over the
    target 0.6 of margin 0.4 in the first and the last frame, which the stage keeps as they are. Its programs are badly
    scaled (rows that cannot be met): one takes about a second on 30 frames."""
    return _stance(frames), np.zeros((frames, 3)), _weakened_urdf(tmp_path, "torso_1", 200.0)


@pytest.mark.unit
def test_shaping_reports_not_held_instead_of_raising(tmp_path):
    joint_pos, base_pose, urdf = _unreachable_stance(tmp_path)
    before = _worst(joint_pos, base_pose, urdf)
    settings = ShapingSettings(margin=0.4, max_iterations=1)
    shaped, report = shape_torques(joint_pos, base_pose, FPS, **_limits(), settings=settings, urdf=urdf)
    assert report["status"] == "not_held" and report["stop_reason"] == "iteration_limit"
    assert report["iterations"] == 1 and report["slack_used"] > 0.05
    # never worse than the input, its ends untouched
    assert _worst(shaped, base_pose, urdf).max() <= before.max()
    assert np.array_equal(shaped[[0, -1]], joint_pos[[0, -1]])
    # the retargeter records it and warns (exit status 1 with --strict only)
    warnings = retarget_dance.retarget_warnings({"torque_shaping": {"enabled": True, **report}}, 0.04)
    assert len(warnings) == 1 and warnings[0].startswith("warning [torque_shaping]: ")


def _assert_stalled(report: dict, settings: ShapingSettings) -> None:
    """``report`` ends ``stalled``: its last :attr:`ShapingSettings.stall_programs` programs lowered the peak by less
    than :attr:`ShapingSettings.stall_improvement`, the ones before by more."""
    assert report["status"] == "not_held" and report["stop_reason"] == "stalled"
    assert report["iterations"] < settings.max_iterations
    # the peak of the motion taken after each program (index 0 the input)
    peaks, peak = [], np.inf
    for i in range(report["iterations"] + 1):
        candidate = [values[i] for values in report["worst_ratio"].values()]
        if i == 0 or report["programs"][i - 1]["accepted"]:
            peak = max(candidate)
        peaks.append(peak)
    window = settings.stall_programs
    assert peaks[-1 - window] - peaks[-1] < settings.stall_improvement
    assert all(peaks[i - window] - peaks[i] >= settings.stall_improvement for i in range(window, len(peaks) - 1))


@pytest.mark.unit
def test_shaping_short_of_a_target_it_cannot_reach_stops_when_the_peak_stops_falling(tmp_path):
    # not after max_iterations (11 programs and 77 s on 30 frames before the stall rule, review of 2026-12-01)
    joint_pos, base_pose, urdf = _unreachable_stance(tmp_path, frames=12)
    settings = ShapingSettings(margin=0.4, stall_programs=2)
    events = []
    _, report = shape_torques(
        joint_pos, base_pose, FPS, **_limits(), settings=settings, urdf=urdf, progress=events.append
    )
    _assert_stalled(report, settings)
    # one progress event before the first program and one after each
    assert [event["iteration"] for event in events] == list(range(report["iterations"] + 1))
    assert events[-1]["accepted"] == report["programs"][-1]["accepted"]


@pytest.mark.slow
def test_shaping_with_its_defaults_gives_up_on_a_target_it_cannot_reach(tmp_path):
    # 6 programs in 18 s on this machine (2026-12-01), where 11 programs took 77 s before the stall rule
    joint_pos, base_pose, urdf = _unreachable_stance(tmp_path)
    settings = ShapingSettings(margin=0.4)
    shaped, report = shape_torques(joint_pos, base_pose, FPS, **_limits(), settings=settings, urdf=urdf)
    _assert_stalled(report, settings)
    assert report["runtime_s"] < 60.0
    assert _worst(shaped, base_pose, urdf).max() <= _worst(joint_pos, base_pose, urdf).max()


@pytest.mark.unit
def test_shaping_takes_only_programs_that_lower_the_peak_within_the_limits(tmp_path):
    # the same stance on 12 frames: its second program swings the torso to 1.8 of the rating at frames that had no rows.
    # A rejected program is solved again from the motion before it with half the trust region and rows for the pairs
    # it pushed up; the motion returned is the last one taken
    joint_pos, base_pose, urdf = _unreachable_stance(tmp_path, frames=12)
    settings = ShapingSettings(margin=0.4, max_iterations=3)
    shaped, report = shape_torques(joint_pos, base_pose, FPS, **_limits(), settings=settings, urdf=urdf)
    programs, worst = report["programs"], report["worst_ratio"]
    accepted = [program["accepted"] for program in programs]
    assert False in accepted and accepted[-1]  # the case this test is about: a rejection, then a program taken
    peak, trust_region = max(values[0] for values in worst.values()), settings.trust_region
    for i, program in enumerate(programs, start=1):
        assert program["trust_region"] == trust_region
        candidate = max(values[i] for values in worst.values())
        # the report's ratios are rounded to 1e-4: a lower peak may round to the same
        if program["accepted"]:
            assert report["limits_held"][i] and candidate <= peak
            peak, trust_region = candidate, min(settings.trust_region, 2.0 * trust_region)
        else:
            assert not report["limits_held"][i] or candidate >= peak
            trust_region *= 0.5
            # the retry has rows for the pairs the rejected motion pushed up, besides the ones it had
            assert programs[i]["torque_rows"] > program["torque_rows"]
    assert report["returned_iteration"] == max(i for i, taken in enumerate(accepted, start=1) if taken)
    assert round(float(_worst(shaped, base_pose, urdf).max()), 4) == peak


@pytest.mark.unit
def test_shaping_ends_within_its_time_budget(tmp_path):
    # a program of this motion takes about a second (20000 solver iterations); the budget ends it, the solver's time
    # limit inside the program. The 63-75 clip at margin 0.5 took one program of more than 120 s (2026-12-01)
    joint_pos, base_pose, urdf = _unreachable_stance(tmp_path)
    settings = ShapingSettings(margin=0.4, max_seconds=0.05)
    shaped, report = shape_torques(joint_pos, base_pose, FPS, **_limits(), settings=settings, urdf=urdf)
    assert report["status"] == "not_held" and report["stop_reason"] == "time_limit"
    # the budget, the exact check of the last program's motion and the report
    assert report["runtime_s"] < settings.max_seconds + 1.0
    assert _worst(shaped, base_pose, urdf).max() <= _worst(joint_pos, base_pose, urdf).max()


@pytest.mark.unit
def test_shaping_settings_refuse_a_margin_the_rows_cannot_hold():
    # from 1 - pad on the rows' lower ends lie above their upper ends, which OSQP refuses after the whole IK
    for margin in (0.99, 0.995, -0.01):
        with pytest.raises(ValueError, match="margin must be in"):
            ShapingSettings(margin=margin)
    assert ShapingSettings(margin=0.98).bound == pytest.approx(0.01)
    with pytest.raises(ValueError, match="max_seconds"):
        ShapingSettings(max_seconds=0.0)
    assert ShapingSettings(max_seconds=None).max_seconds is None


@pytest.mark.unit
def test_shaping_keeps_clearance(tmp_path):
    # right_arm_1 turns the upper arm 0.123 rad toward the torso in 0.12 s (47 rad/s^2) and stops 4.06 cm from it
    # (link_right_arm_2 to link_torso_5). With its gear rating at half the stop's peak torque, the cheapest softer stop
    # overshoots toward the torso: without clearance rows the arm came to 3.98 cm, below the 4.05 cm a pair may
    # approach (min_distance plus the pad)
    frames = 80
    t = np.arange(frames) / FPS
    joint_pos, base_pose = _stance(frames), np.zeros((frames, 3))
    right_arm_1 = JOINT_NAMES.index("right_arm_1")
    phase = np.clip((t - 0.15) / 0.12, 0.0, 1.0)
    joint_pos[:, right_arm_1] += 0.123 * (10 * phase**3 - 15 * phase**4 + 6 * phase**5)
    peak = max(
        np.abs(
            motion_io.link_torques(
                motion_io.load_floating_model(), FPS, joint_pos, base_pose, joint_acceleration=acceleration
            )[:, right_arm_1]
        ).max()
        for acceleration in (None, motion_io.one_step_accelerations(joint_pos, FPS))
    )
    urdf = _weakened_urdf(tmp_path, "right_arm_1", 0.5 * peak)
    model = motion_io.load_model()
    geometry, _ = build_collision_model(model, DEFAULT_URDF)
    clearance = torque_shaping._Clearance(model, geometry)
    floor = min(clearance.minimum(joint_pos).min(), 0.04 + ShapingSettings().clearance_pad) - 1e-4
    assert 0.0405 < clearance.minimum(joint_pos).min() < 0.041
    unguarded, report = shape_torques(joint_pos, base_pose, FPS, **_limits(), urdf=urdf)
    assert report["status"] == "held" and clearance.minimum(unguarded).min() < floor
    shaped, report = shape_torques(
        joint_pos, base_pose, FPS, **_limits(), model=model, collision_model=geometry, min_distance=0.04, urdf=urdf
    )
    assert report["status"] == "held" and report["programs"][0]["clearance_rows"] > 0
    assert clearance.minimum(shaped).min() >= floor
    assert _worst(shaped, base_pose, urdf).max() <= 0.85


@pytest.mark.unit
def test_shaping_is_deterministic():
    joint_pos, base_pose = _right_shoulder_swing(), np.zeros((80, 3))
    first, report = shape_torques(joint_pos, base_pose, FPS, **_limits())
    again, report_again = shape_torques(joint_pos, base_pose, FPS, **_limits())
    assert np.array_equal(first, again)
    # everything but the clock
    for block in (report, report_again):
        del block["runtime_s"]
        for program in block["programs"]:
            del program["qp_seconds"]
    assert report == report_again


@pytest.mark.unit
def test_torso_moves_last_and_wrists_first():
    weights = dict(zip(SHAPED_JOINTS, ShapingSettings().joint_weights(), strict=True))
    # every joint but the head, in the motion's order
    assert list(weights) == [name for name in JOINT_NAMES if not name.startswith("head")]
    assert {weights[f"torso_{i}"] for i in range(6)} == {10.0}
    assert {weights[f"{side}_arm_{i}"] for side in ("right", "left") for i in range(4)} == {1.0}
    assert {weights[f"{side}_arm_{i}"] for side in ("right", "left") for i in range(4, 7)} == {0.3}
    settings = ShapingSettings(margin=0.3)
    assert settings.target == pytest.approx(0.7) and settings.bound == pytest.approx(0.69)


@pytest.mark.slow
def test_crisp_v6_arguments_are_shaped_to_the_margin(tmp_path):
    # the decision's pass criteria (fix_design.json torque.judge) on the 63-75 clip with the crisp_v6 arguments and the
    # legacy range margin and arm frame, against the same run without shaping (golden G2, the IK's motion bit for bit)
    missing = golden_retarget.missing_inputs(golden_retarget.GOLDEN_DIR, ["G2"])
    if missing:
        pytest.skip(f"golden inputs missing: {', '.join(missing)}")
    argv = [
        "--keypoints",
        str(golden_retarget.CLIP_63_75),
        *golden_retarget.CRISP_V6_ARGUMENTS,
        "--range-margin-fraction",
        "0",
        "--arm-frame",
        "heading",
        # crisp_v6's and G2's arm_3 limit; the default keeps to the 60 it is commanded since 2026-12-09
        "--joint-acceleration",
        ".*_arm_3=80",
    ]
    run = golden_retarget.run_retarget(argv, tmp_path / "shaped.npz")
    with np.load(golden_retarget.GOLDEN_DIR / "G2.npz", allow_pickle=False) as data:
        unshaped, unshaped_metadata = data["joint_pos_f64"], json.loads(str(data["metadata"]))
        unshaped_file = data["dof_positions"]
    shaped, base_pose = run.arrays["joint_pos_f64"], run.arrays["base_pose_f64"]
    block, feasibility = run.metadata["torque_shaping"], run.metadata["feasibility"]
    assert run.exit_code == 0 and len(shaped) == 1311
    assert block["status"] == "held" and block["runtime_s"] <= 30.0
    # both estimates, gear and drive, every joint
    for name in TORQUE_ESTIMATORS:
        gear, drive = motion_io.torque_ratios(FPS, shaped, base_pose, estimator=name)
        assert gear.max() <= 0.85 and drive.max() <= 0.85, name
    assert feasibility["torque"]["within_margin"] and feasibility["limit_violations"] == []
    # the dance kept: torso, arms
    change = np.degrees(np.abs(shaped - unshaped))
    assert change[:, TORSO].max() <= 0.10
    assert change[:, ARMS].max() <= 1.0 and np.sqrt((change[:, ARMS] ** 2).mean()) <= 0.05
    # the IK's guarantees: clearance, one-step speeds and accelerations, balance
    assert run.metadata["min_link_distance_m"] >= min(unshaped_metadata["min_link_distance_m"], 0.039)
    _, model = retarget_dance.reduced_model(DEFAULT_URDF)
    velocity = motion_io.joint_limits(model)[2].copy()
    velocity[TORSO] *= 0.85
    velocity[HEAD] = 1.0
    assert (np.abs(np.diff(shaped, axis=0)) * FPS <= velocity * (1.0 + 1e-4)).all()
    assert (np.abs(np.diff(shaped, 2, axis=0)) * FPS**2 <= ACCELERATION_LIMIT * (1.0 + 1e-4)).all()
    support, unshaped_support = feasibility["support"], unshaped_metadata["feasibility"]["support"]
    assert abs(support["min_support_margin_cm"] - unshaped_support["min_support_margin_cm"]) <= 0.1
    assert support["within_tolerance"]
    # the per-frame figures are the shaped motion's: its clearance measured here on the retargeter's capsules (the
    # rounded figures of this clip do not move; test_retarget_dance moves the arms to tell them from the IK's)
    geometry, pairs = build_collision_model(model, DEFAULT_URDF)
    clearance = torque_shaping._Clearance(model, geometry)
    distances = np.array([clearance.distances(frame) for frame in shaped])
    frame, pair = np.unravel_index(distances.argmin(), distances.shape)
    assert run.metadata["min_link_distance_m"] == round(float(distances.min()), 4)
    assert run.metadata["closest_link_pair"] == pairs[pair]
    assert run.metadata["min_link_distance_at_s"] == round(frame / FPS, 2)
    # the unshaped run is the motion of the 2026-11-28 study (torque_limit/off.npz), bit for bit
    if (TORQUE_LIMIT_DIR / "off.npz").is_file():
        with np.load(TORQUE_LIMIT_DIR / "off.npz", allow_pickle=False) as data:
            assert np.array_equal(data["dof_positions"], unshaped_file)
