# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The base path stage that keeps the ZMP margin (``tools/dance/support_shaping.py``).

The unit tests run the stage on two-second synthetic motions around the dance stance. Reproducing the stored
``upload_63-77_crisp_v8_heading.npz`` from ``upload_63-77_crisp_v7_heading.npz`` takes about 10 s and is marked ``slow``
(not in the default selection):

.. code-block:: bash

    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider -m slow tests/test_support_shaping.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "tools" / "dance"))

import motion_io  # noqa: E402
import retarget_dance  # noqa: E402
import support_shaping  # noqa: E402
from motion_io import (  # noqa: E402
    COMMAND_BASE_ACCELERATION,
    DANCE_STANCE,
    JOINT_NAMES,
    MECANUM_LX_LY,
    MECANUM_RADIUS,
    REFERENCE_BASE_VELOCITY,
    SUPPORT_POLYGON,
    WHEEL_SPEED_LIMIT,
)
from support_shaping import PINNED_FRAMES, SupportShapingSettings, shape_base  # noqa: E402

FPS = 100.0
FRAMES = 200
MOTION_DIR = PROJECT_ROOT / "src" / "rby1_lab" / "assets" / "data" / "motions"

PINNED_TOLERANCE = 1e-9
"""Displacement the solver may leave on a frame the program pins [m]."""

LIMIT_TOLERANCE = 1e-3
"""What the solver's tolerance may leave over a speed [m/s] or acceleration [m/s^2] limit."""


def _stance(frames: int = FRAMES) -> np.ndarray:
    return np.tile([DANCE_STANCE.get(name, 0.0) for name in JOINT_NAMES], (frames, 1))


def _envelope(frames: int = FRAMES) -> np.ndarray:
    """0 -> 1 -> 0 with no speed at either end: the motion starts and ends at rest."""
    return np.sin(np.pi * np.arange(frames) / (frames - 1)) ** 2


def _base_shake(yaw: float | np.ndarray = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """The stance on a base that shakes 5 cm at 8 rad/s along its own x axis (3.4 m/s^2): the ZMP comes within 2.6 cm
    of the support's edge. ``yaw`` turns the base (a constant or one value per frame) [rad]."""
    t = np.arange(FRAMES) / FPS
    step = np.gradient(0.05 * _envelope() * np.sin(8.0 * t))
    base_pose = np.zeros((FRAMES, 3))
    base_pose[:, 2] = yaw
    base_pose[:, 0], base_pose[:, 1] = (
        np.cumsum(step * np.cos(base_pose[:, 2])),
        np.cumsum(step * np.sin(base_pose[:, 2])),
    )
    return _stance(), base_pose


def _torso_swing() -> tuple[np.ndarray, np.ndarray]:
    """The stance with torso_1 swinging 0.1 rad at 8 rad/s on a base at rest: the ZMP leaves the support by 2.6 cm."""
    joint_pos = _stance()
    joint_pos[:, JOINT_NAMES.index("torso_1")] += 0.1 * _envelope() * np.sin(8.0 * np.arange(FRAMES) / FPS)
    return joint_pos, np.zeros((FRAMES, 3))


def _margin(joint_pos: np.ndarray, base_pose: np.ndarray) -> float:
    """The motion check's ZMP margin [m]: the smallest edge distance of the 48 ms windows (negative: outside)."""
    zmp = motion_io.support_zmp(motion_io.load_floating_model(), FPS, joint_pos, base_pose)
    return float(motion_io.support_edge_distances(zmp, SUPPORT_POLYGON).min())


def _body_frame(base_pose: np.ndarray, world: np.ndarray) -> np.ndarray:
    cos, sin = np.cos(base_pose[:, 2]), np.sin(base_pose[:, 2])
    return np.stack([cos * world[:, 0] + sin * world[:, 1], -sin * world[:, 0] + cos * world[:, 1]], axis=1)


def _assert_within_base_limits(shaped: np.ndarray, original: np.ndarray, settings: SupportShapingSettings) -> None:
    """The limits the stage promises: the yaw kept, no displacement at the ends, the task's speed, acceleration and
    wheel-rim limits (or the original's own figure where that was already beyond one) and ``max_shift``."""
    dt = 1.0 / FPS
    assert np.array_equal(shaped[:, 2], original[:, 2])
    displacement = np.linalg.norm(shaped[:, :2] - original[:, :2], axis=1)
    held = max(int(round(settings.hold * FPS)), PINNED_FRAMES)
    # pinned by a constraint of the program: zero to the solver's tolerance, not bit for bit
    assert displacement[:PINNED_FRAMES].max() < PINNED_TOLERANCE and displacement[-held:].max() < PINNED_TOLERANCE
    assert displacement.max() <= settings.max_shift + 1e-9
    velocity, original_velocity = np.gradient(shaped, dt, axis=0), np.gradient(original, dt, axis=0)
    acceleration = _body_frame(original, np.gradient(velocity, dt, axis=0))
    original_acceleration = _body_frame(original, np.gradient(original_velocity, dt, axis=0))
    body_velocity = _body_frame(original, velocity)
    assert (np.abs(body_velocity) <= np.array(REFERENCE_BASE_VELOCITY[:2]) + LIMIT_TOLERANCE).all()
    allowed = np.maximum(np.array(COMMAND_BASE_ACCELERATION[:2]), np.abs(original_acceleration))
    assert (np.abs(acceleration) <= allowed + LIMIT_TOLERANCE).all()
    rim = np.abs(body_velocity).sum(axis=1) + MECANUM_LX_LY * np.abs(velocity[:, 2])
    assert (rim <= WHEEL_SPEED_LIMIT * MECANUM_RADIUS + LIMIT_TOLERANCE).all()


@pytest.mark.unit
def test_edge_normals_measure_the_distance_inside_the_polygon():
    normals = support_shaping.edge_normals(SUPPORT_POLYGON)
    points = np.array([[0.0, 0.0], [0.2, 0.1], [-0.3, 0.0], [0.243, 0.0]])
    # normal . p + offset per edge is motion_io's edge distance: the same sign convention (inside positive)
    expected = motion_io.support_edge_distances(points, SUPPORT_POLYGON)
    offsets = expected[0]  # the origin's distances are the offsets
    assert np.allclose(points @ normals.T + offsets, expected, atol=1e-12)
    assert np.allclose(np.linalg.norm(normals, axis=1), 1.0)


@pytest.mark.unit
def test_window_mean_averages_consecutive_frames():
    mean = support_shaping.window_mean(6, 3).toarray()
    assert mean.shape == (4, 6)
    assert np.allclose(mean @ np.arange(6.0), [1.0, 2.0, 3.0, 4.0])


@pytest.mark.unit
@pytest.mark.parametrize("motion", [_base_shake, _torso_swing], ids=["base_shake", "torso_swing"])
def test_shaping_reaches_the_margin_within_the_base_limits(motion):
    joint_pos, base_pose = motion()
    settings = SupportShapingSettings()
    before = _margin(joint_pos, base_pose)
    assert before < settings.margin - 0.02
    original_joints, original_base = joint_pos.copy(), base_pose.copy()

    shaped, report = shape_base(FPS, joint_pos, base_pose, settings)

    # the inputs are not written to, and only the base's x and y differ
    assert np.array_equal(joint_pos, original_joints) and np.array_equal(base_pose, original_base)
    after = _margin(joint_pos, shaped)
    assert report["reached"] and after >= settings.margin - support_shaping.MARGIN_TOLERANCE
    # the least displacement: the margin asked for, not more than the solver's pad over it
    assert after <= settings.margin + 0.002
    assert report["min_margin_cm"] == pytest.approx(100 * after, abs=0.006)
    assert report["iterations"][0] == {"iteration": 0, "min_margin_cm": round(100 * before, 2)}
    assert 0.0 < report["max_displacement_cm"] <= 100 * settings.max_shift
    _assert_within_base_limits(shaped, base_pose, settings)


@pytest.mark.unit
def test_shaping_works_in_the_frame_of_a_turning_base():
    # the limits and the support polygon are the body's: a base that turns while it shakes must give the same margin
    t = np.arange(FRAMES) / FPS
    joint_pos, base_pose = _base_shake(yaw=0.7 + 0.3 * np.sin(2.0 * t))
    settings = SupportShapingSettings()
    assert _margin(joint_pos, base_pose) < settings.margin - 0.02
    shaped, report = shape_base(FPS, joint_pos, base_pose, settings)
    assert report["reached"] and _margin(joint_pos, shaped) >= settings.margin - support_shaping.MARGIN_TOLERANCE
    _assert_within_base_limits(shaped, base_pose, settings)


@pytest.mark.unit
def test_a_motion_with_the_margin_is_returned_as_it_is():
    joint_pos, base_pose = _stance(), np.zeros((FRAMES, 3))
    base_pose[:, 0] = 0.3 * _envelope()  # a slow step forward and back: 13 cm of margin left
    shaped, report = shape_base(FPS, joint_pos, base_pose)
    assert np.array_equal(shaped, base_pose)
    assert report["reached"] and len(report["iterations"]) == 1
    assert report["max_displacement_cm"] == 0.0 and report["peak_added_acceleration_m_s2"] == 0.0
    assert support_shaping.shortfall_warning(report) == []


@pytest.mark.unit
def test_a_margin_the_limits_do_not_leave_is_reported_and_warned_of():
    joint_pos, base_pose = _torso_swing()
    # the swing is outside the support in both halves; with the last second held only the first can be helped
    settings = SupportShapingSettings(hold=1.0)
    shaped, report = shape_base(FPS, joint_pos, base_pose, settings)
    assert not report["reached"] and report["min_margin_cm"] < 0.0
    assert report["min_margin_cm"] == pytest.approx(100 * _margin(joint_pos, shaped), abs=0.006)
    # what the limits leave is written: the first half moved, within them
    assert report["max_displacement_cm"] > 1.0 and report["max_displacement_at_s"] < 1.0
    _assert_within_base_limits(shaped, base_pose, settings)
    lines = support_shaping.shortfall_warning(report)
    assert len(lines) == 1 and lines[0].startswith("warning [support_shaping]: ")
    assert f"is {report['min_margin_cm']} cm, not the 5 cm asked for" in lines[0]
    # the retargeter's warnings carry it (--strict counts them); a file without the stage warns of nothing
    assert retarget_dance.retarget_warnings({"support_shaping": {"enabled": True, **report}}, 0.04) == lines
    assert retarget_dance.retarget_warnings({"support_shaping": {"enabled": False}}, 0.04) == []
    assert retarget_dance.retarget_warnings({}, 0.04) == []


@pytest.mark.unit
def test_shaping_is_deterministic():
    joint_pos, base_pose = _base_shake()
    first, second = shape_base(FPS, joint_pos, base_pose), shape_base(FPS, joint_pos, base_pose)
    assert np.array_equal(first[0], second[0]) and first[1] == second[1]


@pytest.mark.unit
def test_a_shorter_return_time_keeps_the_base_closer_to_its_path():
    joint_pos, base_pose = _torso_swing()
    close = shape_base(FPS, joint_pos, base_pose, SupportShapingSettings(tau=0.3))[1]
    far = shape_base(FPS, joint_pos, base_pose, SupportShapingSettings(tau=1.2))[1]
    assert close["reached"] and far["reached"]
    assert close["max_displacement_cm"] < far["max_displacement_cm"]
    assert close["peak_added_acceleration_m_s2"] > far["peak_added_acceleration_m_s2"]


@pytest.mark.unit
def test_command_line_writes_the_shaped_motion_with_its_block_and_a_fresh_check(tmp_path, capsys):
    joint_pos, base_pose = _base_shake()
    source, output = tmp_path / "shake.npz", tmp_path / "out" / "shaken.npz"
    stored = motion_io.write_motion(source, FPS, joint_pos, base_pose, {"source": "test", "kept": [1, 2]})
    assert support_shaping.main([str(source), str(output), "--tau", "0.5"]) == 0
    # the stage sees the motion as the file holds it
    _, source_joints, source_base, _ = motion_io.read_motion(source)
    expected_base, report = shape_base(FPS, source_joints, source_base, SupportShapingSettings(tau=0.5))
    fps, shaped_joints, shaped_base, metadata = motion_io.read_motion(output)
    assert fps == FPS and np.array_equal(shaped_joints, source_joints)
    assert np.allclose(shaped_base, expected_base, atol=1e-6) and not np.allclose(shaped_base, source_base, atol=1e-4)
    # the source's metadata is kept, the block added and the check taken again on the shaped path
    assert metadata["source"] == "test" and metadata["kept"] == [1, 2]
    assert metadata["support_shaping"] == {"enabled": True, "source": "shake.npz", **json.loads(json.dumps(report))}
    assert stored["support"]["min_support_margin_cm"] < 3.0
    assert metadata["feasibility"]["support"] == motion_io.check_support(FPS, shaped_joints, shaped_base)
    assert metadata["feasibility"]["support"]["min_support_margin_cm"] >= 5.0
    printed = capsys.readouterr().out
    assert f"wrote {output}" in printed and "warning [support_shaping]" not in printed


@pytest.mark.unit
@pytest.mark.parametrize("option", ["margin", "tau", "jerk-time", "max-shift", "hold"])
def test_settings_must_be_positive(option):
    parser = support_shaping.build_parser()
    args = parser.parse_args(["in.npz", "out.npz", f"--{option}", "0"])
    with pytest.raises(SystemExit, match=f"--{option} must be positive"):
        support_shaping.settings_from(args)


@pytest.mark.unit
def test_retargeter_stage_is_off_by_default_and_takes_the_stages_defaults():
    parser = retarget_dance.build_parser()
    off = parser.parse_args(["--keypoints", "k", "--output", "o"])
    assert off.support_shaping is False
    # the prefixed options are the standalone tool's, with its defaults
    assert support_shaping.settings_from(off, prefix="support-") == SupportShapingSettings()
    on = parser.parse_args(["--keypoints", "k", "--output", "o", "--support-shaping", "--support-margin", "0.03"])
    assert on.support_shaping is True
    assert support_shaping.settings_from(on, prefix="support-") == SupportShapingSettings(margin=0.03)


@pytest.mark.slow
def test_crisp_v8_heading_is_crisp_v7_heading_through_the_stage():
    fps, joint_pos, base_pose, _ = motion_io.read_motion(MOTION_DIR / "upload_63-77_crisp_v7_heading.npz")
    _, stored_joints, stored_base, stored = motion_io.read_motion(MOTION_DIR / "upload_63-77_crisp_v8_heading.npz")
    shaped, report = shape_base(fps, joint_pos, base_pose)
    assert np.array_equal(stored_joints, joint_pos)
    assert np.abs(shaped - stored_base).max() < 1e-6
    assert report["reached"] and report["min_margin_cm"] == pytest.approx(5.09, abs=0.01)
    assert report["max_displacement_cm"] == pytest.approx(3.83, abs=0.01)
    assert report["iterations"][0]["min_margin_cm"] == pytest.approx(-3.10, abs=0.01)
    # the stored file's own check agrees with the report
    assert stored["feasibility"]["support"]["min_support_margin_cm"] == pytest.approx(5.09, abs=0.01)
    assert stored["support_shaping"]["source"].endswith("upload_63-77_crisp_v7_heading.npz")


@pytest.mark.unit
def test_command_line_shapes_a_motion_with_the_model_it_was_made_for(tmp_path, capsys):
    from rby1_lab.assets import rby1_models

    joint_pos, base_pose = _base_shake()
    urdf = rby1_models.M_V13.urdf
    source, output = tmp_path / "shake_v13.npz", tmp_path / "shaken_v13.npz"
    motion_io.write_motion(source, FPS, joint_pos, base_pose, {"source": "test"}, urdf=urdf)
    assert support_shaping.main([str(source), str(output)]) == 0
    capsys.readouterr()
    _, source_joints, source_base, _ = motion_io.read_motion(source)
    _, _, shaped_base, metadata = motion_io.read_motion(output)
    # shaped with the v1.3 masses, and still a v1.3 motion: the v1.2 default would have recorded it as v1.2's
    assert metadata["robot_model"] == rby1_models.motion_model_record(urdf)
    expected, _ = shape_base(FPS, source_joints, source_base, SupportShapingSettings(), urdf)
    assert np.allclose(shaped_base, expected, atol=1e-6)
    other, _ = shape_base(FPS, source_joints, source_base, SupportShapingSettings())
    assert not np.allclose(expected, other, atol=1e-6)
